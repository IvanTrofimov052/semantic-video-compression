#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Выбирает важные объекты по кадрам. DeepSeek описывает сцену по сводке
треков YOLO. Локальная модель MLX получает это описание, детекции батча
и недавние отметки. Результат — importance.json с ID по кадрам.

Запуск из yolo_qp:
    ../test_local_llm/.venv/bin/python llm_perframe.py \
        [--tracks data/tracks.jsonl] [--out data/importance.json] \
        [--trace llm_trace.jsonl]
"""
import argparse
import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

from llm_select import extract_json, summarize, track_lines
from llm_trace import ask_opencode, trace_event

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
SYSTEM = (
    "You are a video analysis engine. Always respond with a single valid "
    "JSON document and nothing else. No markdown fences, no explanations."
)
MAX_RETRIES = 3
VOTE_TEMPERATURES = (0.0,)
MIN_VOTES = len(VOTE_TEMPERATURES) // 2 + 1
ZERO_VOTE_GRACE = 2

def generate(model, tokenizer, messages, max_tokens, temp=0.0, fsm=None, *, trace=None, context=None):
    """fsm != None -> constrained decoding (json_fsm): модель может выдать
    только валидный {"important_by_frame":{<кадры батча>:[реальные id]}}."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    context = context or {}
    trace_event(trace, "local_batch", "request", input=prompt,
                temperature=temp, max_tokens=max_tokens, **context)
    sampler = make_sampler(temp=temp, top_p=0.9) if temp > 0 else None
    proc = fsm.make_processor() if fsm is not None else None
    parts, stats = [], None
    for chunk in stream_generate(model, tokenizer, prompt,
                                 max_tokens=max_tokens, sampler=sampler,
                                 logits_processors=[proc] if proc else None):
        parts.append(chunk.text)
        stats = chunk
    raw = "".join(parts)
    trace_event(trace, "local_batch", "response", output=raw, **context)
    return raw, stats


def ask_json(model, tokenizer, user, max_tokens, first_temp=0.0, fsm=None,
             *, trace=None, context=None, max_attempts=MAX_RETRIES):
    """temp=first_temp на первой попытке, ретраи temp=0.7 + фидбек.
    fsm != None -> ответ ограничен грамматикой батча (json_fsm)."""
    history = []
    for attempt in range(max_attempts):
        temp = first_temp if attempt == 0 else 0.7
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        for bad, fb in history:
            msgs.append({"role": "assistant", "content": bad})
            msgs.append({"role": "user", "content": fb})
        attempt_context = {**(context or {}), "attempt": attempt + 1}
        raw, stats = generate(model, tokenizer, msgs, max_tokens, temp, fsm=fsm,
                              trace=trace, context=attempt_context)
        try:
            obj = extract_json(raw)
            print(f"  [ок: {stats.generation_tokens} ток. @ "
                  f"{stats.generation_tps:.0f} т/с]")
            return obj
        except ValueError as e:
            trace_event(trace, "local_batch", "invalid_json", error=str(e),
                        **attempt_context)
            print(f"  [попытка {attempt + 1}: JSON невалиден: {str(e)[:80]}]")
            history.append((raw,
                            "Your previous answer is invalid: "
                            + str(e)[:200]
                            + ". Respond again with a single valid JSON "
                              "document matching the requested schema "
                              "exactly. No other text."))
    raise SystemExit(f"LLM не выдала валидный JSON. Число попыток — {max_attempts}")


def chunk_lines(tracks_path, w, h, chunk, n_frames):
    """Сводка по каждому чанку: боксы, треки, классы, покрытие,
    новые объекты, движение (для глобального описания сцены)."""
    frames_boxes = defaultdict(int)
    frames_area = defaultdict(float)
    chunk_tracks = defaultdict(set)
    chunk_classes = defaultdict(lambda: defaultdict(set))
    chunk_new = defaultdict(int)
    motion_sum, motion_cnt = defaultdict(float), defaultdict(int)
    prev, seen = {}, set()

    for line in Path(tracks_path).open(encoding="utf-8"):
        r = json.loads(line)
        f, tid = int(r["frame"]), int(r["id"])
        x1, y1, x2, y2 = r["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        c = (f - 1) // chunk
        frames_boxes[f] += 1
        frames_area[f] += (x2 - x1) * (y2 - y1)
        chunk_tracks[c].add(tid)
        chunk_classes[c][r["class"]].add(tid)
        if tid not in seen:
            chunk_new[c] += 1
            seen.add(tid)
        if tid in prev and prev[tid][0] == f - 1:
            px, py = prev[tid][1], prev[tid][2]
            motion_sum[c] += ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            motion_cnt[c] += 1
        prev[tid] = (f, cx, cy)

    lines = []
    for c in range((n_frames + chunk - 1) // chunk):
        f0, f1 = c * chunk + 1, min((c + 1) * chunk, n_frames)
        boxes = sum(frames_boxes.get(f, 0) for f in range(f0, f1 + 1))
        cov = (sum(frames_area.get(f, 0.0) for f in range(f0, f1 + 1))
               / ((f1 - f0 + 1) * w * h)) * 100
        cls = ", ".join(f"{k} x{len(v)}" for k, v in sorted(
            chunk_classes[c].items(), key=lambda kv: -len(kv[1]))[:3]) or "none"
        mv = motion_sum[c] / motion_cnt[c] if motion_cnt[c] else 0.0
        mw = "low" if mv < 4 else "medium" if mv < 15 else "high"
        lines.append(
            f"- frames {f0}-{f1}: {boxes} boxes, "
            f"{len(chunk_tracks[c])} tracks ({cls}), coverage ~{cov:.0f}%, "
            f"{chunk_new[c]} new objects, motion {mw}")
    return "\n".join(lines)


def load_frames(tracks_path):
    """Детекции по кадрам для семантического выбора: ID, класс, уверенность."""
    frames = defaultdict(list)
    with Path(tracks_path).open(encoding="utf-8") as track_file:
        for line in track_file:
            row = json.loads(line)
            frames[int(row["frame"])].append({
                "id": int(row["id"]), "cls": row["class"],
                "conf": float(row["conf"])})
    return frames


# ------------------------------------------------------- ступень 1: сцена --

def class_stats(tracks_path, n_frames):
    """Классы по экранному времени: в скольких кадрах класс виден."""
    by_class = defaultdict(set)
    for line in Path(tracks_path).open(encoding="utf-8"):
        r = json.loads(line)
        by_class[r["class"]].add(int(r["frame"]))
    rows = sorted(((c, len(fs)) for c, fs in by_class.items()),
                  key=lambda kv: -kv[1])
    return [f"- {c}: {m} frames ({100 * m / n_frames:.0f}% of video)"
            for c, m in rows]


def global_scene(model, tokenizer, tracks_path, w, h, n):
    """Сцена решает LLM СВОБОДНО: никаких категорий не задано --
    модель сама придумывает метку scene_type. FSM (SceneFsm)
    гарантирует только валидность JSON. Вызывается отдельной моделью
    (крупнее): 1B на таких задачах выдумывал и ломал формат."""
    from json_fsm import SceneFsm
    fsm = SceneFsm(tokenizer)
    top = summarize(tracks_path, w, h)[:6]
    user = (
        f"A video of {n} frames ({w}x{h}).\n"
        "Class screen time (frames where each class is detected):\n"
        + "\n".join(class_stats(tracks_path, n)) + "\n\n"
        "Main objects (size, position, movement):\n"
        + track_lines(top) + "\n\n"
        "What is this video about? Invent a short scene_type label "
        "yourself (a few words, e.g. what kind of footage this is) and "
        "fill the summary with ONE short sentence naming the main "
        "classes and their share.\n\n"
        "Respond exactly in this format and stop:\n"
        '{"summary": "The video mostly shows <classes and shares>.", '
        '"scene_type": "<your own short label>"}')
    obj = ask_json(model, tokenizer, user, max_tokens=200, fsm=fsm)
    if not (isinstance(obj, dict) and "summary" in obj
            and obj.get("scene_type")):
        raise SystemExit(f"LLM не описала сцену: {obj!r}")
    return obj


# -------------------------------------------------- ступень 2: по кадрам --

def track_key(detection):
    return detection["id"], detection["cls"]


class SelectionHistory:
    """История законченных батчей по ID и классу треков YOLO."""

    def __init__(self, recent_limit):
        self.recent = deque(maxlen=max(0, recent_limit))
        self.detected = Counter()
        self.selected = Counter()

    def record_batch(self, frames, batch, selection):
        for frame in batch:
            detected = {track_key(o) for o in frames[frame]}
            selected_ids = set(selection.get(frame, ()))
            selected = {track for track in detected if track[0] in selected_ids}
            self.detected.update(detected)
            self.selected.update(selected)
            if selected:
                self.recent.append((frame, sorted(selected)))

    def was_selected(self, detection):
        return self.selected[track_key(detection)] > 0

    def prompt_context(self, frames, batch):
        current_tracks = {track_key(o) for frame in batch for o in frames[frame]}
        earlier_frames = batch[0] - 1
        sections = []
        if earlier_frames and current_tracks:
            counts = []
            for track_id, cls in sorted(current_tracks):
                track = (track_id, cls)
                detected = self.detected[track]
                chosen = self.selected[track]
                visible_rate = f"{detected / earlier_frames:.1%} ({detected}/{earlier_frames})"
                selection_rate = (f"{chosen / detected:.1%} ({chosen}/{detected})"
                                  if detected else "n/a")
                counts.append(f"id{track_id} {cls}: visible {visible_rate}, selected {selection_rate}")
            sections.append("Track history before this batch. Visible = detected frames / all earlier "
                            "video frames. Selected = chosen frames / detected frames.\n"
                            + "; ".join(counts))
        labels = []
        for frame, tracks in self.recent:
            names = [f"id{track_id} {cls}" for track_id, cls in tracks
                     if (track_id, cls) in current_tracks]
            if names:
                labels.append(f"frame {frame}: " + ", ".join(names))
        if labels:
            sections.append("Previous selections for continuity:\n" + "\n".join(labels))
        return "".join(section + "\n\n" for section in sections)


def batch_prompt(frames, batch, scene, history=None):
    lines = []
    for f in batch:
        parts = []
        for detection in sorted(frames[f], key=track_key):
            track, cls = track_key(detection)
            confidence = detection["conf"]
            status = "yes" if history is not None and history.was_selected(detection) else "no"
            parts.append(f"id{track} {cls} (conf {confidence:.2f}; selected before: {status})")
        lines.append(f"frame {f}: " + "; ".join(parts))
    previous = history.prompt_context(frames, batch) if history is not None else ""
    detections = "\n".join(lines)
    return (
        f"Scene: {scene['scene_type']}. {scene['summary']}\n\n"
        f"{previous}"
        f"Detections in frames {batch[0]}-{batch[-1]}:\n{detections}\n\n"
        "For each frame, evaluate every listed track independently. An object "
        "is relevant if its presence helps explain the scene or the event it shows. "
        "Selected before means the same ID and class was chosen in an earlier batch. "
        "Use previous selections and rates as context for continuity. "
        "Assess relevance in the current frame, including newly visible tracks. "
        "Include multiple distinct IDs when several objects are relevant. "
        "Use an empty list when no track is relevant. Use only actual "
        "IDs listed for that frame. Return compact JSON in this format: "
        '{"important_by_frame":{"<frame>":[<ids>]}}. Include every listed frame.'
    )


def parse_batch(obj, frames, batch, max_obj=None):
    """Ответ LLM -> {frame: [ids]}. Остаётся только реальное: кадры из
    батча, id из детекций этого кадра. Отсеянное считается."""
    if not isinstance(obj, dict):
        return {}, 0
    mapping = obj.get("important_by_frame")
    if not isinstance(mapping, dict):
        mapping = obj          # модель выдала карту без обёртки -- ок
    res, dropped = {}, 0
    here = set(batch)
    for k, v in mapping.items():
        try:
            f = int(str(k).strip())
        except (TypeError, ValueError):
            dropped += 1
            continue
        if f not in here or not isinstance(v, list):
            dropped += 1
            continue
        ids_here = {o["id"] for o in frames[f]}
        ids = []
        for x in v:
            try:
                i = int(str(x).strip().lstrip("#"))
            except (TypeError, ValueError):
                dropped += 1
                continue
            if i in ids_here and i not in ids and (max_obj is None or len(ids) < max_obj):
                ids.append(i)
            else:
                dropped += 1
        if ids:
            res[f] = ids
    return res, dropped


def mark_batch(model, tokenizer, frames, batch, scene, max_obj, history=None,
               *, retention=None, trace=None):
    user = batch_prompt(frames, batch, scene, history)
    # FSM: структура + номера кадров + РЕАЛЬНЫЕ id каждого кадра
    from json_fsm import BatchFsm
    id_sets = {f: sorted({o["id"] for o in frames[f]}) for f in batch}
    fsm = BatchFsm(batch, tokenizer, id_sets, max(map(len, id_sets.values())))
    max_tokens = max(350, 24 + sum(
        len(str(frame)) + 6 + sum(len(str(i)) + 1 for i in ids)
        for frame, ids in id_sets.items()))

    ballots = []
    total_dropped = 0
    for vote, temp in enumerate(VOTE_TEMPERATURES, start=1):
        context = {"frames": batch, "vote": vote}
        try:
            obj = ask_json(model, tokenizer, user, max_tokens=max_tokens,
                           first_temp=temp, fsm=fsm, trace=trace,
                           context=context, max_attempts=1)
        except SystemExit as exc:
            raise SystemExit(f"Батч {batch[0]}–{batch[-1]}, проход {vote}: {exc}") from None
        res, dropped = parse_batch(obj, frames, batch)
        ballots.append(res)
        total_dropped += dropped
        trace_event(trace, "local_batch", "validated",
                    important_by_frame=res, dropped=dropped, **context)

    retention = retention if retention is not None else TrackRetention(max_obj)
    counts = {frame: dict(Counter(track for ballot in ballots
                                  for track in set(ballot.get(frame, ()))))
              for frame in batch}
    selected, held = {}, {}
    for frame, votes in counts.items():
        ids = retention.select(frame, frames[frame], votes)
        if ids:
            selected[frame] = ids
            held[frame] = [track for track in ids if votes.get(track, 0) < MIN_VOTES]
    trace_event(trace, "local_batch", "consensus", frames=batch,
                votes_by_frame=counts, important_by_frame=selected,
                held_by_frame=held, passes=len(ballots), minimum_votes=MIN_VOTES)
    return selected, total_dropped


class TrackRetention:
    """Удерживает подтверждённые треки между кадрами и батчами."""

    def __init__(self, max_obj):
        self.max_obj = max_obj
        self.previous_frame = None
        self.active = {}

    def select(self, frame, detections, votes):
        if self.previous_frame != frame - 1:
            self.active.clear()
        self.previous_frame = frame
        candidates = {}
        for track in {track_key(detection) for detection in detections}:
            score = votes.get(track[0], 0)
            if score >= MIN_VOTES or (score > 0 and track in self.active):
                candidates[track] = frame
            elif track in self.active:
                last_vote = self.active[track]
                if frame - last_vote <= ZERO_VOTE_GRACE:
                    candidates[track] = last_vote

        def priority(track):
            score = votes.get(track[0], 0)
            active = track in self.active
            return (not (active and score > 0),
                    score != len(VOTE_TEMPERATURES), not active, -score, track)

        ranked = sorted(candidates, key=priority)
        selected = {}
        ids = set()
        for track in ranked:
            if len(ids) >= self.max_obj:
                break
            if track[0] not in ids:
                ids.add(track[0])
                selected[track] = candidates[track]
        self.active = selected
        return sorted(ids)


def scene_via_api(tracks_path, w, h, n, *, trace=None):
    """Отправляет сводку треков в DeepSeek через OpenCode."""
    top = summarize(tracks_path, w, h)[:6]
    prompt = (
        "You are given YOLO object-detection statistics for one video.\n"
        f"Video: {n} frames ({w}x{h}).\n"
        "Class screen time (frames where each class is detected):\n"
        + "\n".join(class_stats(tracks_path, n)) + "\n\n"
        "Main objects (size, position):\n" + track_lines(top) + "\n\n"
        "What is this video about? Respond with ONLY a JSON document, "
        "no markdown fences, no explanations, exactly this schema:\n"
        '{"summary": string, "scene_type": string}\n'
        '"summary": one sentence naming the main classes and their '
        "share. \"scene_type\": a short scene label you invent "
        "(2-5 words).")
    raw = ask_opencode(prompt, stage="scene", trace=trace)
    try:
        obj = extract_json(raw)
    except ValueError as exc:
        trace_event(trace, "scene", "invalid_json", error=str(exc))
        raise SystemExit(f"Ответ DeepSeek о сцене: {exc}") from None
    if not (isinstance(obj, dict) and "summary" in obj
            and obj.get("scene_type")):
        raise SystemExit(f"API не описала сцену: {raw[:200]!r}")
    trace_event(trace, "scene", "validated", output=obj)
    return obj


# --------------------------------------------------------------- main -----

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="data/tracks.jsonl")
    ap.add_argument("--out", default="data/importance.json")
    ap.add_argument("--trace", type=Path, help="JSONL с запросами и ответами LLM")
    ap.add_argument("--scene-json", type=Path,
                    help="сохранённое описание сцены или importance.json")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=680)
    ap.add_argument("--frames", type=int, default=0,
                    help="число кадров (0 = по трекам) [0]")
    ap.add_argument("--batch", type=int, default=10,
                    help="кадров в одном вызове LLM [10]")
    ap.add_argument("--chunk", type=int, default=120,
                    help="чанк глобальной сводки [120]")
    ap.add_argument("--max-obj", type=int, default=3,
                    help="бюджет итоговой QP-карты по числу объектов в кадре [3]")
    ap.add_argument("--recent", type=int, default=6,
                    help="сколько последних размеченных кадров перечислить [6, 0 = выключить список]")
    ap.add_argument("--max-tracks", type=int, default=15,
                    help="треков в глобальной сводке [15]")
    a = ap.parse_args()

    if a.trace is not None:
        a.trace.parent.mkdir(parents=True, exist_ok=True)
        a.trace.write_text("", encoding="utf-8")
        trace_event(a.trace, "llm", "start", tracks=a.tracks, model=a.model,
                    width=a.w, height=a.h, frames=a.frames, batch_size=a.batch)
        print(f"Журнал запросов и ответов LLM — {a.trace}")

    frames = load_frames(a.tracks)
    if not frames:
        raise SystemExit(f"нет детекций в {a.tracks}")
    if a.frames > 0:      # ограничить выборку первыми N кадрами (для тестов)
        frames = {f: v for f, v in frames.items() if f <= a.frames}
        if not frames:
            raise SystemExit(f"нет детекций в первых {a.frames} кадрах")
    n = a.frames if a.frames > 0 else max(frames)
    n_boxes = sum(len(v) for v in frames.values())
    print(f"кадров с детекциями: {len(frames)} из {n}, боксов: {n_boxes}")

    if a.scene_json is not None:
        data = json.loads(a.scene_json.read_text(encoding="utf-8"))
        scene = data.get("scene", data) if isinstance(data, dict) else None
        if not isinstance(scene, dict) or not all(
            isinstance(scene.get(key), str) and scene[key] for key in ("summary", "scene_type")
        ):
            raise SystemExit(f"Неполное описание сцены в {a.scene_json}")
        trace_event(a.trace, "scene", "cached", source_file=str(a.scene_json), output=scene)
        print(f"Описание сцены из предыдущего прогона — {a.scene_json}")
    else:
        print("\nступень 1: сцена через DeepSeek API (opencode, бесплатно)...")
        scene = scene_via_api(a.tracks, a.w, a.h, n, trace=a.trace)
        print(f"DeepSeek получил экранное время классов и сводку треков из {a.tracks}")
    print("Сцена — " + json.dumps(scene, ensure_ascii=False))

    t0 = time.perf_counter()
    print(f"\nмодель разметки: {a.model}")
    from mlx_lm import load

    model, tokenizer = load(a.model)
    print(f"[загружена за {time.perf_counter() - t0:.1f} с]")

    print(f"\nступень 2: пофрейменная разметка (батчи по {a.batch}, один проход)...")
    todo = sorted(frames)
    n_batches = (len(todo) + a.batch - 1) // a.batch
    result, total_pairs, total_dropped, done, empty_batches = {}, 0, 0, 0, 0
    history = SelectionHistory(a.recent)
    retention = TrackRetention(a.max_obj)
    for bi in range(0, len(todo), a.batch):
        batch = todo[bi:bi + a.batch]
        res, dropped = mark_batch(model, tokenizer, frames, batch,
                                  scene, a.max_obj, history, retention=retention, trace=a.trace)
        history.record_batch(frames, batch, res)
        result.update(res)
        pairs = sum(len(v) for v in res.values())
        total_pairs += pairs
        total_dropped += dropped
        done += 1
        if not res:
            empty_batches += 1
        print(f"  [{done}/{n_batches}] кадры {batch[0]}-{batch[-1]}: "
              f"важных {pairs}" + (f", отсеяно {dropped}" if dropped else ""))
    if empty_batches:
        print(f"  ВНИМАНИЕ: {empty_batches} батчей из {n_batches} без "
              f"разметки (кадры остаются фоном)")

    cnt = defaultdict(int)
    for ids in result.values():
        for i in ids:
            cnt[i] += 1
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:8]
    cls_cnt = defaultdict(int)
    for f, ids in result.items():
        ids_set = set(ids)
        for o in frames[f]:
            if o["id"] in ids_set:
                cls_cnt[o["cls"]] += 1
    mean_selected = total_pairs / len(result) if result else 0
    print(f"\nитог: {total_pairs} отметок в {len(result)} кадрах "
          f"({mean_selected:.1f} на размеченный кадр)")
    if total_dropped:
        print(f"отброшено записей при проверке ID, кадров, дубликатов и лимита: {total_dropped}")
    print("топ объектов: " +
          ", ".join(f"#{i} ({c}x)" for i, c in top))
    print("по классам: " +
          ", ".join(f"{k} {v}" for k, v in sorted(
              cls_cnt.items(), key=lambda kv: -kv[1])))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "scene": scene,
        "important_by_frame": {str(f): sorted(ids)
                               for f, ids in result.items()},
        "n_frames": n,
        "n_selected_pairs": total_pairs,
        "model": a.model,
        "voting": {"passes": len(VOTE_TEMPERATURES), "minimum_votes": MIN_VOTES},
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    sample = {frame: sorted(result[frame]) for frame in sorted(result)[:3]}
    print("Пример покадрового выбора после проверки — " +
          json.dumps({"important_by_frame": sample}, ensure_ascii=False))
    trace_event(a.trace, "llm", "complete", output_file=a.out,
                marked_frames=len(result), selected_pairs=total_pairs,
                dropped=total_dropped, empty_batches=empty_batches)
    print(f"Покадровый выбор — {a.out}")


if __name__ == "__main__":
    main()
