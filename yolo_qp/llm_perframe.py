#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-semantic ПОФРЕМЕННО: (1) глобальный разбор YOLO всех кадров ->
«что это за видео»; (2) с этим пониманием -- разметка важных объектов
В КАЖДОМ ОТДЕЛЬНОМ КАДРЕ (батчами по --batch кадров). В промпт каждого
батча включается разметка последних --recent кадров (контекст
преемственности: модель предпочитает уже отмеченные объекты).

Глобальный шаг получает всю временную линию детекций (чанки по --chunk
кадров + главные треки); пофрейменный шаг видит сырые детекции каждого
кадра. Выход: importance.json c {"important_by_frame": {frame: [ids]}} --
объект может быть важен в одних кадрах и не важен в других (вблизи
важен, вдалеке -- фон).

Запуск (из yolo_qp):
    ../test_local_llm/.venv/bin/python llm_perframe.py \
        [--batch 20] [--chunk 120] [--frames N] [--max-obj 3] \
        [--tracks data/tracks.jsonl] [--out data/importance.json]
"""
import subprocess
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from llm_select import summarize, track_lines

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
SYSTEM = (
    "You are a video analysis engine. Always respond with a single valid "
    "JSON document and nothing else. No markdown fences, no explanations."
)
MAX_RETRIES = 3

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text):
    """Первый сбалансированный JSON из ответа (механика test_local_llm)."""
    m = FENCE_RE.search(text)
    if m:
        text = m.group(1)
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start == -1:
            continue
        depth, in_str, esc = 0, False, False
        for j in range(start, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:j + 1])
    raise ValueError("JSON не найден в ответе")


def generate(model, tokenizer, messages, max_tokens, temp=0.0, fsm=None):
    """fsm != None -> constrained decoding (json_fsm): модель может выдать
    только валидный {"important_by_frame":{<кадры батча>:[реальные id]}}."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=temp, top_p=0.9) if temp > 0 else None
    proc = fsm.make_processor() if fsm is not None else None
    parts, stats = [], None
    for chunk in stream_generate(model, tokenizer, prompt,
                                 max_tokens=max_tokens, sampler=sampler,
                                 logits_processors=[proc] if proc else None):
        parts.append(chunk.text)
        stats = chunk
    return "".join(parts), stats


def ask_json(model, tokenizer, user, max_tokens, first_temp=0.0, fsm=None):
    """temp=first_temp на первой попытке, ретраи temp=0.7 + фидбек.
    fsm != None -> ответ ограничен грамматикой батча (json_fsm)."""
    history = []
    for attempt in range(MAX_RETRIES):
        temp = first_temp if attempt == 0 else 0.7
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        for bad, fb in history:
            msgs.append({"role": "assistant", "content": bad})
            msgs.append({"role": "user", "content": fb})
        raw, stats = generate(model, tokenizer, msgs, max_tokens, temp,
                              fsm=fsm)
        try:
            obj = extract_json(raw)
            print(f"  [ок: {stats.generation_tokens} ток. @ "
                  f"{stats.generation_tps:.0f} т/с]")
            return obj
        except (ValueError, json.JSONDecodeError) as e:
            print(f"  [попытка {attempt + 1}: JSON невалиден: {str(e)[:80]}]")
            history.append((raw,
                            "Your previous answer is invalid: "
                            + str(e)[:200]
                            + ". Respond again with a single valid JSON "
                              "document matching the requested schema "
                              "exactly. No other text."))
    raise SystemExit(f"LLM не выдала валидный JSON за {MAX_RETRIES} попытки")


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


def load_frames(tracks_path, w, h):
    """tracks.jsonl -> {frame: [детекции кадра]} (id, класс, conf, размер,
    позиция). Сырой вид по каждому кадру -- это вход ступени 2."""
    frames = defaultdict(list)
    for line in Path(tracks_path).open(encoding="utf-8"):
        r = json.loads(line)
        x1, y1, x2, y2 = r["bbox"]
        cx = (x1 + x2) / 2 / w
        pos = "L" if cx < 1 / 3 else "R" if cx > 2 / 3 else "C"
        frames[int(r["frame"])].append({
            "id": int(r["id"]), "cls": r["class"], "conf": float(r["conf"]),
            "s": 100.0 * (x2 - x1) * (y2 - y1) / (w * h), "p": pos})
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

def batch_lines(frames, batch):
    lines = []
    for f in batch:
        parts = [f"id{o['id']} {o['cls']} {o['s']:.1f}% {o['p']} "
                 f"c{o['conf']:.2f}" for o in frames[f]]
        lines.append(f"frame {f}: " + "; ".join(parts))
    return "\n".join(lines)


def parse_batch(obj, frames, batch):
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
            if i in ids_here:
                ids.append(i)
            else:
                dropped += 1
        if ids:
            res[f] = ids
    return res, dropped


def mark_batch(model, tokenizer, frames, batch, scene, max_obj, recent=None):
    lines = batch_lines(frames, batch)
    # контекст преемственности: что размечено на последних кадрах
    recent_txt = ""
    if recent:
        rl = []
        for f in sorted(recent):
            names = {o["id"]: o["cls"] for o in frames.get(f, [])}
            txt = ", ".join(f"{i} {names.get(i, '?')}" for i in recent[f])
            rl.append(f"- frame {f}: {txt}")
        recent_txt = ("Recent markings from previous frames -- keep "
                      "continuity: if an already-marked object is still "
                      "visible in a frame, prefer marking it again:\n"
                      + "\n".join(rl) + "\n\n")
    # Пример строится из ПЕРВЫХ кадров самого батча (крупнейшие объекты).
    # Абстрактный пример с чужими числами 1B копирует и "продолжает
    # последовательность" (241, 242, 243... с выдуманными id), игнорируя
    # реальные детекции; якорь в своём диапазоне держит её на данных.
    ex_frames = {}
    for f in batch[:2]:
        top = sorted(frames[f], key=lambda o: -o["s"])[:2]
        ex_frames[str(f)] = [o["id"] for o in top]
    example = json.dumps({"important_by_frame": ex_frames})
    user = (
        f"Video context: {scene['summary']} "
        f"(scene_type: {scene['scene_type']}).\n\n"
        f"{recent_txt}"
        f"Detections in frames {batch[0]}-{batch[-1]}:\n{lines}\n\n"
        f"For EACH frame above, ALWAYS mark the 1-{max_obj} most prominent "
        "objects: the largest first, then the most central -- continue the "
        "example below for the remaining frames, using the ACTUAL frame "
        "numbers and ids from the list. Return JSON with this exact schema: "
        '{"important_by_frame": {"<frame>": [ids...], ...}} covering ONLY '
        "the frames listed above. Respond exactly in this format and stop:\n"
        f"{example}")
    # FSM: структура + номера кадров + РЕАЛЬНЫЕ id каждого кадра
    from json_fsm import BatchFsm
    id_sets = {f: sorted({o["id"] for o in frames[f]}) for f in batch}
    fsm = BatchFsm(batch, tokenizer, id_sets, max_obj)

    # внешний цикл: «валидный, но пустой/деградировавший» ответ temp=0
    # повторяет сам себя -- перегенерируем с ростом температуры
    res, dropped = {}, 0
    for att, temp in enumerate((0.0, 0.7, 0.7)):
        try:
            obj = ask_json(model, tokenizer, user, max_tokens=350,
                           first_temp=temp, fsm=fsm)
        except SystemExit as e:
            print(f"    [батч {batch[0]}-{batch[-1]}: {e}, перегенерация]")
            continue
        res, dropped = parse_batch(obj, frames, batch)
        if res:
            return res, dropped
        if att < 2:
            print(f"    [пустая разметка {batch[0]}-{batch[-1]}, "
                  f"перегенерация temp={0.7})]")
    return res, dropped


def scene_via_api(tracks_path, w, h, n):
    """Сцена через OpenCode API: DeepSeek V4.1 Flash Free. Большие
    модели читают статистику YOLO лучше локальных (скейт опознают,
    ограничения данных честно называют); один вызов на видео, $0."""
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
    out = subprocess.run(
        ["opencode", "run", "--model",
         "opencode/deepseek-v4.1-flash-free", "--format", "json", prompt],
        capture_output=True, text=True, timeout=300)
    texts = []
    for line in out.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = ev.get("part") or {}
        if ev.get("type") == "text" and part.get("text"):
            texts.append(part["text"])
    raw = "".join(texts).strip()
    obj = extract_json(raw)
    if not (isinstance(obj, dict) and "summary" in obj
            and obj.get("scene_type")):
        raise SystemExit(f"API не описала сцену: {raw[:200]!r}")
    return obj


# --------------------------------------------------------------- main -----

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="data/tracks.jsonl")
    ap.add_argument("--out", default="data/importance.json")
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
                    help="макс. важных объектов в кадре [3]")
    ap.add_argument("--recent", type=int, default=6,
                    help="сколько последних кадров передавать в контекст [6]")
    ap.add_argument("--max-tracks", type=int, default=15,
                    help="треков в глобальной сводке [15]")
    a = ap.parse_args()

    frames = load_frames(a.tracks, a.w, a.h)
    if not frames:
        raise SystemExit(f"нет детекций в {a.tracks}")
    if a.frames > 0:      # ограничить выборку первыми N кадрами (для тестов)
        frames = {f: v for f, v in frames.items() if f <= a.frames}
        if not frames:
            raise SystemExit(f"нет детекций в первых {a.frames} кадрах")
    n = a.frames if a.frames > 0 else max(frames)
    n_boxes = sum(len(v) for v in frames.values())
    print(f"кадров с детекциями: {len(frames)} из {n}, боксов: {n_boxes}")

    print("\nступень 1: сцена через DeepSeek API (opencode, бесплатно)...")
    scene = scene_via_api(a.tracks, a.w, a.h, n)
    print(f"  сцена: {scene['scene_type']}")
    print(f"  {scene['summary']}")

    t0 = time.perf_counter()
    print(f"\nмодель разметки: {a.model}")
    model, tokenizer = load(a.model)
    print(f"[загружена за {time.perf_counter() - t0:.1f} с]")

    print(f"\nступень 2: пофрейменная разметка (батчи по {a.batch})...")
    todo = sorted(frames)
    n_batches = (len(todo) + a.batch - 1) // a.batch
    result, total_pairs, total_dropped, done, empty_batches = {}, 0, 0, 0, 0
    recent = {}      # разметка последних кадров -- контекст преемственности
    for bi in range(0, len(todo), a.batch):
        batch = todo[bi:bi + a.batch]
        res, dropped = mark_batch(model, tokenizer, frames, batch,
                                  scene, a.max_obj, recent)
        result.update(res)
        pairs = sum(len(v) for v in res.values())
        total_pairs += pairs
        total_dropped += dropped
        done += 1
        if not res:
            empty_batches += 1
        recent.update(res)
        if len(recent) > a.recent:      # держим только последние N кадров
            recent = dict(sorted(recent.items())[-a.recent:])
        print(f"  [{done}/{n_batches}] кадры {batch[0]}-{batch[-1]}: "
              f"важных {pairs}" + (f", отсеяно {dropped}" if dropped else ""))
    if not result:
        raise SystemExit("LLM не отметила ни одного важного объекта")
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
    print(f"\nитог: {total_pairs} отметок в {len(result)} кадрах "
          f"({total_pairs / len(result):.1f} на кадр)")
    if total_dropped:
        print(f"отсеяно невалидного (чужие id/кадры): {total_dropped}")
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
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
