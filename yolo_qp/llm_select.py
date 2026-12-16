#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Локальная LLM (MLX) выбирает важные объекты на видео -- в два шага.

Шаг 1: LLM получает сводку треков YOLO (класс, экранное время, размер,
       позиция, движение) и описывает, что происходит в кадре.
Шаг 2: LLM получает СВОЁ описание сцены + тот же список треков и
       выбирает визуально важные треки. Ответ -- JSON со списком id.

Выход: importance.json для make_yolo_qp_maps.py (--importance):
       важные треки получают obj QP (резко), прочие остаются фоном.

Запуск (из yolo_qp; MLX-окружение из test_local_llm):
    ../test_local_llm/.venv/bin/python llm_select.py \
        [--w 480 --h 680] [--model mlx-community/Llama-3.2-1B-Instruct-4bit] \
        [--tracks data/tracks.jsonl] [--out data/importance.json]

JSON-механика (extract_json + ретраи с фидбеком) -- проверенный шаблон
из test_local_llm/test_json.py.
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
SYSTEM = (
    "You are a video analysis engine. Always respond with a single valid "
    "JSON document and nothing else. No markdown fences, no explanations."
)
MAX_TRACKS_IN_PROMPT = 250   # хвост очень коротких треков в промпт не лезет
MAX_RETRIES = 3              # генерация + ретраи с указанием ошибки

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


# ------------------------------------------------------- треки -> сводка ---

def summarize(tracks_path, w, h):
    """tracks.jsonl -> агрегаты по каждому треку, отсортировано по времени."""
    tr = defaultdict(lambda: {"cls": None, "frames": [], "boxes": []})
    for line in Path(tracks_path).open(encoding="utf-8"):
        r = json.loads(line)
        t = tr[int(r["id"])]
        t["cls"] = r["class"]
        t["frames"].append(int(r["frame"]))
        t["boxes"].append(r["bbox"])

    out = []
    for tid, t in tr.items():
        boxes, n = t["boxes"], len(t["frames"])
        areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
        size_pct = 100.0 * sum(areas) / n / (w * h)
        cxs = [(x1 + x2) / 2 for x1, y1, x2, y2 in boxes]
        cys = [(y1 + y2) / 2 for x1, y1, x2, y2 in boxes]
        cx, cy = sum(cxs) / n, sum(cys) / n
        hpos = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
        vpos = "top" if cy < h / 3 else "bottom" if cy > 2 * h / 3 else "middle"
        dx = cxs[-1] - cxs[0]     # дрейф центра за жизнь трека
        move = ("moving right" if dx > 0.08 * w else
                "moving left" if dx < -0.08 * w else "stationary")
        out.append({"id": tid, "cls": t["cls"], "first": min(t["frames"]),
                    "last": max(t["frames"]), "n": n,
                    "size_pct": size_pct, "hpos": hpos, "vpos": vpos,
                    "move": move})
    out.sort(key=lambda s: -s["n"])
    return out


def track_lines(summary):
    """Сводка -> компактные строки для промпта (английский надёжнее для 1B).
    Формат 'id 42:' (без #) -- чтобы модель возвращала голые числа."""
    lines = []
    for s in summary[:MAX_TRACKS_IN_PROMPT]:
        lines.append(
            f"- id {s['id']}: {s['cls']}, frames {s['first']}-{s['last']}, "
            f"seen {s['n']} frames, ~{s['size_pct']:.0f}% of frame, "
            f"{s['hpos']}-{s['vpos']}, {s['move']}")
    omitted = len(summary) - min(len(summary), MAX_TRACKS_IN_PROMPT)
    if omitted:
        lines.append(f"({omitted} very short tracks omitted)")
    return "\n".join(lines)


# --------------------------------------------------------------- LLM ------

def extract_json(text, prefer="object"):
    """Первый сбалансированный JSON-объект/массив из ответа модели."""
    m = FENCE_RE.search(text)
    if m:
        text = m.group(1)
    pairs = (("{", "}"), ("[", "]")) if prefer == "object" \
        else (("[", "]"), ("{", "}"))
    for open_ch, close_ch in pairs:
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
        if open_ch == "{":
            continue    # возможно, модель выдала массив -- пробуем второй тип
    raise ValueError("JSON не найден в ответе")


def generate(model, tokenizer, messages, max_tokens, temp=0.0):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=temp, top_p=0.9) if temp > 0 else None
    parts, stats = [], None
    for chunk in stream_generate(model, tokenizer, prompt,
                                 max_tokens=max_tokens, sampler=sampler):
        parts.append(chunk.text)
        stats = chunk
    return "".join(parts), stats


def ask_json(model, tokenizer, user, max_tokens):
    """Генерация -> JSON. Первая попытка temp=0 (детерминированная),
    ретраи temp=0.7 -- иначе повторы дают тот же самый ответ."""
    history = []
    for attempt in range(MAX_RETRIES):
        temp = 0.0 if attempt == 0 else 0.7
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        for bad, fb in history:
            msgs.append({"role": "assistant", "content": bad})
            msgs.append({"role": "user", "content": fb})
        raw, stats = generate(model, tokenizer, msgs, max_tokens, temp=temp)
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


def describe_scene(model, tokenizer, lines, w, h, n_frames):
    """Шаг 1: описание сцены по сводке треков."""
    user = (
        f"Object tracks detected by YOLO in one video "
        f"({w}x{h} px, {n_frames} frames total):\n{lines}\n\n"
        "Describe what is happening in this video. Return JSON with this "
        'exact schema: {"summary": string, "scene_type": string}. '
        '"summary": 2-3 sentences about the scene and the action. '
        '"scene_type": a short label like "dashcam driving" or '
        '"street skateboarding". No other keys.')
    obj = ask_json(model, tokenizer, user, max_tokens=260)
    if not (isinstance(obj, dict) and "summary" in obj
            and "scene_type" in obj):
        raise SystemExit(f"LLM вернула схему без summary/scene_type: {obj!r}")
    return obj


def select_important(model, tokenizer, lines, scene):
    """Шаг 2: по СВОЕМУ описанию сцены -- какие треки важны.
    1B-модель деградирует на длинных списках (70+ id -> зацикливание
    и обрыв JSON), поэтому просим ровно 5-15 и даём few-shot пример."""
    user = (
        f"Scene analysis: {scene['summary']} "
        f"(scene_type: {scene['scene_type']})\n\n"
        f"Object tracks from the same video (ids are plain integers):\n"
        f"{lines}\n\n"
        "Select the 5 to 15 object tracks that are VISUALLY IMPORTANT in "
        "this scene -- the ones a viewer would focus on. Ignore very short "
        "detector noise. Return JSON with this exact schema: "
        '{"important": array of integer track ids, "reason": string}. '
        "Respond exactly in this format, nothing else:\n"
        '{"important": [12, 40, 7], "reason": "one short sentence"}')
    obj = ask_json(model, tokenizer, user, max_tokens=300)
    if not (isinstance(obj, dict) and isinstance(obj.get("important"), list)):
        raise SystemExit(f"LLM вернула схему без important[]: {obj!r}")
    return obj


# --------------------------------------------------------------- main -----

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="data/tracks.jsonl")
    ap.add_argument("--out", default="data/importance.json")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--w", type=int, default=480,
                    help="ширина кадра (для доли размера/позиций) [480]")
    ap.add_argument("--h", type=int, default=680,
                    help="высота кадра [680]")
    a = ap.parse_args()

    summary = summarize(a.tracks, a.w, a.h)
    if not summary:
        raise SystemExit(f"нет треков в {a.tracks}")
    ids = {s["id"] for s in summary}
    n_frames = max(s["last"] for s in summary)
    lines = track_lines(summary)
    print(f"треков: {len(summary)} (в промпт: "
          f"{min(len(summary), MAX_TRACKS_IN_PROMPT)}), кадров: {n_frames}")

    t0 = time.perf_counter()
    print(f"модель: {a.model}")
    from mlx_lm import load

    model, tokenizer = load(a.model)
    print(f"[загружена за {time.perf_counter() - t0:.1f} с]")

    print("\nшаг 1: LLM описывает сцену по трекам YOLO...")
    scene = describe_scene(model, tokenizer, lines, a.w, a.h, n_frames)
    print(f"  сцена: {scene['scene_type']}")
    print(f"  {scene['summary']}")

    print("\nшаг 2: LLM выбирает важные объекты...")
    sel = select_important(model, tokenizer, lines, scene)
    important, dropped = [], []
    for v in sel["important"]:
        try:
            v = int(str(v).strip().lstrip("#"))   # 1B любит "#42" и кавычки
        except (TypeError, ValueError):
            dropped.append(v)
            continue
        (important if v in ids else dropped).append(v)
    if dropped:
        print(f"  отсеяно чужих/невалидных id: {dropped}")
    if not important:
        raise SystemExit("LLM выбрала 0 важных треков -- см. описание сцены "
                         "выше; проверьте треки или модель")

    by_id = {s["id"]: s for s in summary}
    for tid in sorted(important):
        s = by_id[tid]
        print(f"  важный: #{tid} {s['cls']} ({s['n']} кадров, "
              f"~{s['size_pct']:.0f}% кадра, {s['hpos']}-{s['vpos']})")
    print(f"  причина: {sel.get('reason', '')}")
    print(f"итог: {len(important)} из {len(summary)} треков "
          f"({100.0 * len(important) / len(summary):.0f}%)")

    Path(a.out).write_text(json.dumps({
        "model": a.model,
        "scene": scene,
        "reason": sel.get("reason", ""),
        "important": sorted(important),
        "n_tracks": len(summary),
        "n_frames": n_frames,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
