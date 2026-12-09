#!/usr/bin/env python3
"""
Тест JSON-режима у локальной LLM (MLX).

Меряет, насколько стабильно модель выдаёт валидный JSON по схеме из промпта:
  - валидность JSON (после очистки от markdown-фенсов и лишнего текста)
  - соответствие схеме (ключи, типы, лишние ключи)
  - плюс продакшн-шаблон: 1 автоматический retry с указанием ошибки

Примеры:
    .venv/bin/python test_json.py
    .venv/bin/python test_json.py --runs 5 --temps 0 0.6
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"

SYSTEM = (
    "You are a data extraction engine. Always respond with a single valid JSON "
    "document and nothing else. No markdown fences, no explanations."
)

# ------------------------------------------------------------- задачи ------
# (название, промпт со схемой, спецификация). Спецификация: {ключ: тип},
# либо (list, вложенная_спека) для массива объектов.

TASKS = [
    (
        "scene_tags",
        "Return JSON with this exact schema: "
        '{"summary": string, "tags": array of strings, "time_of_day": string}. '
        "No other keys. Scene: a person is walking a dog in a park at sunset.",
        {"summary": str, "tags": list, "time_of_day": str},
    ),
    (
        "objects_nested",
        "Analyze the image description and return JSON with this exact schema: "
        '{"frame_id": integer, "objects": array of {"name": string, "count": integer}, '
        '"action": string}. Image: two cats are sleeping on a grey sofa, '
        "a third cat is watching them from the floor.",
        {
            "frame_id": int,
            "objects": (list, {"name": str, "count": int}),
            "action": str,
        },
    ),
    (
        "array_output",
        "Return a JSON array of exactly 3 video codecs. Each element: "
        '{"name": string, "year": integer, "lossy": boolean}. No other text.',
        (list, {"name": str, "year": int, "lossy": bool}),
    ),
]

# --------------------------------------------------------- извлечение ------

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str, prefer: str = "object"):
    """Достаёт первый сбалансированный JSON-объект/массив из ответа модели.

    prefer: какой тип структуры искать в первую очередь ("object" | "array").
    Возвращает (obj, cleaned) или бросает ValueError с причиной.
    """
    m = FENCE_RE.search(text)
    if m:  # markdown-фенсы ```json ... ``` -> берём содержимое
        text = m.group(1)

    pairs = (("{", "}"), ("[", "]")) if prefer == "object" \
        else (("[", "]"), ("{", "}"))
    tried = False
    for open_ch, close_ch in pairs:
        start = text.find(open_ch)
        if start == -1:
            continue
        tried = True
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
                    cleaned = text[start : j + 1]
                    try:
                        return json.loads(cleaned), cleaned
                    except json.JSONDecodeError as e:
                        raise ValueError(f"синтаксис: {e.msg} (col {e.colno})")
        if open_ch == "{":
            continue  # возможно, ответ был массивом — пробуем второй тип
        raise ValueError("незакрытая структура — вероятно, обрыв по max_tokens")
    raise ValueError("JSON не найден в ответе")


def check_schema(obj, spec, path="$") -> list[str]:
    """Проверяет obj против простой спецификации; возвращает список ошибок."""
    errs: list[str] = []
    if isinstance(spec, tuple):  # (list, inner_spec)
        if not isinstance(obj, list):
            return [f"{path}: нужен массив, получен {type(obj).__name__}"]
        for i, item in enumerate(obj):
            errs += check_schema(item, spec[1], f"{path}[{i}]")
        return errs
    if not isinstance(obj, dict):
        return [f"{path}: нужен объект, получен {type(obj).__name__}"]
    for key, typ in spec.items():
        if key not in obj:
            errs.append(f"{path}.{key}: отсутствует")
        elif not isinstance(obj[key], typ):
            got = type(obj[key]).__name__
            errs.append(f"{path}.{key}: {got}, ожидался {typ.__name__}")
    extra = set(obj) - set(spec)
    if extra:
        errs.append(f"{path}: лишние ключи {sorted(extra)}")
    return errs


# --------------------------------------------------------------- прогон ---

def build_messages(prompt: str, history: list[tuple[str, str]]) -> list[dict]:
    """Сообщения для chat-шаблона: промпт + история неудачных попыток."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}]
    for bad_answer, feedback in history:
        msgs.append({"role": "assistant", "content": bad_answer})
        msgs.append({"role": "user", "content": feedback})
    return msgs


def generate(model, tokenizer, messages, *, temp, max_tokens):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    sampler = make_sampler(temp=temp) if temp > 0 else None
    parts, stats = [], None
    for chunk in stream_generate(model, tokenizer, prompt,
                                 max_tokens=max_tokens, sampler=sampler):
        parts.append(chunk.text)
        stats = chunk
    return "".join(parts), stats


def attempt_once(model, tokenizer, prompt, spec, *, temp, max_tokens,
                 history, show_sample):
    """Одна попытка генерации + парсинг. Возвращает (ok, obj, raw, stats)."""
    want = "array" if isinstance(spec, tuple) else "object"
    raw, stats = generate(model, tokenizer, build_messages(prompt, history),
                          temp=temp, max_tokens=max_tokens)
    try:
        obj, cleaned = extract_json(raw, prefer=want)
        errs = check_schema(obj, spec)
        if show_sample[0] is False:
            show_sample[0] = True
            print(f"  пример: {cleaned[:150]}...")
        if errs:
            return False, obj, raw, stats, errs
        return True, obj, raw, stats, []
    except ValueError as e:
        if show_sample[0] is False:
            show_sample[0] = True
            print(f"  сырой ответ: {raw[:150]!r}")
        return False, None, raw, stats, [f"парсинг: {e}"]


def feedback_for(errs: list[str], want: str) -> str:
    shape = "a JSON ARRAY of objects" if want == "array" else "a JSON OBJECT"
    return ("Your previous answer is invalid. Problems: "
            + "; ".join(errs[:3])
            + f". Respond again with {shape} matching the requested schema "
              "exactly. Output JSON only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--runs", type=int, default=3, help="повторов на задачу и темп.")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.6])
    ap.add_argument("--max-tokens", type=int, default=280)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, tokenizer = load(args.model)
    print(f"[модель загружена за {time.perf_counter() - t0:.1f} с]\n")

    for title, prompt, spec in TASKS:
        want = "array" if isinstance(spec, tuple) else "object"
        print(f"=== {title} (ожидается {want}) ===")
        for temp in args.temps:
            first_pass, final_ok = Counter(), Counter()
            errors = Counter()
            show_sample = [False]
            for _ in range(args.runs):
                ok, obj, raw, stats, errs = attempt_once(
                    model, tokenizer, prompt, spec, temp=temp,
                    max_tokens=args.max_tokens, history=[], show_sample=show_sample)
                if stats.finish_reason == "length":
                    errors["обрыв по max_tokens"] += 1
                if ok:
                    first_pass["ok"] += 1
                else:
                    for e in errs:
                        errors[e] += 1
                    # --- 1 retry с фидбеком об ошибке ---
                    history = [(raw, feedback_for(errs, want))]
                    ok2, obj2, raw2, stats2, errs2 = attempt_once(
                        model, tokenizer, prompt, spec, temp=temp,
                        max_tokens=args.max_tokens, history=history,
                        show_sample=[True])
                    if ok2:
                        final_ok["retry_saved"] += 1
                    else:
                        for e in errs2:
                            errors[e] += 1
                if ok:
                    final_ok["ok"] += 1
            n = args.runs
            print(f"  temp={temp}: с первой попытки {first_pass['ok']}/{n}"
                  + (f", retry спас ещё {final_ok['retry_saved']}"
                     if final_ok["retry_saved"] else "")
                  + f" | итого валидно {first_pass['ok'] + final_ok['retry_saved']}/{n}")
            if errors:
                print("    проблемы:")
                for msg, cnt in errors.most_common(5):
                    print(f"      {cnt}x {msg}")
        print()


if __name__ == "__main__":
    main()
