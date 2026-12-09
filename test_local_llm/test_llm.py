#!/usr/bin/env python3
"""
Локальный тест LLM через MLX (Apple Silicon).

Примеры:
    .venv/bin/python test_llm.py ask "Объясни, что такое квантование моделей."
    .venv/bin/python test_llm.py ask --stream --system "Отвечай одним абзацем." "Что такое энтропия?"
    .venv/bin/python test_llm.py chat
    .venv/bin/python test_llm.py bench
"""

from __future__ import annotations

import argparse
import time

import psutil
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"


# ---------------------------------------------------------------- утилиты --

def fmt_stats(chunk) -> str:
    """Форматирует статистику из последнего чанка генерации."""
    return (
        f"промпт: {chunk.prompt_tokens} ток. @ {chunk.prompt_tps:.0f} т/с | "
        f"генерация: {chunk.generation_tokens} ток. @ {chunk.generation_tps:.1f} т/с | "
        f"пик памяти: {chunk.peak_memory:.2f} ГБ | "
        f"стоп: {chunk.finish_reason}"
    )


def build_prompt(tokenizer, messages: list[dict]) -> str:
    """Собирает промпт через официальный chat-шаблон модели."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def load_model(name: str):
    """Загружает модель; возвращает (model, tokenizer, время загрузки)."""
    t0 = time.perf_counter()
    model, tokenizer = load(name)
    return model, tokenizer, time.perf_counter() - t0


def run_generate(model, tokenizer, messages, *, max_tokens=256,
                 temp=0.6, top_p=0.9, stream=False):
    """Генерирует ответ на список сообщений [{role, content}, ...].

    Возвращает (текст, последний чанк GenerationResponse со статистикой).
    """
    prompt = build_prompt(tokenizer, messages)
    sampler = make_sampler(temp=temp, top_p=top_p)
    parts: list[str] = []
    stats = None
    for chunk in stream_generate(model, tokenizer, prompt,
                                 max_tokens=max_tokens, sampler=sampler):
        if stream:
            print(chunk.text, end="", flush=True)
        parts.append(chunk.text)
        stats = chunk
    if stream:
        print()
    return "".join(parts), stats


# --------------------------------------------------------------- команды --

def cmd_ask(args):
    model, tokenizer, t_load = load_model(args.model)
    print(f"[модель загружена за {t_load:.1f} с]")

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    text, stats = run_generate(
        model, tokenizer, messages,
        max_tokens=args.max_tokens, temp=args.temp, stream=args.stream,
    )
    if not args.stream:
        print(text)
    print("\n--- статистика ---")
    print(fmt_stats(stats))


def cmd_chat(args):
    model, tokenizer, t_load = load_model(args.model)
    print(f"[модель загружена за {t_load:.1f} с; 'exit' — выход]\n")

    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            user = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user or user.lower() in {"exit", "quit", "выход"}:
            break

        history.append({"role": "user", "content": user})
        print("LLM: ", end="", flush=True)
        text, stats = run_generate(
            model, tokenizer, history,
            max_tokens=args.max_tokens, temp=args.temp, stream=True,
        )
        history.append({"role": "assistant", "content": text})
        print(f"    [{stats.generation_tps:.1f} т/с | пик {stats.peak_memory:.2f} ГБ]\n")


def cmd_bench(args):
    model, tokenizer, t_load = load_model(args.model)

    tasks = [
        ("EN краткий", "Name three uses of video compression and briefly explain each."),
        ("RU краткий", "Кратко объясни, что такое семантическое сжатие видео."),
        ("EN код", "Write a Python function that checks if a string is a palindrome."),
        ("RU рассуждение", "Если сжатие видео теряет часть данных, почему мы всё равно его используем? Ответь в 2-3 предложениях."),
    ]

    print(f"[модель загружена за {t_load:.1f} с]\n")
    rows = []
    for title, user in tasks:
        t0 = time.perf_counter()
        text, stats = run_generate(
            model, tokenizer, [{"role": "user", "content": user}],
            max_tokens=args.max_tokens, temp=0.0,  # детерминированно для бенчмарка
        )
        wall = time.perf_counter() - t0
        rows.append((title, stats, wall))
        print(f"### {title}")
        print(text.strip()[:400])
        print(f"-> {stats.generation_tps:.1f} т/с генерация, "
              f"{stats.prompt_tps:.0f} т/с промпт, всего {wall:.1f} с\n")

    print("--- сводка ---")
    for title, stats, wall in rows:
        print(f"{title:<15} генерация {stats.generation_tps:6.1f} т/с | "
              f"пик памяти {stats.peak_memory:.2f} ГБ | {wall:5.1f} с")
    rss = psutil.Process().memory_info().rss / 1e9
    print(f"RSS процесса: {rss:.2f} ГБ")


# ------------------------------------------------------------------ CLI ---

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL,
                   help=f"имя HF-репозитория или локальный путь (по умолчанию {MODEL})")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--system", help="системный промпт")
        sp.add_argument("--temp", type=float, default=0.6)
        sp.add_argument("--max-tokens", type=int, default=256)

    sp_ask = sub.add_parser("ask", help="один вопрос-ответ")
    common(sp_ask)
    sp_ask.add_argument("--stream", action="store_true", help="стримить вывод в консоль")
    sp_ask.add_argument("prompt")
    sp_ask.set_defaults(func=cmd_ask)

    sp_chat = sub.add_parser("chat", help="интерактивный чат с историей")
    common(sp_chat)
    sp_chat.set_defaults(func=cmd_chat)

    sp_bench = sub.add_parser("bench", help="бенчмарк: 4 задачи, скорость и память")
    sp_bench.add_argument("--max-tokens", type=int, default=200)
    sp_bench.set_defaults(func=cmd_bench)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
