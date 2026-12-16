"""Запись фактических запросов и ответов моделей в JSONL."""

import json
import subprocess


DEEPSEEK_MODEL = "opencode/deepseek-v4.1-flash-free"


def trace_event(path, stage, event, **data):
    if path is not None:
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"stage": stage, "event": event, **data},
                                 ensure_ascii=False) + "\n")


def ask_opencode(prompt, *, stage, trace=None, timeout=600, **context):
    trace_event(trace, stage, "request",
                model=DEEPSEEK_MODEL, input=prompt, **context)
    try:
        completed = subprocess.run(
            ["opencode", "run", "--model", DEEPSEEK_MODEL,
             "--format", "json", prompt],
            capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        trace_event(trace, stage, "error", error=type(exc).__name__, **context)
        raise SystemExit(f"OpenCode: {type(exc).__name__} (этап {stage})") from None

    texts = []
    for line in completed.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "text":
            part = event.get("part") or {}
            if part.get("text"):
                texts.append(part["text"])
    raw = "".join(texts)
    trace_event(trace, stage, "response",
                output=raw, returncode=completed.returncode, **context)
    if completed.returncode:
        raise SystemExit(f"OpenCode завершился с кодом {completed.returncode} "
                         f"(этап {stage})")
    return raw.strip()
