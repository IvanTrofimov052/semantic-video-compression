#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeepSeek V4.1 (OpenCode API, бесплатно) решает ВСЁ семантическое:
сцену («что за видео») и важность объектов в каждом кадре.

Вход -- сохранённые треки YOLO (tracks.jsonl в каталоге результата),
выход -- importance_ds.json для make_yolo_qp_maps.py (тот же формат,
что у локальной разметки). Формат без FSM: у API нет доступа к
логитам, поэтому валидация та же, что раньше: parse_batch пропускает
только реальные кадры и реальные id.

Запуск (из yolo_qp):
    python3 ds_mark.py \
        --dir out/videos/<имя> [--batch 50] [--recent 10]
"""
import argparse
import json
import time
from pathlib import Path

from llm_perframe import (SelectionHistory, load_frames, scene_via_api, parse_batch,
                          batch_prompt, extract_json)
from llm_trace import ask_opencode, trace_event


def mark_batch(frames, batch, scene, max_obj, history, *, trace=None):
    prompt = batch_prompt(frames, batch, scene, history)
    for attempt in range(3):
        context = {"frames": batch, "attempt": attempt + 1}
        raw = ask_opencode(prompt, stage="deepseek_batch", trace=trace, **context)
        try:
            obj = extract_json(raw)
        except ValueError as e:
            trace_event(trace, "deepseek_batch", "invalid_json",
                        error=str(e), **context)
            print(f"    [попытка {attempt + 1}: JSON: {str(e)[:60]}]")
            continue
        res, dropped = parse_batch(obj, frames, batch, max_obj)
        trace_event(trace, "deepseek_batch", "validated",
                    important_by_frame=res, dropped=dropped, **context)
        if res:
            return res, dropped
        print(f"    [пустая разметка {batch[0]}-{batch[-1]}, повтор]")
    return {}, 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="каталог результата")
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=680)
    ap.add_argument("--batch", type=int, default=50,
                    help="кадров в одном вызове API [50]")
    ap.add_argument("--recent", type=int, default=10,
                    help="сколько последних размеченных кадров перечислить [10, 0 = выключить список]")
    ap.add_argument("--max-obj", type=int, default=3,
                    help="макс. важных объектов в кадре [3]")
    a = ap.parse_args()

    d = Path(a.dir)
    tr = d / "tracks.jsonl"
    frames = load_frames(tr)
    todo = sorted(frames)
    if not todo:
        raise SystemExit(f"нет детекций в {tr}")
    trace = d / "llm_ds_trace.jsonl"
    trace.write_text("", encoding="utf-8")
    trace_event(trace, "llm", "start", tracks=str(tr), width=a.w, height=a.h,
                batch_size=a.batch)
    print(f"Журнал запросов и ответов DeepSeek — {trace}")
    n = max(todo)
    print(f"{d.name}: кадров с детекциями {len(todo)}, "
          f"боксов {sum(len(v) for v in frames.values())}")

    print("\nсцена через DeepSeek API...")
    scene = scene_via_api(tr, a.w, a.h, n, trace=trace)
    print(f"  [{scene['scene_type']}] {scene['summary']}")

    print(f"\nразметка батчами по {a.batch}...")
    result, total_pairs, total_dropped, done, empty = {}, 0, 0, 0, 0
    history = SelectionHistory(a.recent)
    t0 = time.perf_counter()
    n_batches = (len(todo) + a.batch - 1) // a.batch
    for bi in range(0, len(todo), a.batch):
        batch = todo[bi:bi + a.batch]
        res, dropped = mark_batch(frames, batch, scene, a.max_obj, history,
                                  trace=trace)
        history.record_batch(frames, batch, res)
        result.update(res)
        pairs = sum(len(v) for v in res.values())
        total_pairs += pairs
        total_dropped += dropped
        done += 1
        if not res:
            empty += 1
        dt = time.perf_counter() - t0
        print(f"  [{done}/{n_batches}] кадры {batch[0]}-{batch[-1]}: "
              f"важных {pairs}" + (f", отсеяно {dropped}" if dropped else "")
              + f" ({dt:.0f}с)")

    if not result:
        raise SystemExit("DeepSeek не отметил ни одного объекта")
    if empty:
        print(f"  ВНИМАНИЕ: {empty} батчей из {n_batches} без разметки")

    (d / "importance_ds.json").write_text(json.dumps({
        "scene": scene,
        "model": "deepseek-v4.1-flash-free (OpenCode API)",
        "important_by_frame": {str(f): sorted(ids)
                               for f, ids in result.items()},
        "n_frames": n,
        "n_selected_pairs": total_pairs,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    trace_event(trace, "llm", "complete", output_file=str(d / "importance_ds.json"),
                marked_frames=len(result), selected_pairs=total_pairs,
                dropped=total_dropped, empty_batches=empty)
    print(f"\nитог: {total_pairs} отметок в {len(result)} кадрах "
          f"(отсеяно {total_dropped}) -> {d}/importance_ds.json")


if __name__ == "__main__":
    main()
