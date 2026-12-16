#!/usr/bin/env python3
"""
Связи объектов между кадрами (трекинг).

YOLO-детектор сам по себе кадры не связывает — связи даёт трекер.
model.track(..., persist=True) с ByteTrack назначает каждому объекту
устойчивый track_id: человек из кадра 1 на кадре 2 остаётся тем же id.

Выход:
- frames_tracked/  кадры с боксами и подписями вида "person 7"
- tracks.jsonl       построчно: {"frame", "id", "class", "conf", "bbox"}
- в конце: сводка, какие треки сколько кадров жили

Трекеру нужна последовательная история кадров, поэтому при незавершённом
прогоне стартуем заново с чистого листа (ID должны быть согласованы
на всём видео).
"""

import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import psutil
import torch
import ultralytics as _ul
from ultralytics import YOLO

# ----- Параметры -----
SRC_DIR = Path("data/frames")
DST_DIR = Path("out/frames_tracked")
TRACKS_JSONL = Path("data/tracks.jsonl")
MODEL_NAME = "data/yolo11s.pt"
IMGSZ = 640
CONF = 0.35
# полный путь к конфигу трекера внутри пакета (короткое имя в 8.4.219
# не резолвится)
TRACKER = str(Path(_ul.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> int:
    frame_paths = sorted(SRC_DIR.glob("frame_*.jpg"))
    if not frame_paths:
        print(f"ERROR: в {SRC_DIR}/ нет кадров frame_*.jpg", file=sys.stderr)
        return 1

    # Проверка завершённости. Частичный прогон -> полный рестарт (см. докстринг)
    complete = all(
        (DST_DIR / p.name).exists() and (DST_DIR / p.name).stat().st_size >= 10
        for p in frame_paths
    )
    if complete and TRACKS_JSONL.exists() and TRACKS_JSONL.stat().st_size > 0:
        print("Трекинг уже завершён: frames_tracked/ и tracks.jsonl готовы.")
        return 0
    shutil.rmtree(DST_DIR, ignore_errors=True)
    TRACKS_JSONL.unlink(missing_ok=True)
    DST_DIR.mkdir(exist_ok=True)

    print(f"Кадров: {len(frame_paths)}")
    print(f"Модель: {MODEL_NAME}, трекер: {TRACKER}, imgsz={IMGSZ}, "
          f"conf={CONF}, device={DEVICE}")

    device = DEVICE
    try:
        model = YOLO(MODEL_NAME)
        model.to(device)
    except Exception as e:  # noqa: BLE001
        print(f"Устройство {DEVICE} не сработало ({e}); переключаюсь на CPU",
              file=sys.stderr)
        device = "cpu"
        model = YOLO(MODEL_NAME)
        model.to(device)

    t_start = time.time()
    proc = psutil.Process()
    peak_rss_mb = 0.0

    # id -> {"class": str, "frames": [номера кадров]}
    tracks: defaultdict[int, dict] = defaultdict(
        lambda: {"class": None, "frames": []})

    n_done = 0
    n_frames_with_ids = 0
    n_boxes = 0
    n_tracked_boxes = 0
    samples = []
    save_annotations = os.environ.get("TRACK_SAVE", "1") != "0"
    with TRACKS_JSONL.open("w", encoding="utf-8") as fout:
        for src_path in frame_paths:
            frame_no = int(src_path.stem.split("_")[1])

            # persist=True: трекер помнит предыдущие кадры -> устойчивые id
            res = model.track(
                source=str(src_path),
                persist=True,
                tracker=TRACKER,
                imgsz=IMGSZ,
                conf=CONF,
                device=device,
                verbose=False,
            )[0]

            # На подписях в res.plot() автоматически появится id объекта.
            # TRACK_SAVE=0 -- не писать аннотированные кадры (~70 KB/кадр:
            # на длинных видео это сотни MB диска; карты/треки не зависят)
            if save_annotations:
                annotated = res.plot()
                if not cv2.imwrite(str(DST_DIR / src_path.name), annotated):
                    print(f"ERROR: не записался {DST_DIR / src_path.name}",
                          file=sys.stderr)
                    return 1

            boxes = res.boxes
            names = res.names
            n_boxes += len(boxes)
            if boxes.id is not None:
                n_frames_with_ids += 1
                for tid, cls_id, conf, xyxy in zip(
                        boxes.id.tolist(), boxes.cls.tolist(),
                        boxes.conf.tolist(), boxes.xyxy.tolist()):
                    cls_name = names[int(cls_id)]
                    rec = {
                        "frame": frame_no,
                        "id": int(tid),
                        "class": cls_name,
                        "conf": round(float(conf), 3),
                        "bbox": [round(float(v), 1) for v in xyxy],
                    }
                    line = json.dumps(rec, ensure_ascii=False)
                    fout.write(line + "\n")
                    n_tracked_boxes += 1
                    if len(samples) < 3:
                        samples.append(line)
                    tracks[rec["id"]]["class"] = cls_name
                    tracks[rec["id"]]["frames"].append(frame_no)

            n_done += 1
            rss_mb = proc.memory_info().rss / 2**20
            peak_rss_mb = max(peak_rss_mb, rss_mb)
            if n_done % 50 == 0 or n_done == len(frame_paths):
                dt = time.time() - t_start
                print(f"  {n_done}/{len(frame_paths)} кадров, {dt:.1f}s, "
                      f"{n_done / dt:.1f} fps, RAM: {rss_mb:.0f} MB "
                      f"(пик {peak_rss_mb:.0f} MB)")

    if n_done != len(frame_paths):
        print(f"ERROR: обработано {n_done} из {len(frame_paths)}",
              file=sys.stderr)
        return 1

    dt = time.time() - t_start
    print(f"\nГотово: {n_done} кадров за {dt:.1f}s ({n_done / dt:.1f} fps)")
    print(f"Кадров с активными треками: {n_frames_with_ids}")
    print(f"Уникальных объектов (треков): {len(tracks)}")
    print(f"YOLO.track вернул {n_boxes} боксов, "
          f"из них {n_tracked_boxes} с ID записаны в {TRACKS_JSONL}")
    if samples:
        print("Первые записи трекера (bbox в пикселях, xyxy)")
        print("\n".join(samples))
    print(f"Пиковое потребление RAM процессом: {peak_rss_mb:.0f} MB")

    # Примеры "связей": самые долгоживущие треки
    by_class: defaultdict[str, list] = defaultdict(list)
    for tid, info in tracks.items():
        by_class[info["class"]].append((tid, info["frames"]))

    print("\nСамые долгоживущие объекты (id: кадры от-до, покрытие):")
    shown = 0
    for cls_name, lst in sorted(by_class.items(),
                                key=lambda kv: -max(len(f) for _, f in kv[1])):
        lst.sort(key=lambda tf: -len(tf[1]))
        for tid, frames in lst[:2]:  # топ-2 на класс
            print(f"  {cls_name} #{tid}: кадры {min(frames)}-{max(frames)}, "
                  f"виден в {len(frames)} кадрах")
            shown += 1
        if shown >= 8:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
