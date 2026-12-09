#!/usr/bin/env python3
"""
YOLO-аннотирование кадров видео.

1. Читает кадры из frames/ (frame_00001.jpg, ..., 640x480)
2. Прогоняет через YOLO11s (детекция объектов COCO), строго по одному кадру
   за раз — память процесса не растёт с числом кадров
3. Рисует bounding box'ы с подписями классов и уверенностью
4. Следит за потреблением RAM (RSS) и печатает пик в конце
5. Умеет докатываться: уже обработанные кадры пропускает
"""

import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import psutil
import torch
from ultralytics import YOLO

# ----- Параметры -----
SRC_DIR = Path("data/frames")
DST_DIR = Path("out/frames_annotated")
MODEL_NAME = "data/yolo11s.pt"   # модель детекции
IMGSZ = 640                 # кадры 640x480 -> инференс без лишних масштабирований
CONF = 0.35                 # порог уверенности
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(device: str) -> YOLO:
    """Загрузка модели с fallback на CPU, если на MPS что-то падает."""
    model = YOLO(MODEL_NAME)
    model.to(device)
    return model


def main() -> int:
    frame_paths = sorted(SRC_DIR.glob("frame_*.jpg"))
    if not frame_paths:
        print(f"ERROR: в {SRC_DIR}/ нет кадров frame_*.jpg", file=sys.stderr)
        return 1

    DST_DIR.mkdir(exist_ok=True)

    # Докатка: пропускаем кадры с готовой разметкой (файл существует и не пустой)
    done = 0
    todo = []
    for p in frame_paths:
        out = DST_DIR / p.name
        if out.exists() and out.stat().st_size >= 10:
            done += 1
        else:
            todo.append(p)

    if done:
        print(f"Пропускаю {done} уже обработанных кадров")
    if not todo:
        print("Все кадры уже обработаны.")
        return 0

    device = DEVICE
    print(f"Кадров для обработки: {len(todo)}")
    print(f"Модель: {MODEL_NAME}, imgsz={IMGSZ}, conf={CONF}, device={device}")

    try:
        model = load_model(device)
    except Exception as e:  # noqa: BLE001
        print(f"Устройство {device} не сработало ({e}); переключаюсь на CPU",
              file=sys.stderr)
        device = "cpu"
        model = load_model(device)

    class_counter: Counter[str] = Counter()
    t_start = time.time()
    proc = psutil.Process()
    peak_rss_mb = 0.0

    # Обработка строго по одному кадру: память не растёт с их числом
    n_done = 0
    for src_path in todo:
        res = model.predict(
            source=str(src_path),
            imgsz=IMGSZ,
            conf=CONF,
            device=device,
            verbose=False,
        )[0]

        # res.plot() возвращает BGR-кадр с нарисованными боксами и подписями
        annotated = res.plot()
        out_path = DST_DIR / src_path.name
        if not cv2.imwrite(str(out_path), annotated):
            print(f"ERROR: не записался {out_path}", file=sys.stderr)
            return 1

        names = res.names  # {id: class_name}
        for cls_id in res.boxes.cls.tolist():
            class_counter[names[int(cls_id)]] += 1

        n_done += 1
        rss_mb = proc.memory_info().rss / 2**20
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        if n_done % 25 == 0 or n_done == len(todo):
            dt = time.time() - t_start
            print(f"  {n_done}/{len(todo)} кадров, {dt:.1f}s, "
                  f"{n_done / dt:.1f} fps, RAM: {rss_mb:.0f} MB "
                  f"(пик {peak_rss_mb:.0f} MB)")

    # Проверка, что все кадры действительно обработаны
    if n_done != len(todo):
        print(f"ERROR: обработано {n_done} из {len(todo)}", file=sys.stderr)
        return 1

    dt = time.time() - t_start
    print(f"\nГотово: {n_done} кадров за {dt:.1f}s ({n_done / dt:.1f} fps)")
    print(f"Пиковое потребление RAM процессом: {peak_rss_mb:.0f} MB "
          f"(из 16384 MB на машине)")
    if class_counter:
        print("\nОбнаруженные объекты (класс: количество):")
        for cls, cnt in class_counter.most_common():
            print(f"  {cls}: {cnt}")
    else:
        print("\nОбъекты не обнаружены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
