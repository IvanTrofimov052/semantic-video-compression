#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генератор ПОКАДРОВЫХ QP-карт из трекинга YOLO (tracks.jsonl).

Сетка макроблоков 16x16 по разрешению кадра (480x680 -> 30x43; последний
ряд блоков частично накрывает высоту -- так же, как x264 считает mbh).
Confidence-based ROI: блоки, накрытые боксами объектов, получают QP,
линейно зависящий от уверенности детекции -- conf >= conf-hi -> --obj
(резко), conf <= conf-lo -> --obj-soft (мягко, порог трекера).
"--obj-soft = --obj" -> плоский QP, как раньше.
Переход к фону ограничен: соседние блоки различаются по QP не больше
чем на --max-step (конус-градиент вокруг объектов, объекты не
размываются); альтернатива -- одиночное кольцо из --margin блоков
с QP --mid. Фон -- --bg. Выход -- maps.bin для x264_qpmap_perframe:

    int32 frames, int32 mbw, int32 mbh, затем frames*mbw*mbh байт QP

Запуск (из yolo_qp):
    python3 make_yolo_qp_maps.py [--bg 45] [--obj 27] [--obj-soft 35] \
        [--out out/qp/maps.bin]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BS = 16   # размер блока QP-карты (макроблок x264)
N_FRAMES = 0                       # 0 = авто по числу кадров в data/frames
TRACKS = Path("data/tracks.jsonl")


def conf_qp(conf, a):
    """Confidence-based ROI: QP объекта линейно от уверенности детекции.
    conf >= conf_hi -> --obj (резко); conf <= conf_lo -> --obj-soft."""
    if a.obj >= a.obj_soft or a.conf_hi <= a.conf_lo:
        return a.obj               # плоский режим / вырожденные якоря
    t = (conf - a.conf_lo) / (a.conf_hi - a.conf_lo)
    t = min(1.0, max(0.0, t))
    return int(round(a.obj_soft + (a.obj - a.obj_soft) * t))


def _cone1d(g, step, axis):
    """in-place 1D конус-огибающая вдоль axis:
    out[i] = min_k (v[k] + step*|i-k|). Точна как два прохода:
    cummin слева-направо и на развёрнутой копии справа-налево."""
    a = np.moveaxis(g, axis, -1)
    k = (step * np.arange(a.shape[-1])).astype(np.int16)
    a -= k
    np.minimum.accumulate(a, axis=-1, out=a)   # правый конус
    a += k
    rev = np.flip(a, axis=-1).copy()
    rev -= k
    np.minimum.accumulate(rev, axis=-1, out=rev)  # левый конус
    rev += k
    np.minimum(a, np.flip(rev, axis=-1), out=a)


def clip_qp_step(grids, step):
    """Соседние блоки (4-соседство) различаются по QP не больше чем на step.
    Решение -- cone-огибающая min(QP[y] + step*dist(x, y)): QP блоков
    только понижается (резкие объекты не размываются, окружение
    подтягивается к ним шагами по step), дальний фон не трогается.
    Для L1-метрики огибающая разделима: 1D по строкам, затем по столбцам."""
    g = grids.astype(np.int16)
    _cone1d(g, step, axis=2)   # строки
    _cone1d(g, step, axis=1)   # столбцы
    np.clip(g, 0, 51, out=g)
    return g.astype(np.uint8)


def colorize(grid01):
    a = (np.clip(grid01, 0.0, 1.0) * 255).astype(np.uint8)
    return ImageOps.colorize(Image.fromarray(a, "L"),
                             black=(20, 120, 255),   # низкий QP (резко)
                             mid=(240, 230, 120),
                             white=(220, 30, 30))    # высокий QP (сжато)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg", type=int, default=45, help="QP фона [45]")
    ap.add_argument("--obj", type=int, default=27,
                    help="QP объектов при высокой уверенности (conf>=conf-hi) [27]")
    ap.add_argument("--obj-soft", type=int, default=35,
                    help="QP объектов при низкой уверенности (conf=conf-lo); "
                         "равен --obj -> плоский QP [35]")
    ap.add_argument("--conf-hi", type=float, default=0.9,
                    help="уверенность «полностью резкого» объекта [0.9]")
    ap.add_argument("--conf-lo", type=float, default=0.35,
                    help="порог уверенности трекера [0.35]")
    ap.add_argument("--mid", type=int, default=40,
                    help="QP переходной зоны вокруг объектов [40]")
    ap.add_argument("--margin", type=int, default=1,
                    help="блоков переходной зоны вокруг ядра бокса [1]")
    ap.add_argument("--max-step", type=int, default=5,
                    help="макс. |QP| между соседними блоками (0 = выкл); "
                         "вокруг объектов градиент с этим шагом [5]")
    ap.add_argument("--smooth", type=float, default=0.4,
                    help="временнóе сглаживание QP (0 = выкл, 0.4 = инерция ~3-4 кадра)")
    ap.add_argument("--frames", type=int, default=N_FRAMES,
                    help="0 = авто по числу кадров в data/frames")
    ap.add_argument("--w", type=int, default=640,
                    help="ширина кадра (нативная, от encode_semantic.sh) [640]")
    ap.add_argument("--h", type=int, default=480,
                    help="высота кадра (нативная, от encode_semantic.sh) [480]")
    ap.add_argument("--importance", default=None,
                    help="importance.json от llm_select.py: важные id -> obj QP, "
                         "прочие треки -- как фон")
    ap.add_argument("--out", default="out/qp/maps.bin")
    ap.add_argument("--preview", type=int, default=100,
                    help="номер кадра для превью-картинки")
    a = ap.parse_args()

    if a.frames <= 0:
        a.frames = len(list(Path("data/frames").glob("frame_*.jpg")))
        if not a.frames:
            print("ERROR: нет кадров в data/frames (и --frames не задан)",
                  file=sys.stderr)
            return 1

    important = None
    imp_frames = None
    if a.importance:
        imp = json.loads(Path(a.importance).read_text(encoding="utf-8"))
        if "important_by_frame" in imp:
            # пофрейменный выбор (llm_perframe.py): объект важен в одних
            # кадрах и не важен в других
            imp_frames = {int(k): {int(i) for i in v}
                          for k, v in imp["important_by_frame"].items()}
            print(f"важные по кадрам (из {a.importance}): "
                  f"{len(imp_frames)} кадров, "
                  f"{sum(len(v) for v in imp_frames.values())} отметок")
        else:
            important = set(imp["important"])   # старый формат: трек целиком
            print(f"важные треки (из {a.importance}): {len(important)}")

    bx, by = (a.w + BS - 1) // BS, (a.h + BS - 1) // BS  # сетка макроблоков
    grids = np.full((a.frames, by, bx), a.bg, dtype=np.uint8)
    obj_mask = np.zeros((a.frames, by, bx), dtype=bool)
    n_boxes = 0
    for line in TRACKS.open(encoding="utf-8"):
        r = json.loads(line)
        if important is not None and int(r["id"]) not in important:
            continue   # неважный трек (по выбору LLM) -- остаётся фоном
        if imp_frames is not None:
            ok = imp_frames.get(int(r["frame"]))
            if ok is None or int(r["id"]) not in ok:
                continue   # в ЭТОМ кадре объект не выбран -- фон
        r = json.loads(line)
        f = r["frame"] - 1
        if f < 0 or f >= a.frames:
            continue
        qp = conf_qp(float(r["conf"]), a)   # QP от уверенности детекции
        x1, y1, x2, y2 = (int(v) for v in r["bbox"])
        # ядро бокса: conf-based QP
        cx0, cy0 = max(0, x1 // BS), max(0, y1 // BS)
        cx1, cy1 = min(bx - 1, x2 // BS), min(by - 1, y2 // BS)
        if a.margin > 0:
            # переходное кольцо: промежуточный QP вокруг ядра -- стык
            # «резкий объект -> сжатый фон» не бьёт по глазам
            rx0, ry0 = max(0, cx0 - a.margin), max(0, cy0 - a.margin)
            rx1, ry1 = min(bx - 1, cx1 + a.margin), min(by - 1, cy1 + a.margin)
            ring = grids[f, ry0:ry1 + 1, rx0:rx1 + 1]
            np.minimum(ring, a.mid, out=ring)
        # min: если боксы пересекаются, побеждает более резкий (низкий QP)
        core = grids[f, cy0:cy1 + 1, cx0:cx1 + 1]
        np.minimum(core, qp, out=core)
        obj_mask[f, cy0:cy1 + 1, cx0:cx1 + 1] = True
        n_boxes += 1

    # временнóе сглаживание: QP блока меняется с инерцией (анти-мерцание
    # границ -- боксы трекера дрожат на пару пикселей каждый кадр, и без
    # этого блоки на границе мигают между «резко» и «мыло»)
    if a.smooth > 0:
        sm = grids[0].astype(np.float64)
        for t in range(1, a.frames):
            sm = a.smooth * grids[t] + (1.0 - a.smooth) * sm
            grids[t] = np.rint(sm).astype(np.uint8)

    # |ΔQP| соседних блоков <= max-step: вокруг объектов градиент
    # (27 -> 32 -> 37 -> 42 -> 45), сами объекты не размываются.
    # Применяем ПОСЛЕ сглаживания -- гарантирует ограничение в финале.
    if a.max_step > 0:
        grids = clip_qp_step(grids, a.max_step)

    out = Path(a.out)
    out.parent.mkdir(exist_ok=True)
    with out.open("wb") as f:
        f.write(np.array([a.frames, bx, by], dtype=np.int32).tobytes())
        f.write(grids.tobytes())
    # бинарная маска объектных блоков ДО сглаживания -- для честных метрик
    # имя производное от карты: maps.bin -> maps_objmask.bin (чтобы варианты
    # "все объекты" и "выбор LLM" друг друга не затирали)
    with (out.parent / f"{out.stem}_objmask.bin").open("wb") as f:
        f.write(np.array([a.frames, bx, by], dtype=np.int32).tobytes())
        f.write(obj_mask.astype(np.uint8).tobytes())

    obj_mask = grids < a.bg
    mean_qp = float(grids.mean())
    obj_share = float(obj_mask.mean()) * 100

    # превью карты одного кадра + тепловой ряд по видео (для быстрой оценки)
    pno = min(a.preview, a.frames)   # превью-кадр не дальше конца видео
    prev = colorize(1 - obj_mask[pno - 1].astype(float))
    prev.resize((bx * BS, by * BS), Image.NEAREST).save(
        str(out.parent / f"{out.stem}_qp_map_frame{pno:05d}.png"))

    print(f"карты:   {a.frames} кадров, сетка {bx}x{by}, -> {out}")
    print(f"боксов:  {n_boxes} (из tracks.jsonl)")
    print(f"блоки резче фона (ядро+градиент): {obj_share:.1f}% всех блоков")
    print(f"средний QP: {mean_qp:.2f} (фон {a.bg}, объекты conf-based "
          f"{a.obj}..{a.obj_soft})")


if __name__ == "__main__":
    main()
