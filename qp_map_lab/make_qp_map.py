#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генератор QP-карты (тепловой карты квантования) из картинки.

Делает дешёвый прокси салиентности (плотность границ * центровое смещение),
превращает её в карту дельт QP (салиентное -> QP ниже, фон -> QP выше, средняя
дельта ~0, чтобы суммарный размер оставался примерно как у базового кодирования)
и выписывает её во входных форматах разных энкодеров:

  qp_grid16.txt      -- универсальный формат для наших C-утилит (x264/x265 API):
                        "cols rows" + cols*rows дельт, блок 16x16 (40x30)
  classes16.txt      -- классы блоков: 0=холодный, 1=средний, 2=горячий (для метрик)
  svt_roi16.txt      -- SVT-AV1 --roi-map-file: одна строка "0 off off ..." для 1 кадра
                        (значения проквантованы в <=8 уровней, как требует AV1-сегменты)
  svt_roi16_clip.txt -- то же для 60-кадрового клипа (строка на кадр)
  kvazaar_roi.txt    -- kvazaar/uvg266 --roi: "w h" + значения, энкодер зациклит сам
  uniform_minus8.txt / uniform_plus8.txt / split.txt
                     -- вырожденные карты для проверки, что энкодер реально применяет карту

Визуализации: saliency.png, qpmap.png, overview.png (оригинал | салиентность | карта).
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def colorize(arr01):
    """0..1 -> синий (холодный) ... жёлтый ... красный (горячий)."""
    a = (np.clip(arr01, 0.0, 1.0) * 255).astype(np.uint8)
    return ImageOps.colorize(Image.fromarray(a, "L"),
                            black=(16, 32, 140), mid=(240, 230, 120), white=(200, 16, 16))


def dump_grid(path, arr):
    with open(path, "w") as f:
        f.write(f"{arr.shape[1]} {arr.shape[0]}\n")
        for row in arr:
            f.write(" ".join(map(str, row.tolist())) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("outdir")
    ap.add_argument("--strength", type=float, default=12.0,
                    help="размах дельт QP: +/- strength")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--clip-frames", type=int, default=60)
    ap.add_argument("--abs-base", type=int, default=30,
                    help="base QP for absolute maps (qp_abs_*.txt)")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    im = Image.open(a.src)
    w, h = im.size
    rgb = im.convert("RGB")
    gray = im.convert("L")

    # --- дешёвый прокси салиентности на половинном разрешении ---
    small = gray.resize((w // 2, h // 2), Image.BILINEAR)
    edges = small.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.GaussianBlur(7))
    e = np.asarray(edges, dtype=np.float64) / 255.0
    ys, xs = np.mgrid[0:small.height, 0:small.width]
    g = np.exp(-(((xs - small.width / 2) / (0.60 * small.width / 2)) ** 2 +
                 ((ys - small.height / 2) / (0.60 * small.height / 2)) ** 2))
    sal = e * (0.35 + 0.65 * g)
    sal = np.clip(sal / max(np.quantile(sal, 0.97), 1e-9), 0.0, 1.0)

    bx, by = (w + a.bs - 1) // a.bs, (h + a.bs - 1) // a.bs
    hb = a.bs // 2
    sb = sal[: by * hb, : bx * hb].reshape(by, hb, bx, hb).mean(axis=(1, 3))  # (by,bx), 0..1

    # --- карта дельт QP: салиентное -> минус, фон -> плюс, средняя ~0 ---
    off = a.strength * (0.5 - sb) * 2.0
    off = np.clip(off, -a.strength, a.strength)
    off -= off.mean()
    off = np.clip(np.rint(off), -a.strength, a.strength).astype(int)

    # классы блоков по терцилям салиентности (для региональных метрик)
    q1, q2 = np.quantile(sb, [1 / 3, 2 / 3])
    cls = np.zeros(sb.shape, dtype=int)
    cls[sb > q1] = 1
    cls[sb > q2] = 2

    # --- SVT-AV1: не более 8 различных значений (лимит AV1-сегментов) ---
    uniq = np.unique(off)
    if len(uniq) > 8:
        reps = np.linspace(off.min(), off.max(), 8)
        lut = {int(u): int(round(reps[int(np.argmin(np.abs(reps - u)))])) for u in uniq}
        off8 = np.vectorize(lut.get)(off).astype(int)
    else:
        off8 = off

    # --- файлы карт ---
    o = a.outdir
    dump_grid(f"{o}/qp_grid16.txt", off)
    dump_grid(f"{o}/classes16.txt", cls)
    dump_grid(f"{o}/uniform_minus8.txt", np.full((by, bx), -8, dtype=int))
    dump_grid(f"{o}/uniform_plus8.txt", np.full((by, bx), 8, dtype=int))
    dump_grid(f"{o}/split.txt",
              np.tile(np.where(np.arange(bx) < bx // 2, -8, 8), (by, 1)).astype(int))

    # --- абсолютные QP-карты для патченного x264 (--qpmap) ---
    abs_map = np.clip(a.abs_base + off, 0, 51).astype(int)
    dump_grid(f"{o}/qp_abs_grid16.txt", abs_map)
    dump_grid(f"{o}/qp_abs_split.txt",
              np.tile(np.where(np.arange(bx) < bx // 2, 18, 42), (by, 1)).astype(int))

    flat = off8.flatten().tolist()
    with open(f"{o}/svt_roi16.txt", "w") as f:
        f.write("0 " + " ".join(map(str, flat)) + "\n")
    with open(f"{o}/svt_roi16_clip.txt", "w") as f:
        for n in range(a.clip_frames):
            f.write(f"{n} " + " ".join(map(str, flat)) + "\n")
    with open(f"{o}/kvazaar_roi.txt", "w") as f:
        f.write(f"{bx} {by}\n")
        for row in off:
            f.write(" ".join(map(str, row.tolist())) + "\n")

    # --- визуализации ---
    sal_vis = colorize(sal).resize((w, h), Image.BILINEAR)
    off01 = (off - off.min()) / (off.max() - off.min() + 1e-9)
    qp_vis = colorize(off01).resize((w, h), Image.NEAREST)
    sal_vis.save(f"{o}/saliency.png")
    qp_vis.save(f"{o}/qpmap.png")

    gap = 8
    ov = Image.new("RGB", (w * 3 + gap * 2, h + 22), (24, 24, 24))
    ov.paste(rgb, (0, 22))
    ov.paste(sal_vis, (w + gap, 22))
    ov.paste(qp_vis, ((w + gap) * 2, 22))
    d = ImageDraw.Draw(ov)
    d.text((4, 4), "original", fill=(255, 255, 255))
    d.text((w + gap + 4, 4), "saliency (hot->low QP)", fill=(255, 255, 255))
    d.text(((w + gap) * 2 + 4, 4), "QP offsets (blue<0, red>0)", fill=(255, 255, 255))
    ov.save(f"{o}/overview.png")

    stats = {
        "image": f"{w}x{h}",
        "block_grid": f"{bx}x{by} (block {a.bs}x{a.bs})",
        "delta_min": int(off.min()), "delta_max": int(off.max()),
        "delta_mean": float(off.mean()),
        "distinct_values_full": int(len(np.unique(off))),
        "distinct_values_svt": int(len(np.unique(off8))),
        "hot_blocks_pct": float((cls == 2).mean() * 100),
    }
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
