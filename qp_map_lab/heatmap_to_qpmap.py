#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Конвертер внешней тепловой карты в карту QP для патченного x264 (--qpmap).

Вход: grayscale-картинка (PNG/JPG), яркие пиксели = важно ("горячо").
Выход: текстовый файл "cols rows" + абсолютные QP (row-major, блок 16x16),
       салиентное -> QP ниже (резче), фон -> QP выше.

Пример: карта от вашей ML-модели салиентности, кадр 640x480:
    python3 qp_map_lab/heatmap_to_qpmap.py saliency.png \
        --frame-size 640x480 --base 30 --strength 12 --out my_qp.txt
    ./x264-qpmap/x264 qp_map_lab/out/img.yuv --input-res 640x480 --frames 1 \
        --qp 30 --qpmap my_qp.txt -o out.264
"""
import argparse

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heatmap", help="grayscale PNG/JPG: яркий = важный")
    ap.add_argument("--frame-size", default="640x480",
                    help="размер кадра видео, WxH (карта растянется под него)")
    ap.add_argument("--base", type=int, default=30, help="средний QP карты")
    ap.add_argument("--strength", type=int, default=12,
                    help="размах: салиентное -> base-strength, фон -> base+strength")
    ap.add_argument("--out", default="qp_map.txt")
    a = ap.parse_args()

    w, h = (int(v) for v in a.frame_size.lower().split("x"))
    bs = 16
    bx, by = (w + bs - 1) // bs, (h + bs - 1) // bs

    hm = Image.open(a.heatmap).convert("L").resize((w, h), Image.BILINEAR)
    sal = np.asarray(hm, dtype=np.float64) / 255.0
    sb = sal[: by * bs, : bx * bs].reshape(by, bs, bx, bs).mean(axis=(1, 3))

    off = a.strength * (0.5 - sb) * 2.0
    off -= off.mean()
    qp = np.clip(np.rint(a.base + off), 0, 51).astype(int)

    with open(a.out, "w") as f:
        f.write(f"{bx} {by}\n")
        for row in qp:
            f.write(" ".join(map(str, row.tolist())) + "\n")
    print(f"{a.out}: {bx}x{by} блоков (блок {bs}), QP {qp.min()}..{qp.max()}, "
          f"mean {qp.mean():.2f}  [base={a.base}, strength={a.strength}]")


if __name__ == "__main__":
    main()
