#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Собирает картинки-сравнения из декодированных PNG:

  compare_hot.png / compare_cold.png -- [оригинал | базовый CQP30 | с QP-картой]
      в центре масс "горячего"/"холодного" класса блоков (classes16.txt), зум 2x.
  compare_split.png -- [левая половина (QP 18) | правая половина (QP 42)]
      из sanity-кодарования с qp_abs_split.txt.

usage: make_crops.py <classes16.txt> <ref.jpg> <base.png> <map.png> <split.png> <outdir>
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

BS = 16


def load_classes(path):
    with open(path) as f:
        c, r = map(int, f.readline().split())
        rows = [[int(x) for x in line.split()] for line in f if line.strip()]
    arr = np.array(rows, dtype=int)
    assert arr.shape == (r, c), (arr.shape, (r, c))
    return arr


def crop_zoom(im, cx, cy, size, zoom):
    x0 = max(0, min(im.width - size, cx - size // 2))
    y0 = max(0, min(im.height - size, cy - size // 2))
    return im.crop((x0, y0, x0 + size, y0 + size)).resize((size * zoom, size * zoom), Image.NEAREST)


def hstack(images, labels, out_path, gap=8, label_h=22):
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    h = max(i.height for i in images) + label_h
    canvas = Image.new("RGB", (w, h), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(images, labels):
        canvas.paste(im, (x, label_h))
        d.text((x + 4, 4), lab, fill=(255, 255, 255))
        x += im.width + gap
    canvas.save(out_path)


def main():
    classes_p, ref_p, base_p, map_p, split_p, outdir = sys.argv[1:7]
    os.makedirs(outdir, exist_ok=True)
    cls = load_classes(classes_p)
    by, bx = cls.shape
    ref = Image.open(ref_p).convert("RGB")
    base = Image.open(base_p).convert("RGB")
    mp = Image.open(map_p).convert("RGB")
    split = Image.open(split_p).convert("RGB")

    for k, name in [(2, "hot"), (0, "cold")]:
        ys, xs = np.where(cls == k)
        cbx, cby = int(xs.mean()), int(ys.mean())
        cx, cy = cbx * BS + BS // 2, cby * BS + BS // 2
        crops = [crop_zoom(im, cx, cy, 192, 2) for im in (ref, base, mp)]
        labels = [f"{name} blocks (mb {cbx},{cby})", "base CQP30", "QP map (abs QP)"]
        hstack(crops, labels, f"{outdir}/compare_{name}.png")

    left = crop_zoom(split, 176, 240, 256, 2)
    right = crop_zoom(split, 464, 240, 256, 2)
    hstack([left, right], ["split test: left QP18", "right QP42"],
           f"{outdir}/compare_split.png")
    print("saved: compare_hot.png compare_cold.png compare_split.png")


if __name__ == "__main__":
    main()
