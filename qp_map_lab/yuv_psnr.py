#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSNR по яркости (Y) между двумя raw yuv420p файлами: глобально и по классам
блоков 16x16 (0=холодный, 1=средний, 2=горячий, из classes16.txt).

usage: yuv_psnr.py <ref.yuv> <test.yuv> <w> <h> <frames> <classes16.txt>
Выводит одну JSON-строку.
"""
import json
import sys

import numpy as np


def psnr(mse):
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)


def main():
    ref_p, test_p, w, h, n, cls_p = sys.argv[1:7]
    w, h, n = int(w), int(h), int(n)
    bs = 16
    bx, by = w // bs, h // bs

    ref = np.fromfile(ref_p, dtype=np.uint8, count=n * w * h)
    test = np.fromfile(test_p, dtype=np.uint8, count=n * w * h)
    if ref.size != n * w * h or test.size != n * w * h:
        print(json.dumps({"error": f"size mismatch: ref={ref.size} test={test.size} want={n * w * h}"}))
        sys.exit(1)

    d = (ref.astype(np.float64) - test.astype(np.float64)) ** 2
    d = d.reshape(n, by, bs, bx, bs).sum(axis=(2, 4))  # (n, by, bx): сумма квадратов на блок

    cls = np.loadtxt(cls_p, dtype=int, skiprows=1)
    if cls.shape != (by, bx):
        print(json.dumps({"error": f"class map shape {cls.shape}, want {(by, bx)}"}))
        sys.exit(1)

    out = {"global": round(psnr(d.sum() / (n * w * h)), 2)}
    for k, name in [(0, "cold"), (1, "mid"), (2, "hot")]:
        mask = cls == k
        mse = d[:, mask].sum() / (n * int(mask.sum()) * bs * bs)
        out[name] = round(psnr(mse), 2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
