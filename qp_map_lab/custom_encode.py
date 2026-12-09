#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Задай свою тепловую карту QP и закодируй её через патченный x264.
Скрипт сам: строит карту -> кодирует -> декодирует -> PSNR -> картинка-сравнение.

Запуск из корня репозитория. Карта задаётся ОДНИМ из способов:

  # всюду один QP
  python3 qp_map_lab/custom_encode.py --uniform 35

  # фон QP 42, поверх прямоугольник QP 18 (пиксели, можно несколько --rect)
  python3 qp_map_lab/custom_encode.py --base 42 --rect 224,144,192,192,18
  python3 qp_map_lab/custom_encode.py --base 40 --rect 0,0,320,480,20 --rect 320,0,320,480,50

  # левая половина QP 20, правая QP 42
  python3 qp_map_lab/custom_encode.py --split 20,42

  # своя тепловая карта: grayscale PNG, яркий пиксель = важно -> низкий QP
  python3 qp_map_lab/custom_encode.py --heatmap saliency.png --heat-base 30 --heat-strength 12

  # своя картинка вместо тестовой (и несколько кадров, если это видео-yuv):
  python3 qp_map_lab/custom_encode.py --image photo.jpg --uniform 30
  python3 qp_map_lab/custom_encode.py --input clip.yuv --size 640x480 --frames 60 --rect ...

Результат (префикс --out, по умолчанию qp_map_lab/out/custom):
  <out>_qp.txt   карта QP ("cols rows" + значения)   -> можно править руками и скармливать --qpmap
  <out>_map.png  превью карты (синий=низкий QP ... красный=высокий)
  <out>.264      поток
  <out>_strip.png [оригинал | результат | карта] + размер и PSNR
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X264 = os.path.join(REPO, "x264-qpmap", "x264")
DEFAULT_IMG = os.path.join(REPO, "xBAAAgPkM-A-960.jpg")
O = os.path.join(REPO, "qp_map_lab", "out")


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def rect_arg(s):
    try:
        x, y, w, h, q = (int(v) for v in s.split(","))
        return x, y, w, h, q
    except ValueError:
        raise argparse.ArgumentTypeError(f"rect: нужно X,Y,W,H,QP (пиксели), получено '{s}'")


def pair_arg(s):
    try:
        a, b = (int(v) for v in s.split(","))
        return a, b
    except ValueError:
        raise argparse.ArgumentTypeError(f"нужно QP1,QP2, получено '{s}'")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        die("команда не удалась: " + " ".join(cmd) + "\n" + (r.stderr or "")[-600:])
    return r


def colorize_qp(grid):
    lo, hi = int(grid.min()), int(grid.max())
    a = ((grid - lo) / max(hi - lo, 1) * 255).astype(np.uint8)
    return ImageOps.colorize(Image.fromarray(a, "L"),
                             black=(20, 120, 255), mid=(240, 230, 120), white=(220, 30, 30))


def psnr_y(ref, dec):
    mse = float(((ref.astype(np.float64) - dec.astype(np.float64)) ** 2).mean())
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def strip(images, labels, path, gap=6, label_h=22):
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    h = max(i.height for i in images) + label_h
    canvas = Image.new("RGB", (w, h), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(images, labels):
        canvas.paste(im, (x, label_h))
        d.text((x + 4, 4), lab, fill=(255, 255, 255))
        x += im.width + gap
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--input", default=os.path.join(O, "img.yuv"),
                     help="raw yuv420p вход [qp_map_lab/out/img.yuv]")
    src.add_argument("--image", help="JPG/PNG — сконвертирую в yuv сам")
    ap.add_argument("--size", help="WxH входа [640x480 или размер --image]")
    ap.add_argument("--frames", type=int, default=1)

    g = ap.add_mutually_exclusive_group()
    g.add_argument("--uniform", type=int, metavar="QP", help="всюду один QP (0..51)")
    g.add_argument("--split", type=pair_arg, metavar="QP1,QP2", help="левая|правая половины")
    g.add_argument("--rect", action="append", type=rect_arg, metavar="X,Y,W,H,QP",
                   help="прямоугольник поверх --base; можно несколько")
    g.add_argument("--heatmap", help="grayscale PNG: яркий = важно -> низкий QP")
    ap.add_argument("--base", type=int, default=35, help="фоновый QP для --rect/--split [35]")
    ap.add_argument("--heat-base", type=int, default=30, help="средний QP для --heatmap [30]")
    ap.add_argument("--heat-strength", type=int, default=12, help="размах QP для --heatmap [12]")
    ap.add_argument("--enc-qp", type=int, default=30, help="--qp энкодера (при карте не влияет) [30]")
    ap.add_argument("--out", default=os.path.join(O, "custom"), help="префикс результатов")
    a = ap.parse_args()

    if not os.path.exists(X264):
        die(f"нет бинарника {X264}\nсобери: cd x264-qpmap && ./configure --disable-opencl && make -j8")

    # --- 1) вход ---
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.image:
        im = Image.open(a.image)
        w, h = map(int, a.size.lower().split("x")) if a.size else im.size
        w, h = w - (w % 2), h - (h % 2)  # yuv420 требует чётные размеры
        inp = a.out + "_in.yuv"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.image,
             "-vf", f"crop={w}:{h}", "-pix_fmt", "yuv420p", "-f", "rawvideo", inp])
    else:
        inp = a.input
        if not os.path.exists(inp) and inp == os.path.join(O, "img.yuv") and os.path.exists(DEFAULT_IMG):
            os.makedirs(O, exist_ok=True)
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", DEFAULT_IMG,
                 "-pix_fmt", "yuv420p", "-f", "rawvideo", inp])
        if not os.path.exists(inp):
            die(f"нет входа {inp} (или укажи --image)")
        w, h = map(int, (a.size or "640x480").lower().split("x"))

    # --- 2) сетка QP (одна ячейка = блок 16x16) ---
    bx, by = (w + 15) // 16, (h + 15) // 16
    if a.uniform is not None:
        grid = np.full((by, bx), a.uniform, int)
        desc = f"uniform QP{a.uniform}"
    elif a.split:
        grid = np.full((by, bx), a.base, int)
        grid[:, : bx // 2] = a.split[0]
        grid[:, bx // 2 :] = a.split[1]
        desc = f"split: лево QP{a.split[0]} | право QP{a.split[1]}"
    elif a.rect:
        grid = np.full((by, bx), a.base, int)
        for (x, y, rw, rh, q) in a.rect:
            x0b, y0b = max(0, x // 16), max(0, y // 16)
            x1b, y1b = min(bx - 1, (x + rw - 1) // 16), min(by - 1, (y + rh - 1) // 16)
            grid[y0b : y1b + 1, x0b : x1b + 1] = q
        desc = f"base QP{a.base} + {len(a.rect)} прямоуг."
    elif a.heatmap:
        hm = Image.open(a.heatmap).convert("L").resize((bx * 16, by * 16), Image.BILINEAR)
        sal = np.asarray(hm, dtype=np.float64) / 255.0
        sb = sal.reshape(by, 16, bx, 16).mean(axis=(1, 3))
        off = a.heat_strength * (0.5 - sb) * 2.0
        off -= off.mean()
        grid = np.rint(a.heat_base + off)
        desc = f"heatmap {os.path.basename(a.heatmap)} (base {a.heat_base}, +-{a.heat_strength})"
    else:
        grid = np.full((by, bx), a.base, int)
        desc = f"uniform QP{a.base} (--base по умолчанию)"
    grid = np.clip(grid, 0, 51).astype(int)

    mapfile = a.out + "_qp.txt"
    with open(mapfile, "w") as f:
        f.write(f"{bx} {by}\n")
        for row in grid:
            f.write(" ".join(map(str, row.tolist())) + "\n")
    prev = colorize_qp(grid).resize((bx * 16, by * 16), Image.NEAREST).crop((0, 0, w, h))
    prev.save(a.out + "_map.png")

    # --- 3) кодирование и декодирование ---
    run([X264, inp, "--input-res", f"{w}x{h}", "--frames", str(a.frames),
         "--qp", str(a.enc_qp), "--qpmap", mapfile, "-o", a.out + ".264"])
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out + ".264",
         "-pix_fmt", "yuv420p", "-f", "rawvideo", a.out + "_dec.yuv"])
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out + ".264", "-frames:v", "1",
         a.out + "_dec.png"])
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "yuv420p",
         "-video_size", f"{w}x{h}", "-i", inp, "-frames:v", "1", a.out + "_src.png"])

    # --- 4) метрики (яркость, все кадры) ---
    n = a.frames * w * h
    ref = np.fromfile(inp, dtype=np.uint8, count=n)
    dec = np.fromfile(a.out + "_dec.yuv", dtype=np.uint8, count=n)
    if ref.size != n or dec.size != n:
        die(f"неожиданный размер: ref={ref.size} dec={dec.size}, ожидал {n}")
    p = psnr_y(ref, dec)
    size = os.path.getsize(a.out + ".264")

    # --- 5) картинка-сравнение ---
    strip([Image.open(a.out + "_src.png").convert("RGB"),
           Image.open(a.out + "_dec.png").convert("RGB"),
           prev],
          ["original", f"decoded: {size} B, PSNR(Y) {p:.1f} dB", "QP map (blue<red)"],
          a.out + "_strip.png")

    kb = f"{size/1024:.1f} KB" if size >= 1024 else f"{size} B"
    print(f"карта:      {desc}")
    print(f"            QP {grid.min()}..{grid.max()}, mean {grid.mean():.2f}, блоков {bx}x{by}")
    print(f"поток:      {a.out}.264  ({kb}), PSNR(Y) {p:.2f} dB, кадров {a.frames}")
    print(f"смотреть:   open {a.out}_strip.png")


if __name__ == "__main__":
    main()
