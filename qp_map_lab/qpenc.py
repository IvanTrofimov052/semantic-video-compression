#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qpenc — QP-карта как Python-объект + кодирование патченным x264.

Пример (из корня репо, или добавить qp_map_lab в sys.path):

    import sys; sys.path.insert(0, 'qp_map_lab')
    from qpenc import QPMap

    m = QPMap(640, 480, base=42)                 # сетка блоков 16x16, фон QP42
    m.rect(224, 144, 192, 192, qp=18)            # прямоугольник QP18
    m.rect(0, 0, 640, 96, qp=45)                # верхняя полоса QP45
    m.circle(560, 400, r=60, qp=24)              # круг QP24
    print(m.stats())

    r = m.encode(out='qp_map_lab/out/api_demo')  # кодирует и меряет
    print(r['size_bytes'], r['psnr_y'], r['strip'])
    # m.grid — обычный numpy (by,bx): можно красить ЛЮБЫЕ маски
    # m.grid[some_numpy_mask] = 20
"""
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X264 = os.path.join(REPO, "x264-qpmap", "x264")
DEFAULT_IMG = os.path.join(REPO, "xBAAAgPkM-A-960.jpg")
BS = 16  # размер блока


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("команда не удалась: " + " ".join(cmd) + "\n" + (r.stderr or "")[-600:])
    return r


def _psnr_y(ref, dec):
    mse = float(((ref.astype(np.float64) - dec.astype(np.float64)) ** 2).mean())
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


class QPMap:
    """Сетка QP по блокам 16x16 для одного размера кадра."""

    def __init__(self, width, height, base=35):
        self.w, self.h = int(width), int(height)
        self.bx, self.by = (self.w + BS - 1) // BS, (self.h + BS - 1) // BS
        self.grid = np.full((self.by, self.bx), int(base), dtype=int)

    # ---------- построение карты ----------

    def rect(self, x, y, w, h, qp):
        """Прямоугольник в ПИКСЕЛЯХ; красит все блоки, пересекающиеся с ним."""
        x0, y0 = max(0, int(x) // BS), max(0, int(y) // BS)
        x1 = min(self.bx - 1, (int(x) + int(w) - 1) // BS)
        y1 = min(self.by - 1, (int(y) + int(h) - 1) // BS)
        self.grid[y0 : y1 + 1, x0 : x1 + 1] = qp
        return self

    def circle(self, cx, cy, r, qp):
        """Круг в пикселях (по центрам блоков)."""
        ys, xs = np.mgrid[0 : self.by, 0 : self.bx]
        mask = (xs * BS + BS // 2 - cx) ** 2 + (ys * BS + BS // 2 - cy) ** 2 <= r * r
        self.grid[mask] = qp
        return self

    def heatmap(self, path, base=30, strength=12):
        """Внешняя тепловая карта (grayscale PNG, яркий = важно) -> низкий QP."""
        hm = Image.open(path).convert("L").resize((self.bx * BS, self.by * BS), Image.BILINEAR)
        sal = np.asarray(hm, dtype=np.float64) / 255.0
        sb = sal.reshape(self.by, BS, self.bx, BS).mean(axis=(1, 3))
        off = strength * (0.5 - sb) * 2.0
        off -= off.mean()
        self.grid = np.clip(np.rint(base + off), 0, 51).astype(int)
        return self

    def clip(self):
        self.grid = np.clip(self.grid, 0, 51)
        return self

    # ---------- вывод ----------

    def stats(self):
        return {"grid": f"{self.bx}x{self.by}", "min": int(self.grid.min()),
                "max": int(self.grid.max()), "mean": float(self.grid.mean())}

    def save(self, path):
        """Файл-карта для x264 --qpmap ("cols rows" + значения)."""
        self.clip()
        with open(path, "w") as f:
            f.write(f"{self.bx} {self.by}\n")
            for row in self.grid:
                f.write(" ".join(map(str, row.tolist())) + "\n")
        return path

    def preview(self, path):
        """Превью карты: синий=низкий QP (резко) ... красный=высокий (сжато)."""
        self.clip()
        lo, hi = int(self.grid.min()), int(self.grid.max())
        a = ((self.grid - lo) / max(hi - lo, 1) * 255).astype(np.uint8)
        im = ImageOps.colorize(Image.fromarray(a, "L"),
                               black=(20, 120, 255), mid=(240, 230, 120), white=(220, 30, 30))
        im.resize((self.bx * BS, self.by * BS), Image.NEAREST).crop((0, 0, self.w, self.h)).save(path)
        return path

    # ---------- кодирование ----------

    def encode(self, inp=None, out=os.path.join(REPO, "qp_map_lab", "out", "api"),
               frames=1, enc_qp=30):
        """Кодирует вход этой картой через патченный x264.
        Возвращает dict: size_bytes, psnr_y, stream, map, preview, strip."""
        if not os.path.exists(X264):
            raise FileNotFoundError(f"нет {X264}; собери: cd x264-qpmap && ./configure --disable-opencl && make")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if inp is None:
            inp = os.path.join(REPO, "qp_map_lab", "out", "img.yuv")
            if not os.path.exists(inp):
                os.makedirs(os.path.dirname(inp), exist_ok=True)
                _run(["ffmpeg", "-y", "-loglevel", "error", "-i", DEFAULT_IMG,
                      "-pix_fmt", "yuv420p", "-f", "rawvideo", inp])

        mapfile = self.save(out + "_qp.txt")
        prev = self.preview(out + "_map.png")

        _run([X264, inp, "--input-res", f"{self.w}x{self.h}", "--frames", str(frames),
              "--qp", str(enc_qp), "--qpmap", mapfile, "-o", out + ".264"])
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".264",
              "-pix_fmt", "yuv420p", "-f", "rawvideo", out + "_dec.yuv"])
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".264", "-frames:v", "1",
              out + "_dec.png"])
        _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "yuv420p",
              "-video_size", f"{self.w}x{self.h}", "-i", inp, "-frames:v", "1", out + "_src.png"])

        n = frames * self.w * self.h
        ref = np.fromfile(inp, dtype=np.uint8, count=n)
        dec = np.fromfile(out + "_dec.yuv", dtype=np.uint8, count=n)
        psnr = _psnr_y(ref, dec)
        size = os.path.getsize(out + ".264")

        # сравнение: [оригинал | результат | карта]
        images = [Image.open(out + "_src.png").convert("RGB"),
                  Image.open(out + "_dec.png").convert("RGB"),
                  Image.open(prev).convert("RGB")]
        labels = ["original", f"decoded: {size} B, PSNR(Y) {psnr:.1f} dB", "QP map"]
        gap, lh = 6, 22
        W = sum(i.width for i in images) + gap * (len(images) - 1)
        canvas = Image.new("RGB", (W, max(i.height for i in images) + lh), (24, 24, 24))
        d = ImageDraw.Draw(canvas)
        x = 0
        for im, lab in zip(images, labels):
            canvas.paste(im, (x, lh))
            d.text((x + 4, 4), lab, fill=(255, 255, 255))
            x += im.width + gap
        strip = out + "_strip.png"
        canvas.save(strip)

        return {"size_bytes": size, "psnr_y": round(psnr, 2), "qp": self.stats(),
                "stream": out + ".264", "map": mapfile, "preview": prev, "strip": strip}
