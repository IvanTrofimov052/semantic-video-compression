#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сравнение: равномерный QP35 vs семантическая QP-карта от YOLO.

Считает PSNR по яркости (Y) в трёх регионах: весь кадр, объектные блоки,
фоновые блоки. Оба потока (декодированный и эталонный) читаются пайпами
из ffmpeg -- на диске не появляется ни одного временного YUV.
"""
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

BS = 16
W = int(os.environ.get("W", 640))   # разрешение кодирования (от encode_semantic.sh)
H = int(os.environ.get("H", 480))
FY = W * H
BX, BY = (W + BS - 1) // BS, (H + BS - 1) // BS   # сетка макроблоков (ceil, как x264)
# эталон для PSNR: SRC_PATH от encode_semantic.sh (читается потоком),
# без него -- самый свежий .mp4 в data/
SRC = (Path(os.environ["SRC_PATH"]) if os.environ.get("SRC_PATH")
       else max(Path("data").glob("*.mp4"), key=lambda p: p.stat().st_mtime))
# каталог результатов от encode_semantic.sh (env QPOUT), по умолчанию out/qp
QPOUT = os.environ.get("QPOUT", "out/qp")
SEM_LABEL = os.environ.get("SEM_LABEL", "LLM-select")   # подпись semantic-потока
# какие потоки сравнивать: базлайн обязателен, дальше -- что есть на диске
# (yolo_all: все объекты YOLO; semantic: выбор LLM)
STREAMS = {"base (QP35)": f"{QPOUT}/base_qp35.264"}
if os.path.exists(f"{QPOUT}/yolo_all.264"):
    STREAMS["yolo (conf ROI / bg 45)"] = f"{QPOUT}/yolo_all.264"
if os.path.exists(f"{QPOUT}/semantic.264"):
    STREAMS[f"semantic ({SEM_LABEL} / smooth)"] = f"{QPOUT}/semantic.264"
if os.path.exists(f"{QPOUT}/semantic_ds.264"):
    STREAMS["semantic (DeepSeek API)"] = f"{QPOUT}/semantic_ds.264"
# общий регион "объекты" для всех потоков -- маска всех YOLO-объектов
# (новые каталоги: maps_yolo_objmask.bin, старые: objmask.bin)
OBJMASK = (f"{QPOUT}/maps_yolo_objmask.bin"
           if os.path.exists(f"{QPOUT}/maps_yolo_objmask.bin")
           else f"{QPOUT}/objmask.bin")
VIS_FRAME = 100          # кадр для картинки-сравнения (1-based)


def load_objmask(path):
    """Бинарные маски объектных блоков (до временного сглаживания).
    Возвращает (маски, число кадров): кадры берём из самой маски,
    а не из data/frames -- там могут лежать чужие кадры прошлого прогона."""
    with open(path, "rb") as f:
        frames, bx, by = struct.unpack("iii", f.read(12))
        assert (bx, by) == (BX, BY), "сетка маски не совпадает с кадром"
        m = np.frombuffer(f.read(frames * bx * by), dtype=np.uint8)
        return m.reshape(frames, by, bx), frames


def pixel_mask(block_mask):
    """(BY,BX) bool -> (H,W) bool: блок 16x16, обрезано до границ кадра."""
    m = np.repeat(np.repeat(block_mask, BS, axis=0), BS, axis=1)
    return m[:H, :W]


def src_filter():
    """Фильтр эталона. Пайплайн кодирует нативно -- обычно "" (без фильтра).
    Если размеры источника почему-то разошлись с W x H -- подгоняем."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(SRC)],
        capture_output=True, text=True, check=True).stdout.strip()
    sw, sh = (int(v) for v in out.split(","))
    if (sw, sh) != (W, H):
        return f"scale={W}:{H}:flags=lanczos"
    return ""


def ref_pipe():
    """Поток-эталон: ffmpeg -> raw YUV через пайп, без файла на диске."""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(SRC)]
    vf = src_filter()
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
            "-f", "rawvideo", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def stream_metrics(stream, masks, n):
    command = ["ffmpeg", "-loglevel", "error", "-f", "h264", "-r", "24",
               "-i", stream, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    frame_size = FY + FY // 2  # Y + U + V, метрика считается только по Y
    sse = dict.fromkeys(("all", "obj", "bg"), 0.0)
    cnt = dict.fromkeys(sse, 0)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as encoded, ref_pipe() as ref:
        for i in range(n):
            raw = encoded.stdout.read(frame_size)
            ref_raw = ref.stdout.read(frame_size)
            if len(raw) != frame_size or len(ref_raw) != frame_size:
                raise RuntimeError(f"не удалось прочитать кадр {i + 1} для {stream}")
            decoded_y = np.frombuffer(raw[:FY], dtype=np.uint8).astype(np.float64)
            reference_y = np.frombuffer(ref_raw[:FY], dtype=np.uint8)
            err = ((decoded_y - reference_y) ** 2).reshape(H, W)
            mask = pixel_mask(masks[i] > 0)
            object_pixels = int(mask.sum())
            sse["all"] += err.sum()
            sse["obj"] += err[mask].sum()
            sse["bg"] += err[~mask].sum()
            cnt["all"] += FY
            cnt["obj"] += object_pixels
            cnt["bg"] += FY - object_pixels
    return sse, cnt


def psnr(sse, n):
    if n == 0:
        return float("nan")
    mse = sse / n
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def grab_png(stream, frame1):
    """Достаёт один кадр из потока в PNG (RGB)."""
    out = f"{QPOUT}/_vis_{frame1}_{stream.split('/')[-1]}.png"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-r", "24",
         "-i", stream, "-vf", f"select='eq(n,{frame1 - 1})'",
         "-frames:v", "1", out], check=True)
    return out


def main():
    masks, n = load_objmask(OBJMASK)
    if not n:
        raise SystemExit(f"пустая маска: {OBJMASK}")
    obj_share = float((masks > 0).mean()) * 100
    print(f"исходник: {SRC.name}, кадров: {n}")

    results = {}
    for name, stream in STREAMS.items():
        sse, cnt = stream_metrics(stream, masks, n)
        results[name] = {
            "stream": stream,
            "size": Path(stream).stat().st_size,
            "all": psnr(sse["all"], cnt["all"]),
            "obj": psnr(sse["obj"], cnt["obj"]),
            "bg": psnr(sse["bg"], cnt["bg"]),
        }

    # --- отчёт ---
    print(f"объектные пиксели: {obj_share:.1f}% кадра "
          f"(маска из треков, до сглаживания)\n")
    hdr = f"{'режим':<32}{'размер':>10}{'PSNR общ':>10}{'PSNR объекты':>14}{'PSNR фон':>10}"
    print(hdr)
    print("-" * len(hdr))
    base = None
    for name, r in results.items():
        mb = f"{r['size'] / 2**20:.2f} MB"
        print(f"{name:<32}{mb:>10}{r['all']:>10.2f}{r['obj']:>14.2f}{r['bg']:>10.2f}")
        if base is None:
            base = r
    for name, r in results.items():
        if r is base:
            continue
        d = {k: r[k] - base[k] for k in ("all", "obj", "bg")}
        print(f"\n  дельта к базлайну ({name}): общ {d['all']:+.2f}, "
              f"объекты {d['obj']:+.2f}, фон {d['bg']:+.2f} dB, "
              f"размер {(r['size'] / base['size'] - 1) * 100:+.1f}%")

    build_comparison(min(VIS_FRAME, n))


def build_comparison(frame_no):
    tracks = Path(QPOUT, "tracks.jsonl")
    if not tracks.exists():
        tracks = Path("data/tracks.jsonl")
    with tracks.open(encoding="utf-8") as track_file:
        records = (json.loads(line) for line in track_file)
        best_box = max((r for r in records if r["frame"] == frame_no),
                       key=lambda r: r["conf"], default=None)
    crops = []
    for tag, stream in STREAMS.items():
        png = grab_png(stream, frame_no)
        im = Image.open(png).convert("RGB")
        if best_box is not None:
            x1, y1, x2, y2 = (int(v) for v in best_box["bbox"])
            pad = 40
            box = (max(0, x1 - pad), max(0, y1 - pad),
                   min(W, x2 + pad), min(H, y2 + pad))
            im = im.crop(box)
        im = im.resize((im.width * 3, im.height * 3), Image.LANCZOS)
        crops.append((tag, im))
    qp_png = next((p for p in (
        f"{QPOUT}/maps_qp_map_frame{frame_no:05d}.png",        # карта LLM
        f"{QPOUT}/maps_yolo_qp_map_frame{frame_no:05d}.png",   # все объекты
        f"{QPOUT}/qp_map_frame{frame_no:05d}.png")             # старый формат
        if os.path.exists(p)), None)
    if qp_png is None:
        raise SystemExit("нет превью QP-карты в " + QPOUT)
    qp_prev = Image.open(qp_png).convert("RGB")
    qp_prev = qp_prev.resize((W * 3 // 2, H * 3 // 2), Image.NEAREST)
    crops.append(("QP map (blue=sharp)", qp_prev))

    gap, lh = 8, 24
    total_w = sum(c.width for _, c in crops) + gap * (len(crops) - 1)
    max_h = max(c.height for _, c in crops)
    from PIL import ImageDraw
    canvas = Image.new("RGB", (total_w, max_h + lh), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    x = 0
    for tag, im in crops:
        canvas.paste(im, (x, lh))
        d.text((x + 4, 5), tag, fill=(255, 255, 255))
        x += im.width + gap
    outp = f"{QPOUT}/compare_strip.png"
    canvas.save(outp)
    print(f"\nсравнение: open {outp}")


if __name__ == "__main__":
    main()
