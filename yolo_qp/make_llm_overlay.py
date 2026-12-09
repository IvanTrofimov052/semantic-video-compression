#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Видео с разметкой выбора LLM: на исходные кадры наносятся ВСЕ боксы YOLO
(тусклым серым) и выбранные LLM объекты (ярко-зелёным, толще).

Запуск (из yolo_qp, внутри пайплайна -- пока data/frames актуальны):
    python3 make_llm_overlay.py --w 480 --h 680 [--fps 24] \
        --tracks data/tracks.jsonl --importance data/importance.json \
        --out out/qp/llm_annotated.mp4
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=680)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--tracks", default="data/tracks.jsonl")
    ap.add_argument("--importance", default="data/importance.json")
    ap.add_argument("--frames-dir", default="data/frames")
    ap.add_argument("--out", required=True, help="итоговый mp4")
    a = ap.parse_args()

    jpgs = sorted(Path(a.frames_dir).glob("frame_*.jpg"))
    if not jpgs:
        print(f"ERROR: нет кадров в {a.frames_dir}", file=sys.stderr)
        return 1

    imp = json.loads(Path(a.importance).read_text(encoding="utf-8"))
    if "important_by_frame" in imp:          # пофрейменный выбор (llm_perframe)
        per_frame = {int(k): {int(i) for i in v}
                     for k, v in imp["important_by_frame"].items()}
        sel_ids = None
    else:                                    # старый формат: трек целиком
        per_frame = None
        sel_ids = set(imp["important"])

    boxes = defaultdict(list)
    for line in Path(a.tracks).open(encoding="utf-8"):
        r = json.loads(line)
        boxes[int(r["frame"])].append((int(r["id"]), r["bbox"]))

    tmp = Path(tempfile.mkdtemp(prefix="llm_annot_"))
    n_sel = 0
    for jpg in jpgs:
        fno = int(jpg.stem.split("_")[1])
        im = Image.open(jpg).convert("RGB")
        d = ImageDraw.Draw(im)
        for oid, bb in boxes.get(fno, []):
            if sel_ids is not None:
                sel = oid in sel_ids
            else:
                sel = fno in per_frame and oid in per_frame[fno]
            if sel:
                n_sel += 1
                d.rectangle([int(v) for v in bb], outline=(0, 255, 0), width=3)
            else:
                d.rectangle([int(v) for v in bb], outline=(130, 130, 130),
                            width=1)
        im.save(tmp / jpg.name, quality=90)

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-framerate", str(a.fps), "-i", str(tmp / "frame_%05d.jpg"),
         "-frames:v", str(len(jpgs)),
         "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
        check=True)
    shutil.rmtree(tmp)
    print(f"llm-разметка: {n_sel} выделений (зелёных) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
