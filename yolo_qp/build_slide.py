#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ОДИН сайт со всеми результатами: вкладка на каждое видео -- суждение
LLM (что за видео она решила и что выбрала по кадрам) + все потоки +
разметки YOLO/LLM + метрики.

Запуск (из yolo_qp):
    python3 build_slide.py [--root out/videos] [--out out/videos/index.html]
"""
import argparse
import html
from pathlib import Path

from build_gallery import llm_card, size_chart

VIDEOS = [
    ("original.mp4",       "ORIGINAL — исходник"),
    ("base_qp35.mp4",      "QP35 — равномерный базлайн"),
    ("yolo_all.mp4",       "YOLO — все объекты (conf ROI)"),
    ("semantic.mp4",       "LLM SEMANTIC — пофрейменный выбор"),
    ("yolo_annotated.mp4", "Разметка YOLO — все детекции"),
    ("llm_annotated.mp4",  "Выбор LLM — зелёным выбранное"),
    ("compare.mp4",       "Склейка панелей"),
]

CSS = """
 body { background:#16181d; color:#dfe3ea; margin:28px;
        font-family:-apple-system,'Helvetica Neue',sans-serif; }
 h1 { font-size:24px; }
 .sub { color:#8b93a1; font-size:13px; }
 h2 { font-size:18px; margin:38px 0 10px; }
 video { width:100%; background:#000; border-radius:6px; }
 .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr));
         gap:16px; margin-top:14px; }
 .card { background:#22262e; border-radius:10px; padding:10px; }
 .cap { font-size:13px; margin-top:8px; font-weight:600; }
 .sz { font-size:12px; color:#8b93a1; }
 .llmcard { background:#1d2b22; border:1px solid #2f5c3d; border-radius:10px;
            padding:12px 16px; max-width:900px; }
 .tabs { display:flex; flex-wrap:wrap; gap:8px; margin:20px 0 6px; }
 .tabbtn { background:#22262e; color:#dfe3ea; border:1px solid #333945;
           border-radius:8px; padding:8px 16px; font-size:14px; cursor:pointer; }
 .tabbtn:hover { background:#2a2f39; }
 .tabbtn.active { background:#37475f; border-color:#5b9bd5; font-weight:600; }
 .tabpane[hidden] { display:none; } .llmttl { color:#7ddc9a; font-size:13px; font-weight:700; letter-spacing:.4px; }
 .badge { background:#2f5c3d; color:#c9f2d6; border-radius:6px; padding:2px 10px;
          font-size:13px; font-weight:600; margin-right:10px; }
 .quote { font-size:15px; }
 .stat { color:#9fb8a8; font-size:13px; margin-top:6px; }
 pre { background:#22262e; padding:12px; border-radius:8px; font-size:12px;
       overflow-x:auto; max-width:900px; }
 .chart { max-width:900px; margin-top:10px; }
 .crow { display:flex; align-items:center; gap:10px; margin:6px 0; }
 .clabel { width:170px; font-size:13px; text-align:right; }
 .cbarbg { flex:1; background:#22262e; border-radius:5px; height:18px; }
 .cbar { height:100%; border-radius:5px; min-width:2px; }
 .cval { width:120px; font-size:12px; color:#8b93a1; }
 a { color:#7ab7ff; }
"""


def metrics_block(d):
    """Таблица 'режим / размер / PSNR' из лога прогона."""
    log = d.parent / (d.name + ".log")
    if not log.exists():
        return ""
    lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("режим"):
            return ("<pre>" + html.escape("\n".join(lines[i:i + 12]).rstrip())
                    + "</pre>")
    return ""


def section(d):
    cards = []
    for fn, cap in VIDEOS:
        p = d / fn
        if not p.exists():
            continue
        mb = p.stat().st_size / 2**20
        cards.append(
            f'<div class="card"><video src="{d.name}/{fn}" controls '
            'preload="metadata"></video>'
            f'<div class="cap">{cap}</div><div class="sz">{mb:.1f} MB</div></div>')
    if not cards:
        return ""
    return (
        f"<h2>{html.escape(d.name)}</h2>"
        + llm_card(d)
        + size_chart(d)
        + '<div class="grid">' + "\n".join(cards) + "</div>"
        + metrics_block(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="out/videos")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "index.html"

    dirs = sorted((p for p in root.iterdir()
                   if p.is_dir() and (p / "base_qp35.mp4").exists()))
    secs = [section(d) for d in dirs]
    dirs = [d for d, s in zip(dirs, secs) if s]
    secs = [s for s in secs if s]
    n_videos = sum(s.count('<video') for s in secs)

    names = [d.name.replace("_480x680", "") for d in dirs]
    buttons = "".join(
        f'<button class="tabbtn{" active" if i == 0 else ""}" '
        f'onclick="show({i})">{html.escape(n)}</button>'
        for i, n in enumerate(names))
    panes = "".join(
        f'<div class="tabpane" id="pane{i}"'
        + ('' if i == 0 else ' hidden') + f'>{s}</div>'
        for i, s in enumerate(secs))

    page = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Семантическое сжатие видео — результаты</title>
<style>{CSS}</style></head><body>
<h1>Семантическое сжатие видео — все результаты на одном сайте</h1>
<div class="sub">{len(secs)} видео (вкладки) · {n_videos} потоков ·
Llama-3.2-1B (MLX): глобальная сцена по YOLO → пофрейменная разметка
(FSM-маска, 100% ответов) · QP объектов по conf (confidence-based ROI) ·
градиент |ΔQP|≤5 · фон QP45</div>
<div class="tabs">{buttons}</div>
{panes}
<script>
function show(i) {{
  document.querySelectorAll('.tabbtn').forEach(
    (b, j) => b.classList.toggle('active', j === i));
  document.querySelectorAll('.tabpane').forEach(
    (p, j) => p.hidden = (j !== i));
}}
</script>
</body></html>"""
    out.write_text(page, encoding="utf-8")
    print(f"сайт: {len(secs)} вкладок, {n_videos} потоков -> {out}")


if __name__ == "__main__":
    main()
