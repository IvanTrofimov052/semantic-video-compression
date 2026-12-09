#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTML-галерея по одному видео: все потоки + разметки YOLO/LLM в одном
файле (gallery.html). Видео открываются штатным <video>-плеером.

Запуск:
    python3 build_gallery.py --dir out/videos/<имя> [--log <имя>.log]
"""
import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path

# (файл, подпись, цвет) -- отсутствующие пропускаются молча
VIDEOS = [
    ("original.mp4",      "ORIGINAL — исходник"),
    ("base_qp35.mp4",     "QP35 — равномерный базлайн"),
    ("yolo_all.mp4",      "YOLO — все объекты (conf ROI + градиент)"),
    ("semantic.mp4",      "LLM SEMANTIC — пофрейменный выбор важных"),
    ("yolo_annotated.mp4","Разметка YOLO — все детекции на исходнике"),
    ("llm_annotated.mp4", "Выбор LLM — зелёным отмечено моделью, серым — остальное"),
    ("compare.mp4",       "Склейка панелей — всё рядом, синхронно"),
]

# гистограмма размеров: честные .264-потоки против исходного mp4
CHART_BARS = [
    ("original.mp4",   "исходник",      "#9aa3b2"),
    ("base_qp35.264",  "QP35",          "#5b9bd5"),
    ("yolo_all.264",   "YOLO conf ROI", "#e0a03c"),
    ("semantic.264",   "LLM semantic",  "#4caf7d"),
]


def llm_card(d):
    """Суждение LLM: что это за видео + что выбрано по кадрам."""
    imp_p = d / "importance.json"
    if not imp_p.exists():
        return ""
    imp = json.loads(imp_p.read_text(encoding="utf-8"))
    scene = imp.get("scene", {})
    parts = ['<span class="badge">'
             + html.escape(str(scene.get("scene_type", "?"))) + "</span>"
             '<span class="quote">«'
             + html.escape(str(scene.get("summary", ""))) + "»</span>"]
    if "important_by_frame" in imp:
        ibf = imp["important_by_frame"]
        n_pairs = sum(len(v) for v in ibf.values())
        parts.append(f'<div class="stat">по кадрам: размечено {len(ibf)} '
                     f'кадров, {n_pairs} отметок</div>')
        cnt = Counter()
        for v in ibf.values():
            cnt.update(v)
        top = ", ".join(f"#{i} ({c}×)" for i, c in cnt.most_common(6))
        parts.append(f'<div class="stat">топ объектов: {top}</div>')
    elif "important" in imp:
        parts.append(f'<div class="stat">треков выбрано: '
                     f'{len(imp["important"])} (режим per-track)</div>')
    return ('<div class="llmcard"><div class="llmttl">СЦЕНА · '
            'СУЖДЕНИЕ LLM</div>'
            '<div style="margin-top:8px">' + "<br>".join(parts)
            + "</div></div>")


def size_chart(d):
    """Гистограмма размеров потоков (бары = доля от исходника)."""
    rows = [(label, (d / fn).stat().st_size, color)
            for fn, label, color in CHART_BARS if (d / fn).exists()]
    if not rows:
        return ""
    orig = next((s for label, s, _ in rows if label == "исходник"), None)
    mx = orig if orig else max(s for _, s, _ in rows)
    out = ['<h2>Размеры потоков</h2>', '<div class="chart">']
    for label, s, color in rows:
        pct = 100.0 * s / mx
        out.append(
            f'<div class="crow"><div class="clabel">{label}</div>'
            f'<div class="cbarbg"><div class="cbar" '
            f'style="width:{pct:.1f}%;background:{color}"></div></div>'
            f'<div class="cval">{s / 2**20:.2f} MB · {pct:.0f}%</div></div>')
    out.append("</div>")
    return "".join(out)


def metrics_from_log(log_path):
    """Таблица 'режим / размер / PSNR' из лога прогона."""
    if not log_path or not Path(log_path).exists():
        return ""
    lines = Path(log_path).read_text(encoding="utf-8",
                                     errors="ignore").splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("режим"):
            block = "\n".join(lines[i:i + 12]).rstrip()
            return ("<h2>Метрики</h2><pre>"
                    + html.escape(block) + "</pre>")
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="каталог результатов")
    ap.add_argument("--log", default=None, help="лог прогона (таблица метрик)")
    a = ap.parse_args()
    d = Path(a.dir)
    title = d.name

    cards, sizes = [], []
    for fn, cap in VIDEOS:
        p = d / fn
        if not p.exists():
            continue
        mb = p.stat().st_size / 2**20
        sizes.append(f"{cap}: {mb:.1f} MB")
        cards.append(
            '<div class="card"><video src="' + fn + '" controls '
            'preload="metadata"></video>'
            '<div class="cap">' + html.escape(cap) + '</div>'
            f'<div class="sz">{mb:.1f} MB</div></div>')

    metrics = metrics_from_log(a.log)
    links = []
    for fn, cap in [("importance.json", "выбор LLM по кадрам"),
                    ("tracks.jsonl", "треки YOLO")]:
        if (d / fn).exists():
            links.append(f'<a href="{fn}">{cap}</a>')
    links_html = ("<p>Данные: " + " · ".join(links) + "</p>") if links else ""

    page = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>{html.escape(title)} — семантическое сжатие</title>
<style>
 body {{ background:#16181d; color:#dfe3ea; margin:24px;
        font-family:-apple-system,'Helvetica Neue',sans-serif; }}
 h1 {{ font-size:22px; margin-bottom:4px; }}
 h2 {{ font-size:16px; margin-top:30px; }}
 .sub {{ color:#8b93a1; font-size:13px; max-width:900px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
          gap:18px; margin-top:18px; }}
 .card {{ background:#22262e; border-radius:10px; padding:10px; }}
 video {{ width:100%; background:#000; border-radius:6px; }}
 .cap {{ font-size:13px; margin-top:8px; font-weight:600; }}
 .sz {{ font-size:12px; color:#8b93a1; }}
 pre {{ background:#22262e; padding:12px; border-radius:8px; font-size:12px;
        overflow-x:auto; }}
 .chart {{ max-width:900px; }}
 .llmcard {{ background:#1d2b22; border:1px solid #2f5c3d; border-radius:10px;
            padding:12px 16px; max-width:900px; margin-top:14px; }}
 .llmttl {{ color:#7ddc9a; font-size:13px; font-weight:700; letter-spacing:.4px; }}
 .badge {{ background:#2f5c3d; color:#c9f2d6; border-radius:6px; padding:2px 10px;
          font-size:13px; font-weight:600; margin-right:10px; }}
 .quote {{ font-size:15px; }}
 .stat {{ color:#9fb8a8; font-size:13px; margin-top:6px; }}
 .crow {{ display:flex; align-items:center; gap:10px; margin:6px 0; }}
 .clabel {{ width:170px; font-size:13px; text-align:right; }}
 .cbarbg {{ flex:1; background:#22262e; border-radius:5px; height:18px; }}
 .cbar {{ height:100%; border-radius:5px; min-width:2px; }}
 .cval {{ width:120px; font-size:12px; color:#8b93a1; }}
 a {{ color:#7ab7ff; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="sub">{html.escape(" · ".join(sizes))}</div>
{links_html}
{llm_card(d)}
{size_chart(d)}
<div class="grid">
{chr(10).join(cards)}
</div>
{metrics}
</body></html>"""

    out = d / "gallery.html"
    out.write_text(page, encoding="utf-8")
    print(f"галерея: {len(cards)} видео -> {out}")


if __name__ == "__main__":
    main()
