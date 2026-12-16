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
from build_frame_viewer import build_frame_viewer

# (файл, подпись, цвет) -- отсутствующие пропускаются молча
VIDEOS = [
    ("original.mp4",      "ORIGINAL — исходник"),
    ("base_qp35.mp4",     "QP35 — равномерный базлайн"),
    ("yolo_all.mp4",      "YOLO — все объекты (conf ROI + градиент)"),
    ("semantic.mp4",      "LLM SEMANTIC — пофрейменный выбор важных"),
    ("semantic_ds.mp4",   "SEMANTIC — DeepSeek V4.1 (сцена+объекты через API)"),
    ("yolo_annotated.mp4","Разметка YOLO — все детекции на исходнике"),
    ("llm_annotated.mp4", "Выбор LLM — зелёным отмечено моделью, серым — остальное"),
    ("compare.mp4",       "Склейка панелей — всё рядом, синхронно"),
]

# превью кадра для «что видит YOLO»
SAMPLE_FRAME = 100

# гистограмма размеров: честные .264-потоки против исходного mp4
CHART_BARS = [
    ("original.mp4",   "исходник",      "#9aa3b2"),
    ("base_qp35.264",  "QP35",          "#5b9bd5"),
    ("yolo_all.264",   "YOLO conf ROI", "#e0a03c"),
    ("semantic.264",   "LLM semantic",  "#4caf7d"),
    ("semantic_ds.264", "DeepSeek V4",  "#d24fd0"),
]


def pipeline_stages(d, sample_frame=SAMPLE_FRAME):
    """Иллюстрация этапов по сохранённым трекам и разметке."""
    tr_p = d / "tracks.jsonl"
    imp_p = d / "importance.json"
    if not tr_p.exists() or not imp_p.exists():
        return ""
    imp = json.loads(imp_p.read_text(encoding="utf-8"))
    ibf = imp.get("important_by_frame", {})
    scene = imp.get("scene", {})

    # --- примеры кадров ---
    sample_frames = [sample_frame, sample_frame + 50,
                     sample_frame + 100]
    yolo_examples = {}
    for sf in sample_frames:
        objs = []
        for line in tr_p.open(encoding="utf-8"):
            r = json.loads(line)
            if int(r["frame"]) == sf:
                x1, y1, x2, y2 = r["bbox"]
                objs.append({
                    "id": int(r["id"]), "cls": r["class"],
                    "conf": float(r["conf"]),
                    "s": 100 * (x2 - x1) * (y2 - y1) / (480 * 680),
                    "bbox": [round(float(v), 1) for v in r["bbox"]],
                })
        objs.sort(key=lambda o: -o["s"])
        yolo_examples[sf] = objs

    trace = d / "llm_trace.jsonl"
    prompt_html = ""
    if trace.is_file():
        with trace.open(encoding="utf-8") as file:
            for line in file:
                event = json.loads(line)
                if event.get("stage") == "local_batch" and event.get("event") == "request":
                    prompt = html.escape(event["input"])
                    prompt_html = ("<details><summary>Промпт первого батча</summary>"
                                   f"<pre>{prompt}</pre></details>")
                    break
    llm_raw = json.dumps(dict(list(ibf.items())[:5]), ensure_ascii=False, indent=2)
    scene_raw = json.dumps(scene, ensure_ascii=False, indent=2)

    # --- логи каждого этапа ---
    all_cls = Counter()
    for line in tr_p.open(encoding="utf-8"):
        all_cls[json.loads(line)["class"]] += 1
    total_pairs = sum(len(v) for v in ibf.values())
    obj_counter = Counter()
    for v in ibf.values():
        obj_counter.update(v)

    # --- что считает метрика ---
    n_frames = imp.get("n_frames", max((int(f) for f in ibf), default=0))

    css = """
    .pstage {{ background:#1a1e26; border-radius:10px; padding:16px 18px;
              margin-top:14px; max-width:900px; border-left:4px solid #4a5568; }}
    .pstage h3 {{ margin:0 0 10px 0; font-size:14px; color:#8b93a1;
                 text-transform:uppercase; letter-spacing:.6px; }}
    .pstage pre {{ background:#111418; border-radius:6px; padding:12px;
                  font-size:12px; overflow-x:auto; color:#c8d0da;
                  border:1px solid #2a2f3a; margin:8px 0; line-height:1.5;
                  white-space:pre-wrap; word-wrap:break-word; }}
    .pstage table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    .pstage th {{ text-align:left; color:#8b93a1; padding:6px 8px;
                 border-bottom:1px solid #2a2f3a; font-size:11px; }}
    .pstage td {{ padding:6px 8px; border-bottom:1px solid #22262e; }}
    .pstage .sel {{ color:#7ddc9a; font-weight:700; }}
    .pstage .rej {{ color:#8b93a1; }}
    .scard {{ background:#1d2b22; border:1px solid #2f5c3d;
             border-radius:10px; padding:14px 18px; max-width:900px;
             margin-top:14px; }}
    .scard .badge {{ background:#2f5c3d; color:#c9f2d6;
                   border-radius:6px; padding:3px 12px;
                   font-size:15px; font-weight:600; }}
    .logline {{ font-size:13px; padding:4px 0; border-bottom:1px solid #22262e;
               color:#c8d0da; }}
    .logline .t {{ color:#e0a03c; font-weight:600; margin-right:8px; }}
    """

    def obj_table(sf):
        objs = yolo_examples[sf]
        sel_ids = set(ibf.get(str(sf), []))
        if not objs:
            return f"<p style='color:#8b93a1'>кадр {sf}: нет детекций</p>"
        rows = "".join(
            f'<tr><td>id {o["id"]}</td><td>{o["cls"]}</td>'
            f'<td>{o["conf"]:.2f}</td><td>{o["s"]:.1f}%</td>'
            f'<td>{o["bbox"]}</td>'
            f'<td class="{"sel" if o["id"] in sel_ids else "rej"}">'
            f'{"✓" if o["id"] in sel_ids else "✗"}</td></tr>'
            for o in objs)
        return (f'<table><tr><th>id</th><th>класс</th><th>conf</th>'
                f'<th>размер</th><th>bbox</th><th>LLM</th></tr>'
                + rows + "</table>")

    # --- pre-compute для избежания backslash в f-string ---
    scene_input = ("A video of " + str(n_frames) + " frames (480x680).\n"
                   "Class screen time:\n" + "\n".join(
                       f"- {k}: {v} detections"
                       for k, v in all_cls.most_common(5)))
    voting = imp.get("voting")
    voting_details = (f" · проходов {voting['passes']}, порог голосов {voting['minimum_votes']}"
                      if voting else "")
    model = html.escape(imp.get("model", "Llama-3.2-1B-Instruct-4bit").rsplit("/", 1)[-1])
    top_str = ", ".join(f"#{i} ({c}x)" for i, c in obj_counter.most_common(4))

    stages_html = f"""<style>{css}</style>

<div class="scard">
<h3 style="margin:0 0 8px 0; color:#7ddc9a; font-size:14px;
   text-transform:uppercase; letter-spacing:.6px">ЭТАП 0 · СЦЕНА: LLM РЕШИЛА ЧТО ЭТО ЗА ВИДЕО</h3>
<div style="margin:8px 0"><span class="badge">{html.escape(str(scene.get("scene_type", "?")))}</span></div>
<div class="logline"><span class="t">ВХОД</span>Пример сводки статистики YOLO и треков</div>
<pre>{html.escape(scene_input)}</pre>
<div class="logline"><span class="t">ВЫХОД</span>JSON от LLM</div>
<pre>{html.escape(scene_raw)}</pre>
</div>

<div class="pstage" style="border-left-color:#e0a03c">
<h3>ЭТАП 1 · YOLO: ДЕТЕКЦИЯ И ТРЕКИНГ</h3>
<div class="logline"><span class="t">ЛОГ</span>
  track_objects.py: YOLO11s + ByteTrack (MPS, 640px, conf≥0.35)</div>
<div class="logline"><span class="t">ВЫХОД</span>
  tracks.jsonl: {sum(all_cls.values())} детекций, {len(all_cls)} классов</div>
{''.join(f'<h4 style="color:#e0a03c;font-size:12px;margin:12px 0 4px">Кадр {sf}</h4>' + obj_table(sf) for sf in sample_frames)}
</div>

<div class="pstage" style="border-left-color:#5b9bd5">
<h3>ЭТАП 2 · LLM: РАЗМЕТКА ВАЖНЫХ ОБЪЕКТОВ</h3>
<div class="logline"><span class="t">ЛОГ</span>
  llm_perframe.py · {model} (MLX) с FSM-маской{voting_details}</div>
{prompt_html}
<div class="logline"><span class="t">ВЫХОД</span>Проверенные ID из importance.json (первые кадры из {len(ibf)})</div>
<pre>{html.escape(llm_raw)}</pre>
<div class="logline"><span class="t">ИТОГ</span>
  {len(ibf)} кадров размечено, {total_pairs} отметок, топ: {top_str}</div>
</div>

<div class="pstage" style="border-left-color:#4caf7d">
<h3>ЭТАП 3 · QP-КАРТА</h3>
<div class="logline"><span class="t">ЛОГ</span>
  make_yolo_qp_maps.py: conf-based ROI + EMA 0.4 + градиент |ΔQP|≤5</div>
<table>
<tr><th>зона</th><th>QP</th><th>почему</th></tr>
<tr><td>объект conf≥0.9</td><td>27</td><td>выбран LLM, максимальная уверенность</td></tr>
<tr><td>объект conf~0.6</td><td>31</td><td>выбран LLM, средняя</td></tr>
<tr><td>объект conf≤0.35</td><td>35</td><td>выбран LLM, порог</td></tr>
<tr><td>окружение</td><td>28–44</td><td>градиент (соседние блоки ≤5 QP)</td></tr>
<tr><td>невыбранный / фон</td><td>45</td><td>LLM отвергла или нет детекции</td></tr>
</table>
</div>

<div class="pstage" style="border-left-color:#d24fd0">
<h3>ЭТАП 4 · КОДИРОВАНИЕ</h3>
<div class="logline"><span class="t">ЛОГ</span>
  x264_qpmap_perframe: CQP, AQ=off, per-MB QP через pic.prop.qp_map</div>
<div class="logline"><span class="t">ПОТОКИ</span>
  base_qp35.264 (равномерный) · yolo_all.264 (все объекты) · semantic.264 (выбор LLM)</div>
</div>

<div class="pstage" style="border-left-color:#9aa3b2">
<h3>ЭТАП 5 · МЕТРИКИ</h3>
<div class="logline"><span class="t">ЛОГ</span>
  compare_semantic.py: PSNR по трём регионам (весь кадр / объекты / фон)</div>
<div class="logline"><span class="t">ЧИСЛА</span>
  {sum(all_cls.values())} детекций → {total_pairs} отметок LLM → 3 потока</div>
</div>"""
    return stages_html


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
    # сцена и выбор DeepSeek V4.1 (если прогоняли через API)
    ds_p = d / "importance_ds.json"
    if ds_p.exists():
        ds = json.loads(ds_p.read_text(encoding="utf-8"))
        ds_scene = ds.get("scene", {})
        pairs = sum(len(v) for v in ds.get("important_by_frame",
                                           {}).values())
        parts.append('<div class="stat" style="margin-top:10px;'
                     'border-top:1px solid #2f5c3d;padding-top:8px">'
                     f'🤖 DeepSeek V4.1 (API): [{html.escape(str(ds_scene.get("scene_type", "?")))}] '
                     f'{html.escape(str(ds_scene.get("summary", "")))[:120]}'
                     f' · отметок: {pairs}</div>')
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
    frame_viewer = build_frame_viewer(d)
    frame_link = ('<p><a href="frames.html">Выбрать кадр и посмотреть разметку</a></p>'
                  if frame_viewer else "")
    links = []
    for fn, cap in [("importance.json", "выбор LLM по кадрам"),
                    ("tracks.jsonl", "треки YOLO"),
                    ("pipeline.log", "журнал этапов"),
                    ("llm_trace.jsonl", "фактические запросы и ответы LLM"),
                    ("llm_ds_trace.jsonl", "запросы и ответы эксперимента DeepSeek"),
                    ("metrics.log", "отчёт PSNR")]:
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
{frame_link}
{links_html}
{llm_card(d)}
{pipeline_stages(d)}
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
