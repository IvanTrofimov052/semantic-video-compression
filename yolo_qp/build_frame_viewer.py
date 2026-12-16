"""Собирает автономную HTML-страницу просмотра кадров из артефактов прогона."""

import base64
import html
import json
import struct
import subprocess
from collections import defaultdict
from pathlib import Path


STREAMS = (
    ("original", "Оригинал", "original.mp4"),
    ("baseline", "Базлайн QP35", "base_qp35.mp4"),
    ("yolo", "Все объекты YOLO", "yolo_all.mp4"),
    ("semantic", "Выбор LLM", "semantic.mp4"),
)
MAPS = (
    ("yolo", "Все объекты YOLO", "maps_yolo.bin"),
    ("semantic", "Выбор LLM", "maps.bin"),
)


def video_frames(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp_time:stream=width,height:"
         "format=start_time", "-of", "json", str(path)],
        capture_output=True, check=True, text=True,
    )
    info = json.loads(probe.stdout)
    start = float(info["format"].get("start_time", 0))
    times = [round(float(frame["best_effort_timestamp_time"]) - start, 6)
             for frame in info["frames"]]
    stream = info["streams"][0]
    return stream["width"], stream["height"], times


def read_tracks(path):
    tracks = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            tracks[item["frame"]].append(item)
    return tracks


def read_importance(path, tracks):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    by_frame = data.get("important_by_frame")
    if by_frame is None:
        selected = set(data["important"])
        by_frame = {
            frame: [row["id"] for row in rows if row["id"] in selected]
            for frame, rows in tracks.items()
        }
    return {"by_frame": by_frame, "scene": data.get("scene", {}),
            "model": data.get("model", ""), "replayed_votes": data.get("replayed_votes", False)}


def read_batches(path):
    """Сохраняет фактический запрос и ответ каждого прохода и итог голосования."""
    batches = {}
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            for line in file:
                event = json.loads(line)
                if event["stage"] != "local_batch":
                    continue
                frames = tuple(event["frames"])
                kind = event["event"]
                vote = event.get("vote", 1)
                if kind == "request":
                    batch = batches.setdefault(frames, {"frames": frames, "runs": {}})
                    batch["runs"][vote] = {"number": vote, "prompt": event["input"]}
                elif kind == "response" and vote in batches.get(frames, {}).get("runs", {}):
                    batches[frames]["runs"][vote]["response"] = event["output"]
                elif kind == "consensus" and frames in batches:
                    batches[frames]["voting"] = {
                        key: event[key] for key in ("votes_by_frame", "passes", "minimum_votes")
                    }
                    batches[frames]["voting"]["held_by_frame"] = event.get("held_by_frame", {})
    for batch in batches.values():
        runs = list(batch["runs"].values())
        batch["prompt"] = runs[0]["prompt"]
        for run in runs:
            if run["prompt"] == batch["prompt"]:
                del run["prompt"]
        batch["runs"] = runs
    return list(batches.values())


def read_map(path):
    with path.open("rb") as file:
        frames, columns, rows = struct.unpack("=iii", file.read(12))
        values = file.read()
    if min(frames, columns, rows) <= 0 or len(values) != frames * columns * rows:
        raise ValueError(f"Некорректный размер QP-карты в {path}")
    return {"frames": frames, "columns": columns, "rows": rows,
            "values": base64.b64encode(values).decode("ascii")}


def build_frame_viewer(directory):
    if not (directory / "original.mp4").is_file() or not (directory / "tracks.jsonl").is_file():
        return None

    width, height, times = video_frames(directory / "original.mp4")
    if not times:
        raise ValueError(f"Нет кадров в {directory / 'original.mp4'}")

    streams = []
    for key, label, name in STREAMS:
        path = directory / name
        if path.is_file():
            stream_times = times if key == "original" else video_frames(path)[2]
            streams.append({"id": key, "label": label, "file": name, "times": stream_times})

    tracks = read_tracks(directory / "tracks.jsonl")
    qp_maps = [{"id": key, "label": label, **read_map(directory / name)}
               for key, label, name in MAPS if (directory / name).is_file()]
    data = {"width": width, "height": height, "streams": streams, "tracks": tracks,
            "importance": read_importance(directory / "importance.json", tracks),
            "batches": read_batches(directory / "llm_trace.jsonl"), "maps": qp_maps}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("frame_viewer.html").read_text(encoding="utf-8")
    page = template.replace("{{TITLE}}", html.escape(directory.name)).replace("{{DATA}}", payload)
    out = directory / "frames.html"
    out.write_text(page, encoding="utf-8")
    print(f"Просмотр {len(times)} кадров → {out}")
    return out
