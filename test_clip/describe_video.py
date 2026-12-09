"""Описание видео по нескольким кадрам с помощью vision-модели из LM Studio.

Модель должна быть загружена в LM Studio, например:
    lms server start
    lms load qwen3-vl-2b-instruct --yes

Пример:
    .venv/bin/python describe_video.py ~/Desktop/videos/skateboarding_06m51s_480x680.mp4
"""

import argparse
import base64
import json
import time
import urllib.error
import urllib.request

import cv2

LMSTUDIO_URL = "http://localhost:1235/v1/chat/completions"
MODEL = "qwen3-vl-2b-instruct"
PROMPT = "What is this video about? Answer in 2-3 sentences."


def sample_frames(path, every):
    """Возвращает кадры видео, взятые с заданным интервалом в секундах."""
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps * every))
    frames, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            frames.append(frame)
        index += 1
    capture.release()
    return frames


def to_data_url(frame):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video")
    parser.add_argument("--model", default=MODEL, help="идентификатор модели в LM Studio")
    parser.add_argument("--every", type=float, default=10, help="интервал между кадрами в секундах")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    frames = sample_frames(args.video, args.every)
    if not frames:
        raise SystemExit(f"Не удалось прочитать кадры из {args.video}")

    content = [{"type": "text", "text": args.prompt}]
    content += [{"type": "image_url", "image_url": {"url": to_data_url(frame)}} for frame in frames]
    request = urllib.request.Request(
        LMSTUDIO_URL,
        data=json.dumps(
            {
                "model": args.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )

    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"LM Studio вернул ошибку {error.code}: {error.read().decode()[:500]}")
    elapsed = time.time() - started

    usage = answer["usage"]
    print(f"Модель: {answer['model']}")
    print(f"Кадров отправлено: {len(frames)} (каждые {args.every:g} с)")
    print(f"Запрос: {usage['prompt_tokens']} ток., ответ: {usage['completion_tokens']} ток., время: {elapsed:.1f} с")
    print(f"\n{answer['choices'][0]['message']['content'].strip()}")


if __name__ == "__main__":
    main()
