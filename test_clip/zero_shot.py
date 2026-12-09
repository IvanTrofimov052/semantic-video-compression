"""Zero-shot классификация изображений с помощью OpenAI CLIP.

Пример:
    .venv/bin/python zero_shot.py data/skateboarding_t20s.jpg
    .venv/bin/python zero_shot.py "../yolo_qp/data/frames/*.jpg" --top 3
"""

import argparse
import glob
import hashlib
import io
import time
import urllib.request

import clip
# _MODELS и _transform не входят в публичный API пакета, но нужны для загрузки весов в память.
from clip.clip import _MODELS, _transform
import torch
from PIL import Image
from tqdm import tqdm

# Кандидаты, среди которых модель делает выбор. Кроме скейтбординга здесь
# близкие виды спорта и похожие сцены, чтобы ошибку было видно.
LABELS = [
    "a person skateboarding",
    "a person riding a BMX bike",
    "a person riding a scooter",
    "a person roller skating",
    "a person snowboarding",
    "a person surfing",
    "a person skiing",
    "a person riding a bicycle",
    "a person running",
    "a person jumping",
    "a crowd of people watching",
    "a close-up of a skateboard",
    "an empty skatepark",
    "a city street",
    "a mountain landscape",
    "a beach",
    "a dog",
    "a cat",
    "a plate of food",
    "an indoor scene",
]

# Усреднение по нескольким шаблонам снижает чувствительность к формулировке.
TEMPLATES = [
    "a photo of {}.",
    "a blurry photo of {}.",
    "a close-up photo of {}.",
    "a video frame of {}.",
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def load_in_memory(name, device):
    """То же самое, что clip.load(name), но веса скачиваются в оперативную
    память, а не в ~/.cache/clip (~350 МБ)."""
    url = _MODELS[name]
    expected_sha256 = url.split("/")[-2]

    weights = io.BytesIO()
    with urllib.request.urlopen(url) as response, tqdm(
        total=int(response.headers["Content-Length"]), unit="B", unit_scale=True, ncols=80
    ) as progress:
        while chunk := response.read(1 << 20):
            weights.write(chunk)
            progress.update(len(chunk))

    if hashlib.sha256(weights.getvalue()).hexdigest() != expected_sha256:
        raise RuntimeError("SHA256 скачанных весов не совпадает с ожидаемым")

    weights.seek(0)
    try:
        state_dict = torch.jit.load(weights, map_location="cpu").eval().state_dict()
    except RuntimeError:
        weights.seek(0)
        state_dict = torch.load(weights, map_location="cpu")

    model = clip.model.build_model(state_dict).to(device)
    if str(device) == "cpu":
        model.float()
    return model, _transform(model.visual.input_resolution)


def expand_images(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(p for p in glob.glob(pattern) if p.lower().endswith(IMAGE_EXTENSIONS))
        if not matches:
            raise SystemExit(f"Изображения не найдены: {pattern}")
        paths.extend(matches)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("images", nargs="+", help="файлы или glob-шаблоны")
    parser.add_argument("--model", default="ViT-B/32", choices=clip.available_models())
    parser.add_argument("--top", type=int, default=5, help="сколько лучших меток выводить")
    parser.add_argument("--device", default="cpu", help="cpu или mps")
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="скачивать веса в оперативную память, не записывая в ~/.cache/clip",
    )
    args = parser.parse_args()

    started = time.time()
    if args.in_memory:
        model, preprocess = load_in_memory(args.model, args.device)
    else:
        model, preprocess = clip.load(args.model, device=args.device)
    print(f"{args.model}: загрузка за {time.time() - started:.1f} с, устройство {args.device}")

    with torch.no_grad():
        text = torch.cat(
            [clip.tokenize(template.format(label)) for label in LABELS for template in TEMPLATES]
        ).to(args.device)
        text_features = model.encode_text(text).reshape(len(LABELS), len(TEMPLATES), -1).mean(dim=1)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    for path in expand_images(args.images):
        image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(args.device)
        started = time.time()
        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]
        elapsed = time.time() - started

        print(f"\n{path} (инференс {elapsed * 1000:.0f} мс)")
        for index in probs.topk(min(args.top, len(LABELS))).indices.tolist():
            print(f"  {probs[index].item():6.1%}  {LABELS[index]}")


if __name__ == "__main__":
    main()
