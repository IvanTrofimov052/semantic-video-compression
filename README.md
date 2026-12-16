# Семантическое сжатие видео

Проект сохраняет больше деталей в важных областях кадра. YOLO и ByteTrack
находят и отслеживают объекты, локальная Llama выбирает их для приоритетного
кодирования, а x264 получает отдельную QP-карту для каждого кадра. Пайплайн
сравнивает равномерный QP35, приоритет всех объектов YOLO и приоритет объектов,
выбранных LLM.

## Структура

- [yolo_qp](yolo_qp/README.md) — пайплайн, HTML-галерея, журналы и расчёт PSNR.
- [qp_map_lab](qp_map_lab/) — эксперименты с QP-картами, патч x264 и энкодер на C.
- [test_local_llm](test_local_llm/README.md) — эксперименты с локальными LLM.
- [test_clip](test_clip/) — эксперименты с CLIP.

## Подготовка

Понадобятся Python 3, FFmpeg с `ffprobe` и энкодером `libx264`, компилятор C,
`make` и Git. На Apple Silicon локальная Llama запускается через MLX.

Из корня репозитория подготовьте окружения:

```bash
python3 -m venv yolo_qp/venv
yolo_qp/venv/bin/python -m pip install ultralytics lap psutil numpy Pillow

python3 -m venv test_local_llm/.venv
test_local_llm/.venv/bin/python -m pip install mlx-lm
```

Энкодер использует x264 с [патчем QP-карт](qp_map_lab/x264-qpmap.patch).
Для свежего клона соберите его из фиксированной версии x264:

```bash
git clone https://code.videolan.org/videolan/x264.git x264-qpmap
git -C x264-qpmap checkout --detach 0480cb05fa188d37ae87e8f4fd8f1aea3711f7ee
git -C x264-qpmap apply ../qp_map_lab/x264-qpmap.patch
(cd x264-qpmap && ./configure --enable-static --disable-opencl && make -j4)
cc -O2 -I x264-qpmap qp_map_lab/c/x264_qpmap_perframe.c \
  x264-qpmap/libx264.a -lm -lpthread -o qp_map_lab/c/x264_qpmap_perframe
```

Если x264 уже содержит этот патч, начните со сборки библиотеки и утилиты на C.

## Запуск

Поместите исходное видео и веса YOLO11s в `yolo_qp/data/`. Путь к весам —
`yolo_qp/data/yolo11s.pt`. Укажите входной файл и каталог результатов:

```bash
cd yolo_qp
bash encode_semantic.sh data/input.mp4 out/videos/input
```

По умолчанию описание сцены строится через DeepSeek в OpenCode. Для
локального прогона передайте готовое описание сцены:

```bash
LLM_SCENE_JSON=/path/to/scene.json bash encode_semantic.sh data/input.mp4 out/videos/input
```

Файл сцены содержит поля `scene_type` и `summary`. Также подходит
`importance.json` от предыдущего прогона. С флагом `LLM_SELECT=0` приоритет
получают все объекты YOLO.

Откройте `gallery.html` в каталоге результата. Там есть видео, метрики и
ссылка на `frames.html` с покадровыми детекциями, ответами LLM и QP-картами.
Исходные видео, веса и результаты прогонов хранятся локально.

Проверки логики разметки из корня репозитория:

```bash
python3 -m unittest discover -s yolo_qp -p 'test_*.py'
```
