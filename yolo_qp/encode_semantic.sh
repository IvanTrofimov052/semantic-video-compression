#!/bin/bash
# Полный пайплайн семантического сжатия:
#   видео -> кадры -> YOLO+трекинг -> LLM (важные объекты по кадрам) -> QP-карты -> x264 -> mp4
#
# Запуск из yolo_qp:  bash encode_semantic.sh [data/видео.mp4] [каталог_результатов]
#   без аргумента берётся самый свежий .mp4 из data/
#   каталог результатов: 2-й аргумент, env QPOUT или по умолчанию out/qp
# Кодирование -- в нативном разрешении исходника (без кропа и масштаба).
# Требует: venv с ultralytics, qp_map_lab и x264-qpmap (родительская папка)
set -e

FPS=24
QPOUT="${2:-${QPOUT:-out/qp}}"   # куда сохранять: аргумент | env QPOUT | out/qp
ENC="../qp_map_lab/c/x264_qpmap_perframe"        # энкодер с покадровыми QP-картами

SRC="${1:-$(ls -t data/*.mp4 2>/dev/null | head -1)}"
[ -f "$SRC" ] || { echo "нет исходника: $SRC"; exit 1; }

# --- параметры источника: нативное разрешение W x H, число кадров ---
read -r W H < <(ffprobe -v error -select_streams v:0 \
    -show_entries stream=width,height -of csv=p=0 "$SRC" | tr ',' ' ')
FRAMES=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames \
    -of csv=p=0 "$SRC")
if [ -z "$FRAMES" ] || [ "$FRAMES" = "N/A" ]; then
    FRAMES=$(ffprobe -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$SRC")
fi
echo "исходник: $SRC (нативное ${W}x${H}, кадров $FRAMES)"
echo "результаты: $QPOUT"

# --- чистим артефакты прошлых прогонов (иначе докатка подхватит чужие кадры) ---
rm -rf out/frames_annotated out/frames_tracked "$QPOUT"
rm -f data/tracks.jsonl data/frames/frame_*.jpg out/*.mp4
mkdir -p data/frames "$QPOUT" out

# --- 1) кадры JPEG в нативном разрешении ---
ffmpeg -y -loglevel error -i "$SRC" -q:v 2 data/frames/frame_%05d.jpg

# --- 2) YOLO + ByteTrack: боксы с устойчивыми id -> data/tracks.jsonl ---
./venv/bin/python track_objects.py
cp data/tracks.jsonl "$QPOUT/tracks.jsonl"   # треки -- к результатам

# --- 3) видео-выходы: исходник (нативное разрешение) + трекинг ---
ffmpeg -y -loglevel error -i "$SRC" -c:v libx264 -preset medium \
    -crf 20 -pix_fmt yuv420p -movflags +faststart out/source_${W}x${H}.mp4
if compgen -G "out/frames_tracked/frame_*.jpg" > /dev/null; then
    ffmpeg -y -loglevel error -framerate $FPS -i out/frames_tracked/frame_%05d.jpg \
        -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart \
        out/tracked_${W}x${H}.mp4
fi

# --- 4) локальная LLM (MLX): (1) глобальный разбор YOLO всех кадров ->
#     «что за видео»; (2) пофрейменная разметка важных объектов ->
#     data/importance.json. LLM_SELECT=0 -- этап выключить (все объекты
#     важны); MLX_PY -- путь к venv с mlx-lm ---
IMPARGS=""; SEM_LABEL="uniform"
if [ "${LLM_SELECT:-1}" = "1" ]; then
    MLX_PY="${MLX_PY:-../test_local_llm/.venv/bin/python}"
    [ -x "$MLX_PY" ] || { echo "нет MLX-окружения: $MLX_PY (LLM_SELECT=0 отключает этап)"; exit 1; }
    "$MLX_PY" llm_perframe.py --w "$W" --h "$H" --out data/importance.json
    cp data/importance.json "$QPOUT/importance.json"   # выбор LLM -- к результатам
    IMPARGS="--importance data/importance.json"
    SEM_LABEL="LLM-select"
fi

# --- 4c) видео выбора LLM: на исходные кадры серым -- все боксы YOLO,
#     зелёным -- выбранные моделью объекты ---
if [ -n "$IMPARGS" ]; then
    python3 make_llm_overlay.py --w "$W" --h "$H" --fps $FPS \
        --tracks data/tracks.jsonl --importance data/importance.json \
        --out "$QPOUT/llm_annotated.mp4"
fi

# --- 5) QP-карты: (а) все объекты YOLO -- confidence-based ROI (QP
#     линейно от 27 при conf>=0.9 до 35 при conf=пороге трекера), вокруг
#     объектов градиент: соседние блоки отличаются по QP не более чем
#     на 5 (--max-step), объекты не размываются; (б) выбор LLM -- те же
#     QP по conf, но только важные треки ---
python3 make_yolo_qp_maps.py --bg 45 --obj 27 --obj-soft 35 --max-step 5 \
    --smooth 0.4 --w "$W" --h "$H" --out "$QPOUT/maps_yolo.bin"
NAMES=(yolo_all); MAPS=("$QPOUT/maps_yolo.bin")
if [ -n "$IMPARGS" ]; then
    python3 make_yolo_qp_maps.py --bg 45 --obj 27 --obj-soft 35 --max-step 5 \
        --smooth 0.4 $IMPARGS --w "$W" --h "$H" --out "$QPOUT/maps.bin"
    NAMES+=(semantic); MAPS+=("$QPOUT/maps.bin")
fi

# --- 6) кодирование: YUV идёт ПАЙПОМ из ffmpeg (файл не пишем -- для
#     длинных видео это гигабайды). Базлайн QP35 и семантическое. ---
ffmpeg -loglevel error -i "$SRC" -pix_fmt yuv420p -f rawvideo - |
    "$ENC" - $W $H "$FRAMES" 35 none "$QPOUT/base_qp35.264" $FPS
for i in "${!NAMES[@]}"; do
    ffmpeg -loglevel error -i "$SRC" -pix_fmt yuv420p -f rawvideo - |
        "$ENC" - $W $H "$FRAMES" 35 "${MAPS[$i]}" "$QPOUT/${NAMES[$i]}.264" $FPS
done

# --- 7) mp4 для просмотра: НЕ remux, а перекод crf18.
#     Ремукс элементарного потока дёргается в QuickTime, а перекод
#     (визуально прозрачный) всегда играет плавно. .264 остаются
#     исходными "честными" потоками для метрик. ---
for s in base_qp35 "${NAMES[@]}"; do
    ffmpeg -y -loglevel error -i "$QPOUT/$s.264" -r $FPS \
        -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p \
        -movflags +faststart "$QPOUT/$s.mp4"
done

# --- 7b) склейка для просмотра: оригинал | QP35 | YOLO | LLM | кадры.
#     Исходник ретаймится на $FPS (кадры у всех потоков общие); подписи --
#     PNG-плашки из assets/ (drawtext в ffmpeg нет) ---
CIN=(); CHAINS=(); LINKS=""; I=0
add_panel() {   # $1 = mp4-панель, $2 = плашка
    CIN+=(-i "$1" -i "$2")
    CHAINS+=("[$I:v][$((I+1)):v]overlay=8:8[p$I]")
    LINKS="$LINKS[p$I]"
    I=$((I+2))
}
CIN+=(-i "$SRC" -i assets/label_original.png)
CHAINS+=("[0:v]setpts=N/${FPS}/TB[o];[o][1:v]overlay=8:8[p0]")
LINKS="[p0]"; I=2
add_panel "$QPOUT/base_qp35.mp4" assets/label_qp35.png
add_panel "$QPOUT/yolo_all.mp4"  assets/label_yolo.png
if [ -n "$IMPARGS" ]; then
    add_panel "$QPOUT/semantic.mp4" assets/label_llm.png
fi
GRAPH="$(IFS=';'; echo "${CHAINS[*]}")"
ffmpeg -y -loglevel error "${CIN[@]}" \
    -filter_complex "${GRAPH};${LINKS}hstack=inputs=${#CHAINS[@]}" \
    -r $FPS -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p \
    -movflags +faststart "$QPOUT/compare.mp4"

# --- 7c) HTML-галерея: исходник + все потоки + разметки YOLO/LLM ---
cp "$SRC" "$QPOUT/original.mp4"
if [ -f "out/tracked_${W}x${H}.mp4" ]; then
    cp "out/tracked_${W}x${H}.mp4" "$QPOUT/yolo_annotated.mp4"
fi
GLOG=""
if [ -n "${LOG:-}" ] && [ -f "$LOG" ]; then GLOG="--log $LOG"; fi
python3 build_gallery.py --dir "$QPOUT" $GLOG

# --- 8) метрики: PSNR общий / объекты / фон (эталон тоже пайпом) ---
SRC_PATH="$SRC" QPOUT="$QPOUT" W="$W" H="$H" SEM_LABEL="$SEM_LABEL" \
    ./venv/bin/python compare_semantic.py

echo
echo "готово: потоки [${NAMES[*]} + base_qp35] в $QPOUT (mp4 для просмотра там же)"
