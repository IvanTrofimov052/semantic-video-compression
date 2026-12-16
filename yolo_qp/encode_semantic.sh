#!/bin/bash
# Запуск из yolo_qp: bash encode_semantic.sh [видео.mp4] [каталог_результатов]
set -eE -o pipefail
export PYTHONUNBUFFERED=1

FPS=24
QPOUT="${2:-${QPOUT:-out/qp}}"
ENC="../qp_map_lab/c/x264_qpmap_perframe"
SRC="${1:-$(ls -t data/*.mp4 2>/dev/null | sed -n '1p' || true)}"
[ -f "$SRC" ] || { echo "нет исходника: $SRC" >&2; exit 1; }

TRACKS="$QPOUT/tracks.jsonl"
IMPORTANCE="$QPOUT/importance.json"
RUN_LOG="$QPOUT/pipeline.log"
METRICS_LOG="$QPOUT/metrics.log"
LLM_TRACE="$QPOUT/llm_trace.jsonl"

mkdir -p "$QPOUT"
start_stage() {
    stage="$1"
    stage_started=$SECONDS
    printf '\n[%s] Начало\n' "$stage"
}

finish_stage() {
    printf '[%s] Готово за %s с\n' "$stage" "$((SECONDS - stage_started))"
    printf '  %s\n' "$@"
}

encode_h264() {
    local output="$1" map="$2"
    echo "Вход x264 — $SRC (YUV420p через pipe), карта — $map"
    ffmpeg -loglevel error -i "$SRC" -map 0:v:0 -fps_mode passthrough \
        -pix_fmt yuv420p -f rawvideo - |
        "$ENC" - "$W" "$H" "$FRAMES" 35 "$map" "$output" "$FPS"
}

export_mp4() {
    local input="$1" output="$2" crf="$3"
    shift 3
    ffmpeg -y -loglevel error "$@" -i "$input" -c:v libx264 -preset medium \
        -crf "$crf" -pix_fmt yuv420p -movflags +faststart "$output"
}

build_comparison() {
    local inputs=(-i "$SRC" -i assets/label_original.png)
    local filters=("[0:v]setpts=N/${FPS}/TB[o];[o][1:v]overlay=8:8[p0]")
    local links="[p0]"
    local streams=(base_qp35 yolo_all)
    local labels=(qp35 yolo)
    if [ "$SEM_LABEL" = "LLM-select" ]; then
        streams+=(semantic)
        labels+=(llm)
    fi

    local i video_input label_input graph
    for i in "${!streams[@]}"; do
        video_input=$((2 * i + 2))
        label_input=$((video_input + 1))
        inputs+=(-i "$QPOUT/${streams[$i]}.mp4" -i "assets/label_${labels[$i]}.png")
        filters+=("[$video_input:v][$label_input:v]overlay=8:8[p$video_input]")
        links+="[p$video_input]"
    done
    graph="$(IFS=';'; echo "${filters[*]}")"
    ffmpeg -y -loglevel error "${inputs[@]}" \
        -filter_complex "${graph};${links}hstack=inputs=${#filters[@]}" \
        -r "$FPS" -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p \
        -movflags +faststart "$QPOUT/compare.mp4"
}

main() {
    stage="Подготовка"
    trap 'status=$?; printf "\n[%s] Ошибка на строке %s (код %s)\n" "$stage" "$LINENO" "$status" >&2; exit "$status"' ERR

    start_stage "Извлечение кадров"
    geometry=$(ffprobe -v error -select_streams v:0 \
        -show_entries stream=width,height -of csv=p=0 "$SRC")
    IFS=, read -r W H <<< "$geometry"
    [[ "$W" =~ ^[0-9]+$ && "$H" =~ ^[0-9]+$ ]] || {
        echo "Не удалось определить разрешение видео: $SRC" >&2
        exit 1
    }

    # Удаляем результаты предыдущего прогона, которые могут попасть в новый отчёт.
    rm -rf out/frames_annotated out/frames_tracked
    rm -f data/tracks.jsonl data/frames/frame_*.jpg \
        "out/source_${W}x${H}.mp4" "out/tracked_${W}x${H}.mp4"
    if [ "${LLM_SELECT:-1}" != "1" ] ||
        [ ! "$IMPORTANCE" -ef "${LLM_SCENE_JSON:-}" ]; then
        rm -f "$IMPORTANCE"
    fi
    rm -f "$LLM_TRACE" "$QPOUT"/{semantic,semantic_ds}.{264,mp4} \
        "$QPOUT"/{importance_ds.json,llm_ds_trace.jsonl,yolo_annotated.mp4,llm_annotated.mp4,gallery.html,frames.html,compare_strip.png} \
        "$QPOUT"/{maps,maps_yolo,maps_ds}{.bin,_objmask.bin,_qp_map_frame*.png} \
        "$QPOUT"/_vis_*.png
    mkdir -p data/frames out

    ffmpeg -y -loglevel error -i "$SRC" -map 0:v:0 -fps_mode passthrough \
        -q:v 2 data/frames/frame_%05d.jpg
    shopt -s nullglob
    frames=(data/frames/frame_*.jpg)
    shopt -u nullglob
    FRAMES=${#frames[@]}
    [ "$FRAMES" -gt 0 ] || { echo "Видео не содержит кадров: $SRC" >&2; exit 1; }
    unset frames
    finish_stage "Вход — $SRC (${W}×${H})" "Выход — $FRAMES JPEG в data/frames/"

    start_stage "YOLO и ByteTrack"
    echo "Вход модели — $FRAMES JPEG из data/frames/"
    ./venv/bin/python track_objects.py
    cp data/tracks.jsonl "$TRACKS"
    finish_stage "Выход — $TRACKS (JSONL, одна запись на бокс с ID трека)"

    start_stage "LLM"
    SEM_LABEL="uniform"
    if [ "${LLM_SELECT:-1}" = "1" ]; then
        MLX_PY="${MLX_PY:-../test_local_llm/.venv/bin/python}"
        [ -x "$MLX_PY" ] || { echo "нет MLX-окружения: $MLX_PY" >&2; exit 1; }
        llm_options=(--w "$W" --h "$H" --frames "$FRAMES"
            --tracks "$TRACKS" --out "$IMPORTANCE" --trace "$LLM_TRACE")
        if [ -n "${LLM_SCENE_JSON:-}" ]; then
            llm_options+=(--scene-json "$LLM_SCENE_JSON")
        fi
        if [ -n "${LLM_MODEL:-}" ]; then
            llm_options+=(--model "$LLM_MODEL")
        fi
        "$MLX_PY" llm_perframe.py "${llm_options[@]}"
        cp "$IMPORTANCE" data/importance.json
        SEM_LABEL="LLM-select"
        finish_stage "Вход — $TRACKS и описание сцены для локальной разметки" \
            "Выход — $IMPORTANCE (выбранные ID по кадрам)" \
            "Полные промпты, ответы и результаты проверки — $LLM_TRACE"
    else
        finish_stage "LLM_SELECT=0, в QP-карту попадут все треки YOLO"
    fi

    start_stage "QP-карты"
    map_options=(--bg 45 --obj 27 --obj-soft 35 --max-step 5 --smooth 0.4
        --w "$W" --h "$H" --frames "$FRAMES" --tracks "$TRACKS")
    streams=(base_qp35 yolo_all)
    maps=(none "$QPOUT/maps_yolo.bin")
    ./venv/bin/python make_yolo_qp_maps.py "${map_options[@]}" --out "${maps[1]}"
    if [ "$SEM_LABEL" = "LLM-select" ]; then
        streams+=(semantic)
        maps+=("$QPOUT/maps.bin")
        ./venv/bin/python make_yolo_qp_maps.py "${map_options[@]}" \
            --importance "$IMPORTANCE" --out "${maps[2]}"
    fi
    finish_stage "Карты QP для x264 и маски для PSNR сохранены в $QPOUT"

    start_stage "Кодирование H.264"
    outputs=()
    for i in "${!streams[@]}"; do
        output="$QPOUT/${streams[$i]}.264"
        encode_h264 "$output" "${maps[$i]}"
        outputs+=("Выход — $output ($(wc -c < "$output" | tr -d ' ') байт)")
    done
    finish_stage "${outputs[@]}"

    start_stage "Метрики PSNR"
    echo "Вход — $SRC, потоки H.264 и маска $QPOUT/maps_yolo_objmask.bin"
    SRC_PATH="$SRC" QPOUT="$QPOUT" W="$W" H="$H" SEM_LABEL="$SEM_LABEL" \
        ./venv/bin/python compare_semantic.py | tee "$METRICS_LOG"
    finish_stage "Отчёт по размеру и PSNR — $METRICS_LOG" \
        "Сравнение одного кадра — $QPOUT/compare_strip.png"

    start_stage "Видео для просмотра"
    export_mp4 "$SRC" "out/source_${W}x${H}.mp4" 20
    if compgen -G "out/frames_tracked/frame_*.jpg" > /dev/null; then
        export_mp4 out/frames_tracked/frame_%05d.jpg "out/tracked_${W}x${H}.mp4" 20 \
            -framerate "$FPS"
        cp "out/tracked_${W}x${H}.mp4" "$QPOUT/yolo_annotated.mp4"
        echo "Выход — $QPOUT/yolo_annotated.mp4"
    fi
    if [ "$SEM_LABEL" = "LLM-select" ]; then
        ./venv/bin/python make_llm_overlay.py --w "$W" --h "$H" --fps "$FPS" \
            --tracks "$TRACKS" --importance "$IMPORTANCE" --out "$QPOUT/llm_annotated.mp4"
    fi
    for stream in "${streams[@]}"; do
        export_mp4 "$QPOUT/$stream.264" "$QPOUT/$stream.mp4" 18 -r "$FPS"
        echo "Выход — $QPOUT/$stream.mp4 (из $stream.264)"
    done
    build_comparison
    cp "$SRC" "$QPOUT/original.mp4"
    finish_stage "Выход — $QPOUT/compare.mp4 и $QPOUT/original.mp4"

    start_stage "HTML-галерея"
    gallery_log="$METRICS_LOG"
    if [ -n "${LOG:-}" ] && [ -f "$LOG" ]; then
        gallery_log="$LOG"
    fi
    ./venv/bin/python build_gallery.py --dir "$QPOUT" --log "$gallery_log"
    finish_stage "Вход — видео, треки и отчёт $gallery_log" "Выход — $QPOUT/gallery.html"
    printf '\nЖурнал прогона — %s\n' "$RUN_LOG"
}

main 2>&1 | tee "$RUN_LOG"
