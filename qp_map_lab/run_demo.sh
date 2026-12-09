#!/usr/bin/env bash
# Демонстрация QP-карты в патченном x264: от исходной картинки до сравнения.
# Запуск из корня репозитория:   bash qp_map_lab/run_demo.sh
set -e
cd "$(dirname "$0")/.."   # корень репозитория

IMG=xBAAAgPkM-A-960.jpg
O=qp_map_lab/out
X=./x264-qpmap/x264

# 0. сборка патченного x264, если бинарника ещё нет
if [ ! -x "$X" ]; then
    echo "[0] собираю патченный x264 (первый запуск ~1-2 мин)..."
    ( cd x264-qpmap && ./configure --disable-opencl >/dev/null && make -j"$(sysctl -n hw.ncpu)" >/dev/null )
fi
mkdir -p "$O"

# 1. QP-карта из картинки (edge+center saliency) + вход для энкодера
echo "[1] генерирую QP-карту и входной YUV..."
python3 qp_map_lab/make_qp_map.py "$IMG" "$O"
ffmpeg -hide_banner -loglevel error -y -i "$IMG" -pix_fmt yuv420p -f rawvideo "$O/img.yuv"

# 2. три кодирования: базовое, с салиент-картой, split-тест
echo "[2] кодирую (база / с QP-картой / split-тест)..."
$X "$O/img.yuv" --input-res 640x480 --frames 1 --qp 30 -o "$O/demo_base.264" 2>/dev/null
$X "$O/img.yuv" --input-res 640x480 --frames 1 --qp 30 --qpmap "$O/qp_abs_grid16.txt" -o "$O/demo_map.264" 2>/dev/null
$X "$O/img.yuv" --input-res 640x480 --frames 1 --qp 30 --qpmap "$O/qp_abs_split.txt" -o "$O/demo_split.264" 2>/dev/null

# 3. размеры
echo; echo "[3] размеры потоков:"
for f in demo_base demo_map demo_split; do
    printf '  %-12s %8d байт\n' "$f" "$(stat -f%z "$O/$f.264")"
done

# 4. PSNR по зонам (global / cold / mid / hot)
echo; echo "[4] PSNR яркости (базовый vs с картой):"
for f in demo_base demo_map; do
    ffmpeg -hide_banner -loglevel error -y -f h264 -i "$O/$f.264" -pix_fmt yuv420p -f rawvideo "$O/dec_$f.yuv"
    printf '  %-10s ' "$f"
    python3 qp_map_lab/yuv_psnr.py "$O/img.yuv" "$O/dec_$f.yuv" 640 480 1 "$O/classes16.txt"
done

# 5. визуальные доказательства
echo; echo "[5] картинки для просмотра:"
ffmpeg -hide_banner -loglevel error -y -f h264 -i "$O/demo_base.264" -frames:v 1 "$O/dec_demo_base.png"
ffmpeg -hide_banner -loglevel error -y -f h264 -i "$O/demo_map.264" -frames:v 1 "$O/dec_demo_map.png"
ffmpeg -hide_banner -loglevel error -y -f h264 -i "$O/demo_split.264" -frames:v 1 "$O/dec_demo_split.png"
python3 qp_map_lab/make_crops.py "$O/classes16.txt" "$IMG" "$O/dec_demo_base.png" "$O/dec_demo_map.png" "$O/dec_demo_split.png" "$O"
cat <<EOF
  $O/overview.png      -- картинка | салиентность | QP-карта
  $O/compare_split.png -- слева QP18 (резко), справа QP42 (блочно): карта реально работает
  $O/compare_hot.png   -- hot-зона: [оригинал | базовый | с картой]
  $O/compare_cold.png  -- cold-зона: то же (тут карта жертвует качеством)

открыть:  open $O/compare_split.png $O/compare_hot.png $O/compare_cold.png $O/overview.png
EOF
