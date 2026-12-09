/* Кодирование raw YUV420 через x265 с опциональной QP-картой.
 *
 * Это единственный способ скармливать x265 тепловую карту QP: CLI-инструмент
 * x265 такой опции не имеет, карта передаётся через API-поле
 * x265_picture.quantOffsets (по одному float на каждый блок 16x16; при
 * --qg-size 8 -- на каждый 8x8). Дельты добавляются к решению rate control,
 * AQ должен быть включён. Чтобы карта была "чистой" (без примеси внутреннего
 * content-adaptive AQ), включаем aq-mode=auto-variance с aq-strength=0:
 * в этом режиме x265 использует ТОЛЬКО внешние offsets.
 *
 * usage: x265_qpmap <in.yuv> <w> <h> <frames> <crf> <qpmap.txt|none> <out.265>
 *   qpmap.txt: "cols rows" + cols*rows дельт QP (row-major)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x265.h>

#ifndef X265_AQ_NONE
#define X265_AQ_NONE 0
#endif

static float *load_map(const char *path, int bx, int by)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return NULL; }
    int c, r;
    if (fscanf(f, "%d %d", &c, &r) != 2 || c != bx || r != by) {
        fprintf(stderr, "bad map size in %s: got %dx%d, want %dx%d\n", path, c, r, bx, by);
        fclose(f);
        return NULL;
    }
    float *m = malloc(sizeof(float) * bx * by);
    for (int i = 0; i < bx * by; i++) {
        if (fscanf(f, "%f", &m[i]) != 1) {
            fprintf(stderr, "bad map data in %s at %d\n", path, i);
            fclose(f);
            free(m);
            return NULL;
        }
    }
    fclose(f);
    return m;
}

static unsigned long long write_nals(FILE *fo, x265_nal *nals, uint32_t cnt)
{
    unsigned long long bytes = 0;
    for (uint32_t j = 0; j < cnt; j++) {
        fwrite(nals[j].payload, 1, nals[j].sizeBytes, fo);
        bytes += nals[j].sizeBytes;
    }
    return bytes;
}

int main(int argc, char **argv)
{
    if (argc != 8) {
        fprintf(stderr, "usage: %s <in.yuv> <w> <h> <frames> <crf> <qpmap.txt|none> <out.265>\n", argv[0]);
        return 1;
    }
    const char *inpath = argv[1];
    int w = atoi(argv[2]), h = atoi(argv[3]), n = atoi(argv[4]);
    double crf = atof(argv[5]);
    const char *mappath = argv[6], *outpath = argv[7];

    int bx = (w + 15) / 16, by = (h + 15) / 16;
    float *map = NULL;
    if (strcmp(mappath, "none") != 0) {
        map = load_map(mappath, bx, by);
        if (!map) return 1;
    }

    x265_param *param = x265_param_alloc();
    x265_param_default_preset(param, "medium", NULL);
    param->sourceWidth = w;
    param->sourceHeight = h;
    param->internalCsp = X265_CSP_I420;
    param->fpsNum = 25;
    param->fpsDenom = 1;
    param->totalFrames = n;
    param->logLevel = X265_LOG_WARNING;
    param->rc.rateControlMode = X265_RC_CRF;
    param->rc.rfConstant = crf;
    param->rc.cuTree = 0;               /* чистая атрибуция эффекта карты */
    if (map) {
        param->rc.aqMode = X265_AQ_AUTO_VARIANCE; /* AQ включён (требование API) */
        param->rc.aqStrength = 0.0;               /* но внутренний AQ выключен -> только наша карта */
    } else {
        param->rc.aqMode = X265_AQ_NONE;
    }

    x265_encoder *enc = x265_encoder_open(param);
    if (!enc) { fprintf(stderr, "x265_encoder_open failed\n"); return 1; }

    FILE *fin = fopen(inpath, "rb");
    FILE *fo = fopen(outpath, "wb");
    if (!fin || !fo) { perror("open"); return 1; }
    size_t fy = (size_t)w * h, fc = fy / 4;
    unsigned char *y = malloc(fy), *u = malloc(fc), *v = malloc(fc);
    unsigned long long bytes = 0;

    for (int i = 0; i < n; i++) {
        x265_picture pic;
        x265_picture_init(param, &pic);
        if (fread(y, 1, fy, fin) != fy || fread(u, 1, fc, fin) != fc || fread(v, 1, fc, fin) != fc) {
            fprintf(stderr, "short read at frame %d\n", i);
            return 1;
        }
        pic.planes[0] = y; pic.planes[1] = u; pic.planes[2] = v;
        pic.stride[0] = w; pic.stride[1] = w / 2; pic.stride[2] = w / 2;
        pic.pts = i;
        pic.quantOffsets = map;

        x265_nal *nals; uint32_t cnt = 0;
        int ret = x265_encoder_encode(enc, &nals, &cnt, &pic, NULL);
        if (ret < 0) { fprintf(stderr, "encode error at frame %d\n", i); return 1; }
        bytes += write_nals(fo, nals, cnt);
    }
    for (;;) {  /* выталкиваем отложенные кадры */
        x265_nal *nals; uint32_t cnt = 0;
        int ret = x265_encoder_encode(enc, &nals, &cnt, NULL, NULL);
        if (ret < 0 || cnt == 0) break;
        bytes += write_nals(fo, nals, cnt);
        if (ret == 0) break;
    }
    x265_encoder_close(enc);
    fclose(fin);
    fclose(fo);
    fprintf(stderr, "%llu bytes -> %s\n", bytes, outpath);
    return 0;
}
