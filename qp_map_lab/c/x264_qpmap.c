/* Кодирование raw YUV420 через x264 с опциональной QP-картой.
 *
 * CLI x264 умеет менять QP только по времени (--zones/--qpfile, покадрово).
 * Пространственная карта передаётся через API-поле
 * x264_picture_t.prop.quant_offsets -- по одному float на каждый макроблок
 * 16x16. Дельты добавляются к решению rate control/AQ; по документации x264.h
 * AQ должен быть включён. Для "чистой" карты ставим aq-mode=1, aq-strength=0.
 *
 * usage: x264_qpmap <in.yuv> <w> <h> <frames> <crf> <qpmap.txt|none> <out.264>
 *   qpmap.txt: "cols rows" + cols*rows дельт QP (row-major)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x264.h>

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

static unsigned long long write_nals(FILE *fo, x264_nal_t *nals, int cnt)
{
    unsigned long long bytes = 0;
    for (int j = 0; j < cnt; j++) {
        fwrite(nals[j].p_payload, 1, nals[j].i_payload, fo);
        bytes += nals[j].i_payload;
    }
    return bytes;
}

int main(int argc, char **argv)
{
    if (argc != 8) {
        fprintf(stderr, "usage: %s <in.yuv> <w> <h> <frames> <crf> <qpmap.txt|none> <out.264>\n", argv[0]);
        return 1;
    }
    const char *inpath = argv[1];
    int w = atoi(argv[2]), h = atoi(argv[3]), n = atoi(argv[4]);
    float crf = (float)atof(argv[5]);
    const char *mappath = argv[6], *outpath = argv[7];

    int bx = (w + 15) / 16, by = (h + 15) / 16;
    float *map = NULL;
    if (strcmp(mappath, "none") != 0) {
        map = load_map(mappath, bx, by);
        if (!map) return 1;
    }

    x264_param_t param;
    x264_param_default_preset(&param, "medium", NULL);
    param.i_width = w;
    param.i_height = h;
    param.i_csp = X264_CSP_I420;
    param.i_fps_num = 25;
    param.i_fps_den = 1;
    param.i_keyint_max = 250;
    param.i_log_level = X264_LOG_WARNING;
    param.rc.i_rc_method = X264_RC_CRF;
    param.rc.f_rf_constant = crf;
    param.rc.b_mbtree = 0;          /* чистая атрибуция эффекта карты */
    if (map) {
        param.rc.i_aq_mode = 1;     /* AQ включён (требование API) */
        param.rc.f_aq_strength = 0.0f; /* но внутренний AQ выключен -> только наша карта */
    } else {
        param.rc.i_aq_mode = 0;
    }

    x264_t *h = x264_encoder_open(&param);
    if (!h) { fprintf(stderr, "x264_encoder_open failed\n"); return 1; }

    FILE *fin = fopen(inpath, "rb");
    FILE *fo = fopen(outpath, "wb");
    if (!fin || !fo) { perror("open"); return 1; }
    size_t fy = (size_t)w * h, fc = fy / 4;
    unsigned char *y = malloc(fy), *u = malloc(fc), *v = malloc(fc);
    unsigned long long bytes = 0;

    x264_nal_t *nals; int nnal = 0;
    if (x264_encoder_headers(h, &nals, &nnal) < 0) { fprintf(stderr, "headers failed\n"); return 1; }
    bytes += write_nals(fo, nals, nnal);

    for (int i = 0; i < n; i++) {
        x264_picture_t pic;
        x264_picture_init(&pic);
        if (fread(y, 1, fy, fin) != fy || fread(u, 1, fc, fin) != fc || fread(v, 1, fc, fin) != fc) {
            fprintf(stderr, "short read at frame %d\n", i);
            return 1;
        }
        pic.img.i_csp = X264_CSP_I420;
        pic.img.i_plane = 3;
        pic.img.plane[0] = y; pic.img.plane[1] = u; pic.img.plane[2] = v;
        pic.img.i_stride[0] = w; pic.img.i_stride[1] = w / 2; pic.img.i_stride[2] = w / 2;
        pic.i_pts = i;
        pic.i_type = X264_TYPE_AUTO;
        pic.prop.quant_offsets = map;

        int ret = x264_encoder_encode(h, &nals, &nnal, &pic, NULL);
        if (ret < 0) { fprintf(stderr, "encode error at frame %d\n", i); return 1; }
        bytes += write_nals(fo, nals, nnal);
    }
    for (;;) {  /* выталкиваем отложенные кадры (lookahead/B-frames) */
        int ret = x264_encoder_encode(h, &nals, &nnal, NULL, NULL);
        if (ret < 0) break;
        bytes += write_nals(fo, nals, nnal);
        if (ret == 0) break;
    }
    x264_encoder_close(h);
    fclose(fin);
    fclose(fo);
    fprintf(stderr, "%llu bytes -> %s\n", bytes, outpath);
    return 0;
}
