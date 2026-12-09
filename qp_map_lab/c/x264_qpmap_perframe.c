/* Кодирование raw YUV420 через патченный x264 с ПОКАДРОВОЙ абсолютной
 * QP-картой (движущиеся объекты получают свой QP на каждом кадре).
 *
 * CLI-патч (--qpmap) грузит одну карту на всё видео; здесь же карта
 * читается из бинарника и подставляется через x264_picture_t.prop.qp_map
 * перед каждым кадром -- по одному байту QP на макроблок 16x16.
 *
 * usage: x264_qpmap_perframe <in.yuv|-> <w> <h> <frames> <qp> <map.bin|none> <out.264> [fps]
 *   map.bin: int32 frames, int32 mbw, int32 mbh, затем frames*mbw*mbh байт QP (0..51)
 *   "-" вместо in.yuv: сырой YUV читается из stdin (можно подавать ffmpeg'ом
 *   напрямую через пайп -- для длинных видео это экономит гигабайты на диске)
 *
 * Сборка (из корня репо):
 *   cc -O2 -I x264-qpmap qp_map_lab/c/x264_qpmap_perframe.c x264-qpmap/libx264.a \
 *       -lm -lpthread -o qp_map_lab/c/x264_qpmap_perframe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <x264.h>

static uint8_t *load_maps( const char *path, int frames, int mbw, int mbh )
{
    FILE *f = fopen( path, "rb" );
    if( !f ) { perror( path ); return NULL; }
    int32_t hdr[3];
    if( fread( hdr, 4, 3, f ) != 3 || hdr[0] < frames || hdr[1] != mbw || hdr[2] != mbh )
    {
        fprintf( stderr, "bad map file %s: got %dx%dx%d, want >=%dx%dx%d\n",
                 path, hdr[0], hdr[1], hdr[2], frames, mbw, mbh );
        fclose( f );
        return NULL;
    }
    size_t n = (size_t)frames * mbw * mbh;
    uint8_t *m = malloc( n );
    if( fread( m, 1, n, f ) != n ) { fprintf( stderr, "short map read\n" ); free( m ); fclose( f ); return NULL; }
    fclose( f );
    return m;
}

static unsigned long long write_nals( FILE *fo, x264_nal_t *nals, int cnt )
{
    unsigned long long bytes = 0;
    for( int j = 0; j < cnt; j++ )
    {
        fwrite( nals[j].p_payload, 1, nals[j].i_payload, fo );
        bytes += nals[j].i_payload;
    }
    return bytes;
}

int main( int argc, char **argv )
{
    if( argc != 8 && argc != 9 )
    {
        fprintf( stderr, "usage: %s <in.yuv|-> <w> <h> <frames> <qp> <map.bin|none> <out.264> [fps=24]\n", argv[0] );
        return 1;
    }
    const char *inpath = argv[1];
    int w = atoi( argv[2] ), h = atoi( argv[3] ), n = atoi( argv[4] );
    int qp = atoi( argv[5] );
    const char *mappath = argv[6], *outpath = argv[7];
    int fps = ( argc == 9 ) ? atoi( argv[8] ) : 24;

    int mbw = ( w + 15 ) / 16, mbh = ( h + 15 ) / 16;
    uint8_t *map = NULL;
    if( strcmp( mappath, "none" ) != 0 )
    {
        map = load_maps( mappath, n, mbw, mbh );
        if( !map ) return 1;
    }

    x264_param_t param;
    x264_param_default_preset( &param, "medium", NULL );
    param.i_width = w;
    param.i_height = h;
    param.i_csp = X264_CSP_I420;
    param.i_fps_num = fps;
    param.i_fps_den = 1;
    param.i_keyint_max = 250;
    param.i_log_level = X264_LOG_WARNING;
    param.rc.i_rc_method = X264_RC_CQP;   /* как в CLI: --qp + --qpmap */
    param.rc.i_qp_constant = qp;
    param.rc.b_mb_tree = 0;                /* чистая атрибуция эффекта карты */
    param.rc.i_aq_mode = map ? 0 : 0;      /* карта абсолютная: AQ не нужен */

    /* КОРОТКИЕ ВХОДЫ (<32 кадров): у потокового конвейера x264 разогрев
     * ~16 кадров (lookahead + threads). Если кадров меньше, все они
     * остаются в буферах, а первый флаш-вызов возвращает 0 -- кадры
     * терялись (файл из одних заголовков, 668 байт). Отключаем
     * буферизацию: короткие клипы кодируем однопоточно, без B-кадров
     * и lookahead (на реальных видео >=1200 кадров это не включается). */
    if( n < 32 )
    {
        param.i_threads = 1;
        param.i_bframe = 0;
        param.rc.i_lookahead = 0;
        param.i_sync_lookahead = 0;
    }

    x264_t *enc = x264_encoder_open( &param );
    if( !enc ) { fprintf( stderr, "x264_encoder_open failed\n" ); return 1; }

    FILE *fo = fopen( outpath, "wb" );
    if( !fo ) { perror( "open out" ); return 1; }
    FILE *fin = strcmp( inpath, "-" ) == 0 ? stdin : fopen( inpath, "rb" );
    if( !fin ) { perror( "open in" ); return 1; }
    size_t fy = (size_t)w * h, fc = fy / 4;
    unsigned char *y = malloc( fy ), *u = malloc( fc ), *v = malloc( fc );
    unsigned long long bytes = 0;

    x264_nal_t *nals; int nnal = 0;
    x264_picture_t pic_out;  /* энкодер пишет в неё без NULL-проверок */
    if( x264_encoder_headers( enc, &nals, &nnal ) < 0 ) { fprintf( stderr, "headers failed\n" ); return 1; }
    bytes += write_nals( fo, nals, nnal );

    for( int i = 0; i < n; i++ )
    {
        x264_picture_t pic;
        x264_picture_init( &pic );
        if( fread( y, 1, fy, fin ) != fy || fread( u, 1, fc, fin ) != fc || fread( v, 1, fc, fin ) != fc )
        {
            fprintf( stderr, "short read at frame %d\n", i );
            return 1;
        }
        pic.img.i_csp = X264_CSP_I420;
        pic.img.i_plane = 3;
        pic.img.plane[0] = y; pic.img.plane[1] = u; pic.img.plane[2] = v;
        pic.img.i_stride[0] = w; pic.img.i_stride[1] = w / 2; pic.img.i_stride[2] = w / 2;
        pic.i_pts = i;
        pic.i_type = X264_TYPE_AUTO;
        if( map )  /* PATCH: своя карта на КАЖДЫЙ кадр */
            pic.prop.qp_map = map + (size_t)i * mbw * mbh;

        int ret = x264_encoder_encode( enc, &nals, &nnal, &pic, &pic_out );
        if( ret < 0 ) { fprintf( stderr, "encode error at frame %d\n", i ); return 1; }
        bytes += write_nals( fo, nals, nnal );
    }
    for( ;; )  /* выталкиваем отложенные кадры (lookahead/B-frames) */
    {
        int ret = x264_encoder_encode( enc, &nals, &nnal, NULL, &pic_out );
        if( ret < 0 ) break;
        bytes += write_nals( fo, nals, nnal );
        if( ret == 0 ) break;
    }
    x264_encoder_close( enc );
    if( fin != stdin ) fclose( fin );
    fclose( fo );
    fprintf( stderr, "%llu bytes -> %s\n", bytes, outpath );
    return 0;
}
