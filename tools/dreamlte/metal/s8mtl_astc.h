/* ASTC images (s8mtl_astc.cpp). Sizes are in blocks unless they say pixels. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Block size of an MTLPixelFormat (ASTC LDR and sRGB), 0 for other formats. */
int s8_astc_block(unsigned long format, unsigned *w, unsigned *h, int *srgb);
/* Rows of blocks to RGBA8; width and height in pixels. */
void s8_astc_decode(uint8_t *dst, unsigned dst_stride, const uint8_t *src, unsigned src_stride,
    unsigned width, unsigned height, unsigned long format);
/* Bytes of a twiddled texture: 32x32-block tiles in rows, or one Morton curve. */
void s8_astc_sizes(unsigned w, unsigned h, unsigned levels, uint64_t *tiled, uint64_t *morton);
/* Level 0 of a twiddled texture to w * 16 bytes a row. */
void s8_astc_untwiddle(uint8_t *dst, const uint8_t *src, unsigned w, unsigned h, int morton);
#ifdef __cplusplus
}
#endif
