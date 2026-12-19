/*
 * ASTC textures, decoded to RGBA8 on the CPU when they are loaded (Mesa's 2D
 * LDR decoder). CoreAnimation hands compressed images over in Apple's own
 * twiddled order (-newTextureWithBytesNoCopy:length:descriptor:deallocator:):
 * s8_astc_untwiddle puts the blocks in rows, laid out as in Mesa's
 * src/asahi/layout/layout.c (16-byte blocks).
 */
#ifndef NDEBUG
#define NDEBUG
#endif
#include "s8mtl_astc.h"
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* what the decoder takes from Mesa's headers, without a C++ library */
#define TEXCOMPRESS_ASTC_H
#define MACROS_H
#define _HALF_FLOAT_H_
#define MIN2(a, b) ((a) < (b) ? (a) : (b))
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#undef unreachable
#define unreachable(s) __builtin_unreachable()
#define FP16_ONE ((uint16_t)0x3c00)
#define FP16_ZERO ((uint16_t)0)
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
/* only for 16-bit float output, not used here */
static inline uint16_t _mesa_uint16_div_64k_to_half(uint16_t) { return 0; }
typedef unsigned mesa_format;   /* block width | height << 8 | sRGB << 16 */
#define _mesa_is_format_astc_2d(f) true
#define _mesa_is_format_srgb(f) (((f) >> 16) != 0)
#define _mesa_get_format_block_size(f, w, h) (*(w) = (f) & 0xff, *(h) = ((f) >> 8) & 0xff)
#include S8_ASTC_DECODER

extern "C" int s8_astc_block(unsigned long f, unsigned *w, unsigned *h, int *srgb)
{
	static const unsigned char b[15][2] = { { 4, 4 }, { 5, 4 }, { 5, 5 }, { 6, 5 }, { 6, 6 }, { 0, 0 }, { 8, 5 },
	    { 8, 6 }, { 8, 8 }, { 10, 5 }, { 10, 6 }, { 10, 8 }, { 10, 10 }, { 12, 10 }, { 12, 12 } };
	unsigned i = f >= 186 && f <= 200 ? f - 186 : f >= 204 && f <= 218 ? f - 204 : 5;
	if (b[i][0] == 0)
		return 0;
	if (w) *w = b[i][0];
	if (h) *h = b[i][1];
	if (srgb) *srgb = f <= 200;
	return 1;
}

extern "C" void s8_astc_decode(uint8_t *dst, unsigned dst_stride, const uint8_t *src, unsigned src_stride,
    unsigned width, unsigned height, unsigned long format)
{
	unsigned bw, bh;
	int srgb;
	if (s8_astc_block(format, &bw, &bh, &srgb))
		_mesa_unpack_astc_2d_ldr(dst, dst_stride, src, src_stride, width, height,
		    bw | bh << 8 | (srgb ? 1u << 16 : 0));
}

static unsigned pot(unsigned v) { unsigned p = 1; while (p < v) p <<= 1; return p; }
static unsigned half(unsigned v) { return v > 1 ? v >> 1 : 1; }

extern "C" void s8_astc_sizes(unsigned w, unsigned h, unsigned levels, uint64_t *tiled, uint64_t *morton)
{
	unsigned pw = pot(w), ph = pot(h), tx = (w + 31) / 32, ty = (h + 31) / 32, l = 0, mw = pw, mh = ph;
	uint64_t t = 0, m = 0;
	for (unsigned i = 0; i < levels; i++, mw = half(mw), mh = half(mh))
		m += (((uint64_t)mw * mh * 16) + 127) & ~127ull;
	for (unsigned a = w, b = h; l < levels && a >= 32 && b >= 32; a = (a + 1) / 2, b = (b + 1) / 2, l++) {
		unsigned left = tx & ((1u << l) - 1), bottom = ty & ((1u << l) - 1);
		uint64_t n = ((uint64_t)tx * ty) >> (2 * l);
		n += left ? ty >> l : 0;
		n += bottom ? tx >> l : 0;
		n += left && bottom;
		t += n * 32 * 32 * 16;
	}
	for (pw = pw >> l ? pw >> l : 1, ph = ph >> l ? ph >> l : 1; l < levels; l++, pw = half(pw), ph = half(ph))
		t += (((uint64_t)pw * ph * 16) + 127) & ~127ull;
	*tiled = t;
	*morton = m;
}

extern "C" void s8_astc_untwiddle(uint8_t *dst, const uint8_t *src, unsigned w, unsigned h, int morton)
{
	unsigned pw = pot(w), ph = pot(h), tile = MIN2(pw, ph), row;
	if (!morton && w >= 32 && h >= 32) {
		tile = 32;
		row = (w + 31) / 32;
	} else
		row = pw / tile;
	for (unsigned y = 0; y < h; y++) {
		for (unsigned x = 0; x < w; x++) {
			uint64_t o = (uint64_t)(y / tile * row + x / tile) * tile * tile;
			for (unsigned b = 0; 1u << b < tile; b++)
				o |= (uint64_t)((x % tile) >> b & 1) << (2 * b) | (uint64_t)((y % tile) >> b & 1) << (2 * b + 1);
			__builtin_memcpy(dst + ((uint64_t)y * w + x) * 16, src + o * 16, 16);
		}
	}
}
