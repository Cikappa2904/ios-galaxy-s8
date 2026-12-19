/* Host test of s8mtl_astc.cpp: sizes and order against Mesa's ail layout. */
#include "../s8mtl_astc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "drm-uapi/drm_fourcc.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_math.h"
extern "C" {
#include "asahi/layout/layout.h"
}
int main(void)
{
	unsigned bad = 0, n = 0;
	for (int mort = 0; mort < 2; mort++)
	for (unsigned w = 1; w < 300; w += w < 70 ? 1 : 23)
	for (unsigned h = 1; h < 300; h += h < 70 ? 3 : 29)
	for (unsigned lv = 1; lv <= 3; lv += 2) {
		unsigned m = (w > h ? w : h) * 4, max = 1;
		while (m >>= 1) max++;
		if (lv > max) continue;
		struct ail_layout l = {};
		l.width_px = w * 4; l.height_px = h * 4; l.depth_px = 1; l.sample_count_sa = 1; l.levels = lv;
		l.tiling = mort ? AIL_TILING_TWIDDLED : AIL_TILING_GPU;
		l.format = PIPE_FORMAT_ASTC_4x4;
		ail_make_miptree(&l);
		uint64_t t, mo;
		s8_astc_sizes(w, h, lv, &t, &mo);
		n++;
		if ((mort ? mo : t) != l.level_offsets_B[lv]) {
			if (bad++ < 5) printf("size %ux%u lv %u mort %d: %llu, ail %u\n", w, h, lv, mort, (unsigned long long)(mort ? mo : t), l.level_offsets_B[lv]);
			continue;
		}
		uint8_t *lin = (uint8_t *)malloc(w * h * 16), *tw = (uint8_t *)calloc(1, l.size_B + 65536), *out = (uint8_t *)malloc(w * h * 16);
		for (unsigned i = 0; i < w * h * 16; i++) lin[i] = rand();
		ail_tile(tw, lin, &l, 0, w * 16, 0, 0, w * 4, h * 4);
		s8_astc_untwiddle(out, tw, w, h, mort);
		if (memcmp(out, lin, w * h * 16) && bad++ < 5) printf("order %ux%u lv %u mort %d\n", w, h, lv, mort);
		free(lin); free(tw); free(out);
	}
	printf("%u layouts, %u wrong\n", n, bad);
	/* a constant-colour block (void extent): 0x11 0x22 0x33 0xff */
	uint8_t blk[16] = { 0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x11, 0x11, 0x22, 0x22, 0x33, 0x33, 0xff, 0xff }, px[8 * 8 * 4];
	s8_astc_decode(px, 32, blk, 16, 8, 8, 212);
	int ok = px[0] == 0x11 && px[1] == 0x22 && px[2] == 0x33 && px[3] == 0xff && px[255 - 3] == 0x11;
	printf("decode: %s\n", ok ? "ok" : "WRONG");
	return bad || !ok;
}
