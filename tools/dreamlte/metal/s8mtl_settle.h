/*
 * Which CPU images must be copied into GPU memory again. Textures over
 * NoCopy buffers (wallpaper, widgets, icons, glyph atlas) were copied whole
 * at every bind and again at every commit: 12-26 MB a frame once the
 * wallpaper and the widgets worked (boots ext1b, safari1), 1-3 MB before.
 * The source is hashed instead and copied only when it changed. Images of
 * at least S8_SETTLE_MIN bytes that stayed equal S8_SETTLE_AFTER times get
 * one band of S8_SETTLE_BANDS checked per commit: a change shows up within
 * S8_SETTLE_BANDS commits. Plain C, tested by test/settle-test.c.
 */
#pragma once
#include <stdint.h>
#include <stddef.h>

#define S8_SETTLE_BANDS 8
#define S8_SETTLE_AFTER 8
#define S8_SETTLE_MIN   (256u << 10)

struct s8_settle {
	uint64_t hash[S8_SETTLE_BANDS];
	size_t size;            /* 0: nothing copied yet */
	uint32_t same, turn;
};

static inline uint64_t s8_settle_hash(const uint8_t *p, size_t n)
{
	const uint64_t k = 0x9e3779b97f4a7c15ULL;
	uint64_t a = k, b = k ^ 1, c = k ^ 2, d = k ^ 3, w[4];
	size_t len = n;
#define S8_MIX(h, v) (h) = ((h) ^ (v)) * k, (h) ^= (h) >> 29
	for (; n >= 32; n -= 32, p += 32) {
		__builtin_memcpy(w, p, 32);
		S8_MIX(a, w[0]); S8_MIX(b, w[1]); S8_MIX(c, w[2]); S8_MIX(d, w[3]);
	}
	if (n) {
		__builtin_memset(w, 0, 32);
		__builtin_memcpy(w, p, n);
		S8_MIX(a, w[0]); S8_MIX(b, w[1]); S8_MIX(c, w[2]); S8_MIX(d, w[3]);
	}
	S8_MIX(a, b); S8_MIX(a, c); S8_MIX(a, d); S8_MIX(a, len);
#undef S8_MIX
	return a;
}

/* 1: copy src (again). exact: never trust a part of it (glyph atlas).
 * *read gets the bytes hashed. */
static inline int s8_settle_changed(struct s8_settle *s, const uint8_t *src, size_t size, int exact, size_t *read)
{
	/* rounded up twice: the bands must reach the last byte */
	size_t band = ((size + S8_SETTLE_BANDS - 1) / S8_SETTLE_BANDS + 63) & ~(size_t)63;
#define S8_BAND_AT(i)   ((i) * band < size ? (i) * band : size)
#define S8_BAND_LEN(i)  (S8_BAND_AT((i) + 1) - S8_BAND_AT(i))
	*read = 0;
	if (s->size == size && !exact && size >= S8_SETTLE_MIN && s->same >= S8_SETTLE_AFTER) {
		unsigned i = s->turn++ % S8_SETTLE_BANDS;
		*read = S8_BAND_LEN(i);
		if (s8_settle_hash(src + S8_BAND_AT(i), S8_BAND_LEN(i)) == s->hash[i])
			return 0;
	}
	int changed = s->size != size;
	for (unsigned i = 0; i < S8_SETTLE_BANDS; i++) {
		uint64_t h = s8_settle_hash(src + S8_BAND_AT(i), S8_BAND_LEN(i));
		changed |= h != s->hash[i];
		s->hash[i] = h;
	}
	*read += size;
	s->size = size;
	s->same = changed ? 0 : s->same + 1;
	return changed;
#undef S8_BAND_AT
#undef S8_BAND_LEN
}
