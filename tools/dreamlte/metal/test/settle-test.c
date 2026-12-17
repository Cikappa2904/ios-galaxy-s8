/* cc -O2 -fsanitize=address,undefined settle-test.c && ./a.out ; with -DBENCH: speed */
#include "../s8mtl_settle.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void)
{
#ifndef BENCH
	size_t sizes[] = { 1, 31, 64, 513, 4096, 65537, S8_SETTLE_MIN - 1, S8_SETTLE_MIN, S8_SETTLE_MIN + 1, S8_SETTLE_MIN + 7, S8_SETTLE_MIN + 513, 1440 * 2960 * 4 };
	for (unsigned z = 0; z < sizeof(sizes) / sizeof(*sizes); z++) for (int exact = 0; exact < 2; exact++) {
		size_t n = sizes[z], rd; uint8_t *src = malloc(n), *gpu = calloc(1, n); struct s8_settle s = { { 0 } };
		for (size_t i = 0; i < n; i++) src[i] = (uint8_t)(rand() >> 7);
		CHECK(s8_settle_changed(&s, src, n, exact, &rd)); memcpy(gpu, src, n);
		int whole = exact || n < S8_SETTLE_MIN;
		for (int round = 0; round < 60; round++) {
			int still = rand() % 24;
			for (int k = 0; k < still; k++) CHECK(!s8_settle_changed(&s, src, n, exact, &rd));
			if (!whole && still > S8_SETTLE_AFTER) CHECK(rd <= n / S8_SETTLE_BANDS + 64);
			size_t at = round == 0 ? 0 : round == 1 ? n - 1 : (size_t)rand() % n;
			src[at] ^= (uint8_t)(1u << (rand() % 8));       /* one bit */
			int late = 0;
			while (!s8_settle_changed(&s, src, n, exact, &rd)) CHECK(++late < S8_SETTLE_BANDS);
			if (whole) CHECK(late == 0);
			memcpy(gpu, src, n); CHECK(!memcmp(gpu, src, n));
		}
		/* new GPU memory: the state is cleared, the copy must happen */
		memset(&s, 0, sizeof(s)); CHECK(s8_settle_changed(&s, src, n, exact, &rd));
		if (n > 1) CHECK(s8_settle_changed(&s, src, n - 1, exact, &rd));
		free(src); free(gpu);
	}
	puts("settle: all ok");
#else
	size_t n = 1440 * 2960 * 4, rd; uint8_t *a = malloc(n), *b = malloc(n); memset(a, 7, n); memset(b, 1, n);
	struct s8_settle s = { { 0 } }; double t = now(); for (int i = 0; i < 40; i++) { memcpy(b, a, n); __asm__ volatile("" :: "r"(b) : "memory"); }
	double c = (now() - t) / 40; s8_settle_changed(&s, a, n, 1, &rd); t = now(); for (int i = 0; i < 40; i++) s8_settle_changed(&s, a, n, 1, &rd);
	double h = (now() - t) / 40; for (int i = 0; i < 10; i++) s8_settle_changed(&s, a, n, 0, &rd); t = now();
	for (int i = 0; i < 40; i++) s8_settle_changed(&s, a, n, 0, &rd);
	printf("17 MB image: copy %.2f ms, whole hash %.2f ms, settled %.2f ms\n", c * 1e3, h * 1e3, (now() - t) / 40 * 1e3);
#endif
	return 0;
}
