/*
 * S8MaliMetal C helpers (s8mtl_core.m), shared by the Objective-C objects
 * and the C draw path (s8mtl_draw.c).
 */
#pragma once
#include <stdint.h>

void s8_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
int s8_fd(void);
/* GPU memory: write-combined CPU mapping + GPU address (VA = PA). Small
 * blocks come from shared slabs, large ones are their own allocation. */
typedef struct {
	uint64_t gpu;
	void *cpu;
	uint64_t size;
	int big;
} s8_mem;
int s8_mem_alloc(s8_mem *m, uint64_t size, uint64_t align);
void s8_mem_free(s8_mem *m);
/* The /dev/s8mali allocations alive (slabs and big blocks); returns the count. */
unsigned s8_mem_regions(uint64_t *gpu, void **cpu, uint64_t *size, unsigned max);
uint64_t s8_now_ns(void);
/* Where a process spends its Metal time, logged every 10 s by s8_perf_tick
 * (command buffer execution, GPU vertex/tiler and fragment time, IOSurface
 * mappings with and without the CPU cache flush, texel copies). */
struct s8_perf {
	uint64_t exec_ns, vt_ns, frag_ns, map_ns, copy_bytes;
	/* inside exec: late copies, texture shadows, CPU blits */
	uint64_t late_ns, late_bytes, shadow_ns, shadow_bytes, blit_ns;
	/* while encoding: buffer copies for draws, with the bytes the old 64 KiB
	 * rule would have copied, and the time spent in s8d_draw */
	uint64_t enc_bytes, enc_full_bytes, draw_ns;
	/* command buffer created -> committed, and end of one's execution ->
	 * creation of the next (gaps under 100 ms only: animation) */
	uint64_t open_ns, gap_ns, slot_ns;      /* slot: commits waiting for the GPU queue */
	uint64_t over_us;       /* two GPU jobs at once (pairs) */
	unsigned gaps, pairs;
	uint64_t check_bytes;   /* CPU images hashed instead of copied */
	unsigned cbs, passes, full, preload, maps, flushes, late, blits, enc, draws;
};
extern struct s8_perf s8_perf;
void s8_perf_tick(void);
/* boot-arg NAME ("s8diag=1") present; reads the boot-args once. */
int s8_bootarg(const char *arg);
/* Diagnostics of the glitch hunt (pictures, probes, snapshots): s8diag=1. */
int s8_diag_enabled(void);
