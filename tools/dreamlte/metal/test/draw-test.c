/*
 * Host test of the S8 Metal draw path (s8mtl_draw.c) without a phone.
 *
 * The /dev/s8mali calls are answered here: GPU memory is one host buffer
 * (GPU address = S8T_BASE + offset), and S8MALI_SUBMIT runs Mesa's
 * pandecode over the job chain instead of a GPU, which prints every
 * descriptor and reports malformed ones. The shaders are air2nir's
 * "@test_vs"/"@test_fs"/"@preload" in a cache built by build-draw-test.sh.
 *
 *   draw-test CACHE.s8sc
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "wrap.h"
#include "s8mtl_core.h"
#include "s8mtl_draw.h"
#include "../../s8mali_ioctl.h"

#define S8T_BASE  0x8b0000000ULL
#define S8T_SIZE  (96u << 20)

static uint8_t *mem;
static uint64_t used;
static struct pandecode_context *dec;
static int pairs, submits, failures;
static uint64_t region_gpu[64], region_size[64];
static unsigned nregions;

int s8_diag_enabled(void) { return 1; }
void s8_log(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	printf("S8 MALI| ");
	vprintf(fmt, ap);
	printf("\n");
	va_end(ap);
	if (strstr(fmt, "failed") || strstr(fmt, "bad") || strstr(fmt, "no GPU pipeline"))
		failures++;
}

int s8_fd(void) { return 3; }
uint64_t s8_now_ns(void) { return 0; }
struct s8_perf s8_perf;

int s8_mem_alloc(s8_mem *m, uint64_t size, uint64_t align)
{
	if (align < 64)
		align = 64;
	uint64_t at = (used + align - 1) & ~(align - 1);
	if (at + size > S8T_SIZE)
		return -1;
	used = at + size;
	memset(mem + at, 0xa5, size);   /* not zero: catch fields we never write */
	m->cpu = mem + at;
	m->gpu = S8T_BASE + at;
	m->size = size;
	m->big = 1;
	if (nregions < 64) {
		region_gpu[nregions] = m->gpu;
		region_size[nregions++] = size;
	}
	return 0;
}

void s8_mem_free(s8_mem *m) { (void)m; }

unsigned s8_mem_regions(uint64_t *gpu, void **cpu, uint64_t *size, unsigned max)
{
	unsigned n = 0;
	for (; n < nregions && n < max; n++) {
		gpu[n] = region_gpu[n];
		cpu[n] = mem + (region_gpu[n] - S8T_BASE);
		size[n] = region_size[n];
	}
	return n;
}

/* s8mtl_draw.c's /dev/s8mali requests. */
int ioctl(int fd, unsigned long req, ...)
{
	va_list ap;
	va_start(ap, req);
	void *arg = va_arg(ap, void *);
	va_end(ap);
	(void)fd;
	if (req == S8MALI_INFO) {
		struct s8mali_info *i = arg;
		memset(i, 0, sizeof(*i));
		i->gpu_id = 0x60a00001;
		i->shader_present = 0x17771777;
		i->tiler_features = 0x809;
		i->ready = getenv("S8_NOPAIR") ? 1 : 1 | S8MALI_READY_PAIR;
		i->heap_free = S8T_SIZE;
		return 0;
	}
	if (req == S8MALI_SUBMIT2) {
		struct s8mali_submit2 *t = arg;
		printf("---- pair\n");
		pairs++;
		ioctl(0, S8MALI_SUBMIT, &t->job[0]);
		return ioctl(0, S8MALI_SUBMIT, &t->job[1]);
	}
	if (req == S8MALI_SUBMIT) {
		struct s8mali_submit *s = arg;
		printf("---- submit slot %u jc 0x%llx\n", s->slot, (unsigned long long)s->jc);
		pandecode_jc(dec, s->jc, 0x60a00001);
		s->result = 0;
		submits++;
		/* S8_DUMP_REF=FILE: fail the first vertex/tiler chain (s8mtl_draw.c
		 * then logs its dump) and save the memory as it is to FILE. */
		const char *ref = getenv("S8_DUMP_REF");
		static int failed;
		/* S8_DUMP_FAIL=frag: fail the first fragment chain instead, with a
		 * fault pointer 4 KiB into the tiler heap (a region the dump skips
		 * unless it holds the fault). */
		const char *which = getenv("S8_DUMP_FAIL");
		unsigned fail_slot = which && strcmp(which, "frag") == 0 ? 0 : 1;
		if (ref && fail_slot == 0 && s->slot == 0 && !failed) {
			uint64_t fp = region_gpu[0] + 0x1000;
			memcpy(mem + (s->jc - S8T_BASE) + 8, &fp, 8);
		}
		if (ref && s->slot == fail_slot && !failed++) {
			FILE *f = fopen(ref, "wb");
			if (f) {
				fwrite(mem, 1, used, f);
				fclose(f);
			}
			s->result = 2;
			s->js_status = 8;
		}
		return 0;
	}
	return -1;
}

int main(int argc, char **argv)
{
	if (argc != 2) {
		fprintf(stderr, "usage: %s CACHE.s8sc\n", argv[0]);
		return 2;
	}
	setenv("S8_TEST_CACHE", argv[1], 1);
	mem = aligned_alloc(4096, S8T_SIZE);
	dec = pandecode_create_context(true);  /* decode to stderr */
	pandecode_inject_mmap(dec, S8T_BASE, mem, S8T_SIZE, "s8mali");
	if (s8d_init() != 0)
		return 1;

	struct s8d_pipeline_desc d = { 0 };
	d.vs_name = "@test_vs";
	d.fs_name = "@test_fs";
	d.vs_constants = d.fs_constants = "";
	d.color_format = 80;                    /* BGRA8Unorm */
	d.blending = 1;
	d.write_mask = 0xf;
	d.rgb_op = d.alpha_op = 0;
	d.src_rgb = d.src_alpha = 1;            /* one, one-minus-source-alpha */
	d.dst_rgb = d.dst_alpha = 5;
	d.attribs[0] = (struct s8d_vertex_attrib){ 29, 0, 0 };   /* Float2 */
	d.attribs[1] = (struct s8d_vertex_attrib){ 29, 8, 0 };
	d.layouts[0] = (struct s8d_vertex_layout){ 16, 1, 1 };
	struct s8d_pipeline *p = s8d_pipeline_new(&d, 1);
	if (p == NULL)
		return 1;

	s8_mem target, texmem, vbuf;
	s8_mem_alloc(&target, 256 * 128 * 4, 64);
	s8_mem_alloc(&texmem, 64 * 64 * 4, 64);
	s8_mem_alloc(&vbuf, 4 * 16, 64);
	float v[16] = { -1, -1, 0, 1,   1, -1, 1, 1,   -1, 1, 0, 0,   1, 1, 1, 0 };
	memcpy(vbuf.cpu, v, sizeof(v));
	struct s8d_texture rt = { target.gpu, 256, 128, 256 * 4, 80 };
	struct s8d_texture tex = { texmem.gpu, 64, 64, 64 * 4, 80 };
	struct s8d_sampler smp = { .min_linear = 1, .mag_linear = 1, .normalized = 1 };
	float scale[4] = { 1, 1, 1, 1 }, colour[4] = { 1, 0.5f, 0.25f, 1 };

	for (unsigned load = 1; load <= 2; load++) {
		struct s8d_cmdbuf *cb = s8d_cmdbuf_new();
		double clear[4] = { 0, 0, 1, 1 };
		int pass = s8d_pass_begin(cb, &rt, load, clear);
		s8d_set_pipeline(cb, p);
		s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vbuf.gpu, vbuf.cpu, 64);
		s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, scale, sizeof(scale));
		s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, colour, sizeof(colour));
		s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &tex);
		s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
		s8d_set_viewport(cb, 0, 0, 256, 128, 0, 1);
		s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);            /* triangle strip */
		uint16_t idx[6] = { 0, 1, 2, 2, 1, 3 };
		s8d_draw(cb, 3, 0, 6, 1, 2, 0, idx);             /* indexed triangles */
		s8d_pass_end(cb);
		if (s8d_pass_execute(cb, pass, -1) != 0)
			failures++;
		s8d_cmdbuf_free(cb);
	}
	/* three passes in a row; the third has textured vertices: not paired */
	{
		struct s8d_cmdbuf *cb = s8d_cmdbuf_new();
		double clear[4] = { 0, 0, 1, 1 };
		int id[3];
		for (int k = 0; k < 3; k++) {
			id[k] = s8d_pass_begin(cb, &rt, k ? 1 : 2, clear);
			s8d_set_pipeline(cb, p);
			s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vbuf.gpu, vbuf.cpu, 64);
			s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, scale, sizeof(scale));
			s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, colour, sizeof(colour));
			s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &tex);
			if (k == 2)
				s8d_set_texture(cb, S8D_STAGE_VERTEX, 0, &tex);
			s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
			s8d_set_viewport(cb, 0, 0, 256, 128, 0, 1);
			s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
			s8d_pass_end(cb);
		}
		int before = submits;
		pairs = 0;
		for (int k = 0; k < 3; k++)
			if (s8d_pass_execute(cb, id[k], k < 2 ? id[k + 1] : -1) != 0)
				failures++;
		if (submits - before != 6 || pairs != (getenv("S8_NOPAIR") ? 0 : 1))
			failures++;
		printf("==== overlap: %d jobs, %d pairs\n", submits - before, pairs);
		s8d_cmdbuf_free(cb);
	}
	/* S8_PHOTOS=KEY: PhotosUICore's sprite draw as 0x1a501406c issues it (its
	 * shaders must be in the cache); S8_PHOTOS_IMG=FILE saves the memory. */
	if (getenv("S8_PHOTOS")) {
		struct s8d_pipeline_desc q = { 0 };
		q.vs_name = "vertex_main";
		q.fs_name = "fragment_main";
		q.vs_constants = q.fs_constants = getenv("S8_PHOTOS");
		q.color_format = 80;
		q.write_mask = 0xf;
		struct s8d_pipeline *pp = s8d_pipeline_new(&q, 7);
		static const unsigned len[7] = { 272, 54 * 12, 3 * 4, 8 * 20, 8 * 160, 3 * 48, 4 * 16 };
		s8_mem b[7];
		struct s8d_cmdbuf *cb = s8d_cmdbuf_new();
		double clear[4] = { 0, 0, 1, 1 };
		int pass = s8d_pass_begin(cb, &rt, 2, clear);
		for (int k = 0; k < 7; k++) {
			s8_mem_alloc(&b[k], len[k], 256);
			memset(b[k].cpu, 0, len[k]);
			printf("==== photos buffer %d at 0x%llx\n", k, (unsigned long long)b[k].gpu);
			s8d_set_buffer(cb, S8D_STAGE_VERTEX, k, b[k].gpu, b[k].cpu, len[k]);
		}
		s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, b[0].cpu, 272);
		s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 1, b[0].cpu, 32);
		s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &tex);
		s8_mem cube;
		s8_mem_alloc(&cube, 64 * 16 * 16, 64);
		struct s8d_texture cubetex = { cube.gpu, 16, 16, 64, 70, 16 };  /* a colour cube */
		s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 2, &cubetex);
		s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
		s8d_set_viewport(cb, 0, 0, 256, 128, 0, 1);
		s8d_set_pipeline(cb, pp);
		s8d_draw(cb, 3, 0, 54, 3, 0, 0, NULL);
		s8d_pass_end(cb);
		if (pp == NULL || s8d_pass_execute(cb, pass, -1) != 0)
			failures++;
		if (getenv("S8_PHOTOS_IMG")) {
			FILE *f = fopen(getenv("S8_PHOTOS_IMG"), "wb");
			fwrite(mem, 1, used, f);
			fclose(f);
		}
	}
	printf("==== %d submits, %d failures\n", submits, failures);
	return failures ? 1 : 0;
}
