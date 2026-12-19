/*
 * S8MaliMetal stage 3: Metal render passes on the Mali-G71 (Bifrost v6).
 *
 * After PanVK's job-manager path (src/panfrost/vulkan/jm in Mesa 25.2.8),
 * reduced to what CoreAnimation asks for: one colour attachment, no depth or
 * stencil, no MSAA. Descriptors are packed with Mesa's genxml headers into
 * per-command-buffer GPU memory (write-combined, VA = PA, see s8mtl_core.m)
 * while the encoders record, so executing a pass only finishes its
 * framebuffer, tiler and thread storage descriptors and submits:
 *
 *   slot 1: per draw a VERTEX job (vertex shader -> varying buffers) and a
 *           TILER job (primitive assembly, binning into the tiler heap);
 *   slot 0: one FRAGMENT job over the render target's 16x16 tiles; its
 *           framebuffer descriptor clears the tile buffer, or reloads the
 *           target with the "@preload" frame shader (MTLLoadActionLoad).
 *
 * Shader ABI (tools/dreamlte/metal/air2nir.cpp): Metal constant buffer N is
 * UBO N, device buffers are 64-bit addresses in UBO 30, function constants
 * UBO 29 (index * 16: value, +8 defined), the shader's constant tables UBO
 * 28, viewport scale/offset and render target conversions UBO 31; textures
 * 0..30 plus a transparent 1x1 at 31; samplers 0..15, inline samplers from
 * 16; stage_in attribute L is attribute L; varyings are linked by location
 * (one table for all shaders of a cache).
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#ifndef S8_TEST
#include <sys/sysctl.h>
#endif

#include "genxml/gen_macros.h"
#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_util.h"
#include "util/blend.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "compiler/shader_enums.h"

#include "s8mtl_core.h"
#include "s8mtl_draw.h"
#include "../s8mali_ioctl.h"

#define S8_UBO_DATA     28
#define S8_UBO_FC       29
#define S8_UBO_ADDRS    30
#define S8_UBO_SYSVALS  31
#define S8_UBO_COUNT    32
#define S8_TEX_COUNT    32
#define S8_NULL_TEXTURE 31
#define S8_SAMPLER_COUNT 32
#define S8_INLINE_SAMPLER_BASE 16
/* UBO S8_UBO_SYSVALS layout (air2nir.cpp) */
#define S8_SV_VERTEX_OFFSET 96
#define S8_SV_TEX_SIZE  128
#define S8_SV_SIZE      (128 + 32 * 8)

#define S8_CACHE_PATH   "/System/Library/Extensions/S8MaliMetal.bundle/quartzcore.s8sc"
/* Tiler heap: 32 MiB was too small for CoreAnimation's frames (boot coh:
 * Settings cells whole, half or missing with right geometry; panfrost uses
 * 128 MiB on the same GPU, budgeting the bins against all of it).
 * backboardd gets 128 MiB, other processes 32; boot-arg s8heap=MiB. */
#define S8_ZEROS (0x100000 + 0x10000)
#define S8_TILER_HEAP   (s8g.heap_size)
#define S8_TILE_SIZE    (16 * 16)
#define S8_CHUNK        (1u << 20)

/* Varying buffers, as PanVK's PANVK_VARY_BUF_*. */
enum { S8_VARY_GENERAL, S8_VARY_POSITION, S8_VARY_PSIZ, S8_VARY_COUNT };

/* ---- fixed-function blending (libs8mesa: Mesa's pan_blend.c, FF part) ---- */

struct pan_blend_equation {
	unsigned blend_enable : 1;
	enum pipe_blend_func rgb_func : 3;
	enum pipe_blendfactor rgb_src_factor : 5;
	enum pipe_blendfactor rgb_dst_factor : 5;
	enum pipe_blend_func alpha_func : 3;
	enum pipe_blendfactor alpha_src_factor : 5;
	enum pipe_blendfactor alpha_dst_factor : 5;
	unsigned color_mask : 4;
	unsigned padding : 1;
};
bool pan_blend_can_fixed_function(const struct pan_blend_equation equation, bool supports_2src);
void pan_blend_to_fixed_function_equation(const struct pan_blend_equation equation,
    struct MALI_BLEND_EQUATION *out);
bool pan_blend_is_opaque(const struct pan_blend_equation equation);
bool pan_blend_alpha_zero_nop(const struct pan_blend_equation eq);
bool pan_blend_alpha_one_store(const struct pan_blend_equation eq);
bool pan_blend_reads_dest(const struct pan_blend_equation equation);
unsigned pan_blend_constant_mask(const struct pan_blend_equation eq);

/* ---- GPU memory arenas ---- */

/* Descriptor memory comes from 1 MiB chunks; a command buffer keeps its
 * chunks until it is freed, then they go back to a shared pool. */
struct s8_chunk {
	s8_mem mem;
	uint64_t used;
	struct s8_chunk *next;
};

static pthread_mutex_t s8_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static struct s8_chunk *s8_pool;

struct s8_arena {
	struct s8_chunk *chunks;        /* current first */
	struct s8_chunk *big;           /* allocations above a chunk */
};

struct s8_ptr {
	void *cpu;
	uint64_t gpu;
};

/*
 * Candidate workarounds, chosen at boot by the stress test (s8d_selftest)
 * among those that drew its fixed frames without losing a triangle:
 *  touch   a new arena chunk is written by the CPU (zeros) and a DSB issued
 *          before use (boot stress3: only passes that needed new chunks lost
 *          their geometry)
 *  heapclr the tiler heap's first MiB is zeroed before each pass
 *  hmask1  tiler hierarchy reduced to the 16x16 level
 *  barrier vertex and tiler jobs carry the job barrier bit
 *  ips1    DRAW.instance_primitive_size 1 for single instances (gallium)
 *  nopf    jobs suppress prefetch
 */
static struct {
	bool touch, heapclr, hmask1, barrier, ips1, nopf;
} s8w;

/* every pooled chunk returned to the kernel (stress test: passes on fresh
 * GPU memory) */
static void s8_pool_drain(void);

static struct s8_chunk *s8_chunk_get(void)
{
	pthread_mutex_lock(&s8_pool_lock);
	struct s8_chunk *c = s8_pool;
	if (c != NULL)
		s8_pool = c->next;
	pthread_mutex_unlock(&s8_pool_lock);
	if (c == NULL) {
		c = calloc(1, sizeof(*c));
		if (c == NULL || s8_mem_alloc(&c->mem, S8_CHUNK, 4096) != 0) {
			free(c);
			return NULL;
		}
		if (s8w.touch) {
			memset(c->mem.cpu, 0, S8_CHUNK);
#ifdef __aarch64__
			__asm__ volatile("dsb sy" ::: "memory");
#endif
		}
	}
	c->used = 0;
	c->next = NULL;
	return c;
}

static void s8_pool_drain(void)
{
	pthread_mutex_lock(&s8_pool_lock);
	struct s8_chunk *c = s8_pool;
	s8_pool = NULL;
	pthread_mutex_unlock(&s8_pool_lock);
	while (c != NULL) {
		struct s8_chunk *n = c->next;
		s8_mem_free(&c->mem);
		free(c);
		c = n;
	}
}

static void s8_arena_release(struct s8_arena *a)
{
	while (a->chunks != NULL) {
		struct s8_chunk *c = a->chunks;
		a->chunks = c->next;
		pthread_mutex_lock(&s8_pool_lock);
		c->next = s8_pool;
		s8_pool = c;
		pthread_mutex_unlock(&s8_pool_lock);
	}
	while (a->big != NULL) {
		struct s8_chunk *c = a->big;
		a->big = c->next;
		s8_mem_free(&c->mem);
		free(c);
	}
}

static struct s8_ptr s8_alloc(struct s8_arena *a, uint64_t size, uint64_t align)
{
	struct s8_ptr p = { NULL, 0 };
	if (align < 16)
		align = 16;
	if (size > S8_CHUNK / 2) {
		struct s8_chunk *c = calloc(1, sizeof(*c));
		if (c == NULL || s8_mem_alloc(&c->mem, size, 4096) != 0) {
			free(c);
			return p;
		}
		c->next = a->big;
		a->big = c;
		p.cpu = c->mem.cpu;
		p.gpu = c->mem.gpu;
		return p;
	}
	struct s8_chunk *c = a->chunks;
	uint64_t at = c ? ALIGN_POT(c->used, align) : 0;
	if (c == NULL || at + size > S8_CHUNK) {
		c = s8_chunk_get();
		if (c == NULL)
			return p;
		c->next = a->chunks;
		a->chunks = c;
		at = 0;
	}
	c->used = at + size;
	p.cpu = (uint8_t *)c->mem.cpu + at;
	p.gpu = c->mem.gpu + at;
	return p;
}

#define s8_alloc_desc(a, T) s8_alloc(a, pan_size(T), pan_alignment(T))
#define s8_alloc_descs(a, n, T) s8_alloc(a, (uint64_t)(n) * pan_size(T), pan_alignment(T))

/* ---- the shader cache (S8SC of air2nir S8SH blobs) ---- */

struct s8_constant {
	uint32_t index, bits;
	char name[48];
};

struct s8_shader {
	char name[64];
	unsigned stage;                 /* 0 vertex, 4 fragment */
	unsigned work_regs, attribute_count, ubo_count, texture_count, sampler_count;
	unsigned nvar;
	struct { uint32_t location, format; } var[64];   /* one per slot up to the highest */
	unsigned ninline;
	uint64_t inline_state[16];
	uint32_t fs_flags;              /* 1 discard, 2 frag coord, 4 depth, 8 reads fb */
	struct mali_renderer_state_packed rsd;
	unsigned ptr_word;
	unsigned nconst;
	struct s8_constant *consts;
	uint32_t rt_regfmt[8];
	uint32_t data_size;
	uint64_t data_gpu;              /* UBO 28 */
	uint32_t tls_size;
	uint32_t writes_psiz;
	uint64_t code_gpu;
	uint32_t code_size;
	uint32_t ubo_bytes[S8_UBO_DATA];        /* bytes read of each buffer, ~0 unknown (air2nir ubo_bounds) */
	int bad;                        /* failed to parse or upload */
};

static struct {
	pthread_mutex_t lock;
	int state;                      /* 0 not tried, 1 ready, -1 unusable */
	uint8_t *file;
	size_t size;
	unsigned count;
	struct s8_shader *shaders;      /* parsed on first use */
	uint8_t *parsed;
	s8_mem tiler_heap;
	s8_mem tiler_heap2;             /* the next pass's, while this one's is read (s8_pair) */
	s8_mem tls;
	uint32_t tls_per_thread;        /* the size tls was made for */
	s8_mem statics;                 /* sample positions, null texture */
	s8_mem zeros;                   /* what an unbound device buffer reads */
	uint64_t null_texture_desc;     /* the 1x1 texture descriptor */
	uint64_t sample_positions;
	struct s8_arena pipelines;      /* per-pipeline constant memory */
	unsigned core_id_range, threads_per_core;
	uint32_t tiler_features;
	unsigned deriv;                 /* shaders with derivatives: 0 as they are, else NAME#deriv (self-test) */
	bool full_copy;                 /* boot-arg s8fullcopy=1: 64 KiB buffer copies, as before */
	bool intersect;                 /* reload only tiles with primitives (self-test, s8isect=0) */
	bool canaries;                  /* measure the tiler heap use (s8diag=1) */
	bool no_spec;                   /* boot-arg s8spec=0: generic shaders only */
	bool idx_copy;                  /* boot-arg s8idxcopy=1: indices copied into the arena */
	bool raw_rt_ok;                 /* RAW render targets (RGBA16F) proven by the self-test */
	bool selftesting;
	bool stress_heapclear;          /* stress test: zero the tiler heap's first MiB per pass */
	uint32_t heap_size;             /* tiler heap bytes */
	bool pair;                      /* a pass's vertex work runs during the last one's fragment work */
	unsigned heap_peak_mb;          /* highest canary the tiler overwrote */
} s8g = { .lock = PTHREAD_MUTEX_INITIALIZER };

static uint32_t rd32(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, 4);
	return v;
}

static int s8_upload(s8_mem *m, const void *data, uint64_t size, uint64_t align)
{
	if (s8_mem_alloc(m, size ? size : 1, align) != 0)
		return -1;
	if (size)
		memcpy(m->cpu, data, size);
	return 0;
}

static uint32_t s8_next32(const uint8_t **p, const uint8_t *end, int *short_read)
{
	if (end - *p < 4) {
		*short_read = 1;
		return 0;
	}
	*p += 4;
	return rd32(*p - 4);
}

/* S8SH v2, see air2nir.cpp. */
static int s8_parse_shader(struct s8_shader *s, const uint8_t *b, uint32_t size)
{
	const uint8_t *p = b, *end = b + size;
	int short_read = 0;
#define NEED(n) do { if ((size_t)(end - p) < (size_t)(n)) return -1; } while (0)
#define U32() s8_next32(&p, end, &short_read)
	if (U32() != 0x48533853 || U32() != 2)
		return -1;
	s->stage = U32();
	s->code_size = U32();
	s->work_regs = U32();
	s->attribute_count = U32();
	s->ubo_count = U32();
	s->texture_count = U32();
	s->sampler_count = U32();
	s->nvar = U32();
	if (s->nvar > 64)
		return -1;
	for (unsigned i = 0; i < s->nvar; i++) {
		s->var[i].location = U32();
		s->var[i].format = U32();
	}
	s->ninline = U32();
	if (s->ninline > 16)
		return -1;
	for (unsigned i = 0; i < s->ninline; i++) {
		uint64_t lo = U32();
		s->inline_state[i] = lo | (uint64_t)U32() << 32;
	}
	s->fs_flags = U32();
	unsigned nw = U32();
	if (nw * 4 != sizeof(s->rsd))
		return -1;
	for (unsigned i = 0; i < nw; i++)
		s->rsd.opaque[i] = U32();
	/* Preload.uniform_count (bits 15-21) of both programs: the draws pass no
	 * push constants, so a count is an MMU fault at 0 (archives made before
	 * mesa-patches/0004 have some). */
	s->rsd.opaque[12] &= ~(0x7fu << 15);
	s->rsd.opaque[13] &= ~(0x7fu << 15);
	s->ptr_word = U32();
	s->nconst = U32();
	if (s->nconst > 256)
		return -1;
	s->consts = calloc(s->nconst ? s->nconst : 1, sizeof(*s->consts));
	for (unsigned i = 0; i < s->nconst; i++) {
		s->consts[i].index = U32();
		s->consts[i].bits = U32();
		NEED(48);
		memcpy(s->consts[i].name, p, 48);
		s->consts[i].name[47] = 0;
		p += 48;
	}
	for (unsigned i = 0; i < 8; i++)
		s->rt_regfmt[i] = U32();
	s->data_size = U32();
	NEED(s->data_size);
	const uint8_t *data = p;
	p += s->data_size;
	s->tls_size = U32();
	s->writes_psiz = U32();
	if (short_read)
		return -1;
	NEED(s->code_size);
	for (unsigned i = 0; i < S8_UBO_DATA; i++)
		s->ubo_bytes[i] = ~0u;
	const uint8_t *tr = p + s->code_size;
	if ((size_t)(end - tr) >= 4 + sizeof(s->ubo_bytes) && rd32(tr) == 0x5a534255 /* "UBSZ" */)
		memcpy(s->ubo_bytes, tr + 4, sizeof(s->ubo_bytes));
	s8_mem code, cdata;
	/* Bifrost fetches instructions in 128-byte clauses: pad the end. */
	if (s8_mem_alloc(&code, s->code_size + 256, 128) != 0)
		return -1;
	memcpy(code.cpu, p, s->code_size);
	s->code_gpu = code.gpu;
	if (s->data_size) {
		if (s8_upload(&cdata, data, s->data_size, 16) != 0)
			return -1;
		s->data_gpu = cdata.gpu;
	}
	/* Where every shader lives, to place fault pointers (s8_shader sets
	 * the name before parsing). */
	s8_log("MTL shader %.40s: code 0x%llx+0x%x data 0x%llx+0x%x", s->name,
	    (unsigned long long)s->code_gpu, s->code_size, (unsigned long long)s->data_gpu, s->data_size);
#undef U32
#undef NEED
	/* The RSD template carries shader pointer 0: patch in the code. */
	s->rsd.opaque[s->ptr_word] |= (uint32_t)s->code_gpu;
	s->rsd.opaque[s->ptr_word + 1] |= (uint32_t)(s->code_gpu >> 32);
	return 0;
}

static struct s8_shader *s8_shader_find(const char *name, bool quiet)
{
	if (name == NULL)
		return NULL;
	for (unsigned i = 0; i < s8g.count; i++) {
		const uint8_t *e = s8g.file + 12 + i * 72;
		if (strncmp((const char *)e, name, 64) != 0)
			continue;
		struct s8_shader *s = &s8g.shaders[i];
		if (!s8g.parsed[i]) {
			s8g.parsed[i] = 1;
			uint32_t off = rd32(e + 64), size = rd32(e + 68);
			memcpy(s->name, e, 63);
			if (off > s8g.size || size > s8g.size - off || s8_parse_shader(s, s8g.file + off, size) != 0) {
				s->bad = 1;
				s8_log("MTL shader %s: bad cache entry", name);
			}
		}
		return s->bad ? NULL : s;
	}
	if (!quiet)
		s8_log("MTL shader %s: not in the cache", name);
	return NULL;
}

/* NAME, or the kind of it whose derivatives work on this GPU (s8_deriv_test;
 * only shaders that use derivatives have NAME#1 and NAME#2). */
static struct s8_shader *s8_shader_kind(const char *name, bool quiet)
{
	if (name != NULL && s8g.deriv != 0) {
		char kind[64];
		snprintf(kind, sizeof(kind), "%.60s#%u", name, s8g.deriv);
		struct s8_shader *s = s8_shader_find(kind, true);
		if (s != NULL)
			return s;
	}
	return s8_shader_find(name, quiet);
}

static struct s8_shader *s8_shader(const char *name)
{
	return s8_shader_kind(name, false);
}

/*
 * A function with constants: its specialisation when the cache has one
 * (constants folded at build time: CoreAnimation's uber shader is 366 KiB
 * generic, far smaller specialised), else the generic shader that reads
 * them from UBO 29.
 */
/*
 * Partial specialisations (air2nir -P): some constants folded as zero, the
 * others still read from UBO 29, so one shader serves every key with those
 * zeros. PhotosUICore's fragment_main interprets opcodes (@2 colour program,
 * @5..@7 effect) that are mostly 0: 138 KiB generic, 3 KiB without them.
 * Cache name: NAME@hash of "~@2=0x0;@5=0x0;...", most folded first.
 */
static bool s8_constant_zero(const char *constants, const char *entry, size_t len)
{
	const char *k = constants;
	while (k != NULL && *k) {
		const char *semi = strchr(k, ';');
		size_t l = semi ? (size_t)(semi - k) : strlen(k);
		if (l == len && strncmp(k, entry, len) == 0)
			return true;
		k = semi ? semi + 1 : NULL;
	}
	return false;
}

static struct s8_shader *s8_shader_partial(const char *name, const char *constants)
{
	static const char *const sets[] = {
		"~@2=0x0;@5=0x0;@6=0x0;@7=0x0", "~@2=0x0", "~@5=0x0;@6=0x0;@7=0x0",
	};
	if (strcmp(name, "fragment_main") != 0)
		return NULL;
	for (unsigned i = 0; i < sizeof(sets) / sizeof(sets[0]); i++) {
		bool all = true;
		for (const char *k = sets[i] + 1; k != NULL && all;) {
			const char *semi = strchr(k, ';');
			all = s8_constant_zero(constants, k, semi ? (size_t)(semi - k) : strlen(k));
			k = semi ? semi + 1 : NULL;
		}
		if (!all)
			continue;
		char key[64];
		snprintf(key, sizeof(key), "%.40s@%016llx", name, (unsigned long long)s8d_key_hash(sets[i]));
		struct s8_shader *s = s8_shader_kind(key, true);
		if (s != NULL) {
			s8_log("MTL shader %s: partial %s", name, sets[i]);
			return s;
		}
	}
	return NULL;
}

static struct s8_shader *s8_shader_for(const char *name, const char *constants, bool *spec)
{
	*spec = false;
	if (name != NULL && constants != NULL && constants[0] && !s8g.no_spec) {
		char key[64];
		snprintf(key, sizeof(key), "%.40s@%016llx", name, (unsigned long long)s8d_key_hash(constants));
		struct s8_shader *s = s8_shader_kind(key, true);
		if (s != NULL) {
			*spec = true;
			return s;
		}
		s = s8_shader_partial(name, constants);
		if (s != NULL)
			return s;
	}
	return s8_shader(name);
}

/* ---- device ---- */

int s8d_init(void)
{
	pthread_mutex_lock(&s8g.lock);
	if (s8g.state != 0) {
		int r = s8g.state > 0 ? 0 : -1;
		pthread_mutex_unlock(&s8g.lock);
		return r;
	}
	s8g.state = -1;
	s8g.pair = true;
#ifndef S8_TEST
	/* boot-arg s8draw=0 keeps stage 2 (no GPU draws) without a rebuild */
	char args[1024] = "";
	size_t alen = sizeof(args) - 1;
	if (sysctlbyname("kern.bootargs", args, &alen, NULL, 0) == 0 && strstr(args, "s8draw=0") != NULL) {
		s8_log("MTL draw: off (s8draw=0)");
		goto out;
	}
	/* s8spec=0: never use the cache's specialisations (s8_shader_for) */
	s8g.no_spec = strstr(args, "s8spec=0") != NULL;
	s8g.full_copy = strstr(args, "s8fullcopy=1") != NULL;
	s8g.canaries = s8_diag_enabled();
	s8g.pair = strstr(args, "s8pair=0") == NULL;
	if (s8g.no_spec)
		s8_log("MTL draw: specialised shaders off (s8spec=0)");
	s8g.idx_copy = strstr(args, "s8idxcopy=1") != NULL;
	if (s8g.idx_copy)
		s8_log("MTL draw: indices copied into the arena (s8idxcopy=1)");
	{
		const char *getprogname(void);
		const char *pn = getprogname();
		unsigned mb = pn != NULL && strcmp(pn, "backboardd") == 0 ? 32 : 16;
		/* The GPU memory of all programs is 256 MiB. 128 MiB here left
		 * full-screen textures without memory (S8+ boot "bounds": 53
		 * failed allocations, sampled as the null texture), while the
		 * canaries never saw more than 2 MiB used by a pass. */
		const char *h = strstr(args, "s8heap=");
		if (h != NULL && atoi(h + 7) >= 8 && atoi(h + 7) <= 256)
			mb = atoi(h + 7);
		s8g.heap_size = mb << 20;
	}
#else
	s8g.heap_size = 32u << 20;
	s8g.intersect = getenv("S8_TEST_INTERSECT") != NULL;
#endif
	struct s8mali_info info = { 0 };
	if (s8_fd() < 0 || ioctl(s8_fd(), S8MALI_INFO, &info) != 0 || !info.ready) {
		s8_log("MTL draw: no GPU (/dev/s8mali)");
		goto out;
	}
	const char *path = S8_CACHE_PATH;
#ifdef S8_TEST
	path = getenv("S8_TEST_CACHE");         /* test/draw-test.c */
#endif
	int fd = open(path, O_RDONLY);
	struct stat st;
	if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 12) {
		s8_log("MTL draw: no shader cache %s", path);
		if (fd >= 0)
			close(fd);
		goto out;
	}
	s8g.size = (size_t)st.st_size;
	s8g.file = malloc(s8g.size);
	size_t got = 0;
	while (s8g.file && got < s8g.size) {
		ssize_t n = read(fd, s8g.file + got, s8g.size - got);
		if (n <= 0)
			break;
		got += (size_t)n;
	}
	close(fd);
	if (got != s8g.size || memcmp(s8g.file, "S8SC", 4) != 0 || rd32(s8g.file + 4) != 1) {
		s8_log("MTL draw: bad shader cache");
		goto out;
	}
	s8g.count = rd32(s8g.file + 8);
	if (12 + (uint64_t)s8g.count * 72 > s8g.size)
		goto out;
	s8g.shaders = calloc(s8g.count, sizeof(*s8g.shaders));
	s8g.parsed = calloc(s8g.count, 1);
	if (s8_mem_alloc(&s8g.tiler_heap, S8_TILER_HEAP, 4096) != 0 ||
	    s8_mem_alloc(&s8g.statics, 4096, 4096) != 0 || s8_mem_alloc(&s8g.zeros, S8_ZEROS, 4096) != 0) {
		s8_log("MTL draw: no GPU memory for the tiler heap");
		goto out;
	}
	/* Single-sampled positions as pan_samples.c (mali-blit-gen.c): position
	 * 0 and the origin at 128,128. */
	uint32_t centre = 128u | (128u << 16);
	uint8_t *st8 = s8g.statics.cpu;
	memcpy(st8, &centre, 4);
	memcpy(st8 + 32 * 4, &centre, 4);
	s8g.sample_positions = s8g.statics.gpu;
	/* Null texture: 1x1 transparent black RGBA8 at +0x400, its surface at
	 * +0x440, its descriptor at +0x480. */
	memset(st8 + 0x400, 0, 64);
	memset(st8 + 0x500, 0, 64);     /* unbound UBOs */
	pan_cast_and_pack(st8 + 0x440, SURFACE_WITH_STRIDE, cfg) {
		cfg.pointer = s8g.statics.gpu + 0x400;
		cfg.row_stride = 64;
	}
	pan_cast_and_pack(st8 + 0x480, TEXTURE, cfg) {
		cfg.dimension = MALI_TEXTURE_DIMENSION_2D;
		cfg.format = GENX(pan_format_from_pipe_format)(PIPE_FORMAT_R8G8B8A8_UNORM)->hw;
		cfg.width = 1;
		cfg.height = 1;
		cfg.swizzle = pan_get_default_swizzle(4);
		cfg.texel_ordering = MALI_TEXTURE_LAYOUT_LINEAR;
		cfg.levels = 1;
		cfg.surfaces = s8g.statics.gpu + 0x440;
		cfg.array_size = 1;
		cfg.depth = 1;
	}
	s8g.null_texture_desc = s8g.statics.gpu + 0x480;
	s8g.tiler_features = info.tiler_features;
	s8g.pair &= (info.ready & S8MALI_READY_PAIR) != 0;
	s8g.core_id_range = util_last_bit(info.shader_present);
	/* Thread storage instances per core (Mesa pan_query_thread_tls_alloc):
	 * the S8's G71 reads THREAD_TLS_ALLOC 0, THREAD_MAX_THREADS 0x180. */
	s8g.threads_per_core = 384;
	s8g.state = 1;
	s8_log("MTL draw: %u shaders in the cache, tiler heap %u MiB, %u cores, overlap %s",
	    s8g.count, S8_TILER_HEAP >> 20, util_bitcount(info.shader_present),
	    s8g.pair ? "on" : "off");
out:
	pthread_mutex_unlock(&s8g.lock);
	return s8g.state > 0 ? 0 : -1;
}

/* Thread local storage for a pass: one stack per thread on every core. */
static uint64_t s8_tls(uint32_t per_thread)
{
	if (per_thread == 0)
		return 0;
	pthread_mutex_lock(&s8g.lock);
	if (per_thread > s8g.tls_per_thread) {
		unsigned size = pan_get_total_stack_size(per_thread, s8g.threads_per_core, s8g.core_id_range);
		s8_mem_free(&s8g.tls);
		if (s8_mem_alloc(&s8g.tls, size, 4096) == 0) {
			s8g.tls_per_thread = per_thread;
		} else {
			s8g.tls_per_thread = 0;
			s8_log("MTL draw: no %u KiB for thread storage", size >> 10);
		}
	}
	uint64_t r = s8g.tls_per_thread ? s8g.tls.gpu : 0;
	pthread_mutex_unlock(&s8g.lock);
	return r;
}

/* ---- formats ---- */

static enum pipe_format s8_pixel_format(uint32_t mtl)
{
	switch (mtl) {
	case 1: return PIPE_FORMAT_A8_UNORM;
	case 10: return PIPE_FORMAT_R8_UNORM;
	case 11: return PIPE_FORMAT_R8_SRGB;
	case 25: return PIPE_FORMAT_R16_FLOAT;
	case 30: return PIPE_FORMAT_R8G8_UNORM;
	case 55: return PIPE_FORMAT_R32_FLOAT;
	case 65: return PIPE_FORMAT_R16G16_FLOAT;
	case 70: return PIPE_FORMAT_R8G8B8A8_UNORM;
	case 71: return PIPE_FORMAT_R8G8B8A8_SRGB;
	case 80: return PIPE_FORMAT_B8G8R8A8_UNORM;
	case 81: return PIPE_FORMAT_B8G8R8A8_SRGB;
	case 90: return PIPE_FORMAT_R10G10B10A2_UNORM;
	case 94: return PIPE_FORMAT_B10G10R10A2_UNORM;
	case 105: return PIPE_FORMAT_R32G32_FLOAT;
	case 20: return PIPE_FORMAT_R16_UNORM;
	case 60: return PIPE_FORMAT_R16G16_UNORM;
	case 110: return PIPE_FORMAT_R16G16B16A16_UNORM;        /* Photos: 16-bit PNGs (screenshots) */
	case 112: return PIPE_FORMAT_R16G16B16A16_SNORM;
	case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT;
	case 125: return PIPE_FORMAT_R32G32B32A32_FLOAT;
	case 43: return PIPE_FORMAT_B5G5R5A1_UNORM;
	/* Extended-range display formats (BGR10_XR and its private 32-bit
	 * relatives 550/551; boot 51: CoreAnimation renders the display in
	 * them). The Mali has no XR encoding: they are stored as plain
	 * BGRA8, and the kernel presents their 'b3a8' surfaces as BGRA. */
	case 550:
	case 554: return PIPE_FORMAT_B8G8R8A8_UNORM;
	/* 542: chronod's lock screen widget surfaces ('_RB4', two planes like
	 * 'b3a8', 4 bytes a pixel in plane 0: 2048 bytes a row at 510 wide);
	 * boot mps1 skipped every pass on them. Stored as BGRA8 too. */
	case 542: return PIPE_FORMAT_B8G8R8A8_UNORM;
	case 551:
	case 555: return PIPE_FORMAT_B8G8R8A8_SRGB;
	default: return PIPE_FORMAT_NONE;
	}
}

static enum pipe_format s8_vertex_format(uint32_t f)
{
	switch (f) {
	case 1: return PIPE_FORMAT_R8G8_UINT;
	case 3: return PIPE_FORMAT_R8G8B8A8_UINT;
	case 7: return PIPE_FORMAT_R8G8_UNORM;
	case 8: return PIPE_FORMAT_R8G8B8_UNORM;
	case 9: return PIPE_FORMAT_R8G8B8A8_UNORM;
	case 10: return PIPE_FORMAT_R8G8_SNORM;
	case 12: return PIPE_FORMAT_R8G8B8A8_SNORM;
	case 13: return PIPE_FORMAT_R16G16_UINT;
	case 15: return PIPE_FORMAT_R16G16B16A16_UINT;
	case 16: return PIPE_FORMAT_R16G16_SINT;
	case 18: return PIPE_FORMAT_R16G16B16A16_SINT;
	case 19: return PIPE_FORMAT_R16G16_UNORM;
	case 21: return PIPE_FORMAT_R16G16B16A16_UNORM;
	case 22: return PIPE_FORMAT_R16G16_SNORM;
	case 24: return PIPE_FORMAT_R16G16B16A16_SNORM;
	case 25: return PIPE_FORMAT_R16G16_FLOAT;
	case 26: return PIPE_FORMAT_R16G16B16_FLOAT;
	case 27: return PIPE_FORMAT_R16G16B16A16_FLOAT;
	case 28: return PIPE_FORMAT_R32_FLOAT;
	case 29: return PIPE_FORMAT_R32G32_FLOAT;
	case 30: return PIPE_FORMAT_R32G32B32_FLOAT;
	case 31: return PIPE_FORMAT_R32G32B32A32_FLOAT;
	case 32: return PIPE_FORMAT_R32_SINT;
	case 33: return PIPE_FORMAT_R32G32_SINT;
	case 34: return PIPE_FORMAT_R32G32B32_SINT;
	case 35: return PIPE_FORMAT_R32G32B32A32_SINT;
	case 36: return PIPE_FORMAT_R32_UINT;
	case 37: return PIPE_FORMAT_R32G32_UINT;
	case 38: return PIPE_FORMAT_R32G32B32_UINT;
	case 39: return PIPE_FORMAT_R32G32B32A32_UINT;
	case 42: return PIPE_FORMAT_B8G8R8A8_UNORM;
	case 45: return PIPE_FORMAT_R8_UINT;
	case 47: return PIPE_FORMAT_R8_UNORM;
	case 49: return PIPE_FORMAT_R16_UINT;
	case 51: return PIPE_FORMAT_R16_UNORM;
	case 53: return PIPE_FORMAT_R16_FLOAT;
	default: return PIPE_FORMAT_NONE;
	}
}

static enum pipe_blendfactor s8_blend_factor(unsigned f, bool *ok)
{
	switch (f) {
	case 0: return PIPE_BLENDFACTOR_ZERO;
	case 1: return PIPE_BLENDFACTOR_ONE;
	case 2: return PIPE_BLENDFACTOR_SRC_COLOR;
	case 3: return PIPE_BLENDFACTOR_INV_SRC_COLOR;
	case 4: return PIPE_BLENDFACTOR_SRC_ALPHA;
	case 5: return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
	case 6: return PIPE_BLENDFACTOR_DST_COLOR;
	case 7: return PIPE_BLENDFACTOR_INV_DST_COLOR;
	case 8: return PIPE_BLENDFACTOR_DST_ALPHA;
	case 9: return PIPE_BLENDFACTOR_INV_DST_ALPHA;
	case 10: return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
	case 11: return PIPE_BLENDFACTOR_CONST_COLOR;
	case 12: return PIPE_BLENDFACTOR_INV_CONST_COLOR;
	case 13: return PIPE_BLENDFACTOR_CONST_ALPHA;
	case 14: return PIPE_BLENDFACTOR_INV_CONST_ALPHA;
	default: *ok = false; return PIPE_BLENDFACTOR_ONE;
	}
}

static enum pipe_blend_func s8_blend_op(unsigned op)
{
	switch (op) {
	case 1: return PIPE_BLEND_SUBTRACT;
	case 2: return PIPE_BLEND_REVERSE_SUBTRACT;
	case 3: return PIPE_BLEND_MIN;
	case 4: return PIPE_BLEND_MAX;
	default: return PIPE_BLEND_ADD;
	}
}

/* Render target writeback/internal formats and swizzle (pan_desc.c
 * get_rt_formats). */
/* Formats the blend unit cannot blend (RGBA16F: CoreAnimation's blur and
 * material targets) are stored RAW, written through the OPAQUE conversion
 * (as pan_blend_get_internal_desc does for blend shaders); used only once
 * the self-test proved it on the GPU (s8g.raw_rt_ok). */
static bool s8_rt_is_raw(enum pipe_format pf)
{
	const struct pan_blendable_format *bf = GENX(pan_blendable_format_from_pipe_format)(pf);
	return bf == NULL || !bf->internal;
}

static bool s8_rt_formats(enum pipe_format pf, uint32_t *writeback, uint32_t *internal, uint32_t *swizzle)
{
	const struct util_format_description *desc = util_format_description(pf);
	const struct pan_blendable_format *bf = GENX(pan_blendable_format_from_pipe_format)(pf);
	if (desc == NULL)
		return false;
	unsigned char sw[4] = { PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W };
	if (bf == NULL || !bf->internal) {
		/* get_rt_formats' RAW case */
		unsigned bits = desc->block.bits;
		switch (bits) {
		case 32: *writeback = MALI_COLOR_FORMAT_RAW32; break;
		case 64: *writeback = MALI_COLOR_FORMAT_RAW64; break;
		case 128: *writeback = MALI_COLOR_FORMAT_RAW128; break;
		default: return false;
		}
		*internal = MALI_COLOR_BUFFER_INTERNAL_FORMAT_RAW8 + util_logbase2_ceil(bits) - 3;
		*swizzle = pan_translate_swizzle_4(sw);
		return true;
	}
	*internal = bf->internal;
	*writeback = bf->writeback;
	pan_invert_swizzle(desc->swizzle, sw);
	*swizzle = pan_translate_swizzle_4(sw);
	return true;
}

/*
 * Blend descriptors follow the renderer state, one per render target the
 * shader's BLEND instructions name. Passes have one colour attachment, but
 * a shader may still blend to more: QuartzCore's fixed_frag_lph_cpf has
 * BLEND for RT 0, 1 and 2, on paths its function constants select. Their
 * descriptors were left zero, and mode 0 is "blend shader" at PC 0: the
 * G71 jumped there and faulted INSTR_INVALID_ENC. As Panfrost does for
 * render targets without a format, RT 1..7 are disabled with mode Off.
 */
#define S8_BLEND_RTS 8

static void s8_blend_off_rts(struct mali_blend_packed *rt0)
{
	for (unsigned rt = 1; rt < S8_BLEND_RTS; rt++) {
		pan_pack(&rt0[rt], BLEND, cfg) {
			cfg.enable = false;
			cfg.internal.mode = MALI_BLEND_MODE_OFF;
		}
	}
}

/* Upper word of the internal blend descriptor the fragment shader's
 * framebuffer fetch converts with (pan_blend_get_internal_desc). */
static uint32_t s8_rt_conversion(enum pipe_format pf, unsigned size)
{
	const struct util_format_description *desc = util_format_description(pf);
	struct mali_internal_blend_packed res;
	pan_pack(&res, INTERNAL_BLEND, cfg) {
		cfg.mode = MALI_BLEND_MODE_OPAQUE;
		cfg.fixed_function.num_comps = desc->nr_channels;
		cfg.fixed_function.rt = 0;
		cfg.fixed_function.conversion.register_format =
		    size == 16 ? MALI_REGISTER_FILE_FORMAT_F16 : MALI_REGISTER_FILE_FORMAT_F32;
		cfg.fixed_function.conversion.memory_format =
		    GENX(pan_dithered_format_from_pipe_format)(pf, false);
	}
	return res.opaque[1];
}

/* ---- pipelines ---- */

struct s8_varying_link {
	uint64_t vs_attribs, fs_attribs;        /* ATTRIBUTE arrays */
	uint32_t stride[S8_VARY_COUNT];
};

struct s8d_pipeline {
	unsigned id;
	struct s8_shader *vs, *fs;
	enum pipe_format color;
	uint64_t vs_fc, fs_fc;                  /* UBO 29 contents */
	uint32_t vs_fc_size, fs_fc_size;
	uint64_t vs_rsd;
	struct mali_renderer_state_packed fs_rsd;
	struct mali_blend_packed blend;         /* blend constant patched per draw */
	bool blend_uses_constant;
	unsigned constant_mask;
	struct s8_varying_link link;
	struct s8d_vertex_attrib attribs[S8D_MAX_ATTRIBS];
	struct s8d_vertex_layout layouts[S8D_MAX_BUFFERS];
	unsigned nattribs;
	uint32_t rt_conv[2];                    /* 32-bit, 16-bit */
	uint32_t tls_size;
	bool writes_psiz;
};

/* Function constants for UBO 29: each constant at index * 16, value then
 * a "defined" word at +8. Values come from "name=0xbits;..." keys. */
static int s8_fc_ubo(const struct s8_shader *s, const char *key, uint64_t *gpu, uint32_t *size)
{
	unsigned top = 0;
	for (unsigned i = 0; i < s->nconst; i++)
		top = MAX2(top, s->consts[i].index + 1);
	*size = MAX2(top, 1) * 16;
	struct s8_ptr p = s8_alloc(&s8g.pipelines, *size, 16);
	if (p.cpu == NULL)
		return -1;
	uint8_t buf[4096];
	if (*size > sizeof(buf))
		return -1;
	memset(buf, 0, *size);
	for (unsigned i = 0; i < s->nconst; i++) {
		const char *name = s->consts[i].name;
		size_t nl = strlen(name);
		const char *k = key;
		while (k != NULL && *k) {
			const char *eq = strchr(k, '=');
			const char *semi = strchr(k, ';');
			if (eq == NULL)
				break;
			if ((size_t)(eq - k) == nl && strncmp(k, name, nl) == 0) {
				uint64_t v = strtoull(eq + 1, NULL, 0);
				uint32_t one = 1;
				memcpy(buf + s->consts[i].index * 16, &v, 8);
				memcpy(buf + s->consts[i].index * 16 + 8, &one, 4);
				break;
			}
			k = semi ? semi + 1 : NULL;
		}
	}
	/* "@index=0xbits": set by index (s8_constants_key), after the names */
	for (const char *k = key; k != NULL && *k;) {
		const char *semi = strchr(k, ';');
		const char *eq = strchr(k, '=');
		if (*k == '@' && eq != NULL && (semi == NULL || eq < semi)) {
			unsigned long index = strtoul(k + 1, NULL, 10);
			for (unsigned i = 0; i < s->nconst; i++) {
				if (s->consts[i].index != index)
					continue;
				uint64_t v = strtoull(eq + 1, NULL, 0);
				uint32_t one = 1;
				memcpy(buf + index * 16, &v, 8);
				memcpy(buf + index * 16 + 8, &one, 4);
			}
		}
		k = semi ? semi + 1 : NULL;
	}
	memcpy(p.cpu, buf, *size);
	*gpu = p.gpu;
	return 0;
}

static mali_pixel_format s8_varying_hw(gl_varying_slot loc, enum pipe_format pf)
{
	switch (loc) {
	case VARYING_SLOT_PNTC:
	case VARYING_SLOT_PSIZ:
		return (MALI_R16F << 12) | pan_get_default_swizzle(1);
	case VARYING_SLOT_POS:
		return (MALI_SNAP_4 << 12) | pan_get_default_swizzle(4);
	default:
		if (pf == PIPE_FORMAT_NONE)
			return (MALI_CONSTANT << 12) | PAN_V6_SWIZZLE(0, 0, 0, 0);
		return GENX(pan_format_from_pipe_format)(pf)->hw;
	}
}

static unsigned s8_varying_buf(gl_varying_slot loc)
{
	return loc == VARYING_SLOT_POS ? S8_VARY_POSITION : loc == VARYING_SLOT_PSIZ ? S8_VARY_PSIZ : S8_VARY_GENERAL;
}

/* PanVK link_shaders: the vertex outputs the fragment shader reads go to
 * the general buffer in the fragment shader's formats; the rest are sunk. */
static int s8_link(struct s8d_pipeline *p)
{
	enum pipe_format out[VARYING_SLOT_MAX] = { 0 }, in[VARYING_SLOT_MAX] = { 0 };
	unsigned offset[VARYING_SLOT_MAX] = { 0 };
	const struct s8_shader *vs = p->vs, *fs = p->fs;
	for (unsigned i = 0; i < vs->nvar; i++)
		if (vs->var[i].location < VARYING_SLOT_MAX && vs->var[i].format)
			out[vs->var[i].location] = vs->var[i].format;
	for (unsigned i = 0; fs && i < fs->nvar; i++)
		if (fs->var[i].location < VARYING_SLOT_MAX && fs->var[i].format)
			in[fs->var[i].location] = fs->var[i].format;
	memset(p->link.stride, 0, sizeof(p->link.stride));
	if (out[VARYING_SLOT_POS])
		p->link.stride[S8_VARY_POSITION] = 16;
	if (out[VARYING_SLOT_PSIZ])
		p->link.stride[S8_VARY_PSIZ] = 2;
	for (unsigned loc = 0; loc < VARYING_SLOT_MAX; loc++) {
		if (loc == VARYING_SLOT_POS || loc == VARYING_SLOT_PSIZ)
			continue;
		if (!out[loc] || !in[loc]) {
			out[loc] = in[loc] = PIPE_FORMAT_NONE;
			continue;
		}
		out[loc] = in[loc];
		offset[loc] = p->link.stride[S8_VARY_GENERAL];
		p->link.stride[S8_VARY_GENERAL] += ALIGN_POT(util_format_get_blocksize(in[loc]), 4);
	}
	for (int which = 0; which < 2; which++) {
		const struct s8_shader *s = which ? fs : vs;
		if (s == NULL)
			continue;
		const enum pipe_format *fmts = which ? in : out;
		struct s8_ptr a = s8_alloc_descs(&s8g.pipelines, MAX2(s->nvar, 1), ATTRIBUTE);
		if (a.cpu == NULL)
			return -1;
		struct mali_attribute_packed *attrs = a.cpu;
		for (unsigned i = 0; i < s->nvar; i++) {
			/* entries are indexed by location; unused ones are (0, NONE) */
			gl_varying_slot loc = s->var[i].location;
			enum pipe_format pf = loc < VARYING_SLOT_MAX ? fmts[loc] : PIPE_FORMAT_NONE;
			bool special = s->var[i].format != PIPE_FORMAT_NONE &&
			    (loc == VARYING_SLOT_POS || loc == VARYING_SLOT_PSIZ);
			if (s->var[i].format == PIPE_FORMAT_NONE)
				pf = PIPE_FORMAT_NONE;
			pan_pack(&attrs[i], ATTRIBUTE, cfg) {
				if (!special && pf == PIPE_FORMAT_NONE) {
					cfg.format = (MALI_CONSTANT << 12) | PAN_V6_SWIZZLE(0, 0, 0, 0);
				} else {
					cfg.buffer_index = s8_varying_buf(loc);
					cfg.offset = special ? 0 : offset[loc];
					cfg.format = s8_varying_hw(loc, pf);
				}
				cfg.offset_enable = false;
			}
		}
		if (which)
			p->link.fs_attribs = a.gpu;
		else
			p->link.vs_attribs = a.gpu;
	}
	return 0;
}

struct s8d_pipeline *s8d_pipeline_new(const struct s8d_pipeline_desc *d, unsigned id)
{
	if (s8d_init() != 0)
		return NULL;
	pthread_mutex_lock(&s8g.lock);
	struct s8d_pipeline *p = calloc(1, sizeof(*p));
	const char *why = NULL;
	p->id = id;
	bool vspec, fspec = false;
	p->vs = s8_shader_for(d->vs_name, d->vs_constants, &vspec);
	p->fs = d->fs_name ? s8_shader_for(d->fs_name, d->fs_constants, &fspec) : NULL;
	if (vspec || fspec)
		s8_log("MTL pipeline %u: specialised%s%s", id, vspec ? " vs" : "", fspec ? " fs" : "");
	p->color = s8_pixel_format(d->color_format);
	if (p->vs == NULL || (d->fs_name != NULL && p->fs == NULL)) {
		why = "shader missing";
		goto fail;
	}
	if (p->color == PIPE_FORMAT_NONE && d->color_format != 0) {
		why = "colour format";
		goto fail;
	}
	if (s8_fc_ubo(p->vs, d->vs_constants, &p->vs_fc, &p->vs_fc_size) != 0 ||
	    (p->fs && s8_fc_ubo(p->fs, d->fs_constants, &p->fs_fc, &p->fs_fc_size) != 0) ||
	    s8_link(p) != 0) {
		why = "memory";
		goto fail;
	}
	struct s8_ptr vrsd = s8_alloc_desc(&s8g.pipelines, RENDERER_STATE);
	if (vrsd.cpu == NULL) {
		why = "memory";
		goto fail;
	}
	memcpy(vrsd.cpu, &p->vs->rsd, sizeof(p->vs->rsd));
	p->vs_rsd = vrsd.gpu;
	p->writes_psiz = p->vs->writes_psiz;
	p->tls_size = MAX2(p->vs->tls_size, p->fs ? p->fs->tls_size : 0);

	/* Fragment renderer state: the shader's template plus fixed state as
	 * mali-blit-gen.c (no depth/stencil, single sample). */
	struct pan_blend_equation eq = { 0 };
	bool ok = true;
	eq.blend_enable = d->blending;
	eq.rgb_func = s8_blend_op(d->rgb_op);
	eq.alpha_func = s8_blend_op(d->alpha_op);
	eq.rgb_src_factor = s8_blend_factor(d->src_rgb, &ok);
	eq.rgb_dst_factor = s8_blend_factor(d->dst_rgb, &ok);
	eq.alpha_src_factor = s8_blend_factor(d->src_alpha, &ok);
	eq.alpha_dst_factor = s8_blend_factor(d->dst_alpha, &ok);
	/* MTLColorWriteMask: red 8, green 4, blue 2, alpha 1. */
	eq.color_mask = ((d->write_mask & 8) ? 1 : 0) | ((d->write_mask & 4) ? 2 : 0) |
	    ((d->write_mask & 2) ? 4 : 0) | ((d->write_mask & 1) ? 8 : 0);
	if (!ok || !pan_blend_can_fixed_function(eq, false)) {
		why = "blend equation";
		goto fail;
	}
	bool opaque = pan_blend_is_opaque(eq) && eq.color_mask == 0xf;
	/* RAW targets (RGBA16F) can only be written OPAQUE: blending and
	 * colour masks would need a blend shader (logged, then ignored) */
	if (p->color != PIPE_FORMAT_NONE && s8_rt_is_raw(p->color)) {
		static unsigned raw_logged;
		if (!opaque && raw_logged++ < 10)
			s8_log("MTL pipeline %u: blending/mask on a RAW target (format %d) written opaque", id, p->color);
		eq.blend_enable = false;
		eq.color_mask = 0xf;
		opaque = true;
	}
	p->constant_mask = pan_blend_constant_mask(eq);
	p->blend_uses_constant = p->constant_mask != 0;
	if (p->fs != NULL) {
		pan_unpack(&p->fs->rsd, RENDERER_STATE, rs);
		pan_pack(&p->fs_rsd, RENDERER_STATE, cfg) {
			cfg = rs;
			cfg.multisample_misc.sample_mask = 0xFFFF;
			cfg.multisample_misc.depth_function = MALI_FUNC_ALWAYS;
			cfg.multisample_misc.shader_depth_range_fixed = true;
			cfg.multisample_misc.fixed_function_depth_range_fixed = true;
			cfg.stencil_mask_misc.stencil_mask_front = 0xFF;
			cfg.stencil_mask_misc.stencil_mask_back = 0xFF;
			cfg.stencil_mask_misc.alpha_test_compare_function = MALI_FUNC_ALWAYS;
			cfg.stencil_front.compare_function = MALI_FUNC_ALWAYS;
			cfg.stencil_front.stencil_fail = MALI_STENCIL_OP_KEEP;
			cfg.stencil_front.depth_fail = MALI_STENCIL_OP_KEEP;
			cfg.stencil_front.depth_pass = MALI_STENCIL_OP_KEEP;
			cfg.stencil_front.mask = 0xFF;
			cfg.stencil_back = cfg.stencil_front;
			bool side = (p->fs->fs_flags & (1 | 4 | 8 | 16)) != 0;     /* 16: image stores */
			cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
			cfg.properties.pixel_kill_operation = side ? MALI_PIXEL_KILL_WEAK_EARLY : MALI_PIXEL_KILL_FORCE_EARLY;
			cfg.properties.allow_forward_pixel_to_kill = opaque && !side;
		}
	}
	pan_pack(&p->blend, BLEND, cfg) {
		cfg.round_to_fb_precision = true;
		cfg.srgb = util_format_is_srgb(p->color);
		cfg.load_destination = pan_blend_reads_dest(eq);
		pan_blend_to_fixed_function_equation(eq, &cfg.equation);
		cfg.internal.mode = opaque ? MALI_BLEND_MODE_OPAQUE : MALI_BLEND_MODE_FIXED_FUNCTION;
		cfg.internal.fixed_function.num_comps = 4;
		cfg.internal.fixed_function.rt = 0;
		if (p->color != PIPE_FORMAT_NONE)
			cfg.internal.fixed_function.conversion.memory_format =
			    GENX(pan_dithered_format_from_pipe_format)(p->color, false);
		if (!opaque) {
			cfg.internal.fixed_function.alpha_zero_nop = pan_blend_alpha_zero_nop(eq);
			cfg.internal.fixed_function.alpha_one_store = pan_blend_alpha_one_store(eq);
		}
		/* The shader's own register format for RT 0. MALI_REGISTER_FILE_
		 * FORMAT_F16 is 0: taking 0 for "not set" turned every half-float
		 * output (all of CoreAnimation's shaders) into F32, so BLEND read
		 * pairs of halves as one float (the GPU self-test of boot
		 * selftest1: 0x3C003A00 = 1.0|0.75 came out as 0.0078). */
		cfg.internal.fixed_function.conversion.register_format =
		    p->fs ? p->fs->rt_regfmt[0] : MALI_REGISTER_FILE_FORMAT_F32;
	}
	if (p->color != PIPE_FORMAT_NONE) {
		p->rt_conv[0] = s8_rt_conversion(p->color, 32);
		p->rt_conv[1] = s8_rt_conversion(p->color, 16);
	}
	memcpy(p->attribs, d->attribs, sizeof(p->attribs));
	memcpy(p->layouts, d->layouts, sizeof(p->layouts));
	for (unsigned i = 0; i < S8D_MAX_ATTRIBS; i++)
		if (p->attribs[i].format)
			p->nattribs = i + 1;
	/* what the vertex job feeds the fragment shader (boot lock: cells drawn
	 * at the right positions came out whole, half or not at all) */
	{
		char t[100];
		int n = 0;
		for (unsigned i = 0; p->fs && i < p->fs->nvar && n < 80; i++)
			if (p->fs->var[i].format)
				n += snprintf(t + n, sizeof(t) - n, " %u:%u", p->fs->var[i].location, p->fs->var[i].format);
		t[n] = 0;
		s8_log("MTL link %u: stride %u/%u/%u, fs in%s", id, p->link.stride[0], p->link.stride[1],
		    p->link.stride[2], n ? t : " -");
		n = 0;
		for (unsigned i = 0; p->vs && i < p->vs->nvar && n < 80; i++)
			if (p->vs->var[i].format)
				n += snprintf(t + n, sizeof(t) - n, " %u:%u", p->vs->var[i].location, p->vs->var[i].format);
		t[n] = 0;
		s8_log("MTL link %u: vs out%s; %u attribs, flags fs %x", id, n ? t : " -", p->nattribs,
		    p->fs ? p->fs->fs_flags : 0);
	}
	pthread_mutex_unlock(&s8g.lock);
	return p;
fail:
	s8_log("MTL pipeline %u: no GPU pipeline (%s: vs %s fs %s fmt %u)", id, why,
	    d->vs_name ? d->vs_name : "-", d->fs_name ? d->fs_name : "-", d->color_format);
	free(p);
	pthread_mutex_unlock(&s8g.lock);
	return NULL;
}

void s8d_pipeline_free(struct s8d_pipeline *p)
{
	/* Its constant memory stays in the pipeline arena (pipelines are made
	 * once per process and live as long as it). */
	free(p);
}

/* ---- command buffers ---- */

struct s8_binding {
	uint64_t gpu;
	const void *cpu;
	uint64_t length;
	bool set;
};

struct s8_stage_state {
	struct s8_binding buffers[S8D_MAX_BUFFERS];
	struct s8d_texture textures[S8D_MAX_TEXTURES];
	bool texture_set[S8D_MAX_TEXTURES];
	struct s8d_sampler samplers[S8D_MAX_SAMPLERS];
	bool sampler_set[S8D_MAX_SAMPLERS];
	/* descriptor tables built for the current bindings (0: rebuild) */
	uint64_t ubos, textures_desc, samplers_desc, addrs;
	uint64_t images_desc, image_bufs;     /* bound textures as images (attribute table) */
	struct s8d_pipeline *for_pipeline;
};

struct s8_pass {
	int valid;
	struct s8d_texture target;
	enum pipe_format format;
	unsigned load;
	uint32_t clear[4];
	struct pan_jc jc;
	unsigned draws;
	struct s8_ptr fbd;              /* FRAMEBUFFER + RENDER_TARGET */
	struct s8_ptr tiler_ctx, tiler_heap, tls, fragment, preload_dcd;
	uint32_t tls_size;
	unsigned skipped;
	int state;                      /* 0 new, 1 vertex/tiler chain done, -1 failed */
	bool vtex;                      /* a vertex shader samples a texture */
	unsigned heap;                  /* 0 tiler_heap, 1 tiler_heap2 */
#define S8_PASS_PIPES 8
	unsigned pipes[S8_PASS_PIPES], npipes;  /* pipelines drawn with (slow pass log) */
#define S8_LOG_JOBS 8
	struct s8_ptr jobs[S8_LOG_JOBS];        /* first vertex/tiler jobs */
	unsigned njobs;
};

/* A copy of CPU memory (NoCopy buffer, unaligned UBO range, indices) taken
 * while a draw was encoded, taken again right before the command buffer
 * runs (s8d_cmdbuf_refresh): Metal lets the app fill a buffer after encoding
 * the draws that use it, up to the commit. */
struct s8_late {
	void *dst;
	const void *src;
	uint32_t len;
};

/* What each draw was encoded with, printed for the snapshot frames of an
 * app (s8d_draw_dump) next to the per-pass pictures: Settings frames whose
 * passes draw nothing (boot draws: 40 and 56 draws, the screen unchanged).
 * Index range as encoded and as of the commit, whether the vertex/fragment
 * buffer data changed in between, and the positions the vertex job wrote. */
struct s8_drec {
	int pass;
	unsigned pl, prim, count, inst, isz, lo, range, lo2, range2, line;
	const void *ic;
	const float *pos;
	unsigned pos_stride;
	const uint32_t *gen;            /* general varyings the vertex job wrote */
	unsigned gen_stride;
	uint64_t vh, fh;                /* hashes at encode */
	bool vch, fch;                  /* changed by the commit */
	const void *vcpu[4], *fcpu[4];
	uint32_t vlen[4], flen[4];
	float vp[4];
	unsigned sc[4];
	bool sc_set;
	uint64_t igpu;                  /* the app buffer GPU address of the indices */
	uint32_t idx[6];
	unsigned cull, winding;
};

struct s8d_cmdbuf {
	struct s8_drec *drec;
	unsigned ndrec, drec_cap;
	void *iscratch;                 /* cached copy of a draw's indices */
	size_t iscratch_cap;
	struct s8_late *late;
	unsigned nlate, late_cap;
	struct s8_arena arena;
	struct s8_pass *passes;
	unsigned npasses, cap;
	int current;                    /* pass being encoded, -1 none */
	struct s8d_pipeline *pipeline;
	struct s8_stage_state stage[2];
	double viewport[6];
	bool viewport_set;
	unsigned scissor[4];
	bool scissor_set;
	unsigned cull, winding;
	float blend_color[4];
	uint64_t vp_desc;               /* VIEWPORT for the current state, 0: rebuild */
	int mode;                       /* A/B test mode, -1 until the first draw */
};

static void s8d_selftest(void);

struct s8d_cmdbuf *s8d_cmdbuf_new(void)
{
	static int selftested;
	if (!__atomic_exchange_n(&selftested, 1, __ATOMIC_ACQ_REL)) {
		s8d_exec_lock();        /* the self-test runs passes too */
		s8d_selftest();
		s8d_exec_unlock();
	}
	struct s8d_cmdbuf *cb = calloc(1, sizeof(*cb));
	if (cb != NULL) {
		cb->current = -1;
		cb->mode = -1;
	}
	return cb;
}

static void s8_late_note(struct s8d_cmdbuf *cb, void *dst, const void *src, uint64_t len)
{
	if (cb->nlate == cb->late_cap) {
		unsigned cap = cb->late_cap ? cb->late_cap * 2 : 64;
		struct s8_late *l = realloc(cb->late, cap * sizeof(*l));
		if (l == NULL)
			return;
		cb->late = l;
		cb->late_cap = cap;
	}
	cb->late[cb->nlate++] = (struct s8_late){ dst, src, (uint32_t)len };
}

static struct s8_drec *s8_drec_new(struct s8d_cmdbuf *cb)
{
	if (cb->ndrec == cb->drec_cap) {
		unsigned cap = cb->drec_cap ? cb->drec_cap * 2 : 64;
		if (cap > 4096)
			return NULL;
		struct s8_drec *r = realloc(cb->drec, cap * sizeof(*r));
		if (r == NULL)
			return NULL;
		cb->drec = r;
		cb->drec_cap = cap;
	}
	struct s8_drec *r = &cb->drec[cb->ndrec++];
	memset(r, 0, sizeof(*r));
	return r;
}

/*
 * Command buffers ran unserialised: -submitCommandBuffers: runs them on
 * the committing thread, and every pass of every command buffer of the
 * process uses the one tiler heap (and thread storage). Two threads
 * committing together interleave vertex/tiler and fragment chains, so one
 * pass's tiler job rebuilds the heap under another pass's polygon lists
 * before its fragment job: primitives lost per tile and triangle (boot
 * drec/idx: Settings cell quads whole, half or missing). One lock now;
 * contention is counted and logged with the threads involved.
 */
static pthread_mutex_t s8_exec_mutex = PTHREAD_MUTEX_INITIALIZER;
static void *s8_exec_owner;

void s8d_exec_lock(void)
{
	static unsigned contended, logged;
	void *self = (void *)pthread_self();
	if (pthread_mutex_trylock(&s8_exec_mutex) != 0) {
		void *owner = s8_exec_owner;
		pthread_mutex_lock(&s8_exec_mutex);
		contended++;
		if (logged++ < 40 || contended % 100 == 0)
			s8_log("MTL concurrent execute: thread %p waited for %p (%u times)", self, owner, contended);
	}
	s8_exec_owner = self;
}

void s8d_exec_unlock(void)
{
	s8_exec_owner = NULL;
	pthread_mutex_unlock(&s8_exec_mutex);
}

/*
 * A/B test of what only opaque draws differ in (boot heap: the tiler heap
 * peaked at 1 MiB, not the cause; Settings' opaque white cells are lost
 * whole or by triangle while blended text and icons of the same pass are
 * drawn). The mode changes every 10 s and holds for a command buffer:
 * bit 0 forward pixel kill off (draws and preload), bit 1 opaque blends
 * as fixed-function replace instead of OPAQUE mode. boot-arg s8ab=1: on
 * (boot ab2: no mode helped, so off by default).
 */
static int s8_ab_mode(void)
{
	static uint64_t t0;
	static int off = -1;
	if (off < 0) {
		off = 1;
#ifndef S8_TEST
		char args[1024] = "";
		size_t alen = sizeof(args) - 1;
		if (sysctlbyname("kern.bootargs", args, &alen, NULL, 0) == 0 && strstr(args, "s8ab=1") != NULL)
			off = 0;
#endif
	}
	if (off || s8g.selftesting)
		return 0;
	uint64_t now = s8_now_ns();
	if (t0 == 0)
		t0 = now;
	return (int)(((now - t0) / 10000000000ULL) % 4);
}

int s8d_cmdbuf_mode(struct s8d_cmdbuf *cb)
{
	return cb ? cb->mode : -1;
}

void s8d_draw_dump(struct s8d_cmdbuf *cb, unsigned app, int idx)
{
	static unsigned lines;
	if (cb == NULL)
		return;
	for (unsigned i = 0; i < cb->ndrec && lines < 14000; i++) {
		struct s8_drec *r = &cb->drec[i];
		if (r->pass != idx)
			continue;
		lines += r->isz ? 3 : 2;
		if (r->isz)
			s8_log("MTL di %u %d.%u: at %llx (+%u) cull %u wind %u: %u %u %u %u %u %u", app, idx, i,
			    (unsigned long long)r->igpu, (unsigned)(r->igpu & 63), r->cull, r->winding, r->idx[0], r->idx[1],
			    r->idx[2], r->idx[3], r->idx[4], r->idx[5]);
		s8_log("MTL dr %u %d.%u pl%u p%u n%u i%u x%u r%u+%u/%u+%u sk%u %c%c vp%.0fx%.0f sc%d %u,%u %ux%u", app, idx, i,
		    r->pl, r->prim, r->count, r->inst, r->isz, r->lo, r->range, r->lo2, r->range2, r->line,
		    r->vch ? 'V' : '-', r->fch ? 'F' : '-', r->vp[2], r->vp[3], r->sc_set, r->sc[0], r->sc[1], r->sc[2],
		    r->sc[3]);
		if (r->pos != NULL && !r->line) {
			const float *q = r->pos;
			unsigned s = r->pos_stride / 4, n = MIN2(r->range, 4);
			float v[16] = { 0 };
			for (unsigned k = 0; k < n; k++)
				memcpy(&v[k * 4], q + k * s, 16);
			s8_log("MTL dq %u %d.%u: %.0f,%.0f,%.3g,%.3g %.0f,%.0f,%.3g,%.3g %.0f,%.0f,%.3g,%.3g %.0f,%.0f,%.3g,%.3g", app,
			    idx, i, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13],
			    v[14], v[15]);
		}
		/* the data the stages were given: buffers 0..3 of each stage, length
		 * and first 3 words (vertex data, uniforms such as the colour) */
		for (int st = 0; st < 2; st++) {
			char t[110];
			int n = 0;
			const void *const *cpu = st ? r->fcpu : r->vcpu;
			const uint32_t *len = st ? r->flen : r->vlen;
			for (unsigned b = 0; b < 4 && n < 90; b++) {
				if (cpu[b] == NULL)
					continue;
				uint32_t w[3] = { 0 };
				memcpy(w, cpu[b], MIN2(len[b], 12));
				n += snprintf(t + n, sizeof(t) - n, " b%u/%u %x %x %x", b, len[b], w[0], w[1], w[2]);
			}
			t[MIN2(n, (int)sizeof(t) - 1)] = 0;
			if (n) {
				lines++;
				s8_log("MTL d%c %u %d.%u:%s", st ? 0x66 : 0x76, app, idx, i, t);
			}
		}
		/* the general varyings of vertices 0..3, raw (halves or floats) */
		if (r->gen != NULL && !r->line && r->gen_stride) {
			unsigned s = r->gen_stride / 4, n = MIN2(r->range, 4), nw = MIN2(s, 4);
			for (unsigned k = 0; k + 1 < n + 1; k += 2) {
				uint32_t w[8] = { 0 };
				for (unsigned j = 0; j < nw; j++) {
					w[j] = r->gen[k * s + j];
					if (k + 1 < n)
						w[4 + j] = r->gen[(k + 1) * s + j];
				}
				lines++;
				s8_log("MTL dg %u %d.%u v%u: %08x %08x %08x %08x | %08x %08x %08x %08x (stride %u)", app, idx, i, k,
				    w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], r->gen_stride);
			}
		}
	}
}

void s8d_cmdbuf_refresh(struct s8d_cmdbuf *cb, unsigned *copies, unsigned *changed)
{
	*copies = *changed = 0;
	if (cb == NULL)
		return;
	/*
	 * Boot perf: 55 ms of CPU per Settings command buffer went here and
	 * into the draw records. Buffers, bytes and indices live in GPU memory
	 * the CPU maps write-combined (uncached): every load is a bus read
	 * (~100+ ns), and the records hashed up to 1.5 KB a draw byte by byte,
	 * at encode and again here, and rescanned the indices. The records now
	 * keep only what costs no reads; the late copies are written again
	 * without reading the destination first.
	 */
	for (unsigned i = 0; i < cb->nlate; i++) {
		struct s8_late *l = &cb->late[i];
		(*copies)++;
		memcpy(l->dst, l->src, l->len);
		s8_perf.late_bytes += l->len;
	}
}

void s8d_cmdbuf_free(struct s8d_cmdbuf *cb)
{
	if (cb == NULL)
		return;
	free(cb->late);
	free(cb->drec);
	free(cb->iscratch);
	s8_arena_release(&cb->arena);
	free(cb->passes);
	free(cb);
}

static void s8_reset_state(struct s8d_cmdbuf *cb)
{
	memset(cb->stage, 0, sizeof(cb->stage));
	cb->pipeline = NULL;
	cb->viewport_set = cb->scissor_set = false;
	cb->cull = cb->winding = 0;
	memset(cb->blend_color, 0, sizeof(cb->blend_color));
	cb->vp_desc = 0;
}

static struct s8_pass *s8_cur(struct s8d_cmdbuf *cb)
{
	return cb->current >= 0 && cb->passes[cb->current].valid ? &cb->passes[cb->current] : NULL;
}

int s8d_pass_begin(struct s8d_cmdbuf *cb, const struct s8d_texture *target, unsigned load,
    const double clear[4])
{
	static unsigned logged;
	if (cb == NULL || s8d_init() != 0)
		return -1;
	if (cb->npasses == cb->cap) {
		cb->cap = cb->cap ? cb->cap * 2 : 8;
		cb->passes = realloc(cb->passes, cb->cap * sizeof(*cb->passes));
	}
	int idx = (int)cb->npasses++;
	struct s8_pass *p = &cb->passes[idx];
	memset(p, 0, sizeof(*p));
	cb->current = idx;
	s8_reset_state(cb);
	enum pipe_format pf = target ? s8_pixel_format(target->format) : PIPE_FORMAT_NONE;
	uint32_t wb, internal, sw;
	if (target == NULL || target->gpu == 0 || pf == PIPE_FORMAT_NONE || !s8_rt_formats(pf, &wb, &internal, &sw) ||
	    (s8_rt_is_raw(pf) && !s8g.raw_rt_ok && !s8g.selftesting) ||
	    target->width == 0 || target->height == 0 || target->width > 4096 || target->height > 4096) {
		if (logged++ < 20)
			s8_log("MTL pass skipped: target %ux%u fmt %u gpu 0x%llx", target ? target->width : 0,
			    target ? target->height : 0, target ? target->format : 0,
			    (unsigned long long)(target ? target->gpu : 0));
		return idx;     /* valid = 0: draws are dropped */
	}
	p->target = *target;
	p->format = pf;
	p->load = load;
	if (load == 2 && clear != NULL) {
		union pipe_color_union c;
		for (int i = 0; i < 4; i++)
			c.f[i] = (float)clear[i];
		pan_pack_color(GENX(pan_blendable_formats), p->clear, &c, pf, false);
	}
	p->fbd = s8_alloc(&cb->arena, pan_size(FRAMEBUFFER) + pan_size(RENDER_TARGET), pan_alignment(FRAMEBUFFER));
	p->tiler_ctx = s8_alloc_desc(&cb->arena, TILER_CONTEXT);
	p->tiler_heap = s8_alloc_desc(&cb->arena, TILER_HEAP);
	p->tls = s8_alloc_desc(&cb->arena, LOCAL_STORAGE);
	p->fragment = s8_alloc_desc(&cb->arena, FRAGMENT_JOB);
	if (!p->fbd.cpu || !p->tiler_ctx.cpu || !p->tiler_heap.cpu || !p->tls.cpu || !p->fragment.cpu)
		return idx;
	p->valid = 1;
	return idx;
}

void s8d_pass_end(struct s8d_cmdbuf *cb)
{
	if (cb != NULL)
		cb->current = -1;
}

void s8d_set_pipeline(struct s8d_cmdbuf *cb, struct s8d_pipeline *p)
{
	if (cb->pipeline != p) {
		cb->pipeline = p;
		cb->stage[0].for_pipeline = cb->stage[1].for_pipeline = NULL;
	}
}

void s8d_set_buffer(struct s8d_cmdbuf *cb, unsigned stage, unsigned index, uint64_t gpu,
    const void *cpu, uint64_t length)
{
	if (stage > 1 || index >= S8D_MAX_BUFFERS)
		return;
	struct s8_stage_state *s = &cb->stage[stage];
	s->buffers[index] = (struct s8_binding){ gpu, cpu, length, true };
	s->ubos = s->addrs = 0;
}

void s8d_set_bytes(struct s8d_cmdbuf *cb, unsigned stage, unsigned index, const void *bytes,
    uint64_t length)
{
	if (stage > 1 || index >= S8D_MAX_BUFFERS || length > (64u << 10))
		return;
	struct s8_ptr p = s8_alloc(&cb->arena, length ? length : 16, 64);
	if (p.cpu == NULL)
		return;
	memcpy(p.cpu, bytes, length);
	s8d_set_buffer(cb, stage, index, p.gpu, p.cpu, length);
}

void s8d_set_texture(struct s8d_cmdbuf *cb, unsigned stage, unsigned index, const struct s8d_texture *t)
{
	if (stage > 1 || index >= S8D_MAX_TEXTURES)
		return;
	struct s8_stage_state *s = &cb->stage[stage];
	if (t != NULL)
		s->textures[index] = *t;
	s->texture_set[index] = t != NULL && t->gpu != 0;
	s->textures_desc = 0;
	s->images_desc = 0;
}

void s8d_set_sampler(struct s8d_cmdbuf *cb, unsigned stage, unsigned index, const struct s8d_sampler *smp)
{
	if (stage > 1 || index >= S8D_MAX_SAMPLERS)
		return;
	struct s8_stage_state *s = &cb->stage[stage];
	if (smp != NULL)
		s->samplers[index] = *smp;
	s->sampler_set[index] = smp != NULL;
	s->samplers_desc = 0;
}

void s8d_set_viewport(struct s8d_cmdbuf *cb, double x, double y, double w, double h, double znear,
    double zfar)
{
	cb->viewport[0] = x;
	cb->viewport[1] = y;
	cb->viewport[2] = w;
	cb->viewport[3] = h;
	cb->viewport[4] = znear;
	cb->viewport[5] = zfar;
	cb->viewport_set = true;
	cb->vp_desc = 0;
}

void s8d_set_scissor(struct s8d_cmdbuf *cb, unsigned x, unsigned y, unsigned w, unsigned h)
{
	cb->scissor[0] = x;
	cb->scissor[1] = y;
	cb->scissor[2] = w;
	cb->scissor[3] = h;
	cb->scissor_set = true;
	cb->vp_desc = 0;
}

void s8d_set_cull(struct s8d_cmdbuf *cb, unsigned cull_mode, unsigned winding)
{
	cb->cull = cull_mode;
	cb->winding = winding;
}

void s8d_set_blend_color(struct s8d_cmdbuf *cb, float r, float g, float b, float a)
{
	cb->blend_color[0] = r;
	cb->blend_color[1] = g;
	cb->blend_color[2] = b;
	cb->blend_color[3] = a;
}

/* ---- per-draw descriptors ---- */

static enum mali_wrap_mode s8_wrap(unsigned m)
{
	switch (m) {
	case 2: return MALI_WRAP_MODE_REPEAT;
	case 3: return MALI_WRAP_MODE_MIRRORED_REPEAT;
	case 4:
	case 5: return MALI_WRAP_MODE_CLAMP_TO_BORDER;
	case 1: return MALI_WRAP_MODE_MIRRORED_CLAMP_TO_EDGE;
	default: return MALI_WRAP_MODE_CLAMP_TO_EDGE;
	}
}

static void s8_pack_sampler(void *out, const struct s8d_sampler *s)
{
	pan_pack((struct mali_sampler_packed *)out, SAMPLER, cfg) {
		cfg.seamless_cube_map = false;
		cfg.normalized_coordinates = s->normalized;
		cfg.minify_nearest = !s->min_linear;
		cfg.magnify_nearest = !s->mag_linear;
		cfg.mipmap_mode = s->mip == 2 ? MALI_MIPMAP_MODE_TRILINEAR : MALI_MIPMAP_MODE_NEAREST;
		cfg.wrap_mode_s = s8_wrap(s->address[0]);
		cfg.wrap_mode_t = s8_wrap(s->address[1]);
		cfg.wrap_mode_r = s8_wrap(s->address[2]);
		/* only level 0 is stored */
		cfg.minimum_lod = 0;
		cfg.maximum_lod = 0;
		cfg.compare_function = MALI_FUNC_NEVER;
		/* border colour 0 = transparent black (MTLSamplerBorderColor default) */
	}
}

/* Metal constexpr sampler bits as AIR stores them: address s/t/r in bits
 * 0-8 (3 each: 0 clamp_to_zero, 1 clamp_to_edge, 2 repeat, 3 mirrored),
 * mag/min/mip linear in bits 9/11/13, coord::pixel in bit 15 (assumed). */
static void s8_inline_sampler(struct s8d_sampler *out, uint64_t st)
{
	static const uint8_t addr[8] = { 4, 0, 2, 3, 0, 0, 0, 0 };
	memset(out, 0, sizeof(*out));
	for (int i = 0; i < 3; i++)
		out->address[i] = addr[(st >> (3 * i)) & 7];
	out->mag_linear = (st >> 9) & 1;
	out->min_linear = (st >> 11) & 1;
	out->mip = ((st >> 13) & 1) ? 2 : 0;
	out->normalized = !((st >> 15) & 1);
}

static void s8_pack_texture(void *desc, void *surface, uint64_t surface_gpu, const struct s8d_texture *t)
{
	enum pipe_format pf = s8_pixel_format(t->format);
	pan_cast_and_pack(surface, SURFACE_WITH_STRIDE, cfg) {
		cfg.pointer = t->gpu;
		cfg.row_stride = t->row_bytes;
		cfg.surface_stride = t->depth > 1 ? t->row_bytes * t->height : 0;
	}
	pan_pack((struct mali_texture_packed *)desc, TEXTURE, cfg) {
		/* 3D: PhotosUICore's colour cubes */
		cfg.dimension = t->depth > 1 ? MALI_TEXTURE_DIMENSION_3D : MALI_TEXTURE_DIMENSION_2D;
		cfg.format = GENX(pan_format_from_pipe_format)(pf)->hw;
		cfg.width = t->width;
		cfg.height = t->height;
		cfg.swizzle = pan_get_default_swizzle(4);
		cfg.texel_ordering = MALI_TEXTURE_LAYOUT_LINEAR;
		cfg.levels = 1;
		cfg.surfaces = surface_gpu;
		cfg.array_size = 1;
		cfg.depth = t->depth > 1 ? t->depth : 1;
	}
}

/* Texture table: 32 descriptors, unbound ones are the null texture. */
static uint64_t s8_texture_table(struct s8d_cmdbuf *cb, struct s8_stage_state *s, const struct s8_shader *sh)
{
	/* (the compiler's texture_count stays 0: always bind the full table) */
	(void)sh;
	if (s->textures_desc)
		return s->textures_desc;
	unsigned n = S8_TEX_COUNT;
	struct s8_ptr d = s8_alloc_descs(&cb->arena, n, TEXTURE);
	struct s8_ptr surf = s8_alloc_descs(&cb->arena, n, SURFACE_WITH_STRIDE);
	if (!d.cpu || !surf.cpu)
		return 0;
	for (unsigned i = 0; i < n; i++) {
		void *desc = (uint8_t *)d.cpu + i * pan_size(TEXTURE);
		if (i < S8D_MAX_TEXTURES && s->texture_set[i] && s8_pixel_format(s->textures[i].format) != PIPE_FORMAT_NONE)
			s8_pack_texture(desc, (uint8_t *)surf.cpu + i * pan_size(SURFACE_WITH_STRIDE),
			    surf.gpu + i * pan_size(SURFACE_WITH_STRIDE), &s->textures[i]);
		else
			memcpy(desc, (uint8_t *)s8g.statics.cpu + 0x480, pan_size(TEXTURE));
	}
	s->textures_desc = d.gpu;
	return d.gpu;
}

/*
 * Image table for shaders that store to images (air2nir: write_texture_2d,
 * attribute_count 32): the stage's bound textures as attribute records, as
 * Panfrost's emit_image_attribs/emit_image_bufs do on v6 -- ATTRIBUTE i ->
 * buffers 2i (3D linear) and 2i+1 (3D continuation), plus an empty buffer
 * that stops Bifrost's prefetch. Unbound slots get empty buffers.
 */
static uint64_t s8_image_table(struct s8d_cmdbuf *cb, struct s8_stage_state *s, uint64_t *bufs_gpu)
{
	if (s->images_desc) {
		*bufs_gpu = s->image_bufs;
		return s->images_desc;
	}
	const unsigned n = S8_TEX_COUNT;
	struct s8_ptr attrs = s8_alloc_descs(&cb->arena, n, ATTRIBUTE);
	struct s8_ptr bufs = s8_alloc_descs(&cb->arena, 2 * n + 1, ATTRIBUTE_BUFFER);
	if (!attrs.cpu || !bufs.cpu)
		return 0;
	struct mali_attribute_buffer_packed *b = bufs.cpu;
	for (unsigned i = 0; i < n; i++) {
		const struct s8d_texture *t = i < S8D_MAX_TEXTURES && s->texture_set[i] ? &s->textures[i] : NULL;
		enum pipe_format pf = t ? s8_pixel_format(t->format) : PIPE_FORMAT_NONE;
		if (t != NULL && (t->gpu == 0 || t->row_bytes == 0))
			pf = PIPE_FORMAT_NONE;
		pan_pack((struct mali_attribute_packed *)attrs.cpu + i, ATTRIBUTE, cfg) {
			cfg.buffer_index = i * 2;
			cfg.offset_enable = false;
			cfg.format = GENX(pan_format_from_pipe_format)(pf != PIPE_FORMAT_NONE ? pf :
			    PIPE_FORMAT_R8G8B8A8_UNORM)->hw;
		}
		if (pf == PIPE_FORMAT_NONE) {
			pan_pack(&b[i * 2], ATTRIBUTE_BUFFER, cfg)
				;
			pan_pack(&b[i * 2 + 1], ATTRIBUTE_BUFFER, cfg)
				;
			continue;
		}
		pan_pack(&b[i * 2], ATTRIBUTE_BUFFER, cfg) {
			cfg.type = MALI_ATTRIBUTE_TYPE_3D_LINEAR;
			cfg.pointer = t->gpu;
			cfg.stride = util_format_get_blocksize(pf);
			cfg.size = (uint32_t)t->row_bytes * t->height;
		}
		pan_cast_and_pack(&b[i * 2 + 1], ATTRIBUTE_BUFFER_CONTINUATION_3D, cfg) {
			cfg.s_dimension = t->width;
			cfg.t_dimension = t->height;
			cfg.r_dimension = 1;
			cfg.row_stride = t->row_bytes;
		}
	}
	pan_pack(&b[2 * n], ATTRIBUTE_BUFFER, cfg)
		;
	s->images_desc = attrs.gpu;
	s->image_bufs = bufs.gpu;
	*bufs_gpu = bufs.gpu;
	return attrs.gpu;
}

static uint64_t s8_sampler_table(struct s8d_cmdbuf *cb, struct s8_stage_state *s, const struct s8_shader *sh)
{
	if (s->samplers_desc && s->for_pipeline == cb->pipeline)
		return s->samplers_desc;
	struct s8_ptr d = s8_alloc_descs(&cb->arena, S8_SAMPLER_COUNT, SAMPLER);
	if (!d.cpu)
		return 0;
	for (unsigned i = 0; i < S8_SAMPLER_COUNT; i++) {
		struct s8d_sampler smp = { .normalized = 1 };
		if (i < S8D_MAX_SAMPLERS && s->sampler_set[i])
			smp = s->samplers[i];
		else if (i >= S8_INLINE_SAMPLER_BASE && i - S8_INLINE_SAMPLER_BASE < sh->ninline)
			s8_inline_sampler(&smp, sh->inline_state[i - S8_INLINE_SAMPLER_BASE]);
		s8_pack_sampler((uint8_t *)d.cpu + i * pan_size(SAMPLER), &smp);
	}
	s->samplers_desc = d.gpu;
	return d.gpu;
}

/* An unbound device buffer reads zeros: address 0 is an MMU fault. */

/* UBO table: Metal buffers 0..27, the shader's tables, function constants,
 * device buffer addresses and the system values. */
static uint64_t s8_ubo_table(struct s8d_cmdbuf *cb, struct s8_stage_state *s, const struct s8_shader *sh,
    uint64_t fc, uint32_t fc_size, uint64_t sysvals)
{
	struct s8_ptr d = s8_alloc_descs(&cb->arena, S8_UBO_COUNT, UNIFORM_BUFFER);
	if (!d.cpu)
		return 0;
	if (!s->addrs) {
		struct s8_ptr a = s8_alloc(&cb->arena, S8D_MAX_BUFFERS * 8, 16);
		if (!a.cpu)
			return 0;
		uint64_t *addr = a.cpu;
		for (unsigned i = 0; i < S8D_MAX_BUFFERS; i++)
			addr[i] = s->buffers[i].set && s->buffers[i].gpu ? s->buffers[i].gpu : s8g.zeros.gpu;
		s->addrs = a.gpu;
	}
	struct mali_uniform_buffer_packed *ubo = d.cpu;
	for (unsigned i = 0; i < S8_UBO_COUNT; i++) {
		uint64_t ptr = 0, size = 0;
		if (i < S8_UBO_DATA && i < S8D_MAX_BUFFERS && s->buffers[i].set && s->buffers[i].gpu) {
			ptr = s->buffers[i].gpu;
			size = MIN2(s->buffers[i].length, 65536);
			/* UBO pointers must be 16-byte aligned; Metal buffer offsets
			 * need only be 4 (boot 52: a bound offset tripped the pack
			 * assertion and aborted backboardd). Copy such a range, but
			 * only what the shader can read: CoreAnimation suballocates
			 * its uniforms (4 to 176 bytes) from large ring buffers, so
			 * the length is the rest of the ring, and these are reads of
			 * uncached memory, here and again at the commit. */
			uint64_t full = size;
			if ((ptr & 15) && sh->ubo_bytes[i] != ~0u && !s8g.full_copy)
				size = MIN2(size, sh->ubo_bytes[i]);
			if (size == 0)
				ptr = 0;                /* bound, never read: the null range below */
			if ((ptr & 15) && s->buffers[i].cpu != NULL && size) {
				struct s8_ptr c = s8_alloc(&cb->arena, size, 16);
				if (c.cpu != NULL) {
					memcpy(c.cpu, s->buffers[i].cpu, size);
					ptr = c.gpu;
					s8_late_note(cb, c.cpu, s->buffers[i].cpu, size);
					s8_perf.enc++;
					s8_perf.enc_bytes += size;
					s8_perf.enc_full_bytes += full;
				}
			}
			if (ptr & 15) {
				static unsigned logged;
				if (logged++ < 10)
					s8_log("MTL draw: buffer %u at unaligned 0x%llx without CPU copy", i,
					    (unsigned long long)ptr);
				ptr = 0;
			}
		} else if (i == S8_UBO_DATA) {
			ptr = sh->data_gpu;
			size = sh->data_size;
		} else if (i == S8_UBO_FC) {
			ptr = fc;
			size = fc_size;
		} else if (i == S8_UBO_ADDRS) {
			ptr = s->addrs;
			size = S8D_MAX_BUFFERS * 8;
		} else if (i == S8_UBO_SYSVALS) {
			ptr = sysvals;
			size = S8_SV_SIZE;
		}
		/* An unbound UBO reads 64 zero bytes (entries must be >= 1). */
		if (ptr == 0 || size == 0) {
			ptr = s8g.statics.gpu + 0x500;
			size = 64;
		}
		pan_pack(&ubo[i], UNIFORM_BUFFER, cfg) {
			cfg.pointer = ptr;
			cfg.entries = MIN2(DIV_ROUND_UP(size, 16), 4096);
		}
	}
	return d.gpu;
}

/* Metal buffers without GPU memory (bytesNoCopy) are copied for the draw. */
static void s8_gpu_visible(struct s8d_cmdbuf *cb, struct s8_binding *b)
{
	if (!b->set || b->gpu || b->cpu == NULL || b->length == 0)
		return;
	struct s8_ptr p = s8_alloc(&cb->arena, b->length, 64);
	if (p.cpu == NULL)
		return;
	memcpy(p.cpu, b->cpu, b->length);
	b->gpu = p.gpu;
	s8_late_note(cb, p.cpu, b->cpu, b->length);
	s8_perf.enc++;
	s8_perf.enc_bytes += b->length;
	s8_perf.enc_full_bytes += b->length;
}

static uint64_t s8_viewport(struct s8d_cmdbuf *cb, struct s8_pass *p, float sysval[8])
{
	double vx = 0, vy = 0, vw = p->target.width, vh = p->target.height, zn = 0, zf = 1;
	if (cb->viewport_set) {
		vx = cb->viewport[0];
		vy = cb->viewport[1];
		vw = cb->viewport[2];
		vh = cb->viewport[3];
		zn = cb->viewport[4];
		zf = cb->viewport[5];
	}
	/* Metal NDC: y up, z 0..1; window y down. */
	sysval[0] = (float)(vw / 2);
	sysval[1] = (float)(-vh / 2);
	sysval[2] = (float)(zf - zn);
	sysval[4] = (float)(vx + vw / 2);
	sysval[5] = (float)(vy + vh / 2);
	sysval[6] = (float)zn;
	if (cb->vp_desc)
		return cb->vp_desc;
	int minx = (int)vx, miny = (int)vy, maxx = (int)(vx + vw), maxy = (int)(vy + vh);
	if (cb->scissor_set) {
		minx = MAX2(minx, (int)cb->scissor[0]);
		miny = MAX2(miny, (int)cb->scissor[1]);
		maxx = MIN2(maxx, (int)(cb->scissor[0] + cb->scissor[2]));
		maxy = MIN2(maxy, (int)(cb->scissor[1] + cb->scissor[3]));
	}
	minx = CLAMP(minx, 0, (int)p->target.width);
	maxx = CLAMP(maxx, 0, (int)p->target.width);
	miny = CLAMP(miny, 0, (int)p->target.height);
	maxy = CLAMP(maxy, 0, (int)p->target.height);
	maxx = maxx > minx ? maxx - 1 : maxx;
	maxy = maxy > miny ? maxy - 1 : maxy;
	struct s8_ptr d = s8_alloc_desc(&cb->arena, VIEWPORT);
	if (!d.cpu)
		return 0;
	pan_pack((struct mali_viewport_packed *)d.cpu, VIEWPORT, cfg) {
		cfg.scissor_minimum_x = minx;
		cfg.scissor_minimum_y = miny;
		cfg.scissor_maximum_x = maxx;
		cfg.scissor_maximum_y = maxy;
		cfg.minimum_z = (float)MIN2(zn, zf);
		cfg.maximum_z = (float)MAX2(zn, zf);
	}
	cb->vp_desc = d.gpu;
	return d.gpu;
}

static enum mali_draw_mode s8_draw_mode(unsigned prim, unsigned *verts)
{
	switch (prim) {
	case 0: *verts = 1; return MALI_DRAW_MODE_POINTS;
	case 1: *verts = 2; return MALI_DRAW_MODE_LINES;
	case 2: *verts = 2; return MALI_DRAW_MODE_LINE_STRIP;
	case 4: *verts = 3; return MALI_DRAW_MODE_TRIANGLE_STRIP;
	default: *verts = 3; return MALI_DRAW_MODE_TRIANGLES;
	}
}

/* Vertex attributes from the pipeline's vertex descriptor; buffer slots
 * pair up as in PanVK (2 per buffer for the NPOT continuation). */
static int s8_attributes(struct s8d_cmdbuf *cb, struct s8d_pipeline *pl, unsigned padded, unsigned instances,
    uint64_t *attribs, uint64_t *bufs)
{
	*attribs = *bufs = 0;
	if (pl->nattribs == 0)
		return 0;
	int slot_of[S8D_MAX_BUFFERS];
	unsigned nslots = 0, used[S8D_MAX_BUFFERS];
	for (unsigned i = 0; i < S8D_MAX_BUFFERS; i++)
		slot_of[i] = -1;
	for (unsigned i = 0; i < pl->nattribs; i++) {
		unsigned b = pl->attribs[i].buffer;
		if (pl->attribs[i].format && b < S8D_MAX_BUFFERS && slot_of[b] < 0) {
			slot_of[b] = (int)nslots;
			used[nslots++] = b;
		}
	}
	struct s8_ptr bd = s8_alloc_descs(&cb->arena, nslots * 2 + 1, ATTRIBUTE_BUFFER);
	/* All S8D_MAX_ATTRIBS entries: an attribute the shader reads but the
	 * pipeline does not describe is constant zero, not whatever follows. */
	struct s8_ptr ad = s8_alloc_descs(&cb->arena, S8D_MAX_ATTRIBS, ATTRIBUTE);
	if (!bd.cpu || !ad.cpu)
		return -1;
	struct mali_attribute_buffer_packed *bdesc = bd.cpu;
	struct s8_stage_state *vs = &cb->stage[S8D_STAGE_VERTEX];
	for (unsigned k = 0; k < nslots; k++) {
		unsigned b = used[k];
		struct s8_binding *bind = &vs->buffers[b];
		s8_gpu_visible(cb, bind);
		uint64_t addr = bind->gpu & ~63ULL;
		uint64_t size = bind->length + (bind->gpu & 63);
		bool per_instance = pl->layouts[b].step == 2;
		pan_pack(&bdesc[k * 2], ATTRIBUTE_BUFFER, cfg) {
			if (per_instance && instances > 1 && pl->layouts[b].rate == 1) {
				cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
				cfg.divisor_r = __builtin_ctz(padded);
			} else if (!per_instance && instances > 1) {
				cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
				cfg.divisor = padded;
			} else {
				cfg.type = MALI_ATTRIBUTE_TYPE_1D;
			}
			cfg.stride = (per_instance && instances <= 1) || pl->layouts[b].step == 0 ? 0 : pl->layouts[b].stride;
			cfg.pointer = addr;
			cfg.size = size;
		}
		memset(&bdesc[k * 2 + 1], 0, pan_size(ATTRIBUTE_BUFFER));
	}
	memset(&bdesc[nslots * 2], 0, pan_size(ATTRIBUTE_BUFFER));
	struct mali_attribute_packed *adesc = ad.cpu;
	for (unsigned i = 0; i < S8D_MAX_ATTRIBS; i++) {
		const struct s8d_vertex_attrib *a = &pl->attribs[i];
		enum pipe_format pf = s8_vertex_format(a->format);
		unsigned b = a->buffer < S8D_MAX_BUFFERS ? a->buffer : 0;
		pan_pack(&adesc[i], ATTRIBUTE, cfg) {
			if (!a->format || pf == PIPE_FORMAT_NONE || slot_of[b] < 0) {
				cfg.format = (MALI_CONSTANT << 12) | PAN_V6_SWIZZLE(0, 0, 0, 0);
			} else {
				cfg.buffer_index = slot_of[b] * 2;
				cfg.offset = a->offset + (vs->buffers[b].gpu & 63);
				cfg.offset_enable = true;
				cfg.format = GENX(pan_format_from_pipe_format)(pf)->hw;
			}
		}
	}
	*attribs = ad.gpu;
	*bufs = bd.gpu;
	return 0;
}

static void s8_draw(struct s8d_cmdbuf *cb, unsigned prim, unsigned start, unsigned count,
    unsigned instances, unsigned index_size, uint64_t index_gpu, const void *index_cpu)
{
	static unsigned logged;
	struct s8_pass *p = s8_cur(cb);
	struct s8d_pipeline *pl = cb->pipeline;
	if (p == NULL || count == 0 || instances == 0)
		return;
	struct s8_drec *rec = s8_drec_new(cb);
#define S8_SKIP (p->skipped++, rec != NULL ? (void)(rec->line = __LINE__) : (void)0)
	if (rec != NULL) {
		rec->pass = cb->current;
		rec->pl = pl ? pl->id : ~0u;
		rec->prim = prim;
		rec->count = count;
		rec->inst = instances;
		rec->isz = index_size;
		rec->lo = rec->lo2 = start;
		rec->range = rec->range2 = count;
		for (int k = 0; k < 4; k++) {
			rec->vp[k] = cb->viewport_set ? (float)cb->viewport[k] : -1.0f;
			rec->sc[k] = cb->scissor[k];
			const struct s8_binding *vb_ = &cb->stage[0].buffers[k], *fb_ = &cb->stage[1].buffers[k];
			rec->vcpu[k] = vb_->set ? vb_->cpu : NULL;
			rec->vlen[k] = vb_->set && vb_->cpu ? (uint32_t)MIN2(vb_->length, 256) : 0;
			rec->fcpu[k] = fb_->set ? fb_->cpu : NULL;
			rec->flen[k] = fb_->set && fb_->cpu ? (uint32_t)MIN2(fb_->length, 128) : 0;
		}
		rec->sc_set = cb->scissor_set;
		rec->cull = cb->cull;
		rec->winding = cb->winding;
		rec->vh = rec->fh = 0;          /* no hashing: uncached reads (s8d_cmdbuf_refresh) */
		if (index_size && index_cpu != NULL)
			rec->ic = index_cpu;
	}
	if (pl == NULL || pl->fs == NULL) {
		S8_SKIP;
		return;
	}
	{
		unsigned k;
		for (k = 0; k < p->npipes && p->pipes[k] != pl->id; k++)
			;
		if (k == p->npipes && k < S8_PASS_PIPES)
			p->pipes[p->npipes++] = pl->id;
	}
	if (pl->color != p->format && logged++ < 20)
		s8_log("MTL draw: pipeline %u format %d on a format %d target", pl->id, pl->color, p->format);
	if (p->jc.job_index + 4 >= UINT16_MAX) {
		S8_SKIP;
		return;
	}
	struct s8_stage_state *vst = &cb->stage[0], *fst = &cb->stage[1];
	for (unsigned i = 0; i < S8D_MAX_BUFFERS; i++) {
		if (vst->buffers[i].set && !vst->buffers[i].gpu) {
			s8_gpu_visible(cb, &vst->buffers[i]);
			vst->ubos = vst->addrs = 0;
		}
		if (fst->buffers[i].set && !fst->buffers[i].gpu) {
			s8_gpu_visible(cb, &fst->buffers[i]);
			fst->ubos = fst->addrs = 0;
		}
	}

	/* Index range: the vertex job shades min..max of the indices. */
	unsigned min_index = start, vertex_range = count;
	uint64_t indices = 0;
	if (index_size) {
		const uint8_t *ic = index_cpu;
		if (ic == NULL) {
			S8_SKIP;
			return;
		}
		/* one bulk copy out of the (uncached) buffer, then the scan */
		size_t ibytes = (size_t)count * index_size;
		if (ibytes > cb->iscratch_cap) {
			void *n = realloc(cb->iscratch, ibytes);
			if (n == NULL) {
				S8_SKIP;
				return;
			}
			cb->iscratch = n;
			cb->iscratch_cap = ibytes;
		}
		memcpy(cb->iscratch, ic, ibytes);
		const uint8_t *icc = cb->iscratch;
		uint32_t lo = UINT32_MAX, hi = 0;
		for (unsigned i = 0; i < count; i++) {
			uint32_t v = index_size == 2 ? ((const uint16_t *)icc)[i] : ((const uint32_t *)icc)[i];
			lo = MIN2(lo, v);
			hi = MAX2(hi, v);
		}
		min_index = lo;
		vertex_range = hi - lo + 1;
		if (rec != NULL) {
			rec->lo = rec->lo2 = lo;
			rec->range = rec->range2 = vertex_range;
		}
		if (rec != NULL) {
			rec->igpu = index_gpu;
			for (unsigned k = 0; k < 6 && k < count; k++)
				rec->idx[k] = index_size == 2 ? ((const uint16_t *)icc)[k] : ((const uint32_t *)icc)[k];
		}
		/* boot idx: copying the indices (all 0 1 2 2 3 0, cull none in
		 * the Settings frames) did not help; kept as s8idxcopy=1 */
		if (s8g.idx_copy)
			index_gpu = 0;
		if (index_gpu == 0) {
			struct s8_ptr ib = s8_alloc(&cb->arena, (uint64_t)count * index_size, 64);
			if (!ib.cpu) {
				S8_SKIP;
				return;
			}
			memcpy(ib.cpu, icc, ibytes);
			index_gpu = ib.gpu;
			s8_late_note(cb, ib.cpu, ic, (uint64_t)count * index_size);
		}
		indices = index_gpu;
	}
	unsigned padded = instances > 1 ? pan_padded_vertex_count(vertex_range) : vertex_range;

	/* System values per stage: viewport transform, render target
	 * conversion, first vertex, texture sizes. */
	struct s8_ptr sv[2];
	float svf[8] = { 0 };
	uint64_t viewport = s8_viewport(cb, p, svf);
	for (int st = 0; st < 2; st++) {
		sv[st] = s8_alloc(&cb->arena, S8_SV_SIZE, 16);
		if (!sv[st].cpu) {
			S8_SKIP;
			return;
		}
		uint32_t w[S8_SV_SIZE / 4] = { 0 };
		memcpy(w, svf, sizeof(svf));
		w[8] = pl->rt_conv[0];
		w[9] = pl->rt_conv[1];
		w[S8_SV_VERTEX_OFFSET / 4] = min_index;
		struct s8_stage_state *ss = &cb->stage[st];
		for (unsigned t = 0; t < S8D_MAX_TEXTURES; t++) {
			w[S8_SV_TEX_SIZE / 4 + t * 2] = ss->texture_set[t] ? ss->textures[t].width : 1;
			w[S8_SV_TEX_SIZE / 4 + t * 2 + 1] = ss->texture_set[t] ? ss->textures[t].height : 1;
		}
		w[S8_SV_TEX_SIZE / 4 + 31 * 2] = w[S8_SV_TEX_SIZE / 4 + 31 * 2 + 1] = 1;   /* null texture */
		memcpy(sv[st].cpu, w, sizeof(w));
	}

	uint64_t vs_ubos = s8_ubo_table(cb, vst, pl->vs, pl->vs_fc, pl->vs_fc_size, sv[0].gpu);
	uint64_t fs_ubos = s8_ubo_table(cb, fst, pl->fs, pl->fs_fc, pl->fs_fc_size, sv[1].gpu);
	for (unsigned t = 0; t < S8D_MAX_TEXTURES; t++)
		p->vtex |= vst->texture_set[t];
	uint64_t vs_tex = s8_texture_table(cb, vst, pl->vs), fs_tex = s8_texture_table(cb, fst, pl->fs);
	uint64_t vs_smp = s8_sampler_table(cb, vst, pl->vs), fs_smp = s8_sampler_table(cb, fst, pl->fs);
	/* fragment shaders that store to images (their RSD attribute count is
	 * 32): the bound textures as images */
	uint64_t fs_images = 0, fs_image_bufs = 0;
	if (pl->fs->attribute_count != 0)
		fs_images = s8_image_table(cb, fst, &fs_image_bufs);
	vst->for_pipeline = fst->for_pipeline = pl;
	uint64_t attribs = 0, attrib_bufs = 0;
	if (s8_attributes(cb, pl, padded, instances, &attribs, &attrib_bufs) != 0 || !vs_ubos || !fs_ubos || !viewport) {
		S8_SKIP;
		return;
	}

	/* Varying buffers. */
	unsigned nvert = padded * instances;
	struct s8_ptr vb = s8_alloc_descs(&cb->arena, S8_VARY_COUNT + 1, ATTRIBUTE_BUFFER);
	if (!vb.cpu) {
		S8_SKIP;
		return;
	}
	struct mali_attribute_buffer_packed *vbd = vb.cpu;
	uint64_t position = 0, psiz = 0;
	for (unsigned i = 0; i < S8_VARY_COUNT; i++) {
		uint64_t size = (uint64_t)nvert * pl->link.stride[i];
		struct s8_ptr m = { NULL, 0 };
		if (size) {
			m = s8_alloc(&cb->arena, size, 64);
			if (!m.cpu) {
				S8_SKIP;
				return;
			}
		}
		pan_pack(&vbd[i], ATTRIBUTE_BUFFER, cfg) {
			cfg.stride = pl->link.stride[i];
			cfg.size = size;
			cfg.pointer = m.gpu;
		}
		if (i == S8_VARY_GENERAL && rec != NULL) {
			rec->gen = m.cpu;
			rec->gen_stride = pl->link.stride[i];
		}
		if (i == S8_VARY_POSITION) {
			position = m.gpu;
			if (rec != NULL) {
				rec->pos = m.cpu;
				rec->pos_stride = pl->link.stride[i];
			}
		}
		if (i == S8_VARY_PSIZ)
			psiz = m.gpu;
	}
	memset(&vbd[S8_VARY_COUNT], 0, pan_size(ATTRIBUTE_BUFFER));

	/* Fragment renderer state + blend (blend constant per draw), then the
	 * other render targets' blend descriptors Off: see s8_blend_off_rts. */
	struct s8_ptr rsd = s8_alloc(&cb->arena, pan_size(RENDERER_STATE) + S8_BLEND_RTS * pan_size(BLEND),
	    pan_alignment(RENDERER_STATE));
	if (!rsd.cpu) {
		S8_SKIP;
		return;
	}
	memcpy(rsd.cpu, &pl->fs_rsd, pan_size(RENDERER_STATE));
	if (cb->mode < 0)
		cb->mode = s8_ab_mode();
	if (cb->mode & 1) {
		pan_unpack((struct mali_renderer_state_packed *)rsd.cpu, RENDERER_STATE, r0);
		pan_pack((struct mali_renderer_state_packed *)rsd.cpu, RENDERER_STATE, cfg) {
			cfg = r0;
			cfg.properties.allow_forward_pixel_to_kill = false;
			cfg.properties.allow_forward_pixel_to_be_killed = false;
		}
	}
	struct mali_blend_packed *bl = (void *)((uint8_t *)rsd.cpu + pan_size(RENDERER_STATE));
	memcpy(bl, &pl->blend, pan_size(BLEND));
	if (cb->mode & 2) {
		pan_unpack(bl, BLEND, b0);
		if (b0.internal.mode == MALI_BLEND_MODE_OPAQUE) {
			pan_pack(bl, BLEND, cfg) {
				cfg = b0;
				cfg.internal.mode = MALI_BLEND_MODE_FIXED_FUNCTION;
				cfg.internal.fixed_function.alpha_zero_nop = false;
				cfg.internal.fixed_function.alpha_one_store = false;
			}
		}
	}
	s8_blend_off_rts(bl);
	if (pl->blend_uses_constant) {
		float c = pl->constant_mask ? cb->blend_color[ffs(pl->constant_mask) - 1] : 0;
		/* pack_blend_constant: unorm of the channel size, left aligned in 16 bits */
		unsigned chan = util_format_description(pl->color)->channel[0].size;
		uint16_t unorm = (uint16_t)(CLAMP(c, 0.0f, 1.0f) * ((1 << chan) - 1));
		bl->opaque[0] |= (uint32_t)(unorm << (16 - chan)) << 16;
	}

	p->tls_size = MAX2(p->tls_size, pl->tls_size);

	struct mali_invocation_packed invocation;
	pan_pack_work_groups_compute(&invocation, 1, vertex_range, instances, 1, 1, 1, true, false);

	/* Vertex job. */
	struct s8_ptr vj = s8_alloc_desc(&cb->arena, COMPUTE_JOB);
	struct s8_ptr tj = s8_alloc_desc(&cb->arena, TILER_JOB);
	if (!vj.cpu || !tj.cpu) {
		S8_SKIP;
		return;
	}
	memcpy(pan_section_ptr(vj.cpu, COMPUTE_JOB, INVOCATION), &invocation, pan_size(INVOCATION));
	pan_section_pack(vj.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
		cfg.job_task_split = 5;
	}
	pan_section_pack(vj.cpu, COMPUTE_JOB, DRAW, cfg) {
		cfg.state = pl->vs_rsd;
		cfg.attributes = attribs;
		cfg.attribute_buffers = attrib_bufs;
		cfg.varyings = pl->link.vs_attribs;
		cfg.varying_buffers = vb.gpu;
		cfg.thread_storage = p->tls.gpu;
		cfg.offset_start = min_index;
		cfg.instance_size = instances > 1 ? padded : 1;
		cfg.uniform_buffers = vs_ubos;
		cfg.textures = vs_tex;
		cfg.samplers = vs_smp;
	}

	/* Tiler job. */
	unsigned pv;
	enum mali_draw_mode mode = s8_draw_mode(prim, &pv);
	memcpy(pan_section_ptr(tj.cpu, TILER_JOB, INVOCATION), &invocation, pan_size(INVOCATION));
	pan_section_pack(tj.cpu, TILER_JOB, PRIMITIVE, cfg) {
		cfg.draw_mode = mode;
		if (pl->writes_psiz && prim == 0)
			cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;
		cfg.first_provoking_vertex = true;
		cfg.job_task_split = 6;
		cfg.index_count = count;
		if (index_size) {
			cfg.indices = indices;
			cfg.base_vertex_offset = -(int64_t)min_index;
			cfg.index_type = index_size == 4 ? MALI_INDEX_TYPE_UINT32 : MALI_INDEX_TYPE_UINT16;
		} else {
			cfg.index_type = MALI_INDEX_TYPE_NONE;
		}
	}
	pan_section_pack(tj.cpu, TILER_JOB, PRIMITIVE_SIZE, cfg) {
		if (pl->writes_psiz && prim == 0)
			cfg.size_array = psiz;
		else
			cfg.fixed_sized = 1.0f;
	}
	pan_section_pack(tj.cpu, TILER_JOB, DRAW, cfg) {
		/* Metal's winding is in NDC (y up); the tiler sees window
		 * coordinates (y down), which flips it. */
		cfg.front_face_ccw = cb->winding == 0;
		cfg.cull_front_face = cb->cull == 1;
		cfg.cull_back_face = cb->cull == 2;
		if (mode == MALI_DRAW_MODE_LINES || mode == MALI_DRAW_MODE_LINE_STRIP)
			cfg.flat_shading_vertex = true;
		cfg.position = position;
		cfg.state = rsd.gpu;
		cfg.viewport = viewport;
		cfg.varyings = pl->link.fs_attribs;
		cfg.varying_buffers = pl->link.fs_attribs ? vb.gpu : 0;
		cfg.thread_storage = p->tls.gpu;
		cfg.offset_start = min_index;
		cfg.instance_size = instances > 1 ? padded : 1;
		cfg.instance_primitive_size = s8w.ips1 && instances <= 1 ? 1 : pan_padded_vertex_count(DIV_ROUND_UP(padded, pv));
		cfg.uniform_buffers = fs_ubos;
		cfg.textures = fs_tex;
		cfg.samplers = fs_smp;
		cfg.attributes = fs_images;
		cfg.attribute_buffers = fs_image_bufs;
	}
	pan_section_pack(tj.cpu, TILER_JOB, TILER, cfg) {
		cfg.address = p->tiler_ctx.gpu;
	}
	pan_section_pack(tj.cpu, TILER_JOB, PADDING, padding);

	struct pan_ptr vjp = { .cpu = vj.cpu, .gpu = vj.gpu }, tjp = { .cpu = tj.cpu, .gpu = tj.gpu };
	unsigned vid = pan_jc_add_job(&p->jc, MALI_JOB_TYPE_VERTEX, s8w.barrier, s8w.nopf, 0, 0, &vjp, false);
	pan_jc_add_job(&p->jc, MALI_JOB_TYPE_TILER, s8w.barrier, s8w.nopf, vid, 0, &tjp, false);
	if (p->njobs + 2 <= S8_LOG_JOBS) {     /* for the failure log */
		p->jobs[p->njobs++] = vj;
		p->jobs[p->njobs++] = tj;
	}
	p->draws++;
}

void s8d_draw(struct s8d_cmdbuf *cb, unsigned prim, unsigned start, unsigned count,
    unsigned instances, unsigned index_size, uint64_t index_gpu, const void *index_cpu)
{
	uint64_t t0 = s8_now_ns();
	s8_draw(cb, prim, start, count, instances, index_size, index_gpu, index_cpu);
	s8_perf.draw_ns += s8_now_ns() - t0;
	s8_perf.draws++;
}

/* ---- execution ---- */

static int s8_submit_report(int rc, const struct s8mali_submit *s, const char *what, unsigned pass_draws,
    const struct s8_ptr *jobs, unsigned njobs)
{
	static unsigned faults;
	if (rc != 0 || s->result != 0) {
		if (faults++ < 30) {
			s8_log("MTL %s job chain failed: result %u js 0x%x irq 0x%x fault 0x%x at 0x%llx (%u draws)",
			    what, s->result, s->js_status, s->irq_rawstat, s->as_fault,
			    (unsigned long long)s->as_fault_addr, pass_draws);
			/* Job headers as the GPU left them: exception status,
			 * first incomplete task, fault pointer (the address the
			 * job could not access), type. */
			for (unsigned i = 0; i < njobs; i++) {
				const volatile uint32_t *h = jobs[i].cpu;
				s8_log("MTL   job %u at 0x%llx: type %u exc 0x%x task 0x%x fault ptr 0x%llx",
				    i, (unsigned long long)jobs[i].gpu, (h[4] >> 1) & 0x7f, h[0], h[1],
				    (unsigned long long)h[2] | (unsigned long long)h[3] << 32);
			}
		}
		return -1;
	}
	return 0;
}

static int s8_submit(uint64_t jc, unsigned slot, const char *what, unsigned pass_draws,
    const struct s8_ptr *jobs, unsigned njobs, uint32_t *elapsed_us)
{
	struct s8mali_submit s = { .jc = jc, .slot = slot, .timeout_ms = 2000 };
	/*
	 * Descriptors, indices, vertex data and the late copies are written
	 * through write-combining mappings, and the kernel starts the job slot
	 * with a plain register store (no DSB in s8gpu_user_submit, unlike
	 * the display path): buffered writes could reach memory after the GPU
	 * read them, so a pass ran with part of the arena's previous contents
	 * (boot ab2: Settings cells lost at random, draw by draw and triangle
	 * by triangle, in every A/B mode, frame 107 good and 106 bad with the
	 * same draws). DSB SY (allowed at EL0) completes them first, and again
	 * after the job so nothing of its output is read early.
	 */
#ifdef __aarch64__
	__asm__ volatile("dsb sy" ::: "memory");
#endif
	int rc = ioctl(s8_fd(), S8MALI_SUBMIT, &s);
#ifdef __aarch64__
	__asm__ volatile("dsb sy" ::: "memory");
#endif
	if (elapsed_us != NULL)
		*elapsed_us = s.elapsed_us;
	return s8_submit_report(rc, &s, what, pass_draws, jobs, njobs);
}

/*
 * Once, after the first failed vertex/tiler chain: every non-zero 72-byte
 * block of the GPU memory this process owns (allocations up to 4 MiB, so
 * the slabs with all descriptors, shaders and small buffers, not the tiler
 * heap or big textures) as "MTL D <gpu> <base64>" lines, plus the chain
 * head. tools/dreamlte/metal/test/undump.py rebuilds the memory from the
 * kernel log for pandecode and the loader replay.
 */
static void s8_b64(char *out, const uint8_t *in, unsigned n)
{
	static const char t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	for (unsigned i = 0; i < n; i += 3) {
		uint32_t v = (uint32_t)in[i] << 16 | (uint32_t)(i + 1 < n ? in[i + 1] : 0) << 8 |
		    (i + 2 < n ? in[i + 2] : 0);
		*out++ = t[v >> 18];
		*out++ = t[(v >> 12) & 63];
		*out++ = i + 1 < n ? t[(v >> 6) & 63] : '=';
		*out++ = i + 2 < n ? t[v & 63] : '=';
	}
	*out = 0;
}

#define S8_DUMP_BLOCK 72
#define S8_DUMP_MAX_LINES 24000         /* ~2.7 MB of the 4 MiB console ring */

/* The slabs (4 MiB: descriptors, shaders, small buffers), the command
 * buffer chunks (S8_CHUNK) and allocations up to 256 KiB; not the tiler
 * heap, textures or big buffers. */
static int s8_dump_wanted(uint64_t size)
{
	return size == (4u << 20) || size == S8_CHUNK || size <= (256u << 10);
}

/* jc/slot: the failed chain; vt: the pass's vertex/tiler chain (the draws'
 * descriptors); fault: the failed job's fault pointer, whose region is
 * dumped first and whatever its size. Once per process. */
static void s8_dump(uint64_t jc, unsigned slot, uint64_t vt, uint64_t fault)
{
	static int done;
	/* s8diag=1 only: 24000 lines took minutes and the log's older half */
	if (!s8_diag_enabled() || done++)
		return;
	uint64_t gpu[64], size[64];
	void *cpu[64];
	unsigned n = s8_mem_regions(gpu, cpu, size, 64), lines = 0;
	s8_log("MTL dump begin: chain 0x%llx slot %u, %u regions", (unsigned long long)jc, slot, n);
	s8_log("MTL dump vt chain 0x%llx fault 0x%llx", (unsigned long long)vt, (unsigned long long)fault);
	/* the region holding the fault pointer first */
	for (unsigned r = 1; r < n; r++) {
		if (fault >= gpu[r] && fault < gpu[r] + size[r]) {
			uint64_t g = gpu[r], s = size[r];
			void *c = cpu[r];
			gpu[r] = gpu[0], size[r] = size[0], cpu[r] = cpu[0];
			gpu[0] = g, size[0] = s, cpu[0] = c;
		}
	}
	for (unsigned r = 0; r < n; r++) {
		int with_fault = fault >= gpu[r] && fault < gpu[r] + size[r];
		int wanted = s8_dump_wanted(size[r]) || with_fault;
		s8_log("MTL dump region 0x%llx size 0x%llx%s%s", (unsigned long long)gpu[r],
		    (unsigned long long)size[r], wanted ? "" : " (skipped)", with_fault ? " (fault)" : "");
		if (!wanted)
			continue;
		const volatile uint8_t *src = cpu[r];
		/* a fault region up to 1 MiB whole (a shader's code), a bigger one
		 * as 64 KiB around the fault, so the descriptors still fit */
		uint64_t lo = 0, hi = size[r];
		if (with_fault && size[r] > (1u << 20) && !s8_dump_wanted(size[r])) {
			uint64_t at = fault - gpu[r];
			lo = at > (64u << 10) ? (at - (64u << 10)) / S8_DUMP_BLOCK * S8_DUMP_BLOCK : 0;
			hi = lo + (128u << 10) < size[r] ? lo + (128u << 10) : size[r];
		}
		for (uint64_t o = lo; o + S8_DUMP_BLOCK <= hi && lines < S8_DUMP_MAX_LINES;
		    o += S8_DUMP_BLOCK) {
			uint8_t b[S8_DUMP_BLOCK];
			int any = 0;
			for (unsigned i = 0; i < S8_DUMP_BLOCK; i++) {
				b[i] = src[o + i];
				any |= b[i];
			}
			if (!any)
				continue;
			char line[S8_DUMP_BLOCK / 3 * 4 + 1];
			s8_b64(line, b, S8_DUMP_BLOCK);
			s8_log("MTL D %llx %s", (unsigned long long)(gpu[r] + o), line);
			/* the console ring is 4 MiB and flushed every 10 s: pace it */
			if ((++lines & 255) == 0)
				usleep(20000);
		}
	}
	s8_log("MTL dump end: %u lines", lines);
}

/* GPU memory the passes use, for matching fault pointers (first failures). */
static void s8_log_layout(const struct s8_pass *p)
{
	static unsigned logged;
	if (logged++ >= 3)
		return;
	/* S8MALI_LOG lines hold 119 characters */
	s8_log("MTL layout: target 0x%llx %ux%u bpr %u fmt %u, fbd 0x%llx",
	    (unsigned long long)p->target.gpu, p->target.width, p->target.height, p->target.row_bytes,
	    p->target.format, (unsigned long long)p->fbd.gpu);
	s8_log("MTL layout: tiler ctx 0x%llx heap desc 0x%llx heap 0x%llx+0x%llx",
	    (unsigned long long)p->tiler_ctx.gpu, (unsigned long long)p->tiler_heap.gpu,
	    (unsigned long long)s8g.tiler_heap.gpu, (unsigned long long)s8g.tiler_heap.size);
	s8_log("MTL layout: tls desc 0x%llx per thread %u, storage 0x%llx+0x%llx",
	    (unsigned long long)p->tls.gpu, p->tls_size, (unsigned long long)s8g.tls.gpu,
	    (unsigned long long)s8g.tls.size);
}

/* Frame shader DCD that reloads the target (pan_preload_emit_dcd). */
static int s8_preload(struct s8d_cmdbuf *cb, struct s8_pass *p)
{
	pthread_mutex_lock(&s8g.lock);         /* shaders are parsed on first use */
	struct s8_shader *sh = s8_shader("@preload");
	pthread_mutex_unlock(&s8g.lock);
	if (sh == NULL)
		return -1;
	struct s8_ptr dcds = s8_alloc_descs(&cb->arena, 3, DRAW);
	struct s8_ptr rsd = s8_alloc(&cb->arena, pan_size(RENDERER_STATE) + S8_BLEND_RTS * pan_size(BLEND),
	    pan_alignment(RENDERER_STATE));
	struct s8_ptr tex = s8_alloc_desc(&cb->arena, TEXTURE);
	struct s8_ptr surf = s8_alloc_desc(&cb->arena, SURFACE_WITH_STRIDE);
	struct s8_ptr smp = s8_alloc_desc(&cb->arena, SAMPLER);
	if (!dcds.cpu || !rsd.cpu || !tex.cpu || !surf.cpu || !smp.cpu)
		return -1;
	pan_unpack(&sh->rsd, RENDERER_STATE, rs);
	pan_pack((struct mali_renderer_state_packed *)rsd.cpu, RENDERER_STATE, cfg) {
		cfg = rs;
		/* its own one-entry tables below (the cache's RSDs say 32) */
		cfg.shader.texture_count = 1;
		cfg.shader.sampler_count = 1;
		cfg.multisample_misc.sample_mask = 0xFFFF;
		cfg.multisample_misc.depth_function = MALI_FUNC_ALWAYS;
		cfg.stencil_mask_misc.stencil_mask_front = 0xFF;
		cfg.stencil_mask_misc.stencil_mask_back = 0xFF;
		cfg.stencil_front.compare_function = MALI_FUNC_ALWAYS;
		cfg.stencil_front.stencil_fail = MALI_STENCIL_OP_REPLACE;
		cfg.stencil_front.depth_fail = MALI_STENCIL_OP_REPLACE;
		cfg.stencil_front.depth_pass = MALI_STENCIL_OP_REPLACE;
		cfg.stencil_front.mask = 0xFF;
		cfg.stencil_back = cfg.stencil_front;
		cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
		cfg.properties.pixel_kill_operation = MALI_PIXEL_KILL_FORCE_EARLY;
		cfg.properties.allow_forward_pixel_to_kill = !(cb->mode > 0 && (cb->mode & 1));
		cfg.properties.allow_forward_pixel_to_be_killed = !(cb->mode > 0 && (cb->mode & 1));
	}
	pan_pack((struct mali_blend_packed *)((uint8_t *)rsd.cpu + pan_size(RENDERER_STATE)), BLEND, cfg) {
		cfg.round_to_fb_precision = true;
		cfg.srgb = util_format_is_srgb(p->format);
		cfg.internal.mode = MALI_BLEND_MODE_OPAQUE;
		cfg.equation.rgb.a = MALI_BLEND_OPERAND_A_SRC;
		cfg.equation.rgb.b = MALI_BLEND_OPERAND_B_SRC;
		cfg.equation.rgb.c = MALI_BLEND_OPERAND_C_ZERO;
		cfg.equation.alpha.a = MALI_BLEND_OPERAND_A_SRC;
		cfg.equation.alpha.b = MALI_BLEND_OPERAND_B_SRC;
		cfg.equation.alpha.c = MALI_BLEND_OPERAND_C_ZERO;
		cfg.equation.color_mask = 0xf;
		cfg.internal.fixed_function.num_comps = 4;
		cfg.internal.fixed_function.conversion.memory_format =
		    GENX(pan_dithered_format_from_pipe_format)(p->format, false);
		cfg.internal.fixed_function.conversion.register_format = MALI_REGISTER_FILE_FORMAT_F32;
		cfg.internal.fixed_function.rt = 0;
	}
	s8_blend_off_rts((struct mali_blend_packed *)((uint8_t *)rsd.cpu + pan_size(RENDERER_STATE)));
	s8_pack_texture(tex.cpu, surf.cpu, surf.gpu, &p->target);
	struct s8d_sampler nearest = { .normalized = 0 };
	s8_pack_sampler(smp.cpu, &nearest);
	struct s8_ptr vpd = s8_alloc_desc(&cb->arena, VIEWPORT);
	if (!vpd.cpu)
		return -1;
	pan_pack((struct mali_viewport_packed *)vpd.cpu, VIEWPORT, cfg) {
		cfg.scissor_maximum_x = p->target.width - 1;
		cfg.scissor_maximum_y = p->target.height - 1;
	}
	memset(dcds.cpu, 0, 3 * pan_size(DRAW));
	pan_pack((struct mali_draw_packed *)dcds.cpu, DRAW, cfg) {
		cfg.thread_storage = p->tls.gpu;
		cfg.state = rsd.gpu;
		cfg.viewport = vpd.gpu;
		cfg.textures = tex.gpu;
		cfg.samplers = smp.gpu;
		cfg.clean_fragment_write = false;
	}
	p->preload_dcd = dcds;
	return 0;
}

/* The pass's descriptors, with tiler heap 0 or 1. 0 on success. */
static int s8_pass_setup(struct s8d_cmdbuf *cb, struct s8_pass *p, unsigned heap)
{
	uint32_t wb = 0, internal = 0, sw = 0;
	if (!s8_rt_formats(p->format, &wb, &internal, &sw))
		return -1;
	unsigned w = p->target.width, h = p->target.height;
	const s8_mem *hm = heap ? &s8g.tiler_heap2 : &s8g.tiler_heap;
	p->heap = heap;

	/* Thread storage. */
	struct pan_tls_info tls = { 0 };
	tls.tls.size = p->tls_size;
	tls.tls.ptr = s8_tls(p->tls_size);
	if (p->tls_size && !tls.tls.ptr)
		return -1;
	GENX(pan_emit_tls)(&tls, p->tls.cpu);

	/* Tiler heap and context (fresh per pass: the tiler updates them). */
	if (p->draws) {
		pan_pack((struct mali_tiler_heap_packed *)p->tiler_heap.cpu, TILER_HEAP, cfg) {
			cfg.size = S8_TILER_HEAP;
			cfg.base = hm->gpu;
			cfg.bottom = hm->gpu;
			cfg.top = hm->gpu + S8_TILER_HEAP;
		}
		unsigned max_levels = (s8g.tiler_features >> 8) & 0xf;
		pan_pack((struct mali_tiler_context_packed *)p->tiler_ctx.cpu, TILER_CONTEXT, cfg) {
			cfg.hierarchy_mask = s8w.hmask1 ? 1 : GENX(pan_select_tiler_hierarchy_mask)(w, h,
			    max_levels ? max_levels : 8, S8_TILE_SIZE, S8_TILER_HEAP);
			cfg.fb_width = w;
			cfg.fb_height = h;
			cfg.heap = p->tiler_heap.gpu;
			cfg.sample_pattern = MALI_SAMPLE_PATTERN_SINGLE_SAMPLED;
		}
	}

	bool preload = p->load == 1 && s8_preload(cb, p) == 0;
	pan_section_pack(p->fbd.cpu, FRAMEBUFFER, PARAMETERS, cfg) {
		/* INTERSECT: tiles without primitives are neither reloaded nor
		 * written (clean writes are off for load 1, so Mesa's TSIX-2033
		 * case does not apply); a hint the hardware may ignore. */
		cfg.pre_frame_0 = !preload ? MALI_PRE_POST_FRAME_SHADER_MODE_NEVER :
		    s8g.intersect ? MALI_PRE_POST_FRAME_SHADER_MODE_INTERSECT : MALI_PRE_POST_FRAME_SHADER_MODE_ALWAYS;
		cfg.pre_frame_1 = MALI_PRE_POST_FRAME_SHADER_MODE_NEVER;
		cfg.post_frame = MALI_PRE_POST_FRAME_SHADER_MODE_NEVER;
		cfg.sample_locations = s8g.sample_positions;
		cfg.frame_shader_dcds = preload ? p->preload_dcd.gpu : 0;
		cfg.tiler = p->draws ? p->tiler_ctx.gpu : 0;
		cfg.width = w;
		cfg.height = h;
		cfg.bound_max_x = w - 1;
		cfg.bound_max_y = h - 1;
		cfg.effective_tile_size = S8_TILE_SIZE;
		cfg.tie_break_rule = MALI_TIE_BREAK_RULE_MINUS_180_IN_0_OUT;
		cfg.render_target_count = 1;
		cfg.z_internal_format = MALI_Z_INTERNAL_FORMAT_D24;
		cfg.color_buffer_allocation = 1024;
		cfg.sample_count = 1;
		cfg.sample_pattern = MALI_SAMPLE_PATTERN_SINGLE_SAMPLED;
	}
	pan_section_pack(p->fbd.cpu, FRAMEBUFFER, PADDING, padding);
	pan_cast_and_pack((uint8_t *)p->fbd.cpu + pan_size(FRAMEBUFFER), RGB_RENDER_TARGET, cfg) {
		cfg.internal_buffer_offset = 0;
		cfg.internal_format = internal;
		cfg.write_enable = true;
		cfg.writeback_format = wb;
		cfg.swizzle = sw;
		cfg.srgb = util_format_is_srgb(p->format);
		cfg.writeback_block_format = MALI_BLOCK_FORMAT_LINEAR;
		cfg.writeback_buffer.base = p->target.gpu;
		cfg.writeback_buffer.row_stride = p->target.row_bytes;
		cfg.writeback_buffer.surface_stride = 0;
		cfg.dithering_enable = false;
		cfg.clean_pixel_write_enable = p->load != 1;
		if (p->load == 2) {
			cfg.clear.color_0 = p->clear[0];
			cfg.clear.color_1 = p->clear[1];
			cfg.clear.color_2 = p->clear[2];
			cfg.clear.color_3 = p->clear[3];
		}
	}
	pan_section_pack(p->fragment.cpu, FRAGMENT_JOB, HEADER, cfg) {
		cfg.type = MALI_JOB_TYPE_FRAGMENT;
		cfg.index = 1;
	}
	pan_section_pack(p->fragment.cpu, FRAGMENT_JOB, PAYLOAD, cfg) {
		cfg.bound_min_x = 0;
		cfg.bound_min_y = 0;
		cfg.bound_max_x = (w - 1) >> 4;
		cfg.bound_max_y = (h - 1) >> 4;
		cfg.framebuffer = p->fbd.gpu | 1;     /* MFBD, one RT, no ZS/CRC extension */
	}

	return 0;
}

static struct s8_pass *s8_pass_at(struct s8d_cmdbuf *cb, int idx)
{
	if (cb == NULL || idx < 0 || (unsigned)idx >= cb->npasses || !cb->passes[idx].valid)
		return NULL;
	return &cb->passes[idx];
}

/*
 * Can q's vertex/tiler chain run while p's fragment job does? Only when its
 * vertex shaders sample no texture (p's target may be one of them), the
 * thread storage is already as large as both need (growing it would free
 * what the running job uses) and the second tiler heap is there.
 */
static bool s8_can_pair(const struct s8_pass *p, const struct s8_pass *q)
{
	if (!s8g.pair || s8g.canaries || s8g.stress_heapclear || s8w.heapclr || q == NULL || q->state != 0 ||
	    q->draws == 0 || q->vtex || s8g.selftesting)
		return false;
	uint32_t tls = p->tls_size > q->tls_size ? p->tls_size : q->tls_size;
	if (p->state == 1 && tls > s8g.tls_per_thread)
		return false;           /* p's descriptors already point to it */
	s8_tls(tls);
	if (s8g.tiler_heap2.cpu == NULL && s8_mem_alloc(&s8g.tiler_heap2, S8_TILER_HEAP, 4096) != 0) {
		s8_log("MTL draw: no second tiler heap, passes run one by one");
		s8g.pair = false;
		return false;
	}
	return true;
}

/* p's fragment job, and q's vertex/tiler chain (NULL: none) next to it. */
static int s8_submit_fragment(struct s8_pass *p, struct s8_pass *q, uint32_t *us, uint32_t *q_us)
{
	if (q == NULL)
		return s8_submit(p->fragment.gpu, 0, "fragment", p->draws, &p->fragment, 1, us);
	struct s8mali_submit2 s = { .job = {
		{ .jc = p->fragment.gpu, .slot = 0, .timeout_ms = 2000 },
		{ .jc = q->jc.first_job, .slot = 1, .timeout_ms = 2000 },
	} };
#ifdef __aarch64__
	__asm__ volatile("dsb sy" ::: "memory");        /* as in s8_submit */
#endif
	int rc = ioctl(s8_fd(), S8MALI_SUBMIT2, &s);
#ifdef __aarch64__
	__asm__ volatile("dsb sy" ::: "memory");
#endif
	*us = s.job[0].elapsed_us;
	*q_us = s.job[1].elapsed_us;
	q->state = s8_submit_report(rc, &s.job[1], "vertex/tiler", q->draws, q->jobs, q->njobs) == 0 ? 1 : -1;
	return s8_submit_report(rc, &s.job[0], "fragment", p->draws, &p->fragment, 1);
}

int s8d_pass_execute(struct s8d_cmdbuf *cb, int idx, int next)
{
	static unsigned logged;
	struct s8_pass *p = s8_pass_at(cb, idx), *q = s8_pass_at(cb, next);
	if (p == NULL || p->state < 0)
		return -1;
	unsigned w = p->target.width, h = p->target.height;
	uint64_t t0 = s8_now_ns();
	bool pair = s8_can_pair(p, q);          /* first: it may grow the thread storage */
	if (p->state == 0 && s8_pass_setup(cb, p, 0) != 0)
		return -1;

	/* canaries at every MiB of the tiler heap: after the pass, the highest
	 * one overwritten tells how much of it the tiler used */
	volatile uint32_t *hc = s8g.canaries ? (volatile uint32_t *)s8g.tiler_heap.cpu : NULL;
	unsigned heap_mb = S8_TILER_HEAP >> 20;
	if ((s8g.stress_heapclear || s8w.heapclr) && p->draws)
		memset(s8g.tiler_heap.cpu, 0, 1u << 20);
	if (p->draws && hc != NULL)
		for (unsigned k = 1; k < heap_mb; k++)
			hc[(k << 20) / 4] = 0x5838c0deu ^ k;
	if (p->draws && p->state == 0 && s8_submit(p->jc.first_job, 1, "vertex/tiler", p->draws, p->jobs, p->njobs, NULL) != 0) {
		s8_log_layout(p);
		const volatile uint32_t *h = p->njobs ? p->jobs[0].cpu : NULL;
		s8_dump(p->jc.first_job, 1, p->jc.first_job, h ? (h[2] | (uint64_t)h[3] << 32) : 0);
		return -1;
	}
	uint64_t t1 = s8_now_ns();
	if (pair && s8_pass_setup(cb, q, !p->heap) != 0)
		pair = false;
	uint32_t f_us = 0, q_us = 0;
	if (s8_submit_fragment(p, pair ? q : NULL, &f_us, &q_us) != 0) {
		s8_log_layout(p);
		const volatile uint32_t *h = p->fragment.cpu;     /* header: fault pointer at +8 */
		s8_dump(p->fragment.gpu, 0, p->draws ? p->jc.first_job : 0, h[2] | (uint64_t)h[3] << 32);
		return -1;
	}
	uint64_t t2 = s8_now_ns();
	if (p->draws && hc != NULL) {
		unsigned used = 1;
		for (unsigned k = heap_mb - 1; k >= 1; k--)
			if (hc[(k << 20) / 4] != (0x5838c0deu ^ k)) {
				used = k + 1;
				break;
			}
		static unsigned heap_logged;
		if (used > s8g.heap_peak_mb || (used + 1 >= heap_mb && heap_logged < 200)) {
			if (used > s8g.heap_peak_mb)
				s8g.heap_peak_mb = used;
			if (heap_logged++ < 200)
				s8_log("MTL tiler heap: pass %ux%u load %u, %u draws: about %u of %u MiB used%s", w, h, p->load,
				    p->draws, used, heap_mb, used + 1 >= heap_mb ? " (FULL)" : "");
		}
	}
	if (pair) {
		s8_perf.pairs++;
		s8_perf.over_us += f_us < q_us ? f_us : q_us;
	}
	s8_perf.passes++;
	s8_perf.full += w * h >= 1000000;
	s8_perf.preload += p->load == 1;
	s8_perf.vt_ns += t1 - t0;
	s8_perf.frag_ns += t2 - t1;
	if (logged++ < 40 || logged % 500 == 0)
		s8_log("MTL pass %ux%u fmt %u load %u: %u draws (%u skipped), vt %llu us, frag %llu us",
		    w, h, p->target.format, p->load, p->draws, p->skipped,
		    (unsigned long long)((t1 - t0) / 1000), (unsigned long long)((t2 - t1) / 1000));
	/* which pipelines make a pass slow (the uber shader's specialisations) */
	static unsigned slow_logged;
	if (t2 - t1 > 50000000ULL && slow_logged++ < 60) {
		char ids[80];
		int n = 0;
		ids[0] = 0;
		for (unsigned k = 0; k < p->npipes && n >= 0 && n < (int)sizeof(ids) - 8; k++)
			n += snprintf(ids + n, sizeof(ids) - n, " %u", p->pipes[k]);
		s8_log("MTL slow pass %ux%u: frag %llu ms, pipelines%s", w, h,
		    (unsigned long long)((t2 - t1) / 1000000), ids);
	}
	return 0;
}

/*
 * Self-test on the GPU, once per process before the first command buffer:
 * known inputs through the paths CoreAnimation's frames take, results
 * logged against the expected BGRA8 texel (boot nocopy1: images came out
 * noisy, one channel per pixel, colours wrong). Clear colour packing,
 * texture sampling as float and as half (CoreAnimation's shaders work in
 * half), render target reload (preload), framebuffer fetch (LD_TILE and
 * its conversion), the private display formats 550/554 and A8 glyph
 * textures.
 */
/* |half - want| small (self-test of RGBA16F targets) */
static bool s8_half_close(uint16_t h, float want)
{
	int e = (h >> 10) & 0x1f, m = h & 0x3ff;
	float v = e == 0 ? m / 16777216.0f : (1.0f + m / 1024.0f) * (float)(1u << e) / 32768.0f;
	if (h & 0x8000)
		v = -v;
	return v > want - 0.004f && v < want + 0.004f;
}

#ifndef S8_TEST
/*
 * Full-screen load passes that draw one 1320x16 quad, reloading every tile
 * (ALWAYS) and only those with primitives (INTERSECT): time of each, and
 * whether INTERSECT keeps the rest of a touched tile and the untouched
 * tiles. It is used for iOS only if every pixel is right. Also the cost of
 * reading GPU memory from the CPU, 64 KiB as the old uniform copies did.
 */
static void s8_preload_bench(s8_mem *rt, s8_mem *vb, s8_mem *ib, struct s8d_pipeline *pl, const struct s8d_texture *white)
{
	enum { W = 1440, H = 2960, Q = 60, Y0 = 8 + 24 * Q, N = 4 };
	static const float one[4] = { 1, 1, 1, 1 };
	static const uint32_t fill = 0xff336699u;
	struct s8d_sampler smp = { .normalized = 1 };
	struct s8d_texture tgt = { rt->gpu, W, H, W * 4, 80 };
	uint64_t best[2] = { ~0ull, ~0ull };
	unsigned bad[2] = { 0, 0 };
	const double zero[4] = { 0, 0, 0, 0 };
	for (unsigned m = 0; m < 2; m++) {
		s8g.intersect = m == 1;
		for (unsigned it = 0; it < N; it++) {
			uint32_t *px = rt->cpu;
			for (unsigned k = 0; k < W * H; k++)
				px[k] = fill;
			struct s8d_cmdbuf *cb = calloc(1, sizeof(*cb));
			if (cb == NULL)
				break;
			cb->current = -1;
			int pass = s8d_pass_begin(cb, &tgt, 1, zero);
			s8d_set_viewport(cb, 0, 0, W, H, 0, 1);
			s8d_set_pipeline(cb, pl);
			s8d_set_buffer(cb, S8D_STAGE_VERTEX, 1, vb->gpu + Q * 64, (uint8_t *)vb->cpu + Q * 64, 64);
			s8d_set_bytes(cb, S8D_STAGE_VERTEX, 0, one, sizeof(one));
			s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, one, sizeof(one));
			s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, white);
			s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
			s8d_draw(cb, 3, 0, 6, 1, 2, ib->gpu, ib->cpu);
			s8d_pass_end(cb);
			uint64_t f0 = s8_perf.frag_ns;
			bool ok = pass >= 0 && s8d_pass_execute(cb, pass, -1) == 0;
			uint64_t ns = s8_perf.frag_ns - f0;
			s8d_cmdbuf_free(cb);
			if (ok)
				best[m] = MIN2(best[m], ns);
			else
				bad[m] += 1000;
			/* every 7th pixel of every 5th row, copied out in rows */
			static uint32_t row[W];
			for (unsigned y = 0; y < H; y += 5) {
				memcpy(row, px + y * W, sizeof(row));
				for (unsigned x = 0; x < W; x += 7) {
					if ((x >= 58 && x <= 62) || (x >= 1378 && x <= 1382))
						continue;       /* the quad's edges */
					bool in = y >= Y0 && y < Y0 + 16 && x >= 60 && x < 1380;
					bad[m] += row[x] != (in ? 0xffffffffu : fill);
				}
			}
		}
	}
	s8g.intersect = bad[1] == 0 && bad[0] == 0 && !s8_bootarg("s8isect=0");
	s8_log("MTL preload bench: always %llu us (%u bad), intersect %llu us (%u bad) -> intersect %s",
	    (unsigned long long)(best[0] / 1000), bad[0], (unsigned long long)(best[1] / 1000), bad[1],
	    s8g.intersect ? "on" : "off");
	static uint8_t cached[65536];
	uint32_t sum = 0;
	uint64_t t0 = s8_now_ns();
	for (unsigned k = 0; k < 8; k++) {
		memcpy(cached, (uint8_t *)rt->cpu + k * 65536, sizeof(cached));
		__asm__ volatile("" :: "r"(cached) : "memory");
		sum += cached[k * 977];
	}
	s8_log("MTL uncached read: 64 KiB in %llu us (%x)", (unsigned long long)((s8_now_ns() - t0) / 8000), sum);
}
#endif

#ifndef S8_TEST
/*
 * Derivatives (fwidth: the edge of CoreAnimation's rounded corners). Boot
 * mem60 drew them as if the neighbouring pixel always read 0. "@test_ddx"
 * writes |du/dx| * 32 and |dv/dy| * 32, 0.5 on this 64x64 quad: 80 or 7f.
 * Takes the first kind that is right on all pixels; boot-arg s8deriv=N
 * forces one.
 */
static void s8_deriv_test(s8_mem *rt, s8_mem *vb)
{
	enum { W = 64, H = 64 };
	static const float one[4] = { 1, 1, 1, 1 };
	static const char *const name[3] = { "@test_ddx", "@test_ddx#1", "@test_ddx#2" };
	static const unsigned order[3] = { 0, 2, 1 };
	const double zero[4] = { 0, 0, 0, 0 };
	unsigned bad[3] = { ~0u, ~0u, ~0u };
	uint32_t seen[3] = { 0, 0, 0 };
	s8g.deriv = 0;
	for (unsigned k = 0; k < 3; k++) {
		struct s8d_pipeline_desc d;
		memset(&d, 0, sizeof(d));
		d.vs_name = "@test_vs";
		d.fs_name = name[k];
		d.vs_constants = d.fs_constants = "";
		d.color_format = 80;
		d.write_mask = 0xf;
		d.attribs[0] = (struct s8d_vertex_attrib){ 29, 0, 0 };
		d.attribs[1] = (struct s8d_vertex_attrib){ 29, 8, 0 };
		d.layouts[0] = (struct s8d_vertex_layout){ 16, 1, 1 };
		struct s8d_pipeline *pl = s8d_pipeline_new(&d, 9020 + k);
		struct s8d_cmdbuf *cb = pl ? calloc(1, sizeof(*cb)) : NULL;
		if (cb == NULL)
			continue;
		cb->current = -1;
		struct s8d_texture target = { rt->gpu, W, H, W * 4, 80 };
		int pass = s8d_pass_begin(cb, &target, 2, zero);
		s8d_set_pipeline(cb, pl);
		s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vb->gpu, vb->cpu, 64);
		s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, one, sizeof(one));
		s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, one, sizeof(one));
		s8d_set_viewport(cb, 0, 0, W, H, 0, 1);
		s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
		s8d_pass_end(cb);
		int r = pass >= 0 ? s8d_pass_execute(cb, pass, -1) : -1;
		s8d_cmdbuf_free(cb);
		s8d_pipeline_free(pl);
		static uint32_t px[W * H];
		memcpy(px, rt->cpu, sizeof(px));
		seen[k] = px[20 * W + 40];
		bad[k] = 0;
		for (unsigned i = 0; i < W * H; i++) {
			int red = (px[i] >> 16) & 0xff, green = (px[i] >> 8) & 0xff;
			bad[k] += r != 0 || red < 0x7c || red > 0x84 || green < 0x7c || green > 0x84;
		}
	}
	unsigned pick = 2;              /* never worked: the one without lane exchange */
	for (unsigned k = 0; k < 3; k++)
		if (bad[order[k]] == 0) {
			pick = order[k];
			break;
		}
	for (unsigned k = 0; k < 3; k++) {
		char arg[16];
		snprintf(arg, sizeof(arg), "s8deriv=%u", k);
		if (s8_bootarg(arg))
			pick = k;
	}
	s8g.deriv = pick;
	s8_log("MTL selftest derivatives: bad %u/%u/%u of 4096, %08x %08x %08x (ff808040) -> kind %u", bad[0], bad[1],
	    bad[2], seen[0], seen[1], seen[2], pick);
}
#endif

static void s8d_selftest(void)
{
#ifndef S8_TEST
	if (s8d_init() != 0)
		return;
	enum { W = 64, H = 64 };
	s8_mem rt, tex, a8, vb;
	memset(&rt, 0, sizeof(rt));
	memset(&tex, 0, sizeof(tex));
	memset(&a8, 0, sizeof(a8));
	memset(&vb, 0, sizeof(vb));
	if (s8_mem_alloc(&rt, W * H * 4, 256) != 0 || s8_mem_alloc(&tex, 16 * 16 * 4, 256) != 0 ||
	    s8_mem_alloc(&a8, 64 * 16, 256) != 0 || s8_mem_alloc(&vb, 64, 64) != 0) {
		s8_log("MTL selftest: no memory");
		goto out;
	}
	for (unsigned i = 0; i < 16 * 16; i++)
		((volatile uint32_t *)tex.cpu)[i] = 0xc0804010;      /* B 0x10 G 0x40 R 0x80 A 0xc0 */
	memset(a8.cpu, 0x80, 64 * 16);
	static const float quad[16] = { -1, -1, 0, 1, 1, -1, 1, 1, -1, 1, 0, 0, 1, 1, 1, 0 };
	memcpy(vb.cpu, quad, sizeof(quad));
	static const char *const fs[3] = { "@test_fs", "@test_fs16", "@test_fbf" };
	struct s8d_pipeline *pl[3];
	for (unsigned i = 0; i < 3; i++) {
		struct s8d_pipeline_desc d;
		memset(&d, 0, sizeof(d));
		d.vs_name = "@test_vs";
		d.fs_name = fs[i];
		d.vs_constants = d.fs_constants = "";
		d.color_format = 80;
		d.write_mask = 0xf;
		d.attribs[0] = (struct s8d_vertex_attrib){ 29, 0, 0 };
		d.attribs[1] = (struct s8d_vertex_attrib){ 29, 8, 0 };
		d.layouts[0] = (struct s8d_vertex_layout){ 16, 1, 1 };
		pl[i] = s8d_pipeline_new(&d, 9000 + i);
	}
	static const struct {
		const char *name;
		int pipe;
		unsigned load;
		double clear[4];
		uint32_t texfmt, rtfmt, prefill, expect;
	} t[] = {
		{ "clear", -1, 2, { 0.25, 0.5, 0.75, 1 }, 0, 80, 0, 0xff4080bf },
		{ "texture f32", 0, 2, { 0, 0, 0, 0 }, 80, 80, 0, 0xc0804010 },
		{ "texture f16", 1, 2, { 0, 0, 0, 0 }, 80, 80, 0, 0xc0804010 },
		{ "preload", -1, 1, { 0, 0, 0, 0 }, 0, 80, 0x11223344, 0x11223344 },
		{ "fb fetch clear", 2, 2, { 0.25, 0.5, 0.75, 1 }, 0, 80, 0, 0xff4080bf },
		{ "fb fetch preload", 2, 1, { 0, 0, 0, 0 }, 0, 80, 0x11223344, 0x11223344 },
		{ "texture 550 to 554", 1, 2, { 0, 0, 0, 0 }, 550, 554, 0, 0xc0804010 },
		{ "A8 texture", 1, 2, { 0, 0, 0, 0 }, 1, 80, 0, 0x80000000 },
	};
	unsigned good = 0;
	for (unsigned i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
		volatile uint32_t *px = rt.cpu;
		for (unsigned k = 0; k < W * H; k++)
			px[k] = t[i].prefill;
		if (t[i].pipe >= 0 && pl[t[i].pipe] == NULL) {
			s8_log("MTL selftest %s: no pipeline", t[i].name);
			continue;
		}
		struct s8d_texture target = { rt.gpu, W, H, W * 4, t[i].rtfmt };
		struct s8d_texture src = t[i].texfmt == 1 ? (struct s8d_texture){ a8.gpu, 16, 16, 64, 1 } :
		    (struct s8d_texture){ tex.gpu, 16, 16, 64, t[i].texfmt ? t[i].texfmt : 80 };
		struct s8d_sampler smp = { .normalized = 1 };
		static const float one[4] = { 1, 1, 1, 1 };
		struct s8d_cmdbuf *cb = calloc(1, sizeof(*cb));
		if (cb == NULL)
			break;
		cb->current = -1;
		int pass = s8d_pass_begin(cb, &target, t[i].load, t[i].clear);
		if (t[i].pipe >= 0) {
			s8d_set_pipeline(cb, pl[t[i].pipe]);
			s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vb.gpu, vb.cpu, 64);
			s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, one, sizeof(one));
			s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, one, sizeof(one));
			s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &src);
			s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
			s8d_set_viewport(cb, 0, 0, W, H, 0, 1);
			s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
		}
		s8d_pass_end(cb);
		int r = pass >= 0 ? s8d_pass_execute(cb, pass, -1) : -1;
		s8d_cmdbuf_free(cb);
		uint32_t c = px[(H / 2) * W + W / 2], e = px[3 * W + 3];
		bool ok = r == 0 && c == t[i].expect && e == t[i].expect;
		good += ok;
		s8_log("MTL selftest %s: %s run %d, %08x %08x, expected %08x", t[i].name, ok ? "OK" : "BAD", r, c, e,
		    t[i].expect);
	}
	s8_log("MTL selftest: %u of %u OK", good, (unsigned)(sizeof(t) / sizeof(t[0])));
	s8_deriv_test(&rt, &vb);
	for (unsigned i = 0; i < 3; i++)
		s8d_pipeline_free(pl[i]);

	struct s8d_pipeline_desc d;
	memset(&d, 0, sizeof(d));
	d.vs_name = "@test_vs";
	d.vs_constants = d.fs_constants = "";
	d.write_mask = 0xf;
	d.attribs[0] = (struct s8d_vertex_attrib){ 29, 0, 0 };
	d.attribs[1] = (struct s8d_vertex_attrib){ 29, 8, 0 };
	d.layouts[0] = (struct s8d_vertex_layout){ 16, 1, 1 };
	static const float quarter[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
	static const float one[4] = { 1, 1, 1, 1 };

	/* Image stores (write_texture_2d: RenderBox's resolve shaders draw the
	 * lock screen poster with them): @test_imgw writes 0.25/0.5/0.75/1 into
	 * image 1 at every pixel. */
	{
		s8_mem img;
		memset(&img, 0, sizeof(img));
		d.fs_name = "@test_imgw";
		d.color_format = 80;
		struct s8d_pipeline *pw = s8_mem_alloc(&img, W * H * 4, 256) == 0 ? s8d_pipeline_new(&d, 9011) : NULL;
		struct s8d_cmdbuf *cb = pw ? calloc(1, sizeof(*cb)) : NULL;
		if (cb != NULL) {
			cb->current = -1;
			memset(img.cpu, 0, W * H * 4);
			struct s8d_texture target = { rt.gpu, W, H, W * 4, 80 };
			struct s8d_texture image = { img.gpu, W, H, W * 4, 80 };
			double clear[4] = { 0, 0, 0, 0 };
			int pass = s8d_pass_begin(cb, &target, 2, clear);
			s8d_set_pipeline(cb, pw);
			s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vb.gpu, vb.cpu, 64);
			s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, one, sizeof(one));
			s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, quarter, sizeof(quarter));
			s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 1, &image);
			s8d_set_viewport(cb, 0, 0, W, H, 0, 1);
			s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
			s8d_pass_end(cb);
			int r = pass >= 0 ? s8d_pass_execute(cb, pass, -1) : -1;
			s8d_cmdbuf_free(cb);
			volatile uint32_t *ip = img.cpu;
			uint32_t c = ip[(H / 2) * W + W / 2], e = ip[3 * W + 3];
			bool ok = r == 0 && c == 0xff4080bf && e == 0xff4080bf;
			s8_log("MTL selftest image store: %s run %d, %08x %08x, expected ff4080bf", ok ? "OK" : "BAD", r, c, e);
		} else {
			s8_log("MTL selftest image store: no pipeline");
		}
		s8d_pipeline_free(pw);
		s8_mem_free(&img);
	}

	/* RGBA16F (RAW) render targets: a clear and a half-float draw. Only
	 * when both come out right does the driver render to such targets
	 * (CoreAnimation's blurs and materials; skipped before). */
	{
		s8_mem rt16;
		memset(&rt16, 0, sizeof(rt16));
		d.fs_name = "@test_fs16";
		d.color_format = 115;
		/* Only with boot-arg s8rawrt=1: in boot img1 backboardd died of
		 * SIGILL (a Mesa unreachable/assert on the RAW path) right after
		 * the image store test, in a loop, and iOS never drew. */
		char args[1024] = "";
		size_t alen = sizeof(args) - 1;
		bool try_raw = sysctlbyname("kern.bootargs", args, &alen, NULL, 0) == 0 && strstr(args, "s8rawrt=1") != NULL;
		bool raw_ok = try_raw && s8_mem_alloc(&rt16, W * H * 8, 256) == 0;
		struct s8d_pipeline *p16 = raw_ok ? s8d_pipeline_new(&d, 9010) : NULL;
		raw_ok = raw_ok && p16 != NULL;
		s8g.selftesting = true;
		for (unsigned k = 0; k < 2 && raw_ok; k++) {
			static const float want[2][4] = {
				{ 0.25f, 0.5f, 0.75f, 1.0f },
				{ 128 / 255.0f, 64 / 255.0f, 16 / 255.0f, 192 / 255.0f },
			};
			memset(rt16.cpu, 0xff, W * H * 8);
			struct s8d_texture target = { rt16.gpu, W, H, W * 8, 115 };
			struct s8d_texture src = { tex.gpu, 16, 16, 64, 80 };
			struct s8d_sampler smp = { .normalized = 1 };
			double clear[4] = { 0.25, 0.5, 0.75, 1 };
			struct s8d_cmdbuf *cb = calloc(1, sizeof(*cb));
			if (cb == NULL) {
				raw_ok = false;
				break;
			}
			cb->current = -1;
			int pass = s8d_pass_begin(cb, &target, 2, clear);
			if (k == 1) {
				s8d_set_pipeline(cb, p16);
				s8d_set_buffer(cb, S8D_STAGE_VERTEX, 0, vb.gpu, vb.cpu, 64);
				s8d_set_bytes(cb, S8D_STAGE_VERTEX, 1, one, sizeof(one));
				s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, one, sizeof(one));
				s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &src);
				s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
				s8d_set_viewport(cb, 0, 0, W, H, 0, 1);
				s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
			}
			s8d_pass_end(cb);
			int r = pass >= 0 ? s8d_pass_execute(cb, pass, -1) : -1;
			s8d_cmdbuf_free(cb);
			volatile uint16_t *h = rt16.cpu;
			bool ok = r == 0;
			for (unsigned at = 0; at < 2; at++) {
				unsigned px = at ? 3 * W + 3 : (H / 2) * W + W / 2;
				for (unsigned c = 0; c < 4; c++)
					ok = ok && s8_half_close(h[px * 4 + c], want[k][c]);
			}
			unsigned px = (H / 2) * W + W / 2;
			s8_log("MTL selftest RGBA16F %s: %s run %d, %04x %04x %04x %04x", k ? "draw f16" : "clear",
			    ok ? "OK" : "BAD", r, h[px * 4], h[px * 4 + 1], h[px * 4 + 2], h[px * 4 + 3]);
			raw_ok = raw_ok && ok;
		}
		s8g.selftesting = false;
		s8g.raw_rt_ok = raw_ok;
		s8_log("MTL selftest: RGBA16F render targets %s", raw_ok ? "on" : "off (skipped)");
		s8d_pipeline_free(p16);
		s8_mem_free(&rt16);
	}

	/*
	 * Stress test with fixed input (boot dsb: Settings' white cells are
	 * lost at random, whole or by triangle, with right geometry and state;
	 * ten boots of guesses did not find why). A Settings-like frame:
	 * 1440x2960, a cleared grey pass then full-screen passes that load it
	 * (preload) with 20 white opaque indexed quads each, the vertex buffer
	 * bound at a new offset per draw, and a small 96x96 pass in between.
	 * Every triangle's centroid is checked afterwards, the frame repeated:
	 * with identical input any loss, or a count that varies between runs,
	 * is the GPU/timing, not CoreAnimation. Variants: 0 as described, 1
	 * without the small passes, 2 everything in one cleared pass (no
	 * preload).
	 */
	{
		enum { SW = 1440, SH = 2960, NQ = 120, PASSES = 6, ITER = 3 };
		s8_mem srt, ssmall, swhite, svb, sib;
		memset(&srt, 0, sizeof(srt));
		memset(&ssmall, 0, sizeof(ssmall));
		memset(&swhite, 0, sizeof(swhite));
		memset(&svb, 0, sizeof(svb));
		memset(&sib, 0, sizeof(sib));
		d.fs_name = "@test_fs";
		d.color_format = 80;
		struct s8d_pipeline *ps = NULL;
		if (s8_mem_alloc(&srt, SW * SH * 4, 4096) == 0 && s8_mem_alloc(&ssmall, 96 * 96 * 4, 256) == 0 &&
		    s8_mem_alloc(&swhite, 16 * 16 * 4, 256) == 0 && s8_mem_alloc(&svb, NQ * 64, 256) == 0 &&
		    s8_mem_alloc(&sib, 64, 64) == 0)
		{
			/* vertex data in buffer 1: @test_vs scales the position by
			 * constant buffer 0's first float (boot stress2: with the
			 * vertices in buffer 0 that was -0.917, every quad was drawn
			 * mirrored and shrunk, and the losses were the test's own) */
			struct s8d_pipeline_desc ds = d;
			ds.attribs[0] = (struct s8d_vertex_attrib){ 29, 0, 1 };
			ds.attribs[1] = (struct s8d_vertex_attrib){ 29, 8, 1 };
			ds.layouts[0] = (struct s8d_vertex_layout){ 0, 0, 0 };
			ds.layouts[1] = (struct s8d_vertex_layout){ 16, 1, 1 };
			ps = s8d_pipeline_new(&ds, 9020);
		}
		if (ps != NULL) {
			for (unsigned k = 0; k < 16 * 16; k++)
				((volatile uint32_t *)swhite.cpu)[k] = 0xffffffffu;
			static const uint16_t idx[6] = { 0, 1, 2, 2, 3, 0 };
			memcpy(sib.cpu, idx, sizeof(idx));
			/* quad q: 1320x16 at x 60, y 8 + 24 q (window), TL TR BR BL in NDC */
			for (unsigned q = 0; q < NQ; q++) {
				float x0 = 60, x1 = 1380, y0 = 8 + 24.0f * q, y1 = y0 + 16;
				float nx0 = x0 / SW * 2 - 1, nx1 = x1 / SW * 2 - 1, ny0 = 1 - y0 / SH * 2, ny1 = 1 - y1 / SH * 2;
				float v[16] = { nx0, ny0, 0, 0, nx1, ny0, 1, 0, nx1, ny1, 1, 1, nx0, ny1, 0, 1 };
				memcpy((uint8_t *)svb.cpu + q * 64, v, sizeof(v));
			}
			struct s8d_texture white = { swhite.gpu, 16, 16, 64, 80 };
			struct s8d_sampler smp = { .normalized = 1 };
			double grey[4] = { 0.95, 0.95, 0.97, 1 };
			/*
			 * Boot stress3 reviewed offline: strips never lost anything;
			 * indexed passes lost nearly everything only in the first run
			 * of variants 0 and 2, the runs that needed new arena chunks
			 * (fresh GPU memory), and none in later identical runs. Its
			 * 1440x1440 variant drew the 2960-high quads squeezed to half
			 * height, so its losses were the test's own. Now: scenarios on
			 * fresh memory (the arena pool returned to the kernel first) and
			 * on reused memory, strips on fresh memory, and a 1440x1440
			 * target with its own vertices; each candidate workaround (s8w)
			 * runs them all twice, and the one losing nothing (or least)
			 * stays on for iOS. Failing baseline runs print their picture.
			 */
			{
				enum { NQ2 = 58, SH2 = 1440 };
				s8_mem svb2;
				memset(&svb2, 0, sizeof(svb2));
				bool have2 = s8_mem_alloc(&svb2, NQ2 * 64, 256) == 0;
				for (unsigned q = 0; have2 && q < NQ2; q++) {
					float x0 = 60, x1 = 1380, y0 = 8 + 24.0f * q, y1 = y0 + 16;
					float nx0 = x0 / SW * 2 - 1, nx1 = x1 / SW * 2 - 1, ny0 = 1 - y0 / SH2 * 2, ny1 = 1 - y1 / SH2 * 2;
					float v[16] = { nx0, ny0, 0, 0, nx1, ny0, 1, 0, nx1, ny1, 1, 1, nx0, ny1, 0, 1 };
					memcpy((uint8_t *)svb2.cpu + q * 64, v, sizeof(v));
				}
				enum { NK = 8, NS = 4 };
				static const char *const cname[NK] = { "none", "touch", "heapclr", "hmask1", "barrier", "idxcopy",
					"ips1", "nopf" };
				static const char *const sname[NS] = { "fresh", "reuse", "fresh-strips", "1440" };
				unsigned score[NK], lost[NK][NS];
				bool pic[NS] = { false, false, false, false };
				bool saved_copy = s8g.idx_copy;
				/* SH 3 page tables (kernel): only the baseline runs, as the
				 * check that fresh memory no longer loses geometry */
				const unsigned nk = 1;
				for (unsigned k = 0; k < nk; k++) {
					memset(&s8w, 0, sizeof(s8w));
					s8g.idx_copy = saved_copy;
					switch (k) {
					case 1: s8w.touch = true; break;
					case 2: s8w.heapclr = true; break;
					case 3: s8w.hmask1 = true; break;
					case 4: s8w.barrier = true; break;
					case 5: s8g.idx_copy = true; break;
					case 6: s8w.ips1 = true; break;
					case 7: s8w.nopf = true; break;
					}
					score[k] = 0;
					for (unsigned sc = 0; sc < NS; sc++) {
						lost[k][sc] = 0;
						if (sc == 3 && !have2)
							continue;
						for (unsigned it = 0; it < 2; it++) {
							if (sc == 0 || sc == 2)
								s8_pool_drain();
							bool strips = sc == 2;
							unsigned th = sc == 3 ? SH2 : SH, nqv = sc == 3 ? NQ2 : NQ;
							s8_mem *vbm = sc == 3 ? &svb2 : &svb;
							memset(srt.cpu, 0, SW * SH * 4);
							struct s8d_texture tgt = { srt.gpu, SW, th, SW * 4, 80 };
							struct s8d_cmdbuf *cb = calloc(1, sizeof(*cb));
							if (cb == NULL)
								break;
							cb->current = -1;
							int pass = s8d_pass_begin(cb, &tgt, 2, grey);
							s8d_set_viewport(cb, 0, 0, SW, th, 0, 1);
							for (unsigned q = 0; q < nqv; q++) {
								s8d_set_pipeline(cb, ps);
								s8d_set_buffer(cb, S8D_STAGE_VERTEX, 1, vbm->gpu + q * 64, (uint8_t *)vbm->cpu + q * 64,
								    64);
								s8d_set_bytes(cb, S8D_STAGE_VERTEX, 0, one, sizeof(one));
								s8d_set_bytes(cb, S8D_STAGE_FRAGMENT, 0, one, sizeof(one));
								s8d_set_texture(cb, S8D_STAGE_FRAGMENT, 0, &white);
								s8d_set_sampler(cb, S8D_STAGE_FRAGMENT, 0, &smp);
								if (strips)
									s8d_draw(cb, 4, 0, 4, 1, 0, 0, NULL);
								else
									s8d_draw(cb, 3, 0, 6, 1, 2, sib.gpu, sib.cpu);
							}
							s8d_pass_end(cb);
							int fail = pass < 0 || s8d_pass_execute(cb, pass, -1) != 0;
							s8d_cmdbuf_free(cb);
							volatile uint32_t *px = srt.cpu;
							unsigned missing = 0, bad = 0;
							for (unsigned qq = 0; qq < nqv; qq++) {
								unsigned y0 = 8 + 24 * qq;
								uint32_t ur = px[(y0 + 5) * SW + 940], ll = px[(y0 + 11) * SW + 500];
								uint32_t gap = px[(y0 + 20) * SW + 720] & 0xffffff;
								missing += (ur != 0xffffffffu) + (ll != 0xffffffffu);
								bad += gap != 0xf2f2f7 && gap != 0xf7f2f2;
							}
							lost[k][sc] += missing + bad + (fail ? 1000 : 0);
							if (missing || bad || fail) {
								s8_log("MTL stress %s/%s run %u: %u of %u triangles missing, %u bad gaps%s", cname[k],
								    sname[sc], it, missing, 2 * nqv, bad, fail ? ", pass failed" : "");
								if (k == 0 && !pic[sc]) {
									pic[sc] = true;
									for (unsigned yy = 4; yy < MIN2(th, 1440u); yy += 8) {
										char row[50];
										unsigned n = 0;
										for (unsigned xx = 16; xx < SW && n < 46; xx += 32) {
											uint32_t v = px[yy * SW + xx];
											row[n++] = v == 0xffffffffu ? 0x57 : v == 0 ? 0x30 :
											    (v & 0xffffff) == 0xf2f2f7 || (v & 0xffffff) == 0xf7f2f2 ? 0x2e : 0x3f;
										}
										row[n] = 0;
										s8_log("MTL sp %u %4u: %s", sc, yy, row);
									}
								}
							}
						}
						score[k] += lost[k][sc];
					}
					s8_log("MTL stress %s: lost fresh %u, reuse %u, fresh strips %u, 1440 %u", cname[k], lost[k][0],
					    lost[k][1], lost[k][2], lost[k][3]);
				}
				unsigned best = 0;
				for (unsigned k = 1; k < nk; k++)
					if (score[k] < score[best])
						best = k;
				memset(&s8w, 0, sizeof(s8w));
				s8g.idx_copy = saved_copy;
				switch (best) {
				case 1: s8w.touch = true; break;
				case 2: s8w.heapclr = true; break;
				case 3: s8w.hmask1 = true; break;
				case 4: s8w.barrier = true; break;
				case 5: s8g.idx_copy = true; break;
				case 6: s8w.ips1 = true; break;
				case 7: s8w.nopf = true; break;
				}
				s8_preload_bench(&srt, &svb, &sib, ps, &white);
				s8_log("MTL stress: workaround %s for iOS (it lost %u, none lost %u)", cname[best], score[best], score[0]);
				s8_mem_free(&svb2);
			}
		} else {
			s8_log("MTL stress: no memory or pipeline");
		}
		s8d_pipeline_free(ps);
		s8_mem_free(&srt);
		s8_mem_free(&ssmall);
		s8_mem_free(&swhite);
		s8_mem_free(&svb);
		s8_mem_free(&sib);
	}
out:
	s8_mem_free(&rt);
	s8_mem_free(&tex);
	s8_mem_free(&a8);
	s8_mem_free(&vb);
#endif
}
