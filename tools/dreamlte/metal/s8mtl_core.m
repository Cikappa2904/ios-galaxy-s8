/*
 * S8MaliMetal: logging, the /dev/s8mali device, GPU memory and small
 * helpers shared by the Metal objects (s8mtl.h).
 */
#import "s8mtl.h"
#include <stdarg.h>

int open(const char *, int, ...);
int ioctl(int, unsigned long, ...);
/* pthread.h is not on this include path: Darwin arm64 pthread_mutex_t
 * (signature + 56 bytes) and PTHREAD_MUTEX_INITIALIZER. */
struct s8_mutex { long sig; char opaque[56]; };
int pthread_mutex_lock(struct s8_mutex *);
int pthread_mutex_unlock(struct s8_mutex *);
int vsnprintf(char *, size_t, const char *, va_list);
void *memset(void *, int, size_t);
uint64_t mach_absolute_time(void);
#define O_RDWR 2

static int s8_dev = -1;
static unsigned s8_forwarded;

int s8_fd(void)
{
	if (s8_dev < 0)
		s8_dev = open("/dev/s8mali", O_RDWR);
	return s8_dev;
}

void s8_log(const char *fmt, ...)
{
	if (s8_fd() < 0)
		return;
	struct s8mali_log l;
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(l.text, sizeof(l.text), fmt, ap);
	va_end(ap);
	ioctl(s8_dev, S8MALI_LOG, &l);
}

/* mach_absolute_time counts the S8's 26 MHz architected timer. */
uint64_t s8_now_ns(void)
{
	return mach_absolute_time() * 1000 / 26;
}

struct s8_perf s8_perf;

const char *getprogname(void);

void s8_perf_tick(void)
{
	static uint64_t since;
	uint64_t now = s8_now_ns();
	if (since == 0)
		since = now;
	if (now - since < 10000000000ULL)
		return;
	struct s8_perf p = s8_perf;
	memset(&s8_perf, 0, sizeof(s8_perf));
	/* two lines: the log keeps 119 characters of each */
	s8_log("MTL perf %s %llus: %u cb, exec %llu ms, %u pass (%u full %u preload), vt %llu frag %llu ms",
	    getprogname(), (unsigned long long)((now - since) / 1000000000), p.cbs, (unsigned long long)(p.exec_ns / 1000000),
	    p.passes, p.full, p.preload, (unsigned long long)(p.vt_ns / 1000000), (unsigned long long)(p.frag_ns / 1000000));
	s8_log("MTL perf %s maps %u (%u flushed) %llu ms, copies %llu KiB", getprogname(), p.maps, p.flushes,
	    (unsigned long long)(p.map_ns / 1000000), (unsigned long long)(p.copy_bytes >> 10));
	s8_log("MTL perf %s late %u %llu KiB %llu ms, shadow %llu KiB %llu ms, blits %u %llu ms", getprogname(), p.late,
	    (unsigned long long)(p.late_bytes >> 10), (unsigned long long)(p.late_ns / 1000000),
	    (unsigned long long)(p.shadow_bytes >> 10), (unsigned long long)(p.shadow_ns / 1000000), p.blits,
	    (unsigned long long)(p.blit_ns / 1000000));
	s8_log("MTL perf %s shadow checks %llu KiB", getprogname(), (unsigned long long)(p.check_bytes >> 10));
	s8_log("MTL perf %s encode %u draws %llu ms, %u copies %llu KiB (was %llu)", getprogname(), p.draws,
	    (unsigned long long)(p.draw_ns / 1000000), p.enc, (unsigned long long)(p.enc_bytes >> 10),
	    (unsigned long long)(p.enc_full_bytes >> 10));
	s8_log("MTL perf %s open %llu ms, gaps %u %llu ms, queue full %llu ms", getprogname(),
	    (unsigned long long)(p.open_ns / 1000000), p.gaps, (unsigned long long)(p.gap_ns / 1000000),
	    (unsigned long long)(p.slot_ns / 1000000));
	s8_log("MTL perf %s pairs %u, %llu ms of overlap", getprogname(), p.pairs,
	    (unsigned long long)(p.over_us / 1000));
	since = now;
}

int sysctlbyname(const char *, void *, size_t *, void *, size_t);
char *strstr(const char *, const char *);

int s8_bootarg(const char *arg)
{
	static char args[1024];
	static int state;
	if (__atomic_load_n(&state, __ATOMIC_ACQUIRE) == 0) {
		char a[1024] = "";
		size_t len = sizeof(a) - 1;
		if (sysctlbyname("kern.bootargs", a, &len, (void *)0, 0) != 0)
			a[0] = 0;
		for (unsigned i = 0; i < sizeof(args) - 1; i++)
			args[i] = a[i];         /* same bytes from every thread */
		__atomic_store_n(&state, 1, __ATOMIC_RELEASE);
	}
	return strstr(args, arg) != (void *)0;
}

int s8_diag_enabled(void)
{
	static int on = -1;
	if (on < 0)
		on = s8_bootarg("s8diag=1");
	return on;
}

/* ---- stand-in for messages not implemented yet ---- */

static id s8_nil_imp(id self, SEL sel, ...)
{
	(void)self;
	(void)sel;
	return (id)0;
}

@interface S8MaliUnimplemented : NSObject
@end

@implementation S8MaliUnimplemented
+ (BOOL)resolveInstanceMethod:(SEL)sel
{
	class_addMethod(self, sel, (IMP)s8_nil_imp, "@@:");
	return YES;
}
@end

static S8MaliUnimplemented *s8_unimplemented;

id s8_forward(id self, SEL sel)
{
	if (s8_forwarded++ < 400)
		s8_log("MTL -[%s %s] unimplemented", class_getName(object_getClass(self)), sel_getName(sel));
	if (s8_unimplemented == nil)
		s8_unimplemented = [[S8MaliUnimplemented alloc] init];
	return s8_unimplemented;
}

/* ---- GPU memory ---- */

/* Blocks up to 64 KiB come from 4 MiB slabs in power-of-two size classes
 * (256 B .. 64 KiB) with per-class free lists; larger ones are their own
 * /dev/s8mali allocation. */
#define S8_SLAB         (4u << 20)
#define S8_CLASSES      9               /* 256 << 0 .. 256 << 8 = 64 KiB */
struct s8_free { struct s8_free *next; uint64_t gpu; };
static struct s8_free *s8_freelist[S8_CLASSES];
static uint8_t *s8_slab_cpu;
static uint64_t s8_slab_gpu, s8_slab_used = S8_SLAB;
static uint64_t s8_bytes_live;
/* Metal buffers are created and freed on any thread: the slab, its free
 * lists and the region table are shared. */
static struct s8_mutex s8_mem_lock = { 0x32AAABA7, { 0 } };

/* Every /dev/s8mali allocation alive, for s8_mem_regions (the dump of a
 * failed job chain, s8mtl_draw.c). */
#define S8_REGIONS 512
static struct { uint64_t gpu, size; void *cpu; } s8_region[S8_REGIONS];

static int s8_raw_alloc(uint64_t size, uint64_t *gpu, void **cpu)
{
	struct s8mali_alloc a = { .size = size };
	if (s8_fd() < 0 || ioctl(s8_dev, S8MALI_ALLOC, &a) != 0)
		return -1;
	*gpu = a.gpu_va;
	*cpu = (void *)(uintptr_t)a.user_va;
	for (unsigned i = 0; i < S8_REGIONS; i++) {
		if (s8_region[i].size == 0) {
			s8_region[i].gpu = a.gpu_va;
			s8_region[i].size = a.size;
			s8_region[i].cpu = *cpu;
			break;
		}
	}
	return 0;
}

unsigned s8_mem_regions(uint64_t *gpu, void **cpu, uint64_t *size, unsigned max)
{
	unsigned n = 0;
	pthread_mutex_lock(&s8_mem_lock);
	for (unsigned i = 0; i < S8_REGIONS && n < max; i++) {
		if (s8_region[i].size == 0)
			continue;
		gpu[n] = s8_region[i].gpu;
		cpu[n] = s8_region[i].cpu;
		size[n] = s8_region[i].size;
		n++;
	}
	pthread_mutex_unlock(&s8_mem_lock);
	return n;
}

static int s8_mem_alloc_locked(s8_mem *m, uint64_t size, uint64_t align)
{
	memset(m, 0, sizeof(*m));
	if (size == 0)
		size = 1;
	if (size > (64u << 10) || align > 256) {
		uint64_t len = (size + 0xffff) & ~0xffffULL;
		if (s8_raw_alloc(len, &m->gpu, &m->cpu) != 0) {
			s8_log("MTL GPU memory: %llu KiB allocation failed (%llu KiB live)",
			    (unsigned long long)(len >> 10), (unsigned long long)(s8_bytes_live >> 10));
			return -1;
		}
		m->size = len;
		m->big = 1;
		s8_bytes_live += len;
		return 0;
	}
	unsigned c = 0;
	while ((256u << c) < size)
		c++;
	uint64_t len = 256u << c;
	if (s8_freelist[c] != NULL) {
		struct s8_free *f = s8_freelist[c];
		s8_freelist[c] = f->next;
		m->cpu = f;
		m->gpu = f->gpu;
	} else {
		if (s8_slab_used + len > S8_SLAB) {
			if (s8_raw_alloc(S8_SLAB, &s8_slab_gpu, (void **)&s8_slab_cpu) != 0) {
				s8_log("MTL GPU memory: slab allocation failed");
				return -1;
			}
			s8_slab_used = 0;
			s8_bytes_live += S8_SLAB;
		}
		m->cpu = s8_slab_cpu + s8_slab_used;
		m->gpu = s8_slab_gpu + s8_slab_used;
		s8_slab_used += len;
	}
	m->size = len;
	memset(m->cpu, 0, len);
	return 0;
}

int s8_mem_alloc(s8_mem *m, uint64_t size, uint64_t align)
{
	pthread_mutex_lock(&s8_mem_lock);
	int r = s8_mem_alloc_locked(m, size, align);
	pthread_mutex_unlock(&s8_mem_lock);
	return r;
}

void s8_mem_free(s8_mem *m)
{
	if (m->cpu == NULL)
		return;
	pthread_mutex_lock(&s8_mem_lock);
	if (m->big) {
		struct s8mali_free f = { .gpu_va = m->gpu };
		ioctl(s8_dev, S8MALI_FREE, &f);
		s8_bytes_live -= m->size;
		for (unsigned i = 0; i < S8_REGIONS; i++)
			if (s8_region[i].size && s8_region[i].gpu == m->gpu)
				s8_region[i].size = 0;
	} else {
		unsigned c = 0;
		while ((256u << c) < m->size)
			c++;
		struct s8_free *f = m->cpu;
		f->gpu = m->gpu;
		f->next = s8_freelist[c];
		s8_freelist[c] = f;
	}
	pthread_mutex_unlock(&s8_mem_lock);
	memset(m, 0, sizeof(*m));
}

unsigned s8_format_bpp(NSUInteger f)
{
	switch (f) {
	case MTLPixelFormatA8Unorm:
	case MTLPixelFormatR8Unorm:
	case MTLPixelFormatStencil8:
		return 1;
	case MTLPixelFormatRG8Unorm:
	case MTLPixelFormatR16Float:
		return 2;
	case MTLPixelFormatRGBA8Unorm:
	case MTLPixelFormatRGBA8Unorm_sRGB:
	case MTLPixelFormatBGRA8Unorm:
	case MTLPixelFormatBGRA8Unorm_sRGB:
	case MTLPixelFormatRGB10A2Unorm:
	case MTLPixelFormatBGR10A2Unorm:
	case MTLPixelFormatDepth32Float:
	case MTLPixelFormatBGR10_XR:
		return 4;
	case MTLPixelFormatRGBA16Float:
	case MTLPixelFormatBGRA10_XR:
		return 8;
	default:
		if (s8_astc_block(f, NULL, NULL, NULL))
			return 4;       /* kept decoded, as RGBA8 (s8mtl_astc.cpp) */
		/* the plain formats by number (MTLPixelFormat) */
		if (f >= 10 && f <= 14)
			return 1;
		if ((f >= 20 && f <= 43))
			return 2;
		if ((f >= 103 && f <= 115) || f == 552 || f == 553)
			return 8;
		if (f >= 123 && f <= 125)
			return 16;
		return 4;       /* logged by the caller */
	}
}

/* Blocks (Apple ABI): isa, flags, reserved, invoke, ... */
struct s8_block {
	void *isa;
	int flags, reserved;
	void (*invoke)(void *block, void *pointer, NSUInteger length);
};

void s8_call_deallocator(id block, void *pointer, NSUInteger length)
{
	if (block != nil) {
		struct s8_block *b = (struct s8_block *)block;
		b->invoke(b, pointer, length);
	}
}
