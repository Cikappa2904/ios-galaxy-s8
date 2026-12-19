/*
 * S8MaliMetal command queue, command buffers and encoders.
 *
 * _MTLCommandQueue / _MTLCommandBuffer implement commit, enqueue, the
 * scheduled and completed handlers and waiting. The driver records each
 * encoder's work as a pass in its command buffer; -submitCommandBuffers:
 * count: runs the passes, reports them scheduled and, on a private serial
 * queue, completed (-commandBufferDidComplete:...).
 *
 * Stage 3: render passes run on the Mali (s8mtl_draw.c builds and submits
 * their job chains); blits still run on the CPU. A render pass the GPU path
 * cannot take (target not GPU-visible, unknown format, no shader cache)
 * falls back to stage 2: its clear runs on the CPU, its draws are skipped.
 */
#import "s8mtl.h"

void *memcpy(void *, const void *, size_t);
int snprintf(char *, size_t, const char *, ...);
int strncmp(const char *, const char *, size_t);
size_t strlen(const char *);
void *memset(void *, int, size_t);
void *realloc(void *, size_t);
void *malloc(size_t);
void free(void *);
void *dispatch_queue_create(const char *label, void *attr);
void dispatch_async_f(void *queue, void *context, void (*work)(void *));

/* ---- queue ---- */

struct s8_completion {
	S8CommandQueue *queue;
	id buffer;
	uint64_t start, end;
};

/*
 * Asynchronous execution (backboardd; boot-arg s8async=0 turns it off).
 * Boot turbo: per frame 19 ms of passes, then 9 ms of encoding the next one,
 * then the gap: 30 frames/s at best with a CPU and a GPU that each waited for
 * the other. -submitCommandBuffers: now copies what the CPU may change after
 * the commit and leaves the passes to one serial queue, two command buffers
 * at most. CoreAnimation swaps right after the commit, so the kernel is told
 * which surfaces have work queued (S8MALI_MAP_BUSY) and holds the panel copy.
 */
void *dispatch_get_global_queue(long identifier, unsigned long flags);
void dispatch_set_target_queue(void *object, void *queue);
void *dispatch_semaphore_create(long value);
long dispatch_semaphore_wait(void *sem, uint64_t timeout);
long dispatch_semaphore_signal(void *sem);
int strcmp(const char *, const char *);
const char *getprogname(void);
int ioctl(int, unsigned long, ...);

static void *s8_async_queue, *s8_async_slots;

static BOOL s8_async(void)
{
	static int on = -1;
	int v = __atomic_load_n(&on, __ATOMIC_ACQUIRE);
	if (v >= 0)
		return v;
	static int lock;
	while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE))
		;
	if (on < 0) {
		struct s8mali_info info;
		memset(&info, 0, sizeof(info));
		v = strcmp(getprogname(), "backboardd") == 0 && !s8_bootarg("s8async=0") && s8_fd() >= 0 &&
		    ioctl(s8_fd(), S8MALI_INFO, &info) == 0 && (info.ready & S8MALI_READY_BUSY);
		if (v) {
			s8_async_queue = dispatch_queue_create("org.ios-galaxy-s8.mali.execute", NULL);
			dispatch_set_target_queue(s8_async_queue, dispatch_get_global_queue(0x21, 0));
			s8_async_slots = dispatch_semaphore_create(2);
		}
		s8_log("MTL asynchronous execution %s [%s]", v ? "on" : "off", getprogname());
		__atomic_store_n(&on, v, __ATOMIC_RELEASE);
	}
	__atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
	return on;
}

uint32_t IOSurfaceGetID(void *surface);

/* The surfaces a command buffer draws into, to the kernel: FLAG is BUSY or DONE. */
static void s8_mark_targets(S8CommandBuffer *cb, uint32_t flag)
{
	for (unsigned i = 0; i < cb->_npasses; i++) {
		id o = cb->_passes[i].kind == 1 ? cb->_passes[i].target : cb->_passes[i].kind == 3 ? cb->_passes[i].dst : nil;
		while (o != nil && [o isKindOfClass:[S8Texture class]] && ((S8Texture *)o)->_iosurface == NULL)
			o = ((S8Texture *)o)->_parent;
		if (o == nil || ![o isKindOfClass:[S8Texture class]])
			continue;
		struct s8mali_map_surface m;
		memset(&m, 0, sizeof(m));
		m.id = IOSurfaceGetID(((S8Texture *)o)->_iosurface);
		m.flags = flag;
		ioctl(s8_fd(), S8MALI_MAP_SURFACE, &m);
	}
}

static void s8_complete(void *ctx)
{
	struct s8_completion *c = ctx;
	[c->queue commandBufferDidComplete:c->buffer startTime:c->start completionTime:c->end error:nil];
	[c->buffer release];
	[c->queue release];
	free(c);
}

static uint64_t s8_last_end;

@implementation S8CommandQueue

- (instancetype)initWithS8Device:(id)device
{
	self = [super initWithDevice:device];
	if (self == nil)
		return nil;
	_s8device = device;
	_completion = dispatch_queue_create("org.ios-galaxy-s8.mali.completion", NULL);
	return self;
}

S8_FORWARDING

- (id)device { return _s8device; }

- (id)commandBuffer
{
	S8CommandBuffer *cb = [[S8CommandBuffer alloc] initWithQueue:self retainedReferences:YES];
	if (cb != nil) {
		cb->_s8device = _s8device;
		cb->_born = s8_now_ns();
	}
	return [cb autorelease];
}

- (id)commandBufferWithUnretainedReferences
{
	return [self commandBuffer];
}

- (id)commandBufferWithDescriptor:(id)desc
{
	(void)desc;
	return [self commandBuffer];
}

- (BOOL)setGPUPriority:(NSUInteger)priority { (void)priority; return YES; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority { (void)priority; return YES; }
- (void)setCompletionQueue:(id)queue { _completionQueue = queue; }

/* Runs C's command buffer and passes C on to the completion queue. */
static void s8_run(struct s8_completion *c, BOOL scheduled)
{
	S8CommandBuffer *cb = c->buffer;
	s8d_exec_lock();
	c->start = s8_now_ns();
	[cb s8_execute];
	c->end = s8_now_ns();
	s8_perf.exec_ns += c->end - c->start;
	s8_perf.cbs++;
	s8_perf_tick();
	s8d_exec_unlock();
	/* -presentDrawable: acts on this: in apps only once the picture exists */
	if (!scheduled)
		[cb didScheduleWithStartTime:c->start endTime:c->start error:nil];
	dispatch_async_f(c->queue->_completion, c, s8_complete);
}

static void s8_run_async(void *ctx)
{
	struct s8_completion *c = ctx;
	S8CommandBuffer *cb = [c->buffer retain];
	s8_run(c, YES);
	s8_mark_targets(cb, S8MALI_MAP_DONE);
	[cb release];
	dispatch_semaphore_signal(s8_async_slots);
}

- (void)submitCommandBuffers:(const id *)buffers count:(NSUInteger)count
{
	for (NSUInteger i = 0; i < count; i++) {
		S8CommandBuffer *cb = buffers[i];
		uint64_t now = s8_now_ns();
		/* CPU time: "open" from creation to commit, "gap" from the end of the
		 * last commit to the creation of this one */
		s8_perf.open_ns += now - cb->_born;
		if (s8_last_end != 0 && cb->_born > s8_last_end && cb->_born - s8_last_end < 100000000ull) {
			s8_perf.gap_ns += cb->_born - s8_last_end;
			s8_perf.gaps++;
		}
		[cb s8_prepare];
		struct s8_completion *c = malloc(sizeof(*c));
		c->queue = [self retain];
		c->buffer = [cb retain];
		if (s8_async()) {
			s8_mark_targets(cb, S8MALI_MAP_BUSY);
			[cb didScheduleWithStartTime:now endTime:now error:nil];
			dispatch_semaphore_wait(s8_async_slots, ~0ull);
			s8_perf.slot_ns += s8_now_ns() - now;
			dispatch_async_f(s8_async_queue, c, s8_run_async);
		} else {
			s8_run(c, NO);
		}
		s8_last_end = s8_now_ns();
	}
}

@end

/* ---- command buffer ---- */

static unsigned s8_frames, s8_draws_total;

@implementation S8CommandBuffer

- (unsigned)s8_newPass
{
	if (_npasses == _cap) {
		_cap = _cap ? _cap * 2 : 8;
		_passes = realloc(_passes, _cap * sizeof(*_passes));
	}
	memset(&_passes[_npasses], 0, sizeof(*_passes));
	return _npasses++;
}

- (struct s8_pass *)s8_pass:(unsigned)index
{
	return &_passes[index];
}

- (struct s8d_cmdbuf *)s8_draw
{
	if (_draw == NULL && s8d_init() == 0)
		_draw = s8d_cmdbuf_new();
	return _draw;
}

/* Kept until the command buffer is done: the GPU may read it long after the
 * encoder moved on. A frame has some hundred different ones. */
- (void)s8_hold:(id)object
{
	if (object == nil)
		return;
	for (unsigned i = _nheld; i-- > 0;)
		if (_held[i] == object)
			return;
	if (_nheld == _heldCap) {
		_heldCap = _heldCap ? _heldCap * 2 : 64;
		_held = realloc(_held, _heldCap * sizeof(*_held));
	}
	_held[_nheld++] = [object retain];
}

- (void)dealloc
{
	s8d_cmdbuf_free(_draw);
	for (unsigned i = 0; i < _nheld; i++)
		[_held[i] release];
	free(_held);
	for (unsigned i = 0; i < _npasses; i++) {
		[_passes[i].target release];
		[_passes[i].src release];
		[_passes[i].dst release];
	}
	free(_passes);
	[super dealloc];
}

S8_FORWARDING

- (id)device { return _s8device; }
- (NSUInteger)protectionOptions { return 0; }
- (void)setProtectionOptions:(NSUInteger)options { (void)options; }

- (id)renderCommandEncoderWithDescriptor:(id)desc
{
	S8RenderEncoder *e = [[S8RenderEncoder alloc] initWithCommandBuffer:self descriptor:desc];
	[self setCurrentCommandEncoder:e];
	return [e autorelease];
}

- (id)blitCommandEncoder
{
	S8BlitEncoder *e = [[S8BlitEncoder alloc] initWithS8CommandBuffer:self];
	[self setCurrentCommandEncoder:e];
	return [e autorelease];
}

- (id)blitCommandEncoderWithDescriptor:(id)desc
{
	(void)desc;
	return [self blitCommandEncoder];
}

- (id)computeCommandEncoder
{
	S8ComputeEncoder *e = [[S8ComputeEncoder alloc] initWithCommandBuffer:self];
	[self setCurrentCommandEncoder:e];
	return [e autorelease];
}

- (id)computeCommandEncoderWithDispatchType:(NSUInteger)type
{
	(void)type;
	return [self computeCommandEncoder];
}

- (id)computeCommandEncoderWithDescriptor:(id)desc
{
	(void)desc;
	return [self computeCommandEncoder];
}

/* Clear colour packed for the texture's format (8-bit unorm formats). */
static uint32_t s8_pack(NSUInteger fmt, MTLClearColor c)
{
	double ch[4] = { c.red, c.green, c.blue, c.alpha };
	uint32_t b[4];
	for (int i = 0; i < 4; i++) {
		double v = ch[i] < 0 ? 0 : (ch[i] > 1 ? 1 : ch[i]);
		b[i] = (uint32_t)(v * 255.0 + 0.5);
	}
	if (fmt == MTLPixelFormatBGRA8Unorm || fmt == MTLPixelFormatBGRA8Unorm_sRGB)
		return b[2] | b[1] << 8 | b[0] << 16 | b[3] << 24;
	return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24;
}

static void s8_cpu_clear(S8Texture *t, MTLClearColor c)
{
	if (t == nil || t->_cpu == NULL)
		return;
	s8_surface_sync(t);
	unsigned bpp = s8_format_bpp(t->_format);
	if (bpp == 4) {
		uint32_t v = s8_pack(t->_format, c);
		for (NSUInteger y = 0; y < t->_height; y++) {
			uint32_t *row = (uint32_t *)(t->_cpu + y * t->_rowBytes);
			for (NSUInteger x = 0; x < t->_width; x++)
				row[x] = v;
		}
	} else {
		for (NSUInteger y = 0; y < t->_height; y++)
			memset(t->_cpu + y * t->_rowBytes, 0, t->_width * bpp);
	}
	s8_surface_sync(t);
}

/*
 * Screen thumbnails in the log (test/shot2png.py makes PNGs of them): the
 * full-screen BGRA targets at 20, 60 and 150 s after the first one, apart
 * for the display surface (format 554, shots 1-3; boot shot1 showed it blue)
 * and the 550 surfaces CoreAnimation renders into first (shots 11-13; black
 * in shot1). 16x16 blocks averaged over 4x4 samples, 6 bits per channel,
 * base64 (3 characters a pixel), 30 pixels a line.
 */
/*
 * Diagnostic windows: the first 3 seconds of every minute from the first
 * command buffer on (1:00, 2:00, ...), up to 250 lines each, every texture
 * binding and render pass is logged, so what an app shows at that moment
 * (Settings' text breaking on refresh) can be read back.
 */
/* Boot diag2's minute windows caught nothing (iOS draws ~1.5 frames a
 * second when idle): instead, the first command buffer after every 20 s
 * is logged whole (bindings while it is encoded, passes when it runs). */
static uint64_t s8_diag_next;
static BOOL s8_diag_on;
static unsigned s8_diag_lines, s8_diag_n;

static BOOL s8_diag(void)
{
	if (!s8_diag_enabled())
		return NO;
	uint64_t now = s8_now_ns();
	if (s8_diag_next == 0)
		s8_diag_next = now + 30000000000ULL;
	if (!s8_diag_on && now >= s8_diag_next && s8_diag_n < 30) {
		s8_diag_on = YES;
		s8_diag_lines = 0;
		s8_log("MTL diag snapshot %u", ++s8_diag_n);
	}
	return s8_diag_on && s8_diag_lines++ < 200;
}

/* A snapshot that started while a command buffer ran (its bindings were
 * already past) stays on for the next whole command buffer. */
static BOOL s8_diag_bound;

static void s8_diag_done(void)
{
	if (s8_diag_on && s8_diag_bound) {
		s8_diag_on = NO;
		s8_diag_bound = NO;
		s8_diag_next = s8_now_ns() + 20000000000ULL;
	}
}

/* Low-resolution picture of a full-screen target after each pass of a
 * snapshot frame: 32x32 blocks (one sample each), 6 bits a channel,
 * base64, 30 pixels a line ("MTL ps SNAP PASS ROW PART: ..."). */
static void s8_mini(S8Texture *t, unsigned snap, unsigned pass)
{
	static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	if (t == nil || t->_cpu == NULL || t->_rowBytes == 0 || s8_format_bpp(t->_format) != 4 || t->_width < 1000)
		return;
	unsigned bw = (unsigned)t->_width / 32, bh = (unsigned)t->_height / 32;
	/* the samples as the CPU caches had them, then after the sync: how many
	 * were stale tests the explanation of boot vary2 */
	{
		static uint32_t before[100 * 100];
		unsigned n = 0, stale = 0;
		for (unsigned by = 0; by < bh && by < 100; by++)
			for (unsigned bx = 0; bx < bw && bx < 100; bx++)
				memcpy(&before[n++], t->_cpu + (by * 32 + 16) * t->_rowBytes + (bx * 32 + 16) * 4, 4);
		s8_surface_sync(t);
		n = 0;
		for (unsigned by = 0; by < bh && by < 100; by++)
			for (unsigned bx = 0; bx < bw && bx < 100; bx++) {
				uint32_t v;
				memcpy(&v, t->_cpu + (by * 32 + 16) * t->_rowBytes + (bx * 32 + 16) * 4, 4);
				stale += v != before[n++];
			}
		s8_log("MTL coherency %u %u: %u of %u samples stale in the CPU caches", snap, pass, stale, n);
	}
	s8_log("MTL ps %u %u: %ux%u of %lux%lu", snap, pass, bw, bh, (unsigned long)t->_width, (unsigned long)t->_height);
	for (unsigned by = 0; by < bh; by++) {
		char line[100];
		unsigned n = 0, part = 0;
		for (unsigned bx = 0; bx < bw; bx++) {
			const uint8_t *px = t->_cpu + (by * 32 + 16) * t->_rowBytes + (bx * 32 + 16) * 4;
			line[n++] = b64[px[2] >> 2];
			line[n++] = b64[px[1] >> 2];
			line[n++] = b64[px[0] >> 2];
			if (n == 90 || bx + 1 == bw) {
				line[n] = 0;
				s8_log("MTL ps %u %u %u %u: %s", snap, pass, by, part++, line);
				n = 0;
			}
		}
	}
}

/* IOSurfaces mapped for the command buffer being encoded (the kernel has
 * 16 windows): more than 16 distinct ones are logged when it runs. */
static uint32_t s8_cb_surf[64];
static unsigned s8_cb_nsurf;

void s8_note_surface(uint32_t id)
{
	for (unsigned i = 0; i < s8_cb_nsurf; i++)
		if (s8_cb_surf[i] == id)
			return;
	if (s8_cb_nsurf < 64)
		s8_cb_surf[s8_cb_nsurf++] = id;
}

static void s8_shot(S8Texture *t)
{
	static uint64_t t0;
	static unsigned taken[2];
	static const unsigned at[] = { 61, 121, 181 };   /* with the diagnostic windows */
	static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	if (!s8_diag_enabled() || t == nil || t->_cpu == NULL || t->_width < 1000 || t->_height < 2000 || s8_format_bpp(t->_format) != 4)
		return;
	unsigned slot = t->_format == 554 ? 0 : 1;
	if (taken[slot] >= sizeof(at) / sizeof(at[0]))
		return;
	uint64_t now = s8_now_ns();
	if (t0 == 0)
		t0 = now;
	if (now - t0 < (uint64_t)at[taken[slot]] * 1000000000ULL)
		return;
	unsigned shots = ++taken[slot] + (slot ? 10 : 0);
	s8_surface_sync(t);
	unsigned bw = (unsigned)t->_width / 16, bh = (unsigned)t->_height / 16;
	NSUInteger rb = t->_rowBytes ? t->_rowBytes : t->_width * 4;
	s8_log("MTL shot %u: %ux%u of %lux%lu fmt %lu at %llu s", shots, bw, bh, (unsigned long)t->_width,
	    (unsigned long)t->_height, (unsigned long)t->_format, (unsigned long long)((now - t0) / 1000000000ULL));
	for (unsigned by = 0; by < bh; by++) {
		char line[100];
		unsigned n = 0, part = 0;
		for (unsigned bx = 0; bx < bw; bx++) {
			unsigned sum[3] = { 0, 0, 0 };
			for (unsigned sy = 0; sy < 4; sy++)
				for (unsigned sx = 0; sx < 4; sx++) {
					const uint8_t *px = t->_cpu + (by * 16 + sy * 4 + 2) * rb + (bx * 16 + sx * 4 + 2) * 4;
					sum[0] += px[2];        /* BGRA in memory */
					sum[1] += px[1];
					sum[2] += px[0];
				}
			for (int c = 0; c < 3; c++)
				line[n++] = b64[(sum[c] / 16) >> 2];
			if (n == 90 || bx + 1 == bw) {
				line[n] = 0;
				s8_log("MTL shot %u %u %u: %s", shots, by, part++, line);
				n = 0;
			}
		}
	}
}

void s8_shadow_refresh(void);
BOOL s8_xr_convert(S8Texture *t, BOOL to10);
uint32_t IOSurfaceGetPixelFormat(void *surface);
size_t IOSurfaceGetWidth(void *surface);
size_t IOSurfaceGetHeight(void *surface);
void *dispatch_get_global_queue(long identifier, unsigned long flags);
void dispatch_apply_f(size_t iterations, void *queue, void *context, void (*work)(void *, size_t));

/*
 * Bilinear rescale between two 'w30r' surfaces, in the 10-bit layout
 * (r << 20 | g << 10 | b, extended range): what VideoToolbox's kernel does
 * for SpringBoard's wallpaper. A source still in the BGRA8 layout (alpha
 * bits 11: drawn by this process and not converted yet) is read as such.
 */
struct s8_scale_job {
	const uint8_t *s; uint8_t *d;
	size_t sw, sh, srow, dw, dh, drow;
	BOOL bgra;
};
#define S8_SCALE_BANDS 16

static inline void s8_w30r_rgb(uint32_t v, BOOL bgra, int c[3])
{
	if (bgra) {     /* to the 10-bit code: 384 + 2 c */
		c[0] = 384 + 2 * (int)((v >> 16) & 0xff);
		c[1] = 384 + 2 * (int)((v >> 8) & 0xff);
		c[2] = 384 + 2 * (int)(v & 0xff);
	} else {
		c[0] = (int)((v >> 20) & 0x3ff);
		c[1] = (int)((v >> 10) & 0x3ff);
		c[2] = (int)(v & 0x3ff);
	}
}

static void s8_scale_band(void *ctx, size_t band)
{
	const struct s8_scale_job *j = ctx;
	const size_t y1 = j->dh * (band + 1) / S8_SCALE_BANDS;
	/* 16.16 fixed point, pixel centres */
	const int64_t fx = ((int64_t)j->sw << 16) / (int64_t)j->dw, fy = ((int64_t)j->sh << 16) / (int64_t)j->dh;
	for (size_t y = j->dh * band / S8_SCALE_BANDS; y < y1; y++) {
		int64_t syf = (int64_t)y * fy + fy / 2 - 0x8000;
		if (syf < 0)
			syf = 0;
		size_t sy0 = (size_t)(syf >> 16), sy1 = sy0 + 1 < j->sh ? sy0 + 1 : sy0;
		int wy = (int)((syf >> 8) & 0xff);
		const uint32_t *r0 = (const uint32_t *)(const void *)(j->s + sy0 * j->srow);
		const uint32_t *r1 = (const uint32_t *)(const void *)(j->s + sy1 * j->srow);
		uint32_t *out = (uint32_t *)(void *)(j->d + y * j->drow);
		for (size_t x = 0; x < j->dw; x++) {
			int64_t sxf = (int64_t)x * fx + fx / 2 - 0x8000;
			if (sxf < 0)
				sxf = 0;
			size_t sx0 = (size_t)(sxf >> 16), sx1 = sx0 + 1 < j->sw ? sx0 + 1 : sx0;
			int wx = (int)((sxf >> 8) & 0xff);
			int a[3], b[3], c[3], e[3], o[3];
			s8_w30r_rgb(r0[sx0], j->bgra, a);
			s8_w30r_rgb(r0[sx1], j->bgra, b);
			s8_w30r_rgb(r1[sx0], j->bgra, c);
			s8_w30r_rgb(r1[sx1], j->bgra, e);
			for (int k = 0; k < 3; k++) {
				int top = a[k] * (256 - wx) + b[k] * wx, bot = c[k] * (256 - wx) + e[k] * wx;
				o[k] = (top * (256 - wy) + bot * wy + 32768) >> 16;
			}
			out[x] = (uint32_t)o[0] << 20 | (uint32_t)o[1] << 10 | (uint32_t)o[2];
		}
	}
}

static void s8_w30r_scale(S8Texture *s, S8Texture *d)
{
	static unsigned logged;
	uint64_t t0 = s8_now_ns();
	size_t sw = IOSurfaceGetWidth(s->_iosurface), sh = IOSurfaceGetHeight(s->_iosurface);
	size_t dw = IOSurfaceGetWidth(d->_iosurface), dh = IOSurfaceGetHeight(d->_iosurface);
	if (sw == 0 || sh == 0 || dw == 0 || dh == 0 || sw * 4 > s->_rowBytes || dw * 4 > d->_rowBytes) {
		if (logged++ < 20)
			s8_log("MTL vt scale: skipped, %zux%zu bpr %lu -> %zux%zu bpr %lu", sw, sh,
			    (unsigned long)s->_rowBytes, dw, dh, (unsigned long)d->_rowBytes);
		return;
	}
	s8_surface_sync(s);
	/* layout of the source: alpha bits 11 in the BGRA8 one, 00 in the 10-bit one */
	unsigned bgra = 0, lit = 0;
	for (unsigned k = 0; k < 64; k++) {
		uint32_t v;
		memcpy(&v, s->_cpu + (sh * (2 * k + 1) / 128) * s->_rowBytes + (sw * ((k * 37) % 64 * 2 + 1) / 128) * 4, 4);
		bgra += (v >> 30) == 3;
		int c[3];
		s8_w30r_rgb(v, (v >> 30) == 3, c);
		lit += c[0] > 400 || c[1] > 400 || c[2] > 400;
	}
	struct s8_scale_job j = { s->_cpu, d->_cpu, sw, sh, s->_rowBytes, dw, dh, d->_rowBytes, bgra > 32 };
	dispatch_apply_f(S8_SCALE_BANDS, dispatch_get_global_queue(0x21, 0), &j, s8_scale_band);
	s8_surface_sync(d);
	s8_perf.blit_ns += s8_now_ns() - t0;
	s8_perf.blits++;
	if (logged++ < 20)
		s8_log("MTL vt scale surf %u %zux%zu -> surf %u %zux%zu on the CPU: %llu us, source %s, %u/64 samples lit",
		    IOSurfaceGetID(s->_iosurface), sw, sh, IOSurfaceGetID(d->_iosurface), dw, dh,
		    (unsigned long long)((s8_now_ns() - t0) / 1000), bgra > 32 ? "BGRA8" : "10-bit", lit);
}

/* At the commit: the last CPU writes into the copies the GPU reads. */
- (void)s8_prepare
{
	/* copied textures again, with what was written since they were bound */
	uint64_t p0 = s8_now_ns();
	s8_shadow_refresh();
	uint64_t p1 = s8_now_ns();
	s8_perf.shadow_ns += p1 - p0;
	/* and the CPU buffer data copied while draws were encoded: whether it
	 * changed since is the test of boot diag5's empty Settings frames */
	{
		static unsigned frames, logged;
		static uint64_t tot_copies, tot_changed;
		unsigned copies, changed;
		s8d_cmdbuf_refresh(_draw, &copies, &changed);
		s8_perf.late_ns += s8_now_ns() - p1;
		s8_perf.late += copies;
		tot_copies += copies;
		tot_changed += changed;
		frames++;
		if ((changed && logged++ < 30) || frames % 300 == 0)
			s8_log("MTL late writes: %u of %u copies changed after encoding (total %llu of %llu)", changed,
			    copies, (unsigned long long)tot_changed, (unsigned long long)tot_copies);
	}
}

- (void)s8_execute
{
	unsigned draws = 0, clears = 0, blits = 0, gpu = 0;
	/* Per-pass pictures of complex frames (12 passes or more: an app such
	 * as Settings, not the lock screen; boot diag4's timed snapshots all
	 * fell on the lock screen): one frame every 10 s at most, 10 frames. */
	static uint64_t app_next;
	static unsigned app_n;
	unsigned app = 0;
	if (s8_diag_enabled() && _npasses >= 12 && app_n < 10 && s8_now_ns() >= app_next) {
		app = 100 + ++app_n;
		app_next = s8_now_ns() + 10000000000ULL;
		s8_log("MTL app frame %u: %u passes, A/B mode %d", app, _npasses, s8d_cmdbuf_mode(_draw));
	}
	for (unsigned i = 0; i < _npasses; i++)
		if (_passes[i].kind == 1)
			s8_xr_convert(_passes[i].target, NO);
	for (unsigned i = 0; i < _nheld; i++)
		if ([_held[i] isKindOfClass:[S8Texture class]] && ((S8Texture *)_held[i])->_xrDirect)
			((S8Texture *)_held[i])->_xrBack = s8_xr_convert(_held[i], NO);
	for (unsigned i = 0; i < _npasses; i++) {
		struct s8_pass *p = &_passes[i];
		if (p->kind == 1) {
			draws += p->draws;
			/* the next pass's vertex work at the same time, unless the CPU
			 * looks at or works on textures in between */
			int next = i + 1 < _npasses && _passes[i + 1].kind == 1 && !app ? _passes[i + 1].gpu : -1;
			if (p->gpu >= 0 && s8d_pass_execute(_draw, p->gpu, next) == 0) {
				gpu++;
				s8_shot(p->target);
				/* snapshot frames of an app (8 passes or more): the screen
				 * after every pass, for the first 6 of them */
				if (app) {
					s8_mini(p->target, app, i);
					s8d_draw_dump(_draw, app, p->gpu);
				}
				/* where the colours go (boot tex1: the display only blue):
				 * two raw texels of each of the first 80 full-screen
				 * passes, centre and lower left */
				S8Texture *tg = p->target;
				static unsigned probed;
				if (s8_diag_enabled() && tg != nil && tg->_cpu != NULL && tg->_rowBytes && tg->_width >= 1000 &&
				    s8_format_bpp(tg->_format) == 4 && probed++ < 80) {
					s8_surface_sync(tg);
					uint32_t a, b;
					memcpy(&a, tg->_cpu + (tg->_height / 2) * tg->_rowBytes + (tg->_width / 2) * 4, 4);
					memcpy(&b, tg->_cpu + (tg->_height * 9 / 10) * tg->_rowBytes + (tg->_width / 8) * 4, 4);
					s8_log("MTL probe %lux%lu fmt %lu load %lu draws %u: %08x %08x", (unsigned long)tg->_width,
					    (unsigned long)tg->_height, (unsigned long)tg->_format, (unsigned long)p->load,
					    p->draws, a, b);
				}
			} else if (p->load == MTLLoadActionClear) {
				s8_cpu_clear(p->target, p->clear);
				clears++;
			}
		} else if (p->kind == 2) {
			uint64_t b0 = s8_now_ns();
			S8Buffer *s = p->src, *d = p->dst;
			if (s->_mem.cpu != NULL && d->_mem.cpu != NULL)
				memcpy((uint8_t *)d->_mem.cpu + p->dstOff, (uint8_t *)s->_mem.cpu + p->srcOff, p->size);
			s8_perf.blit_ns += s8_now_ns() - b0;
			s8_perf.blits++;
			blits++;
		} else if (p->kind == 3) {
			uint64_t b0 = s8_now_ns();
			S8Texture *s = p->src, *d = p->dst;
			unsigned bpp = s8_format_bpp(s->_format);
			s8_surface_sync(s);
			s8_surface_sync(d);
			if (s->_cpu != NULL && d->_cpu != NULL)
				for (NSUInteger y = 0; y < p->sz.height; y++)
					memcpy(d->_cpu + (p->dO.y + y) * d->_rowBytes + p->dO.x * bpp,
					    s->_cpu + (p->so.y + y) * s->_rowBytes + p->so.x * bpp, p->sz.width * bpp);
			s8_surface_sync(d);
			s8_perf.blit_ns += s8_now_ns() - b0;
			s8_perf.blits++;
			blits++;
		} else if (p->kind == 5) {
			uint64_t b0 = s8_now_ns();
			S8Buffer *s = p->src;
			S8Texture *d = p->dst;
			NSUInteger n = p->sz.depth ? p->sz.depth : 1, image = p->dstOff ? p->dstOff : p->size * p->sz.height;
			if (s->_mem.cpu != NULL && p->sz.height != 0 &&
			    p->srcOff + (n - 1) * image + (p->sz.height - 1) * p->size +
			    p->sz.width * s8_format_bpp(d->_format) <= s->_length) {
				MTLRegion r = { p->dO, p->sz };
				[d replaceRegion:r mipmapLevel:p->level slice:p->slice
				    withBytes:(const uint8_t *)s->_mem.cpu + p->srcOff bytesPerRow:p->size bytesPerImage:image];
			}
			s8_perf.blit_ns += s8_now_ns() - b0;
			s8_perf.blits++;
			blits++;
		} else if (p->kind == 4) {
			/* a render pass of this buffer may have drawn the source:
			 * the 10-bit layout first (the CPU reader's) */
			S8Texture *s = p->src;
			for (unsigned k = 0; k < i; k++) {
				S8Texture *tg = _passes[k].kind == 1 ? _passes[k].target : nil;
				if (tg != nil && tg->_iosurface != NULL &&
				    IOSurfaceGetID(tg->_iosurface) == IOSurfaceGetID(s->_iosurface))
					s8_xr_convert(tg, YES);
			}
			s8_w30r_scale(p->src, p->dst);
			blits++;
		}
	}
	for (unsigned i = 0; i < _npasses; i++)
		if (_passes[i].kind == 1)
			s8_xr_convert(_passes[i].target, YES);
	for (unsigned i = 0; i < _nheld; i++)
		if ([_held[i] isKindOfClass:[S8Texture class]] && ((S8Texture *)_held[i])->_xrBack) {
			((S8Texture *)_held[i])->_xrBack = NO;
			s8_xr_convert(_held[i], YES);
		}
	s8_draws_total += draws;
	if (app)
		for (unsigned i = 0; i < _npasses; i++) {
			struct s8_pass *p = &_passes[i];
			S8Texture *tg = p->target;
			s8_log("MTL app pass %u/%u kind %d gpu %d: %lux%lu f%lu load %lu draws %u", i, _npasses, p->kind, p->gpu,
			    tg ? (unsigned long)tg->_width : 0, tg ? (unsigned long)tg->_height : 0,
			    tg ? (unsigned long)tg->_format : 0, (unsigned long)p->load, p->draws);
		}
	if (s8_diag()) {
		for (unsigned i = 0; i < _npasses; i++) {
			struct s8_pass *p = &_passes[i];
			S8Texture *tg = p->target;
			s8_log("MTL diag pass %u/%u kind %d gpu %d: %lux%lu f%lu load %lu draws %u", i, _npasses, p->kind, p->gpu,
			    tg ? (unsigned long)tg->_width : 0, tg ? (unsigned long)tg->_height : 0,
			    tg ? (unsigned long)tg->_format : 0, (unsigned long)p->load, p->draws);
		}
		s8_log("MTL diag cb: %u passes, %u IOSurfaces mapped", _npasses, s8_cb_nsurf);
	}
	s8_diag_done();
	{
		static unsigned over_logged;
		if (s8_cb_nsurf > 16 && over_logged++ < 60)
			s8_log("MTL cb: %u IOSurfaces mapped (> 16), %u passes, %u draws", s8_cb_nsurf,
			    _npasses, draws);
		s8_cb_nsurf = 0;
	}
	if (++s8_frames % 120 == 1)
		s8_log("MTL command buffer %u: %u passes (%u on the GPU), %u CPU clears, %u blits, %u draws (%u so far)",
		    s8_frames, _npasses, gpu, clears, blits, draws, s8_draws_total);
}

@end

/* ---- render encoder ---- */

uint32_t IOSurfaceGetID(void *surface);

/*
 * What the fragment shaders sample (boot idx1: every image layer composited
 * black): the first 300 fragment bindings and every failed one (up to
 * 100), with the texture's class, size, format, GPU address, IOSurface,
 * parent (views) and the first and centre texels as the CPU sees them.
 */
static void s8_log_binding(unsigned stage, NSUInteger index, id t, int ok, const struct s8d_texture *ref)
{
	static unsigned logged, failed;
	if (stage != S8D_STAGE_FRAGMENT || t == nil)
		return;
	if ((ok ? logged++ >= 300 : failed++ >= 100) && !s8_diag())
		return;
	if (s8_diag_on)
		s8_diag_bound = YES;
	if (![t isKindOfClass:[S8Texture class]]) {
		s8_log("MTL bind fs[%lu]: foreign %s", (unsigned long)index, class_getName(object_getClass(t)));
		return;
	}
	S8Texture *x = t;
	uint32_t first = 0, centre = 0;
	unsigned bpp = s8_format_bpp(x->_format);
	if (x->_cpu != NULL && x->_rowBytes && bpp && x->_width >= 2) {
		memcpy(&first, x->_cpu, 4);
		memcpy(&centre, x->_cpu + (x->_height / 2) * x->_rowBytes + (x->_width / 2) * bpp, 4);
	}
	s8_log("MTL bind fs[%lu]%s: %lux%lu f%lu rb %lu u%lx gpu %llx s%u%s px %08x/%08x", (unsigned long)index,
	    ok ? "" : " NULL", (unsigned long)x->_width, (unsigned long)x->_height, (unsigned long)x->_format,
	    (unsigned long)x->_rowBytes, (unsigned long)x->_usage,
	    (unsigned long long)(ok ? ref->gpu : x->_gpu), x->_iosurface ? IOSurfaceGetID(x->_iosurface) : 0,
	    x->_parent != nil ? " v" : "", first, centre);
}

static void s8_bind_texture(struct s8d_cmdbuf *d, unsigned stage, NSUInteger index, id t)
{
	struct s8d_texture ref;
	if (d == NULL)
		return;
	int ok = t != nil && s8_sampled_ref(t, &ref) == 0;
	s8_log_binding(stage, index, t, ok, &ref);
	if (ok)
		s8d_set_texture(d, stage, (unsigned)index, &ref);
	else
		s8d_set_texture(d, stage, (unsigned)index, NULL);
}

static void s8_bind_buffer(struct s8d_cmdbuf *d, unsigned stage, NSUInteger index, id b, NSUInteger offset)
{
	S8Buffer *buf = b;
	if (d == NULL)
		return;
	if (buf == nil) {
		s8d_set_buffer(d, stage, (unsigned)index, 0, NULL, 0);
		return;
	}
	uint64_t len = buf->_length > offset ? buf->_length - offset : 0;
	s8d_set_buffer(d, stage, (unsigned)index, buf->_mem.gpu && buf->_nocopy == NULL ? buf->_mem.gpu + offset : 0,
	    buf->_mem.cpu ? (uint8_t *)buf->_mem.cpu + offset : NULL, len);
}

@implementation S8RenderEncoder

- (instancetype)initWithCommandBuffer:(S8CommandBuffer *)cb descriptor:(id)desc
{
	self = [super initWithCommandBuffer:cb];
	if (self == nil)
		return nil;
	_cb = cb;
	_pass = [cb s8_newPass];
	struct s8_pass *p = [cb s8_pass:_pass];
	id ca = [[desc colorAttachments] objectAtIndexedSubscript:0];
	p->kind = 1;
	p->gpu = -1;
	p->target = [[ca texture] retain];
	p->load = [ca loadAction];
	p->clear = [ca clearColor];
	struct s8d_cmdbuf *d = [cb s8_draw];
	struct s8d_texture ref;
	if (d != NULL && p->target != nil && s8_texture_ref(p->target, &ref) == 0) {
		double c[4] = { p->clear.red, p->clear.green, p->clear.blue, p->clear.alpha };
		p->gpu = s8d_pass_begin(d, &ref, (unsigned)p->load, c);
	}
	return self;
}

S8_FORWARDING

- (struct s8_pass *)p { return [_cb s8_pass:_pass]; }
- (struct s8d_cmdbuf *)d { return [self p]->gpu >= 0 ? _cb->_draw : NULL; }

- (void)endEncoding
{
	if ([self d] != NULL)
		s8d_pass_end([self d]);
	[super endEncoding];
}

- (void)setRenderPipelineState:(id)state
{
	S8RenderPipelineState *ps = state;
	[self p]->pipelines++;
	[_cb s8_hold:state];
	if ([self d] != NULL)
		s8d_set_pipeline([self d], ps ? ps->_gpu : NULL);
}
- (void)setDepthStencilState:(id)state { (void)state; }
/* Buffers stay bound (not retained) per stage so setXBufferOffset: can
 * rebind them (boot 52: backboardd changes offsets between draws). */
- (void)s8_buffer:(unsigned)stage index:(NSUInteger)i buffer:(id)b offset:(NSUInteger)o
{
	if (i >= S8D_MAX_BUFFERS)
		return;
	_buffers[stage][i] = b;
	[_cb s8_hold:b];
	s8_bind_buffer([self d], stage, i, b, o);
}
- (void)setVertexBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i
{
	[self s8_buffer:S8D_STAGE_VERTEX index:i buffer:b offset:o];
}
- (void)setVertexBuffers:(const id *)b offsets:(const NSUInteger *)o withRange:(NSRange)r
{
	for (NSUInteger k = 0; k < r.length; k++)
		[self s8_buffer:S8D_STAGE_VERTEX index:r.location + k buffer:b[k] offset:o[k]];
}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i
{
	if (i < S8D_MAX_BUFFERS)
		s8_bind_buffer([self d], S8D_STAGE_VERTEX, i, _buffers[S8D_STAGE_VERTEX][i], o);
}
- (void)setVertexBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i
{
	if (i < S8D_MAX_BUFFERS)
		_buffers[S8D_STAGE_VERTEX][i] = nil;
	if ([self d] != NULL)
		s8d_set_bytes([self d], S8D_STAGE_VERTEX, (unsigned)i, p, l);
}
- (void)setVertexTexture:(id)t atIndex:(NSUInteger)i { [_cb s8_hold:t]; s8_bind_texture([self d], S8D_STAGE_VERTEX, i, t); }
- (void)setVertexSamplerState:(id)s atIndex:(NSUInteger)i
{
	S8SamplerState *ss = s;
	if ([self d] != NULL)
		s8d_set_sampler([self d], S8D_STAGE_VERTEX, (unsigned)i, ss ? &ss->_s8 : NULL);
}
- (void)setFragmentBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i
{
	[self s8_buffer:S8D_STAGE_FRAGMENT index:i buffer:b offset:o];
}
- (void)setFragmentBuffers:(const id *)b offsets:(const NSUInteger *)o withRange:(NSRange)r
{
	for (NSUInteger k = 0; k < r.length; k++)
		[self s8_buffer:S8D_STAGE_FRAGMENT index:r.location + k buffer:b[k] offset:o[k]];
}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i
{
	if (i < S8D_MAX_BUFFERS)
		s8_bind_buffer([self d], S8D_STAGE_FRAGMENT, i, _buffers[S8D_STAGE_FRAGMENT][i], o);
}
- (void)setFragmentBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i
{
	if (i < S8D_MAX_BUFFERS)
		_buffers[S8D_STAGE_FRAGMENT][i] = nil;
	if ([self d] != NULL)
		s8d_set_bytes([self d], S8D_STAGE_FRAGMENT, (unsigned)i, p, l);
}
- (void)setFragmentTexture:(id)t atIndex:(NSUInteger)i { [_cb s8_hold:t]; s8_bind_texture([self d], S8D_STAGE_FRAGMENT, i, t); }
- (void)setFragmentTextures:(const id *)t withRange:(NSRange)r
{
	for (NSUInteger k = 0; k < r.length; k++)
		[self setFragmentTexture:t[k] atIndex:r.location + k];
}
- (void)setFragmentSamplerState:(id)s atIndex:(NSUInteger)i
{
	S8SamplerState *ss = s;
	if ([self d] != NULL)
		s8d_set_sampler([self d], S8D_STAGE_FRAGMENT, (unsigned)i, ss ? &ss->_s8 : NULL);
}
- (void)setFragmentSamplerStates:(const id *)s withRange:(NSRange)r
{
	for (NSUInteger k = 0; k < r.length; k++)
		[self setFragmentSamplerState:s[k] atIndex:r.location + k];
}
- (void)setFragmentTexture:(id)t atTextureIndex:(NSUInteger)ti samplerState:(id)s atSamplerIndex:(NSUInteger)si
{
	[self setFragmentTexture:t atIndex:ti];
	[self setFragmentSamplerState:s atIndex:si];
}
- (void)setViewport:(MTLViewport)v
{
	if ([self d] != NULL)
		s8d_set_viewport([self d], v.originX, v.originY, v.width, v.height, v.znear, v.zfar);
}
- (void)setScissorRect:(MTLScissorRect)r
{
	if ([self d] != NULL)
		s8d_set_scissor([self d], (unsigned)r.x, (unsigned)r.y, (unsigned)r.width, (unsigned)r.height);
}
- (void)setCullMode:(NSUInteger)m { _cull = m; if ([self d] != NULL) s8d_set_cull([self d], (unsigned)_cull, (unsigned)_winding); }
- (void)setFrontFacingWinding:(NSUInteger)w { _winding = w; if ([self d] != NULL) s8d_set_cull([self d], (unsigned)_cull, (unsigned)_winding); }
- (void)setTriangleFillMode:(NSUInteger)m { (void)m; }
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c { (void)b; (void)s; (void)c; }
- (void)setStencilReferenceValue:(uint32_t)v { (void)v; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a
{
	if ([self d] != NULL)
		s8d_set_blend_color([self d], r, g, b, a);
}
- (void)setVisibilityResultMode:(NSUInteger)m offset:(NSUInteger)o { (void)m; (void)o; }
- (void)setTileBytes:(const void *)p length:(NSUInteger)l atIndex:(NSUInteger)i { (void)p; (void)l; (void)i; }
- (void)setTileTexture:(id)t atIndex:(NSUInteger)i { (void)t; (void)i; }
- (void)drawPrimitives:(NSUInteger)type vertexStart:(NSUInteger)s vertexCount:(NSUInteger)c
{
	[self drawPrimitives:type vertexStart:s vertexCount:c instanceCount:1];
}
- (void)drawPrimitives:(NSUInteger)type vertexStart:(NSUInteger)s vertexCount:(NSUInteger)c
    instanceCount:(NSUInteger)n
{
	[self p]->draws++;
	if ([self d] != NULL)
		s8d_draw([self d], (unsigned)type, (unsigned)s, (unsigned)c, (unsigned)n, 0, 0, NULL);
}
- (void)drawIndexedPrimitives:(NSUInteger)type indexCount:(NSUInteger)c indexType:(NSUInteger)t
    indexBuffer:(id)b indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)n
{
	S8Buffer *buf = b;
	[self p]->draws++;
	[_cb s8_hold:b];
	if ([self d] == NULL || buf == nil)
		return;
	unsigned size = t == 1 ? 4 : 2;   /* MTLIndexTypeUInt32 = 1 */
	const uint8_t *cpu = buf->_mem.cpu ? (const uint8_t *)buf->_mem.cpu + o : NULL;
	uint64_t gpu = buf->_mem.gpu && buf->_nocopy == NULL ? buf->_mem.gpu + o : 0;
	s8d_draw([self d], (unsigned)type, 0, (unsigned)c, (unsigned)n, size, gpu, cpu);
}
- (void)drawIndexedPrimitives:(NSUInteger)type indexCount:(NSUInteger)c indexType:(NSUInteger)t
    indexBuffer:(id)b indexBufferOffset:(NSUInteger)o
{
	[self drawIndexedPrimitives:type indexCount:c indexType:t indexBuffer:b indexBufferOffset:o instanceCount:1];
}

@end

/* ---- blit encoder ---- */

@implementation S8BlitEncoder

- (instancetype)initWithS8CommandBuffer:(S8CommandBuffer *)cb
{
	self = [super initWithCommandBuffer:cb];
	if (self != nil)
		_cb = cb;
	return self;
}

S8_FORWARDING

- (void)copyFromBuffer:(id)src sourceOffset:(NSUInteger)so toBuffer:(id)dst destinationOffset:(NSUInteger)d
    size:(NSUInteger)size
{
	struct s8_pass *p = [_cb s8_pass:[_cb s8_newPass]];
	p->kind = 2;
	p->src = [src retain];
	p->dst = [dst retain];
	p->srcOff = so;
	p->dstOff = d;
	p->size = size;
}

- (void)copyFromTexture:(id)src sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
    sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)size toTexture:(id)dst
    destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)dO
{
	(void)ss; (void)sl; (void)ds; (void)dl;
	struct s8_pass *p = [_cb s8_pass:[_cb s8_newPass]];
	p->kind = 3;
	p->src = [src retain];
	p->dst = [dst retain];
	p->so = so;
	p->dO = dO;
	p->sz = size;
}

- (void)copyFromBuffer:(id)src sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)bpr
    sourceBytesPerImage:(NSUInteger)bpi sourceSize:(MTLSize)size toTexture:(id)dst
    destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)dO
{
	struct s8_pass *p = [_cb s8_pass:[_cb s8_newPass]];
	p->kind = 5;
	p->src = [src retain];
	p->dst = [dst retain];
	p->srcOff = so;
	p->size = bpr;
	p->dstOff = bpi;
	p->sz = size;
	p->dO = dO;
	p->slice = ds;
	p->level = dl;
}

/* Whole texture (one level here): PXGTextureUtilities' thumbnails. */
- (void)copyFromTexture:(id)src toTexture:(id)dst
{
	MTLOrigin zero = { 0, 0, 0 };
	MTLSize size = { [src width], [src height], 1 };
	[self copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:zero sourceSize:size toTexture:dst
	    destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
}

- (void)generateMipmapsForTexture:(id)t { (void)t; }
- (void)synchronizeResource:(id)r { (void)r; }
- (void)fillBuffer:(id)b range:(NSRange)r value:(uint8_t)v
{
	S8Buffer *buf = b;
	if (buf->_mem.cpu != NULL)
		memset((uint8_t *)buf->_mem.cpu + r.location, v, r.length);
}

@end

/* ---- compute encoder (stage 2: dispatches skipped) ---- */

const char *getprogname(void);

/* Which kernels would run and on what (the skipped work is what stays
 * black or stale on screen): the first 40 dispatches, with the textures
 * bound since the last one. VideoToolbox's kernels (the wallpaper is made
 * by VTMTSComputeFunction) get 16 more, with their function constants and
 * every binding. */
static unsigned s8_dispatches, s8_vt_dispatches;

static void s8_log_hex(const char *what, NSUInteger i, const uint8_t *p, NSUInteger n)
{
	char hex[100];
	NSUInteger k = 0;
	for (; k < n && k < 48; k++)
		snprintf(hex + 2 * k, 3, "%02x", p[k]);
	hex[2 * k] = 0;
	s8_log("MTL vt %s %lu: %s", what, (unsigned long)i, hex);
}

static void s8_log_texture(const char *what, NSUInteger i, id t)
{
	if (t == nil || ![t isKindOfClass:[S8Texture class]]) {
		if (t != nil)
			s8_log("MTL %s %lu: %s", what, (unsigned long)i, class_getName(object_getClass(t)));
		return;
	}
	S8Texture *x = t;
	uint32_t fcc = x->_iosurface ? IOSurfaceGetPixelFormat(x->_iosurface) : 0;
	s8_log("MTL %s %lu: %lux%lu fmt %lu surf %u '%c%c%c%c' plane %lu bpr %lu usage 0x%lx cpu %d", what,
	    (unsigned long)i, (unsigned long)x->_width, (unsigned long)x->_height, (unsigned long)x->_format,
	    x->_iosurface ? IOSurfaceGetID(x->_iosurface) : 0, fcc ? (char)(fcc >> 24) : '-',
	    fcc ? (char)(fcc >> 16) : '-', fcc ? (char)(fcc >> 8) : '-', fcc ? (char)fcc : '-',
	    (unsigned long)x->_plane, (unsigned long)x->_rowBytes, (unsigned long)x->_usage, x->_cpu != NULL);
}

@implementation S8ComputeEncoder
S8_FORWARDING

- (void)dealloc
{
	for (unsigned i = 0; i < S8_CS_SLOTS; i++) {
		[_tex[i] release];
		[_buf[i] release];
	}
	[super dealloc];
}

- (instancetype)initWithCommandBuffer:(id)cb
{
	self = [super initWithCommandBuffer:cb];
	if (self != nil)
		_cb = cb;
	return self;
}

/*
 * VideoToolbox's pixel transfer between two 'w30r' surfaces (constants @0
 * and @2 both 'w30r'): texture 0 is the source (RGB10A2 view), texture 1
 * the destination (RGBA32Uint view, 4 pixels a texel). Boot canvas4 logged
 * only this one in SpringBoard: the screen-sized wallpaper picture scaled
 * by 0.7 (1080x2220 -> 756x1554; 1440x2960 -> 1007x2072 at full size).
 * Kernels do not run on the GPU yet, so it is done on the CPU, in order
 * with the rest of the command buffer.
 */
static BOOL s8_vt_w30r_scale(S8ComputePipelineState *p, id src, id dst)
{
	if (p == nil || strncmp(p->_name, "VTMTSComputeFunction", 20) != 0 ||
	    strncmp(p->_constants, "@0=0x77333072;@1=0x0;@2=0x77333072;", 35) != 0)
		return NO;
	if (![src isKindOfClass:[S8Texture class]] || ![dst isKindOfClass:[S8Texture class]])
		return NO;
	S8Texture *s = src, *d = dst;
	return s->_iosurface != NULL && d->_iosurface != NULL && s->_cpu != NULL && d->_cpu != NULL &&
	    IOSurfaceGetPixelFormat(s->_iosurface) == 0x77333072 && IOSurfaceGetPixelFormat(d->_iosurface) == 0x77333072;
}

- (void)s8_dispatch:(const char *)how groups:(MTLSize)g threads:(MTLSize)t
{
	S8ComputePipelineState *p = _pipeline;
	BOOL vt = p != nil && strncmp(p->_name, "VTMTS", 5) == 0;
	if (vt && s8_vt_w30r_scale(p, _tex[0], _tex[1])) {
		struct s8_pass *q = [_cb s8_pass:[_cb s8_newPass]];
		q->kind = 4;
		q->src = [_tex[0] retain];
		q->dst = [_tex[1] retain];
	}
	if (vt ? s8_vt_dispatches++ < 16 : s8_dispatches++ < 40) {
		s8_log("MTL dispatch %.40s %s %lux%lux%lu x %lux%lux%lu [%s]", p ? p->_name : "-", how,
		    (unsigned long)g.width, (unsigned long)g.height, (unsigned long)g.depth, (unsigned long)t.width,
		    (unsigned long)t.height, (unsigned long)t.depth, getprogname());
		if (vt) {
			size_t n = strlen(p->_constants);
			for (size_t o = 0; o < n && o < 400; o += 100)
				s8_log("MTL vt constants %.100s", p->_constants + o);
			for (unsigned i = 0; i < S8_CS_SLOTS; i++) {
				s8_log_texture("vt texture", i, _tex[i]);
				if (_buf[i] != nil && [_buf[i] isKindOfClass:[S8Buffer class]]) {
					S8Buffer *b = _buf[i];
					const uint8_t *c = b->_mem.cpu != NULL ? b->_mem.cpu : b->_nocopy;
					s8_log("MTL vt buffer %u: length %lu offset %lu", i, (unsigned long)b->_length,
					    (unsigned long)_bufOff[i]);
					if (c != NULL && _bufOff[i] < b->_length)
						s8_log_hex("buffer", i, c + _bufOff[i], b->_length - _bufOff[i]);
				}
				if (_bytesLen[i] != 0)
					s8_log_hex("bytes", i, _bytes[i], _bytesLen[i]);
			}
		}
	}
}

- (void)setComputePipelineState:(id)s { _pipeline = s; }
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i
{
	if (i >= S8_CS_SLOTS)
		return;
	[b retain];
	[_buf[i] release];
	_buf[i] = b;
	_bufOff[i] = o;
	_bytesLen[i] = 0;
}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i
{
	if (i < S8_CS_SLOTS)
		_bufOff[i] = o;
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i
{
	if (i >= S8_CS_SLOTS || p == NULL)
		return;
	[_buf[i] release];
	_buf[i] = nil;
	_bytesLen[i] = n < sizeof(_bytes[i]) ? n : sizeof(_bytes[i]);
	memcpy(_bytes[i], p, _bytesLen[i]);
}
- (void)setTexture:(id)t atIndex:(NSUInteger)i
{
	if (s8_dispatches < 40 && t != nil && [t isKindOfClass:[S8Texture class]]) {
		S8Texture *x = t;
		s8_log("MTL compute texture %lu: %lux%lu fmt %lu surf %u usage 0x%lx", (unsigned long)i,
		    (unsigned long)x->_width, (unsigned long)x->_height, (unsigned long)x->_format,
		    x->_iosurface ? IOSurfaceGetID(x->_iosurface) : 0, (unsigned long)x->_usage);
	}
	if (i >= S8_CS_SLOTS)
		return;
	[t retain];
	[_tex[i] release];
	_tex[i] = t;
}
- (void)setSamplerState:(id)s atIndex:(NSUInteger)i { (void)s; (void)i; }
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i { (void)l; (void)i; }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self s8_dispatch:"groups" groups:g threads:t]; }
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self s8_dispatch:"threads" groups:g threads:t]; }
@end
