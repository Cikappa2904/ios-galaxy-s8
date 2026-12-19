/*
 * S8MaliMetal resources: buffers, textures, samplers, depth-stencil and
 * pipeline state objects.
 *
 * Buffers and textures live in /dev/s8mali GPU memory (one physical copy,
 * write-combined for the CPU, GPU address = physical). Textures are linear,
 * rows aligned to 64 bytes; mip levels beyond 0 are not stored yet. A
 * texture made from an IOSurface uses the surface's own memory through its
 * CPU mapping (stage 2: not yet mapped for the GPU).
 */
#import "s8mtl.h"

void *memcpy(void *, const void *, size_t);
void *memset(void *, int, size_t);
void *IOSurfaceGetBaseAddressOfPlane(void *surface, size_t plane);
size_t IOSurfaceGetBytesPerRowOfPlane(void *surface, size_t plane);
void *IOSurfaceGetBaseAddress(void *surface);
size_t IOSurfaceGetBytesPerRow(void *surface);
size_t IOSurfaceGetAllocSize(void *surface);
uint32_t IOSurfaceGetID(void *surface);
const void *CFRetain(const void *);
void CFRelease(const void *);

/* ---- buffers ---- */

@implementation S8Buffer

- (instancetype)initWithDevice:(id)device length:(NSUInteger)length options:(NSUInteger)options
{
	self = [super init];
	if (self == nil)
		return nil;
	if (s8_mem_alloc(&_mem, length, 256) != 0) {
		[self release];
		return nil;
	}
	_s8device = device;
	_length = length;
	_options = options;
	return self;
}

/* The caller's memory is used by the CPU only (stage 2: the GPU path will
 * copy it into GPU memory when a draw reads it). */
- (instancetype)initWithDevice:(id)device bytesNoCopy:(void *)p length:(NSUInteger)length
    options:(NSUInteger)options deallocator:(id)dealloc
{
	self = [super init];
	if (self == nil)
		return nil;
	_s8device = device;
	_length = length;
	_options = options;
	_nocopy = p;
	_mem.cpu = p;
	_deallocator = [dealloc copy];
	return self;
}

- (void)dealloc
{
	if (_nocopy != NULL) {
		s8_call_deallocator(_deallocator, _nocopy, _length);
		[_deallocator release];
		_mem.cpu = NULL;
	} else {
		s8_mem_free(&_mem);
	}
	[super dealloc];
}

S8_FORWARDING

- (void *)contents { return _mem.cpu; }
- (NSUInteger)length { return _length; }
- (uint64_t)gpuAddress { return _mem.gpu; }
- (id)device { return _s8device; }
- (NSUInteger)storageMode { return (_options >> 4) & 0xf; }
- (NSUInteger)cpuCacheMode { return _options & 0xf; }
- (NSUInteger)hazardTrackingMode { return 0; }
- (NSUInteger)resourceOptions { return _options; }
- (NSUInteger)allocatedSize { return _mem.size ? _mem.size : _length; }
- (id)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (BOOL)isAliasable { return NO; }
- (void)makeAliasable { }
- (void)didModifyRange:(NSRange)range { (void)range; }
- (NSUInteger)setPurgeableState:(NSUInteger)state { (void)state; return 2; /* NonVolatile */ }
- (NSUInteger)protectionOptions { return 0; }

/* A texture over this buffer's memory (linear, the caller's row pitch). */
- (id)newLinearTextureWithDescriptor:(id)desc offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr
    bytesPerImage:(NSUInteger)bpi
{
	(void)bpi;
	S8Texture *t = [[S8Texture alloc] initWithDevice:_s8device descriptor:desc buffer:self
	    offset:offset bytesPerRow:bpr];
	return t;
}

@end

/* ---- textures ---- */

@implementation S8Texture

static void s8_texture_from_descriptor(S8Texture *t, id device, id desc)
{
	t->_s8device = device;
	t->_width = [desc width];
	t->_height = [desc height];
	t->_depth = [desc depth];
	t->_format = [desc pixelFormat];
	t->_type = [desc textureType];
	t->_usage = [desc usage];
	t->_levels = [desc mipmapLevelCount];
	t->_arrayLength = [desc arrayLength];
	t->_storage = [desc storageMode];
	if (t->_depth == 0)
		t->_depth = 1;
	if (t->_levels == 0)
		t->_levels = 1;
}

- (instancetype)initWithDevice:(id)device descriptor:(id)desc
{
	self = [super init];
	if (self == nil)
		return nil;
	s8_texture_from_descriptor(self, device, desc);
	unsigned bpp = s8_format_bpp(_format);
	_rowBytes = ((uint64_t)_width * bpp + 63) & ~63ULL;
	uint64_t size = (uint64_t)_rowBytes * _height * _depth * (_arrayLength ? _arrayLength : 1);
	if (size == 0) {
		s8_log("MTL texture %lux%lu fmt %lu storage %lu: no memory", (unsigned long)_width,
		    (unsigned long)_height, (unsigned long)_format, (unsigned long)_storage);
		return self;
	}
	if (s8_mem_alloc(&_mem, size, 64) != 0) {
		[self release];
		return nil;
	}
	_cpu = _mem.cpu;
	_gpu = _mem.gpu;
	return self;
}

- (instancetype)initWithDevice:(id)device descriptor:(id)desc iosurface:(void *)surface plane:(NSUInteger)plane
{
	static unsigned logged;
	self = [super init];
	if (self == nil)
		return nil;
	s8_texture_from_descriptor(self, device, desc);
	_iosurface = surface;
	_plane = plane;
	if (surface != NULL) {
		CFRetain(surface);
		_cpu = IOSurfaceGetBaseAddressOfPlane(surface, plane);
		_rowBytes = IOSurfaceGetBytesPerRowOfPlane(surface, plane);
		/* CoreAnimation's display surfaces ('b3a8', two planes) report
		 * no plane geometry (bytes per row 0) and a plane-0 address
		 * where the CPU found only zeros (boot tex1), while the GPU
		 * (S8MALI_MAP_SURFACE offset 0) and the kernel's present use
		 * the surface's start: plane 0 is the surface's base. */
		if (plane == 0 && _rowBytes == 0) {
			_cpu = IOSurfaceGetBaseAddress(surface);
			_rowBytes = IOSurfaceGetBytesPerRow(surface);
		}
	}
	if (logged++ < 24)
		s8_log("MTL IOSurface %u texture %lux%lu fmt %lu plane %lu bpr %lu usage 0x%lx",
		    surface ? IOSurfaceGetID(surface) : 0, (unsigned long)_width, (unsigned long)_height,
		    (unsigned long)_format, (unsigned long)plane, (unsigned long)_rowBytes,
		    (unsigned long)_usage);
	return self;
}

- (void)dealloc
{
	if (_parent != nil)
		[_parent release];
	else
		s8_mem_free(&_mem);
	if (_shadow.gpu != 0)
		s8_mem_free(&_shadow);
	if (_iosurface != NULL)
		CFRelease(_iosurface);
	[super dealloc];
}

S8_FORWARDING

- (id)device { return _s8device; }
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)depth { return _depth; }
- (NSUInteger)pixelFormat { return _format; }
- (NSUInteger)textureType { return _type; }
- (NSUInteger)mipmapLevelCount { return _levels; }
- (NSUInteger)arrayLength { return _arrayLength ? _arrayLength : 1; }
- (NSUInteger)sampleCount { return 1; }
- (NSUInteger)usage { return _usage; }
- (NSUInteger)storageMode { return _storage; }
- (NSUInteger)cpuCacheMode { return 0; }
- (NSUInteger)hazardTrackingMode { return 0; }
- (NSUInteger)resourceOptions { return _storage << 4; }
- (void *)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _plane; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)isShareable { return NO; }
- (BOOL)isAliasable { return NO; }
- (void)makeAliasable { }
- (BOOL)allowGPUOptimizedContents { return NO; }
- (NSUInteger)allocatedSize { return _mem.size; }
- (id)parentTexture { return _parent; }
- (id)buffer { return nil; }
- (id)heap { return nil; }
- (NSUInteger)rotation { return 0; }
- (NSUInteger)setPurgeableState:(NSUInteger)state { (void)state; return 2; }
- (NSUInteger)s8_rowBytes { return _rowBytes; }
- (NSUInteger)protectionOptions { return 0; }

- (instancetype)initWithDevice:(id)device descriptor:(id)desc buffer:(S8Buffer *)buffer
    offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr
{
	self = [super init];
	if (self == nil)
		return nil;
	s8_texture_from_descriptor(self, device, desc);
	_rowBytes = bpr;
	_cpu = (uint8_t *)buffer->_mem.cpu + offset;
	_gpu = buffer->_mem.gpu ? buffer->_mem.gpu + offset : 0;
	_parent = [buffer retain];
	return self;
}

static void s8_copy_rows(uint8_t *dst, NSUInteger dstPitch, const uint8_t *src, NSUInteger srcPitch,
    NSUInteger rowLen, NSUInteger rows)
{
	for (NSUInteger y = 0; y < rows; y++)
		memcpy(dst + y * dstPitch, src + y * srcPitch, rowLen);
}

- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
    withBytes:(const void *)bytes bytesPerRow:(NSUInteger)bpr bytesPerImage:(NSUInteger)bpi
{
	if (level != 0 || _cpu == NULL || bytes == NULL)
		return;
	unsigned bpp = s8_format_bpp(_format);
	/* slices of an array and planes of a 3D texture follow one another */
	NSUInteger image = _rowBytes * _height, first = r.origin.z + slice;
	NSUInteger n = r.size.depth ? r.size.depth : 1, have = _depth * (_arrayLength ? _arrayLength : 1);
	if (r.origin.x + r.size.width > _width || r.origin.y + r.size.height > _height || first + n > have) {
		s8_log("MTL replaceRegion outside the texture: %lux%lu fmt %lu", (unsigned long)_width,
		    (unsigned long)_height, (unsigned long)_format);
		return;
	}
	unsigned bw, bh;
	if (s8_astc_block(_format, &bw, &bh, NULL)) {
		/* bpr: bytes of a row of blocks */
		if (n == 1)
			s8_astc_decode(_cpu + first * image + r.origin.y * _rowBytes + r.origin.x * 4, (unsigned)_rowBytes,
			    bytes, (unsigned)(bpr ? bpr : (r.size.width + bw - 1) / bw * 16), (unsigned)r.size.width,
			    (unsigned)r.size.height, _format);
		return;
	}
	if (bpi == 0)
		bpi = bpr * r.size.height;
	s8_surface_sync(self);
	for (NSUInteger z = 0; z < n; z++)
		s8_copy_rows(_cpu + (first + z) * image + r.origin.y * _rowBytes + r.origin.x * bpp, _rowBytes,
		    (const uint8_t *)bytes + z * bpi, bpr, r.size.width * bpp, r.size.height);
	s8_surface_sync(self);
	memset(&_settle, 0, sizeof(_settle));   /* copy it again */
}

- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level withBytes:(const void *)bytes
    bytesPerRow:(NSUInteger)bpr
{
	[self replaceRegion:r mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:bpr bytesPerImage:0];
}

- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)bpr bytesPerImage:(NSUInteger)bpi
    fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
{
	(void)bpi;
	(void)slice;
	if (level != 0 || _cpu == NULL || bytes == NULL)
		return;
	unsigned bpp = s8_format_bpp(_format);
	s8_surface_sync(self);
	s8_copy_rows(bytes, bpr, _cpu + r.origin.y * _rowBytes + r.origin.x * bpp, _rowBytes,
	    r.size.width * bpp, r.size.height);
}

- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)bpr fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level
{
	[self getBytes:bytes bytesPerRow:bpr bytesPerImage:0 fromRegion:r mipmapLevel:level slice:0];
}

- (id)newTextureViewWithPixelFormat:(NSUInteger)format
{
	S8Texture *v = [[S8Texture alloc] init];
	v->_s8device = _s8device;
	v->_width = _width;
	v->_height = _height;
	v->_depth = _depth;
	v->_format = format;
	v->_type = _type;
	v->_usage = _usage;
	v->_levels = _levels;
	v->_arrayLength = _arrayLength;
	v->_storage = _storage;
	v->_rowBytes = _rowBytes;
	v->_cpu = _cpu;
	v->_gpu = _gpu;
	/* A view of an IOSurface texture is GPU-visible through the surface
	 * (s8_texture_ref maps it at bind time); without it the view had no
	 * GPU address and bound as the null texture (transparent black). */
	if (_iosurface != NULL) {
		v->_iosurface = _iosurface;
		CFRetain(_iosurface);
		v->_plane = _plane;
	}
	v->_parent = [self retain];
	return v;
}

@end

/* ---- heaps ---- */

@implementation S8Heap

- (instancetype)initWithDevice:(id)device descriptor:(id)desc
{
	self = [super init];
	if (self == nil)
		return nil;
	_s8device = device;
	_size = [desc size];
	_storage = [desc storageMode];
	_cpuCache = [desc cpuCacheMode];
	_hazard = [desc hazardTrackingMode];
	_type = [desc type];
	return self;
}

S8_FORWARDING

- (id)device { return _s8device; }
- (NSUInteger)size { return _size; }
- (NSUInteger)usedSize { return _used; }
- (NSUInteger)currentAllocatedSize { return _size; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment { (void)alignment; return _size > _used ? _size - _used : 0; }
- (NSUInteger)storageMode { return _storage; }
- (NSUInteger)cpuCacheMode { return _cpuCache; }
- (NSUInteger)hazardTrackingMode { return _hazard; }
- (NSUInteger)resourceOptions { return _storage << 4 | _cpuCache | _hazard << 8; }
- (NSUInteger)type { return _type; }
- (NSUInteger)setPurgeableState:(NSUInteger)state { (void)state; return 2; }

- (id)newBufferWithLength:(NSUInteger)length options:(NSUInteger)options
{
	S8Buffer *b = [[S8Buffer alloc] initWithDevice:_s8device length:length options:options];
	if (b != nil)
		_used += length;
	return b;
}

- (id)newBufferWithLength:(NSUInteger)length options:(NSUInteger)options offset:(NSUInteger)offset
{
	(void)offset;
	return [self newBufferWithLength:length options:options];
}

- (id)newTextureWithDescriptor:(id)desc
{
	S8Texture *t = [[S8Texture alloc] initWithDevice:_s8device descriptor:desc];
	if (t != nil)
		_used += t->_mem.size;
	return t;
}

- (id)newTextureWithDescriptor:(id)desc offset:(NSUInteger)offset
{
	(void)offset;
	return [self newTextureWithDescriptor:desc];
}

@end

/* ---- state objects ---- */

@implementation S8SamplerState
- (instancetype)initWithDevice:(id)device samplerDescriptor:(id)desc
{
	self = [super initWithDevice:device samplerDescriptor:desc];
	if (self == nil)
		return nil;
	_s8.min_linear = [desc minFilter] == 1;
	_s8.mag_linear = [desc magFilter] == 1;
	_s8.mip = (uint8_t)[desc mipFilter];
	_s8.address[0] = (uint8_t)[desc sAddressMode];
	_s8.address[1] = (uint8_t)[desc tAddressMode];
	_s8.address[2] = (uint8_t)[desc rAddressMode];
	_s8.normalized = [desc normalizedCoordinates];
	_s8.lod_min = [desc lodMinClamp];
	_s8.lod_max = [desc lodMaxClamp];
	return self;
}
S8_FORWARDING
@end

/*
 * Copied textures bound since the last command buffer ran. CoreAnimation
 * adds glyphs to its atlas (a NoCopy-buffer A8 texture) while it encodes a
 * frame: the copy taken at bind time could miss them (Settings' text came
 * and went). They are copied again right before the command buffer runs
 * (s8_shadow_refresh, s8mtl_commands.m).
 */
static struct { S8Texture *t; NSUInteger size; } s8_shadows[512];
static unsigned s8_nshadows;
static int s8_shadow_lock;      /* command buffers may be encoded on several threads */

/* YES: s8_shadow_refresh will fill the copy before the GPU runs. */
static BOOL s8_shadow_note(S8Texture *t, NSUInteger size)
{
	while (__atomic_exchange_n(&s8_shadow_lock, 1, __ATOMIC_ACQUIRE))
		;
	for (unsigned i = 0; i < s8_nshadows; i++)
		if (s8_shadows[i].t == t) {
			s8_shadows[i].size = size;
			__atomic_store_n(&s8_shadow_lock, 0, __ATOMIC_RELEASE);
			return YES;
		}
	BOOL room = s8_nshadows < 512;
	if (room) {
		s8_shadows[s8_nshadows].t = [t retain];
		s8_shadows[s8_nshadows].size = size;
		s8_nshadows++;
	}
	__atomic_store_n(&s8_shadow_lock, 0, __ATOMIC_RELEASE);
	return room;
}

void s8_shadow_refresh(void)
{
	while (__atomic_exchange_n(&s8_shadow_lock, 1, __ATOMIC_ACQUIRE))
		;
	/* first commit after a pause: check the images whole, no later commit
	 * may come to notice what changed meanwhile */
	static uint64_t last;
	uint64_t now = s8_now_ns();
	int paused = now - last > 100000000ull;
	last = now;
	for (unsigned i = 0; i < s8_nshadows; i++) {
		S8Texture *t = s8_shadows[i].t;
		if (t->_shadow.cpu != NULL && t->_cpu != NULL && s8_shadows[i].size <= t->_shadowSize)
		{
			/* A8: the glyph atlas, written in place; targets: GPU-written */
			size_t read, size = s8_shadows[i].size;
			int changed = (t->_usage & 4) != 0;
			if (!changed) {
				changed = s8_settle_changed(&t->_settle, t->_cpu, size,
				    paused || t->_format == MTLPixelFormatA8Unorm, &read);
				s8_perf.check_bytes += read;
			}
			if (changed) {
				memcpy(t->_shadow.cpu, t->_cpu, size);
				s8_perf.shadow_bytes += size;
			}
		}
		[t release];
	}
	s8_nshadows = 0;
	__atomic_store_n(&s8_shadow_lock, 0, __ATOMIC_RELEASE);
}

/*
 * IOSurfaces are reached by the CPU through cached mappings (the IOSurface
 * base address), by the GPU in memory: the kernel cleans and invalidates
 * the CPU caches over a surface when it is mapped for the GPU (at every
 * bind), not after the GPU wrote it. CPU readers after a pass (snapshot
 * pictures, CPU blits, -getBytes:) could see stale lines: boot vary2 frame
 * 103 showed no pixel changed by 13 passes whose draws were the same as
 * frame 104's, which drew Settings. Same ioctl, used around CPU access.
 */
void s8_surface_sync(S8Texture *t)
{
	int ioctl(int, unsigned long, ...);
	if (t == nil || t->_iosurface == NULL || s8_fd() < 0)
		return;
	struct s8mali_map_surface m = { .id = IOSurfaceGetID(t->_iosurface), .flags = S8MALI_MAP_FLUSH };
	ioctl(s8_fd(), S8MALI_MAP_SURFACE, &m);
}

/*
 * 'w30r' surfaces (10 bits a channel, extended range: launch snapshots and
 * screenshots) are drawn as BGRA8 like every 554 target, but their reader is
 * the CPU: Settings opened purple from such a snapshot (boot mem60; the
 * misread grey f2f2f7 is exactly ff00bb). Convert them once the command
 * buffer is done, and back if the GPU is to use one again. XR10: 384 + 510 c.
 */
#define S8_XR_SURFACES 16
static uint32_t s8_xr_id[S8_XR_SURFACES];       /* now in the 10-bit layout */
static uint32_t s8_xr_gen[S8_XR_SURFACES], s8_xr_count;
/* as in s8mtl_core.m: no pthread.h here */
struct s8_mutex { long sig; char opaque[56]; };
int pthread_mutex_lock(struct s8_mutex *);
int pthread_mutex_unlock(struct s8_mutex *);
static struct s8_mutex s8_xr_lock = { 0x32AAABA7, { 0 } };
uint32_t IOSurfaceGetPixelFormat(void *surface);

static BOOL s8_xr_surface(S8Texture *t)
{
	return t != nil && t->_iosurface != NULL && t->_cpu != NULL && t->_plane == 0 && t->_format == 554 &&
	    t->_rowBytes >= t->_width * 4 && IOSurfaceGetPixelFormat(t->_iosurface) == 0x77333072;
}

/* One band of rows; plain locals, so that the loops become NEON. */
#define S8_XR_BANDS 8
struct s8_xr_job { uint8_t *base; size_t row, w, h; BOOL to10; uint8_t *out; };       /* out: base, or a copy */

static void s8_xr_band(void *ctx, size_t band)
{
	const struct s8_xr_job *j = ctx;
	const size_t w = j->w, y1 = j->h * (band + 1) / S8_XR_BANDS;
	for (size_t y = j->h * band / S8_XR_BANDS; y < y1; y++) {
		uint32_t *p = (uint32_t *)(void *)(j->base + y * j->row);
		uint32_t *restrict o = (uint32_t *)(void *)(j->out + y * j->row);
		if (j->to10) {
			/* 384 + 2 c in each field; no carries: 384 + 510 < 1024 */
			for (size_t x = 0; x < w; x++) {
				uint32_t v = p[x];
				o[x] = 0x18060180u + ((v & 0xff0000) << 5 | (v & 0xff00) << 3 | (v & 0xff) << 1);
			}
		} else {
			for (size_t x = 0; x < w; x++) {
				int32_t v = (int32_t)p[x];
				int32_t r = ((v >> 20) & 0x3ff) - 384, g = ((v >> 10) & 0x3ff) - 384, b = (v & 0x3ff) - 384;
				r = r < 0 ? 0 : r > 510 ? 510 : r;
				g = g < 0 ? 0 : g > 510 ? 510 : g;
				b = b < 0 ? 0 : b > 510 ? 510 : b;
				o[x] = 0xff000000u | (uint32_t)(r >> 1) << 16 | (uint32_t)(g >> 1) << 8 | (uint32_t)(b >> 1);
			}
		}
	}
}

void *dispatch_get_global_queue(long identifier, unsigned long flags);
void dispatch_apply_f(size_t iterations, void *queue, void *context, void (*work)(void *, size_t));

/* Boot async: 45 to 95 ms for a screen on one CPU, a visible stop at every
 * app switch. Now on several, and no cache flush for a CPU reader. */
static void s8_xr_rewrite(S8Texture *t, BOOL to10)
{
	struct s8_xr_job j = { t->_cpu, t->_rowBytes, t->_width, t->_height, to10, t->_cpu };
	s8_surface_sync(t);
	dispatch_apply_f(S8_XR_BANDS, dispatch_get_global_queue(0x21, 0), &j, s8_xr_band);    /* user interactive */
	if (!to10)
		s8_surface_sync(t);
}

/* TO10: T was drawn and its command buffer is done. Else: T is about to be
 * used by the GPU. */
BOOL s8_xr_convert(S8Texture *t, BOOL to10)
{
	static unsigned logged;
	if (!s8_xr_surface(t))
		return NO;
	BOOL done = NO;
	uint32_t id = IOSurfaceGetID(t->_iosurface);
	pthread_mutex_lock(&s8_xr_lock);
	unsigned at = S8_XR_SURFACES, slot = S8_XR_SURFACES;
	for (unsigned i = 0; i < S8_XR_SURFACES; i++) {
		if (s8_xr_id[i] == id)
			at = i;
		else if (s8_xr_id[i] == 0)
			slot = i;
	}
	if (to10 == (at == S8_XR_SURFACES)) {
		static unsigned next;
		uint64_t t0 = s8_now_ns();
		s8_xr_rewrite(t, to10);
		done = YES;
		if (!to10)
			s8_xr_id[at] = 0;
		else {  /* full: forget the oldest, long released snapshots */
			at = slot < S8_XR_SURFACES ? slot : next++ % S8_XR_SURFACES;
			s8_xr_id[at] = id;
			s8_xr_gen[at] = ++s8_xr_count;
		}
		if (logged++ < 40)
			s8_log("MTL surface %u %lux%lu to %s: %llu us", id, (unsigned long)t->_width, (unsigned long)t->_height,
			    to10 ? "10 bits (CPU reader)" : "BGRA8 (GPU again)", (unsigned long long)((s8_now_ns() - t0) / 1000));
	}
	pthread_mutex_unlock(&s8_xr_lock);
	return done;
}

/*
 * A 'w30r' surface in the 10-bit layout that the GPU only samples: a BGRA8 copy
 * of it, and the surface stays as its CPU reader wants it. The screenshot's
 * preview on the screen used to turn the surface back to BGRA8 just before
 * ScreenshotServices saved it (PNGs with red blacks: boots up to demo6).
 * 0: T has to be bound itself.
 */
static uint64_t s8_xr_copy(S8Texture *t)
{
	static unsigned logged;
	uint64_t gpu = 0, size = (uint64_t)t->_rowBytes * t->_height;
	if (!s8_xr_surface(t))
		return 0;
	uint32_t id = IOSurfaceGetID(t->_iosurface);
	pthread_mutex_lock(&s8_xr_lock);
	for (unsigned i = 0; i < S8_XR_SURFACES; i++) {
		if (s8_xr_id[i] != id)
			continue;
		if (t->_shadow.gpu == 0 && s8_mem_alloc(&t->_shadow, size, 256) != 0)
			break;
		if (t->_xrGen != s8_xr_gen[i]) {
			uint64_t t0 = s8_now_ns();
			struct s8_xr_job j = { t->_cpu, t->_rowBytes, t->_width, t->_height, NO, t->_shadow.cpu };
			dispatch_apply_f(S8_XR_BANDS, dispatch_get_global_queue(0x21, 0), &j, s8_xr_band);
			t->_xrGen = s8_xr_gen[i];
			if (logged++ < 40)
				s8_log("MTL surface %u %lux%lu copied to BGRA8 (sampled): %llu us", id, (unsigned long)t->_width,
				    (unsigned long)t->_height, (unsigned long long)((s8_now_ns() - t0) / 1000));
		}
		gpu = t->_shadow.gpu;
		break;
	}
	pthread_mutex_unlock(&s8_xr_lock);
	return gpu;
}

int s8_texture_ref(S8Texture *t, struct s8d_texture *out)
{
	static unsigned logged;
	int ioctl(int, unsigned long, ...);
	if (t == nil)
		return -1;
	s8_xr_convert(t, NO);
	out->width = (uint32_t)t->_width;
	out->height = (uint32_t)t->_height;
	int srgb = 0;
	out->format = s8_astc_block(t->_format, NULL, NULL, &srgb) ? (srgb ? 71 : 70) /* RGBA8 */ : (uint32_t)t->_format;
	out->depth = t->_type == 7 /* MTLTextureType3D */ ? (uint32_t)t->_depth : 1;
	out->row_bytes = (uint32_t)t->_rowBytes;
	out->gpu = t->_gpu;
	/*
	 * Small IOSurfaces the GPU only reads (layer backing stores: the text of
	 * Settings' cells) are copied into GPU memory instead of mapped. The
	 * kernel has 16 surface windows and reuses the least recently mapped:
	 * a command buffer with more surfaces than that had the first ones
	 * remapped before the GPU read them (text appeared, then broke on the
	 * next refresh). Render targets and big surfaces stay mapped.
	 */
	/* boot surf: not better (Settings' text maybe worse), so only with
	 * boot-arg s8surfcopy=1 */
	static int surfcopy = -1;
	if (surfcopy < 0) {
		int sysctlbyname(const char *, void *, size_t *, void *, size_t);
		char *strstr(const char *, const char *);
		char args[1024] = "";
		size_t alen = sizeof(args) - 1;
		surfcopy = sysctlbyname("kern.bootargs", args, &alen, NULL, 0) == 0 && strstr(args, "s8surfcopy=1") != NULL;
	}
	BOOL shadow_surface = surfcopy && out->gpu == 0 && t->_iosurface != NULL && t->_cpu != NULL && t->_rowBytes != 0 &&
	    !(t->_usage & 4 /* MTLTextureUsageRenderTarget */) && t->_rowBytes * t->_height <= (4u << 20);
	if (out->gpu == 0 && t->_iosurface != NULL && !shadow_surface) {
		/* The window stays valid until 16 other surfaces were mapped: map
		 * at bind time, the command buffer runs right after encoding.
		 * The flush (clean+invalidate of the CPU caches over the whole
		 * surface, 17 MB for the screen) is for texels the CPU wrote: a
		 * render target is written by the GPU, and by our CPU clears and
		 * blits, which flush after writing (s8_surface_sync); so once at its
		 * first bind (lines dirtied when the surface was created). */
		BOOL rt = (t->_usage & 4 /* MTLTextureUsageRenderTarget */) != 0;
		uint32_t mflags = rt && t->_gpuClean ? 0 : S8MALI_MAP_FLUSH;
		struct s8mali_map_surface m = { .id = IOSurfaceGetID(t->_iosurface), .flags = mflags };
		uint64_t m0 = s8_now_ns();
		int mrc = s8_fd() < 0 ? -1 : ioctl(s8_fd(), S8MALI_MAP_SURFACE, &m);
		s8_perf.map_ns += s8_now_ns() - m0;
		s8_perf.maps++;
		s8_perf.flushes += mflags != 0;
		if (mrc == 0 && rt)
			t->_gpuClean = YES;
		if (mrc != 0) {
			if (logged++ < 10)
				s8_log("MTL IOSurface %u: no GPU mapping", m.id);
			return -1;
		}
		out->gpu = m.gpu_va;
		void s8_note_surface(uint32_t id);
		s8_note_surface(m.id);
		if (t->_plane != 0 && logged++ < 10)
			s8_log("MTL IOSurface %u plane %lu: plane offsets not handled", m.id, (unsigned long)t->_plane);
		if (m.bytes_per_row)
			out->row_bytes = m.bytes_per_row;
	}
	/*
	 * Linear textures over -newBufferWithBytesNoCopy: buffers live in the
	 * caller's memory, which the GPU cannot see (CoreAnimation's glyph and
	 * icon images: boot tex1 bound them as the null texture). The texels
	 * are copied into GPU memory owned by the texture at every bind.
	 */
	if (out->gpu == 0 && (t->_iosurface == NULL || shadow_surface) && t->_cpu != NULL && t->_rowBytes != 0 &&
	    t->_height != 0) {
		NSUInteger size = t->_rowBytes * t->_height * (t->_depth ? t->_depth : 1);
		/* never past the end of the backing buffer */
		if (t->_parent != nil && [t->_parent isKindOfClass:[S8Buffer class]]) {
			S8Buffer *b = t->_parent;
			NSUInteger off = (NSUInteger)(t->_cpu - (uint8_t *)b->_mem.cpu);
			if (b->_mem.cpu == NULL || off > b->_length)
				size = 0;
			else if (size > b->_length - off)
				size = b->_length - off;
		}
		if (size == 0)
			return -1;
		if (t->_shadow.gpu != 0 && t->_shadowSize < size) {
			s8_mem_free(&t->_shadow);
			t->_shadowSize = 0;
		}
		if (t->_shadow.gpu == 0 && s8_mem_alloc(&t->_shadow, size, 256) == 0) {
			t->_shadowSize = size;
			memset(&t->_settle, 0, sizeof(t->_settle));     /* empty: copy */
		}
		if (t->_shadow.gpu != 0) {
			out->gpu = t->_shadow.gpu;
			/* copied at the commit, if it changed; here only if the list is full */
			if (!s8_shadow_note(t, size)) {
				memcpy(t->_shadow.cpu, t->_cpu, size);
				s8_perf.copy_bytes += size;
			}
		} else if (logged++ < 10) {
			s8_log("MTL texture %lux%lu fmt %lu: no GPU memory for its copy", (unsigned long)t->_width,
			    (unsigned long)t->_height, (unsigned long)t->_format);
		}
	}
	return out->gpu ? 0 : -1;
}

int s8_sampled_ref(S8Texture *t, struct s8d_texture *out)
{
	uint64_t copy = t != nil ? s8_xr_copy(t) : 0;
	if (t != nil)
		t->_xrDirect = copy == 0;
	if (copy == 0)
		return s8_texture_ref(t, out);
	*out = (struct s8d_texture){ .gpu = copy, .width = (uint32_t)t->_width, .height = (uint32_t)t->_height,
	    .row_bytes = (uint32_t)t->_rowBytes, .format = (uint32_t)t->_format, .depth = 1 };
	return 0;
}

@implementation S8DepthStencilState
S8_FORWARDING
@end

@implementation S8RenderPipelineState
- (void)dealloc
{
	s8d_pipeline_free(_gpu);
	[_vertex release];
	[_fragment release];
	[super dealloc];
}
S8_FORWARDING
- (id)device { return _s8device; }
- (id)label { return nil; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (BOOL)supportIndirectCommandBuffers { return NO; }
@end

@implementation S8ComputePipelineState
S8_FORWARDING
- (id)device { return _s8device; }
- (id)label { return nil; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 256; }
- (NSUInteger)threadExecutionWidth { return 4; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
@end
