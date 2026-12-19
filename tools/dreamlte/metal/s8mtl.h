/*
 * S8MaliMetal internals: the Metal objects of the Galaxy S8 Mali driver and
 * the C helpers they share (logging, GPU memory, the /dev/s8mali device).
 *
 * The classes subclass Metal's own private base classes the way Apple's
 * drivers do: _MTLDevice (limits, families, library loading),
 * _MTLCommandQueue / _MTLCommandBuffer (commit, scheduling, completion
 * handlers), _MTLCommandEncoder, _MTLResource, _MTLSamplerState and
 * _MTLDepthStencilState. A driver implements object creation, the encoders'
 * commands and -submitCommandBuffers:count:, which runs the work and
 * reports completion back to the base queue.
 */
#pragma once
#import "sdk/metal_min.h"
#include "../s8mali_ioctl.h"

#include "s8mtl_settle.h"
#include "s8mtl_core.h"
#include "s8mtl_draw.h"

/* Bytes per pixel of a MTLPixelFormat (0 = unknown/compressed). */
#include "s8mtl_astc.h"
unsigned s8_format_bpp(NSUInteger format);
/* Calls a Metal deallocator block (void (^)(void *pointer, NSUInteger length)). */
void s8_call_deallocator(id block, void *pointer, NSUInteger length);

/* Each class logs messages it does not implement (first 400 overall) and
 * hands them to a stand-in that answers nil/0. */
id s8_forward(id self, SEL sel);
#define S8_FORWARDING \
	- (id)forwardingTargetForSelector:(SEL)sel { return s8_forward(self, sel); }

/* ---- objects ---- */

@protocol MTLDevice
@end
@protocol MTLDeviceSPI <MTLDevice>
@end
@protocol MTLCommandQueue
@end
@protocol MTLCommandQueueSPI <MTLCommandQueue>
@end
@protocol MTLCommandBuffer
@end
@protocol MTLCommandBufferSPI <MTLCommandBuffer>
@end
@protocol MTLCommandEncoder
@end
@protocol MTLRenderCommandEncoder <MTLCommandEncoder>
@end
@protocol MTLRenderCommandEncoderSPI <MTLRenderCommandEncoder>
@end
@protocol MTLBlitCommandEncoder <MTLCommandEncoder>
@end
@protocol MTLBlitCommandEncoderSPI <MTLBlitCommandEncoder>
@end
@protocol MTLComputeCommandEncoder <MTLCommandEncoder>
@end
@protocol MTLResource
@end
@protocol MTLResourceSPI <MTLResource>
@end
@protocol MTLBuffer <MTLResource>
@end
@protocol MTLTexture <MTLResource>
@end
@protocol MTLTextureSPI <MTLTexture>
@end
@protocol MTLLibrary
@end
@protocol MTLLibrarySPI <MTLLibrary>
@end
@protocol MTLFunction
@end
@protocol MTLFunctionSPI <MTLFunction>
@end
@protocol MTLRenderPipelineState
@end
@protocol MTLRenderPipelineStateSPI <MTLRenderPipelineState>
@end
@protocol MTLComputePipelineState
@end
@protocol MTLHeap
@end

@interface S8MaliDevice : _MTLDevice <MTLDeviceSPI> {
@public
	unsigned int _s8port;
}
- (instancetype)initWithAcceleratorPort:(unsigned int)port;
@end

@interface S8CommandQueue : _MTLCommandQueue <MTLCommandQueueSPI> {
	id _s8device;
	id _completionQueue;
	void *_completion;      /* dispatch_queue_t for completions */
}
- (instancetype)initWithS8Device:(id)device;
@end

@interface S8Buffer : _MTLResource <MTLBuffer> {
@public
	id _s8device;
	s8_mem _mem;
	NSUInteger _length;
	NSUInteger _options;
	id _deallocator;        /* NoCopy buffers: the caller's memory */
	void *_nocopy;
}
- (instancetype)initWithDevice:(id)device length:(NSUInteger)length options:(NSUInteger)options;
- (instancetype)initWithDevice:(id)device bytesNoCopy:(void *)p length:(NSUInteger)length
    options:(NSUInteger)options deallocator:(id)dealloc;
@end

@interface S8Texture : _MTLResource <MTLTextureSPI> {
@public
	id _s8device;
	NSUInteger _width, _height, _depth, _format, _type, _usage, _levels, _arrayLength, _storage;
	NSUInteger _rowBytes;
	uint8_t *_cpu;          /* level 0 */
	uint64_t _gpu;          /* 0: not GPU-visible (IOSurface, stage 2) */
	s8_mem _mem;
	void *_iosurface;       /* IOSurfaceRef, retained */
	NSUInteger _plane;
	id _parent;             /* texture views share their parent's memory */
	s8_mem _shadow;         /* GPU copy of texels the GPU cannot see (NoCopy buffers) */
	NSUInteger _shadowSize;
	struct s8_settle _settle;       /* what _shadow holds */
	uint32_t _xrGen;        /* 'w30r' surface: which picture _shadow holds as BGRA8, 0 none */
	BOOL _xrDirect, _xrBack; /* 'w30r' surface bound itself, not its copy; to 10 bits after this run */
	BOOL _gpuClean;         /* render target: CPU caches already cleaned over it */
}
- (instancetype)initWithDevice:(id)device descriptor:(id)desc;
- (instancetype)initWithDevice:(id)device descriptor:(id)desc iosurface:(void *)surface plane:(NSUInteger)plane;
- (instancetype)initWithDevice:(id)device descriptor:(id)desc buffer:(S8Buffer *)buffer
    offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr;
- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
    withBytes:(const void *)bytes bytesPerRow:(NSUInteger)bpr bytesPerImage:(NSUInteger)bpi;
@end

/* A heap is bookkeeping only: each resource made from it gets its own GPU
 * memory (SpringBoard aborts when newHeapWithDescriptor: answers nil,
 * boot 51). */
@interface S8Heap : _MTLObjectWithLabel <MTLHeap> {
@public
	id _s8device;
	NSUInteger _size, _used, _storage, _cpuCache, _hazard, _type;
}
- (instancetype)initWithDevice:(id)device descriptor:(id)desc;
@end

@interface S8SamplerState : _MTLSamplerState {
@public
	struct s8d_sampler _s8;
}
@end

/* The GPU view of a texture for the draw path (IOSurfaces are mapped into
 * a GPU window first). 0 when it has no GPU memory. */
int s8_texture_ref(S8Texture *t, struct s8d_texture *out);
int s8_sampled_ref(S8Texture *t, struct s8d_texture *out);      /* not for render targets */

@interface S8DepthStencilState : _MTLDepthStencilState
@end

@interface S8Library : _MTLObjectWithLabel <MTLLibrarySPI> {
	id _s8device;
	unsigned _nfuncs;
	struct { char name[64]; uint8_t type; } *_funcs;      /* from the metallib */
}
- (instancetype)initWithDevice:(id)device path:(const char *)path;
- (instancetype)initWithDevice:(id)device bytes:(const uint8_t *)d length:(size_t)len what:(const char *)what;
@end

@interface S8Function : _MTLObjectWithLabel <MTLFunctionSPI> {
@public
	id _s8device;
	id _name;               /* NSString */
	NSUInteger _type;
	char _constants[2048];  /* function constants, "name=0xbits;...;@index=0xbits..." */
}
@end

@interface S8RenderPipelineState : NSObject <MTLRenderPipelineStateSPI> {
@public
	id _s8device;
	id _vertex, _fragment;  /* S8Function */
	NSUInteger _colorFormat;
	BOOL _blending;
	unsigned _id;
	struct s8d_pipeline *_gpu;      /* NULL: draws with it are skipped */
}
@end

/* One recorded pass: render passes run on the GPU (s8mtl_draw.c), blits
 * on the CPU. */
struct s8_pass {
	int kind;               /* 1 render, 2 blit copy buffer, 3 blit copy texture,
				 * 4 CPU rescale of a 'w30r' surface (VideoToolbox kernel),
				 * 5 blit buffer to texture: size, dstOff = bytes per row, image */
	int gpu;                /* render: s8d pass index, -1 none */
	id target;              /* S8Texture, retained */
	NSUInteger load;
	MTLClearColor clear;
	unsigned draws, pipelines;
	id src, dst;            /* blits, retained */
	NSUInteger srcOff, dstOff, size;
	MTLOrigin so, dO;
	MTLSize sz;
	NSUInteger slice, level;
};

@interface S8CommandBuffer : _MTLCommandBuffer <MTLCommandBufferSPI> {
@public
	id _s8device;
	struct s8_pass *_passes;
	unsigned _npasses, _cap;
	struct s8d_cmdbuf *_draw;
	uint64_t _born;                 /* creation time (MTL perf) */
	id *_held;                      /* what the GPU will use, until completed */
	unsigned _nheld, _heldCap;
}
- (void)s8_hold:(id)object;
- (unsigned)s8_newPass;
- (struct s8_pass *)s8_pass:(unsigned)index;
- (struct s8d_cmdbuf *)s8_draw;
- (void)s8_prepare;
- (void)s8_execute;
@end

@interface S8RenderEncoder : _MTLCommandEncoder <MTLRenderCommandEncoderSPI> {
	unsigned _pass;         /* index: the pass array may move */
	S8CommandBuffer *_cb;
	NSUInteger _cull, _winding;
	id _buffers[2][S8D_MAX_BUFFERS];        /* bound per stage, not retained */
}
- (instancetype)initWithCommandBuffer:(S8CommandBuffer *)cb descriptor:(id)desc;
- (void)s8_buffer:(unsigned)stage index:(NSUInteger)i buffer:(id)b offset:(NSUInteger)o;
@end

@interface S8BlitEncoder : _MTLCommandEncoder <MTLBlitCommandEncoderSPI> {
	S8CommandBuffer *_cb;
}
- (instancetype)initWithS8CommandBuffer:(S8CommandBuffer *)cb;
@end

#define S8_CS_SLOTS 8
@interface S8ComputeEncoder : _MTLCommandEncoder <MTLComputeCommandEncoder> {
	id _pipeline;           /* S8ComputePipelineState, not retained (dispatch log) */
	S8CommandBuffer *_cb;   /* not retained, as in the other encoders */
	/* bindings since the last dispatch, for the VideoToolbox dispatch log (retained) */
	id _tex[S8_CS_SLOTS], _buf[S8_CS_SLOTS];
	NSUInteger _bufOff[S8_CS_SLOTS], _bytesLen[S8_CS_SLOTS];
	uint8_t _bytes[S8_CS_SLOTS][64];
}
@end

@interface S8ComputePipelineState : NSObject <MTLComputePipelineState> {
@public
	id _s8device;
	char _name[48];         /* the kernel's function name */
	char _constants[512];   /* its function constants (S8Function), for the log */
}
@end

/* Cleans and invalidates the CPU caches over a texture IOSurface (s8mtl_resources.m). */
void s8_surface_sync(S8Texture *t);
