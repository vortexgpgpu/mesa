/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vortexpipe internal state.
 *
 * vortexpipe is a thin driver layered on llvmpipe: it owns the
 * llvmpipe pipe_screen / pipe_context and overrides just the few
 * entry points it specializes (context creation + the compute
 * hooks). Rather than a full decorator -- which would mean ~140
 * forwarding thunks for the pipe_screen/pipe_context vtables --
 * vortexpipe patches the entry points it overrides in place and
 * keeps its side state in a pointer-keyed registry. Patching the
 * vtable is legitimate here: vortexpipe created (and therefore
 * owns) the llvmpipe base.
 */

#ifndef VP_PRIVATE_H
#define VP_PRIVATE_H

#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "pipe/p_screen.h"
#include "pipe/p_context.h"
#include "pipe/p_state.h"      /* struct pipe_vertex_buffer (stored by value) */

#include "vortex2.h"

/* The TFU rate bits, 0 on headers from before them: such a device reports its
 * TFU slower than the divider and the square-root unit. */
#ifdef VX_ISA_TFU_RCP_FAST
#define VP_ISA_TFU_RCP_FAST VX_ISA_TFU_RCP_FAST
#else
#define VP_ISA_TFU_RCP_FAST 0
#endif
#ifdef VX_ISA_TFU_RSQRT_FAST
#define VP_ISA_TFU_RSQRT_FAST VX_ISA_TFU_RSQRT_FAST
#else
#define VP_ISA_TFU_RSQRT_FAST 0
#endif
/* The TEX unit's optional decoders, a caps query rather than a misa bit:
 * misa ext bits 27 and 28 are Zfinx and Zdinx. The values are the Vortex
 * runtime's (vortex2.h); a build against a vortex2.h without the query uses
 * the same values and still asks, and a runtime that does not know it refuses
 * it, which reads as no decoder. A vortex2.h that defines them must agree. */
#ifndef VX_CAPS_TEX_FEATURES
#define VX_CAPS_TEX_FEATURES 0x1B
#elif VX_CAPS_TEX_FEATURES != 0x1B
#error "vortex2.h assigns VX_CAPS_TEX_FEATURES another id than vortexpipe's 0x1B"
#endif
#ifndef VX_TEX_FEATURE_FMT_UNORM
#define VX_TEX_FEATURE_FMT_UNORM (1ull << 0)   /* RGB10A2 and RGBA16 unorm */
#elif VX_TEX_FEATURE_FMT_UNORM != (1ull << 0)
#error "vortex2.h assigns VX_TEX_FEATURE_FMT_UNORM another bit than vortexpipe's bit 0"
#endif
#include "VX_types.h"           /* VX_TEX_LOD_MAX */
#include "vp_nir_to_llvm.h"      /* struct vp_vs_layout */
#include "gfx_fs_desc_abi.h"     /* GFX_OM_MAX_RT */
#include "gallivm/lp_bld_jit_types.h" /* struct lp_jit_texture */

/* vp_raster.cpp is C++; the declarations below are defined in C translation
 * units, so their linkage has to be spelled out or the C++ caller looks for a
 * mangled symbol that does not exist. */
#ifdef __cplusplus
extern "C" {
#endif

/* Per-screen vortexpipe state, keyed by the llvmpipe pipe_screen *. */
struct vp_screen {
   vx_device_h dev;                       /* Vortex device, or NULL */
   struct pipe_context *(*lp_context_create)(struct pipe_screen *,
                                             void *priv, unsigned flags);
   void (*lp_screen_destroy)(struct pipe_screen *);
   const char *(*lp_screen_get_name)(struct pipe_screen *);
   char *(*lp_finalize_nir)(struct pipe_screen *, struct nir_shader *nir);
   bool (*lp_is_format_supported)(struct pipe_screen *, enum pipe_format,
                                  enum pipe_texture_target, unsigned sample_count,
                                  unsigned storage_sample_count, unsigned usage);
   /* Lazy-formatted device-name override returned by vp_screen_get_name;
    * cached so the pointer Vulkan reads stays valid for the screen's life.
    * Sized to comfortably hold "vortexpipe (Vortex on <llvmpipe name>)". */
   char name_str[128];

   /* Device-side copies of finalized compute shaders, keyed by the NIR
    * llvmpipe kept. Subgroup lowering bakes in a width, and the two consumers
    * of a finalized shader need different ones: llvmpipe executes at its own
    * vector width, the device at a warp. One shader object cannot carry both,
    * so the device gets its own copy lowered for the warp. */
   struct hash_table *dev_nir;
   /* Finalized shaders the device cannot run because they may hold more RTU
    * traces open at once than a warp can (vp_nir_rtu_traces_open), each with
    * its enum vp_cpu_reason. */
   struct hash_table *rtu_refused_nir;
   simple_mtx_t       dev_nir_lock;

   /* Device caps cached at screen open. Used by the launch + draw paths
    * to refuse workloads the hardware can't run as one CTA, and to gate
    * the fixed-function graphics paths on the corresponding ISA bits.
    *
    * hw_max_block_size = hw_num_threads * hw_num_warps. KMU's block_size
    * DCR is sized to address one CTA's threads (CTA_TID_WIDTH+1 bits);
    * larger values truncate, producing empty-tmask warps that the
    * device rejects (an invalid-request-mask fault).
    *
    * has_tex / has_raster / has_om gate vp_raster_draw and the texture
    * upload path on the ISA extensions actually present. A device built
    * without them must take the llvmpipe fallback rather than emitting
    * vx_tex / vx_rast / vx_om instructions that will trap on decode. */
   uint32_t hw_num_threads;
   uint32_t hw_num_warps;
   uint32_t hw_num_clusters;
   uint32_t hw_max_block_size;
   uint64_t hw_lmem_size;      /* a core's local memory, the most one CTA takes */
   uint64_t hw_isa_flags;
   bool     has_tex;
   bool     has_raster;
   bool     has_om;
   uint32_t hw_rtu_trace_depth; /* VX_CAPS_RTU_TRACE_DEPTH: open traces per warp */
   bool     has_rtu;       /* VX_ISA_EXT_RTU: HW ray-tracing unit present.
                            * Gates the HW RT path (ray-query / trace-ray
                            * lowered to vx_rt_ ops) vs lavapipe's SW BVH
                            * walk. */
   bool     has_om_srgb;   /* VX_ISA_EXT_OM_SRGB: the merger blends an SRGB8A8
                            * attachment itself (decode, blend, encode). */
   bool     has_tex_fmt;   /* VX_ISA_EXT_TEX_FMT: the TEX unit decodes BC1-7,
                            * half/packed float, sRGB, snorm and packed 16-bit
                            * formats in the canonical layout (in place). */
   bool     has_tex_desc;  /* VX_ISA_EXT_TEX_DESC: a vx_tex may name its texture
                            * by descriptor address (any stage, bindless). */
   bool     has_tex_desc_cmp; /* VX_ISA_EXT_TEX_DESC_CMP: a vx_tex_cmp may name
                            * the warp's descriptor too, which then carries the
                            * compare function (descriptor-mode depth compare). */
   bool     has_zacas;     /* VX_ISA_EXT_ZACAS: compare-and-swap is one AMO. */
   bool     has_geom;      /* VX_ISA_EXT_GEOM: the rasterizer sets up a pass's
                            * primitives itself from its pipe_arg_t
                            * (VX_DCR_GEOM_ARG), in place of the SIMT setup and
                            * binning launches. VORTEXPIPE_NO_GEOM (set) keeps the
                            * SIMT front end on such a device. */
   bool     has_int64_atomics; /* every 64-bit integer atomic is one AMO */
   bool     cp_indirect;   /* VX_CAPS_CP_INDIRECT: the command processor reads
                            * launch grids and predicates from device memory. */

   /* Device buffers that outlive the dispatch that first needed them, keyed by
    * the host allocation they mirror. Without this a resource is allocated,
    * uploaded and freed per dispatch -- per draw on the graphics path -- so an
    * unchanged vertex buffer is re-uploaded every frame and a resource's device
    * address moves between dispatches.
    *
    * Entries are removed from resource_destroy. A host allocation can be freed
    * and a later one can land at the same address, so a table keyed on a raw
    * pointer without eviction would serve a stale device buffer for a different
    * resource -- this driver has already been bitten by pointer recycling
    * aliasing a driver-side cache. */
   struct vp_resident *resident;
   unsigned            n_resident;
   unsigned            resident_cap;
   simple_mtx_t        resident_lock;
   /* A zero-filled device buffer of VP_ZERO_CBUF_BYTES that a kernel's unbound
    * constant-buffer slots point at, created on first use: a read through an
    * unbound slot returns 0, as llvmpipe's does, instead of reading address 0. */
   simple_mtx_t        zero_cbuf_lock;
   vx_buffer_h         zero_cbuf;
   uint64_t            zero_cbuf_dev;
   /* Mapped allocations are imported into the device address space rather
    * than mirrored (VX_MEM_IMPORT_HOST). Cleared when the backend cannot
    * import, or by VORTEXPIPE_NO_IMPORT, which leaves every entry a mirror.
    * Cleared under resident_lock and read without it, so accessed atomically. */
   bool                import_host;
   /* Sparse resources are the device's own reservations (VX_MEM_SPARSE), their
    * tiles mapped by its MMU, instead of imports of llvmpipe's reservations. */
   bool                sparse_vm;
   /* Resources created without application memory that this screen backed
    * with an allocation of its own, so that they can be imported too. */
   struct hash_table  *owned_mem;
   /* Sampled textures' packed copies (struct vp_tex_mirror), under the same
    * lock as `resident`: a pack is not a verbatim copy of its host bytes, so it
    * cannot share that table, but it goes stale through the same host writes
    * and through every device write to its bytes. */
   struct vp_tex_mirror *tex_mirror;
   unsigned              n_tex_mirror;
   unsigned              tex_mirror_cap;
   void (*lp_resource_destroy)(struct pipe_screen *, struct pipe_resource *);
   struct pipe_resource *(*lp_resource_create)(struct pipe_screen *,
                                               const struct pipe_resource *);
   /* The device memory lavapipe allocates (VkDeviceMemory) and where it is
    * mapped: the ranges a buffer device address can point into. A device
    * shader dereferencing one reaches it through the translation table
    * vp_launch builds from these (see vp_screen_mem_ranges). */
   struct vp_mem_alloc  *mem;
   unsigned              n_mem;
   unsigned              mem_cap;
   simple_mtx_t          mem_lock;
   struct pipe_memory_allocation *(*lp_allocate_memory)(struct pipe_screen *, uint64_t);
   struct pipe_memory_allocation *(*lp_allocate_memory_fd)(struct pipe_screen *, uint64_t,
                                                           int *, bool);
   bool (*lp_import_memory_fd)(struct pipe_screen *, int,
                               struct pipe_memory_allocation **, uint64_t *, bool);
   void (*lp_free_memory)(struct pipe_screen *, struct pipe_memory_allocation *);
   void (*lp_free_memory_fd)(struct pipe_screen *, struct pipe_memory_allocation *);
   void *(*lp_map_memory)(struct pipe_screen *, struct pipe_memory_allocation *);
   void (*lp_unmap_memory)(struct pipe_screen *, struct pipe_memory_allocation *);
   /* Sparse resources (struct vp_sparse_res), under mem_lock: their reserved
    * ranges are device memory in place, like an allocation. */
   struct vp_sparse_res *sparse;
   unsigned              n_sparse;
   unsigned              sparse_cap;
   struct pipe_resource *(*lp_resource_create_unbacked)(struct pipe_screen *,
                                                        const struct pipe_resource *,
                                                        uint64_t *);
   bool (*lp_resource_bind_backing)(struct pipe_screen *, struct pipe_resource *,
                                    struct pipe_memory_allocation *, uint64_t fd_offset,
                                    uint64_t size, uint64_t offset);
};

/* A sparse resource: llvmpipe's reservation of its whole virtual range, whose
 * pages each bind remaps to the bound memory, and for a texture the residency
 * the device reads, in llvmpipe's format (one bit per 64 KiB of the range).
 * The device reaches both through the same imports as an allocation, so a bind
 * is visible to the next device operation without any device work. */
struct vp_sparse_res {
   const struct pipe_resource *res;
   const uint8_t              *host;
   uint32_t                    size;
   uint32_t                   *bitmap;        /* page aligned; NULL for a buffer */
   uint32_t                    bitmap_bytes;  /* whole pages */
   vx_buffer_h                 vbuf;          /* the device's reservation (sparse_vm) */
};

/* What keeping the device's view of resource memory costs the host, counted
 * over the process: resource bytes copied to and from the device, bytes
 * converted texel by texel on the host, synchronous queue drains, and render
 * target planes loaded or stored. Reported on the VORTEXPIPE_ATTRIB line. */
struct vp_xfer_stats {
   uint64_t up_bytes;
   uint64_t down_bytes;
   uint64_t conv_bytes;
   uint64_t finishes;
   uint64_t plane_syncs;
};
extern struct vp_xfer_stats vp_xfer;
#define VP_XFER_ADD(field, n) p_atomic_add(&vp_xfer.field, (uint64_t)(n))

static inline vx_result_t
vp_queue_finish(vx_queue_h q)
{
   VP_XFER_ADD(finishes, 1);
   return vx_queue_finish(q, VX_TIMEOUT_INFINITE);
}

/* Dirt is tracked in pages of this many bytes, so a request uploads only the
 * part of an entry it reaches that the host has changed. */
#define VP_RESIDENT_PAGE 4096u
/* A mirrored range keeps its host address's offset within this many bytes on
 * the device too, so a field naturally aligned on the host is naturally aligned
 * in the copy (a 64-bit access on rv64 is a single, aligned load or store). */
#define VP_RESIDENT_ALIGN 64u

/* One host allocation's device-resident mirror. `host_base`/`size` describe the
 * host range it stands for, so a descriptor pointing anywhere inside that range
 * resolves to this entry at the matching offset. */
struct vp_resident {
   const uint8_t *host_base;
   uint32_t       size;
   vx_buffer_h    buf;
   /* host_base's offset in buf: 0 for an import, host_base % VP_RESIDENT_ALIGN
    * for a mirror. dev_addr already includes it; a buffer offset adds it. */
   uint32_t       pad;
   uint64_t       dev_addr;
   /* The buffer is the host allocation itself, imported into the device
    * address space: there is one copy, so nothing is ever uploaded or read
    * back, and `dirty` is unused. */
   bool           alias;
   /* One bit per VP_RESIDENT_PAGE: the host bytes have changed since that
    * page of the device copy was last written. Starts all set and is cleared
    * only by an upload, so every path that has not been taught to invalidate
    * errs towards re-uploading rather than towards serving stale data. */
   uint32_t      *dirty;
};

/* A device copy of a sampled texture, the whole mip chain (and every layer) in a
 * packed layout: the TEX unit's pack, which the device builds from the texture
 * where it lives, or the host upload of one outside device-visible memory. Keyed on the resource and
 * the VX format it holds; `host_base`/`size` is the resource's host range, which
 * host writes and device writes mark stale. */
struct vp_tex_mirror {
   struct pipe_resource *res;
   uint32_t              vx_format;
   /* The format the texels are read as: a view may reinterpret its resource,
    * and two source formats can decode to the same device format. */
   enum pipe_format      src_format;
   const uint8_t        *host_base;
   uint32_t              size;
   vx_buffer_h           buf;
   uint64_t              dev_addr;
   uint32_t              mip_off[VX_TEX_LOD_MAX + 1];
   uint32_t              layer_stride;
   bool                  dirty;
};

/* Copy out the clean mirror of `res` converted to `vx_format`. False when there
 * is none or it is stale, and the caller must upload and vp_screen_tex_mirror_put. */
bool vp_screen_tex_mirror_get(struct pipe_screen *screen, struct pipe_resource *res,
                              uint32_t vx_format, enum pipe_format src_format,
                              struct vp_tex_mirror *out);

/* Record a freshly uploaded mirror, taking ownership of its buffer and releasing
 * the one it replaces. */
bool vp_screen_tex_mirror_put(struct pipe_screen *screen,
                              const struct vp_tex_mirror *m);

/* The host bytes `pres` owns, for either a buffer or a texture. False when the
 * range cannot be determined, and the resource must then be treated as holding
 * nothing resident. */
bool vp_resource_host_range(struct pipe_resource *pres, const uint8_t **out_base,
                            uint32_t *out_size);

/* VX texel format decoding an image's memory as stored (0 if none), and the one
 * of the view behind an image descriptor (struct lp_descriptor). */
uint32_t vp_vx_image_format(enum pipe_format pf);
uint32_t vp_desc_image_vx_format(const void *desc);
/* An image descriptor's backing size, and the stamp of its format into the
 * function-table slot of the device copy (read by typeless image loads). */
uint32_t vp_desc_image_bytes(const void *desc);
void vp_desc_image_stamp_format(void *desc);
/* The bytes of host memory a storage-image descriptor's device copy covers:
 * vp_desc_image_bytes from its base, bounded by the mapped allocation or sparse
 * reservation that holds the base; 0 when none does. */
uint32_t vp_screen_image_bytes(struct pipe_screen *screen, const void *desc);
/* Make a device copy of an image descriptor whose base no memory holds the null
 * image a descriptor set holds: no base, no extent. */
void vp_desc_image_null(void *desc);

/* Device address for `bytes` of host memory at `host`, allocating and recording
 * a resident buffer on first use. Returns 0 on failure. `out_buf` receives the
 * device buffer the range lives in (owned by the screen, not the caller) and
 * `out_off` the byte offset of `host` within it. */
/* One mapped device-memory allocation (see struct vp_screen::mem). */
struct vp_mem_alloc {
   struct pipe_memory_allocation *pmem;
   uint64_t                       size;
   const uint8_t                 *host;   /* NULL while unmapped */
};

/* A host range a buffer device address can point into. */
struct vp_mem_range {
   const uint8_t *host;
   uint32_t       size;
};

/* Snapshot of the mapped device-memory ranges and sparse buffers' reservations,
 * sorted by host address. Returns the count, or -1 when `cap` is too small; NULL
 * `out` asks for the count. */
int vp_screen_mem_ranges(struct pipe_screen *screen, struct vp_mem_range *out,
                         unsigned cap);

/* Does `host` lie in a mapped device-memory allocation? */
bool vp_screen_host_mapped(struct pipe_screen *screen, const void *host);

/* The bytes from `host` to the end of the mapped allocation or sparse
 * reservation that holds it; 0 when none does. */
uint64_t vp_screen_host_extent(struct pipe_screen *screen, const void *host);
/* Does all of [host, host+bytes) lie in one mapped device-memory allocation? */
bool vp_screen_range_mapped(struct pipe_screen *screen, const void *host, uint64_t bytes);

/* Are sparse resources the device's own reservations, mapped by its MMU? Only
 * shader accesses are translated then, never a fixed-function unit's. */
bool vp_screen_sparse_vm(struct pipe_screen *screen);
/* Does all of [host, host+bytes) lie in one sparse resource's reservation? */
bool vp_screen_range_sparse(struct pipe_screen *screen, const void *host, uint64_t bytes);

/* The device copy of the host range [host, host+bytes): its resident buffer
 * (borrowed from the screen) and the range's offset in it. A range inside a
 * mapped device-memory allocation resolves to that whole allocation's entry, so
 * two ranges of one allocation share one device copy and resolving one never
 * releases a buffer another was handed. */
uint64_t vp_screen_resident_addr(struct pipe_screen *screen, const void *host,
                                 uint32_t bytes, vx_buffer_h *out_buf,
                                 uint32_t *out_off);

/* Whether mapped allocations are imported into the device address space. */
bool vp_screen_imports(struct pipe_screen *screen);

/* The largest constant buffer llvmpipe binds (its zero buffer's size). */
#define VP_ZERO_CBUF_BYTES 65536u

/* Device address of the screen's zero-filled constant buffer, its contents
 * enqueued on `q` when it is created; 0 on failure. */
uint64_t vp_screen_zero_cbuf(struct pipe_screen *screen, vx_queue_h q);

/* Whether the device copy of [host, host+bytes) is the host memory itself, so
 * a device write needs no read-back. */
bool vp_screen_resident_shared(struct pipe_screen *screen, const void *host,
                               uint32_t bytes);

/* Enqueue on `q` the upload of every page of [host, host+bytes) the host has
 * changed since its device copy was written, and record those pages clean. The
 * host bytes are read when the queue runs them. */
bool vp_screen_resident_upload(struct pipe_screen *screen, vx_queue_h q,
                               const void *host, uint32_t bytes);

/* vp_screen_resident_upload on a queue of its own, run to completion: the device
 * copy of [host, host+bytes) holds the host's bytes on return. Nothing moves
 * when no page of the range is stale. */
bool vp_screen_resident_sync(struct pipe_screen *screen, const void *host,
                             uint32_t bytes);

/* Complete the device copy of an image descriptor (struct lp_descriptor) at
 * `desc`, whose function table still holds the view's static state: a view of
 * a sparse texture gets its residency bitmap's device address, its origin in
 * the resource and its tile shape (gfx_sparse_t, at the descriptor's residency
 * pointer), uploaded on `q` when mirrored; any other view gets a zero bitmap,
 * which the device reads as fully resident and linearly addressed. *bytes is
 * raised to the span of the view's tiles. False for a sparse view the device
 * cannot address. */
bool vp_screen_image_sparse(struct pipe_screen *screen, vx_queue_h q, void *desc,
                            uint32_t *bytes);

/* The device address of sparse texture `res`'s residency bitmap (in sync with
 * the host's), and its tile shape. 0 when it has none the device can read. */
uint64_t vp_screen_sparse_residency(struct pipe_screen *screen, struct pipe_resource *res,
                                    uint32_t *shape);

/* Whether `desc` (struct lp_descriptor) is an image view of a sparse texture.
 * A texel buffer on a sparse buffer is not: the buffer is linear. */
bool vp_desc_sparse_texture(const void *desc);

/* The tile shape (gfx_sparse_t::shape) of a sparse texture of `fmt` and
 * `target`, VP_SPARSE_UNADDRESSABLE for a layout the device does not address. */
#define VP_SPARSE_UNADDRESSABLE UINT32_MAX
uint32_t vp_sparse_tile_shape(enum pipe_format fmt, enum pipe_texture_target target,
                              unsigned samples);

/* Whether the device addresses a `layers`-layer view of `view_target` over a
 * sparse texture of `res_target`. A 2D or 2D-array view of a 3D texture steps
 * its layers through the slices' tiles only as far as one slice; one of several
 * layers, which Vulkan does not allow on a sparse image
 * (VUID-VkImageCreateInfo-flags-09403), is not addressed. */
bool vp_sparse_view_layers_addressable(enum pipe_texture_target res_target,
                                       enum pipe_texture_target view_target,
                                       uint32_t layers);

/* Whether a level of `w_blocks` x `h_blocks` blocks, rows `row_stride` apart,
 * tiled as `shape`, keeps every texel where linear addressing puts it. */
bool vp_sparse_level_linear(uint32_t shape, uint32_t w_blocks, uint32_t h_blocks,
                            uint64_t row_stride);

/* The tile shape of the sparse texture behind the view `desc`, or
 * VP_SPARSE_UNADDRESSABLE for one the device does not address or whose
 * residency the screen does not hold. */
uint32_t vp_screen_sparse_view_shape(struct pipe_screen *screen, const void *desc);

/* The device wrote [host, host+bytes) where it lives: every texture copy built
 * from those bytes is out of date. The range's own device copy is not. */
void vp_screen_tex_mirror_stale(struct pipe_screen *screen, const void *host,
                                uint32_t bytes);


/* Mark every resident range overlapping [host, host+bytes) as needing a fresh
 * upload. */
void vp_screen_resident_dirty(struct pipe_screen *screen, const void *host,
                              uint32_t bytes);

/* Mark every resident range dirty. Used when work runs on llvmpipe: it writes
 * host allocations directly, and nothing reports which ones, so the only sound
 * answer is to distrust all of them. */
void vp_screen_resident_dirty_all(struct pipe_screen *screen);
void vp_screen_resident_dirty_mapped(struct pipe_screen *screen);

/* True when the device carries the ray-tracing unit, which decides whether an
 * acceleration structure is transcoded to the RTU scene format or copied. */
bool vp_screen_has_rtu(struct pipe_screen *screen);

/* Acceleration-structure relocation, shared by the dispatch and the draw. A
 * BVH holds absolute links to the structures below it, so it cannot be handed
 * to the device as host bytes or as a plain copy -- the links are rewritten as
 * each one is brought across. The context owns every buffer and staging blob
 * that takes, all of which the asynchronous uploads still read, so vp_as_end
 * belongs after vx_queue_finish and nowhere earlier. */
struct vp_as_ctx;
struct vp_as_ctx *vp_as_begin(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q,
                             bool has_rtu);
uint64_t vp_as_relocate(struct vp_as_ctx *c, uint64_t tlas_host);
bool vp_as_ok(const struct vp_as_ctx *c);
void vp_as_end(struct vp_as_ctx *c);

/* The leading bytes of the build's IR header the encode reads: its active leaf
 * and box-node counts. */
#define VP_IR_HEADER_BYTES 32u

/* Bytes of the build IR the encode of `info` reads. */
struct pipe_accel_encode_info;
uint32_t vp_as_ir_bytes(const struct pipe_accel_encode_info *info);

/* For each of a TLAS's `slots` instance slots, the device address of the RTU
 * scene of the BLAS lavapipe's instance node names, 0 for a null instance or
 * an empty BLAS; every BLAS named is made resident and current on `q`. */
bool vp_as_blas_scenes(struct pipe_screen *screen, vx_queue_h q, const void *tlas_host,
                       uint32_t slots, uint64_t *out);

/* One counting query: its type, and the device counters at its begin and the
 * difference at its end, which is folded into llvmpipe's own result once its
 * counts are final. dev_ok is false when the begin snapshot could not be read:
 * the query then reports llvmpipe's counts alone. */
struct vp_counting_query {
   struct pipe_query *q;
   unsigned           type;
   unsigned           index;
   uint64_t           start[GFX_QC_COUNT];
   uint64_t           delta[GFX_QC_COUNT];
   bool               dev_ok;
   bool               pending;
};

/* A compiled compute state: llvmpipe's cso plus the Vortex kernel
 * image. vortexpipe's create_compute_state returns one of these
 * (not the raw llvmpipe cso); bind/delete unwrap it. The descriptor
 * table (vp_desc, from vp_nir_to_llvm.h) is discovered by scanning
 * the NIR and drives vp_launch_grid's descriptor-buffer relocation. */
/* What makes two compilations of one fragment shader differ. Routing decides
 * which kernel wrapper the translator emits and whether the merge is a call or
 * an OM-aperture store, so it cannot be a runtime argument; the sample count
 * will select the multisample fragment path the same way. Everything else the
 * translator reads is a property of the NIR and so is invariant across
 * variants. Keep this minimal -- every dimension multiplies compile time and
 * device residency churn. */
struct vp_fs_variant_key {
   struct vp_sw_routing routing;
   unsigned             samples;   /* 1, or the pass' sample count */
   /* One bit per render target: set when that attachment's format wants its
    * blue channel in the low byte. A mask rather than a flag because the set
    * may mix formats that disagree, and it is still one scalar to compare. */
   uint8_t              bgra_mask;
   /* One bit per render target: set when the attachment is a wide format
    * (VX_OM_COLOR_FORMAT_R16F and above), which the variant hands to the merger
    * as raw output lanes instead of a packed word. */
   uint8_t              wide_mask;
   /* One bit per render target: set when the attachment is sRGB and merges on
    * the fixed-function merger, which stores it as A8R8G8B8 bytes the shader
    * has already encoded. */
   uint8_t              srgb_mask;
   /* Per render target: the VX_OM_COLOR_FORMAT_* of an integer attachment the
    * fixed-function merger stores, which the variant packs from its raw output
    * lanes into the merger's byte format; 0 for any other attachment. */
   uint8_t              int_fmt[GFX_OM_MAX_RT];
   /* How the fragment depth is formed for the depth attachment (VP_FS_Z_*). */
   uint8_t              zfmt;
   /* Multisample coverage modifiers (VP_FS_MS_*); alpha-to-coverage and
    * alpha-to-one apply at one sample too, sample-rate shading only above it. */
   uint8_t              ms_flags;
   /* Per render target: 1 + the VX_OM_COLOR_FORMAT_* the software merger is
    * built for, 0 for an attachment it is not built for (vp_fs_key_make). */
   uint8_t              om_fmt[GFX_OM_MAX_RT];
   /* The colour outputs the variant exports (vp_fs_draw_colors): one past the
    * draw's last bound attachment, capped by the shader's own count. An output
    * at or beyond it has no attachment and is discarded -- stored to scratch,
    * never exported. 1..GFX_OM_MAX_RT. */
   uint8_t              color_limit;
};

/* One compiled fragment shader: its image, and the device residency handles
 * that image holds while it occupies the fixed FS address. */
struct vp_fs_variant {
   struct vp_fs_variant_key key;
   void       *vxbin;
   size_t      vxbin_size;
   vx_module_h vx_module;
   vx_kernel_h vx_kernel;
};

/* Routing is fixed per shader (caps + env + NIR) and the channel order is fixed
 * by the render pass the pipeline was created against, so the only live
 * dimension is the sample count, and Vulkan offers few of those. A small fixed
 * array needs no recency bookkeeping. */
/* The table holds 8; a device without the TEX format extension uses 4 of them
 * (vp_fs_variant_cap): with it, a shader drawn with both narrow and wide-format
 * textures takes a tex_wide variant per key. */
#define VP_MAX_FS_VARIANTS 8

/* One compiled compute kernel for the texture classes of its fixed descriptor
 * pairs (struct vp_tex_keys): `key` in the pair order of the CSO's
 * cs_keys. A failed compile keeps its slot with vxbin NULL, so the key is not
 * compiled again: its dispatches run the generic kernel. */
struct vp_cs_variant {
   uint8_t key[VP_TEX_KEYS_MAX];
   void   *vxbin;
   size_t  vxbin_size;
};
#define VP_MAX_CS_VARIANTS 8

/* One compiled vertex shader, for one set of vertex-buffer formats. */
struct vp_vs_variant {
   struct vp_vs_fetch_key key;
   void  *vxbin;
   size_t vxbin_size;
};

/* lavapipe creates a vertex shader per pipeline, so one shader usually meets
 * one format set; dynamic vertex-input state can bring more, which recycle. */
#define VP_MAX_VS_VARIANTS 8

/* A byte-count draw in flight: its counter where the device reads it, its
 * vertices max(counter - bias, 0) / stride in `per`-vertex primitives. The
 * device draw that takes it sets `taken` and leaves in out[] the vertices it
 * drew and those of complete primitives past them. */
struct vp_byte_count {
   uint64_t counter_addr;
   uint32_t bias, stride, per;
   uint32_t out[2];
   bool     taken;
};

struct vp_cso {
   void  *lp_cso;          /* llvmpipe's shader-state object */
   void  *vxbin;           /* compiled Vortex kernel image, or NULL */
   size_t vxbin_size;
   unsigned lmem_size;     /* compute: shared-memory bytes (nir shared_size) */
   /* compute: single independent invocations a workgroup (vp_nir_wg_packable);
    * a dispatch runs several workgroups as one CTA's lanes. */
   bool wg_pack;
   /* compute: bitmask of set_shader_buffers slots the kernel reads as a
    * const-index load_ssbo(imm slot, off) -- the RT trace-ray command buffer,
    * whose embedded SBT shader-record pointers need device relocation. */
   uint32_t trace_cmd_slots;
   /* No kernel: the shader holds RTU traces in a way the device cannot run
    * (vp_screen_take_rtu_refusal); rtu_refusal is the enum vp_cpu_reason. */
   bool rtu_refused;
   unsigned rtu_refusal;
   /* compute: llvmpipe can run it -- it requires no subgroup size other than
    * llvmpipe's -- so a dispatch may fall back to it. */
   bool lp_subgroup_ok;
   /* compute: the frontend's ray-tracing launch (pipe_compute_state::
    * ray_tracing_launch), whose scratch is per hardware thread in device
    * memory, sized by its trace-rays command. */
   bool rt_launch;
   struct vp_vs_layout vs_layout;  /* vertex shaders: output record layout */
   /* Vertex shaders: the device NIR the variants translate, the components
    * each input location reads, and the compiled variants. `vxbin` points at
    * the active variant's image, which the variant owns. */
   struct nir_shader   *vs_nir;
   uint8_t              vs_input_comps[VP_MAX_VERTEX_ATTRIBS];
   struct vp_vs_variant vs_variants[VP_MAX_VS_VARIANTS];
   unsigned             num_vs_variants;
   unsigned             vs_next_victim;
   int                  vs_active;
   /* Compute, texture-class variants: a kernel whose every texture op
    * names fixed descriptor pairs (vp_nir_tex_keyed) is compiled, at the
    * dispatch that first binds them, for the classes of the textures there.
    * cs_nir is the device NIR the variants translate (NULL: no variants, the
    * shader's one kernel was compiled at creation); cs_keys the pairs;
    * cs_variants the table, which overflows to the generic kernel, compiled on
    * first need into cs_generic. `vxbin` points at the image of the last
    * dispatch, owned by its variant or by cs_generic. */
   struct nir_shader   *cs_nir;
   struct vp_tex_keys   cs_keys;
   struct vp_cs_variant cs_variants[VP_MAX_CS_VARIANTS];
   unsigned             num_cs_variants;
   void                *cs_generic;
   size_t               cs_generic_size;
   bool                 cs_generic_tried;
   unsigned             cs_wg_threads;
   struct vp_desc descs[VP_MAX_DESCS];  /* descriptors the kernel uses */
   unsigned        num_descs;
   /* compute: the kernel samples textures through bindless handles, so every
    * dispatch builds a texture heap from each bound set's blob and the kernel
    * links the SW sampler. */
   bool            bindless_tex;
   /* The shader translates host addresses at run time (vp_nir_uses_addr_table). */
   bool            uses_addr_table;
   /* It reaches a format-less image through a run-time index, whose format the
    * launch carries in the slot sideband (vp_nir_typeless_indexed). */
   bool            typeless_indexed;
   /* The blobs it reaches a storage image from through a run-time index
    * (vp_nir_indexed_image_cbufs). */
   uint32_t        indexed_cbufs;
   /* Fragment texture descriptor locations, per TEX stage (tex_desc_cbuf/
    * tex_desc_offset): the (cbuf_index, byte offset) of each sampled image's
    * lp_descriptor within its descriptor-set blob, from the tex instruction's
    * nir_tex_src_texture_handle. Lets the draw pick the *actually sampled*
    * texture per draw (lp_jit_texture.base at +0), instead of the last-created
    * handle. has_tex_desc=false ⇒ fall back to the captured cur_tex
    * (single-texture shaders / no bindless handle). */
   bool     has_tex_desc;
   /* The fragment shader samples a texture at all. A shader that does not has
    * no business with cur_tex, which is only the last texture captured. */
   bool     fs_uses_tex;
   /* FS samples more textures than the TEX unit has stages, or by a handle
    * that is not a fixed descriptor: the draw builds a bindless heap. */
   bool     fs_bindless_tex;
   /* The TEX stages the FS samples (descriptor k is stage k); 0 under
    * fs_bindless_tex, whose ops never reach the unit. */
   unsigned num_tex_stages;
   /* The vertex shader samples a texture. Outside the fragment stage every
    * texture is bindless, so the draw builds the VS its own heap. */
   bool     vs_uses_tex;
   /* The vertex shader stores to memory. NIR's writes_memory also counts
    * transform-feedback outputs, which a draw captures once however it is
    * replayed, so it cannot tell the two apart. */
   bool     vs_stores;
   /* Geometry shaders: the translated kernel's description (vxbin is the
    * kernel), whether translation succeeded, and the shader's memory stores
    * and texture use, as vs_stores and vs_uses_tex describe them. */
   struct vp_gs_info gs_info;
   bool     gs_ok;
   bool     gs_stores;
   bool     gs_uses_tex;
   /* Variants of the kernel, each translated again on first need from the
    * shader's own NIR, with its own kernel and residency: one that finds the
    * shader's static counts on the device, for draws whose input primitives
    * only the device counts (a restart index), and one that reads its input
    * primitives from the tessellator's list, for draws after tessellation. */
   struct nir_shader *gs_nir;
   struct vp_gs_variant *gs_dev;
   struct vp_gs_variant *gs_list;
   /* Tessellation control and evaluation shaders, as geometry shaders are
    * described above: the kernel's description, whether translation
    * succeeded, stores and texture use. */
   struct vp_tcs_info tcs_info;
   struct vp_tes_info tes_info;
   bool     ts_ok;
   bool     ts_stores;
   bool     ts_uses_tex;
   /* Task and mesh shaders, the same way: the translated body's description
    * (vxbin is the stage kernel and its body), whether translation succeeded,
    * and the shader's memory stores and texture use. */
   struct vp_mesh_info ms_info;
   bool     ms_ok;
   bool     ms_stores;
   bool     ms_uses_tex;
   unsigned tex_desc_cbuf[VX_TEX_STAGE_COUNT];
   unsigned tex_desc_offset[VX_TEX_STAGE_COUNT];
   /* Each TEX stage's sampler descriptor: its texture's own unless the op
    * samples through a separate sampler. */
   unsigned tex_smp_cbuf[VX_TEX_STAGE_COUNT];
   unsigned tex_smp_offset[VX_TEX_STAGE_COUNT];
   /* Every stage: the (texture, separate sampler) pairs its bindless ops
    * sample (vp_nir_tex_pairs, in the translator's order); the draw or
    * dispatch builds one sampler descriptor per pair. */
   struct vp_tex_pair *tex_pairs;
   unsigned num_tex_pairs;
   /* The descriptor blobs its texture handles come from (vp_nir_tex_handle_blobs),
    * whose slot sidebands a draw or dispatch uploads. */
   uint32_t tex_handle_blobs;
   struct vp_tex_partner tex_partners[VP_MAX_TEX_PARTNERS];
   unsigned num_tex_partners;
   /* Residency: the vxbin loaded onto the device once and reused across
    * draws (compile-once + upload-resident-once — no per-draw module reload,
    * no /tmp round-trip). Lazily loaded by vp_raster_draw, released on delete.
    * Same-stage CSOs share one device address, so binding a different VS/FS
    * evicts the previously-resident one (vp_bind_vs_state / vp_bind_fs_state). */
   vx_module_h vx_module;
   vx_kernel_h vx_kernel;
   vx_kernel_h vx_kernel_post;   /* a geometry module's gs_post entry */
   /* Per-unit SW routing baked into a fragment shader at compile time (from
    * device caps + VORTEXPIPE_FORCE_SW). The draw path reads this to build +
    * pass the resident SW descriptors the FS was compiled to expect. */
   struct vp_sw_routing fs_routing;
   /* Fragment shaders only. The NIR is cloned here so a variant can be
    * translated after pipeline creation -- llvmpipe owns and frees the original
    * (lp_state_fs.c), so its lifetime is not ours to rely on. NULL for a TGSI
    * shader, and for the vertex and compute stages, which are single-variant
    * and keep using the vxbin/vx_module fields above. */
   struct nir_shader *fs_nir;
   struct vp_fs_variant fs_variants[VP_MAX_FS_VARIANTS];
   unsigned             num_fs_variants;
   /* Which variant currently holds the fixed FS device address, or -1. Only one
    * image can be resident there, so switching variants must evict this one
    * first -- the allocator rejects an overlapping reservation outright. */
   int                  fs_resident;
   /* Number of colour outputs the fragment shader writes (RT count).
    * >1 forces the SW-OM MRT path. 0/1 = single RT. */
   unsigned fs_num_color;
   /* The shader supplies gl_FragDepth, which rules out early-Z. */
   bool     fs_writes_depth;
   /* The shader supplies gl_FragStencilRefARB. */
   bool     fs_writes_stencil;
   /* The shader writes a second colour source (dual-source blending). */
   bool     fs_dual_src;
   /* Bit k: the shader writes colour output k. An attachment the shader
    * leaves unwritten keeps its contents. */
   uint32_t fs_color_written;
   /* The shader stores to or atomically updates memory, so a fragment culled
    * before it runs is observable, unless it declares early fragment tests. */
   bool     fs_writes_memory;
   bool     fs_early_tests;
   /* The FS reads gl_SampleID or gl_SamplePosition, or has a sample-qualified
    * input, which makes it run once per sample. */
   bool     fs_sample_shading;
};

/* Captured + VX-encoded output-merger state. create_*_state
 * translates the Gallium depth/blend state to the Vortex OM encoding
 * once and registers it (keyed by the llvmpipe cso, via vp_reg);
 * create returns llvmpipe's cso unchanged so csos made before
 * vortexpipe's hooks were armed (util_blitter's) pass straight
 * through. */
struct vp_dsa_cso {
   bool     depth_test;
   bool     depth_write;
   uint32_t depth_func;        /* VX_OM_DEPTH_FUNC_* */
   /* Two-sided stencil, indexed [0]=front [1]=back. The reference value is not
    * here: Gallium delivers it as dynamic state through set_stencil_ref. */
   uint32_t stencil_func[2];        /* VX_OM_DEPTH_FUNC_* */
   uint32_t stencil_fail[2];        /* VX_OM_STENCIL_OP_* */
   uint32_t stencil_zfail[2];
   uint32_t stencil_zpass[2];
   uint32_t stencil_mask[2];        /* value (compare) mask */
   uint32_t stencil_writemask[2];
};

struct vp_blend_cso {
   bool     blend_enable;
   uint32_t blend_mode;        /* VX_DCR_OM_BLEND_MODE packed word (RT0) */
   uint32_t blend_func;        /* VX_DCR_OM_BLEND_FUNC packed word (RT0) */
   uint32_t colormask;         /* VX_DCR_OM_CBUF_WRITEMASK (RGBA bits, RT0) */
   /* Per-attachment blend/write-mask. Slot 0 mirrors the scalar fields
    * above (single-RT path unchanged); slots 1.. carry the independent-blend
    * state (or a copy of RT0 when independent blend is off). */
   uint32_t rt_blend_mode[GFX_OM_MAX_RT];
   uint32_t rt_blend_func[GFX_OM_MAX_RT];
   uint32_t rt_colormask[GFX_OM_MAX_RT];
   uint32_t logic_op;          /* VX_OM_LOGIC_OP_* */
   /* One bit per attachment that blends (a logic op is not a blend). */
   uint8_t  rt_blend_mask;
   /* Some attachment blends with a second-source factor, which only the
    * software merger implements. */
   bool     uses_src1;
   /* Multisample coverage from alpha (VP_FS_MS_A2C | VP_FS_MS_A2ONE). */
   uint8_t  ms_flags;
};

/* Captured rasterizer state: the face-cull inputs the device front end
 * needs. cull_face is the Gallium PIPE_FACE_* mask and front_ccw the
 * front-face winding; vp_draw_vbo turns the pair into the device
 * SETUP_CULL_* mode (see vp_cull_mode), and whether the bound scissor rect
 * applies at all — everything else in pipe_rasterizer_state stays with
 * llvmpipe. */
struct vp_rast_cso {
   unsigned cull_face;         /* PIPE_FACE_{NONE,FRONT,BACK,FRONT_AND_BACK} */
   bool     front_ccw;         /* front face is counter-clockwise */
   bool     scissor;           /* clip to the bound scissor rect */
   bool     clip_halfz;        /* clip z in [0,w], else [-w,w] */
   bool     depth_clamp;
   bool     depth_clip_near, depth_clip_far;
   bool     flatshade_first;   /* flat inputs take the first vertex, else the last */
   bool     rasterizer_discard;
   bool     offset_tri;        /* depth bias on filled triangles */
   float    offset_units, offset_scale, offset_clamp;
   unsigned fill_front, fill_back;   /* PIPE_POLYGON_MODE_* */
   bool     line_rectangular;  /* else Bresenham */
   bool     line_smooth, line_stipple_enable;
   bool     multisample;
   unsigned line_stipple_factor;     /* repeat factor - 1, as gallium carries it */
   unsigned line_stipple_pattern;
   float    line_width, point_size;
};

/* Captured texture-sampler state, VX TEX-encoded. lavapipe
 * routes both image views and samplers through create_texture_handle,
 * so vortexpipe captures the sampler's filter/wrap there. */
struct vp_sampler_cso {
   uint32_t filter;            /* VX_TEX_FILTER_* -- the mag tap */
   uint32_t min_filter;        /* VX_TEX_FILTER_* -- the min (minification) tap */
   uint32_t wrap_u;            /* VX_TEX_WRAP_* */
   uint32_t wrap_v;
   uint32_t wrap_w;            /* VX_TEX_WRAP_* for the 3D depth (r) axis */
   bool     mip_enable;        /* sampler reaches a non-base level (max_lod > 0.5) */
   bool     mip_linear;        /* mip mode is LINEAR (trilinear) rather than nearest */
   bool     compare_enable;    /* PIPE_TEX_COMPARE_R_TO_TEXTURE (sampler2DShadow) */
   uint32_t compare_func;      /* raw PIPE_FUNC_* (mapped to VX at draw time) */
   uint32_t min_lod;           /* sampler LOD clamp lower bound, Q(VX_TEX_LOD_FRAC_BITS) */
   uint32_t max_lod;           /* sampler LOD clamp upper bound, Q(VX_TEX_LOD_FRAC_BITS) */
   int32_t  lod_bias;          /* sampler LOD bias, signed Q(VX_TEX_LOD_FRAC_BITS) */
   uint32_t border;            /* CLAMP_TO_BORDER colour, ARGB8888 */
   uint32_t reduction;         /* VX_TEX_REDUCTION_* */
   bool     unnormalized;      /* coordinates are in texels */
   bool     seamless;          /* cube filtering crosses face edges */
   uint32_t aniso;             /* maxAnisotropy; 0 or 1 => isotropic */
   uint32_t border_t[4];       /* border colour as the sampler holds it: floats or integers */
};

/* A sampled view, as create_texture_handle saw it. */
struct vp_tex_view {
   const void           *base;      /* level-0 host base (lp_jit_texture.base) */
   struct pipe_resource *res;
   unsigned              target;    /* PIPE_TEXTURE_* of the view */
   unsigned              layers;    /* array layers the view spans */
   uint32_t              swizzle;   /* packed component map r|g<<3|b<<6|a<<9 */
   unsigned              first_level;
   unsigned              last_level;
   enum pipe_format      format;    /* the view's format, which may reinterpret res */
   unsigned              first_layer;
   unsigned              buf_offset;  /* texel buffer view: its byte range */
   unsigned              buf_size;
   /* What a descriptor of this view holds, so a descriptor finds its own view
    * among several of one resource: llvmpipe's static sample functions and its
    * texture record (base, size, levels, first-layer offset). */
   void                 *functions;
   struct lp_jit_texture jit;
   uint64_t              handle;    /* the texture handle it was captured from */
   /* Its storage lay in a mapped device-memory allocation when captured; once
    * that allocation is freed the view may only sit in a descriptor no shader
    * uses, and is never read. */
   bool                  backed;
};

/* Captured vertex-input layout. The VS kernel fetches one thread's
 * vertex attributes from device memory, so vortexpipe needs each attribute's
 * byte offset, stride and format; like the depth/blend csos it is registered
 * (keyed by the llvmpipe cso, via vp_reg). */
struct vp_velems_cso {
   unsigned num;
   uint32_t src_offset[VP_MAX_VERTEX_ATTRIBS];   /* attribute byte offset in a vertex */
   uint32_t src_stride[VP_MAX_VERTEX_ATTRIBS];   /* bytes between consecutive vertices */
   uint8_t  buffer_index[VP_MAX_VERTEX_ATTRIBS]; /* which bound vertex buffer */
   uint16_t src_format[VP_MAX_VERTEX_ATTRIBS];   /* enum pipe_format */
   /* Instance-rate divisor per attribute (0 = per-vertex). */
   uint32_t instance_divisor[VP_MAX_VERTEX_ATTRIBS];
};

/* Why a piece of work ran on llvmpipe instead of the device. Counted per
 * context and named in the STRICT diagnostic, so a failing run says which
 * capability is missing rather than only that one is. */
enum vp_cpu_reason {
   VP_CPU_NO_DEVICE,       /* no Vortex device opened */
   VP_CPU_NO_KERNEL,       /* shader not translated, or no variant for this key */
   VP_CPU_TOPOLOGY,        /* adjacency, patches */
   VP_CPU_INDIRECT,        /* stream-output vertex count, or an unmappable indirect buffer */
   VP_CPU_SAMPLES,         /* sample count other than 1 or 4 */
   VP_CPU_QUERY,           /* occlusion/statistics/primitives query open */
   VP_CPU_VERTEX_INPUT,    /* vertex buffers the device fetch cannot describe */
   VP_CPU_INDEX_UPLOAD,    /* index buffer or topology translation failed */
   VP_CPU_FRAMEBUFFER,     /* attachment format, or no attachment at all */
   VP_CPU_NO_FS,           /* no fragment shader bound */
   VP_CPU_RASTER_UNIT,     /* RASTER/OM/TEX unavailable for this draw */
   VP_CPU_TEXTURE,         /* texture format the device sampler cannot carry */
   VP_CPU_DEVICE_ERROR,    /* upload, residency or launch failed */
   VP_CPU_WORKGROUP,       /* workgroup larger than one CTA */
   VP_CPU_COPY,            /* resource_copy_region */
   VP_CPU_CLEAR,           /* any clear entry point */
   VP_CPU_BLIT,            /* blit or resolve outside the device blit */
   VP_CPU_QUERY_RESULT,    /* query result written into a buffer */
   VP_CPU_MESH,            /* task or mesh shader the device cannot run */
   VP_CPU_XFB,             /* transform feedback the device cannot capture */
   VP_CPU_SPARSE,          /* sparse storage image the device cannot address */
   VP_CPU_NESTED_TRACE,    /* more ray traces open at once than a warp can hold */
   VP_CPU_FORCED,          /* $VORTEXPIPE_FORCE_LLVMPIPE */
   VP_CPU_GS,              /* geometry shader the device cannot run, or a batch too large */
   VP_CPU_TESS,            /* tessellation shaders the device cannot run, or a patch too large */
   VP_CPU_RECURSION,       /* a recursive call graph, which one flat kernel cannot hold */
   VP_CPU_REASON_COUNT
};

/* A variant of a geometry shader's kernel (vp_cso::gs_dev, gs_list). */
struct vp_gs_variant {
   bool               ok;
   struct vp_gs_info  info;
   void              *vxbin;
   size_t             vxbin_size;
   vx_module_h        module;
   vx_kernel_h        kernel;
   vx_kernel_h        post;
};

/* Per-context vortexpipe state, keyed by the llvmpipe pipe_context *. */
struct vp_context {
   vx_device_h dev;                       /* borrowed from vp_screen */
   /* llvmpipe entry points vortexpipe interposes on to invalidate the device's
    * copy of a resource the host just wrote. */
   void (*lp_buffer_subdata)(struct pipe_context *, struct pipe_resource *,
                             unsigned usage, unsigned offset, unsigned size,
                             const void *data);
   void (*lp_texture_subdata)(struct pipe_context *, struct pipe_resource *,
                              unsigned level, unsigned usage,
                              const struct pipe_box *, const void *data,
                              unsigned stride, uintptr_t layer_stride);
   void (*lp_buffer_unmap)(struct pipe_context *, struct pipe_transfer *);
   void (*lp_texture_unmap)(struct pipe_context *, struct pipe_transfer *);
   void (*lp_clear_buffer)(struct pipe_context *, struct pipe_resource *,
                           unsigned offset, unsigned size,
                           const void *clear_value, int clear_value_size);
   void (*lp_clear_texture)(struct pipe_context *, struct pipe_resource *,
                            unsigned level, const struct pipe_box *,
                            const void *data);
   void (*lp_clear_render_target)(struct pipe_context *, struct pipe_surface *,
                                  const union pipe_color_union *,
                                  unsigned dstx, unsigned dsty,
                                  unsigned width, unsigned height,
                                  bool render_condition_enabled);
   void (*lp_clear_depth_stencil)(struct pipe_context *, struct pipe_surface *,
                                  unsigned clear_flags, double depth,
                                  unsigned stencil,
                                  unsigned dstx, unsigned dsty,
                                  unsigned width, unsigned height,
                                  bool render_condition_enabled);
   void (*lp_resource_copy_region)(struct pipe_context *,
                                   struct pipe_resource *dst, unsigned dst_level,
                                   unsigned dstx, unsigned dsty, unsigned dstz,
                                   struct pipe_resource *src, unsigned src_level,
                                   const struct pipe_box *src_box);
   void (*lp_blit)(struct pipe_context *, const struct pipe_blit_info *);
   void (*lp_clear)(struct pipe_context *, unsigned buffers,
                    const struct pipe_scissor_state *,
                    const union pipe_color_union *, double depth,
                    unsigned stencil);
   void (*lp_draw_mesh_tasks)(struct pipe_context *, unsigned drawid_offset,
                              const struct pipe_grid_info *);
   void (*lp_get_query_result_resource)(struct pipe_context *,
                                        struct pipe_query *,
                                        enum pipe_query_flags,
                                        enum pipe_query_value_type,
                                        int index, struct pipe_resource *,
                                        unsigned offset);
   struct vp_cso *cur_cso;                /* bound compute state */
   struct vp_cso *cur_vs;                 /* bound vertex shader */
   struct vp_cso *cur_gs;                 /* bound geometry shader */
   struct vp_cso *cur_tcs;                /* bound tessellation control shader */
   struct vp_cso *cur_tes;                /* bound tessellation evaluation shader */
   unsigned       patch_vertices;         /* control points per input patch */
   struct vp_cso *cur_ts;                 /* bound task shader */
   struct vp_cso *cur_ms;                 /* bound mesh shader */
   struct vp_cso *cur_fs;                 /* bound fragment shader */
   /* Holder of the VP_STARTUP_FS device address. Compute kernels and fragment
    * shaders link at that one base, so exactly one image occupies it and the
    * loader refuses an overlapping claim. Naming the holder here keeps eviction
    * independent of which CSO is bound: the claimant releases whoever holds the
    * address, rather than guessing that it is cur_fs. NULL when free. */
   struct vp_cso *startup_fs_owner;
   bool           startup_fs_is_compute;  /* holder is a compute module */
   /* Colour attachment channel order for the bound framebuffer, decided once
    * per bind. fb_color_ok is false when an attachment has an order the device
    * cannot produce, and sends the whole render pass to llvmpipe rather than
    * permuting its colours. fb_color_bgra_mask carries one bit per attachment:
    * set means that target's format wants its blue channel in the low byte,
    * which is the order the fragment variant is compiled to pack it in.
    *
    * The bit follows the format's encoder, not the attachment's name -- R8 and
    * RG8 set it because the merger reads their channels from the high lanes,
    * not because those attachments are blue-first. */
   bool           fb_color_ok;
   uint8_t        fb_color_bgra_mask;
   uint8_t        fb_color_wide_mask;   /* attachments merged from raw lanes */
   /* Integer attachments the fixed-function merger can store; merged from raw
    * lanes instead when the draw merges in software. */
   uint8_t        fb_color_int_mask;
   /* Each attachment's storage format, as the merger encodes it, and its texel
    * width. Anything but A8R8G8B8 forces the software merger -- the
    * fixed-function one has no colour-format register -- and the width is what
    * every buffer size, pitch and readback below is measured in. Per attachment
    * because a multi-target framebuffer may mix them: every render target gets
    * its own merger state, so each can be stored in its own format. Entries
    * past fb_nr_cbufs hold the pass-through description. */
   uint32_t       fb_color_format[GFX_OM_MAX_RT];   /* VX_OM_COLOR_FORMAT_* */
   uint32_t       fb_color_bpp[GFX_OM_MAX_RT];      /* bytes per texel */
   /* compute constant buffers, by index -- lavapipe binds the
    * descriptor buffer for descriptor set N at index N+1. */
   struct pipe_resource *cbuf[GFX_FS_DESC_SLOTS];
   unsigned              cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              cbuf_sz[GFX_FS_DESC_SLOTS];
   /* Fragment-stage constant buffers, by index (0 = push constants,
    * 1 = descriptor set-0 blob, …). The draw path uploads each bound one
    * to device memory + builds the resident FS descriptor table. */
   struct pipe_resource *fs_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              fs_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              fs_cbuf_sz[GFX_FS_DESC_SLOTS];
   /* Vertex-stage constant buffers, by index, with the same meaning per index
    * as the fragment set above. The vertex stage overlays its own meanings on
    * arg-block slots 0-4, so it cannot reach these the way compute does; the
    * draw path uploads them and builds a VS descriptor table passed in
    * VP_ARG_DESC. */
   struct pipe_resource *vs_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              vs_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              vs_cbuf_sz[GFX_FS_DESC_SLOTS];
   /* Geometry-stage constant buffers, the same way: its table rides
    * VP_ARG_DESC of the geometry kernel's arg block. */
   struct pipe_resource *gs_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              gs_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              gs_cbuf_sz[GFX_FS_DESC_SLOTS];
   /* The tessellation stages' constant buffers, likewise. */
   struct pipe_resource *tcs_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              tcs_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              tcs_cbuf_sz[GFX_FS_DESC_SLOTS];
   struct pipe_resource *tes_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              tes_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              tes_cbuf_sz[GFX_FS_DESC_SLOTS];
   /* Task- and mesh-stage constant buffers, the same way. */
   struct pipe_resource *ts_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              ts_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              ts_cbuf_sz[GFX_FS_DESC_SLOTS];
   struct pipe_resource *ms_cbuf[GFX_FS_DESC_SLOTS];
   unsigned              ms_cbuf_off[GFX_FS_DESC_SLOTS];
   unsigned              ms_cbuf_sz[GFX_FS_DESC_SLOTS];
   /* Raw compute shader buffers bound via set_shader_buffers (distinct from
    * the descriptor-set SSBOs, which live in the set-0 blob at cbuf[1]).
    * lavapipe binds internal buffers here — e.g. the RT trace-ray command
    * buffer at slot 0 — and the kernel reads them as load_ssbo(imm slot). */
   struct pipe_resource *sbuf[VP_MAX_SSBO];
   unsigned              sbuf_off[VP_MAX_SSBO];
   unsigned              sbuf_sz[VP_MAX_SSBO];
   void *(*lp_create_compute_state)(struct pipe_context *,
                                    const struct pipe_compute_state *);
   void  (*lp_bind_compute_state)(struct pipe_context *, void *);
   void  (*lp_delete_compute_state)(struct pipe_context *, void *);
   void  (*lp_launch_grid)(struct pipe_context *,
                           const struct pipe_grid_info *);
   void  (*lp_set_constant_buffer)(struct pipe_context *,
                                   enum pipe_shader_type, unsigned, bool,
                                   const struct pipe_constant_buffer *);
   void  (*lp_set_shader_buffers)(struct pipe_context *,
                                  enum pipe_shader_type, unsigned, unsigned,
                                  const struct pipe_shader_buffer *,
                                  unsigned);
   /* graphics: vertex-shader state + the draw entry. */
   void *(*lp_create_vs_state)(struct pipe_context *,
                               const struct pipe_shader_state *);
   void  (*lp_bind_vs_state)(struct pipe_context *, void *);
   void  (*lp_delete_vs_state)(struct pipe_context *, void *);
   void *(*lp_create_gs_state)(struct pipe_context *,
                               const struct pipe_shader_state *);
   void  (*lp_bind_gs_state)(struct pipe_context *, void *);
   void  (*lp_delete_gs_state)(struct pipe_context *, void *);
   void *(*lp_create_tcs_state)(struct pipe_context *,
                                const struct pipe_shader_state *);
   void  (*lp_bind_tcs_state)(struct pipe_context *, void *);
   void  (*lp_delete_tcs_state)(struct pipe_context *, void *);
   void *(*lp_create_tes_state)(struct pipe_context *,
                                const struct pipe_shader_state *);
   void  (*lp_bind_tes_state)(struct pipe_context *, void *);
   void  (*lp_delete_tes_state)(struct pipe_context *, void *);
   void  (*lp_set_patch_vertices)(struct pipe_context *, uint8_t);
   void *(*lp_create_ts_state)(struct pipe_context *,
                               const struct pipe_shader_state *);
   void  (*lp_bind_ts_state)(struct pipe_context *, void *);
   void  (*lp_delete_ts_state)(struct pipe_context *, void *);
   void *(*lp_create_ms_state)(struct pipe_context *,
                               const struct pipe_shader_state *);
   void  (*lp_bind_ms_state)(struct pipe_context *, void *);
   void  (*lp_delete_ms_state)(struct pipe_context *, void *);
   void  (*lp_draw_vbo)(struct pipe_context *,
                        const struct pipe_draw_info *,
                        unsigned drawid_offset,
                        const struct pipe_draw_indirect_info *,
                        const struct pipe_draw_start_count_bias *,
                        unsigned num_draws);
   void *(*lp_create_fs_state)(struct pipe_context *,
                               const struct pipe_shader_state *);
   void  (*lp_bind_fs_state)(struct pipe_context *, void *);
   void  (*lp_delete_fs_state)(struct pipe_context *, void *);
   /* Draw integration: a cached passthrough VS + vertex-
    * elements state that feed the Vortex-transformed vertices into
    * llvmpipe's rasterizer (see vp_draw_vbo). */
   void *passthrough_vs;
   void *velems;
   /* Queries whose result is produced by the rasterizer as it draws. llvmpipe
    * owns the counting, and a draw that runs on the device never reaches it, so
    * the driver has to know when one is open in order to stand aside. These
    * hooks only observe -- each forwards to llvmpipe unchanged. */
   struct pipe_query *(*lp_create_query)(struct pipe_context *, unsigned, unsigned);
   void (*lp_destroy_query)(struct pipe_context *, struct pipe_query *);
   bool (*lp_begin_query)(struct pipe_context *, struct pipe_query *);
   bool (*lp_end_query)(struct pipe_context *, struct pipe_query *);
   bool (*lp_get_query_result)(struct pipe_context *, struct pipe_query *, bool,
                               union pipe_query_result *);
   void (*lp_set_active_query_state)(struct pipe_context *, bool);
   /* Queries are suspended (set_active_query_state): the blitter's own draws
    * must not count. */
   bool                  queries_disabled;
   /* The counting queries created so far, and how many are currently open: in
    * all, and those only llvmpipe counts (which keep draws on llvmpipe).
    * A query's type is known only at creation, but the count has to be kept at
    * begin/end, which are handed the object alone. */
   struct vp_counting_query *counting_queries;
   unsigned              n_counting_queries;
   unsigned              counting_queries_cap;
   unsigned              n_open_counting_queries;
   unsigned              n_open_cpu_queries;
   /* Open occlusion queries: while there is one, the OM counts the fragments
    * that pass (VX_DCR_OM_OCC_CTRL). Its 32-bit counters run free, so each
    * snapshot adds the change since the last one into a 64-bit total. */
   unsigned              n_open_occlusion;
   uint32_t              occ_om_last;
   uint64_t              occ_om_total;
   /* The context's query counter block (GFX_QC_COUNT 64-bit counters, only ever
    * added to), which draws count into while a device-counted query is open. */
   vx_buffer_h           query_block;
   uint64_t              query_block_dev;
   /* The statistics a device draw or dispatch defines by its parameters alone,
    * counted as it is issued, the way a command processor counts them. */
   uint64_t              host_qc[GFX_QC_COUNT];

   /* Transform feedback. The bound targets are llvmpipe's, forwarded to it so
    * a draw it runs captures exactly; their internal offsets are the host's
    * copy of the filled sizes. A device draw keeps them on the device instead,
    * in xfb_state (uint32_t[2][4]): it reads half xfb_parity and leaves the
    * advanced sizes in the other, so consecutive draws need no host round trip.
    * The host copy and the device copy are reconciled only where one side
    * needs the other's: xfb_upload when the host's are newer (a Begin, or an
    * llvmpipe draw), xfb_dev_ahead when the device's are. */
   void (*lp_set_stream_output_targets)(struct pipe_context *, unsigned,
                                        struct pipe_stream_output_target **,
                                        const unsigned *, enum mesa_prim);
   uint32_t (*lp_stream_output_target_offset)(struct pipe_stream_output_target *);
   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   unsigned              num_so_targets;
   vx_buffer_h           xfb_state;
   unsigned              xfb_parity;
   bool                  xfb_upload;
   bool                  xfb_dev_ahead;

   /* The bound render targets (set_framebuffer_state). */
   void (*lp_set_framebuffer_state)(struct pipe_context *,
                                    const struct pipe_framebuffer_state *);
   struct pipe_resource *fb_color;
   struct pipe_resource *fb_depth;       /* depth/stencil attachment, or NULL */
   /* The bound framebuffer, surfaces referenced: a load-op clear needs each
    * attachment's level and layers, which the resources above do not carry. */
   struct pipe_framebuffer_state fb_state;
   unsigned              fb_width, fb_height;
   uint8_t               fb_viewmask;         /* multiview: one bit per view */
   unsigned              fb_samples;     /* samples per pixel; 1 = single-sample */
   unsigned              sample_mask;    /* set_sample_mask: bit k enables sample k */
   unsigned              min_samples;    /* set_min_samples: samples shaded per pixel */
   /* All bound colour attachments (fb_color == fb_cbufs[0]). A draw to
    * >1 attachment renders each into its own resident device buffer and writes
    * each back at sync. */
   struct pipe_resource *fb_cbufs[GFX_OM_MAX_RT];
   unsigned              fb_nr_cbufs;
   /* The level and first layer (3D slice) each attachment's surface names. A
    * multiview pass adds the view index to the layer. */
   unsigned              fb_cbuf_level[GFX_OM_MAX_RT];
   unsigned              fb_cbuf_layer[GFX_OM_MAX_RT];
   unsigned              fb_zs_level, fb_zs_layer;
   /* Persistent front-end working set, reused across the frame's draws. */
   struct vp_raster_pool *raster_pool;
   /* Framebuffer residency: the colour + depth attachments kept
    * device-resident across the draws of a render pass. rcb/rzb shadow
    * fb_color (rfb_res) at rfb_w x rfb_h: cleared/initialised ONCE per pass
    * (not per draw — preserving depth + colour across draws), then synced back
    * to the colour resource at flush / framebuffer-change / llvmpipe fallback.
    * rfb_dirty = the device buffers hold renders not yet in the resource. */
   vx_buffer_h           rcb, rzb;
   struct pipe_resource *rfb_res;
   unsigned              rfb_w, rfb_h;
   unsigned              rfb_s;   /* samples the resident buffers were sized for */
   /* Texel width the resident colour buffers were sized for. Carried separately
    * from fb_color_bpp because the flush back to the resource runs as part of
    * binding the *next* framebuffer, when fb_color_bpp already describes it. */
   unsigned              rfb_bpp;
   /* The level and first layer of RT0 and of the depth/stencil attachment the
    * resident planes mirror. Part of their key. */
   unsigned              rfb_level, rfb_layer;
   unsigned              rfb_zlevel, rfb_zlayer;
   /* The layers, from rfb_layer (and rfb_zlayer, rmrt_layer[k]), every plane
    * holds: all of a layered pass's, or up to a multiview pass' last view. */
   unsigned              rfb_layers;
   bool                  rfb_dirty;
   /* The depth/stencil resource rzb mirrors, and which of its aspects a draw of
    * the pass wrote, so the pass end carries those back and leaves the other
    * untouched: a lossy round trip of an unwritten aspect would change it. */
   struct pipe_resource *rfb_zres;
   bool                  rfb_zdirty, rfb_sdirty;
   /* Extra resident colour buffers for attachments 1.. (RT0 uses rcb).
    * rmrt_res[k] is the framebuffer resource each is synced back to, and
    * rmrt_bpp[k] the texel width it was sized for -- carried for the same
    * reason as rfb_bpp, and per attachment because the set may mix widths. */
   vx_buffer_h           rcb_extra[GFX_OM_MAX_RT];
   struct pipe_resource *rmrt_res[GFX_OM_MAX_RT];
   unsigned              rmrt_bpp[GFX_OM_MAX_RT];
   unsigned              rmrt_level[GFX_OM_MAX_RT], rmrt_layer[GFX_OM_MAX_RT];
   unsigned              rmrt_nr;
   void (*lp_flush)(struct pipe_context *, struct pipe_fence_handle **, unsigned);
   /* Every sampled view that received a handle (create_texture_handle), keyed
    * by the level-0 host base its descriptor carries (lp_jit_texture.base). A
    * descriptor is resolved back to its resource and view state through this --
    * the per-draw FS selection and the per-dispatch bindless heap alike. */
   struct vp_tex_view *views;
   unsigned            n_views, views_cap;
   /* Captured sampler states, indexed by llvmpipe's sampler_index, which is what
    * a combined image-sampler descriptor names its sampler by. */
   struct vp_sampler_cso *samplers;
   bool                  *sampler_valid;
   unsigned               samplers_cap;
   /* Output-merger state (depth-stencil-alpha + blend). */
   struct vp_dsa_cso   *cur_dsa;
   struct vp_blend_cso *cur_blend;
   uint32_t             cur_stencil_ref[2];   /* set_stencil_ref, front/back */
   uint32_t             cur_blend_color;      /* set_blend_color, ARGB8888 */
   float                cur_blend_colorf[4];  /* set_blend_color as given, RGBA */
   void *(*lp_create_dsa_state)(struct pipe_context *,
                                const struct pipe_depth_stencil_alpha_state *);
   void  (*lp_bind_dsa_state)(struct pipe_context *, void *);
   void  (*lp_delete_dsa_state)(struct pipe_context *, void *);
   void *(*lp_create_blend_state)(struct pipe_context *,
                                  const struct pipe_blend_state *);
   void  (*lp_bind_blend_state)(struct pipe_context *, void *);
   void  (*lp_delete_blend_state)(struct pipe_context *, void *);
   void  (*lp_set_sample_mask)(struct pipe_context *, unsigned);
   void  (*lp_set_min_samples)(struct pipe_context *, unsigned);
   void  (*lp_set_blend_color)(struct pipe_context *,
                               const struct pipe_blend_color *);
   void  (*lp_set_stencil_ref)(struct pipe_context *,
                               const struct pipe_stencil_ref);
   /* Rasterizer state: face cull + front-face winding for the device
    * front end (see vp_rast_cso). Captured at create time (the winding /
    * cull mask are only in pipe_rasterizer_state there); everything else
    * passes through to llvmpipe unchanged. */
   struct vp_rast_cso *cur_rast;
   void *(*lp_create_rasterizer_state)(struct pipe_context *,
                                       const struct pipe_rasterizer_state *);
   void  (*lp_bind_rasterizer_state)(struct pipe_context *, void *);
   void  (*lp_delete_rasterizer_state)(struct pipe_context *, void *);
   /* Work-placement tally, reported at context teardown when
    * VORTEXPIPE_ATTRIB=1. A passing test proves correctness, not that the
    * device ran anything: these separate "ran on Vortex" from "ran on the CPU
    * through the llvmpipe fallback", so a run can be shown to be real offload. */
   unsigned launches_device, launches_cpu;
   /* Launch arguments the host read itself rather than leaving them to the
    * command processor: indirect dispatch records and render-condition words,
    * and the counts of a mesh draw the host sized its windows or passes by. */
   unsigned host_dispatch_reads, host_cond_reads, host_mesh_reads;
   /* Byte-count draws whose counter the host read: one the device could not
    * take, or the vertices past the bound one it took was sized for. */
   unsigned host_bytecount_reads;
   /* The byte-count draw in flight (vp_draw_byte_count), which the device draw
    * takes or leaves to the host. */
   struct vp_byte_count *byte_count;
   unsigned draws_device, draws_cpu;
   /* Work was handed to llvmpipe that may not have run yet (vp_cpu_sync). */
   bool lp_pending;
   /* vp_xfer when the context was created; the report is the difference. */
   struct vp_xfer_stats xfer_base;
   /* Device tessellated draws, by where their levels were known. */
   unsigned ts_draws_static, ts_draws_dynamic;
   unsigned cpu_work[VP_CPU_REASON_COUNT];
   uint32_t cpu_reported;                 /* reasons already logged, by bit */
   /* Viewport transforms (screen = ndc*scale + bias), one per slot, captured
    * from the app's bound VkViewports. The device front end otherwise hardwires
    * a full-fb y-down viewport, so a y-flip (negative-height) or offset/scaled
    * viewport would mirror / mis-place the screen-space triangle and flip the
    * signed-area face-cull sense. The draw hands every slot to setup, which
    * selects one per primitive by gl_ViewportIndex. vp_valid has a bit per slot
    * the app set; an unset slot takes the default full-fb transform. z_window =
    * z_ndc*scale + translate, whose depth range depends on the clip-z convention
    * of the draw, so it is derived at draw time. */
   uint32_t vp_valid;
   unsigned vp_count;                       /* slots the app has bound */
   struct pipe_viewport_state vp_state[PIPE_MAX_VIEWPORTS];
   void  (*lp_set_viewport_states)(struct pipe_context *, unsigned, unsigned,
                                   const struct pipe_viewport_state *);
   /* Scissor rects captured from the app's bound VkScissors, one per viewport
    * slot. The device bounds a primitive's coverage by its viewport's screen
    * rect, which is not the same rectangle: Vulkan lets a draw scissor strictly
    * inside its viewport, and without this that rect never reaches the device
    * and a scissored draw paints the whole viewport. sc_valid has a bit per
    * slot the app set. */
   uint32_t sc_valid;
   struct pipe_scissor_state sc_state[PIPE_MAX_VIEWPORTS];
   void  (*lp_set_scissor_states)(struct pipe_context *, unsigned, unsigned,
                                  const struct pipe_scissor_state *);
   /* Texture + sampler, captured from create_texture_handle.
    * lavapipe routes an image view (texture, state==NULL) and a
    * sampler (state, view==NULL) through that one entry point; gfx-v1
    * binds the latest of each to TEX stage 0. cur_sampler points at
    * cur_sampler_store once a sampler has been seen. */
   struct pipe_resource  *cur_tex;        /* bound FS texture, or NULL */
   unsigned               cur_tex_first_level; /* bound view's baseMipLevel */
   unsigned               cur_tex_last_level;  /* bound view's last mip level */
   uint32_t               cur_tex_swizzle;     /* bound view's packed component map */
   enum pipe_format       cur_tex_format;      /* bound view's format */
   unsigned               cur_tex_target;      /* bound view's target (PIPE_TEXTURE_*) */
   unsigned               cur_tex_layers;      /* bound view's array-layer count */
   unsigned               cur_tex_first_layer; /* bound view's first array layer */
   unsigned               cur_tex_buf_offset;  /* texel-buffer view: byte offset, size */
   unsigned               cur_tex_buf_size;
   struct vp_sampler_cso *cur_sampler;    /* &cur_sampler_store, or NULL */
   struct vp_sampler_cso  cur_sampler_store;
   /* The sampler a descriptor-resolved texture names (sampler_index plus the
    * LOD clamp, bias and border its descriptor carries). */
   struct vp_sampler_cso cur_sampler_desc;
   uint64_t (*lp_create_texture_handle)(struct pipe_context *,
                                        struct pipe_sampler_view *,
                                        const struct pipe_sampler_state *);
   void     (*lp_delete_texture_handle)(struct pipe_context *, uint64_t);
   uint64_t (*lp_create_image_handle)(struct pipe_context *,
                                      const struct pipe_image_view *);
   /* The function tables of every image handle llvmpipe made: a descriptor
    * holding one of these, or a captured view's, is an image's, so its
    * function-table pointer may be followed for the view's format. */
   const void **image_functions;
   unsigned     n_image_functions, image_functions_cap;
   /* Vertex input: the bound vertex-elements layout + vertex buffers,
    * so the VS kernel can fetch per-vertex attributes from device
    * memory (see vp_launch_vs / the VS load_input path). */
   struct vp_velems_cso     *cur_velems;
   struct pipe_vertex_buffer vbufs[VP_MAX_VERTEX_ATTRIBS];
   unsigned                  num_vbufs;
   void *(*lp_create_vertex_elements_state)(struct pipe_context *, unsigned,
                                            const struct pipe_vertex_element *);
   void  (*lp_bind_vertex_elements_state)(struct pipe_context *, void *);
   void  (*lp_delete_vertex_elements_state)(struct pipe_context *, void *);
   void  (*lp_set_vertex_buffers)(struct pipe_context *, unsigned,
                                  const struct pipe_vertex_buffer *);
   void  (*lp_context_destroy)(struct pipe_context *);

   /* Conditional rendering, mirrored from the render_condition hooks: llvmpipe
    * tests its predicate at the top of its own draw loop, which the device draw
    * path never reaches. A memory predicate is re-tested in vp_draw_vbo; a
    * query-based condition has no host-visible word to test, so it forces the
    * llvmpipe fallback instead. */
   struct pipe_resource *render_cond_buf;
   uint32_t              render_cond_offset;
   bool                  render_cond_cond;
   bool                  render_cond_query;
   struct pipe_query    *render_cond_q;   /* the query predicate, when render_cond_query */
   void (*lp_render_condition)(struct pipe_context *, struct pipe_query *,
                               bool, enum pipe_render_cond_flag);
   void (*lp_render_condition_mem)(struct pipe_context *, struct pipe_resource *,
                                   uint32_t, bool);
};

/* Pointer-keyed side registry (see file header). */
void  vp_reg_put(const void *key, void *data);
void *vp_reg_get(const void *key);
void  vp_reg_del(const void *key);

/* Hand over the device-side copy of a finalized compute shader, or NULL if the
 * screen kept none. The caller owns it and must ralloc_free it. */
struct nir_shader *vp_screen_take_dev_nir(struct pipe_screen *screen,
                                          struct nir_shader *finalized);

/* Finalize a shader state's software fallback (fallback_nir) for llvmpipe,
 * the only consumer of that form. */
void vp_screen_finalize_fallback(struct pipe_screen *screen,
                                 struct nir_shader *nir);

/* Whether finalizing found that the device cannot run the shader because of
 * how it holds RTU traces, and why (*why, an enum vp_cpu_reason); the mark is
 * consumed. */
bool vp_screen_take_rtu_refusal(struct pipe_screen *screen,
                                struct nir_shader *finalized, unsigned *why);

/* Installed by vp_screen.c onto the llvmpipe screen's context_create. */
struct pipe_context *vp_context_create(struct pipe_screen *screen,
                                       void *priv, unsigned flags);

/* Verbose driver tracing -- emits only when $VORTEXPIPE_DEBUG is set.
 * Errors/fallbacks use mesa_logw directly and are always shown. */
void vp_dbg(const char *fmt, ...)
#ifdef __GNUC__
   __attribute__((__format__(__printf__, 1, 2)))
#endif
   ;

#ifdef __cplusplus
}
#endif

#endif /* VP_PRIVATE_H */
