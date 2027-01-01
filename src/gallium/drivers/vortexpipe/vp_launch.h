/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_launch -- Phase 2 #5: dispatch a compiled kernel on the Vortex
 * device via the vortex2 runtime.
 */

#ifndef VP_LAUNCH_H
#define VP_LAUNCH_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "vortex2.h"

struct pipe_screen;
struct vp_mem_range;
#include "vp_nir_to_llvm.h"      /* struct vp_desc */
#include "gfx_sw_abi.h"          /* gfx_sw_texstate_t */
#include "gfx_fs_desc_abi.h"      /* GFX_FS_DESC_SLOTS */

#ifdef __cplusplus
extern "C" {
#endif

/* struct lp_descriptor stride in lavapipe's set descriptor buffer:
 * binding N's descriptor starts at N * VP_DESC_STRIDE. */
#define VP_DESC_STRIDE 256

/* Stride of the RTU scene's instance table (the device encode's, see
 * pipe_as_arg_t), which sits immediately below the scene base: entry k for
 * gl_InstanceID k starts at base - VP_RTU_INST_TABLE_STRIDE * (k + 1) and holds
 * lavapipe's lvp_bvh_instance_node for it. */
#define VP_RTU_INST_TABLE_STRIDE 128   /* PIPE_AS_INST_ENTRY_BYTES */

/* lavapipe's ray-tracing launch command (LVP_TRACE_RAYS_*): a
 * VkTraceRaysIndirectCommand2KHR followed by the bytes of scratch each
 * invocation needs. */
#define VP_TRACE_RAYS_SCRATCH_OFFSET 104
#define VP_TRACE_RAYS_CMD_SIZE       112

/* A raw compute shader buffer bound at set_shader_buffers slot `slot`
 * (not a descriptor-set SSBO). vp_launch uploads `host[0,size)` to device
 * memory and writes its device address into arg[VP_ARG_SSBO_BASE + slot],
 * where the kernel's load_ssbo(imm slot, off) reads it. Upload-only: these
 * are input buffers (e.g. the RT trace-ray command buffer). */
struct vp_ssbo {
   const void *host;   /* mapped host bytes */
   uint32_t    size;   /* buffer_size */
   unsigned    slot;   /* set_shader_buffers binding index */
   bool        trace_cmd; /* this slot is an RT VkTraceRaysIndirectCommand2KHR:
                           * its SBT shader-record device-address fields are
                           * host pointers and must be relocated on upload. */
};

/* One descriptor blob's sideband sources: entry k is the resident SW-sampler
 * descriptor of the sampled image whose lp_descriptor sits at byte slot[k] of the
 * blob, and formats[n], when present, the VX texel format of the image view in
 * descriptor slot n (0 for any other slot). vp_desc_sideband_upload places the
 * entries and the blob's slot sideband; the blob itself is left as it was
 * written. */
struct vp_tex_heap {
   uint32_t                 count;
   const uint32_t          *slot;
   const gfx_sw_texstate_t *entries;
   const uint32_t          *formats;
   /* The shader samples through this blob's sideband, which is then uploaded
    * even with no view in the blob: every slot reads the null view. */
   bool                     sampled;
};

/* One dispatch's partner tables (VP_DESC_SLOT_PARTNER): for partner j and blob
 * n, index[j * GFX_FS_DESC_SLOTS + n] holds slots[n] entry numbers into
 * entries[], one per lp_descriptor slot of the blob, -1 where none applies. */
struct vp_tex_partners {
   uint32_t           num;
   uint32_t           slots[GFX_FS_DESC_SLOTS];
   int32_t           *index[VP_MAX_TEX_PARTNERS * GFX_FS_DESC_SLOTS];
   gfx_sw_texstate_t *entries;
   uint32_t           count;
};

/* Upload `p`'s entries, tables and directory. *dir_dev is the directory's device
 * address, 0 without partners. *buf and the host staging *stage outlive the
 * queue's finish; the caller releases and frees them. */
bool vp_tex_partners_upload(vx_device_h dev, vx_queue_h q, const struct vp_tex_partners *p,
                            vx_buffer_h *buf, void **stage, uint64_t *dir_dev);
void vp_tex_partners_free(struct vp_tex_partners *p);

/* Upload a shader's `num` (texture, separate sampler) pair entries
 * (VP_DESC_SLOT_TEXPAIR); *dev_out is their device address, 0 without pairs.
 * An entry that names no view (base 0) samples the null view. *buf and the host
 * staging *stage outlive the queue's finish; the caller releases and frees
 * them. */
bool vp_tex_pairs_upload(vx_device_h dev, vx_queue_h q, const gfx_sw_texstate_t *pairs,
                         uint32_t num, vx_buffer_h *buf, void **stage, uint64_t *dev_out);

/* A dispatch's constant buffers by lavapipe index: push constants at 0,
 * descriptor set N's blob (an array of struct lp_descriptor) at N+1; NULL/0
 * when unbound. heap[i] holds the bindless SW-sampler descriptors of blob i's
 * sampled images. */
struct vp_cbufs {
   const void        *data[GFX_FS_DESC_SLOTS];
   uint32_t           size[GFX_FS_DESC_SLOTS];
   struct vp_tex_heap heap[GFX_FS_DESC_SLOTS];
   /* The kernel's (texture, separate sampler) pairs' SW-sampler descriptors,
    * in vp_nir_tex_pairs order; the kernel reaches them at descriptor-table
    * slot VP_DESC_SLOT_TEXPAIR. */
   const gfx_sw_texstate_t *pairs;
   uint32_t           num_pairs;
   struct vp_tex_partners partners;
   /* VORTEXPIPE_TEX_KEY_CHECK on a texture-class variant: where the launch
    * leaves the word the kernel flags a class mismatch in (descriptor-table
    * slot VP_DESC_SLOT_TEXKEY); NULL for none. */
   uint32_t          *texkey_result;
};

/* A submission's buffer-device-address translation table (struct vp_bda_table
 * on the device) and the resident ranges behind it. Range k of the table is
 * mem[k], resident in res[k] (borrowed from the screen) at off[k]. */
struct vp_bda {
   vx_buffer_h          buf;
   uint64_t             dev_addr;
   uint8_t             *tab;     /* host copy; the stores' dirty marks come back here */
   uint32_t             bytes;
   uint32_t             mark_bytes;  /* the header and ranges: what the read-back needs */
   uint32_t             count;
   struct vp_mem_range *mem;
   vx_buffer_h         *res;
   uint32_t            *off;
   /* Per range: imported, so a store needs no carrying back. */
   bool                *shared;
};

/* Make every mapped device-memory allocation resident, enqueue its upload and
 * the table's on `q`. With `any` false nothing is built and dev_addr stays 0. */
bool vp_bda_begin(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q,
                  bool any, struct vp_bda *b);

/* Enqueue the table's read-back, after the work that uses it and before the
 * finish that drains it. */
bool vp_bda_enqueue_readback(vx_queue_h q, struct vp_bda *b);

/* After that finish: carry every range a shader stored to back to its host
 * mapping, which is what the buffer device address names. */
bool vp_bda_writeback(vx_queue_h q, struct vp_bda *b);

/* After that finish: mark stale every copy built from a range a shader stored
 * to, as its stores flagged it in the table. */
void vp_bda_written(struct pipe_screen *screen, const struct vp_bda *b);

void vp_bda_release(struct vp_bda *b);

/* Upload `heap`'s entries for a blob of `blob_bytes`, followed by the blob's
 * slot sideband (struct vp_desc_sideband per lp_descriptor slot). *table_dev is
 * the sideband's device address, 0 when there is nothing to carry. *buf and the
 * host staging *stage outlive the queue's finish; the caller releases and frees
 * them. */
bool vp_desc_sideband_upload(vx_device_h dev, vx_queue_h q, const struct vp_tex_heap *heap,
                             uint32_t blob_bytes, vx_buffer_h *buf, void **stage,
                             uint64_t *table_dev);

/* Run a compiled Vortex compute kernel (.vxbin) on `dev`.
 *
 * `cb` holds the constant buffers; the kernel reaches them through a table of
 * their device addresses at arg[VP_ARG_DESC]. `descs[0, num_descs)` (from
 * vp_scan_descriptors) names the descriptors inside the blobs: each resource is
 * copied to Vortex device memory and its pointer in a private copy of the blob
 * rewritten to the device address, so the kernel's dereference resolves
 * on-device.
 * `ssbos[0, num_ssbos)` are raw set_shader_buffers slots relocated into
 * the arg block. The kernel runs over grid x block; writable descriptor
 * buffers are copied back. `lmem_size` is the per-workgroup shared memory.
 *
 * `uses_addr_table`: the kernel reaches memory through host addresses the
 * descriptor relocation never sees (buffer device addresses, descriptors indexed
 * at run time -- see vp_nir_uses_addr_table), so every
 * mapped device-memory allocation is made resident and uploaded, the kernel
 * translates through a table of them (arg[VP_ARG_BDA]), and the ranges it
 * stored to are written back.
 *
 * `module_io`/`kernel_io` are caller-owned residency slots, as on the draw
 * path: the kernel image is loaded onto the device by the first dispatch that
 * finds them NULL and reused by every dispatch after, so repeating a dispatch
 * costs no module reload. The caller owns the release, and must evict before
 * another shader takes the same device address -- compute and fragment shaders
 * both start at VP_STARTUP_FS, so only one of them can be resident.
 *
 * Returns true on success.
 */
/* Launch arguments the command processor reads from device memory when the
 * launch reaches it, so the host never waits for them: a grid record of three
 * uint32 workgroup counts, and a uint32 predicate (run iff non-zero, or iff
 * zero with pred_inv). Zero addresses are absent. A zero workgroup count skips
 * the launch on the device. */
struct vp_dev_args {
   uint64_t grid_addr;
   /* Each grid dimension is the record's count rounded up to 2^grid_shift. */
   uint8_t  grid_shift[3];
   uint64_t pred_addr;
   bool     pred_inv;
   /* A byte-count draw (vp_raster_draw): its vertex count is the uint32 byte
    * counter at count_addr, max(counter - count_bias, 0) / count_stride, in
    * count_per-vertex primitives, at most the draw's vertex count; 0 = none.
    * count_out[0] receives the vertices drawn and count_out[1] the vertices of
    * complete primitives past them. */
   uint64_t    count_addr;
   uint32_t    count_bias;
   uint32_t    count_stride;
   uint32_t    count_per;
   uint32_t   *count_out;
   /* Bytes the device copies from copy_buf (at copy_off) into shader buffer 0
    * at copy_dst before the launch reads it; 0 = none. */
   uint32_t    copy_size;
   vx_buffer_h copy_buf;
   uint32_t    copy_off;
   uint32_t    copy_dst;
};

/* Bring the device copy of [host, host+bytes) up to date and return its device
 * address in *out_addr. False when it has none, or none the command processor
 * can read (it needs 4-byte alignment). */
bool vp_dev_args_stage(struct pipe_screen *screen, vx_device_h dev,
                       const void *host, uint32_t bytes, uint64_t *out_addr);

/* vp_dev_args_stage, also naming the resident buffer and the offset in it. */
bool vp_dev_args_stage_buf(struct pipe_screen *screen, vx_device_h dev,
                           const void *host, uint32_t bytes, uint64_t *out_addr,
                           vx_buffer_h *out_buf, uint32_t *out_off);

/* Fill `x` from `a` for chaining on a launch. False when `a` asks for nothing. */
bool vp_dev_args_chain(const struct vp_dev_args *a, vx_launch_indirect_t *x);

/* A command that guards the `count` commands after it with `a`'s predicate. */
void vp_dev_args_guard(const struct vp_dev_args *a, uint32_t count,
                       vx_launch_info_t *li, vx_launch_indirect_t *x);

bool vp_launch(struct pipe_screen *screen, vx_device_h dev,
               const void *vxbin, size_t vxbin_size,
               vx_module_h *module_io, vx_kernel_h *kernel_io,
               const struct vp_cbufs *cb,
               const struct vp_desc *descs, uint32_t num_descs, bool uses_addr_table,
               const struct vp_ssbo *ssbos, uint32_t num_ssbos,
               const uint32_t grid[3], const uint32_t block[3],
               const uint32_t grid_base[3],
               uint32_t lmem_size, bool has_rtu,
               const struct vp_dev_args *dargs, bool rt_launch);

/* The vertex-buffer geometry feeding a VS kernel: the distinct vertex-buffer
 * resources the draw binds, plus the per-attribute layout. Each attribute may
 * come from its own buffer (an app that binds one buffer per attribute), so the
 * VS kernel fetches attribute `loc` of vertex `vid` at
 *   buf_data[attr_buf[loc]] + attr_offset[loc] + vid*attr_stride[loc].
 * NULL passed to vp_launch_vs means a self-contained VS (the corner arrays are
 * baked in -- gl_VertexIndex only, no vertex buffer). */
struct vp_vertex_input {
   uint32_t    num_bufs;         /* distinct bound vertex-buffer resources */
   const void *buf_data[VP_MAX_VERTEX_ATTRIBS]; /* host bytes of each distinct buffer */
   uint32_t    buf_size[VP_MAX_VERTEX_ATTRIBS]; /* length of each buffer in bytes */
   uint32_t    num_attrs;
   uint32_t    attr_loc[VP_MAX_VERTEX_ATTRIBS];    /* VS input driver_location */
   uint32_t    attr_buf[VP_MAX_VERTEX_ATTRIBS];    /* which buf_data[] it fetches from */
   uint32_t    attr_offset[VP_MAX_VERTEX_ATTRIBS]; /* byte offset in its buffer */
   uint32_t    attr_stride[VP_MAX_VERTEX_ATTRIBS]; /* bytes between consecutive vertices */
   /* 0 = per-vertex; otherwise the attribute advances once every `divisor`
    * instances (VK_EXT_vertex_attribute_divisor). */
   uint32_t    attr_divisor[VP_MAX_VERTEX_ATTRIBS];
   uint32_t    attr_limit[VP_MAX_VERTEX_ATTRIBS];  /* see vp_attr_limit */
};

/* Entries past the last location: an out-of-range fetch reads its own table
 * entry instead of the buffer, up to 32 bytes (R64G64B64A64), so the table
 * extends that far past the final entry. */
#define VP_ATTR_TABLE_PAD 1
#define VP_ATTR_TABLE_WORDS ((VP_MAX_VERTEX_ATTRIBS + VP_ATTR_TABLE_PAD) * VP_ATTR_ENTRY_WORDS)

/* Fill a VS attribute table (VP_ATTR_TABLE_WORDS words) from `vin`, given each
 * distinct buffer's device base. */
void vp_attr_table_fill(uint32_t *table, const struct vp_vertex_input *vin,
                        const uint64_t *buf_dev);

/* Run a compiled Vortex vertex-shader kernel (.vxbin) on `dev`. One
 * thread per vertex; the kernel writes one transformed record per vertex
 * into a device buffer (arg slot 0). When `vin` is non-NULL its vertex
 * buffer is uploaded and an attribute table (arg slot 1) lets the kernel
 * fetch per-vertex inputs.
 *
 * The transformed vertices are left RESIDENT: on success *out_buf / *out_addr
 * receive the device buffer + its base address, which the caller owns and
 * must vx_buffer_release. The on-device front end (vp_raster_draw's setup_k)
 * consumes them directly; only the llvmpipe-raster fallback reads them back to
 * host (vp_buffer_readback). `out_bytes` is the logical count*stride size. */
bool vp_launch_vs(struct pipe_screen *screen, vx_device_h dev,
                  const void *vxbin, size_t vxbin_size,
                  uint32_t vertex_count, uint32_t out_bytes,
                  const struct vp_vertex_input *vin,
                  vx_buffer_h *out_buf, uint64_t *out_addr);

/* Copy a resident device buffer back to host memory (one-shot, own queue).
 * Used on the llvmpipe-raster fallback to hand the kept-resident VS output to
 * llvmpipe as a host vertex buffer. */
bool vp_buffer_readback(vx_device_h dev, vx_buffer_h buf,
                        void *host, uint32_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* VP_LAUNCH_H */
