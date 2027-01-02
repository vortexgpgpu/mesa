/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_launch -- Phase 2 #5: dispatch a compiled kernel on the Vortex
 * device.
 *
 * Builds the kernel argument block the translated kernel expects
 * (vp_nir_to_llvm: kernel_main(ptr arg) reads buffer addresses as
 * arg[i] -- an array of i64 device addresses), copies the SSBO
 * host<->device, and drives the vortex2 runtime: queue -> upload ->
 * vx_enqueue_launch -> read back. add1/vecadd-class single-SSBO
 * kernels (binding 0); the multi-binding descriptor-stride case is
 * a later generalization.
 */

#define _GNU_SOURCE
#include "vp_launch.h"
#include "vp_private.h"        /* vp_screen_resident_addr */
#include "gfx_fs_desc_abi.h"     /* GFX_FS_DESC_SLOTS (VS constant-buffer table) */
#include "gfx_frontend_abi.h"    /* pipe_as_arg_t, PIPE_AS_INST_ENTRY_BYTES */
#include "vulkan/runtime/bvh/vk_bvh.h"   /* the IR the encode kernel reads */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <inttypes.h>

#include "util/log.h"
#include "util/hash_table.h"

/* The i64 arg-block layout (VP_ARG_SLOTS, VP_ARG_SSBO_BASE) is the kernel ABI
 * defined in vp_nir_to_llvm.h — shared with the NIR->LLVM arg[i] reads. */

/* VP_CHECK wraps a Vortex runtime call: any vx_result_t != VX_SUCCESS is a
 * HARD ERROR — the operation we asked the runtime to perform on the device
 * failed. Log as mesa_loge so the host runtime / test harness can detect
 * the failure (vp_launch returns false on goto done; the test harness can
 * grep "MESA: error" or check stderr). DO NOT downgrade to mesa_logw: the
 * silent-fallback bug that ran tests on llvmpipe started here. */
#define VP_CHECK(call, what)                                            \
   do {                                                                 \
      vx_result_t _r = (call);                                          \
      if (_r != VX_SUCCESS) {                                           \
         mesa_loge("vortexpipe: launch: %s failed (%s)", (what),        \
                   vx_result_string(_r));                               \
         goto done;                                                     \
      }                                                                 \
   } while (0)

/* A buffer descriptor's lp_jit_buffer occupies the first bytes of its
 * struct lp_descriptor slot: the data pointer at +0 (8 bytes), the
 * byte size at +8 (4 bytes). VP_DESC_STRIDE lives in vp_launch.h. */
#define VP_JIT_BUF_PTR   0
#define VP_JIT_BUF_SIZE  8

/* A storage-image descriptor's lp_jit_image occupies the first bytes of its
 * lp_descriptor slot (image union at offset 0), its base pointer at +0 (aliasing
 * lp_jit_buffer.ptr); vp_desc_image_bytes sizes it. */
#define VP_JIT_IMG_BASE        0

/* ---- acceleration-structure (BVH) device copy (Phase 7.6) --------- *
 *
 * lavapipe builds the BVH on the CPU; the Vortex traversal kernel
 * walks it, so it must be copied into Vortex device memory. Layout
 * constants mirror struct lvp_bvh_header / lvp_bvh_instance_node in
 * src/gallium/frontends/lavapipe/lvp_acceleration_structure.h:
 *
 *   lvp_bvh_header { vk_aabb bounds;          // 24 B
 *                    uint32 serialization_size, instance_count,
 *                           leaf_nodes_offset, padding; }
 *
 * A box node's two children are BVH-relative uint32 offsets, so they
 * survive the copy unchanged. Only an instance node's bvh_ptr is an
 * absolute pointer (TLAS -> BLAS) and is relocated to the device copy.
 * serialization_size folds in a fixed serialization header plus eight
 * bytes per instance, so the buffer size is recoverable from it. */
#define VP_BVH_SERIALIZATION_SIZE  24   /* uint32, after vk_aabb bounds */
#define VP_BVH_INSTANCE_COUNT      28   /* uint32 */
#define VP_BVH_LEAF_NODES_OFFSET   32   /* uint32 */
#define VP_BVH_INSTANCE_NODE_SIZE  120  /* sizeof(struct lvp_bvh_instance_node) */
#define VP_ACCEL_SERIALIZATION_HDR 56   /* sizeof(lvp_accel_struct_serialization_header) */
#define VP_BVH_MAX_BYTES           (16u << 20)
#define VP_MAX_BVH                 64

/* Device buffers + host staging blobs created while copying one
 * acceleration structure's BVHs; both must outlive vx_queue_finish. */
struct vp_as_ctx {
   vx_device_h dev;
   vx_queue_h  q;
   vx_buffer_h bufs[VP_MAX_BVH];
   unsigned    n_bufs;
   void       *stages[VP_MAX_BVH];
   unsigned    n_stages;
   struct pipe_screen *screen;
   bool        has_rtu;   /* the RTU walks its own scene; otherwise a verbatim copy */
   bool        ok;
};

/* Copy one lavapipe BVH (TLAS or BLAS) into Vortex device memory and
 * return its device address. A TLAS's instance nodes carry absolute
 * bvh_ptr links to their BLASes; those are copied recursively and the
 * link rewritten to the device address. Box-node children are
 * BVH-relative and need no fixup. */
static uint64_t
vp_copy_as(struct vp_as_ctx *c, const void *bvh_host)
{
   const uint8_t *h = bvh_host;
   uint32_t ser = 0, inst = 0, leaf_off = 0;
   memcpy(&ser,      h + VP_BVH_SERIALIZATION_SIZE, sizeof ser);
   memcpy(&inst,     h + VP_BVH_INSTANCE_COUNT,     sizeof inst);
   memcpy(&leaf_off, h + VP_BVH_LEAF_NODES_OFFSET,  sizeof leaf_off);

   if (ser <= VP_ACCEL_SERIALIZATION_HDR + 8u * inst) {
      mesa_loge("vortexpipe: launch: implausible BVH header");
      c->ok = false;
      return 0;
   }
   uint32_t size = ser - VP_ACCEL_SERIALIZATION_HDR - 8u * inst;
   if (size == 0 || size > VP_BVH_MAX_BYTES ||
       c->n_stages >= VP_MAX_BVH || c->n_bufs >= VP_MAX_BVH) {
      mesa_loge("vortexpipe: launch: BVH too large / too many BVHs");
      c->ok = false;
      return 0;
   }

   /* private copy so instance-node bvh_ptr fields can be relocated */
   uint8_t *stage = malloc(size);
   if (!stage) {
      c->ok = false;
      return 0;
   }
   memcpy(stage, bvh_host, size);
   c->stages[c->n_stages++] = stage;

   for (uint32_t i = 0; i < inst; i++) {
      uint8_t  *node = stage + leaf_off + (size_t)i * VP_BVH_INSTANCE_NODE_SIZE;
      uint64_t  blas_host = 0;
      memcpy(&blas_host, node, sizeof blas_host);   /* lvp_bvh_instance_node.bvh_ptr */
      if (blas_host) {
         uint64_t blas_dev = vp_copy_as(c, (const void *)(uintptr_t)blas_host);
         if (!c->ok)
            return 0;
         memcpy(node, &blas_dev, sizeof blas_dev);
      }
   }

   vx_buffer_h b = NULL;
   uint64_t dev_addr = 0;
   if (vx_buffer_create(c->dev, size, VX_MEM_READ, &b) != VX_SUCCESS) {
      c->ok = false;
      return 0;
   }
   c->bufs[c->n_bufs++] = b;
   if (vx_buffer_address(b, &dev_addr) != VX_SUCCESS ||
       vx_enqueue_write(c->q, b, 0, stage, size, 0, NULL, NULL) != VX_SUCCESS) {
      c->ok = false;
      return 0;
   }
   return dev_addr;
}

/* ── The RTU scene of an acceleration structure ──────────────────────
 * The device encodes it into the structure's own memory when the structure is
 * built (vp_raster_as_encode), at the driver offset lavapipe records in its
 * header: a TLAS's instance table (VP_RTU_INST_TABLE_STRIDE per instance), then
 * the scene. Its instances name their BLASes by device address, so the scene is
 * used where it lives: a launch resolves its address and brings the structure
 * and every BLAS it names up to date on the device, which moves nothing for
 * imported memory. */
#define VP_BVH_DRIVER_OFFSET 36   /* lvp_bvh_header.driver_offset */
static_assert(VP_RTU_INST_TABLE_STRIDE == PIPE_AS_INST_ENTRY_BYTES,
              "the shaders read the instance table the encode writes");
/* The IR layout gfx_as_k.h reads. */
static_assert(offsetof(struct vk_ir_header, active_leaf_count) == 24, "vk_ir_header");
static_assert(offsetof(struct vk_ir_header, ir_internal_node_count) == 28, "vk_ir_header");
static_assert(offsetof(struct vk_ir_header, ir_internal_node_count) + 4 <= VP_IR_HEADER_BYTES,
              "the encode reads the IR header's counts");
static_assert(sizeof(struct vk_ir_box_node) == 36 &&
              offsetof(struct vk_ir_box_node, children) == 24, "vk_ir_box_node");
static_assert(sizeof(struct vk_ir_triangle_node) == 72 &&
              offsetof(struct vk_ir_triangle_node, coords) == 24 &&
              offsetof(struct vk_ir_triangle_node, triangle_id) == 60 &&
              offsetof(struct vk_ir_triangle_node, geometry_id_and_flags) == 68,
              "vk_ir_triangle_node");
static_assert(sizeof(struct vk_ir_aabb_node) == 32 &&
              offsetof(struct vk_ir_aabb_node, primitive_id) == 24 &&
              offsetof(struct vk_ir_aabb_node, geometry_id_and_flags) == 28, "vk_ir_aabb_node");
static_assert(sizeof(struct vk_ir_instance_node) == 96, "vk_ir_instance_node");
#define RTU_SCENE_HDR_ACTIVE 12   /* the scene's active leaf count */

static uint32_t
vp_as_bytes(const uint8_t *h)
{
   uint32_t ser = 0, inst = 0;
   memcpy(&ser,  h + VP_BVH_SERIALIZATION_SIZE, sizeof ser);
   memcpy(&inst, h + VP_BVH_INSTANCE_COUNT,     sizeof inst);
   if (ser <= VP_ACCEL_SERIALIZATION_HDR + 8u * inst)
      return 0;
   return ser - VP_ACCEL_SERIALIZATION_HDR - 8u * inst;
}

/* The structure at `h` resident and current on the device, enqueued on `q`:
 * its device address, or 0. */
static uint64_t
vp_as_resident(struct pipe_screen *screen, vx_queue_h q, const uint8_t *h, uint32_t size)
{
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   const uint64_t dev = vp_screen_resident_addr(screen, h, size, &buf, &off);
   if (!dev || !vp_screen_resident_upload(screen, q, h, size))
      return 0;
   return dev;
}

/* The device address of the RTU scene of the BLAS lavapipe's instance node
 * `blas` names, after making it resident: 0 for a null instance or a BLAS with
 * nothing to walk. `seen` maps BLASes already resolved for this structure. */
static bool
vp_blas_scene(struct pipe_screen *screen, vx_queue_h q, struct hash_table_u64 *seen,
              uint64_t blas, uint64_t *out)
{
   *out = 0;
   if (!blas)
      return true;
   void *hit = _mesa_hash_table_u64_search(seen, blas);
   if (hit) {
      *out = (uint64_t)(uintptr_t)hit - 1u;
      return true;
   }
   const uint8_t *bh = (const uint8_t *)(uintptr_t)blas;
   uint32_t inst = 0, drv = 0, active = 0;
   memcpy(&inst, bh + VP_BVH_INSTANCE_COUNT, sizeof inst);
   memcpy(&drv,  bh + VP_BVH_DRIVER_OFFSET,  sizeof drv);
   const uint32_t bsize = vp_as_bytes(bh);
   if (!bsize || !drv)
      return false;
   const uint32_t scene = drv + inst * VP_RTU_INST_TABLE_STRIDE;
   memcpy(&active, bh + scene + RTU_SCENE_HDR_ACTIVE, sizeof active);
   const uint64_t dev = vp_as_resident(screen, q, bh, bsize);
   if (!dev)
      return false;
   if (active)
      *out = dev + scene;
   _mesa_hash_table_u64_insert(seen, blas, (void *)(uintptr_t)(*out + 1u));
   return true;
}

/* Bytes of the build IR the encode of `info` reads: its leaf slots, then its
 * box nodes. */
uint32_t
vp_as_ir_bytes(const struct pipe_accel_encode_info *info)
{
   const struct vk_ir_header *irh = (const struct vk_ir_header *)(uintptr_t)info->ir_header;
   const uint32_t leaf = info->geometry == PIPE_AS_GEOM_TRIANGLES ? sizeof(struct vk_ir_triangle_node)
                       : info->geometry == PIPE_AS_GEOM_AABBS     ? sizeof(struct vk_ir_aabb_node)
                                                                  : sizeof(struct vk_ir_instance_node);
   return info->leaf_count * leaf + irh->ir_internal_node_count * sizeof(struct vk_ir_box_node);
}

/* For each of the TLAS's `slots` instance slots, the scene of the BLAS it
 * names (vp_blas_scene); every BLAS is made resident once. */
bool
vp_as_blas_scenes(struct pipe_screen *screen, vx_queue_h q, const void *tlas_host,
                  uint32_t slots, uint64_t *out)
{
   const uint8_t *h = tlas_host;
   uint32_t leaves = 0;
   memcpy(&leaves, h + VP_BVH_LEAF_NODES_OFFSET, sizeof leaves);
   struct hash_table_u64 *seen = _mesa_hash_table_u64_create(NULL);
   if (!seen)
      return false;
   bool ok = true;
   for (uint32_t i = 0; ok && i < slots; i++) {
      uint64_t blas = 0;
      memcpy(&blas, h + leaves + (size_t)i * VP_BVH_INSTANCE_NODE_SIZE, sizeof blas);
      ok = vp_blas_scene(screen, q, seen, blas, &out[i]);
   }
   _mesa_hash_table_u64_destroy(seen);
   return ok;
}

static uint64_t
vp_rtu_scene(struct vp_as_ctx *c, const void *as_host)
{
   const uint8_t *h = as_host;
   uint32_t inst = 0, drv = 0;
   memcpy(&inst, h + VP_BVH_INSTANCE_COUNT, sizeof inst);
   memcpy(&drv,  h + VP_BVH_DRIVER_OFFSET,  sizeof drv);
   const uint32_t size = vp_as_bytes(h);
   if (!drv || !size) {
      mesa_loge("vortexpipe: launch: acceleration structure has no RTU scene");
      c->ok = false;
      return 0;
   }
   const uint64_t dev = vp_as_resident(c->screen, c->q, h, size);
   if (!dev) {
      c->ok = false;
      return 0;
   }
   /* A TLAS's instance slots, an inactive one included; lavapipe zeroes a
    * slot the tree does not reference. */
   if (inst) {
      uint64_t *scenes = malloc((size_t)inst * sizeof(uint64_t));
      if (!scenes || !vp_as_blas_scenes(c->screen, c->q, h, inst, scenes)) {
         free(scenes);
         c->ok = false;
         return 0;
      }
      free(scenes);
   }
   return dev + drv + inst * VP_RTU_INST_TABLE_STRIDE;
}

/* A draw reaches its descriptors through its own loops and tears them down at
 * its own point, but the relocation itself is the same work as a dispatch's.
 * The context stays opaque to the draw: every device buffer and staging blob
 * the copy allocates has to outlive vx_queue_finish, and handing out the struct
 * would make that lifetime the caller's to reconstruct rather than to observe. */
struct vp_as_ctx *
vp_as_begin(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q, bool has_rtu)
{
   struct vp_as_ctx *c = calloc(1, sizeof *c);
   if (!c) {
      return NULL;
   }
   c->screen  = screen;
   c->dev     = dev;
   c->q       = q;
   c->has_rtu = has_rtu;
   c->ok      = true;
   return c;
}

/* Device address of the acceleration structure whose host root is `tlas_host`,
 * transcoded to the RTU's scene format where the device has one and copied
 * verbatim otherwise. Returns 0 without recording a failure for a null handle,
 * which is a descriptor the shader never binds rather than an error. */
uint64_t
vp_as_relocate(struct vp_as_ctx *c, uint64_t tlas_host)
{
   if (!c || !c->ok || !tlas_host) {
      return 0;
   }
   return c->has_rtu ? vp_rtu_scene(c, (const void *)(uintptr_t)tlas_host)
                     : vp_copy_as(c, (const void *)(uintptr_t)tlas_host);
}

bool
vp_as_ok(const struct vp_as_ctx *c)
{
   return c && c->ok;
}

/* Release everything the relocations allocated. Called after vx_queue_finish,
 * never before: the uploads are asynchronous and read the staging blobs. */
void
vp_as_end(struct vp_as_ctx *c)
{
   if (!c) {
      return;
   }
   for (unsigned i = 0; i < c->n_bufs; i++) {
      if (c->bufs[i]) {
         vx_buffer_release(c->bufs[i]);
      }
   }
   for (unsigned i = 0; i < c->n_stages; i++) {
      free(c->stages[i]);
   }
   free(c);
}

/* Every mapped device-memory allocation is made resident, uploaded, and entered
 * in the table. */
bool
vp_bda_begin(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q,
             bool any, struct vp_bda *b)
{
   memset(b, 0, sizeof(*b));
   if (!any)
      return true;   /* no stage reads a table: dev_addr stays 0 */
   int n = vp_screen_mem_ranges(screen, NULL, 0);
   if (n > 0) {
      b->mem = calloc((size_t)n, sizeof *b->mem);
      b->res = calloc((size_t)n, sizeof *b->res);
      b->off = calloc((size_t)n, sizeof *b->off);
      b->shared = calloc((size_t)n, sizeof *b->shared);
      if (!b->mem || !b->res || !b->off || !b->shared ||
          vp_screen_mem_ranges(screen, b->mem, (unsigned)n) != n) {
         mesa_loge("vortexpipe: launch: device-address table OOM");
         return false;
      }
   } else {
      n = 0;
   }
   b->count = (uint32_t)n;
   /* The ranges, then an empty sentinel (calloc'd: host_lo == 0, size == 0)
    * that the shader's search may read and a store hitting no range marks
    * (vp_bda_xlate); nothing on the host reads it back. */
   b->mark_bytes = (uint32_t)(sizeof(struct vp_bda_table) +
                              ((size_t)n + 1) * sizeof(struct vp_bda_range));
   /* Then, when the ranges allow it, the block index: the window from the
    * lowest range start to the highest end, cut in blocks of 2^shift bytes,
    * where shift is the largest every range start is aligned to. No range
    * starts inside a block, so the range that can hold an address in block i
    * is the last one starting at or below the block's start: index[i]. One
    * more entry, index[nblk], names the sentinel for an address outside the
    * window. Too many blocks, or too many ranges for a 16-bit index, and the
    * shader binary-searches instead (nblk = 0). */
   uint32_t nblk = 0, shift = 0;
   uint64_t wbase = 0;
   if (n > 0 && n < UINT16_MAX) {
      shift = 31;
      for (int k = 0; k < n; k++) {
         const uint64_t lo = (uint64_t)(uintptr_t)b->mem[k].host;
         shift = MIN2(shift, lo ? (uint32_t)ffsll((long long)lo) - 1 : 31u);
      }
      wbase = (uint64_t)(uintptr_t)b->mem[0].host;
      const uint64_t span = (uint64_t)(uintptr_t)b->mem[n - 1].host + b->mem[n - 1].size - wbase;
      const uint64_t blocks = (span + (1ull << shift) - 1) >> shift;
      if (blocks <= VP_BDA_MAX_BLOCKS && (blocks << shift) <= UINT32_MAX)
         nblk = (uint32_t)blocks;
   }
   b->bytes = b->mark_bytes;
   if (nblk)
      b->bytes += (uint32_t)align64((nblk + 1) * sizeof(uint16_t), 8);
   b->tab = calloc(1, b->bytes);
   if (!b->tab) {
      mesa_loge("vortexpipe: launch: device-address table OOM");
      return false;
   }
   struct vp_bda_table *hdr = (struct vp_bda_table *)b->tab;
   hdr->nblk  = nblk;
   hdr->shift = shift;
   hdr->base  = wbase;
   hdr->wsize = nblk << shift;
   if (nblk) {
      uint16_t *index = (uint16_t *)(b->tab + b->mark_bytes);
      int k = 0;
      for (uint32_t i = 0; i < nblk; i++) {
         const uint64_t start = wbase + ((uint64_t)i << shift);
         while (k + 1 < n && (uint64_t)(uintptr_t)b->mem[k + 1].host <= start)
            k++;
         index[i] = (uint16_t)k;
      }
      index[nblk] = (uint16_t)n;
   }
   ((struct vp_bda_table *)b->tab)->count = b->count;
   struct vp_bda_range *r = (struct vp_bda_range *)(b->tab + sizeof(struct vp_bda_table));
   for (int k = 0; k < n; k++) {
      uint64_t dev_addr = vp_screen_resident_addr(screen, b->mem[k].host,
                                                  b->mem[k].size, &b->res[k],
                                                  &b->off[k]);
      if (!dev_addr) {
         mesa_loge("vortexpipe: launch: no device memory for a device-address range");
         return false;
      }
      if (!vp_screen_resident_upload(screen, q, b->mem[k].host, b->mem[k].size))
         goto done;
      b->shared[k] = vp_screen_resident_shared(screen, b->mem[k].host, b->mem[k].size);
      r[k].host_lo = (uint64_t)(uintptr_t)b->mem[k].host;
      r[k].wlo     = nblk ? (uint32_t)(r[k].host_lo - wbase) : 0;
      r[k].size    = b->mem[k].size;
      r[k].dev_lo  = dev_addr;
   }
   if (n)
      vp_dbg("vortexpipe: address table: %d range(s), %u block(s) of 2^%u", n, nblk, shift);
   VP_CHECK(vx_buffer_create(dev, b->bytes, VX_MEM_READ_WRITE, &b->buf), "vx_buffer_create(bda)");
   VP_CHECK(vx_buffer_address(b->buf, &b->dev_addr), "vx_buffer_address(bda)");
   VP_CHECK(vx_enqueue_write(q, b->buf, 0, b->tab, b->bytes, 0, NULL, NULL),
            "vx_enqueue_write(bda)");
   return true;
done:
   return false;
}

bool
vp_bda_enqueue_readback(vx_queue_h q, struct vp_bda *b)
{
   /* The table's marks say which ranges a shader stored to: a mirrored one
    * comes home, and copies built from any of them go stale. */
   if (!b->count)
      return true;
   VP_CHECK(vx_enqueue_read(q, b->tab, b->buf, 0, b->mark_bytes, 0, NULL, NULL),
            "vx_enqueue_read(bda)");
   return true;
done:
   return false;
}

void
vp_bda_written(struct pipe_screen *screen, const struct vp_bda *b)
{
   if (!b->count)
      return;
   const struct vp_bda_range *r =
      (const struct vp_bda_range *)(b->tab + sizeof(struct vp_bda_table));
   for (uint32_t k = 0; k < b->count; k++) {
      if (r[k].dirty)
         vp_screen_tex_mirror_stale(screen, b->mem[k].host, b->mem[k].size);
   }
}

bool
vp_bda_writeback(vx_queue_h q, struct vp_bda *b)
{
   const struct vp_bda_range *r =
      (const struct vp_bda_range *)(b->tab + sizeof(struct vp_bda_table));
   bool any = false;
   for (uint32_t k = 0; k < b->count; k++) {
      if (b->shared[k] || !r[k].dirty)
         continue;
      VP_CHECK(vx_enqueue_read(q, (void *)(uintptr_t)b->mem[k].host, b->res[k],
                               b->off[k], b->mem[k].size, 0, NULL, NULL),
               "vx_enqueue_read(device-address range)");
      VP_XFER_ADD(down_bytes, b->mem[k].size);
      any = true;
   }
   if (any)
      VP_CHECK(vp_queue_finish(q), "vx_queue_finish(bda)");
   return true;
done:
   return false;
}

/* The view a null descriptor stands for: one RGBA32UI texel of zeros, so every
 * sample of it reads (0, 0, 0, 0) as robustness2 requires, and no levels, so a
 * size or level query of it answers 0. `zero_dev` is the device address of
 * VP_NULL_TEXEL_BYTES zeroed bytes. RGBA32UI rather than an 8-bit format: every
 * operation reads the same zeros either way, but a word format takes the software
 * sampler's fast path (gfx_tex_*_words), where a null descriptor sampled in a loop
 * otherwise runs the general sampler's packed path a texel at a time. */
#define VP_NULL_TEXEL_BYTES 16u

static void
vp_null_texstate(gfx_sw_texstate_t *e, uint64_t zero_dev)
{
   memset(e, 0, sizeof(*e));
   e->base   = zero_dev;
   e->format = VX_TEX_FORMAT_RGBA32UI;
   e->width  = 1;
   e->height = 1;
}

bool
vp_desc_sideband_upload(vx_device_h dev, vx_queue_h q, const struct vp_tex_heap *heap,
                        uint32_t blob_bytes, vx_buffer_h *buf, void **stage,
                        uint64_t *table_dev)
{
   *buf = NULL;
   *stage = NULL;
   *table_dev = 0;
   if (!heap->sampled && !heap->count && !heap->formats)
      return true;
   /* One entry past the heap's is the null view a slot without one (a null or
    * unwritten descriptor) samples. */
   const uint32_t ent_bytes = (heap->count + 1) * (uint32_t)sizeof(gfx_sw_texstate_t);
   const uint32_t tab_off = align(ent_bytes + VP_NULL_TEXEL_BYTES, 8u);
   const uint32_t slots = DIV_ROUND_UP(blob_bytes, VP_DESC_STRIDE);
   const uint32_t bytes = tab_off + slots * (uint32_t)sizeof(struct vp_desc_sideband);
   uint8_t *s = calloc(1, bytes);
   if (!s) {
      mesa_loge("vortexpipe: launch: descriptor sideband OOM");
      return false;
   }
   *stage = s;
   uint64_t dev_addr = 0;
   VP_CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ, buf), "vx_buffer_create(sideband)");
   VP_CHECK(vx_buffer_address(*buf, &dev_addr), "vx_buffer_address(sideband)");
   if (heap->count)
      memcpy(s, heap->entries, heap->count * sizeof(gfx_sw_texstate_t));
   vp_null_texstate((gfx_sw_texstate_t *)s + heap->count, dev_addr + ent_bytes);
   struct vp_desc_sideband *tab = (struct vp_desc_sideband *)(s + tab_off);
   for (uint32_t n = 0; n < slots; n++)
      tab[n].texstate = dev_addr + (uint64_t)heap->count * sizeof(gfx_sw_texstate_t);
   for (uint32_t k = 0; k < heap->count; k++)
      tab[heap->slot[k] / VP_DESC_STRIDE].texstate =
         dev_addr + (uint64_t)k * sizeof(gfx_sw_texstate_t);
   for (uint32_t n = 0; heap->formats && n < slots; n++)
      tab[n].image_format = heap->formats[n];
   VP_CHECK(vx_enqueue_write(q, *buf, 0, s, bytes, 0, NULL, NULL),
            "vx_enqueue_write(sideband)");
   *table_dev = dev_addr + tab_off;
   return true;
done:
   return false;
}

bool
vp_tex_partners_upload(vx_device_h dev, vx_queue_h q, const struct vp_tex_partners *p,
                       vx_buffer_h *buf, void **stage, uint64_t *dir_dev)
{
   *buf = NULL;
   *stage = NULL;
   *dir_dev = 0;
   if (!p->num)
      return true;
   /* One entry past the partners' is the null view a slot with no partner
    * samples. */
   const uint32_t ent_bytes = align((p->count + 1) * (uint32_t)sizeof(gfx_sw_texstate_t) +
                                    VP_NULL_TEXEL_BYTES, 8u);
   const uint32_t dir_words = p->num * GFX_FS_DESC_SLOTS;
   uint32_t tab_words = 0;
   for (uint32_t n = 0; n < GFX_FS_DESC_SLOTS; n++)
      tab_words += p->slots[n];
   tab_words *= p->num;
   const uint32_t bytes = ent_bytes + (dir_words + tab_words) * (uint32_t)sizeof(uint64_t);
   uint8_t *s = calloc(1, bytes);
   if (!s) {
      mesa_loge("vortexpipe: launch: texture partner tables OOM");
      return false;
   }
   *stage = s;
   uint64_t dev_addr = 0;
   VP_CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ, buf), "vx_buffer_create(partners)");
   VP_CHECK(vx_buffer_address(*buf, &dev_addr), "vx_buffer_address(partners)");
   if (p->count)
      memcpy(s, p->entries, p->count * sizeof(gfx_sw_texstate_t));
   vp_null_texstate((gfx_sw_texstate_t *)s + p->count,
                    dev_addr + (p->count + 1) * sizeof(gfx_sw_texstate_t));
   uint64_t *dir = (uint64_t *)(s + ent_bytes);
   uint32_t at = ent_bytes + dir_words * (uint32_t)sizeof(uint64_t);
   for (uint32_t j = 0; j < p->num; j++) {
      for (uint32_t n = 0; n < GFX_FS_DESC_SLOTS; n++) {
         const int32_t *idx = p->index[j * GFX_FS_DESC_SLOTS + n];
         if (!idx || !p->slots[n])
            continue;
         dir[j * GFX_FS_DESC_SLOTS + n] = dev_addr + at;
         uint64_t *tab = (uint64_t *)(s + at);
         for (uint32_t k = 0; k < p->slots[n]; k++)
            tab[k] = dev_addr + (uint64_t)(idx[k] >= 0 ? (uint32_t)idx[k] : p->count) *
                                sizeof(gfx_sw_texstate_t);
         at += p->slots[n] * (uint32_t)sizeof(uint64_t);
      }
   }
   VP_CHECK(vx_enqueue_write(q, *buf, 0, s, bytes, 0, NULL, NULL),
            "vx_enqueue_write(partners)");
   *dir_dev = dev_addr + ent_bytes;
   return true;
done:
   return false;
}

bool
vp_tex_pairs_upload(vx_device_h dev, vx_queue_h q, const gfx_sw_texstate_t *pairs,
                    uint32_t num, vx_buffer_h *buf, void **stage, uint64_t *dev_out)
{
   *buf = NULL;
   *stage = NULL;
   *dev_out = 0;
   if (!num)
      return true;
   /* The null view's zero texel follows the entries. */
   const uint32_t ent_bytes = num * (uint32_t)sizeof(gfx_sw_texstate_t);
   const uint32_t bytes = ent_bytes + VP_NULL_TEXEL_BYTES;
   gfx_sw_texstate_t *s = calloc(1, bytes);
   if (!s) {
      mesa_loge("vortexpipe: launch: texture pair entries OOM");
      return false;
   }
   *stage = s;
   uint64_t dev_addr = 0;
   VP_CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ, buf), "vx_buffer_create(tex pairs)");
   VP_CHECK(vx_buffer_address(*buf, &dev_addr), "vx_buffer_address(tex pairs)");
   memcpy(s, pairs, ent_bytes);
   for (uint32_t k = 0; k < num; k++)
      if (!s[k].base)
         vp_null_texstate(&s[k], dev_addr + ent_bytes);
   VP_CHECK(vx_enqueue_write(q, *buf, 0, s, bytes, 0, NULL, NULL),
            "vx_enqueue_write(tex pairs)");
   *dev_out = dev_addr;
   return true;
done:
   return false;
}

void
vp_tex_partners_free(struct vp_tex_partners *p)
{
   for (unsigned i = 0; i < ARRAY_SIZE(p->index); i++)
      free(p->index[i]);
   free(p->entries);
   memset(p, 0, sizeof *p);
}

void
vp_bda_release(struct vp_bda *b)
{
   if (b->buf)
      vx_buffer_release(b->buf);
   free(b->tab);
   free(b->mem);
   free(b->res);
   free(b->off);
   free(b->shared);
   memset(b, 0, sizeof(*b));
}

bool
vp_dev_args_stage(struct pipe_screen *screen, vx_device_h dev,
                  const void *host, uint32_t bytes, uint64_t *out_addr)
{
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   return vp_dev_args_stage_buf(screen, dev, host, bytes, out_addr, &buf, &off);
}

bool
vp_dev_args_stage_buf(struct pipe_screen *screen, vx_device_h dev,
                      const void *host, uint32_t bytes, uint64_t *out_addr,
                      vx_buffer_h *out_buf, uint32_t *out_off)
{
   bool ok = false;
   vx_queue_h q = NULL;
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   *out_addr = 0;
   const uint64_t addr = vp_screen_resident_addr(screen, host, bytes, &buf, &off);
   if (!addr || (addr & 3u))
      return false;
   VP_CHECK(vx_queue_create(dev, NULL, &q), "vx_queue_create(dev args)");
   if (!vp_screen_resident_upload(screen, q, host, bytes))
      goto done;
   VP_CHECK(vx_queue_finish(q, VX_TIMEOUT_INFINITE), "vx_queue_finish(dev args)");
   *out_addr = addr;
   *out_buf = buf;
   *out_off = off;
   ok = true;
done:
   if (q)
      vx_queue_release(q);
   return ok;
}

bool
vp_dev_args_chain(const struct vp_dev_args *a, vx_launch_indirect_t *x)
{
   if (!a || (!a->grid_addr && !a->pred_addr))
      return false;
   memset(x, 0, sizeof(*x));
   x->struct_size   = sizeof(*x);
   x->type          = VX_STRUCT_TYPE_LAUNCH_INDIRECT;
   x->record_addr   = a->grid_addr;
   x->grid_word[0]  = 0;
   x->grid_word[1]  = 1;
   x->grid_word[2]  = 2;
   for (unsigned d = 0; d < 3; d++)
      x->grid_shift[d] = a->grid_shift[d];
   x->pred_addr     = a->pred_addr;
   x->pred_ref      = 0;
   x->flags         = (a->pred_addr && a->pred_inv) ? VX_INDIRECT_PRED_INVERT : 0u;
   return true;
}

void
vp_dev_args_guard(const struct vp_dev_args *a, uint32_t count,
                  vx_launch_info_t *li, vx_launch_indirect_t *x)
{
   struct vp_dev_args p = { .pred_addr = a->pred_addr, .pred_inv = a->pred_inv };
   memset(li, 0, sizeof(*li));
   li->struct_size = sizeof(*li);
   vp_dev_args_chain(&p, x);
   x->flags     |= VX_INDIRECT_NO_LAUNCH;
   x->skip_count = count;
   li->next = x;
}

bool
vp_launch(struct pipe_screen *screen, vx_device_h dev,
          const void *vxbin, size_t vxbin_size,
          vx_module_h *module_io, vx_kernel_h *kernel_io,
          const struct vp_cbufs *cb,
          const struct vp_desc *descs, uint32_t num_descs, bool uses_addr_table,
          const struct vp_ssbo *ssbos, uint32_t num_ssbos,
          const uint32_t grid[3], const uint32_t block[3],
          const uint32_t grid_base[3],
          uint32_t lmem_size, bool has_rtu,
          const struct vp_dev_args *dargs, bool rt_launch)
{
   bool ok = false;
   vx_queue_h  q    = NULL;
   vx_module_h kmod = NULL;
   vx_kernel_h kbuf = NULL;
   vx_buffer_h cbufs[GFX_FS_DESC_SLOTS] = { NULL };  /* per-blob device copy */
   vx_buffer_h hbufs[GFX_FS_DESC_SLOTS] = { NULL };  /* per-blob bindless texture heap */
   void *hstages[GFX_FS_DESC_SLOTS] = { NULL };      /* and its host staging */
   vx_buffer_h tbuf = NULL;                          /* constant-buffer table */
   vx_buffer_h pbuf = NULL;                          /* separate texture/sampler pairs */
   void *pstage = NULL;
   vx_buffer_h xbuf = NULL;                          /* texture partner tables */
   void *xstage = NULL;
   vx_buffer_h kbuf_chk = NULL;                      /* texture-class check word */
   uint32_t kchk = 0;
   struct vp_bda bda = { 0 };                        /* BDA translation table */
   /* Resident device buffers are owned by the screen and outlive the dispatch,
    * so these are borrowed handles -- released here they would be freed out
    * from under the next dispatch that resolves to the same host range. */
   vx_buffer_h res[VP_MAX_DESCS]      = { 0 };  /* borrowed resident buffer    */
   uint32_t    res_off[VP_MAX_DESCS]  = { 0 };  /* range's offset within it    */
   void       *res_host[VP_MAX_DESCS] = { 0 };  /* its host backing            */
   /* Every range the kernel may store to, imported or not: copies built from
    * those bytes go stale with the dispatch. */
   const void *wr_host[VP_MAX_DESCS] = { 0 };
   uint32_t    wr_bytes[VP_MAX_DESCS] = { 0 };
   uint32_t    res_bytes[VP_MAX_DESCS]= { 0 };
   vx_buffer_h sres[VP_MAX_SSBO]      = { 0 };  /* per-slot raw-SSBO device buffer */
   vx_buffer_h sbt_res[VP_MAX_SSBO * 4] = { 0 }; /* relocated SBT shader-record buffers */
   vx_buffer_h scratch_buf = NULL;               /* a ray-tracing launch's stacks */
   uint32_t    n_sbt = 0;
   uint8_t    *cmd_copy[VP_MAX_SSBO]  = { 0 };  /* mutable trace-command copies */
   struct vp_as_ctx asc = { .ok = true };       /* acceleration-structure BVHs */
   uint8_t    *stages[GFX_FS_DESC_SLOTS] = { NULL };

   /* A private copy of each constant buffer: vp_launch rewrites the resource
    * pointers inside the descriptor blobs to device addresses. They must
    * outlive vx_queue_finish (vx_enqueue_write reads them asynchronously). */
   for (uint32_t i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      if (!cb->data[i] || !cb->size[i])
         continue;
      stages[i] = malloc(cb->size[i]);
      if (!stages[i]) {
         mesa_loge("vortexpipe: launch: descriptor staging OOM");
         goto done;
      }
      memcpy(stages[i], cb->data[i], cb->size[i]);
   }

   vx_queue_info_t qi = {
      .struct_size = sizeof(qi), .next = NULL,
      .priority = VX_QUEUE_PRIORITY_NORMAL, .flags = 0,
   };
   VP_CHECK(vx_queue_create(dev, &qi, &q), "vx_queue_create");
   asc.screen = screen;
   asc.dev = dev;
   asc.q   = q;
   asc.has_rtu = has_rtu;

   /* Load the kernel image straight from memory — no /tmp round-trip — and
    * leave it resident in the caller's slot, so a repeated dispatch of the same
    * pipeline reuses it. "main" is the public name vxbin.py assigns the single
    * conventional kernel (the C entry is "kernel_main"); match the native
    * runtime. */
   if (*module_io == NULL) {
      VP_CHECK(vx_module_load_bytes(dev, vxbin, vxbin_size, module_io),
               "vx_module_load_bytes");
      VP_CHECK(vx_module_get_kernel(*module_io, "main", kernel_io),
               "vx_module_get_kernel");
   }
   kbuf = *kernel_io;

   /* Buffer device addresses, resolved before any descriptor (vp_bda_begin). */
   if (!vp_bda_begin(screen, dev, q, uses_addr_table, &bda))
      goto done;

   /* Relocate each descriptor into the staged descriptor blob:
    *  - VP_DESC_BUFFER: copy the resource into device memory, rewrite
    *    lp_jit_buffer.ptr so load_ssbo/store_ssbo dereference on-device.
    *  - VP_DESC_AS: copy the BVH (TLAS + its BLASes) into device
    *    memory with instance-node links relocated, rewrite the
    *    accel_struct device address.
    *  - VP_DESC_IMAGE: copy the storage image into device memory,
    *    rewrite lp_jit_image.base, read back after the launch. */
   for (uint32_t i = 0; i < num_descs; i++) {
      const unsigned ci = descs[i].cbuf_index;
      if (ci >= GFX_FS_DESC_SLOTS || !stages[ci] ||
          descs[i].offset + VP_DESC_STRIDE > cb->size[ci])
         continue;
      uint8_t *slot = stages[ci] + descs[i].offset;

      if (descs[i].kind == VP_DESC_AS) {
         uint64_t tlas_host = 0;
         memcpy(&tlas_host, slot, sizeof tlas_host);   /* lp_descriptor.accel_struct */
         if (!tlas_host)
            continue;
         /* With the RTU, the scene encoded in the structure; the kernel's
          * vx_rt_trace consumes that. Otherwise a verbatim copy. */
         uint64_t tlas_dev = vp_as_relocate(&asc, tlas_host);
         if (!asc.ok) {
            mesa_loge("vortexpipe: launch: acceleration-structure copy failed");
            goto done;
         }
         memcpy(slot, &tlas_dev, sizeof tlas_dev);
         continue;
      }

      if (descs[i].kind == VP_DESC_IMAGE) {
         /* Storage image: rewrite lp_jit_image.base to the image's device
          * address, as the buffer path does -- the image itself when its
          * allocation is imported, else its resident copy, brought up to date
          * first and, when the shader may store to it, read back after the
          * dispatch. */
         uint64_t host_base = 0;
         memcpy(&host_base, slot + VP_JIT_IMG_BASE, sizeof host_base);
         uint32_t isize = vp_screen_image_bytes(screen, slot);
         if (host_base && !isize)
            vp_desc_image_null(slot);
         if (!host_base || !isize)
            continue;
         if (!vp_screen_image_sparse(screen, q, slot, &isize)) {
            mesa_loge("vortexpipe: launch: sparse image residency not on the device");
            goto done;
         }
         vp_desc_image_stamp_format(slot);
         void *img_upload = (void *)(uintptr_t)host_base;
         uint64_t dev_addr = vp_screen_resident_addr(screen, img_upload, isize,
                                                     &res[i], &res_off[i]);
         if (!dev_addr) {
            mesa_loge("vortexpipe: launch: no device memory for image");
            goto done;
         }
         if (!vp_screen_resident_upload(screen, q, img_upload, isize))
            goto done;
         memcpy(slot + VP_JIT_IMG_BASE, &dev_addr, sizeof dev_addr);
         if (descs[i].writable) {
            wr_host[i]  = img_upload;
            wr_bytes[i] = isize;
         }
         if (descs[i].writable && !vp_screen_resident_shared(screen, img_upload, isize)) {
            res_host[i]  = (void *)(uintptr_t)host_base;
            res_bytes[i] = isize;
         }
         continue;
      }

      /* VP_DESC_BUFFER */
      uint64_t host_ptr = 0;
      uint32_t nelem = 0;
      memcpy(&host_ptr, slot + VP_JIT_BUF_PTR,  sizeof host_ptr);
      memcpy(&nelem,    slot + VP_JIT_BUF_SIZE, sizeof nelem);
      if (!host_ptr || !nelem)
         continue;
      /* lp_jit_buffer.num_elements is a COUNT: bytes for an SSBO (elem_bytes 1),
       * dwords for a UBO (elem_bytes 4, DIV_ROUND_UP(size, sizeof(float))). */
      uint32_t size = nelem * (descs[i].elem_bytes ? descs[i].elem_bytes : 1);
      uint64_t dev_addr = vp_screen_resident_addr(screen,
                                                  (const void *)(uintptr_t)host_ptr,
                                                  size, &res[i], &res_off[i]);
      if (!dev_addr) {
         mesa_loge("vortexpipe: launch: no device memory for resource");
         goto done;
      }
      if (!vp_screen_resident_upload(screen, q, (const void *)(uintptr_t)host_ptr, size))
         goto done;
      memcpy(slot + VP_JIT_BUF_PTR, &dev_addr, sizeof dev_addr);
      if (descs[i].writable) {
         wr_host[i]  = (const void *)(uintptr_t)host_ptr;
         wr_bytes[i] = size;
      }
      /* Only a descriptor the shader stores to needs its device copy brought
       * back. A UBO cannot be written at all, and an SSBO this shader only
       * loads returns exactly the bytes that were just uploaded; an imported
       * one has no separate copy. */
      if (descs[i].writable &&
          !vp_screen_resident_shared(screen, (const void *)(uintptr_t)host_ptr, size)) {
         res_host[i]  = (void *)(uintptr_t)host_ptr;
         res_bytes[i] = size;
      }
   }

   /* Upload each constant buffer and its slot sideband, and the table of their
    * addresses.
    *
    * Descriptor-mode TEX depends on this staging. The texstates a launch
    * samples (sideband, pairs, partners) are written into new buffers for
    * every launch, through the command processor (vx_enqueue_write), and never
    * in place. The TEX unit caches them by device address and drops the cache
    * only on the tcache flush that the runtime inserts between launches
    * (Device::cp_ring_append_). A freed address may be reused, but only by a
    * later launch, after that flush. Writing texstates in place in a heap that
    * persists across launches (descriptor-buffer style), or with a CPU or
    * shader store not followed by a launch boundary, would leave stale slots:
    * such a path must invalidate the cache itself, or not use descriptor mode. */
   uint64_t cbuf_table[VP_DESC_TABLE_SLOTS] = { 0 };
   for (uint32_t i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      if (!stages[i])
         continue;
      if (!vp_desc_sideband_upload(dev, q, &cb->heap[i], cb->size[i], &hbufs[i], &hstages[i],
                                   &cbuf_table[VP_DESC_SLOT_SIDEBAND + i]))
         goto done;
      VP_CHECK(vx_buffer_create(dev, cb->size[i], VX_MEM_READ, &cbufs[i]),
               "vx_buffer_create(constant buffer)");
      VP_CHECK(vx_buffer_address(cbufs[i], &cbuf_table[i]),
               "vx_buffer_address(constant buffer)");
      VP_CHECK(vx_enqueue_write(q, cbufs[i], 0, stages[i], cb->size[i], 0, NULL, NULL),
               "vx_enqueue_write(constant buffer)");
   }
   /* An unbound slot reads as zeros, as llvmpipe's does: lavapipe binds no push
    * constants until a pipeline that declares them is given some, and a kernel
    * that reads them anyway must see 0, not whatever lies at address 0. */
   for (uint32_t i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      if (!stages[i] && !cbuf_table[i])
         cbuf_table[i] = vp_screen_zero_cbuf(screen, q);
   }
   if (!vp_tex_pairs_upload(dev, q, cb->pairs, cb->num_pairs, &pbuf, &pstage,
                            &cbuf_table[VP_DESC_SLOT_TEXPAIR]))
      goto done;
   if (!vp_tex_partners_upload(dev, q, &cb->partners, &xbuf, &xstage,
                               &cbuf_table[VP_DESC_SLOT_PARTNER]))
      goto done;
   if (cb->texkey_result) {
      *cb->texkey_result = 0;
      VP_CHECK(vx_buffer_create(dev, sizeof kchk, VX_MEM_READ_WRITE, &kbuf_chk),
               "vx_buffer_create(texture-class check)");
      VP_CHECK(vx_buffer_address(kbuf_chk, &cbuf_table[VP_DESC_SLOT_TEXKEY]),
               "vx_buffer_address(texture-class check)");
      VP_CHECK(vx_enqueue_write(q, kbuf_chk, 0, &kchk, sizeof kchk, 0, NULL, NULL),
               "vx_enqueue_write(texture-class check)");
   }
   uint64_t table_dev = 0;
   VP_CHECK(vx_buffer_create(dev, sizeof(cbuf_table), VX_MEM_READ, &tbuf),
            "vx_buffer_create(constant-buffer table)");
   VP_CHECK(vx_buffer_address(tbuf, &table_dev), "vx_buffer_address(constant-buffer table)");
   VP_CHECK(vx_enqueue_write(q, tbuf, 0, cbuf_table, sizeof(cbuf_table), 0, NULL, NULL),
            "vx_enqueue_write(constant-buffer table)");

   /* arg block: i64[VP_ARG_SLOTS]. In the current vortex2 API the runtime
    * stages the arg blob into a scratch slot at launch time -- we pass it
    * inline via args_host instead of allocating an args buffer. */
   uint64_t argblk[VP_ARG_SLOTS] = { 0 };
   argblk[VP_ARG_DESC] = table_dev;
   argblk[VP_ARG_BDA] = bda.dev_addr;
   /* vkCmdDispatchBase base offset -> gl_WorkGroupID (added in-shader). */
   if (grid_base) {
      argblk[VP_ARG_GRID_BASE_XY] = (uint64_t)grid_base[0]
                                  | ((uint64_t)grid_base[1] << 32);
      argblk[VP_ARG_GRID_BASE_Z]  = (uint64_t)grid_base[2];
   }

   /* Relocate each raw shader-buffer slot into the device and record its data
    * address in arg[VP_ARG_SSBO_BASE + slot]. Upload-only (input buffers). */
   bool args_copied = false;
   for (uint32_t s = 0; s < num_ssbos; s++) {
      unsigned slot = ssbos[s].slot;
      if (slot >= VP_MAX_SSBO || !ssbos[s].host || !ssbos[s].size)
         continue;
      /* The RT trace-ray command buffer (VkTraceRaysIndirectCommand2KHR)
       * embeds SBT shader-record *device addresses* that lavapipe fills with
       * HOST pointers -- the megashader dereferences the raygen record on-
       * device to select the raygen (gld==raygen-id) and would read garbage.
       * Copy each present SBT record to device memory and rewrite its pointer
       * in a private copy of the command buffer before upload. */
      const void *upload = ssbos[s].host;
      /* The bytes of scratch each invocation of a ray-tracing launch needs
       * follow the trace-rays command: the pipeline's stack lives there, one
       * slice per hardware thread. */
      if (rt_launch && ssbos[s].trace_cmd && ssbos[s].size >= VP_TRACE_RAYS_CMD_SIZE &&
          !scratch_buf) {
         uint32_t stride;
         memcpy(&stride, (const uint8_t *)ssbos[s].host + VP_TRACE_RAYS_SCRATCH_OFFSET,
                sizeof(stride));
         stride = align(stride, 16);
         uint64_t ncores = 0;
         VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &ncores), "vx_device_query(cores)");
         struct vp_screen *vps = vp_reg_get(screen);
         uint64_t bytes = ncores * vps->hw_num_warps * vps->hw_num_threads * (uint64_t)stride;
         if (stride && bytes <= UINT32_MAX) {
            VP_CHECK(vx_buffer_create(dev, (uint32_t)bytes, VX_MEM_READ_WRITE, &scratch_buf),
                     "vx_buffer_create(rt scratch)");
            uint64_t sdev = 0;
            VP_CHECK(vx_buffer_address(scratch_buf, &sdev), "vx_buffer_address(rt scratch)");
            argblk[VP_ARG_SCRATCH] = sdev;
            argblk[VP_ARG_SCRATCH_STRIDE] = stride;
            vp_dbg("vortexpipe: launch: ray-tracing scratch %u bytes x %" PRIu64 " threads",
                   stride, ncores * vps->hw_num_warps * vps->hw_num_threads);
         } else if (stride) {
            mesa_loge("vortexpipe: launch: ray-tracing stack of %u bytes per thread "
                      "exceeds device memory", stride);
            goto done;
         }
      }
      if (ssbos[s].trace_cmd && ssbos[s].size >= 96) {
         /* {device-address offset, size-field offset} for each SBT region:
          * raygen, miss, hit, callable (offsets per the Vulkan struct). */
         static const struct { uint32_t addr_off, size_off; } sbt[4] = {
            { 0, 8 }, { 16, 24 }, { 40, 48 }, { 64, 72 },
         };
         cmd_copy[slot] = malloc(ssbos[s].size);
         if (!cmd_copy[slot]) {
            mesa_loge("vortexpipe: launch: trace-cmd copy OOM");
            goto done;
         }
         memcpy(cmd_copy[slot], ssbos[s].host, ssbos[s].size);
         for (unsigned r = 0; r < 4; r++) {
            uint64_t haddr;
            uint64_t rsize;
            memcpy(&haddr, cmd_copy[slot] + sbt[r].addr_off, sizeof haddr);
            memcpy(&rsize, cmd_copy[slot] + sbt[r].size_off, sizeof rsize);
            if (!haddr || !rsize || rsize > (1u << 20) ||
                n_sbt >= VP_MAX_SSBO * 4)
               continue;
            vx_buffer_h *rb = &sbt_res[n_sbt++];
            VP_CHECK(vx_buffer_create(dev, (uint32_t)rsize, VX_MEM_READ, rb),
                     "vx_buffer_create(sbt)");
            uint64_t rdev = 0;
            VP_CHECK(vx_buffer_address(*rb, &rdev), "vx_buffer_address(sbt)");
            VP_CHECK(vx_enqueue_write(q, *rb, 0, (void *)(uintptr_t)haddr,
                                      (uint32_t)rsize, 0, NULL, NULL),
                     "vx_enqueue_write(sbt)");
            memcpy(cmd_copy[slot] + sbt[r].addr_off, &rdev, sizeof rdev);
         }
         upload = cmd_copy[slot];
      }

      VP_CHECK(vx_buffer_create(dev, ssbos[s].size, VX_MEM_READ_WRITE, &sres[slot]),
               "vx_buffer_create(ssbo)");
      uint64_t sdev = 0;
      VP_CHECK(vx_buffer_address(sres[slot], &sdev), "vx_buffer_address(ssbo)");
      VP_CHECK(vx_enqueue_write(q, sres[slot], 0, (void *)(uintptr_t)upload,
                                ssbos[s].size, 0, NULL, NULL),
               "vx_enqueue_write(ssbo)");
      /* A launch command whose arguments are in device memory takes them on
       * the device, after its host bytes and before the launch. */
      if (slot == 0 && dargs && dargs->copy_size) {
         if (dargs->copy_dst + dargs->copy_size > ssbos[s].size) {
            mesa_loge("vortexpipe: launch: indirect arguments overrun their command");
            goto done;
         }
         VP_CHECK(vx_enqueue_copy(q, sres[slot], dargs->copy_dst, dargs->copy_buf,
                                  dargs->copy_off, dargs->copy_size, 0, NULL, NULL),
                  "vx_enqueue_copy(indirect arguments)");
         args_copied = true;
      }
      argblk[VP_ARG_SSBO_BASE + slot] = sdev;
   }
   if (dargs && dargs->copy_size && !args_copied) {
      mesa_loge("vortexpipe: launch: indirect arguments with no command buffer (slot 0)");
      goto done;
   }

   /* A ray-tracing launch addresses its stack from the scratch slice; without
    * one (no trace-rays command, or no scratch size in it) the stack would
    * start at address 0 and every thread would share it. */
   if (rt_launch && !scratch_buf) {
      mesa_loge("vortexpipe: launch: ray-tracing launch without a per-invocation "
                "scratch size; refused");
      goto done;
   }

   /* dispatch: a device-sourced grid spans all three dimensions */
   const bool dev_grid = dargs && dargs->grid_addr;
   uint32_t ndim = (dev_grid || grid[2] > 1 || block[2] > 1) ? 3
                 : (grid[1] > 1 || block[1] > 1) ? 2 : 1;
   vx_launch_info_t li = {
      .struct_size = sizeof(li), .next = NULL,
      .kernel = kbuf,
      .args_host = argblk, .args_size = sizeof(argblk),
      .ndim = ndim,
      .grid_dim  = { grid[0],  grid[1],  grid[2]  },
      .block_dim = { block[0], block[1], block[2] },
      .lmem_size = lmem_size,
   };
   vx_launch_indirect_t ind;
   if (vp_dev_args_chain(dargs, &ind))
      li.next = &ind;
   VP_CHECK(vx_enqueue_launch(q, &li, 0, NULL, NULL), "vx_enqueue_launch");

   /* copy every written buffer back into its host backing */
   for (uint32_t i = 0; i < num_descs; i++) {
      if (!res[i] || !res_host[i])
         continue;
      VP_CHECK(vx_enqueue_read(q, res_host[i], res[i], res_off[i], res_bytes[i],
                               0, NULL, NULL), "vx_enqueue_read(resource)");
      VP_XFER_ADD(down_bytes, res_bytes[i]);
   }
   if (!vp_bda_enqueue_readback(q, &bda))
      goto done;
   if (kbuf_chk)
      VP_CHECK(vx_enqueue_read(q, &kchk, kbuf_chk, 0, sizeof kchk, 0, NULL, NULL),
               "vx_enqueue_read(texture-class check)");
   VP_CHECK(vp_queue_finish(q), "vx_queue_finish");
   if (cb->texkey_result)
      *cb->texkey_result = kchk;

   /* Carry back every device-address range the kernel stored to. */
   if (!vp_bda_writeback(q, &bda))
      goto done;
   for (uint32_t i = 0; i < num_descs; i++) {
      if (wr_host[i])
         vp_screen_tex_mirror_stale(screen, wr_host[i], wr_bytes[i]);
   }
   vp_bda_written(screen, &bda);

   ok = true;

done:
   vp_bda_release(&bda);
   for (uint32_t i = 0; i < VP_MAX_SSBO; i++)
      if (sres[i]) vx_buffer_release(sres[i]);
   for (uint32_t i = 0; i < n_sbt; i++)
      if (sbt_res[i]) vx_buffer_release(sbt_res[i]);
   if (scratch_buf)
      vx_buffer_release(scratch_buf);
   for (uint32_t i = 0; i < VP_MAX_SSBO; i++)
      free(cmd_copy[i]);
   for (unsigned i = 0; i < asc.n_bufs; i++)
      if (asc.bufs[i]) vx_buffer_release(asc.bufs[i]);
   for (unsigned i = 0; i < asc.n_stages; i++)
      free(asc.stages[i]);
   for (uint32_t i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      if (cbufs[i]) vx_buffer_release(cbufs[i]);
      if (hbufs[i]) vx_buffer_release(hbufs[i]);
      free(hstages[i]);
      free(stages[i]);
   }
   if (tbuf) vx_buffer_release(tbuf);
   if (pbuf) vx_buffer_release(pbuf);
   free(pstage);
   if (xbuf) vx_buffer_release(xbuf);
   free(xstage);
   if (kbuf_chk) vx_buffer_release(kbuf_chk);
   /* kbuf aliases *kernel_io and stays resident; the caller releases it. */
   if (q)    vx_queue_release(q);
   return ok;
}

void
vp_attr_table_fill(uint32_t *table, const struct vp_vertex_input *vin,
                   const uint64_t *buf_dev)
{
   memset(table, 0, VP_ATTR_TABLE_WORDS * sizeof(uint32_t));
   for (uint32_t i = 0; i < vin->num_attrs; i++) {
      const uint32_t loc = vin->attr_loc[i];
      if (loc >= VP_MAX_VERTEX_ATTRIBS)
         continue;
      uint32_t *e = &table[loc * VP_ATTR_ENTRY_WORDS];
      e[0] = (uint32_t)buf_dev[vin->attr_buf[i]] + vin->attr_offset[i];
      e[1] = vin->attr_stride[i];
      e[2] = vin->attr_divisor[i];
      e[3] = vin->attr_limit[i];
   }
}

bool
vp_launch_vs(struct pipe_screen *screen, vx_device_h dev,
             const void *vxbin, size_t vxbin_size,
             uint32_t vertex_count, uint32_t out_bytes,
             const struct vp_vertex_input *vin,
             vx_buffer_h *out_buf, uint64_t *out_addr)
{
   bool ok = false;
   vx_queue_h  q    = NULL;
   vx_module_h kmod = NULL;
   vx_kernel_h kbuf = NULL;
   vx_buffer_h obuf = NULL, tbuf = NULL, dtbuf = NULL;
   /* Borrowed from the screen's residency table -- one per distinct vertex
    * buffer, resident for the resource's life rather than the draw's. */
   vx_buffer_h vbufs_dev[VP_MAX_VERTEX_ATTRIBS] = { NULL };
   char vxpath[512];
   const char *vs_tmpdir = getenv("TMPDIR");
   if (!vs_tmpdir || !*vs_tmpdir)
      vs_tmpdir = "/tmp";
   snprintf(vxpath, sizeof vxpath, "%s/vortexpipe-vs.XXXXXX", vs_tmpdir);
   int  vxfd = -1;

   *out_buf  = NULL;
   *out_addr = 0;

   vxfd = mkstemp(vxpath);
   if (vxfd < 0) {
      mesa_loge("vortexpipe: vs launch: mkstemp failed");
      return false;
   }
   if (write(vxfd, vxbin, vxbin_size) != (ssize_t)vxbin_size) {
      mesa_loge("vortexpipe: vs launch: writing .vxbin failed");
      close(vxfd);
      unlink(vxpath);
      return false;
   }
   close(vxfd);

   vx_queue_info_t qi = {
      .struct_size = sizeof(qi), .next = NULL,
      .priority = VX_QUEUE_PRIORITY_NORMAL, .flags = 0,
   };
   VP_CHECK(vx_queue_create(dev, &qi, &q), "vx_queue_create");
   VP_CHECK(vx_module_load_file(dev, vxpath, &kmod),
            "vx_module_load_file");
   /* "main" is the public name vxbin.py assigns the single conventional
    * kernel (the C entry is "kernel_main"); match the native runtime. */
   VP_CHECK(vx_module_get_kernel(kmod, "main", &kbuf),
            "vx_module_get_kernel");

   /* Query device geometry so the VS launch maximises warp utilization:
    *   block_dim = round_up(vertex_count, num_threads), capped at the
    *               max CTA size (num_threads × num_warps). This keeps
    *               every active warp's tmask full (no partial trailing
    *               warp) and lets a CTA saturate one whole core.
    *   grid_dim  = ceil(vertex_count / block_dim) so the work spreads
    *               across cores (KMU hands one CTA to each free core).
    *
    * Pre-fix shape was grid=(1,1,1) block=(vertex_count,1,1) which:
    *   - silently truncated vertex_count > max_block_size at the DCR
    *     write (KMU's CTA_TID_WIDTH+1 cap),
    *   - left the trailing warp partially-masked when vertex_count
    *     wasn't a multiple of num_threads (degraded warp util),
    *   - sat all work on one core (the other num_cores-1 idle).
    *
    * Padding policy: the device output buffer is sized to grid × block
    * × stride. Out-of-bounds threads (vid in [vertex_count,
    * grid*block)) write to the pad region; consumers read only the first
    * `vertex_count` records, so the slack is never observed. This avoids
    * needing a bounds-check intrinsic in the VS NIR lowering. */
   uint64_t nt = 0, nw = 0;
   VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt),
            "vx_device_query(NUM_THREADS)");
   VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,   &nw),
            "vx_device_query(NUM_WARPS)");
   const uint32_t num_threads  = (uint32_t)nt;
   const uint32_t num_warps    = (uint32_t)nw;
   const uint32_t cta_size_max = num_threads * num_warps;

   uint32_t block_x = (vertex_count + num_threads - 1u) / num_threads
                     * num_threads;          /* round up to nt multiple */
   if (block_x > cta_size_max) block_x = cta_size_max;
   if (block_x == 0)           block_x = num_threads;
   uint32_t grid_x  = (vertex_count + block_x - 1u) / block_x;
   uint32_t launched_threads = grid_x * block_x;
   uint32_t stride           = (vertex_count > 0) ? out_bytes / vertex_count : 0;
   uint32_t obuf_bytes       = launched_threads * stride;
   if (obuf_bytes < out_bytes) obuf_bytes = out_bytes;

   /* output vertex-record buffer + its device address (padded for the
    * trailing CTA's out-of-bounds threads). */
   VP_CHECK(vx_buffer_create(dev, obuf_bytes, VX_MEM_READ_WRITE, &obuf),
            "vx_buffer_create(out)");
   uint64_t out_dev = 0;
   VP_CHECK(vx_buffer_address(obuf, &out_dev), "vx_buffer_address");

   /* arg block: slot 0 -> output buffer device address,
    *            slot 1 -> vertex attribute table (0 if self-contained),
    *            VP_ARG_VS_COUNT -> vertex invocations the draw really has,
    *            VP_ARG_DESC -> VS constant-buffer table (see below) */
   uint64_t argblk[VP_ARG_SLOTS] = { 0 };
   argblk[0] = out_dev;
   /* The block above is rounded up to fill its warps, so the VS prologue stops
    * every thread whose vertex id is past the draw. It reads the real count
    * from here, and a zero here stops all of them -- the launch appears to
    * succeed and the output buffer comes back exactly as allocated. */
   argblk[VP_ARG_VS_COUNT] = vertex_count;

   /* This standalone path (the llvmpipe raster fallback) has no descriptor
    * state, but the VS prologue always dereferences VP_ARG_DESC to reach
    * its constant buffers, so the slot must hold a real table rather than 0.
    * Upload a zero-filled one: a VS that reads a UBO here still gets wrong
    * data -- this path never supported descriptors -- but it does not fault.
    * Wiring real constant buffers through here is tracked separately. */
   uint64_t vs_desc_table[VP_DESC_TABLE_SLOTS] = { 0 };
   VP_CHECK(vx_buffer_create(dev, sizeof(vs_desc_table), VX_MEM_READ, &dtbuf),
            "vx_buffer_create(vs_desc)");
   uint64_t vs_desc_dev = 0;
   VP_CHECK(vx_buffer_address(dtbuf, &vs_desc_dev), "vx_buffer_address(vs_desc)");
   VP_CHECK(vx_enqueue_write(q, dtbuf, 0, vs_desc_table, sizeof(vs_desc_table),
                             0, NULL, NULL), "vx_enqueue_write(vs_desc)");
   argblk[VP_ARG_DESC] = vs_desc_dev;

   /* Vertex buffers + attribute table: upload each bound vertex buffer, then
    * a table indexed by driver_location of VP_ATTR_ENTRY_WORDS entries
    * (vp_attr_table_fill).
    *
    * `table` is declared at function scope: vx_enqueue_write is
    * asynchronous (the source is read at vx_queue_finish), so it must
    * outlive the `if` block -- the same lifetime rule as argblk. */
   uint32_t table[VP_ATTR_TABLE_WORDS] = { 0 };
   if (vin && vin->num_attrs) {
      /* Upload each distinct vertex-buffer resource once; an attribute points at
       * its own buffer's device base + its byte offset. */
      uint64_t buf_dev[VP_MAX_VERTEX_ATTRIBS] = { 0 };
      uint32_t buf_off[VP_MAX_VERTEX_ATTRIBS] = { 0 };
      for (uint32_t j = 0; j < vin->num_bufs; j++) {
         buf_dev[j] = vp_screen_resident_addr(screen, vin->buf_data[j],
                                              vin->buf_size[j],
                                              &vbufs_dev[j], &buf_off[j]);
         if (!buf_dev[j]) {
            mesa_loge("vortexpipe: launch_vs: no device memory for vertex buffer");
            goto done;
         }
         if (!vp_screen_resident_upload(screen, q, vin->buf_data[j], vin->buf_size[j]))
            goto done;
      }

      vp_attr_table_fill(table, vin, buf_dev);
      VP_CHECK(vx_buffer_create(dev, sizeof(table), VX_MEM_READ, &tbuf),
               "vx_buffer_create(attrtab)");
      uint64_t tbuf_dev = 0;
      VP_CHECK(vx_buffer_address(tbuf, &tbuf_dev), "vx_buffer_address(attrtab)");
      VP_CHECK(vx_enqueue_write(q, tbuf, 0, table, sizeof(table),
                                0, NULL, NULL), "vx_enqueue_write(attrtab)");
      argblk[1] = tbuf_dev;
   }
   /* slot 2: the input assembly. The standalone VS launch is the unindexed
    * list fallback, so it has none (the vid is the sequential global id). */
   argblk[2] = 0;

   /* One thread per vertex, sized to fill warps and saturate cores
    * (see geometry-query comment above). */
   vx_launch_info_t li = {
      .struct_size = sizeof(li), .next = NULL,
      .kernel = kbuf,
      .args_host = argblk, .args_size = sizeof(argblk),
      .ndim = 1,
      .grid_dim  = { grid_x,  1, 1 },
      .block_dim = { block_x, 1, 1 },
      .lmem_size = 0,
   };
   VP_CHECK(vx_enqueue_launch(q, &li, 0, NULL, NULL), "vx_enqueue_launch");
   VP_CHECK(vp_queue_finish(q), "vx_queue_finish");

   /* leave the transformed vertices resident; the caller consumes them
    * on-device (setup_k) or reads them back only on the fallback path. */
   *out_buf  = obuf;
   *out_addr = out_dev;
   ok = true;

done:
   if (tbuf) vx_buffer_release(tbuf);
   if (dtbuf) vx_buffer_release(dtbuf);
   if (!ok && obuf) vx_buffer_release(obuf);   /* on success the caller owns obuf */
   if (kbuf) vx_kernel_release(kbuf);
   if (kmod) vx_module_release(kmod);
   if (q)    vx_queue_release(q);
   unlink(vxpath);
   return ok;
}

/* Copy a resident device buffer back to host memory (one-shot, own queue). */
bool
vp_buffer_readback(vx_device_h dev, vx_buffer_h buf, void *host, uint32_t bytes)
{
   bool ok = false;
   vx_queue_h q = NULL;
   vx_queue_info_t qi = {
      .struct_size = sizeof(qi), .next = NULL,
      .priority = VX_QUEUE_PRIORITY_NORMAL, .flags = 0,
   };
   VP_CHECK(vx_queue_create(dev, &qi, &q), "vx_queue_create");
   VP_CHECK(vx_enqueue_read(q, host, buf, 0, bytes, 0, NULL, NULL),
            "vx_enqueue_read");
   VP_CHECK(vp_queue_finish(q), "vx_queue_finish");
   VP_XFER_ADD(down_bytes, bytes);
   ok = true;
done:
   if (q) vx_queue_release(q);
   return ok;
}
