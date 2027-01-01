/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_raster -- gfx_v2 on-device draw orchestration.
 *
 * The whole binning front end runs on the device: the embedded setup_k +
 * binning_k kernels (sw/gfx, built into libvortexpipe) do triangle clip +
 * setup and parallel bin-sort over device-resident memory, producing
 * RASTER's primbuf + dense tilebuf with no host graphics::Binning(). The
 * host only converts VS output to the front-end vertex record, sizes the
 * dense tile grid from the framebuffer, and sequences the launches.
 *
 * vp_raster_draw then programs the RASTER and OM DCRs from the
 * device-produced buffers and dispatches the fragment-shader kernel, which
 * polls vx_rast() for quads and submits shaded fragments to the OM unit via
 * vx_om() for depth-test, blend and colour + depth writeback.
 */

#include "vp_raster.h"
#include "vp_private.h"        /* vp_screen_resident_addr */
#include "vp_launch.h"           /* struct vp_vertex_input (folded-in VS stage) */
#include "vp_compile.h"          /* VP_STARTUP_VS link base */

#include <array>
#include <deque>
#include <vector>
#include <new>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <unistd.h>

#include "graphics.h"            /* vortex::graphics::rast_prim_t / rast_tile_header_t */
#include "gfx_frontend_abi.h"    /* pipe_arg_t, setup_vertex_t, PIPE_STAGE_*, SETUP_* */
#include "rtu_cfg.h"              /* RTU_SCENE_KIND_TRI_LIST */
#include "gfx_sw_abi.h"          /* gfx_sw_texstate_t — SW sampler descriptor */
#include "gfx_tex_fmt.h"         /* TEX format extension: format classes, layout rule */
#include "gfx_tess.h"            /* gfx_tess_patch_t, gfx_tess_draw_t, gfx_tess::process */
#include "gfx_mesh_abi.h"        /* gfx_mesh_arg_t, gfx_task_arg_t */
#include "gallivm/lp_bld_jit_types.h"  /* struct lp_jit_buffer (descriptor layout) */

/* The FS descriptor relocation reads a UBO/SSBO descriptor's data pointer at
 * lp_jit_buffer +0 (8 bytes) and its element count at +8 (u32). Pin that layout
 * so a future llvmpipe change to struct lp_jit_buffer fails the build here rather
 * than silently corrupting every relocated UBO/SSBO base address. */
static_assert(VP_DESC_SLOT_BDA == GFX_FS_DESC_SLOTS,
              "the BDA table rides the slot after the constant-buffer bases");
static_assert(VP_DESC_TABLE_SLOTS == VP_DESC_SLOT_SIDEBAND + GFX_FS_DESC_SLOTS,
              "one slot sideband per constant buffer");
static_assert(offsetof(struct lp_jit_buffer, u) == 0,
              "lp_jit_buffer data pointer must be at offset 0");
static_assert(sizeof(((struct lp_jit_buffer *)0)->u) == 8,
              "lp_jit_buffer data pointer must be 8 bytes");
static_assert(offsetof(struct lp_jit_buffer, num_elements) == 8,
              "lp_jit_buffer num_elements must be at offset 8");
static_assert(sizeof(((struct lp_jit_buffer *)0)->num_elements) == 4,
              "lp_jit_buffer num_elements must be a u32");
#include "vp_gfx_frontend.h"     /* embedded setup_k + binning_k .vxbin */
#include "VX_types.h"            /* VX_DCR_RASTER_*, VX_DCR_OM_*, VX_OM_* */
#include "util/log.h"
#include "util/simple_mtx.h"

namespace graphics = vortex::graphics;

/* The on-device front end bins at the coarse 128 px bin log
 * (VX_config.h VX_CFG_RASTER_BIN_LOGSIZE) and the RASTER unit descends
 * bin -> block -> quad. Must match the front-end kernel's PIPE_BIN_LOG
 * (sw/gfx/pipe_abi.h). */
#ifndef RASTER_BIN_LOGSIZE
#define RASTER_BIN_LOGSIZE 7
#endif

/* The stride the RASTER PBUF_STRIDE DCR and the fragment kernel both index
 * primitives by (vp_nir_to_llvm.h). It is the record pitch, so it has to track
 * every field of the ABI struct, not only the planes RASTER itself fetches. */
/* The depth plane, the depth bias, a point's centre, a line's stipple plane,
 * a smooth line's coverage terms and the float depth plane the fragment wrapper
 * reads (VP_RAST_ATTR_* in vp_nir_to_llvm.c). */
static_assert(offsetof(vortex::graphics::rast_prim_t, attribs.z) == 44 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.r) == 56 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.g) == 68 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.b) == 80 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.a) == 92 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.u) == 104 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.v) == 116 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.w0) == 140 &&
              offsetof(vortex::graphics::rast_prim_t, attribs.w1) == 152 &&
              offsetof(vortex::graphics::rast_prim_t, facing) == 212,
              "rast_prim_t plane offsets moved");
static_assert(offsetof(gfx_xfb_desc_t, base) == VP_XFB_BASE &&
              offsetof(gfx_xfb_desc_t, size) == VP_XFB_SIZE &&
              offsetof(gfx_xfb_desc_t, off_rd) == VP_XFB_OFF_RD &&
              offsetof(gfx_xfb_desc_t, off_wr) == VP_XFB_OFF_WR &&
              offsetof(gfx_xfb_desc_t, query_block) == VP_XFB_QUERY &&
              offsetof(gfx_xfb_desc_t, prims) == VP_XFB_PRIMS &&
              offsetof(gfx_xfb_desc_t, per) == VP_XFB_PER &&
              offsetof(gfx_xfb_desc_t, mask) == VP_XFB_MASK &&
              offsetof(gfx_xfb_desc_t, stream_prims) == VP_XFB_STREAM_PRIMS &&
              offsetof(gfx_xfb_desc_t, group) == VP_XFB_GROUP,
              "the capturing kernels read gfx_xfb_desc_t at these offsets");
static_assert(VP_RAST_PRIM_STRIDE == sizeof(vortex::graphics::rast_prim_t),
              "RASTER primitive stride must be the whole rast_prim_t record");

/* Hard error from the Vortex runtime — log as mesa_loge so the host /
 * test harness can detect it. Soft "feature not implemented" notices
 * remain mesa_logw; runtime API failures must not. */
#define VP_CHECK(call, what)                                            \
   do {                                                                 \
      vx_result_t _r = (call);                                          \
      if (_r != VX_SUCCESS) {                                           \
         mesa_loge("vortexpipe: raster: %s failed (%s)", (what),        \
                   vx_result_string(_r));                               \
         goto done;                                                     \
      }                                                                 \
   } while (0)

/* exact log2 of a power-of-two texture dimension; the bound keeps the shift
 * count in range, since a dimension above 2^31 would otherwise shift by 32 and
 * spin here forever */
static inline uint32_t
vp_log2u(uint32_t n)
{
   uint32_t l = 0;
   while (l < 32 && (1u << l) < n)
      l++;
   return l;
}

/* The resident SW-sampler descriptor for one texture view under one sampler.
 * Descriptor-only filter bits (the shader reads them; they never reach the HW
 * TEX_FILTER DCR): mag tap (bit0, from tex->filter), min tap (bit3), mip-linear
 * (bit1), mip-enable (bit2), extended format (bit5), tiled (bit10) and 3D
 * (bit11). An
 * extended-format sampler routes to the SW sampler, which decodes the formats the
 * FF unit has neither a decoder nor a texel stride for, and so does a sparse
 * texture's, which only the SW sampler addresses in its tiles. The mip-0 integer dims address any
 * size, power of two or not, on both. Depth formats carry the real VX format so
 * the SW sampler reads and compares raw depth; colour textures stay A8R8G8B8. */
/* TEX format extension: the class the unit samples a VX format in
 * (gfx_tex::TEX_FMT_CLASS_*), 0 for a format it does not decode. */
static bool vp_tex_bptc = true;

/* Whether the unit decodes BC6H and BC7 too (VX_ISA_EXT_TEX_BPTC); without it
 * those formats have no class and sample in software. */
extern "C" void
vp_tex_fmt_set_bptc(bool on)
{
   vp_tex_bptc = on;
}

static bool vp_tex_unorm = false;

/* Whether the unit decodes RGB10A2 and RGBA16 unorm (VX_CAPS_TEX_FEATURES bit
 * VX_TEX_FEATURE_FMT_UNORM); without it those formats have no class and sample
 * in software. With it they are wide four-channel formats (two vx_tex ops),
 * whatever the Vortex headers this driver was built against say: where their
 * gfx_tex::TexFmtClass gives these formats no class, the device, not the
 * build, still decides. */
extern "C" void
vp_tex_fmt_set_unorm(bool on)
{
   vp_tex_unorm = on;
}

extern "C" uint32_t
vp_tex_fmt_class(uint32_t vx_format)
{
   if (!vp_tex_bptc && (vx_format == VX_TEX_FORMAT_BC6UF || vx_format == VX_TEX_FORMAT_BC6SF ||
                        vx_format == VX_TEX_FORMAT_BC7 || vx_format == VX_TEX_FORMAT_BC7_SRGB))
      return 0;
   if (vx_format == VX_TEX_FORMAT_RGB10A2 || vx_format == VX_TEX_FORMAT_RGBA16)
      return vp_tex_unorm ? gfx_tex::TEX_FMT_CLASS_WIDE4 : 0;
   return gfx_tex::TexFmtClass(vx_format);
}

/* TEX format extension: the VX_DCR_TEX_LAYOUT under which the unit's pitch rule
 * reproduces the row and layer pitches of every level of `tp` below `levels`
 * (`bytes` per texel, or per 4x4 block when `block`). False when no rule does:
 * the texture then keeps the software sampler. The candidates are llvmpipe's 2D
 * rule (4x4-aligned levels, 64-byte rows), its 1D-array rule (4x1) and packed
 * rows (block formats, whose rows llvmpipe does not pad). */
extern "C" bool
vp_tex_fmt_layout(const struct vp_tex_params *tp, uint32_t levels, uint32_t bytes, bool block,
                  uint32_t *layout)
{
   static const uint32_t cand[] = {
      VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | VX_TEX_LAYOUT_ALIGN_Y | 6u,
      VX_TEX_LAYOUT_CANONICAL | VX_TEX_LAYOUT_ALIGN_X | 6u,
      VX_TEX_LAYOUT_CANONICAL,
   };
   if (!bytes || levels == 0 || levels > (uint32_t)VX_TEX_LOD_MAX + 1u)
      return false;
   for (uint32_t c = 0; c < sizeof cand / sizeof cand[0]; ++c) {
      bool ok = true;
      for (uint32_t l = 0; ok && l < levels; ++l) {
         uint32_t pitch, rows;
         gfx_tex::TexLayoutLevelB(cand[c], block, bytes, tp->width, tp->height, l, &pitch, &rows);
         ok = pitch == tp->row_pitch[l] &&
              (tp->slice_pitch[l] == 0 || (uint64_t)pitch * rows == tp->slice_pitch[l]);
      }
      if (ok) {
         *layout = cand[c];
         return true;
      }
   }
   return false;
}

extern "C" void
vp_texstate_fill(gfx_sw_texstate_t *ts, uint64_t tex_dev, const struct vp_tex_params *tex)
{
   *ts = gfx_sw_texstate_t{};
   ts->base = tex_dev;
   for (uint32_t i = 0; i <= (uint32_t)VX_TEX_LOD_MAX; ++i)
      ts->mip_off[i] = tex->mip_off[i];
   ts->logdim = (vp_log2u(tex->height) << 16) | vp_log2u(tex->width);
   ts->format = tex->format ? tex->format : VX_TEX_FORMAT_A8R8G8B8;
   ts->compare_func = tex->compare_func;
   ts->swizzle = tex->swizzle;
   memcpy(ts->row_pitch, tex->row_pitch, sizeof ts->row_pitch);
   memcpy(ts->slice_pitch, tex->slice_pitch, sizeof ts->slice_pitch);
   ts->samples  = tex->samples;
   ts->sample_stride = tex->sample_stride;
   ts->min_lod  = tex->min_lod;
   ts->max_lod  = tex->max_lod;
   ts->lod_bias = tex->lod_bias;
   ts->depth    = tex->depth;
   ts->wrap_w   = tex->wrap_w;
   /* No levels marks a null view (vp_null_texstate): its size queries read 0. */
   ts->levels   = tex->null_view ? 0u : tex->levels ? tex->levels : 1u;
   ts->sparse = tex->sparse;
   ts->filter = tex->filter
      | (tex->min_filter == VX_TEX_FILTER_BILINEAR ? GFX_SW_TEX_FILTER_MIN_BILINEAR : 0u)
      | (tex->mip_linear ? VX_TEX_FILTER_MIP_LINEAR : 0u)
      | (tex->mip_enable ? GFX_SW_TEX_FILTER_MIP_ENABLE : 0u)
      | (ts->format > (uint32_t)VX_TEX_FORMAT_FF_MAX && !tex->hw_class ? GFX_SW_TEX_FILTER_EXT_FORMAT : 0u)
      | (tex->hw_class >= gfx_tex::TEX_FMT_CLASS_WIDE2 ? GFX_SW_TEX_FILTER_HW_WIDE : 0u)
      | (tex->hw_class == gfx_tex::TEX_FMT_CLASS_WIDE4 ? GFX_SW_TEX_FILTER_HW_WIDE4 : 0u)
      | (tex->sparse.bitmap ? GFX_SW_TEX_FILTER_TILED : 0u)
      | (tex->is_3d ? GFX_SW_TEX_FILTER_3D : 0u)
      | (tex->reduction << VX_TEX_FILTER_REDUCTION_SHIFT)
      | (tex->unnormalized ? GFX_SW_TEX_FILTER_UNNORM : 0u)
      | (tex->seamless ? GFX_SW_TEX_FILTER_SEAMLESS : 0u);
   ts->wrap   = (tex->wrap_v << 16) | tex->wrap_u;
   ts->border = tex->border;
   memcpy(ts->border_t, tex->border_t, sizeof ts->border_t);
   ts->aniso = tex->aniso;
   ts->width  = tex->width;
   ts->height = tex->height;
}

/* Largest CTA the front-end launches use (see the launch geometry below). */
#define VP_FE_MAX_CTA 128u

/* A restart draw of at most this many index positions per thread of one CTA
 * finds its primitives in one ia_k launch of that CTA instead of three. */
#define VP_IA_ONE_CTA 32u

/* ---- persistent front-end working set -------------------------- *
 * The front-end buffers laid out once and reused across the frame's draws
 * instead of allocated per draw. prim + tilebuf (the RASTER AXI master's
 * inputs) are pinned over VX_MEM_PHYS; the rest is device-resident scratch.
 * The pool grows monotonically when a draw needs more capacity. addr caches
 * the device addresses (its count fields are unused — set per draw). */
/* One entry per row of the layout table in vp_raster_pool_ensure. Named because
 * the table and the array have to agree and a bare literal in two places is one
 * edit away from silently truncating the pool. */
#define VP_RASTER_POOL_BUFS 16

struct vp_raster_pool {
   vx_buffer_h bufs[VP_RASTER_POOL_BUFS];
   pipe_arg_t  addr;
   uint32_t    cap_tris;
   uint32_t    cap_bins;
   uint32_t    cap_keys;
   uint32_t    cap_T;
   /* The device's shared front end (vp_frontend_get); borrowed, not owned. */
   vx_module_h fe_module;
   vx_kernel_h k_setup, k_binning, k_resolve, k_blit, k_blit_raw, k_clear, k_texel_copy,
               k_tex_pack, k_scan, k_ia, k_setup_ia, k_stitch, k_mesh_post, k_mesh_launch,
               k_bytecount, k_as;
   /* setup_k + binning_k in one launch (frontend_k), and setup_ia_k's. */
   vx_kernel_h k_fused, k_fused_ia;
   /* SW sampler / output-merger: small resident descriptors the FS reads
    * (tex via arg[1], om via arg[2]) when the unit is routed to software;
    * created once, rewritten per draw. */
   vx_buffer_h texstate_buf;
   uint64_t    texstate_dev;
   vx_buffer_h omstate_buf;
   uint64_t    omstate_dev;
   vx_buffer_h early_ds_buf;
   uint64_t    early_ds_dev;
   /* The draw's viewport array (setup_vp_slot_t[SETUP_MAX_VIEWPORTS]). */
   vx_buffer_h vptab_buf;
   uint64_t    vptab_dev;
   /* Its per-viewport depth bounds (vp_zbounds[SETUP_MAX_VIEWPORTS]). */
   vx_buffer_h ztab_buf;
   uint64_t    ztab_dev;
   /* A capturing draw's gfx_xfb_desc_t. */
   vx_buffer_h xfb_buf;
   uint64_t    xfb_dev;
   /* An indexed or strip draw's gfx_ia_t, and with restart ia_k's scratch and
    * its primitive map after it (vp_ia_bind). */
   vx_buffer_h ia_buf;
   uint64_t    ia_dev;
   uint64_t    ia_cap;
   /* A mesh draw's working set (vp_mesh_layout). */
   vx_buffer_h ms_buf;
   uint64_t    ms_dev;
   uint64_t    ms_bytes;
   /* The rasterizer's geometry front end reads each front-end pass's pipe_arg_t
    * from here (VX_DCR_GEOM_ARG): a draw's pass i takes slot i, in chunks of
    * VP_GEOM_ARG_CHUNK slots allocated as a draw first needs them and kept for
    * later draws. */
   std::vector<vx_buffer_h> geom_chunks;
   std::vector<uint64_t>    geom_chunk_dev;
};
#define VP_GEOM_ARG_CHUNK 64u

extern "C" struct vp_raster_pool *
vp_raster_pool_create(void)
{
   return new (std::nothrow) vp_raster_pool{};
}

extern "C" void
vp_raster_pool_destroy(struct vp_raster_pool *pool)
{
   if (!pool)
      return;
   for (vx_buffer_h b : pool->bufs)
      if (b) vx_buffer_release(b);
   if (pool->texstate_buf) vx_buffer_release(pool->texstate_buf);
   if (pool->omstate_buf)  vx_buffer_release(pool->omstate_buf);
   if (pool->early_ds_buf) vx_buffer_release(pool->early_ds_buf);
   if (pool->vptab_buf)    vx_buffer_release(pool->vptab_buf);
   if (pool->ztab_buf)     vx_buffer_release(pool->ztab_buf);
   if (pool->xfb_buf)      vx_buffer_release(pool->xfb_buf);
   if (pool->ia_buf)       vx_buffer_release(pool->ia_buf);
   if (pool->ms_buf)       vx_buffer_release(pool->ms_buf);
   for (vx_buffer_h b : pool->geom_chunks)
      vx_buffer_release(b);
   delete pool;
}

/* The embedded front end, loaded once per device. It links at a fixed device
 * address, so every context of the device -- lavapipe opens one per VkDevice,
 * and several can be alive at once -- must share the one image; a second load
 * would collide with the first. It never changes, so sharing needs no
 * eviction: it stays resident until the device goes away. */
enum vp_frontend_kernel {
   VP_FE_SETUP, VP_FE_BINNING, VP_FE_RESOLVE, VP_FE_BLIT, VP_FE_BLIT_RAW, VP_FE_CLEAR,
   VP_FE_TEXEL_COPY, VP_FE_TEX_PACK, VP_FE_SCAN, VP_FE_IA, VP_FE_SETUP_IA, VP_FE_STITCH,
   VP_FE_MESH_POST, VP_FE_MESH_LAUNCH, VP_FE_BYTECOUNT, VP_FE_AS, VP_FE_FUSED, VP_FE_FUSED_IA,
   VP_FE_COUNT,
};
static const char *const vp_frontend_kernels[VP_FE_COUNT] = {
   "setup_k", "binning_k", "msaa_resolve_k", "blit_k", "blit_raw_k", "clear_k",
   "texel_copy_k", "tex_pack_k", "scan_k", "ia_k", "setup_ia_k", "tess_stitch_k",
   "mesh_post_k", "mesh_launch_k", "bytecount_k", "as_k", "frontend_k", "frontend_ia_k",
};
struct vp_frontend {
   vx_device_h dev;
   vx_module_h module;
   vx_kernel_h k[VP_FE_COUNT];
};
static simple_mtx_t vp_frontend_lock = SIMPLE_MTX_INITIALIZER;
static std::vector<vp_frontend> vp_frontends;

/* Copies the device's entry into *out, loading it on first use. A copy, not a
 * pointer: another device's first use or teardown reshapes the table. */
static bool
vp_frontend_get(vx_device_h dev, vp_frontend *out)
{
   simple_mtx_lock(&vp_frontend_lock);
   bool found = false;
   for (const vp_frontend &f : vp_frontends) {
      if (f.dev == dev) {
         *out = f;
         found = true;
         break;
      }
   }
   if (!found) {
      vp_frontend f{};
      f.dev = dev;
      size_t fe_size = 0;
      const void *fe_bytes = vp_gfx_frontend_vxbin(vp_xlen_is_64(), &fe_size);
      bool ok = vx_module_load_bytes(dev, fe_bytes, fe_size, &f.module) == VX_SUCCESS;
      if (!ok)
         mesa_loge("vortexpipe: raster: front-end module load failed");
      for (unsigned i = 0; ok && i < ARRAY_SIZE(f.k); i++)
         ok = vx_module_get_kernel(f.module, vp_frontend_kernels[i], &f.k[i]) == VX_SUCCESS;
      if (ok) {
         vp_frontends.push_back(f);
         *out = f;
         found = true;
      } else {
         if (f.module)
            mesa_loge("vortexpipe: raster: front-end module is missing a kernel entry");
         for (vx_kernel_h k : f.k)
            if (k) vx_kernel_release(k);
         if (f.module)
            vx_module_release(f.module);
      }
   }
   simple_mtx_unlock(&vp_frontend_lock);
   return found;
}

extern "C" void
vp_raster_frontend_release(vx_device_h dev)
{
   simple_mtx_lock(&vp_frontend_lock);
   for (size_t i = 0; i < vp_frontends.size(); i++) {
      if (vp_frontends[i].dev != dev)
         continue;
      for (vx_kernel_h k : vp_frontends[i].k)
         if (k) vx_kernel_release(k);
      vx_module_release(vp_frontends[i].module);
      vp_frontends.erase(vp_frontends.begin() + i);
      break;
   }
   simple_mtx_unlock(&vp_frontend_lock);
}

/* Point the pool at the device's front-end kernels. Both the draw and the
 * pass-end resolve reach for them, and a multisample pass that clears without
 * drawing still has samples to fold, so the resolve cannot assume a draw did. */
static bool
vp_pool_module(vx_device_h dev, struct vp_raster_pool *pool)
{
   if (pool->fe_module != NULL)
      return true;
   vp_frontend f;
   if (!vp_frontend_get(dev, &f))
      return false;
   pool->k_setup      = f.k[VP_FE_SETUP];
   pool->k_binning    = f.k[VP_FE_BINNING];
   pool->k_resolve    = f.k[VP_FE_RESOLVE];
   pool->k_blit       = f.k[VP_FE_BLIT];
   pool->k_blit_raw   = f.k[VP_FE_BLIT_RAW];
   pool->k_clear      = f.k[VP_FE_CLEAR];
   pool->k_texel_copy = f.k[VP_FE_TEXEL_COPY];
   pool->k_tex_pack   = f.k[VP_FE_TEX_PACK];
   pool->k_scan       = f.k[VP_FE_SCAN];
   pool->k_ia         = f.k[VP_FE_IA];
   pool->k_setup_ia   = f.k[VP_FE_SETUP_IA];
   pool->k_stitch     = f.k[VP_FE_STITCH];
   pool->k_mesh_post  = f.k[VP_FE_MESH_POST];
   pool->k_mesh_launch = f.k[VP_FE_MESH_LAUNCH];
   pool->k_bytecount  = f.k[VP_FE_BYTECOUNT];
   pool->k_as         = f.k[VP_FE_AS];
   pool->k_fused      = f.k[VP_FE_FUSED];
   pool->k_fused_ia   = f.k[VP_FE_FUSED_IA];
   pool->fe_module    = f.module;
   return true;
}

/* Ensure the pool is sized for this draw (grow-only); (re)allocates and
 * re-caches addresses only when the request exceeds the current capacity.
 * Returns false on an allocation failure. */
static bool
vp_pool_ensure(vx_device_h dev, struct vp_raster_pool *pool,
               uint32_t num_tris, uint32_t num_bins,
               uint32_t keys_cap, uint32_t T)
{
   if (pool->bufs[0] &&
       num_tris <= pool->cap_tris && num_bins <= pool->cap_bins &&
       keys_cap <= pool->cap_keys && T == pool->cap_T)
      return true;   /* fits — reuse the resident set */

   for (vx_buffer_h &b : pool->bufs) { if (b) vx_buffer_release(b); b = NULL; }

   const uint32_t NT = num_tris > pool->cap_tris ? num_tris : pool->cap_tris;
   const uint32_t B  = num_bins > pool->cap_bins ? num_bins : pool->cap_bins;
   const uint32_t K  = keys_cap > pool->cap_keys ? keys_cap : pool->cap_keys;
   const uint32_t MS = SETUP_MAX_SUB;
   const uint32_t P_max = NT * MS;
   const size_t PRIM_SZ = sizeof(graphics::rast_prim_t);
   const size_t HDR_SZ  = sizeof(graphics::rast_bin_header_t);
   const size_t BBOX_SZ = sizeof(setup_bbox_t);
   const size_t TILEBUF_SZ = (size_t)B * HDR_SZ + (size_t)K * 4;

   const uint32_t W   = VX_MEM_READ_WRITE;                          /* scratch */
   const uint32_t RWP = VX_MEM_READ | VX_MEM_WRITE | VX_MEM_PHYS;   /* RASTER-read */
   pipe_arg_t &a = pool->addr;
   struct { uint64_t bytes; uint64_t *addr; uint32_t flags; } spec[] = {
      { (uint64_t)NT * 4,                          &a.keep_addr,      W   },
      { (uint64_t)(NT + 1) * 4,                    &a.offset_addr,    W   },
      { (uint64_t)T * 4,                           &a.tsum_addr,      W   },
      { (uint64_t)NT * 4,                          &a.stipple_addr,   W   },
      { (uint64_t)P_max * PRIM_SZ,                 &a.prim_addr,      RWP },
      { (uint64_t)P_max * BBOX_SZ,                 &a.bbox_addr,      W   },
      { (uint64_t)P_max * 4,                       &a.bcount_addr,    W   },
      { (uint64_t)(P_max + 1) * 4,                 &a.boffset_addr,   W   },
      { (uint64_t)K * 4,                           &a.keys_addr,      W   },
      { (uint64_t)T * 4,                           &a.btsum_addr,     W   },
      { (uint64_t)T * B * 4,                       &a.thist_addr,     W   },
      { (uint64_t)B * 4,                           &a.bincount_addr,  W   },
      { (uint64_t)B * 4,                           &a.binbase_addr,   W   },
      { (uint64_t)TILEBUF_SZ,                      &a.tilebuf_addr,   RWP },
      { (uint64_t)PIPE_META_WORDS * 4,             &a.meta_addr,      W   },
      /* Varying sources per emitted primitive. RASTER never fetches them --
       * only the fragment kernel does -- so they need no physical mapping,
       * unlike the primitive buffer they parallel. */
      { (uint64_t)P_max * sizeof(rast_vary_t),     &a.vary_addr,      W   },
   };
   static_assert(sizeof(spec) / sizeof(spec[0]) == VP_RASTER_POOL_BUFS,
                 "pool layout table and buffer array disagree");
   for (uint32_t i = 0; i < VP_RASTER_POOL_BUFS; i++) {
      if (vx_buffer_create(dev, spec[i].bytes ? spec[i].bytes : 1,
                           spec[i].flags, &pool->bufs[i]) != VX_SUCCESS) {
         mesa_loge("vortexpipe: raster: front-end pool alloc failed");
         return false;
      }
      if (vx_buffer_address(pool->bufs[i], spec[i].addr) != VX_SUCCESS) {
         mesa_loge("vortexpipe: raster: front-end pool address failed");
         return false;
      }
   }
   pool->cap_tris = NT; pool->cap_bins = B; pool->cap_keys = K; pool->cap_T = T;
   return true;
}

/* A draw's input assembly on `q`: the index buffer resident -- or, in user
 * memory, copied into *user_buf -- and *rec written to the pool. With a
 * restart index, li[0 .. *nli) are then the ia_k launches that build the
 * primitive map from it (args in iargs): COUNT, SCAN and EMIT over G CTAs of
 * T threads, or for a draw of at most VP_IA_ONE_CTA positions per thread of
 * one CTA, the three in one launch of it. `rec` and `iargs` are read when the
 * queue runs, so they must outlive it. Returns the record's device address, 0
 * on failure. */
/* VORTEXPIPE_IA_REUSE (set): measures how many vertex-shader invocations an
 * indexed draw would take if the input assembly reused vertices in hardware, as
 * a primitive assembler with a vertex batcher does. The vertex stage today shades
 * every index position (three per triangle of a strip or fan). The batcher
 * model: primitives in order fill a batch of at most 32 distinct indices (one
 * warp of vertex invocations); a primitive whose new indices would overflow it
 * starts the next. Restart and adjacency topologies are not modelled. Printed
 * per draw and as a running total; measurement only. */
static void
vp_ia_reuse_stat(const struct vp_ia_params *ia, uint32_t instances)
{
   static const bool on = getenv("VORTEXPIPE_IA_REUSE") != NULL;
   static uint64_t tot_pos, tot_batched, tot_draws;
   if (!on || (ia->index_size && !ia->index_host) || ia->restart ||
       (!ia->index_size && ia->topology == GFX_IA_LIST) ||
       (ia->topology != GFX_IA_LIST && ia->topology != GFX_IA_TRI_STRIP &&
        ia->topology != GFX_IA_TRI_FAN) || (ia->topology == GFX_IA_LIST && ia->per != 3))
      return;
   const uint8_t *ib = (const uint8_t *)ia->index_host;
   const uint32_t limit = ia->index_size ? ia->index_bytes / ia->index_size : 0u;
   auto idx = [&](uint32_t pos) -> uint32_t {
      const uint32_t i = ia->first + pos;
      if (!ia->index_size)
         return i;
      if (i >= limit)
         return 0;
      switch (ia->index_size) {
      case 1: return ib[i];
      case 2: { uint16_t v; memcpy(&v, ib + 2u * i, 2); return v; }
      default: { uint32_t v; memcpy(&v, ib + 4u * i, 4); return v; }
      }
   };
   uint64_t pos = 0, batched = 0;
   uint32_t batch[32], nb = 0;
   for (uint32_t p = 0; p < ia->prims; p++) {
      uint32_t v[3];
      if (ia->topology == GFX_IA_LIST) {
         v[0] = idx(3 * p); v[1] = idx(3 * p + 1); v[2] = idx(3 * p + 2);
      } else if (ia->topology == GFX_IA_TRI_STRIP) {
         v[0] = idx(p); v[1] = idx(p + 1); v[2] = idx(p + 2);
      } else {
         v[0] = idx(0); v[1] = idx(p + 1); v[2] = idx(p + 2);
      }
      pos += 3;
      uint32_t fresh[3], nf = 0;
      for (uint32_t k = 0; k < 3; k++) {
         bool seen = false;
         for (uint32_t j = 0; j < nb && !seen; j++)
            seen = batch[j] == v[k];
         for (uint32_t j = 0; j < nf && !seen; j++)
            seen = fresh[j] == v[k];
         if (!seen)
            fresh[nf++] = v[k];
      }
      if (nb + nf > 32) {
         batched += nb;
         nb = 0;
         for (uint32_t k = 0; k < 3; k++) {
            bool seen = false;
            for (uint32_t j = 0; j < nb && !seen; j++)
               seen = batch[j] == v[k];
            if (!seen)
               batch[nb++] = v[k];
         }
      } else {
         for (uint32_t k = 0; k < nf; k++)
            batch[nb++] = fresh[k];
      }
   }
   batched += nb;
   const uint32_t inst = instances ? instances : 1u;
   tot_pos += pos * inst;
   tot_batched += batched * inst;
   tot_draws++;
   fprintf(stderr, "vortexpipe-ia-reuse: draw prims=%u inst=%u vs_now=%llu vs_batched=%llu"
           " | total draws=%llu vs_now=%llu vs_batched=%llu (%.2fx)\n",
           ia->prims, inst, (unsigned long long)(pos * inst), (unsigned long long)(batched * inst),
           (unsigned long long)tot_draws, (unsigned long long)tot_pos,
           (unsigned long long)tot_batched, tot_batched ? (double)tot_pos / tot_batched : 0.0);
}

static uint64_t
vp_ia_bind(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q,
           struct vp_raster_pool *pool, const struct vp_ia_params *ia, uint32_t instances,
           uint32_t first_instance, uint32_t G, uint32_t T, vx_buffer_h *user_buf,
           gfx_ia_t *rec, ia_arg_t iargs[3], vx_launch_info_t li[3], uint32_t *nli)
{
   *nli = 0;
   vp_ia_reuse_stat(ia, instances);
   uint64_t index_dev = 0;
   if (ia->index_size) {
      if (ia->index_user) {
         if (vx_buffer_create(dev, ia->index_bytes, VX_MEM_READ, user_buf) != VX_SUCCESS ||
             vx_buffer_address(*user_buf, &index_dev) != VX_SUCCESS ||
             vx_enqueue_write(q, *user_buf, 0, ia->index_host, ia->index_bytes, 0, NULL,
                              NULL) != VX_SUCCESS) {
            mesa_loge("vortexpipe: raster: user index buffer could not be staged");
            return 0;
         }
         VP_XFER_ADD(up_bytes, ia->index_bytes);
      } else {
         vx_buffer_h buf = NULL;
         uint32_t off = 0;
         index_dev = vp_screen_resident_addr(screen, ia->index_host, ia->index_bytes, &buf, &off);
         if (!index_dev) {
            mesa_loge("vortexpipe: raster: no device memory for the index buffer");
            return 0;
         }
         if (!vp_screen_resident_upload(screen, q, ia->index_host, ia->index_bytes))
            return 0;
      }
   }

   const bool one_cta = ia->count <= VP_IA_ONE_CTA * T;
   const uint32_t N = one_cta ? T : G * T;
   const uint64_t tsum_off = (sizeof(gfx_ia_t) + 63u) & ~(uint64_t)63u;
   const uint64_t part_off = tsum_off + (uint64_t)T * 2u * 4u;
   const uint64_t map_off  = (part_off + (uint64_t)N * 3u * 4u + 63u) & ~(uint64_t)63u;
   const uint64_t bytes    = ia->restart ? map_off + (uint64_t)ia->prims * sizeof(gfx_ia_prim_t)
                                         : tsum_off;
   if (bytes > pool->ia_cap) {
      if (pool->ia_buf)
         vx_buffer_release(pool->ia_buf);
      pool->ia_buf = NULL;
      pool->ia_cap = 0;
      if (vx_buffer_create(dev, bytes, VX_MEM_READ_WRITE, &pool->ia_buf) != VX_SUCCESS ||
          vx_buffer_address(pool->ia_buf, &pool->ia_dev) != VX_SUCCESS) {
         mesa_loge("vortexpipe: raster: input-assembly buffer alloc failed");
         if (pool->ia_buf)
            vx_buffer_release(pool->ia_buf);
         pool->ia_buf = NULL;
         return 0;
      }
      pool->ia_cap = bytes;
   }

   *rec = gfx_ia_t{};
   rec->index_addr     = index_dev;
   rec->map_addr       = ia->restart ? pool->ia_dev + map_off : 0u;
   rec->query_block    = ia->restart ? ia->query_block : 0u;
   rec->index_size     = ia->index_size;
   rec->index_limit    = ia->index_size ? ia->index_bytes / ia->index_size : 0u;
   rec->first          = ia->first;
   rec->count          = ia->count;
   rec->base_vertex    = ia->base_vertex;
   rec->instances      = instances ? instances : 1u;
   rec->first_instance = first_instance;
   rec->topology       = ia->topology;
   rec->per            = ia->per;
   rec->restart        = ia->restart ? 1u : 0u;
   rec->restart_index  = ia->restart_index;
   rec->prims          = ia->prims;
   rec->query_scale    = ia->query_scale;
   rec->query_xfb      = ia->query_xfb ? 1u : 0u;
   rec->gs_invocations = ia->gs_invocations;
   rec->tess           = ia->tess ? 1u : 0u;
   if (vx_enqueue_write(q, pool->ia_buf, 0, rec, sizeof *rec, 0, NULL, NULL) != VX_SUCCESS) {
      mesa_loge("vortexpipe: raster: input-assembly record write failed");
      return 0;
   }
   if (ia->restart) {
      *nli = one_cta ? 1u : 3u;
      for (uint32_t st = 0; st < *nli; st++) {
         iargs[st] = ia_arg_t{};
         iargs[st].ia_addr   = pool->ia_dev;
         iargs[st].part_addr = pool->ia_dev + part_off;
         iargs[st].tsum_addr = pool->ia_dev + tsum_off;
         iargs[st].stage     = one_cta ? IA_STAGE_ALL : st;
         iargs[st].threads   = N;
         li[st] = vx_launch_info_t{};
         li[st].struct_size  = sizeof(li[st]);
         li[st].kernel       = pool->k_ia;
         li[st].args_host    = &iargs[st];
         li[st].args_size    = sizeof(ia_arg_t);
         li[st].ndim         = 1;
         li[st].grid_dim[0]  = one_cta || st == IA_STAGE_SCAN ? 1u : G;
         li[st].block_dim[0] = T;
      }
   }
   return pool->ia_dev;
}

/* A span's device address for one transfer on `q`. Device memory is used where
 * it is; host memory goes through a device buffer of its own, which kernels
 * `access` and which is loaded first when `load` asks for it. */
struct vp_span_stage {
   vx_buffer_h buf;
   uint64_t    dev;
};

static bool
vp_span_bind(vx_device_h dev, vx_queue_h q, const struct vp_span *s, uint32_t access,
             bool load, struct vp_span_stage *st)
{
   st->buf = NULL;
   st->dev = 0;
   if (s->buf) {
      if (vx_buffer_address(s->buf, &st->dev) != VX_SUCCESS)
         return false;
      st->dev += s->off;
      return true;
   }
   if (!s->host || !s->bytes ||
       vx_buffer_create(dev, s->bytes, access, &st->buf) != VX_SUCCESS ||
       vx_buffer_address(st->buf, &st->dev) != VX_SUCCESS)
      return false;
   if (load) {
      if (vx_enqueue_write(q, st->buf, 0, s->host, s->bytes, 0, NULL, NULL) != VX_SUCCESS)
         return false;
      VP_XFER_ADD(up_bytes, s->bytes);
   }
   return true;
}

/* Bring a staged destination back to its host memory, on `q` ahead of the
 * finish. Nothing to do for one in device memory. */
static bool
vp_span_store(vx_queue_h q, const struct vp_span *s, const struct vp_span_stage *st)
{
   if (!st->buf)
      return true;
   if (vx_enqueue_read(q, s->host, st->buf, 0, s->bytes, 0, NULL, NULL) != VX_SUCCESS)
      return false;
   VP_XFER_ADD(down_bytes, s->bytes);
   return true;
}

static void
vp_span_release(struct vp_span_stage *st)
{
   if (st->buf)
      vx_buffer_release(st->buf);
   st->buf = NULL;
}

/* Launch one of the front end's grid-strided kernels over `n` work items and
 * wait for it. A `pred` makes the launch conditional on a device word. */
static bool
vp_raster_run(vx_device_h dev, vx_queue_h q, vx_kernel_h k, const void *arg, size_t arg_size,
              uint32_t n, const char *what, const struct vp_dev_args *pred = NULL)
{
   uint32_t gdim[1] = { 1 }, bdim[1] = { 1 };
   if (vx_device_max_occupancy_grid(dev, 1, &n, gdim, bdim) != VX_SUCCESS) {
      mesa_loge("vortexpipe: raster: vx_device_max_occupancy_grid(%s) failed", what);
      return false;
   }
   /* The occupancy grid is whole cores: a CTA fills one, so fewer items than
    * a core has lanes still spawn every warp of it, and fewer than the device
    * has run on one core. Spread them over the cores instead, in CTAs of whole
    * warps no larger than the occupancy's -- the kernels stride their items
    * over the grid, so its shape is theirs to pick. */
   uint64_t nc = 1, nt = 1;
   if (vx_device_query(dev, VX_CAPS_NUM_CORES, &nc) == VX_SUCCESS &&
       vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt) == VX_SUCCESS && nc && nt && n &&
       (uint64_t)n < nc * bdim[0]) {
      const uint64_t per = DIV_ROUND_UP((uint64_t)n, nc);
      bdim[0] = (uint32_t)MIN2(DIV_ROUND_UP(per, nt) * nt, (uint64_t)bdim[0]);
      gdim[0] = DIV_ROUND_UP(n, bdim[0]);
   }
   vx_launch_info_t li{};
   li.struct_size  = sizeof(li);
   li.kernel       = k;
   li.args_host    = arg;
   li.args_size    = arg_size;
   li.ndim         = 1;
   li.grid_dim[0]  = gdim[0];
   li.block_dim[0] = bdim[0];
   vx_launch_indirect_t ind;
   if (vp_dev_args_chain(pred, &ind))
      li.next = &ind;
   vx_command_t cmd{};
   cmd.type = VX_COMMAND_LAUNCH;
   cmd.data.launch = &li;
   if (vx_enqueue_draw(q, &cmd, 1, 0, NULL, NULL) != VX_SUCCESS) {
      mesa_loge("vortexpipe: raster: vx_enqueue_draw(%s) failed", what);
      return false;
   }
   return true;
}

extern "C" bool
vp_raster_blit(vx_device_h dev, struct vp_raster_pool *pool,
               const gfx_sw_texstate_t *ts, blit_arg_t *arg, const struct vp_span *dst)
{
   if (!pool || !ts || !arg || !dst || !arg->dst_w || !arg->dst_h)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   vx_buffer_h tsbuf = NULL;
   struct vp_span_stage ds = {};
   bool ok = false;
   uint64_t ts_dev = 0;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(blit)");
   VP_CHECK(vx_buffer_create(dev, sizeof(*ts), VX_MEM_READ, &tsbuf), "vx_buffer_create(blit ts)");
   VP_CHECK(vx_buffer_address(tsbuf, &ts_dev), "vx_buffer_address(blit ts)");
   VP_CHECK(vx_enqueue_write(q, tsbuf, 0, ts, sizeof(*ts), 0, NULL, NULL),
            "vx_enqueue_write(blit ts)");
   if (!vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   arg->texstate_addr = ts_dev;
   arg->dst_addr      = ds.dev;
   ok = vp_raster_run(dev, q, pool->k_blit, arg, sizeof(*arg), arg->dst_w * arg->dst_h, "blit") &&
        vp_span_store(q, dst, &ds) &&
        vp_queue_finish(q) == VX_SUCCESS;

done:
   vp_span_release(&ds);
   if (tsbuf) vx_buffer_release(tsbuf);
   if (q) vx_queue_release(q);
   return ok;
}

extern "C" bool
vp_raster_ia_count(struct pipe_screen *screen, vx_device_h dev, struct vp_raster_pool *pool,
                   const struct vp_ia_params *ia, uint32_t instance_count,
                   uint32_t first_instance)
{
   if (!pool || !ia || !ia->restart)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   vx_buffer_h user_buf = NULL;
   gfx_ia_t rec;
   ia_arg_t args[3];
   vx_launch_info_t li[3];
   /* COUNT and SCAN find the count; nothing reads the map EMIT would write. A
    * draw short enough for one CTA does all three in one launch. */
   vx_command_t cmds[2] = {};
   uint32_t nli = 0;
   bool ok = false;
   uint32_t one = 1, gdim[1] = { 1 }, bdim[1] = { 1 };

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(ia count)");
   VP_CHECK(vx_device_max_occupancy_grid(dev, 1, &one, gdim, bdim),
            "vx_device_max_occupancy_grid(ia count)");
   if (!vp_ia_bind(screen, dev, q, pool, ia, instance_count, first_instance, gdim[0],
                   bdim[0] < VP_FE_MAX_CTA ? bdim[0] : VP_FE_MAX_CTA, &user_buf, &rec, args, li,
                   &nli))
      goto done;
   for (uint32_t st = 0; st < MIN2(nli, 2u); ++st) {
      cmds[st].type = VX_COMMAND_LAUNCH;
      cmds[st].data.launch = &li[st];
   }
   VP_CHECK(vx_enqueue_draw(q, cmds, MIN2(nli, 2u), 0, NULL, NULL), "vx_enqueue_draw(ia count)");
   ok = vp_queue_finish(q) == VX_SUCCESS;

done:
   if (user_buf) vx_buffer_release(user_buf);
   if (q) vx_queue_release(q);
   return ok;
}

extern "C" bool
vp_raster_blit_raw(vx_device_h dev, struct vp_raster_pool *pool, blit_raw_arg_t *arg,
                   const struct vp_span *src, const struct vp_span *dst)
{
   if (!pool || !arg || !src || !dst || !arg->dst_w || !arg->dst_h)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ss = {}, ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(blit raw)");
   if (!vp_span_bind(dev, q, src, VX_MEM_READ, true, &ss) ||
       !vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   arg->src_addr = ss.dev;
   arg->dst_addr = ds.dev;
   ok = vp_raster_run(dev, q, pool->k_blit_raw, arg, sizeof(*arg), arg->dst_w * arg->dst_h,
                      "blit raw") &&
        vp_span_store(q, dst, &ds) &&
        vp_queue_finish(q) == VX_SUCCESS;

done:
   vp_span_release(&ds);
   vp_span_release(&ss);
   if (q) vx_queue_release(q);
   return ok;
}

/* Texels per work item of a fill or copy of `texels` texels, for the kernel's
 * direct path (a whole-word texel between linear spans): one while the device
 * has a lane for each, up to `max` as the box outgrows it, so the launch fills
 * the device without spreading a small box over a few long-running lanes. The
 * general path's per-item setup outweighs a texel, so it keeps `max`. */
static uint32_t
vp_texel_run(vx_device_h dev, uint64_t texels, uint32_t max, bool direct)
{
   if (!direct)
      return max;
   uint64_t nc = 1, nw = 1, nt = 1;
   if (vx_device_query(dev, VX_CAPS_NUM_CORES, &nc) != VX_SUCCESS ||
       vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw) != VX_SUCCESS ||
       vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt) != VX_SUCCESS)
      return max;
   const uint64_t lanes = MAX2(nc * nw * nt, (uint64_t)1);
   return (uint32_t)CLAMP(DIV_ROUND_UP(texels, lanes), (uint64_t)1, (uint64_t)max);
}

extern "C" bool
vp_raster_clear(vx_device_h dev, struct vp_raster_pool *pool, clear_arg_t *arg,
                const struct vp_span *dst, const struct vp_dev_args *pred)
{
   if (!pool || !arg || !dst || !arg->w || !arg->h || !arg->d)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(clear)");
   if (!vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   arg->dst_addr = ds.dev;
   arg->run = vp_texel_run(dev, (uint64_t)arg->w * arg->h * arg->d, CLEAR_RUN,
                           arg->texel_bytes == 4 && arg->mask[0] == 0xffffffffu &&
                           !arg->dst_tiles.shape);
   /* Predicated off, the span stores back as it was bound: the clear did not
    * happen. */
   ok = vp_raster_run(dev, q, pool->k_clear, arg, sizeof(*arg),
                      DIV_ROUND_UP(arg->w, arg->run) * arg->h * arg->d, "clear", pred) &&
        vp_span_store(q, dst, &ds) &&
        vp_queue_finish(q) == VX_SUCCESS;

done:
   vp_span_release(&ds);
   if (q) vx_queue_release(q);
   return ok;
}

/* The acceleration-structure encode: one CTA over the structure where it
 * lives, through the submission's address table, which also carries the
 * structure's bytes home when they are mirrored. */
/* The empty scene a structure keeps when its encode fails: no root, no leaves. */
static void
vp_as_scene_empty(struct pipe_screen *screen, const struct pipe_accel_encode_info *info)
{
   uint8_t *scene = (uint8_t *)(uintptr_t)info->dst + info->driver_offset +
                    pipe_as_table_bytes(info->geometry, info->leaf_count);
   const uint32_t hdr[4] = { 0u, RTU_SCENE_KIND_TRI_LIST, 0u, 0u };
   memcpy(scene, hdr, sizeof(hdr));
   vp_screen_resident_dirty(screen, scene, sizeof(hdr));
}

/* Encode a structure's RTU scene on the device (as_k). The driver resolves
 * every address it reads -- the structure, the build's IR and a TLAS's BLASes
 * -- and brings just those spans up to date; the kernel's writes come home as
 * the driver's region alone, and only when the structure is a mirror. */
extern "C" bool
vp_raster_as_encode(struct pipe_screen *screen, vx_device_h dev, struct vp_raster_pool *pool,
                    const struct pipe_accel_encode_info *info)
{
   if (!pool || !info || !vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   vx_buffer_h scratch = NULL, blas_buf = NULL, dst_buf = NULL, tmp_buf = NULL;
   uint64_t *blas = NULL;
   bool ok = false;
   uint32_t one = 1, gdim[1] = { 1 }, bdim[1] = { 1 }, dst_off = 0, tmp_off = 0;
   pipe_as_arg_t arg{};
   const uint8_t *dst = (const uint8_t *)(uintptr_t)info->dst;
   const bool tlas = info->geometry == PIPE_AS_GEOM_INSTANCES;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(as)");
   VP_CHECK(vx_device_max_occupancy_grid(dev, 1, &one, gdim, bdim),
            "vx_device_max_occupancy_grid(as)");
   if (bdim[0] > VP_FE_MAX_CTA)
      bdim[0] = VP_FE_MAX_CTA;
   {
      /* No level of the tree, and no relink, has more work than there are
       * leaves: a wider CTA only adds steps to every level's scan. */
      uint64_t nt = 0;
      VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt), "vx_device_query(NUM_THREADS)");
      const uint64_t w = nt ? nt : 1u;
      const uint64_t need = DIV_ROUND_UP(MAX2(info->leaf_count, 1u), w) * w;
      if (bdim[0] > need)
         bdim[0] = (uint32_t)need;
   }

   arg.dst_addr = vp_screen_resident_addr(screen, dst, info->size, &dst_buf, &dst_off);
   if (!arg.dst_addr || !vp_screen_resident_upload(screen, q, dst, info->size))
      goto done;
   if (info->ir) {
      const void *irh = (const void *)(uintptr_t)info->ir_header;
      const uint32_t ir_bytes = vp_as_ir_bytes(info);
      const uint8_t *ir = (const uint8_t *)(uintptr_t)info->ir;
      arg.ir_header_addr = vp_screen_resident_addr(screen, irh, VP_IR_HEADER_BYTES, &tmp_buf, &tmp_off);
      if (!arg.ir_header_addr || !vp_screen_resident_upload(screen, q, irh, VP_IR_HEADER_BYTES))
         goto done;
      arg.ir_addr = vp_screen_resident_addr(screen, ir, MAX2(ir_bytes, 1u), &tmp_buf, &tmp_off);
      if (!arg.ir_addr || !vp_screen_resident_upload(screen, q, ir, MAX2(ir_bytes, 1u)))
         goto done;
   }
   if (tlas && info->leaf_count) {
      const uint32_t bytes = info->leaf_count * (uint32_t)sizeof(uint64_t);
      blas = (uint64_t *)calloc(info->leaf_count, sizeof(uint64_t));
      if (!blas || !vp_as_blas_scenes(screen, q, dst, info->leaf_count, blas))
         goto done;
      VP_CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ, &blas_buf), "vx_buffer_create(as blas)");
      VP_CHECK(vx_buffer_address(blas_buf, &arg.blas_addr), "vx_buffer_address(as blas)");
      VP_CHECK(vx_enqueue_write(q, blas_buf, 0, blas, bytes, 0, NULL, NULL),
               "vx_enqueue_write(as blas)");
   }
   arg.op         = info->ir ? PIPE_AS_ENCODE : PIPE_AS_RELINK;
   arg.geometry   = info->geometry;
   arg.leaf_count = info->leaf_count;
   arg.lvp_leaves = info->leaf_offset;
   arg.scene_off  = info->driver_offset + pipe_as_table_bytes(info->geometry, info->leaf_count);
   {
      const uint64_t words = 2ull * (info->leaf_count + 2u) + 2ull * bdim[0];
      VP_CHECK(vx_buffer_create(dev, words * 4u, VX_MEM_READ_WRITE, &scratch),
               "vx_buffer_create(as)");
      VP_CHECK(vx_buffer_address(scratch, &arg.scratch_addr), "vx_buffer_address(as)");
   }
   {
      vx_launch_info_t li{};
      li.struct_size  = sizeof(li);
      li.kernel       = pool->k_as;
      li.args_host    = &arg;
      li.args_size    = sizeof(arg);
      li.ndim         = 1;
      li.grid_dim[0]  = 1;
      li.block_dim[0] = bdim[0];
      vx_command_t cmd{};
      cmd.type = VX_COMMAND_LAUNCH;
      cmd.data.launch = &li;
      VP_CHECK(vx_enqueue_draw(q, &cmd, 1, 0, NULL, NULL), "vx_enqueue_draw(as)");
   }
   {
      /* The kernel writes the driver's region only. */
      const uint32_t region = info->size - info->driver_offset;
      if (!vp_screen_resident_shared(screen, dst, info->size))
         VP_CHECK(vx_enqueue_read(q, (void *)(dst + info->driver_offset), dst_buf,
                                  dst_off + info->driver_offset, region, 0, NULL, NULL),
                  "vx_enqueue_read(as)");
      ok = vp_queue_finish(q) == VX_SUCCESS;
      if (ok)
         vp_screen_tex_mirror_stale(screen, dst + info->driver_offset, region);
   }

done:
   if (!ok)
      vp_as_scene_empty(screen, info);
   free(blas);
   if (blas_buf) vx_buffer_release(blas_buf);
   if (scratch) vx_buffer_release(scratch);
   if (q) vx_queue_release(q);
   return ok;
}

extern "C" bool
vp_raster_texel_copy(vx_device_h dev, struct vp_raster_pool *pool, texel_copy_arg_t *arg,
                     const struct vp_span *src, const struct vp_span *dst)
{
   if (!pool || !arg || !src || !dst || !arg->w || !arg->h || !arg->d)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ss = {}, ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(texel copy)");
   if (!vp_span_bind(dev, q, src, VX_MEM_READ, true, &ss) ||
       !vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   arg->src_addr = ss.dev;
   arg->dst_addr = ds.dev;
   arg->run = vp_texel_run(dev, (uint64_t)arg->w * arg->h * arg->d, TEXEL_COPY_RUN,
                           arg->bytes == 4 && arg->mask[0] == 0xffffffffu && arg->samples <= 1 &&
                           !arg->src_tiles.shape && !arg->dst_tiles.shape &&
                           !((arg->src_addr | arg->dst_addr) & 3u) &&
                           !((arg->src_byte | arg->dst_byte | arg->src_texel | arg->dst_texel |
                              arg->src_row | arg->dst_row | arg->src_slice | arg->dst_slice) & 3u));
   ok = vp_raster_run(dev, q, pool->k_texel_copy, arg, sizeof(*arg),
                      DIV_ROUND_UP(arg->w, arg->run) * arg->h * arg->d, "texel copy") &&
        vp_span_store(q, dst, &ds) &&
        vp_queue_finish(q) == VX_SUCCESS;

done:
   vp_span_release(&ds);
   vp_span_release(&ss);
   if (q) vx_queue_release(q);
   return ok;
}

extern "C" bool
vp_dev_copy_rect(vx_device_h dev, const struct vp_span *src, const struct vp_span *dst,
                 const vx_rect_info_t *rect)
{
   if (!dev || !src || !dst || !rect)
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ss = {}, ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(copy)");
   if (!vp_span_bind(dev, q, src, VX_MEM_READ, true, &ss) ||
       !vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   {
      /* The rect addresses each side from its buffer's start, so a span inside a
       * larger buffer moves its origin by its offset. */
      vx_rect_info_t r = *rect;
      r.buffer_origin[0] += ds.buf ? 0 : dst->off;
      r.host_origin[0]   += ss.buf ? 0 : src->off;
      ok = vx_enqueue_copy_rect(q, ds.buf ? ds.buf : dst->buf, ss.buf ? ss.buf : src->buf, &r,
                                0, NULL, NULL) == VX_SUCCESS &&
           vp_span_store(q, dst, &ds) &&
           vp_queue_finish(q) == VX_SUCCESS;
   }

done:
   vp_span_release(&ds);
   vp_span_release(&ss);
   if (q) vx_queue_release(q);
   return ok;
}

/* A strided write of host bytes into a span by the device's DMA engine. `rect`
 * is relative to the span: its buffer_* fields describe `dst`, its host_*
 * fields `src`. */
extern "C" bool
vp_dev_write_rect(vx_device_h dev, const struct vp_span *dst, const void *src,
                  const vx_rect_info_t *rect)
{
   if (!dev || !dst || !src || !rect)
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(write rect)");
   /* A staged span loads first: the rect need not cover all of it. */
   if (!vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   {
      vx_rect_info_t r = *rect;
      r.buffer_origin[0] += ds.buf ? 0 : dst->off;
      ok = vx_enqueue_write_rect(q, ds.buf ? ds.buf : dst->buf, src, &r, 0, NULL, NULL) ==
              VX_SUCCESS &&
           vp_span_store(q, dst, &ds) &&
           vp_queue_finish(q) == VX_SUCCESS;
   }

done:
   vp_span_release(&ds);
   if (q) vx_queue_release(q);
   return ok;
}

/* Fold a multisample image down to one texel per pixel, on the device: `src_dev`
 * is sample 0's image, the others following it `src_sample_stride` bytes apart;
 * `dst` receives the single-sample result. */
extern "C" bool
vp_raster_resolve_msaa(vx_device_h dev, struct vp_raster_pool *pool,
                       uint64_t src_dev, uint32_t src_pitch, uint32_t src_sample_stride,
                       const struct vp_span *dst, uint32_t dst_pitch,
                       uint32_t width, uint32_t height,
                       uint32_t samples, uint32_t color_format)
{
   if (!pool || !src_dev || !dst || samples <= 1 || !width || !height)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   struct vp_span_stage ds = {};
   bool ok = false;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(resolve)");
   if (!vp_span_bind(dev, q, dst, VX_MEM_READ_WRITE, true, &ds))
      goto done;
   {
      resolve_arg_t rarg{};
      rarg.src_addr          = src_dev;
      rarg.dst_addr          = ds.dev;
      rarg.width             = width;
      rarg.height            = height;
      rarg.samples           = samples;
      rarg.color_format      = color_format;
      rarg.src_pitch         = src_pitch;
      rarg.src_sample_stride = src_sample_stride;
      rarg.dst_pitch         = dst_pitch;
      ok = vp_raster_run(dev, q, pool->k_resolve, &rarg, sizeof(rarg), width * height,
                         "resolve") &&
           vp_span_store(q, dst, &ds) &&
           vp_queue_finish(q) == VX_SUCCESS;
   }

done:
   vp_span_release(&ds);
   if (q) vx_queue_release(q);
   return ok;
}

extern "C" bool
vp_raster_tex_pack(vx_device_h dev, struct vp_raster_pool *pool,
                   const gfx_sw_texstate_t *ts, tex_pack_arg_t *arg, uint32_t texels)
{
   if (!pool || !ts || !arg || !texels)
      return false;
   if (!vp_pool_module(dev, pool))
      return false;

   vx_queue_h q = NULL;
   vx_buffer_h tsbuf = NULL;
   bool ok = false;
   uint64_t ts_dev = 0;

   VP_CHECK(vx_queue_create(dev, 0, &q), "vx_queue_create(tex pack)");
   VP_CHECK(vx_buffer_create(dev, sizeof(*ts), VX_MEM_READ, &tsbuf),
            "vx_buffer_create(tex pack ts)");
   VP_CHECK(vx_buffer_address(tsbuf, &ts_dev), "vx_buffer_address(tex pack ts)");
   VP_CHECK(vx_enqueue_write(q, tsbuf, 0, ts, sizeof(*ts), 0, NULL, NULL),
            "vx_enqueue_write(tex pack ts)");
   arg->texstate_addr = ts_dev;
   ok = vp_raster_run(dev, q, pool->k_tex_pack, arg, sizeof(*arg), texels, "tex pack") &&
        vp_queue_finish(q) == VX_SUCCESS;

done:
   if (tsbuf) vx_buffer_release(tsbuf);
   if (q) vx_queue_release(q);
   return ok;
}

/* The rect a viewport slot's primitives are confined to: the viewport's screen
 * rect (bias +- |scale|, clamped to the framebuffer) intersected with the slot's
 * scissor. It is a second, independent rectangle: a draw may scissor strictly
 * inside its viewport, and every fragment outside the intersection must be
 * discarded. An empty result collapses to a zero-area rect rather than going
 * negative, which the coverage walk reads as "no pixels". Packed as the
 * primitive record holds it. */
static void
vp_raster_slot_rect(uint32_t width, uint32_t height, const struct vp_viewport *v,
                    uint32_t *scissor_x, uint32_t *scissor_y)
{
   const float asx = v->sx < 0 ? -v->sx : v->sx, asy = v->sy < 0 ? -v->sy : v->sy;
   int32_t sxmin = (int32_t)(v->tx - asx + 0.5f), sxmax = (int32_t)(v->tx + asx + 0.5f);
   int32_t symin = (int32_t)(v->ty - asy + 0.5f), symax = (int32_t)(v->ty + asy + 0.5f);
   sxmin = MAX2(sxmin, 0);
   sxmax = MIN2(sxmax, (int32_t)width);
   symin = MAX2(symin, 0);
   symax = MIN2(symax, (int32_t)height);
   if (v->scissor) {
      sxmin = MAX2(sxmin, (int32_t)v->sc.minx);
      sxmax = MIN2(sxmax, (int32_t)v->sc.maxx);
      symin = MAX2(symin, (int32_t)v->sc.miny);
      symax = MIN2(symax, (int32_t)v->sc.maxy);
   }
   sxmin = MIN2(sxmin, (int32_t)width);
   symin = MIN2(symin, (int32_t)height);
   *scissor_x = RAST_SCISSOR_PACK(sxmin, MAX2(sxmax, sxmin));
   *scissor_y = RAST_SCISSOR_PACK(symin, MAX2(symax, symin));
}

/* The software merger's state for one draw: the same values the fixed-function
 * path programs into the OM DCRs, plus the resident planes, with the enable
 * flags derived as gfx_sw::resolve_om_state does. */
static void
vp_omstate_fill(gfx_sw_omstate_t *st, const struct vp_om_params *om,
                uint64_t color_dev, uint64_t depth_dev)
{
   st->depth_func      = om->depth_test ? om->depth_func
                                        : (uint32_t)VX_OM_DEPTH_FUNC_ALWAYS;
   /* Vulkan writes depth only while the depth test is enabled. */
   st->depth_writemask = (om->depth_test && om->depth_write) ? 1u : 0u;
   for (int f = 0; f < 2; ++f) {
      /* Unpack the same front/back halves the FF DCRs carry, so a draw
       * that routes to the software merger produces identical pixels. */
      const int sh = f * 16;
      st->stencil_func[f]      = (om->stencil_func      >> sh) & 0xffff;
      st->stencil_zpass[f]     = (om->stencil_zpass     >> sh) & 0xffff;
      st->stencil_zfail[f]     = (om->stencil_zfail     >> sh) & 0xffff;
      st->stencil_fail[f]      = (om->stencil_fail      >> sh) & 0xffff;
      st->stencil_ref[f]       = (om->stencil_ref       >> sh) & 0xffff;
      st->stencil_mask[f]      = (om->stencil_mask      >> sh) & 0xffff;
      st->stencil_writemask[f] = (om->stencil_writemask >> sh) & 0xffff;
   }
   st->blend_mode_rgb = om->blend_mode & 0xffff;
   st->blend_mode_a   = om->blend_mode >> 16;
   st->blend_src_rgb  =  om->blend_func        & 0xff;
   st->blend_src_a    = (om->blend_func >> 8)  & 0xff;
   st->blend_dst_rgb  = (om->blend_func >> 16) & 0xff;
   st->blend_dst_a    = (om->blend_func >> 24) & 0xff;
   st->blend_const    = om->blend_const;
   memcpy(st->blend_constf, om->blend_constf, sizeof st->blend_constf);
   st->logic_op       = om->logic_op;
   st->zbuf_base      = depth_dev;
   st->cbuf_base      = color_dev;
   st->zbuf_pitch     = om->depth_pitch;
   st->cbuf_pitch     = om->color_pitch;
   st->zbuf_sample_stride = om->depth_sample_stride;
   st->cbuf_sample_stride = om->color_sample_stride;
   st->zbuf_layer_stride = om->depth_layer_stride;
   st->cbuf_layer_stride = om->color_layer_stride;
   st->zbuf_tiles = om->depth_tiles;
   st->zbuf_tiles_w = om->depth_tiles_w;
   st->cbuf_tiles = om->color_tiles;
   st->cbuf_tiles_w = om->color_tiles_w;
   st->color_format   = om->color_format;
   st->cbuf_writemask4 = om->colormask;
   /* resolve_om_state (host-side derivation, mirrors gfx_sw.h) */
   st->depth_enabled = !((st->depth_func == (uint32_t)VX_OM_DEPTH_FUNC_ALWAYS)
                      && !(st->depth_writemask & 1u));
   for (int f = 0; f < 2; ++f) {
      st->stencil_enabled[f] =
         !((st->stencil_func[f]  == (uint32_t)VX_OM_DEPTH_FUNC_ALWAYS)
        && (st->stencil_zpass[f] == (uint32_t)VX_OM_STENCIL_OP_KEEP)
        && (st->stencil_zfail[f] == (uint32_t)VX_OM_STENCIL_OP_KEEP));
   }
   st->blend_enabled = !((st->blend_mode_rgb == (uint32_t)VX_OM_BLEND_MODE_ADD)
                      && (st->blend_mode_a   == (uint32_t)VX_OM_BLEND_MODE_ADD)
                      && (st->blend_src_rgb  == (uint32_t)VX_OM_BLEND_FUNC_ONE)
                      && (st->blend_src_a    == (uint32_t)VX_OM_BLEND_FUNC_ONE)
                      && (st->blend_dst_rgb  == (uint32_t)VX_OM_BLEND_FUNC_ZERO)
                      && (st->blend_dst_a    == (uint32_t)VX_OM_BLEND_FUNC_ZERO));
   uint32_t m4 = om->colormask & 0xf;
   st->cbuf_writemask = (((m4 >> 0) & 1) * 0x000000ffu) | (((m4 >> 1) & 1) * 0x0000ff00u)
                      | (((m4 >> 2) & 1) * 0x00ff0000u) | (((m4 >> 3) & 1) * 0xff000000u);
   st->color_read  = (m4 != 0xf);
   st->color_write = (m4 != 0x0);
   st->stencil_ref_export = om->stencil_export;
   st->depth_format = om->depth_format;
}

/* A device draw stage's resident descriptor-table set: the table and every
 * buffer behind it that the draw owns. */
struct vp_stage_bufs {
   /* The table itself, kept until the queue has drained: the upload reads it
    * when the queue runs. */
   uint64_t    table[VP_DESC_TABLE_SLOTS];
   vx_buffer_h desc_buf;
   vx_buffer_h cbuf_bufs[GFX_FS_DESC_SLOTS];
   vx_buffer_h heap_bufs[GFX_FS_DESC_SLOTS];
   void       *heap_stage[GFX_FS_DESC_SLOTS];
   vx_buffer_h res_bufs[VP_MAX_DESCS];       /* borrowed from the screen */
   uint8_t    *desc_stage[GFX_FS_DESC_SLOTS];
   vx_buffer_h pair_buf;
   void       *pair_stage;
   vx_buffer_h partner_buf;
   void       *partner_stage;
};

static void
vp_stage_bufs_release(struct vp_stage_bufs *sb)
{
   if (sb->desc_buf) vx_buffer_release(sb->desc_buf);
   for (vx_buffer_h b : sb->cbuf_bufs)
      if (b) vx_buffer_release(b);
   for (vx_buffer_h b : sb->heap_bufs)
      if (b) vx_buffer_release(b);
   for (void *h : sb->heap_stage)
      free(h);
   for (uint8_t *st : sb->desc_stage)
      free(st);
   if (sb->pair_buf) vx_buffer_release(sb->pair_buf);
   free(sb->pair_stage);
   if (sb->partner_buf) vx_buffer_release(sb->partner_buf);
   free(sb->partner_stage);
}

/* A descriptor the draw's shaders write, brought home after the draw. */
struct vp_writeback {
   vx_buffer_h buf;
   uint64_t    host;
   uint32_t    off;
   uint32_t    size;
};

/* A range the draw's shaders may store to, imported or not: copies built from
 * its bytes go stale with the draw. */
struct vp_written {
   uint64_t host;
   uint32_t size;
};

#define VP_STAGE_CHECK(call, what)                                      \
   do {                                                                 \
      vx_result_t _r = (call);                                          \
      if (_r != VX_SUCCESS) {                                           \
         mesa_loge("vortexpipe: raster: %s failed (%s)", (what),        \
                   vx_result_string(_r));                               \
         return false;                                                  \
      }                                                                 \
   } while (0)

/* Build the resident descriptor table of a non-fragment draw stage -- its
 * constant buffers uploaded, each UBO/SSBO/image/acceleration-structure
 * descriptor relocated to the resource's device copy, then the
 * i64[VP_DESC_TABLE_SLOTS] table of their device bases -- and return its device
 * address in *out_dev. Such a stage overlays its own meanings on the arg-block
 * slots compute uses for constant buffers, so it reaches them only through this
 * table, handed to it in VP_ARG_DESC. Always built, zero-filled when the stage
 * binds nothing, so its table reads never dereference a null pointer. */
static bool
vp_stage_table_build(struct pipe_screen *screen, vx_device_h dev, vx_queue_h q,
                     const struct vp_fs_consts *c, const struct vp_bda *bda,
                     struct vp_as_ctx **asc, struct vp_writeback *wb, uint32_t *n_wb,
                     uint32_t max_wb, struct vp_written *wr, uint32_t *n_wr,
                     uint32_t max_wr, struct vp_stage_bufs *sb, uint64_t *out_dev)
{
   const uint32_t VP_JIT_BUF_PTR = 0u, VP_JIT_BUF_SIZE = 8u;
   const uint32_t VP_JIT_IMG_BASE = 0u;
   uint64_t *table = sb->table;
   table[VP_DESC_SLOT_BDA] = c && c->uses_addr_table ? bda->dev_addr : 0;
   if (c && !vp_tex_partners_upload(dev, q, &c->partners, &sb->partner_buf,
                                    &sb->partner_stage, &table[VP_DESC_SLOT_PARTNER]))
      return false;
   if (c && !vp_tex_pairs_upload(dev, q, c->pairs, c->num_pairs, &sb->pair_buf,
                                 &sb->pair_stage, &table[VP_DESC_SLOT_TEXPAIR]))
      return false;
   for (uint32_t i = 0; c && i < GFX_FS_DESC_SLOTS; i++) {
      if (!c->data[i] || !c->size[i])
         continue;
      const void *upload = c->data[i];
      bool has_desc = false;
      for (uint32_t d = 0; d < c->num_descs && d < VP_MAX_DESCS; d++)
         if ((c->descs[d].kind == VP_DESC_BUFFER ||
              c->descs[d].kind == VP_DESC_IMAGE ||
              c->descs[d].kind == VP_DESC_AS) &&
             c->descs[d].cbuf_index == i) { has_desc = true; break; }
      if (has_desc) {
         sb->desc_stage[i] = (uint8_t *)malloc(c->size[i]);
         if (!sb->desc_stage[i]) { mesa_loge("vortexpipe: raster: stage desc OOM"); return false; }
         memcpy(sb->desc_stage[i], c->data[i], c->size[i]);
         for (uint32_t d = 0; d < c->num_descs && d < VP_MAX_DESCS; d++) {
            if (c->descs[d].cbuf_index != i)
               continue;
            if (c->descs[d].kind == VP_DESC_AS) {
               /* Acceleration structure, as the fragment stage relocates it:
                * the relocation is the structure's own, not the stage's, so
                * every stage shares the one context and a structure bound to
                * several is brought across once. */
               const uint32_t aoff = c->descs[d].offset;
               if (aoff + 8u > c->size[i]) {
                  continue;
               }
               uint8_t *slot = sb->desc_stage[i] + aoff;
               uint64_t tlas_host = 0;
               memcpy(&tlas_host, slot, sizeof tlas_host);
               if (!tlas_host) {
                  continue;
               }
               if (!*asc) {
                  *asc = vp_as_begin(screen, dev, q, vp_screen_has_rtu(screen));
                  if (!*asc) {
                     mesa_loge("vortexpipe: raster: no acceleration-structure context");
                     return false;
                  }
               }
               const uint64_t tlas_dev = vp_as_relocate(*asc, tlas_host);
               if (!vp_as_ok(*asc)) {
                  mesa_loge("vortexpipe: raster: acceleration-structure copy failed");
                  return false;
               }
               memcpy(slot, &tlas_dev, sizeof tlas_dev);
               continue;
            }
            if (c->descs[d].kind == VP_DESC_IMAGE) {
               /* Storage image, as the fragment stage relocates it: resident,
                * so a store through this descriptor lands in the one device
                * copy of its bytes that every other path -- the other stages,
                * the translation table -- reads and brings home. */
               const uint32_t ioff = c->descs[d].offset;
               if (ioff + sizeof(struct lp_descriptor) > c->size[i]) {
                  continue;
               }
               uint8_t *slot = sb->desc_stage[i] + ioff;
               uint64_t img_host = 0;
               memcpy(&img_host, slot + VP_JIT_IMG_BASE, sizeof img_host);
               uint32_t isize = vp_screen_image_bytes(screen, slot);
               if (img_host && !isize) {
                  vp_desc_image_null(slot);
               }
               if (!img_host || !isize) {
                  continue;
               }
               if (!vp_screen_image_sparse(screen, q, slot, &isize)) {
                  mesa_loge("vortexpipe: raster: stage sparse image residency not on the device");
                  return false;
               }
               vp_desc_image_stamp_format(slot);
               uint32_t ires_off = 0;
               uint64_t idev = vp_screen_resident_addr(screen,
                                                       (const void *)(uintptr_t)img_host,
                                                       isize, &sb->res_bufs[d],
                                                       &ires_off);
               if (!idev) {
                  mesa_loge("vortexpipe: raster: no device memory for a stage image");
                  return false;
               }
               if (!vp_screen_resident_upload(screen, q,
                                              (const void *)(uintptr_t)img_host, isize))
                  return false;
               memcpy(slot + VP_JIT_IMG_BASE, &idev, sizeof idev);
               if (c->descs[d].writable && *n_wr < max_wr) {
                  wr[*n_wr].host = img_host;
                  wr[*n_wr].size = isize;
                  (*n_wr)++;
               }
               if (c->descs[d].writable && *n_wb < max_wb &&
                   !vp_screen_resident_shared(screen, (const void *)(uintptr_t)img_host, isize)) {
                  wb[*n_wb].buf  = sb->res_bufs[d];
                  wb[*n_wb].host = img_host;
                  wb[*n_wb].off  = ires_off;
                  wb[*n_wb].size = isize;
                  (*n_wb)++;
               }
               continue;
            }
            if (c->descs[d].kind != VP_DESC_BUFFER) {
               continue;
            }
            uint32_t off = c->descs[d].offset;
            if (off + VP_JIT_BUF_SIZE + 4u > c->size[i])
               continue;
            uint64_t host_ptr = 0; uint32_t num_elems = 0;
            memcpy(&host_ptr,  sb->desc_stage[i] + off + VP_JIT_BUF_PTR,  sizeof host_ptr);
            memcpy(&num_elems, sb->desc_stage[i] + off + VP_JIT_BUF_SIZE, sizeof num_elems);
            uint32_t rsz = num_elems * (c->descs[d].elem_bytes
                                        ? c->descs[d].elem_bytes : 1u);
            if (!host_ptr || !rsz)
               continue;
            /* Resident, as the fragment stage's; the handle is borrowed. */
            uint32_t res_off = 0;
            uint64_t res_dev = vp_screen_resident_addr(screen,
                                                       (const void *)(uintptr_t)host_ptr,
                                                       rsz, &sb->res_bufs[d], &res_off);
            if (!res_dev) {
               mesa_loge("vortexpipe: raster: no device memory for a stage resource");
               return false;
            }
            if (!vp_screen_resident_upload(screen, q, (const void *)(uintptr_t)host_ptr, rsz))
               return false;
            memcpy(sb->desc_stage[i] + off + VP_JIT_BUF_PTR, &res_dev, sizeof res_dev);
            if (c->descs[d].writable && *n_wr < max_wr) {
               wr[*n_wr].host = host_ptr;
               wr[*n_wr].size = rsz;
               (*n_wr)++;
            }
            if (c->descs[d].writable && *n_wb < max_wb &&
                !vp_screen_resident_shared(screen, (const void *)(uintptr_t)host_ptr, rsz)) {
               wb[*n_wb].buf  = sb->res_bufs[d];
               wb[*n_wb].host = host_ptr;
               wb[*n_wb].off  = res_off;
               wb[*n_wb].size = rsz;
               (*n_wb)++;
            }
         }
         upload = sb->desc_stage[i];
      }
      VP_STAGE_CHECK(vx_buffer_create(dev, c->size[i], VX_MEM_READ, &sb->cbuf_bufs[i]),
                     "vx_buffer_create(stage cbuf)");
      uint64_t cb_dev = 0;
      VP_STAGE_CHECK(vx_buffer_address(sb->cbuf_bufs[i], &cb_dev),
                     "vx_buffer_address(stage cbuf)");
      VP_STAGE_CHECK(vx_enqueue_write(q, sb->cbuf_bufs[i], 0, upload, c->size[i], 0, NULL, NULL),
                     "vx_enqueue_write(stage cbuf)");
      if (!vp_desc_sideband_upload(dev, q, &c->heap[i], c->size[i],
                                   &sb->heap_bufs[i], &sb->heap_stage[i],
                                   &table[VP_DESC_SLOT_SIDEBAND + i]))
         return false;
      table[i] = cb_dev;
   }
   VP_STAGE_CHECK(vx_buffer_create(dev, sizeof(sb->table), VX_MEM_READ, &sb->desc_buf),
                  "vx_buffer_create(stage desc)");
   VP_STAGE_CHECK(vx_buffer_address(sb->desc_buf, out_dev), "vx_buffer_address(stage desc)");
   VP_STAGE_CHECK(vx_enqueue_write(q, sb->desc_buf, 0, table, sizeof(sb->table), 0, NULL, NULL),
                  "vx_enqueue_write(stage desc)");
   return true;
}

#undef VP_STAGE_CHECK

/* The memory one batch of geometry threads may hold: its records, lists and
 * counts. A draw with more input primitives runs as several batches, each
 * drained through the front end before the next one's geometry kernel. */
#define VP_GS_BATCH_BYTES (32u << 20)

/* The bytes one geometry thread needs: its output records, then its list
 * entries -- staged and dense when its counts are not static -- and counts. */
static uint64_t
vp_gs_thread_bytes(const struct vp_gs_info *gi, uint32_t stride)
{
   const uint64_t rec = (uint64_t)gi->nregions * gi->max_vertices * stride;
   if (gi->dynamic)
      return rec + (vp_gs_staged_regions(gi) + 1u) * gi->max_prims * sizeof(pipe_list_entry_t) +
             8u * gi->nregions;
   return rec + (uint64_t)MAX2(gi->static_prims[0], 0) * sizeof(pipe_list_entry_t);
}

extern "C" bool
vp_gs_batch_fits(const struct vp_gs_info *gi, uint32_t stride)
{
   return vp_gs_thread_bytes(gi, stride) * gi->invocations <= VP_GS_BATCH_BYTES;
}

/* Threads per batch: whole input primitives (every invocation of each). */
static uint32_t
vp_gs_batch_threads(const struct vp_gs_info *gi, uint32_t stride)
{
   const uint64_t per_prim = vp_gs_thread_bytes(gi, stride) * gi->invocations;
   const uint64_t prims = MAX2(VP_GS_BATCH_BYTES / MAX2(per_prim, (uint64_t)1), (uint64_t)1);
   return (uint32_t)MIN2(prims * gi->invocations, (uint64_t)UINT32_MAX / 2u);
}

/* Where the ordering of a batch whose counts are not static keeps its parts,
 * as byte offsets in one buffer. */
struct vp_gs_scan_layout {
   uint64_t staged;    /* pipe_list_entry_t[batch * max_prims]: each thread's own */
   uint64_t counts;    /* uint32[batch * nregions] */
   uint64_t offsets;   /* uint32[batch * nregions]: their exclusive scan */
   uint64_t part;      /* uint32[G * nregions] */
   uint64_t totals;    /* uint32[nregions]: primitives per region */
   uint64_t scratch;   /* uint32[G * 2 * T] */
   uint64_t dense;     /* pipe_list_entry_t[batch * max_prims]: in thread order */
   uint64_t bytes;
};

static struct vp_gs_scan_layout
vp_gs_scan_layout_make(const struct vp_gs_info *gi, uint32_t batch, uint32_t G, uint32_t T)
{
   struct vp_gs_scan_layout l = {};
   const uint64_t list = (uint64_t)batch * gi->max_prims * sizeof(pipe_list_entry_t);
   const uint64_t cnt = (uint64_t)batch * gi->nregions * 4u;
   uint64_t at = 0;
   l.staged  = at; at += list * vp_gs_staged_regions(gi);
   l.counts  = at; at += cnt;
   l.offsets = at; at += cnt;
   l.part    = at; at += (uint64_t)G * gi->nregions * 4u;
   l.totals  = at; at += 4u * PIPE_SCAN_MAX_LANES;
   l.scratch = at; at += (uint64_t)G * 2u * T * 4u;
   l.dense   = (at + 15u) & ~(uint64_t)15u;
   l.bytes   = l.dense + list + 16u;
   return l;
}

/* The query counters a batch's scan adds its totals to: every emitted
 * primitive to the geometry primitives, and each stream's to its generated
 * primitives -- stream 0's, which are rasterized, also to the clipper's. */
static void
vp_gs_scan_queries(const struct vp_gs_info *gi, uint64_t query_block, pipe_scan_arg_t *sa)
{
   sa->query_addr = query_block;
   sa->query_sum = GFX_QC_GS_PRIMITIVES;
   for (unsigned q = 0; q < 3; q++)
      sa->query_lane[q] = ~0u;
   unsigned lane = 0;
   for (unsigned st = 0; st < 4; st++) {
      if (!(gi->stream_mask & (1u << st)))
         continue;
      const unsigned sh = 8u * lane++;
      const uint32_t gen = st == 0 ? GFX_QC_PRIMS_GENERATED : GFX_QC_STREAM(st, 0);
      sa->query_lane[0] = (sa->query_lane[0] & ~(0xffu << sh)) | (gen << sh);
      if (st == 0) {
         sa->query_lane[1] = (sa->query_lane[1] & ~(0xffu << sh)) | (GFX_QC_CLIP_INVOCATIONS << sh);
         sa->query_lane[2] = (sa->query_lane[2] & ~(0xffu << sh)) | (GFX_QC_CLIP_PRIMITIVES << sh);
      }
   }
}

extern "C" void
vp_ts_counts(uint32_t mode, const float *levels, uint32_t counts[3])
{
   gfx_tess_patch_t p;
   gfx_tess::process(mode, levels, levels + 4, &p);
   counts[0] = p.num_points;
   counts[1] = p.num_prims;
   counts[2] = p.num_units;
}

/* The memory one batch of tessellated patches may hold on the control side:
 * its control-point and patch records, descriptors, counts and their scan. A
 * draw with more patches runs as several batches, each drained through the
 * front end before the next one's control kernel. */
#define VP_TS_BATCH_BYTES (32u << 20)

/* The budget a batch, and a range of one, stays within: VP_TS_BATCH_BYTES, or
 * VORTEXPIPE_TS_BATCH_BYTES, which a test sets small, draw by draw, to run a
 * draw in many. */
static uint64_t
vp_ts_budget(void)
{
   const char *e = getenv("VORTEXPIPE_TS_BATCH_BYTES");
   const uint64_t v = e ? strtoull(e, NULL, 0) : 0u;
   return v ? v : VP_TS_BATCH_BYTES;
}

static uint64_t
vp_ts_patch_bytes(const struct vp_ts_params *ts)
{
   return (uint64_t)ts->tcs->out_verts * ts->tcs->layout.stride + ts->tcs->patch_stride +
          sizeof(gfx_tess_patch_t) + 24u;
}

/* Patches per batch: what the control side's budget holds, and with levels
 * known on the host, what the evaluation records and list it makes hold. */
static uint32_t
vp_ts_batch_patches(const struct vp_ts_params *ts, const uint32_t counts[3])
{
   uint32_t batch = (uint32_t)MAX2(MIN2((uint64_t)ts->patches,
                                        vp_ts_budget() / vp_ts_patch_bytes(ts)), (uint64_t)1);
   if (ts->static_levels && counts[0]) {
      const uint64_t per = (uint64_t)counts[0] * ts->tes->layout.stride +
                           (uint64_t)counts[1] * sizeof(pipe_list_entry_t);
      batch = (uint32_t)MAX2(MIN2((uint64_t)batch, vp_ts_budget() / per), (uint64_t)1);
   }
   return batch;
}

/* The batches a tessellated draw runs in. */
static uint32_t
vp_ts_batches(const struct vp_ts_params *ts)
{
   uint32_t counts[3] = { 0, 0, 0 };
   if (ts->static_levels)
      vp_ts_counts(ts->tes->mode, ts->tcs->levels, counts);
   const uint32_t b = vp_ts_batch_patches(ts, counts);
   return (ts->patches + b - 1u) / b;
}

/* Where a batch keeps its control-side parts, as byte offsets in one buffer. */
struct vp_ts_layout {
   uint64_t cprec;     /* control-point records */
   uint64_t patchrec;  /* patch records */
   uint64_t desc;      /* gfx_tess_patch_t per patch */
   uint64_t counts;    /* uint32[3] per patch */
   uint64_t offsets;   /* their exclusive scan */
   uint64_t part;      /* uint32[G * 3] */
   uint64_t totals;    /* uint32[3] */
   uint64_t scratch;   /* uint32[G * 2 * T] */
   uint64_t bytes;
};

static struct vp_ts_layout
vp_ts_layout_make(const struct vp_ts_params *ts, uint32_t batch, uint32_t G, uint32_t T)
{
   struct vp_ts_layout l = {};
   uint64_t at = 0;
   auto take = [&](uint64_t bytes) {
      const uint64_t o = (at + 15u) & ~(uint64_t)15u;
      at = o + bytes;
      return o;
   };
   l.cprec    = take((uint64_t)batch * ts->tcs->out_verts * ts->tcs->layout.stride);
   l.patchrec = take((uint64_t)batch * ts->tcs->patch_stride);
   l.desc     = take((uint64_t)batch * sizeof(gfx_tess_patch_t));
   l.counts   = take((uint64_t)batch * 12u);
   l.offsets  = take((uint64_t)batch * 12u);
   l.part     = take((uint64_t)G * 12u);
   l.totals   = take(16u);
   l.scratch  = take((uint64_t)G * 2u * T * 4u);
   l.bytes    = at + 16u;
   return l;
}

/* The memory a window of mesh workgroups may hold -- their records, list
 * entries and counts -- and a chunk of task workgroups -- their payloads and
 * mesh grids. A draw with more workgroups runs them window by window, or chunk
 * by chunk, each drained through what follows it before the next begins. */
#define VP_MESH_WINDOW_BYTES (32u << 20)
#define VP_TASK_CHUNK_BYTES  (32u << 20)
/* The front-end passes a window records for primitives only the device counts:
 * a pass the count does not reach is skipped on the device. A window that may
 * need more reads its count back. */
#define VP_MESH_PASSES 8u
/* The windows a task chunk records when only the device knows its mesh
 * workgroups: each launches from the words mesh_launch_k leaves, and an empty
 * one skips the rest of the chunk. A chunk that may need more reads its count
 * back. */
#define VP_MESH_DEV_WINDOWS 8u

static bool
vp_mesh_static(const struct vp_mesh_info *mi)
{
   return mi->static_prims >= 0;
}

/* List entries a mesh workgroup's slot holds: its static count, or its most. */
static uint32_t
vp_mesh_entries(const struct vp_mesh_info *mi)
{
   return vp_mesh_static(mi) ? (uint32_t)mi->static_prims : mi->max_prims;
}

/* The bytes one mesh workgroup's slot of a window takes: its vertex and
 * primitive records and its list entries -- staged, compacted and dense, and
 * its count and their scan, when the count is not static. */
static uint64_t
vp_mesh_wg_bytes(const struct vp_mesh_info *mi)
{
   const uint64_t rec = (uint64_t)mi->max_vertices * mi->layout.stride +
                        (uint64_t)mi->max_prims * mi->prim_stride;
   if (vp_mesh_static(mi))
      return rec + (uint64_t)vp_mesh_entries(mi) * sizeof(pipe_list_entry_t);
   return rec + 3ull * mi->max_prims * sizeof(pipe_list_entry_t) + 8u;
}

extern "C" bool
vp_mesh_workgroup_fits(const struct vp_mesh_info *mi)
{
   return vp_mesh_wg_bytes(mi) <= VP_MESH_WINDOW_BYTES;
}

extern "C" uint32_t
vp_mesh_lmem_bytes(const struct vp_mesh_info *mi)
{
   const uint32_t shared = (mi->shared_size + 15u) & ~15u;
   return mi->static_prims >= 0 ? shared : shared + GFX_MESH_LMEM_BYTES(mi->invocations);
}

/* Mesh workgroups per window. */
static uint32_t
vp_mesh_window(const struct vp_mesh_info *mi)
{
   return (uint32_t)MAX2(VP_MESH_WINDOW_BYTES / MAX2(vp_mesh_wg_bytes(mi), (uint64_t)1),
                         (uint64_t)1);
}

/* The bytes one task workgroup of a chunk takes: its payload, its mesh grid,
 * their count and its first mesh workgroup. */
static uint64_t
vp_task_bytes(const struct vp_mesh_info *ti)
{
   return ((ti->payload_size + 15u) & ~15u) + 16u + 8u;
}

/* CTAs a persistent stage grid of `block`-thread workgroups, each taking `lmem`
 * bytes of local memory, fills the device with: as many as every core can hold
 * at once, but no more than there are workgroups. */
static uint32_t
vp_stage_grid(uint32_t cores, uint32_t warps, uint32_t threads, uint32_t block, uint32_t lmem,
              uint64_t lmem_cap, uint32_t items)
{
   const uint32_t wpb = MAX2((block + threads - 1u) / threads, 1u);
   uint32_t per_core = MAX2(warps / wpb, 1u);
   if (lmem && lmem_cap)
      per_core = MIN2(per_core, MAX2((uint32_t)(lmem_cap / lmem), 1u));
   return MAX2(MIN2(cores * per_core, items), 1u);
}

/* Where a mesh draw keeps the working set of its windows and task chunks, as
 * byte offsets in one buffer. */
struct vp_mesh_layout {
   uint64_t vrec;      /* the window's vertex records */
   uint64_t prec;      /* its primitive records */
   uint64_t prims;     /* its list entries: the dense list (static) or staged */
   uint64_t live;      /* compacted entries (not static) */
   uint64_t list;      /* the dense list (not static) */
   uint64_t pcnt;      /* uint32 per workgroup (not static) */
   uint64_t pbase;     /* their exclusive scan */
   uint64_t payload;   /* the chunk's task payloads */
   uint64_t tgrid;     /* uint32[4] per task: its mesh grid */
   uint64_t tcount;    /* uint32 per task: its mesh workgroups */
   uint64_t tbase;     /* their exclusive scan */
   uint64_t meta;      /* gfx_mesh_meta_t per chunk */
   uint64_t windows;   /* gfx_mesh_window_t[VP_MESH_DEV_WINDOWS] */
   uint64_t overflow;  /* uint32: an indirect draw's grid holds more than its windows */
   uint64_t part;      /* scan partials */
   uint64_t totals;    /* scan totals */
   uint64_t scratch;   /* scan scratch */
   uint64_t bytes;
};

static struct vp_mesh_layout
vp_mesh_layout_make(const struct vp_mesh_info *mi, const struct vp_mesh_info *ti, uint32_t window,
                    uint32_t chunk, uint32_t chunks, bool dev_windows, uint32_t G, uint32_t T)
{
   struct vp_mesh_layout l = {};
   const uint64_t E = sizeof(pipe_list_entry_t);
   const bool stat = vp_mesh_static(mi);
   uint64_t at = 0;
   auto put = [&](uint64_t *field, uint64_t bytes) {
      at = (at + 63u) & ~(uint64_t)63u;
      *field = at;
      at += bytes;
   };
   put(&l.vrec, (uint64_t)window * mi->max_vertices * mi->layout.stride);
   put(&l.prec, (uint64_t)window * mi->max_prims * mi->prim_stride);
   put(&l.prims, (uint64_t)window * vp_mesh_entries(mi) * E);
   if (!stat) {
      put(&l.live, (uint64_t)window * mi->max_prims * E);
      put(&l.list, (uint64_t)window * mi->max_prims * E);
      put(&l.pcnt, (uint64_t)window * 4u);
      put(&l.pbase, (uint64_t)window * 4u);
   }
   if (ti) {
      put(&l.payload, (uint64_t)chunk * ((ti->payload_size + 15u) & ~15u));
      put(&l.tgrid, (uint64_t)chunk * 16u);
      put(&l.tcount, (uint64_t)chunk * 4u);
      put(&l.tbase, (uint64_t)chunk * 4u);
   }
   put(&l.meta, (uint64_t)chunks * sizeof(gfx_mesh_meta_t));
   if (ti || dev_windows) {
      put(&l.windows, (uint64_t)VP_MESH_DEV_WINDOWS * sizeof(gfx_mesh_window_t));
      put(&l.overflow, 16u);
   }
   put(&l.part, (uint64_t)G * 4u);
   put(&l.totals, 4u * PIPE_SCAN_MAX_LANES);
   put(&l.scratch, (uint64_t)G * 2u * T * 4u);
   l.bytes = at + 16u;
   return l;
}

extern "C" bool
vp_raster_draw(struct pipe_screen *screen, vx_device_h dev,
               struct vp_raster_pool *pool,
               const void *vs_vxbin, size_t vs_vxbin_size,
               vx_module_h *vs_module_io, vx_kernel_h *vs_kernel_io,
               const void *fs_vxbin, size_t fs_vxbin_size,
               vx_module_h *fs_module_io, vx_kernel_h *fs_kernel_io,
               uint32_t vertex_count,
               uint32_t first_vertex,
               uint32_t instance_count, uint32_t first_instance,
               const struct vp_vs_layout *layout,
               const struct vp_vertex_input *vin,
               const struct vp_ia_params *ia,
               uint64_t color_dev, uint64_t depth_dev,
               uint32_t width, uint32_t height,
               const struct vp_om_params *om,
               uint32_t num_tex, const uint64_t *tex_dev, const struct vp_tex_params *tex,
               const struct vp_rast_state *rs, uint32_t view_index,
               uint32_t draw_id, int32_t first_vertex_param,
               bool sw_tex, bool sw_om, bool sw_raster,
               const struct vp_viewports *vps,
               const struct vp_fs_consts *fs_consts,
               const struct vp_fs_consts *vs_consts,
               const struct vp_mrt_params *mrt,
               const struct vp_xfb_params *xfb,
               const struct vp_gs_params *gs,
               const struct vp_ts_params *ts,
               const struct vp_mesh_params *ms,
               const struct vp_dev_args *pred)
{
   /* The stages' texel bases as sampled: a null view's is the pool's zero texel,
    * set once the texstate buffer that holds it exists (below). */
   uint64_t tex_base[VX_TEX_STAGE_COUNT] = { 0 };
   for (uint32_t s = 0; s < num_tex && s < VX_TEX_STAGE_COUNT; ++s)
      tex_base[s] = tex_dev[s];
   tex_dev = tex_base;
   /* A draw targeting >1 colour attachment exports once per attachment, and the
    * merger carries per-attachment state selected by the attachment index the
    * export address carries. Whether that is legal depends on depth/stencil
    * WRITE state, which this function cannot see -- the caller decides and says
    * so through sw_om, because the FS had to be translated for the same answer. */
   const bool mrt_active = mrt && mrt->num_color > 1;
   /* Under early fragment tests the FS wrapper runs the depth/stencil stage
    * itself, ahead of the shader, so the merger after it gets the stage off. */
   struct vp_om_params om_merge;
   const struct vp_om_params *om_ds = NULL;
   if (om->early_tests) {
      om_ds = om;
      om_merge = *om;
      om_merge.depth_test = false;
      om_merge.depth_write = false;
      om_merge.stencil_func = VX_OM_DEPTH_FUNC_ALWAYS | (VX_OM_DEPTH_FUNC_ALWAYS << 16);
      om_merge.stencil_fail = om_merge.stencil_zfail = om_merge.stencil_zpass =
         VX_OM_STENCIL_OP_KEEP | (VX_OM_STENCIL_OP_KEEP << 16);
      om_merge.stencil_writemask = 0;
      /* The rasterizer's early-Z reads the merger's ALWAYS and would only
       * fetch depth it can never cull against. */
      om_merge.earlyz_safe = false;
      om = &om_merge;
   }
   /* Instancing: the draw runs the whole VS -> setup -> bin -> raster
    * pipeline over instance_count × verts_per_instance vertices (each instance is
    * just more primitives — the true-GPU shape). verts_per_instance is the
    * per-instance vertex count (draws[0].count for a list, 3*tris for a strip);
    * the VS resolves gl_InstanceIndex from arg slots 3/4 (below). A single
    * instance keeps the pre-instancing counts exactly (fast path). */
   const uint32_t inst_count = instance_count ? instance_count : 1;
   const uint32_t verts_per_instance = vertex_count;
   /* A byte-count draw (pred->count_addr): vertex_count is the bound the draw is
    * sized for; how many of them it has is worked out on the device. A plain
    * list, one instance, through the vertex stage alone. */
   const bool byte_count = pred && pred->count_addr;
   if (byte_count && (gs || ts || ms || ia || inst_count != 1 || !pred->count_out)) {
      mesa_loge("vortexpipe: raster: a byte-count draw takes a plain list of one instance");
      return false;
   }
   const uint32_t total_verts = verts_per_instance * inst_count;
   /* A polygon drawn as lines or points takes one primitive per edge or vertex
    * of each triangle, so its count is the vertex count. Primitives do not
    * cross instances: a partial one at the end of each is dropped. */
   const uint32_t lper = rs->adjacency ? 4u : 2u, tper = rs->adjacency ? 6u : 3u;
   const uint32_t inst_prims = rs->prim_type == SETUP_PRIM_LINE ? verts_per_instance / lper
                             : rs->prim_type == SETUP_PRIM_POINT ? verts_per_instance
                             : rs->prim_type == SETUP_PRIM_POLYGON ? verts_per_instance / tper * 3
                             : verts_per_instance / tper;
   /* With a geometry stage, setup reads the records the geometry kernel writes
    * (rl) through its primitive list: every thread's static count of
    * primitives on the rasterized stream, three per triangle drawn as lines or
    * points. */
   const struct vp_gs_info *gi = gs ? gs->info : NULL;
   /* With mesh stages, the mesh workgroups' records, window by window. */
   const struct vp_mesh_info *mi = ms ? ms->ms : NULL, *ti = ms ? ms->ts : NULL;
   const struct vp_vs_layout *rl = gs ? &gi->layout : ms ? &mi->layout
                                 : ts ? &ts->tes->layout : layout;
   const uint32_t poly = rs->prim_type == SETUP_PRIM_POLYGON ? 3u : 1u;
   const bool ms_stat = ms && vp_mesh_static(mi);
   /* List entries per mesh workgroup, mesh workgroups per window, and as many
    * as the draw is known to have (a task stage's count is found on the
    * device). */
   const uint32_t ms_per = ms ? vp_mesh_entries(mi) : 0u;
   const uint32_t ms_window = ms ? vp_mesh_window(mi) : 0u;
   /* The mesh workgroups every task launches, when the task shader fixes them. */
   const uint64_t fanout = ti && ti->fanout_fixed
                         ? MIN2((uint64_t)ti->fanout[0] * ti->fanout[1] * ti->fanout[2],
                                (uint64_t)GFX_MESH_MAX_WORKGROUPS)
                         : 0u;
   /* An indirect draw whose grid only the device knows. */
   const bool ms_ind = ms && !ti && ms->record_addr;
   uint64_t ms_known = ms_window;
   if (ms_ind) {
      /* Its windows' front-end passes are recorded up front, guarded on the
       * count: a window holds no more workgroups than they cover. */
      const uint64_t wg_prims = (uint64_t)MAX2(ms_stat ? ms_per : mi->max_prims, 1u) * poly;
      const uint64_t passes = (uint64_t)(PIPE_PASS_MAX_PRIMS / poly * poly) * VP_MESH_PASSES;
      ms_known = MIN2(ms_known, MAX2(passes / wg_prims, (uint64_t)1));
   }
   if (ms && !ti && !ms_ind)
      ms_known = (uint64_t)ms->grid[0] * ms->grid[1] * ms->grid[2];
   else if (ti && ti->fanout_fixed)
      ms_known = (uint64_t)ms->grid[0] * ms->grid[1] * ms->grid[2] * fanout;
   const uint32_t ms_wgs = (uint32_t)MIN2(ms_known, (uint64_t)ms_window);
   if (ms && !ti && !ms_ind && ms_known > GFX_MESH_MAX_WORKGROUPS) {
      mesa_loge("vortexpipe: raster: mesh grid of %llu workgroups is past the limit",
                (unsigned long long)ms_known);
      return false;
   }
   const bool gs_dyn = gs && gi->dynamic;
   /* Primitives each geometry thread puts on the rasterized stream (0):
    * exactly, with static counts, or at most. */
   const uint32_t gs_per = !gs || !(gi->stream_mask & 1u) ? 0u
                         : gs_dyn ? gi->max_prims : (uint32_t)MAX2(gi->static_prims[0], 0);
   /* After tessellation the geometry stage's input primitives are the
    * tessellator's: every patch's, or a bound on them. */
   uint32_t ts_counts[3] = { 0, 0, 0 };
   if (ts && ts->static_levels)
      vp_ts_counts(ts->tes->mode, ts->tcs->levels, ts_counts);
   const uint64_t gs_in64 = !gs ? 0u : !ts ? (uint64_t)gs->in_prims
                          : ts->static_levels ? (uint64_t)ts->patches * ts_counts[1]
                          : (uint64_t)ts->patches * GFX_TESS_MAX_PRIMS;
   const uint32_t gs_threads = (uint32_t)MIN2(gs_in64 * (gs ? gi->invocations : 0u),
                                              (uint64_t)UINT32_MAX / 2u);
   /* Threads per batch: whole input primitives whose records, lists and counts
    * fit VP_GS_BATCH_BYTES. */
   const uint32_t gs_batch = gs ? vp_gs_batch_threads(gi, rl->stride) : 0u;
   /* With tessellation, setup reads the evaluation records through the list
    * the stitch kernel writes: every patch's primitives when the levels are
    * known on the host, and a bound on them otherwise. */
   const uint64_t ts_prims = !ts ? 0u
                           : ts->static_levels ? (uint64_t)ts->patches * ts_counts[1] * poly
                           : (uint64_t)ts->patches * GFX_TESS_MAX_PRIMS * poly;
   const uint64_t num_tris64 = ms ? (uint64_t)ms_wgs * ms_per * poly
                             : gs ? (uint64_t)gs_threads * gs_per * poly
                             : ts ? ts_prims
                             : (uint64_t)inst_prims * inst_count;
   /* A tessellated draw runs batch by batch, each batch's primitives counted
    * on its own, so a draw-wide bound past 2^32 only says some are made. */
   if (num_tris64 > UINT32_MAX && !ts) {
      mesa_logw("vortexpipe: raster: draw makes more than 2^32 primitives");
      return false;
   }
   const uint32_t num_tris = (uint32_t)MIN2(num_tris64, (uint64_t)UINT32_MAX);
   if (num_tris == 0 && !gs && !ts && !ms) {
      mesa_logw("vortexpipe: raster: draw has no complete primitive");
      return false;
   }
   /* Nothing reaches the rasterizer without a fragment kernel, nor from a
    * geometry stage that emits nothing to rasterize: the batch is then the
    * shader stages alone, run for their side effects. */
   const bool vs_only = fs_vxbin == NULL || num_tris == 0;
   if (!pool) {
      mesa_loge("vortexpipe: raster: no front-end pool");
      return false;
   }

   /* The VS runs as stage 0 of this draw (below): its output buffer is sized
    * + allocated here and consumed in place by setup and the FS — no separate
    * host-blocking VS launch, no readback, no host vertex expansion. */

   /* ---- dense tile grid, sized from the framebuffer ------------------- *
    * Bins == RASTER tiles, so the grid count (bin_cols*bin_rows) is the
    * RASTER TILE_COUNT — host-known, no num_tiles readback. The front end
    * emits one header per tile (empty tiles get pids_count=0). */
   const uint32_t BIN      = 1u << RASTER_BIN_LOGSIZE;
   const uint32_t bin_cols = (width  + BIN - 1) / BIN;
   const uint32_t bin_rows = (height + BIN - 1) / BIN;
   const uint32_t num_bins = bin_cols * bin_rows;
   const uint32_t MS       = SETUP_MAX_SUB;
   /* RASTER numbers a pass's records with a VX_RASTER_PID_BITS pid, at most
    * GFX_RASTER_MAX_PRIMS of them, and a front-end pass of PIPE_PASS_MAX_PRIMS
    * primitives stays within that. A larger draw runs as consecutive passes over
    * its primitive ranges, in draw order; a polygon drawn as lines or points
    * keeps a triangle's three primitives in one pass. */
   const uint32_t pass_cap  = PIPE_PASS_MAX_PRIMS / poly * poly;
   /* A byte-count draw's primitives are counted on the device: one pass. */
   if (byte_count && num_tris > pass_cap) {
      mesa_loge("vortexpipe: raster: a byte-count draw's bound takes more than one pass");
      return false;
   }
   const uint32_t pass_tris = MIN2(gs ? (uint32_t)MIN2((uint64_t)gs_batch * gs_per * poly,
                                                       (uint64_t)pass_cap)
                                      : num_tris, pass_cap);
   /* A mesh draw's working set: its window and task chunk, in one buffer. */
   vx_buffer_h msbuf = NULL;
   uint64_t ms_dev = 0;
   struct vp_mesh_layout msl = {};
   const uint32_t P_max    = pass_tris * MS;         /* worst-case kept prims of a pass */

   /* keys[] holds one (bin,prim) entry per coarse 128 px bin a prim's bbox
    * covers; the exact count is meta[1], known only on-device. Size worst-case
    * (every kept prim covers every bin) so the launch chain needs no mid-frame
    * readback. The coarse bins make this far smaller than 32 px tiles, and
    * rast_bin_header_t's 32-bit fields lift the old 16-bit cap; tighter /
    * segmented allocation is a follow-up. */
   const uint32_t keys_cap = P_max && num_bins ? P_max * num_bins : 1;

   const size_t PRIM_SZ = sizeof(graphics::rast_prim_t);
   const size_t HDR_SZ  = sizeof(graphics::rast_bin_header_t);
   const size_t BBOX_SZ = sizeof(setup_bbox_t);
   const size_t TILEBUF_SZ = (size_t)num_bins * HDR_SZ + (size_t)keys_cap * 4;

   bool ok = false;
   vx_queue_h  q     = NULL;

   /* The front-end working set + colour/depth/texture buffers are resident
    * (pool- / context-owned); only the per-draw VS-output + vertex-input
    * buffers are owned here. */
   vx_buffer_h vsbuf = NULL, tbuf = NULL, fabuf = NULL, ia_user_buf = NULL;
   /* The geometry stage's records and primitive list. */
   vx_buffer_h gsbuf = NULL, plbuf = NULL, scanbuf = NULL, gxbuf = NULL;
   /* Front-end passes of the draw staged for the geometry front end. */
   uint32_t geom_passes = 0;
   /* Read by the queue, so they live until it drains. */
   gfx_ia_t ia_rec;
   ia_arg_t ia_args[3];
   vx_launch_info_t ia_li[3];
   uint32_t ia_nli = 0;
   const bool ia_restart = ia && ia->restart;
   /* The tessellation stages': the control side, the evaluation records, the
    * primitive list, the batch descriptors and the shared patch descriptor. */
   vx_buffer_h tsbuf = NULL, tesbuf = NULL, tlbuf = NULL, tdbuf = NULL, tpbuf = NULL;
   /* Borrowed from the screen's residency table -- one per distinct vertex
    * buffer, resident for the resource's life rather than the draw's. */
   vx_buffer_h vbufs_dev[VP_MAX_VERTEX_ATTRIBS] = { NULL };
   /* Per-draw FS descriptor table + one device buffer per bound fragment
    * constant buffer (push constants / UBOs / descriptor blob). */
   vx_buffer_h fs_desc_buf = NULL;
   vx_buffer_h fs_cbuf_bufs[GFX_FS_DESC_SLOTS] = { NULL };
   vx_buffer_h fs_res_bufs[VP_MAX_DESCS] = { NULL };   /* UBO/SSBO resources */
   uint8_t    *fs_desc_stage[GFX_FS_DESC_SLOTS] = { NULL }; /* per-set relocated blob */
   vx_buffer_h fs_heap_bufs[GFX_FS_DESC_SLOTS] = { NULL };  /* per-set bindless texture heap */
   void *fs_heap_stage[GFX_FS_DESC_SLOTS] = { NULL };     /* and its host staging */
   vx_buffer_h fs_pair_buf = NULL;                          /* separate texture/sampler pairs */
   void *fs_pair_stage = NULL;
   vx_buffer_h fs_partner_buf = NULL;                       /* texture partner tables */
   void *fs_partner_stage = NULL;
   /* The same set for the vertex and geometry stages (vp_stage_table_build). */
   struct vp_stage_bufs vs_bufs = {}, gs_bufs = {}, tcs_bufs = {}, tes_bufs = {};
   vx_buffer_h mrtbuf = NULL;                          /* gfx_sw_omcolor_t[] */

   /* Descriptors the shaders write. A store executes against the device copy of
    * the resource, so without a copy back into the host backing the write is
    * real on device and invisible to the application. Every stage can carry
    * one, hence room for each stage's descriptor sets, and for the transform
    * feedback buffers. */
   struct vp_writeback wb[3 * VP_MAX_DESCS + 4];
   uint32_t n_wb = 0;
   /* Every range a stage may store to, imported or not, and the four
    * transform-feedback ranges: copies built from those bytes go stale with
    * the draw. */
   struct vp_written wr[3 * VP_MAX_DESCS + 4];
   uint32_t n_wr = 0;

   /* Acceleration structures the shaders reach, brought across on first use and
    * released once the queue has drained. Both stages share the one context, so
    * a structure bound to both is copied once. */
   struct vp_as_ctx *asc = NULL;

   /* The draw's buffer-device-address translation table. */
   struct vp_bda bda = {};

   /* kernels resolved from the residency caches below (the modules persist
    * across draws — caller-owned VS/FS slots + the pool's front end). */
   vx_kernel_h k_vs = NULL, k_gs = NULL, k_gs_post = NULL, kbuf = NULL, k_setup = NULL,
               k_binning = NULL, k_tcs = NULL, k_tes = NULL, k_ts = NULL, k_ms = NULL;

   /* The host bytes of every write the draw enqueues. The queue reads a
    * write's source when the write runs, so the bytes are copied here, where
    * they outlive the queue's drain at done: on every path. */
   std::deque<std::vector<uint8_t>> staged;
   auto stage_write = [&](vx_buffer_h buf, uint64_t off, const void *src, uint64_t bytes) {
      const auto *b = static_cast<const uint8_t *>(src);
      staged.emplace_back(b, b + bytes);
      return vx_enqueue_write(q, buf, off, staged.back().data(), bytes, 0, NULL, NULL);
   };

   {
      vx_queue_info_t qi = { sizeof(qi), NULL, VX_QUEUE_PRIORITY_NORMAL, 0 };
      VP_CHECK(vx_queue_create(dev, &qi, &q), "vx_queue_create");

      /* Residency: load each code module onto the device ONCE and reuse it
       * across draws. The FS (0x80000000), VS (VP_STARTUP_VS=0x80400000) and the
       * embedded front end (0x80200000) co-reside in three distinct slots, so
       * one OP_DRAW sequences VS -> setup -> binning -> raster -> FS
       * with no host module swap. The VS/FS modules cache in caller-owned CSO
       * slots (*_module_io); the front end is shared by the device's contexts
       * (vp_frontend_get). compile-once,
       * upload-resident-once — no /tmp round-trip, no per-draw reload. */
      if (!vs_only && *fs_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, fs_vxbin, fs_vxbin_size, fs_module_io),
                  "vx_module_load_bytes(fs)");
         VP_CHECK(vx_module_get_kernel(*fs_module_io, "main", fs_kernel_io),
                  "vx_module_get_kernel(fs)");
      }
      kbuf = vs_only ? NULL : *fs_kernel_io;

      if (!ms && *vs_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, vs_vxbin, vs_vxbin_size, vs_module_io),
                  "vx_module_load_bytes(vs)");
         VP_CHECK(vx_module_get_kernel(*vs_module_io, "main", vs_kernel_io),
                  "vx_module_get_kernel(vs)");
      }
      k_vs = ms ? NULL : *vs_kernel_io;
      if (ms && *ms->ms_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, ms->ms_vxbin, ms->ms_vxbin_size, ms->ms_module_io),
                  "vx_module_load_bytes(mesh)");
         VP_CHECK(vx_module_get_kernel(*ms->ms_module_io, "mesh_k", ms->ms_kernel_io),
                  "vx_module_get_kernel(mesh)");
      }
      if (ti && *ms->ts_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, ms->ts_vxbin, ms->ts_vxbin_size, ms->ts_module_io),
                  "vx_module_load_bytes(task)");
         VP_CHECK(vx_module_get_kernel(*ms->ts_module_io, "task_k", ms->ts_kernel_io),
                  "vx_module_get_kernel(task)");
      }
      k_ms = ms ? *ms->ms_kernel_io : NULL;
      k_ts = ti ? *ms->ts_kernel_io : NULL;
      if (ms && !vp_pool_module(dev, pool))
         goto done;

      if (gs && *gs->module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, gs->vxbin, gs->vxbin_size, gs->module_io),
                  "vx_module_load_bytes(gs)");
         VP_CHECK(vx_module_get_kernel(*gs->module_io, "main", gs->kernel_io),
                  "vx_module_get_kernel(gs)");
         if (gs->info->dynamic)
            VP_CHECK(vx_module_get_kernel(*gs->module_io, "gs_post", gs->post_io),
                     "vx_module_get_kernel(gs_post)");
      }
      k_gs = gs ? *gs->kernel_io : NULL;
      k_gs_post = gs_dyn ? *gs->post_io : NULL;
      if (ts && *ts->tcs_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, ts->tcs_vxbin, ts->tcs_vxbin_size, ts->tcs_module_io),
                  "vx_module_load_bytes(tcs)");
         VP_CHECK(vx_module_get_kernel(*ts->tcs_module_io, "main", ts->tcs_kernel_io),
                  "vx_module_get_kernel(tcs)");
      }
      if (ts && *ts->tes_module_io == NULL) {
         VP_CHECK(vx_module_load_bytes(dev, ts->tes_vxbin, ts->tes_vxbin_size, ts->tes_module_io),
                  "vx_module_load_bytes(tes)");
         VP_CHECK(vx_module_get_kernel(*ts->tes_module_io, "main", ts->tes_kernel_io),
                  "vx_module_get_kernel(tes)");
         if (ts->tes_xfb_io)
            VP_CHECK(vx_module_get_kernel(*ts->tes_module_io, "tes_xfb", ts->tes_xfb_io),
                     "vx_module_get_kernel(tes_xfb)");
      }
      k_tcs = ts ? *ts->tcs_kernel_io : NULL;
      k_tes = ts ? *ts->tes_kernel_io : NULL;
      if (!vs_only || ia_restart || gs_dyn || ts) {
         if (!vp_pool_module(dev, pool))
            goto done;
         k_setup   = ia && !gs && !ts ? pool->k_setup_ia : pool->k_setup;
         k_binning = pool->k_binning;
      }

      uint64_t nt = 1, nw = 1, nc = 1;
      VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt), "vx_device_query(NUM_THREADS)");
      VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,   &nw), "vx_device_query(NUM_WARPS)");
      VP_CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES,   &nc), "vx_device_query(NUM_CORES)");

      /* VS launch geometry: one thread per vertex, rounded up to fill warps and
       * spread across cores (mirrors the former vp_launch_vs). The output is
       * padded for the trailing CTA's out-of-bounds threads; setup reads
       * only the first vertex_count records. */
      const uint32_t vstride  = layout->stride;
      /* The largest CTA, in threads, of the stages sized up to a whole core
       * (vertex, geometry, tessellation, mesh post-pass, stitch): the warps of
       * each kernel that a core's register file holds at its named register
       * count. A launch whose CTA does not fit is refused
       * (VX_ERR_OUT_OF_RESOURCES): a 256-row register file holds 8 warps of a
       * 96-register vertex kernel, not the core's 48. */
      uint32_t cta_max = (uint32_t)(nt * nw);
      {
         const vx_kernel_h ks[] = { k_vs, k_gs, k_gs_post, k_tcs, k_tes,
                                    ts && ts->tes_xfb_io ? *ts->tes_xfb_io : NULL,
                                    pool ? pool->k_mesh_post : NULL,
                                    pool ? pool->k_stitch : NULL };
         for (vx_kernel_h k : ks) {
            uint32_t bx = 0, by = 0, bz = 0;
            if (k && vx_kernel_get_max_block_size(k, &bx, &by, &bz) == VX_SUCCESS &&
                bx && by && bx * by < cta_max)
               cta_max = bx * by;
         }
      }
      uint32_t vs_block = (total_verts + (uint32_t)nt - 1u) / (uint32_t)nt
                        * (uint32_t)nt;
      if (vs_block > cta_max) vs_block = cta_max;
      if (vs_block == 0)      vs_block = (uint32_t)nt;
      /* A byte-count draw's vertex launch is sized on the device, in warp-wide
       * CTAs (a power of two, which the command processor rounds up to). */
      if (byte_count) {
         if (!util_is_power_of_two_nonzero((uint32_t)nt)) {
            mesa_loge("vortexpipe: raster: a byte-count draw needs a power-of-two warp");
            goto done;
         }
         vs_block = (uint32_t)nt;
      }
      const uint32_t vs_grid    = (total_verts + vs_block - 1u) / vs_block;
      const uint32_t vs_threads = vs_grid * vs_block;
      const uint32_t vsout_bytes = vs_threads * vstride;
      /* A byte-count draw's counts (pipe_bytecount_rec_t) follow the records. */
      const uint32_t bc_off = (vsout_bytes + 15u) & ~15u;
      const uint32_t vsbuf_bytes = byte_count ? bc_off + (uint32_t)sizeof(pipe_bytecount_rec_t)
                                              : vsout_bytes;
      VP_CHECK(vx_buffer_create(dev, vsbuf_bytes ? vsbuf_bytes : 1, VX_MEM_READ_WRITE, &vsbuf),
               "vx_buffer_create(vsout)");
      uint64_t vs_out_dev = 0;
      VP_CHECK(vx_buffer_address(vsbuf, &vs_out_dev), "vx_buffer_address(vsout)");
      const uint64_t bc_dev = byte_count ? vs_out_dev + bc_off : 0u;
      /* Zero counts stand for a draw a device predicate skipped. */
      if (byte_count) {
         const pipe_bytecount_rec_t zero = {};
         VP_CHECK(stage_write(vsbuf, bc_off, &zero, sizeof zero), "vx_enqueue_write(byte count)");
      }

      /* device-filling launch geometry: T = per-CTA threads, G = grid. */
      uint32_t one = 1, gdim[1] = { 1 }, bdim[1] = { 1 };
      VP_CHECK(vx_device_max_occupancy_grid(dev, 1, &one, gdim, bdim),
               "vx_device_max_occupancy_grid");
      /* The scan stages (SCAN, BSCAN, BBASE) fold their per-thread partial sums
       * on one thread, so the CTA size is serial latency paid on every draw. A
       * per-draw primitive count gains nothing from more lanes than this, while
       * a core sized for 1024-invocation workgroups would multiply that
       * latency by eight. */
      const uint32_t T = bdim[0] < VP_FE_MAX_CTA ? bdim[0] : VP_FE_MAX_CTA;
      const uint32_t G = gdim[0];

      const uint64_t ia_dev = ia ? vp_ia_bind(screen, dev, q, pool, ia, inst_count,
                                              first_instance, G, T, &ia_user_buf, &ia_rec,
                                              ia_args, ia_li, &ia_nli)
                                 : 0u;
      if (ia && !ia_dev)
         goto done;

      /* Lay out (or reuse) the persistent front-end working set, then build
       * the shared pipe_arg_t from the pool's cached device addresses plus
       * this draw's counts. */
      if (!vs_only && !vp_pool_ensure(dev, pool, pass_tris, num_bins, keys_cap, T)) {
         mesa_loge("vortexpipe: raster: front-end pool sizing failed");
         goto done;
      }
      pipe_arg_t arg = pool->addr;               /* device addresses */
      arg.slot_prim_addr = arg.slot_bbox_addr = 0;
      arg.stage      = 0;
      arg.width      = width;
      arg.height     = height;
      arg.bin_stripe = (num_bins + G - 1) / G;   /* bins per CTA (HIST/SCATTER) */
      arg.bin_cols   = bin_cols;
      arg.num_bins   = num_bins;
      arg.cull_mode  = rs->cull_mode;
      arg.front_face = rs->front_face;
      /* Vulkan clip z spans [0,w] unless VK_EXT_depth_clip_control asks for
       * [-w,w]; the near plane and the depth map both follow it. */
      arg.vp_halfz    = rs->halfz ? 1u : 0u;
      /* The viewport array setup selects from per primitive: every slot's
       * transform and the rectangle its primitives are confined to. */
      setup_vp_slot_t vptab[SETUP_MAX_VIEWPORTS] = {};
      const uint32_t vp_count = MAX2(MIN2(vps->count, (uint32_t)SETUP_MAX_VIEWPORTS), 1u);
      for (uint32_t i = 0; i < vp_count; i++) {
         const struct vp_viewport *v = &vps->vp[i];
         setup_viewport_t &sv = vptab[i].vp;
         sv.sx = v->sx; sv.tx = v->tx;
         sv.sy = v->sy; sv.ty = v->ty;
         sv.minz = v->min_z; sv.maxz = v->max_z;
         sv.halfz = arg.vp_halfz;
         vp_raster_slot_rect(width, height, v, &vptab[i].scissor_x, &vptab[i].scissor_y);
      }
      if (!vs_only) {
         if (!pool->vptab_buf) {
            VP_CHECK(vx_buffer_create(dev, sizeof(vptab), VX_MEM_READ, &pool->vptab_buf),
                     "vx_buffer_create(viewports)");
            VP_CHECK(vx_buffer_address(pool->vptab_buf, &pool->vptab_dev),
                     "vx_buffer_address(viewports)");
         }
         VP_CHECK(stage_write(pool->vptab_buf, 0, vptab, vp_count * sizeof(setup_vp_slot_t)),
                  "vx_enqueue_write(viewports)");
      }
      arg.vp_table_addr = pool->vptab_dev;
      arg.vp_count  = vp_count;
      arg.vpi_off   = vp_count > 1 && rl->vpi_off > 0 ? (uint32_t)rl->vpi_off : 0u;
      arg.layer_off = rl->layer_off > 0 ? (uint32_t)rl->layer_off : 0u;
      arg.layer_max = vps->layer_max;
      arg.depth_bias  = rs->depth_bias;
      arg.near_clip_off = rs->near_clip_off ? 1u : 0u;
      arg.cull_dist   = rl->cull_count
                      ? SETUP_CULL_DIST_PACK(rl->cull_off, rl->cull_count) : 0u;
      arg.prim_type    = rs->prim_type;
      arg.line_mode    = rs->line_mode;
      arg.poly_front   = rs->poly_front;
      arg.poly_back    = rs->poly_back;
      arg.provoke_last = rs->provoke == 2u;
      arg.psize_off    = rl->psize_off > 0 ? (uint32_t)rl->psize_off : 0u;
      arg.line_width   = rs->line_width;
      arg.point_size   = rs->point_size;
      arg.point_size_max = rs->point_size_max;
      arg.stipple_strip = rs->stipple_strip ? 1u : 0u;
      /* Setup reads the geometry stage's or the tessellator's list when there
       * is one; the input assembly is the vertex stage's. */
      arg.ia_addr      = gs || ts ? 0u : ia_dev;
      arg.inst_prims   = inst_count > 1 && !gs && !ts ? inst_prims : 0u;
      arg.inst_verts   = inst_count > 1 && !gs && !ts ? verts_per_instance : 0u;

      /* The geometry stage's records and primitive list, which the batch
       * produces ahead of setup. */
      uint64_t gs_out_dev = 0, list_dev = 0, scan_dev = 0;
      struct vp_gs_scan_layout gsl = {};
      const uint32_t batch = MIN2(gs_batch, gs_threads);
      if (gs) {
         const uint64_t rec_bytes = (uint64_t)batch * gi->nregions * gi->max_vertices *
                                    rl->stride;
         VP_CHECK(vx_buffer_create(dev, rec_bytes ? rec_bytes : 1, VX_MEM_READ_WRITE, &gsbuf),
                  "vx_buffer_create(gs records)");
         VP_CHECK(vx_buffer_address(gsbuf, &gs_out_dev), "vx_buffer_address(gs records)");
         const uint64_t list_bytes = (uint64_t)batch * gs_per * sizeof(pipe_list_entry_t);
         VP_CHECK(vx_buffer_create(dev, list_bytes ? list_bytes : 1, VX_MEM_READ_WRITE, &plbuf),
                  "vx_buffer_create(gs list)");
         VP_CHECK(vx_buffer_address(plbuf, &list_dev), "vx_buffer_address(gs list)");
         /* Counts not known until the shader has run are ordered on the device:
          * staged lists, per-thread counts, their scan and the dense list. */
         if (gs_dyn) {
            gsl = vp_gs_scan_layout_make(gi, batch, G, T);
            VP_CHECK(vx_buffer_create(dev, gsl.bytes, VX_MEM_READ_WRITE, &scanbuf),
                     "vx_buffer_create(gs scan)");
            VP_CHECK(vx_buffer_address(scanbuf, &scan_dev), "vx_buffer_address(gs scan)");
         }
      }

      /* The mesh stages' window and task chunk, and the counts of each chunk
       * of the draw: the draw's grid, its tasks, and its mesh workgroups when
       * the host knows them. */
      uint64_t lmem_cap = 0;
      /* A chunk's tasks fit its memory, and the mesh workgroups they may launch
       * fit the uint32 counts the chunk's scan and windows use. */
      const uint64_t fan_max = ti && ti->fanout_fixed ? MAX2(fanout, (uint64_t)1)
                                                      : (uint64_t)GFX_MESH_MAX_WORKGROUPS;
      const uint32_t tc_cap = ti ? (uint32_t)MAX2(MIN2(VP_TASK_CHUNK_BYTES / vp_task_bytes(ti),
                                                       (uint64_t)UINT32_MAX / fan_max),
                                                  (uint64_t)1) : 0u;
      const uint64_t tasks = ti ? (uint64_t)ms->grid[0] * ms->grid[1] * ms->grid[2] : 0u;
      const uint32_t chunks = ti ? (uint32_t)((tasks + tc_cap - 1u) / tc_cap) : 1u;
      std::vector<gfx_mesh_meta_t> ms_meta;
      if (ms) {
         VP_CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem_cap),
                  "vx_device_query(LOCAL_MEM_SIZE)");
         msl = vp_mesh_layout_make(mi, ti, ms_wgs, (uint32_t)MIN2(tasks, (uint64_t)tc_cap), chunks,
                                   ms_ind,
                                   G, T);
         /* The mesh working set is the pool's, grown to the largest draw. */
         if (pool->ms_bytes < msl.bytes) {
            if (pool->ms_buf)
               vx_buffer_release(pool->ms_buf);
            pool->ms_buf = NULL;
            pool->ms_bytes = 0;
            VP_CHECK(vx_buffer_create(dev, msl.bytes, VX_MEM_READ_WRITE, &pool->ms_buf),
                     "vx_buffer_create(mesh)");
            VP_CHECK(vx_buffer_address(pool->ms_buf, &pool->ms_dev), "vx_buffer_address(mesh)");
            pool->ms_bytes = msl.bytes;
         }
         msbuf = pool->ms_buf;
         ms_dev = pool->ms_dev;
         ms_meta.resize(chunks);
         for (uint32_t c = 0; c < chunks; c++) {
            gfx_mesh_meta_t &m = ms_meta[c];
            m = gfx_mesh_meta_t{};
            for (uint32_t k = 0; k < 3; k++)
               m.grid[k] = ms->grid[k];
            m.tasks = ti ? (uint32_t)MIN2((uint64_t)tc_cap, tasks - (uint64_t)c * tc_cap) : 0u;
            m.meshes = !ti ? (uint32_t)ms_known : (uint32_t)(fanout * m.tasks);
         }
         VP_CHECK(stage_write(msbuf, msl.meta, ms_meta.data(), chunks * sizeof(gfx_mesh_meta_t)),
                  "vx_enqueue_write(mesh counts)");
         /* A predicate that skips the draw leaves no overflow behind. */
         if (ms_ind && ms->overflow_first) {
            static const uint32_t no_overflow = 0;
            VP_CHECK(stage_write(msbuf, msl.overflow, &no_overflow, sizeof no_overflow),
                     "vx_enqueue_write(mesh overflow)");
         }
      }

      /* Setup reads positions straight from the resident records of the last
       * stage before rasterization; the fragment stage interpolates its inputs
       * out of the same records. */
      arg.vsrec_addr = ms ? ms_dev + msl.vrec : gs ? gs_out_dev : vs_out_dev;
      arg.vstride    = rl->stride;
      /* The list setup reads: the geometry kernel's own with static counts,
       * the dense one gs_post fills otherwise, or the mesh workgroups'. */
      arg.prim_index_addr = ms ? ms_dev + (ms_stat ? msl.prims : msl.list)
                          : !gs ? 0u : gs_dyn ? scan_dev + gsl.dense : list_dev;
      arg.list_aux = ms && mi->prim_stride ? PIPE_LIST_AUX_PRIMREC
                   : gs && rl->primid_off >= 0 ? PIPE_LIST_AUX_PRIMID : PIPE_LIST_AUX_NONE;
      /* Tessellated primitives carry their patch's gl_PrimitiveID. */
      if (ts)
         arg.list_aux = PIPE_LIST_AUX_PRIMID;
      const uint64_t prim_rec = ms && mi->prim_stride ? ms_dev + msl.prec : 0u;
      arg.view_by_id = arg.list_aux == PIPE_LIST_AUX_PRIMREC;
      arg.view_rec_addr = !arg.vpi_off && !arg.layer_off ? 0u
                        : arg.view_by_id ? prim_rec : arg.vsrec_addr;
      arg.view_rec_stride = arg.view_by_id ? mi->prim_stride : arg.vstride;
      arg.adjacency = !gs && !ms && rs->adjacency;

      /* Colour + depth are render-pass-resident (color_dev / depth_dev) and the
       * texture is residency-cached (tex_dev) — all owned + uploaded once by the
       * caller. The OM/TEX units reach them through their DCRs; there is no
       * per-draw colour upload/readback, depth clear, or texture upload here.
       * Only the per-draw VS output + vertex inputs are staged below. */
      uint64_t prim_dev = arg.prim_addr;
      uint64_t tile_dev = arg.tilebuf_addr;

      /* the FS kernel needs the primitive buffer (arg[0]); SW units add the
       * texstate/omstate descriptors (arg[1]/[2]); SW raster adds the tile-walk
       * counts (arg[3..8]); and the resident FS descriptor table
       * (arg[GFX_FS_ARG_DESC]). The HW path reaches colour/depth via the OM DCRs. */
      uint64_t argblk[GFX_FS_ARG_COUNT] = { 0 };
      argblk[0] = prim_dev;
      argblk[GFX_FS_ARG_VARY]    = arg.vary_addr;
      argblk[GFX_FS_ARG_VSREC]   = arg.vsrec_addr;
      argblk[GFX_FS_ARG_VSTRIDE] = rl->stride;
      argblk[GFX_FS_ARG_PRIMREC]    = prim_rec;
      argblk[GFX_FS_ARG_PRIMSTRIDE] = ms ? mi->prim_stride : 0u;
      argblk[GFX_FS_ARG_VIEW] = view_index;
      argblk[GFX_FS_ARG_ZKILL]   = GFX_FS_ZPAIR(rs->z.zkill_lo, rs->z.zkill_hi);
      argblk[GFX_FS_ARG_ZCLAMP]  = GFX_FS_ZPAIR(rs->z.zclamp_lo, rs->z.zclamp_hi);
      {
         uint32_t lo, hi;
         memcpy(&lo, &rs->z.zclampf_lo, 4);
         memcpy(&hi, &rs->z.zclampf_hi, 4);
         argblk[GFX_FS_ARG_ZCLAMPF] = GFX_FS_ZPAIR(lo, hi);
      }
      if (rs->zslots && !vs_only) {
         static_assert(sizeof(struct vp_zbounds) == 24, "GFX_FS_ARG_ZTABLE entry");
         if (!pool->ztab_buf) {
            VP_CHECK(vx_buffer_create(dev, sizeof(rs->zslot), VX_MEM_READ, &pool->ztab_buf),
                     "vx_buffer_create(depth bounds)");
            VP_CHECK(vx_buffer_address(pool->ztab_buf, &pool->ztab_dev),
                     "vx_buffer_address(depth bounds)");
         }
         VP_CHECK(stage_write(pool->ztab_buf, 0, rs->zslot, rs->zslots * sizeof(struct vp_zbounds)),
                  "vx_enqueue_write(depth bounds)");
         argblk[GFX_FS_ARG_ZTABLE] = pool->ztab_dev;
      }
      argblk[GFX_FS_ARG_CLIP]    = rl->clip_present
                                 ? GFX_FS_CLIP_PACK(rl->clip_off, rl->clip_count) : 0u;
      argblk[GFX_FS_ARG_PROVOKE] = rs->provoke;
      argblk[GFX_FS_ARG_RAST] = rs->rast;
      argblk[GFX_FS_ARG_SMASK] = rs->sample_mask;
      argblk[GFX_FS_ARG_QUERY] = rs->query_block;

      /* OM aperture geometry: pad the render target to a power of two on each axis
       * so a fragment export's address is a shift, not a multiply. record_shift 3 =
       * an 8-byte {colour, depth} record; a draw whose colour is masked off
       * (a depth prepass, a shadow map, no fragment shader) exports a one-word
       * depth record instead, half the aperture traffic. vp_log2u rounds up. */
      /* A layered draw's layers stack below each other on the merger. */
      const uint32_t ap_xbits = vp_log2u(width);
      const uint32_t ap_ybits = vp_log2u(om->layers > 1
                                         ? (om->layers - 1u) * om->layer_rows + height
                                         : height);
      const bool     depth_only = !sw_om && !mrt_active && (om->colormask & 0xfu) == 0u;
      const uint32_t ap_shift = depth_only ? 2u : 3u;
      if (depth_only)
         vp_dbg("vortexpipe: OM takes depth-only records (colour masked off)");
      argblk[GFX_FS_ARG_APERTURE] =
         GFX_FS_APERTURE_PACK(ap_xbits, ap_ybits, ap_shift);
      argblk[GFX_FS_ARG_LAYER_ROWS] = om->layer_rows;

      /* Buffer device addresses: one translation table for the draw, shared by
       * both stages so a store from one is what the other reads. Resolved
       * before any descriptor (vp_bda_begin). */
      if (!vp_bda_begin(screen, dev, q,
                        (fs_consts && fs_consts->uses_addr_table) ||
                        (vs_consts && vs_consts->uses_addr_table) ||
                        (gs && gs->consts && gs->consts->uses_addr_table) ||
                        (ts && ts->tcs_consts && ts->tcs_consts->uses_addr_table) ||
                        (ts && ts->tes_consts && ts->tes_consts->uses_addr_table) ||
                        (ms && ms->ms_consts && ms->ms_consts->uses_addr_table) ||
                        (ms && ms->ts_consts && ms->ts_consts->uses_addr_table), &bda))
         goto done;

      /* Build the resident FS descriptor table — one device buffer per bound
       * fragment constant buffer (push constants, UBOs, and the descriptor set
       * blob), then the i64[VP_DESC_TABLE_SLOTS] table of their device base
       * addresses and the per-draw tables after them. The fragment kernel
       * reads it via load_ubo/load_push_constant (table[i]+off, direct) and
       * load_ssbo (deref the blob at table[1]). The table is always supplied
       * (zero-filled when descriptor-free) so the FS's table reads never
       * dereference a null arg pointer. */
      /* Each descriptor set N's blob is the fragment constant buffer at index N+1
       * (lavapipe binds descriptor set N at index N+1). A UBO/SSBO descriptor's
       * lp_jit_buffer places the data pointer at +0 and the byte size at +8 —
       * pinned by the static_assert above so a llvmpipe layout change fails the
       * build instead of silently corrupting every UBO/SSBO base. */
      const uint32_t VP_JIT_BUF_PTR = 0u, VP_JIT_BUF_SIZE = 8u;
      /* A storage image's lp_jit_image shares the slot, its base pointer at +0
       * (aliasing lp_jit_buffer.ptr); vp_desc_image_bytes sizes it. */
      const uint32_t VP_JIT_IMG_BASE = 0u;
      uint64_t fs_desc_table[VP_DESC_TABLE_SLOTS] = { 0 };
      fs_desc_table[VP_DESC_SLOT_BDA] = fs_consts && fs_consts->uses_addr_table ? bda.dev_addr : 0;
      if (fs_consts && !vp_tex_partners_upload(dev, q, &fs_consts->partners, &fs_partner_buf,
                                               &fs_partner_stage,
                                               &fs_desc_table[VP_DESC_SLOT_PARTNER]))
         goto done;
      if (fs_consts && !vp_tex_pairs_upload(dev, q, fs_consts->pairs, fs_consts->num_pairs,
                                            &fs_pair_buf, &fs_pair_stage,
                                            &fs_desc_table[VP_DESC_SLOT_TEXPAIR]))
         goto done;
      for (uint32_t i = 0; fs_consts && i < GFX_FS_DESC_SLOTS; i++) {
         if (!fs_consts->data[i] || !fs_consts->size[i])
            continue;
         const void *upload = fs_consts->data[i];
         /* Relocate EVERY set's descriptor blob, not just set 0. For each
          * buffer descriptor whose cbuf_index selects THIS blob, upload the
          * resource to device memory + rewrite its lp_jit_buffer.ptr host->device
          * so the FS's load_ubo/load_ssbo dereference resolves on device. Done on
          * a per-set private copy (fs_desc_stage[i]) that outlives vx_queue_finish.
          * Every descriptor kind a fragment shader can reach is relocated here;
          * one left behind keeps the host pointer llvmpipe put in it. */
         bool has_desc = false;
         for (uint32_t d = 0; d < fs_consts->num_descs && d < VP_MAX_DESCS; d++)
            if ((fs_consts->descs[d].kind == VP_DESC_BUFFER ||
                 fs_consts->descs[d].kind == VP_DESC_IMAGE ||
                 fs_consts->descs[d].kind == VP_DESC_AS) &&
                fs_consts->descs[d].cbuf_index == i) { has_desc = true; break; }
         if (has_desc) {
            fs_desc_stage[i] = (uint8_t *)malloc(fs_consts->size[i]);
            if (!fs_desc_stage[i]) { mesa_loge("vortexpipe: raster: fs desc OOM"); goto done; }
            memcpy(fs_desc_stage[i], fs_consts->data[i], fs_consts->size[i]);
            for (uint32_t d = 0; d < fs_consts->num_descs && d < VP_MAX_DESCS; d++) {
               if (fs_consts->descs[d].cbuf_index != i)
                  continue;
               if (fs_consts->descs[d].kind == VP_DESC_AS) {
                  /* Acceleration structure: lp_descriptor.accel_struct holds the
                   * host root at +0. Its links to the structures beneath it are
                   * absolute addresses, so each is brought across and the link
                   * rewritten -- a byte copy would leave the device a tree whose
                   * branches still point into host memory. */
                  const uint32_t aoff = fs_consts->descs[d].offset;
                  if (aoff + 8u > fs_consts->size[i]) {
                     continue;
                  }
                  uint8_t *slot = fs_desc_stage[i] + aoff;
                  uint64_t tlas_host = 0;
                  memcpy(&tlas_host, slot, sizeof tlas_host);
                  if (!tlas_host) {
                     continue;
                  }
                  if (!asc) {
                     asc = vp_as_begin(screen, dev, q, vp_screen_has_rtu(screen));
                     if (!asc) {
                        mesa_loge("vortexpipe: raster: no acceleration-structure context");
                        goto done;
                     }
                  }
                  const uint64_t tlas_dev = vp_as_relocate(asc, tlas_host);
                  if (!vp_as_ok(asc)) {
                     mesa_loge("vortexpipe: raster: FS acceleration-structure copy failed");
                     goto done;
                  }
                  memcpy(slot, &tlas_dev, sizeof tlas_dev);
                  continue;
               }
               if (fs_consts->descs[d].kind == VP_DESC_IMAGE) {
                  /* Storage image: the same treatment as a buffer, over the
                   * image's own layout. Its extent is height x row stride from
                   * the base offset, the fields llvmpipe filled in. */
                  const uint32_t ioff = fs_consts->descs[d].offset;
                  if (ioff + sizeof(struct lp_descriptor) > fs_consts->size[i]) {
                     continue;
                  }
                  uint8_t *slot = fs_desc_stage[i] + ioff;
                  uint64_t img_host = 0;
                  memcpy(&img_host, slot + VP_JIT_IMG_BASE, sizeof img_host);
                  uint32_t isize = vp_screen_image_bytes(screen, slot);
                  if (img_host && !isize) {
                     vp_desc_image_null(slot);
                  }
                  if (!img_host || !isize) {
                     continue;
                  }
                  if (!vp_screen_image_sparse(screen, q, slot, &isize)) {
                     mesa_loge("vortexpipe: raster: FS sparse image residency not on the device");
                     goto done;
                  }
                  vp_desc_image_stamp_format(slot);
                  uint32_t ires_off = 0;
                  uint64_t idev = vp_screen_resident_addr(screen,
                                                          (const void *)(uintptr_t)img_host,
                                                          isize, &fs_res_bufs[d],
                                                          &ires_off);
                  if (!idev) {
                     mesa_loge("vortexpipe: raster: no device memory for FS image");
                     goto done;
                  }
                  /* Uploaded even when only written: a shader may store to part
                   * of an image and leave the rest, and the untouched part has
                   * to come back as it went in. */
                  if (!vp_screen_resident_upload(screen, q,
                                                 (const void *)(uintptr_t)img_host, isize))
                     goto done;
                  memcpy(slot + VP_JIT_IMG_BASE, &idev, sizeof idev);
                  if (fs_consts->descs[d].writable && n_wr < ARRAY_SIZE(wr)) {
                     wr[n_wr].host = img_host;
                     wr[n_wr].size = isize;
                     n_wr++;
                  }
                  if (fs_consts->descs[d].writable && n_wb < ARRAY_SIZE(wb) &&
                      !vp_screen_resident_shared(screen, (const void *)(uintptr_t)img_host, isize)) {
                     wb[n_wb].buf  = fs_res_bufs[d];
                     wb[n_wb].host = img_host;
                     wb[n_wb].off  = ires_off;
                     wb[n_wb].size = isize;
                     n_wb++;
                  }
                  continue;
               }
               if (fs_consts->descs[d].kind != VP_DESC_BUFFER) {
                  continue;
               }
               uint32_t off = fs_consts->descs[d].offset;
               if (off + VP_JIT_BUF_SIZE + 4u > fs_consts->size[i])
                  continue;
               uint64_t host_ptr = 0; uint32_t num_elems = 0;
               memcpy(&host_ptr,  fs_desc_stage[i] + off + VP_JIT_BUF_PTR,  sizeof host_ptr);
               memcpy(&num_elems, fs_desc_stage[i] + off + VP_JIT_BUF_SIZE, sizeof num_elems);
               /* byte size = num_elements × its unit (UBO: dwords, SSBO: bytes). */
               uint32_t rsz = num_elems * (fs_consts->descs[d].elem_bytes
                                           ? fs_consts->descs[d].elem_bytes : 1u);
               if (!host_ptr || !rsz)
                  continue;
               /* Resident: this is a host resource addressed by pointer, the
                * same shape as the compute descriptor path, and the draw only
                * uploads it -- nothing is read back, so reusing the device
                * buffer across draws costs nothing and saves an allocation per
                * draw. The handle is borrowed from the screen and must not be
                * released with the draw. */
               uint32_t res_off = 0;
               uint64_t res_dev = vp_screen_resident_addr(screen,
                                                          (const void *)(uintptr_t)host_ptr,
                                                          rsz, &fs_res_bufs[d], &res_off);
               if (!res_dev) {
                  mesa_loge("vortexpipe: raster: no device memory for FS resource");
                  goto done;
               }
               if (!vp_screen_resident_upload(screen, q, (const void *)(uintptr_t)host_ptr, rsz))
                  goto done;
               memcpy(fs_desc_stage[i] + off + VP_JIT_BUF_PTR, &res_dev, sizeof res_dev);
               if (fs_consts->descs[d].writable && n_wr < ARRAY_SIZE(wr)) {
                  wr[n_wr].host = host_ptr;
                  wr[n_wr].size = rsz;
                  n_wr++;
               }
               if (fs_consts->descs[d].writable && n_wb < ARRAY_SIZE(wb) &&
                   !vp_screen_resident_shared(screen, (const void *)(uintptr_t)host_ptr, rsz)) {
                  wb[n_wb].buf  = fs_res_bufs[d];
                  wb[n_wb].host = host_ptr;
                  wb[n_wb].off  = res_off;
                  wb[n_wb].size = rsz;
                  n_wb++;
               }
            }
            upload = fs_desc_stage[i];
         }
         VP_CHECK(vx_buffer_create(dev, fs_consts->size[i], VX_MEM_READ, &fs_cbuf_bufs[i]),
                  "vx_buffer_create(fs_cbuf)");
         uint64_t cb_dev = 0;
         VP_CHECK(vx_buffer_address(fs_cbuf_bufs[i], &cb_dev),
                  "vx_buffer_address(fs_cbuf)");
         VP_CHECK(stage_write(fs_cbuf_bufs[i], 0, upload, fs_consts->size[i]),
                  "vx_enqueue_write(fs_cbuf)");
         if (!vp_desc_sideband_upload(dev, q, &fs_consts->heap[i], fs_consts->size[i],
                                      &fs_heap_bufs[i], &fs_heap_stage[i],
                                      &fs_desc_table[VP_DESC_SLOT_SIDEBAND + i]))
            goto done;
         fs_desc_table[i] = cb_dev;
      }
      if (!vs_only) {
         VP_CHECK(vx_buffer_create(dev, sizeof(fs_desc_table), VX_MEM_READ, &fs_desc_buf),
                  "vx_buffer_create(fs_desc)");
         uint64_t fs_desc_dev = 0;
         VP_CHECK(vx_buffer_address(fs_desc_buf, &fs_desc_dev),
                  "vx_buffer_address(fs_desc)");
         VP_CHECK(stage_write(fs_desc_buf, 0, fs_desc_table, sizeof(fs_desc_table)),
                  "vx_enqueue_write(fs_desc)");
         argblk[GFX_FS_ARG_DESC] = fs_desc_dev;
      }

      /* The resident texture descriptors, one per TEX stage in stage order: the
       * FS reaches stage s at arg[1] + s * sizeof(gfx_sw_texstate_t). Built
       * whenever a texture is bound, not only for sw_tex: every FS resolves its
       * level and tap from the dims, LOD clamps and filter word they hold (the
       * TEX DCRs are host-write-only), and its software arm samples from them. */
      gfx_sw_texstate_t texstate[VX_TEX_STAGE_COUNT]{};
      if (num_tex) {
         /* A zeroed texel past the entries, 64-byte aligned for the TEX unit's
          * base, is what a null view's stage reads, on either sampler. */
         const uint64_t zero_off = (sizeof(texstate) + 63u) & ~(uint64_t)63u;
         if (!pool->texstate_buf) {
            static const uint8_t zero_texel[64] = {};
            VP_CHECK(vx_buffer_create(dev, zero_off + sizeof(zero_texel), VX_MEM_READ,
                                      &pool->texstate_buf), "vx_buffer_create(texstate)");
            VP_CHECK(vx_buffer_address(pool->texstate_buf, &pool->texstate_dev),
                     "vx_buffer_address(texstate)");
            VP_CHECK(stage_write(pool->texstate_buf, zero_off, zero_texel, sizeof(zero_texel)),
                     "vx_enqueue_write(zero texel)");
         }
         for (uint32_t s = 0; s < num_tex; ++s) {
            if (tex[s].null_view)
               tex_base[s] = pool->texstate_dev + zero_off;
            vp_texstate_fill(&texstate[s], tex_dev[s], &tex[s]);
         }
         VP_CHECK(stage_write(pool->texstate_buf, 0, texstate, num_tex * sizeof(gfx_sw_texstate_t)),
                  "vx_enqueue_write(texstate)");
         argblk[1] = pool->texstate_dev;
      }

      /* SW output-merger: build the resident om descriptor from the same OM
       * state the FF path programs into the OM DCRs (depth/blend/colormask +
       * the resident colour/depth buffers), with the enable flags derived as
       * gfx_sw::resolve_om_state does. The FS (compiled with sw_om) merges each
       * fragment via gfx_om_fragment_sw over the LSU using arg[2]. */
      gfx_sw_omstate_t omstate{}, early_ds{};
      if (sw_om) {
         vp_omstate_fill(&omstate, om, color_dev, depth_dev);
         if (!pool->omstate_buf) {
            VP_CHECK(vx_buffer_create(dev, sizeof(gfx_sw_omstate_t), VX_MEM_READ,
                                      &pool->omstate_buf), "vx_buffer_create(omstate)");
            VP_CHECK(vx_buffer_address(pool->omstate_buf, &pool->omstate_dev),
                     "vx_buffer_address(omstate)");
         }
         VP_CHECK(stage_write(pool->omstate_buf, 0, &omstate, sizeof(omstate)),
                  "vx_enqueue_write(omstate)");
         argblk[2] = pool->omstate_dev;
      }
      if (om_ds) {
         vp_omstate_fill(&early_ds, om_ds, color_dev, depth_dev);
         if (!pool->early_ds_buf) {
            VP_CHECK(vx_buffer_create(dev, sizeof(gfx_sw_omstate_t), VX_MEM_READ,
                                      &pool->early_ds_buf), "vx_buffer_create(early_ds)");
            VP_CHECK(vx_buffer_address(pool->early_ds_buf, &pool->early_ds_dev),
                     "vx_buffer_address(early_ds)");
         }
         VP_CHECK(stage_write(pool->early_ds_buf, 0, &early_ds, sizeof(early_ds)),
                  "vx_enqueue_write(early_ds)");
         argblk[GFX_FS_ARG_EARLY_DS] = pool->early_ds_dev;
      }

      /* Build the resident per-attachment colour descriptor array the FS
       * reads (arg[GFX_FS_ARG_MRT]) when it targets >1 colour attachment. The
       * shared depth/stencil state stays in the omstate above; each attachment
       * carries its own base/pitch/blend/write-mask. The enable flags + expanded
       * mask are derived exactly as gfx_sw::resolve_om_color does. */
      gfx_sw_omcolor_t rt[GFX_OM_MAX_RT] = {};
      if (mrt_active) {
         uint32_t nrt = mrt->num_color;
         if (nrt > GFX_OM_MAX_RT) nrt = GFX_OM_MAX_RT;
         for (uint32_t k = 0; k < nrt; ++k) {
            rt[k].cbuf_base      = mrt->color_dev[k];
            rt[k].cbuf_pitch     = mrt->pitch[k];
            rt[k].cbuf_sample_stride = mrt->sample_stride[k];
            rt[k].cbuf_layer_stride = mrt->layer_stride[k];
            rt[k].cbuf_tiles     = mrt->tiles[k];
            rt[k].cbuf_tiles_w   = mrt->tiles_w[k];
            rt[k].blend_mode_rgb = mrt->blend_mode[k] & 0xffff;
            rt[k].blend_mode_a   = mrt->blend_mode[k] >> 16;
            rt[k].blend_src_rgb  =  mrt->blend_func[k]        & 0xff;
            rt[k].blend_src_a    = (mrt->blend_func[k] >> 8)  & 0xff;
            rt[k].blend_dst_rgb  = (mrt->blend_func[k] >> 16) & 0xff;
            rt[k].blend_dst_a    = (mrt->blend_func[k] >> 24) & 0xff;
            /* The logic op is pipeline-wide in Vulkan, so every attachment
             * carries the value the scalar path uses. Storage and the blend
             * constant are the attachment's own -- the constant because its
             * channel order follows the target it is blended into. */
            rt[k].logic_op       = om->logic_op;
            rt[k].blend_const    = mrt->blend_const[k];
            memcpy(rt[k].blend_constf, om->blend_constf, sizeof rt[k].blend_constf);
            rt[k].color_format   = mrt->color_format[k];
            rt[k].cbuf_writemask4 = mrt->colormask[k];
            rt[k].blend_enabled  = !((rt[k].blend_mode_rgb == (uint32_t)VX_OM_BLEND_MODE_ADD)
                                  && (rt[k].blend_mode_a   == (uint32_t)VX_OM_BLEND_MODE_ADD)
                                  && (rt[k].blend_src_rgb  == (uint32_t)VX_OM_BLEND_FUNC_ONE)
                                  && (rt[k].blend_src_a    == (uint32_t)VX_OM_BLEND_FUNC_ONE)
                                  && (rt[k].blend_dst_rgb  == (uint32_t)VX_OM_BLEND_FUNC_ZERO)
                                  && (rt[k].blend_dst_a    == (uint32_t)VX_OM_BLEND_FUNC_ZERO));
            uint32_t m4 = mrt->colormask[k] & 0xf;
            rt[k].cbuf_writemask = (((m4 >> 0) & 1) * 0x000000ffu) | (((m4 >> 1) & 1) * 0x0000ff00u)
                                 | (((m4 >> 2) & 1) * 0x00ff0000u) | (((m4 >> 3) & 1) * 0xff000000u);
            rt[k].color_read  = (m4 != 0xf);
            rt[k].color_write = (m4 != 0x0);
         }
         VP_CHECK(vx_buffer_create(dev, sizeof(gfx_sw_omcolor_t) * nrt, VX_MEM_READ, &mrtbuf),
                  "vx_buffer_create(mrt)");
         uint64_t mrt_dev = 0;
         VP_CHECK(vx_buffer_address(mrtbuf, &mrt_dev), "vx_buffer_address(mrt)");
         VP_CHECK(stage_write(mrtbuf, 0, rt, sizeof(gfx_sw_omcolor_t) * nrt),
                  "vx_enqueue_write(mrt)");
         argblk[GFX_FS_ARG_MRT] = mrt_dev;
      }

      /* VS vertex-input upload + attribute table (VS arg slot 1; slot 0 = VS
       * output). The table is indexed by VS input driver_location. */
      uint32_t vs_attr_table[VP_ATTR_TABLE_WORDS] = { 0 };
      uint64_t vs_argblk[VP_ARG_SLOTS] = { 0 };
      gfx_xfb_desc_t xfb_draw = {};
      /* The geometry stage's, one per batch, and where they live. */
      std::vector<gfx_xfb_desc_t> gs_xfb;
      uint64_t gx_dev = 0, gx_cap = 0;
      /* Captures committed: each moves the filled sizes to the other half. */
      uint32_t xfb_commits = 0;
      vs_argblk[0] = vs_out_dev;
      if (vin && vin->num_attrs) {
         /* Upload each distinct vertex-buffer resource once; an attribute then
          * points at its own buffer's device base + its byte offset. */
         uint64_t buf_dev[VP_MAX_VERTEX_ATTRIBS] = { 0 };
         uint32_t buf_off[VP_MAX_VERTEX_ATTRIBS] = { 0 };
         for (uint32_t j = 0; j < vin->num_bufs; j++) {
            /* Resident, so every later draw from the same geometry resolves
             * to the same device buffer instead of allocating one per draw. */
            buf_dev[j] = vp_screen_resident_addr(screen, vin->buf_data[j],
                                                 vin->buf_size[j],
                                                 &vbufs_dev[j], &buf_off[j]);
            if (!buf_dev[j]) {
               mesa_loge("vortexpipe: raster: no device memory for vertex buffer");
               goto done;
            }
            if (!vp_screen_resident_upload(screen, q, vin->buf_data[j], vin->buf_size[j]))
               goto done;
         }
         vp_attr_table_fill(vs_attr_table, vin, buf_dev);
         VP_CHECK(vx_buffer_create(dev, sizeof(vs_attr_table), VX_MEM_READ, &tbuf),
                  "vx_buffer_create(attrtab)");
         uint64_t tbuf_dev = 0;
         VP_CHECK(vx_buffer_address(tbuf, &tbuf_dev), "vx_buffer_address(attrtab)");
         VP_CHECK(stage_write(tbuf, 0, vs_attr_table, sizeof(vs_attr_table)),
                  "vx_enqueue_write(attrtab)");
         vs_argblk[1] = tbuf_dev;
      }
      /* slot 2: the draw's gfx_ia_t, which the VS assembles its vertex from; 0
       * for a list draw without an index buffer, whose vertex is the VS's
       * sequential global id. */
      vs_argblk[2] = ia_dev;
      /* Slots 3/4: verts-per-instance + base instance. verts-per-instance is 0
       * for a plain single-instance draw (base 0) so the VS takes the byte-
       * identical non-instanced path (instance = 0, vid = sequential id). When
       * instancing is active it is the per-instance vertex count, so the VS splits
       * gid into instance = gid/vpi and in-instance vertex gid%vpi and resolves
       * gl_InstanceIndex = base + instance. */
      const bool instanced = (inst_count > 1) || (first_instance != 0);
      vs_argblk[3] = instanced ? verts_per_instance : 0;
      vs_argblk[4] = first_instance;
      /* Slot 5: base vertex. Vulkan defines gl_VertexIndex as firstVertex + i,
       * but the vid the VS computes is the 0-based draw position because the
       * host already folded firstVertex into the attribute base addresses. The
       * shader-visible index therefore needs the base back, and only there --
       * adding it to the vid would offset the attribute fetch twice. Zero for
       * an indexed source draw, where the vid is already the absolute index
       * value; a strip or fan translated into an index list is still a
       * non-indexed draw and keeps its firstVertex. */
      vs_argblk[5] = first_vertex;
      vs_argblk[VP_ARG_VS_VIEW] = view_index;
      vs_argblk[VP_ARG_VS_DRAWID] = draw_id;
      vs_argblk[VP_ARG_VS_FIRSTVTX] = (uint32_t)first_vertex_param;

      /* slot VP_ARG_DESC: the vertex stage's constant-buffer table, built
       * exactly like the fragment one above -- upload each bound VS constant
       * buffer, relocating any UBO/SSBO descriptor's lp_jit_buffer.ptr
       * host->device so the VS's load_ubo/load_ssbo dereference resolves on
       * device, then a table of their device base addresses. Always uploaded,
       * zero-filled when the VS binds nothing, so the VS's table reads never
       * dereference a null pointer. Slots 0-4 carry vertex meanings, so without
       * this table a VS UBO read resolves against the attribute table and a
       * push-constant read against the VS output buffer. */
      uint64_t vs_desc_dev = 0;
      if (!ms && !vp_stage_table_build(screen, dev, q, vs_consts, &bda, &asc, wb, &n_wb,
                                       ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &vs_bufs,
                                       &vs_desc_dev))
         goto done;
      /* A byte-count draw's vertex kernel reads its count where bytecount_k
       * leaves it (vp_vs_fetch_key::count_addr). */
      vs_argblk[VP_ARG_VS_COUNT] = byte_count ? bc_dev + offsetof(pipe_bytecount_rec_t, verts)
                                              : total_verts;
      vs_argblk[VP_ARG_DESC] = vs_desc_dev;

      /* The task and mesh kernels, their constant buffers in tables of their
       * own, in the vertex and geometry stages' slots. */
      gfx_mesh_arg_t ms_arg = {};
      gfx_task_arg_t ts_arg = {};
      if (ms) {
         uint64_t ms_desc_dev = 0, ts_desc_dev = 0;
         if (!vp_stage_table_build(screen, dev, q, ms->ms_consts, &bda, &asc, wb, &n_wb,
                                   ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &vs_bufs, &ms_desc_dev))
            goto done;
         if (ti && !vp_stage_table_build(screen, dev, q, ms->ts_consts, &bda, &asc, wb, &n_wb,
                                         ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &gs_bufs, &ts_desc_dev))
            goto done;
         const uint32_t pstride = (ti ? ti->payload_size + 15u : 0u) & ~15u;
         ms_arg.desc       = ms_desc_dev;
         ms_arg.payload    = ti ? ms_dev + msl.payload : 0u;
         ms_arg.task_grid  = ti ? ms_dev + msl.tgrid : 0u;
         ms_arg.task_base  = ti ? ms_dev + msl.tbase : 0u;
         ms_arg.vrec       = ms_dev + msl.vrec;
         ms_arg.prec       = ms_dev + msl.prec;
         ms_arg.prims      = ms_dev + msl.prims;
         ms_arg.live       = ms_stat ? 0u : ms_dev + msl.live;
         ms_arg.pcnt       = ms_stat ? 0u : ms_dev + msl.pcnt;
         ms_arg.query      = ms->query_block;
         ms_arg.vmax       = mi->max_vertices;
         ms_arg.pmax       = mi->max_prims;
         ms_arg.vstride    = mi->layout.stride;
         ms_arg.pstride    = mi->prim_stride;
         ms_arg.prim_verts = mi->prim_verts;
         ms_arg.static_prims = ms_stat ? (uint32_t)mi->static_prims : 0u;
         ms_arg.fanout     = (uint32_t)fanout;
         for (uint32_t k = 0; ti && ti->fanout_fixed && k < 3; k++)
            ms_arg.fan_grid[k] = ti->fanout[k];
         ms_arg.flags = (ti ? GFX_MESH_F_TASK : 0u) |
                        (mi->shared_size ? GFX_MESH_F_SHARED : 0u) |
                        (mi->writes_cull ? GFX_MESH_F_CULL : 0u) |
                        (ms_stat ? GFX_MESH_F_STATIC : 0u) |
                        (mi->prim_stride ? GFX_MESH_F_PRIMREC : 0u);
         ms_arg.lmem       = (mi->shared_size + 15u) & ~15u;
         ms_arg.payload_stride = pstride;
         ms_arg.block      = mi->invocations;
         ms_arg.draw_id    = draw_id;
         ms_arg.view       = view_index;
         if (ti) {
            ts_arg.desc     = ts_desc_dev;
            ts_arg.payload  = ms_dev + msl.payload;
            ts_arg.grid     = ms_dev + msl.tgrid;
            ts_arg.count    = ms_dev + msl.tcount;
            ts_arg.payload_stride = pstride;
            ts_arg.flags    = ti->shared_size ? GFX_MESH_F_SHARED : 0u;
            ts_arg.draw_id  = draw_id;
            ts_arg.view     = view_index;
            ts_arg.query    = ms->query_block;
            ts_arg.block    = ti->invocations;
         }
      }

      /* The geometry kernel: one thread per invocation of each input
       * primitive, its constant buffers in a table of its own. */
      std::array<uint64_t, VP_GS_ARG_SLOTS> gs_argblk{};
      if (gs) {
         uint64_t gs_desc_dev = 0;
         if (!vp_stage_table_build(screen, dev, q, gs->consts, &bda, &asc, wb, &n_wb,
                                   ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &gs_bufs, &gs_desc_dev))
            goto done;
         gs_argblk[VP_GS_ARG_VSREC]      = vs_out_dev;
         gs_argblk[VP_GS_ARG_VSTRIDE]    = layout->stride;
         gs_argblk[VP_GS_ARG_OUT]        = gs_out_dev;
         gs_argblk[VP_GS_ARG_LIST]       = gs_dyn ? scan_dev + gsl.staged : list_dev;
         gs_argblk[VP_GS_ARG_COUNTS]     = gs_dyn ? scan_dev + gsl.counts : 0u;
         gs_argblk[VP_GS_ARG_OFFSETS]    = gs_dyn ? scan_dev + gsl.offsets : 0u;
         gs_argblk[VP_GS_ARG_DENSE]      = gs_dyn ? scan_dev + gsl.dense : 0u;
         gs_argblk[VP_GS_ARG_INST_PRIMS] = gs->inst_prims;
         gs_argblk[VP_ARG_DESC]          = gs_desc_dev;
         gs_argblk[VP_GS_ARG_INPUTS]     = gs->inputs;
         gs_argblk[VP_GS_ARG_VIEW]       = view_index;
         gs_argblk[VP_GS_ARG_PROVOKE]    = rs->provoke == 2u;
         gs_argblk[VP_GS_ARG_IA]         = ia_restart && !ts ? ia_dev : 0u;
      }

      /* The tessellation stages: batches of whole patches whose control-side
       * records fit VP_TS_BATCH_BYTES, each stage with its own constant-buffer
       * table. */
      std::array<uint64_t, VP_TCS_ARG_SLOTS> tcs_argblk{};
      std::array<uint64_t, VP_TES_ARG_SLOTS> tes_argblk{};
      struct vp_ts_layout tsl = {};
      uint64_t ts_dev = 0, td_dev = 0, tp_dev = 0, td_cap = 0;
      uint32_t ts_batch = 0;
      /* The patch every patch is, with levels known on the host; at draw scope,
       * since the queue reads it when it runs. */
      gfx_tess_patch_t ts_desc = {};
      if (ts) {
         ts_batch = vp_ts_batch_patches(ts, ts_counts);
         tsl = vp_ts_layout_make(ts, ts_batch, G, T);
         VP_CHECK(vx_buffer_create(dev, tsl.bytes, VX_MEM_READ_WRITE, &tsbuf),
                  "vx_buffer_create(ts)");
         VP_CHECK(vx_buffer_address(tsbuf, &ts_dev), "vx_buffer_address(ts)");
         const uint32_t nbatch = (ts->patches + ts_batch - 1u) / ts_batch;
         td_cap = nbatch * sizeof(gfx_tess_draw_t);
         VP_CHECK(vx_buffer_create(dev, td_cap, VX_MEM_READ, &tdbuf),
                  "vx_buffer_create(ts draws)");
         VP_CHECK(vx_buffer_address(tdbuf, &td_dev), "vx_buffer_address(ts draws)");
         if (ts->static_levels) {
            gfx_tess::process(ts->tes->mode, ts->tcs->levels, ts->tcs->levels + 4, &ts_desc);
            VP_CHECK(vx_buffer_create(dev, sizeof(ts_desc), VX_MEM_READ, &tpbuf),
                     "vx_buffer_create(ts patch)");
            VP_CHECK(vx_buffer_address(tpbuf, &tp_dev), "vx_buffer_address(ts patch)");
            VP_CHECK(vx_enqueue_write(q, tpbuf, 0, &ts_desc, sizeof(ts_desc), 0, NULL, NULL),
                     "vx_enqueue_write(ts patch)");
         }
         uint64_t tcs_desc_dev = 0, tes_desc_dev = 0;
         if (!vp_stage_table_build(screen, dev, q, ts->tcs_consts, &bda, &asc, wb, &n_wb,
                                   ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &tcs_bufs,
                                   &tcs_desc_dev) ||
             !vp_stage_table_build(screen, dev, q, ts->tes_consts, &bda, &asc, wb, &n_wb,
                                   ARRAY_SIZE(wb), wr, &n_wr, ARRAY_SIZE(wr), &tes_bufs,
                                   &tes_desc_dev))
            goto done;
         tcs_argblk[VP_TCS_ARG_VSREC]        = vs_out_dev;
         tcs_argblk[VP_TCS_ARG_VSTRIDE]      = layout->stride;
         tcs_argblk[VP_TCS_ARG_OUT]          = ts_dev + tsl.cprec;
         tcs_argblk[VP_TCS_ARG_PATCH]        = ts_dev + tsl.patchrec;
         tcs_argblk[VP_TCS_ARG_DESC_OUT]     = ts->static_levels ? 0u : ts_dev + tsl.desc;
         tcs_argblk[VP_TCS_ARG_COUNTS]       = ts_dev + tsl.counts;
         tcs_argblk[VP_TCS_ARG_INST_PATCHES] = ts->inst_patches;
         tcs_argblk[VP_TCS_ARG_INPUTS]       = ts->tcs_inputs;
         tcs_argblk[VP_TCS_ARG_VIEW]         = view_index;
         tcs_argblk[VP_TCS_ARG_IN_VERTS]     = ts->in_verts;
         tcs_argblk[VP_TCS_ARG_MODE]         = ts->tes->mode;
         tcs_argblk[VP_TCS_ARG_IA]           = ia_restart ? ia_dev : 0u;
         tcs_argblk[VP_ARG_DESC]             = tcs_desc_dev;
         tes_argblk[VP_TES_ARG_CPREC]        = ts_dev + tsl.cprec;
         tes_argblk[VP_TES_ARG_CPSTRIDE]     = ts->tcs->layout.stride;
         tes_argblk[VP_TES_ARG_PATCH]        = ts_dev + tsl.patchrec;
         tes_argblk[VP_TES_ARG_PATCH_STRIDE] = ts->tcs->patch_stride;
         tes_argblk[VP_TES_ARG_INPUTS]       = ts->tes_inputs;
         tes_argblk[VP_TES_ARG_VIEW]         = view_index;
         tes_argblk[VP_TES_ARG_CP_PER]       = ts->tcs->out_verts;
         tes_argblk[VP_ARG_DESC]             = tes_desc_dev;
      }

      /* Transform feedback: each captured range is resident like a storage
       * buffer -- written in place when its allocation is imported, else
       * uploaded where the host changed it, so bytes the capture skips keep
       * their contents, and brought home with the draw. The filled
       * sizes stay on the device; a value the host relayed since the last
       * device draw is written into the half this draw reads, ahead of it. */
      if (xfb && xfb->mask) {
         uint64_t state_dev = 0;
         VP_CHECK(vx_buffer_address(xfb->state, &state_dev), "vx_buffer_address(xfb state)");
         for (uint32_t b = 0; b < 4; b++) {
            /* An empty range has room for nothing: the draw runs and its
             * capture writes no primitive. */
            if (!((xfb->mask >> b) & 1u) || !xfb->size[b])
               continue;
            vx_buffer_h rbuf = NULL;
            uint32_t roff = 0;
            const uint64_t rdev = vp_screen_resident_addr(screen, xfb->host[b], xfb->size[b],
                                                          &rbuf, &roff);
            if (!rdev) {
               mesa_loge("vortexpipe: raster: no device memory for a transform-feedback buffer");
               goto done;
            }
            if (!vp_screen_resident_upload(screen, q, xfb->host[b], xfb->size[b]))
               goto done;
            xfb_draw.base[b] = rdev;
            xfb_draw.size[b] = xfb->size[b];
            /* An imported range is the host memory itself: nothing to bring
             * home, but copies built from its bytes go stale. */
            if (!vp_screen_resident_shared(screen, xfb->host[b], xfb->size[b])) {
               wb[n_wb].buf  = rbuf;
               wb[n_wb].host = (uint64_t)(uintptr_t)xfb->host[b];
               wb[n_wb].off  = roff;
               wb[n_wb].size = xfb->size[b];
               n_wb++;
            }
            wr[n_wr].host = (uint64_t)(uintptr_t)xfb->host[b];
            wr[n_wr].size = xfb->size[b];
            n_wr++;
         }
         xfb_draw.off_rd = state_dev + 16u * xfb->parity;
         xfb_draw.off_wr = state_dev + 16u * (xfb->parity ^ 1u);
         xfb_draw.query_block = xfb->query_block;
         xfb_draw.per   = xfb->per;
         xfb_draw.group = xfb->group;
         xfb_draw.prims = verts_per_instance / xfb->group * inst_count;
         xfb_draw.mask  = xfb->mask;
         xfb_draw.streams = xfb->streams;
         for (uint32_t b = 0; b < 4; b++) {
            xfb_draw.stride[b] = xfb->stride[b];
            xfb_draw.buffer_stream[b] = (uint8_t)xfb->buffer_stream[b];
         }
         if (xfb->upload)
            VP_CHECK(stage_write(xfb->state, 16u * xfb->parity, xfb->sizes, sizeof(xfb->sizes)),
                     "vx_enqueue_write(xfb sizes)");
         if (ts && !gs) {
            /* The evaluation stage captures range by range of each batch, as
             * the geometry stage does batch by batch: each range's
             * descriptor, its primitive count known once the batch's counts
             * are, is written ahead of its capture. */
            gx_cap = vp_ts_batches(ts) * sizeof(gfx_xfb_desc_t);
            VP_CHECK(vx_buffer_create(dev, gx_cap, VX_MEM_READ, &gxbuf),
                     "vx_buffer_create(ts xfb)");
            VP_CHECK(vx_buffer_address(gxbuf, &gx_dev), "vx_buffer_address(ts xfb)");
         } else if (!gs) {
            if (!pool->xfb_buf) {
               VP_CHECK(vx_buffer_create(dev, sizeof(xfb_draw), VX_MEM_READ, &pool->xfb_buf),
                        "vx_buffer_create(xfb)");
               VP_CHECK(vx_buffer_address(pool->xfb_buf, &pool->xfb_dev),
                        "vx_buffer_address(xfb)");
            }
            VP_CHECK(stage_write(pool->xfb_buf, 0, &xfb_draw, sizeof(xfb_draw)),
                     "vx_enqueue_write(xfb)");
            vs_argblk[VP_ARG_VS_XFB] = pool->xfb_dev;
         } else {
            /* The geometry stage captures batch by batch, each batch starting
             * from the sizes the one before left: the halves alternate. */
            const uint32_t in_batch = MAX2(MIN2(gs_batch, gs_threads) / gi->invocations, 1u);
            const uint32_t nb = (gs->in_prims + in_batch - 1u) / in_batch;
            gs_xfb.resize(nb);
            for (uint32_t bt = 0; bt < nb; bt++) {
               const uint32_t pr = (xfb->parity + bt) & 1u;
               const uint32_t threads = MIN2(in_batch, gs->in_prims - bt * in_batch) *
                                        gi->invocations;
               gs_xfb[bt] = xfb_draw;
               gs_xfb[bt].off_rd = state_dev + 16u * pr;
               gs_xfb[bt].off_wr = state_dev + 16u * (pr ^ 1u);
               for (uint32_t st = 0; st < 4; st++)
                  gs_xfb[bt].stream_prims[st] = gi->dynamic ? 0u
                     : threads * (uint32_t)MAX2(gi->static_prims[st], 0);
            }
            VP_CHECK(vx_buffer_create(dev, nb * sizeof(gfx_xfb_desc_t), VX_MEM_READ, &gxbuf),
                     "vx_buffer_create(gs xfb)");
            VP_CHECK(vx_buffer_address(gxbuf, &gx_dev), "vx_buffer_address(gs xfb)");
            VP_CHECK(stage_write(gxbuf, 0, gs_xfb.data(), nb * sizeof(gfx_xfb_desc_t)),
                     "vx_enqueue_write(gs xfb)");
         }
      }

      /* FS launch fills every HW lane: block = threads × warps (one CTA/core),
       * grid = cores. (nt/nw/nc queried above for the VS geometry.)
       * Launch descriptors + per-stage args must outlive vx_enqueue_draw
       * (the runtime copies them at submit). */
      const uint32_t NSTAGE = 9;
      const uint32_t sgrid[NSTAGE] = { G, 1, G,  G, 1, G,  G, 1, G };
      vx_launch_info_t vsli{}, fli{};
      /* Every launch's descriptor and arguments, at addresses that stay put
       * while more are added. */
      std::deque<vx_launch_info_t> lis;
      std::deque<pipe_arg_t> kargs;
      std::deque<pipe_scan_arg_t> sargs;
      std::deque<std::array<uint64_t, VP_GS_ARG_SLOTS>> gargs;
      std::deque<std::array<uint64_t, VP_TCS_ARG_SLOTS>> tcargs;
      std::deque<std::array<uint64_t, VP_TES_ARG_SLOTS>> teargs;
      std::deque<gfx_tess_draw_t> tdraws;
      /* A tessellation batch's patch ranges, the scan's offsets that cut
       * them, and the captures' descriptors, one per commit. */
      std::vector<uint32_t> ts_cut, ts_off;
      std::deque<gfx_xfb_desc_t> ts_xfb;
      std::deque<gfx_task_arg_t> targs;
      std::deque<gfx_mesh_arg_t> margs;
      std::deque<gfx_mesh_post_arg_t> pargs;
      std::deque<gfx_mesh_launch_arg_t> lmargs;

      /* stage 0: vertex shader (one thread per vertex). */
      vsli.struct_size = sizeof(vsli); vsli.kernel = k_vs;
      vsli.args_host = vs_argblk; vsli.args_size = sizeof(vs_argblk);
      vsli.ndim = 1; vsli.grid_dim[0] = vs_grid; vsli.block_dim[0] = vs_block;

      fli.struct_size = sizeof(fli); fli.kernel = kbuf;
      fli.args_host = argblk; fli.args_size = sizeof(argblk);
      fli.ndim = 1;
      if (sw_raster) {
         /* SW raster: the FS is the one-warp-per-tile kernel, not the HW frag-window
          * poll loop. Launch one warp per 8x8 screen tile (matching the FS
          * VP_SW_RAST_TILE_LOG); its lanes walk every prim over that tile in draw
          * order. The dense rast_prim_t[] is still front-end-produced; the RASTER
          * DCRs / FF producer are skipped below. */
         const uint32_t SW_TILE_LOG = 3;            /* 8x8 px (FS-side constant) */
         const uint32_t SW_TILE     = 1u << SW_TILE_LOG;
         const uint32_t nx_sw = (width  + SW_TILE - 1) / SW_TILE;
         const uint32_t ny_sw = (height + SW_TILE - 1) / SW_TILE;
         const uint32_t num_tiles_sw = nx_sw * ny_sw;
         /* One WARP per tile: block = NT threads (= one warp), grid = one CTA per
          * tile. The warp's NT lanes cooperate on the tile's quads -- one lane is one
          * pixel and a quad is four adjacent lanes, so lane L takes corner L&3 of
          * quad L>>2 -- the CudaRaster fine-rasterizer mapping. This keeps the FS
          * kernel's loops uniform-trip across the warp (the divergence-safe shape —
          * the earlier one-thread-per-tile mapping diverged per-lane on the
          * covered-quad count and the SIMT reconvergence dropped fragments). Full
          * occupancy: every warp/core runs, lanes shade in parallel. */
         assert(nt >= 4 && (nt % 4) == 0 &&
                "a pixel quad occupies four adjacent lanes, so a warp must hold whole quads");
         fli.grid_dim[0]  = num_tiles_sw;     /* one warp (CTA) per screen tile */
         fli.block_dim[0] = (uint32_t)nt;     /* NT threads = exactly one warp   */
         /* Prim count = the front end's kept-prim count P (meta[0]), NOT num_tris:
          * clip + face cull make the dense primbuf shorter than the input, and P
          * is known only on-device (this draw is one CP batch, no host round-trip).
          * Hand the FS the meta buffer address; it loads meta[0] at runtime so it
          * walks exactly the kept prims — a culled draw walks zero (never the stale
          * prim slot the reused pool still holds from a prior draw). */
         argblk[3] = arg.meta_addr;
         argblk[4] = nx_sw;
         argblk[5] = num_tiles_sw;
         argblk[6] = SW_TILE_LOG;
         /* Every primitive record carries its viewport slot's rectangle, which
          * the walk intersects with this draw-wide one. */
         argblk[7] = (uint64_t)width << 32;
         argblk[8] = (uint64_t)height << 32;
      } else {
         /* Grid-less kick: no host fragment grid. The RASTER fragment work
          * distributor (armed below via VX_DCR_RASTER_FRAG_ENTRY/PARAM) injects
          * one 1-warp fragment CTA per covered-quad wave and seeds its payload
          * into the gfx window; the straight-line FS reads it back with GETWS.
          * A non-zero host grid would instead launch a fixed handful of warps
          * that each run the FS once against an un-seeded window — shading only a
          * few quads and leaving the rest of the primitive at the clear colour. */
         fli.grid_dim[0]  = 0;
         fli.block_dim[0] = (uint32_t)(nt * nw);
      }

      /* HW raster: arm the fragment work distributor. The grid-less FS launch
       * carries no host args, so the injected fragment warps take their arg
       * pointer (a0) from VX_DCR_RASTER_FRAG_PARAM — stage the (now-complete)
       * arg block in a device buffer and resolve the FS entry PC for FRAG_ENTRY.
       * The write is enqueued before the draw so it lands before any warp runs. */
      uint64_t frag_entry = 0, fa_dev = 0;
      if (!sw_raster && !vs_only) {
         VP_CHECK(vx_buffer_create(dev, sizeof(argblk), VX_MEM_READ, &fabuf),
                  "vx_buffer_create(fragargs)");
         VP_CHECK(vx_buffer_address(fabuf, &fa_dev), "vx_buffer_address(fragargs)");
         VP_CHECK(stage_write(fabuf, 0, argblk, sizeof(argblk)),
                  "vx_enqueue_write(fragargs)");
         VP_CHECK(vx_kernel_address(kbuf, &frag_entry), "vx_kernel_address(fs)");
      }

      /* The whole draw as ONE CP command batch: VS -> setup ->
       * binning, then RASTER/OM/TEX config, then FS. The CP retires the
       * commands in order, draining each launch before the next (the
       * inter-stage device barrier), so the host is untouched between stages
       * — no per-launch round-trip, no module swap. RASTER's device-produced
       * tile + prim buffers feed it; TILE_COUNT is the dense grid count
       * (host-known, no readback). Stencil disabled for gfx-v1 (ALWAYS/KEEP). */
      /* The rasterizer's geometry front end sets each pass up itself. */
      const struct vp_screen *geom_vps = (const struct vp_screen *)vp_reg_get(screen);
      const bool has_geom = geom_vps && geom_vps->has_geom;
      const bool geom = has_geom && !sw_raster;
      bool geom_err = false;
      if (geom && !vs_only)
         vp_dbg("vortexpipe: raster: the geometry front end sets the draw up");
      std::vector<vx_command_t> cmds;
      auto LAUNCH = [&](const vx_launch_info_t *l) {
         vx_command_t c{}; c.type = VX_COMMAND_LAUNCH; c.data.launch = l;
         cmds.push_back(c);
      };
      auto DCRW = [&](uint32_t a, uint32_t v) {
         vx_command_t c{}; c.type = VX_COMMAND_DCR_WRITE;
         c.data.dcr.addr = a; c.data.dcr.value = v; cmds.push_back(c);
      };

      /* The fixed-function unit state the fragment launches run under, set
       * once before the first: a draw's later passes rebin into the same pool
       * buffers, so it holds for them all. */
      bool unit_state = false;
      auto UNIT_STATE = [&]() {
         /* FF RASTER producer config — skipped when raster is routed to software
          * (the one-thread-per-tile FS walks the primbuf itself; no FF producer). */
         if (!sw_raster) {
         DCRW(VX_DCR_RASTER_TBUF_ADDR,   (uint32_t)(tile_dev / 64));
         DCRW(VX_DCR_RASTER_TILE_COUNT,  num_bins);
         DCRW(VX_DCR_RASTER_PBUF_ADDR,   (uint32_t)(prim_dev / 64));
         DCRW(VX_DCR_RASTER_PBUF_STRIDE, VP_RAST_PRIM_STRIDE);
         /* The draw-wide rectangle is the render target: each primitive record
          * narrows it to its viewport slot's rectangle. */
         DCRW(VX_DCR_RASTER_SCISSOR_X,   RAST_SCISSOR_PACK(0, width));
         DCRW(VX_DCR_RASTER_SCISSOR_Y,   RAST_SCISSOR_PACK(0, height));
         /* Sticky, so every draw sets it. A draw rasterized at the pixel centre
          * on a multisample target runs the rasterizer at one sample; its
          * fragment stage gives a covered pixel every sample. */
         DCRW(VX_DCR_RASTER_SAMPLES,
              (om->samples > 1 && !(rs->rast & GFX_FS_RAST_CENTRE)) ? om->samples : 1u);
         /* Arm the fragment work distributor: FS entry PC + device args pointer.
          * The RASTER unit injects a fragment warp per covered quad only
          * when FRAG_ENTRY is non-zero — without this the grid-less FS never runs. */
         DCRW(VX_DCR_RASTER_FRAG_ENTRY_LO, (uint32_t)(frag_entry & 0xffffffffu));
         DCRW(VX_DCR_RASTER_FRAG_ENTRY_HI, (uint32_t)(frag_entry >> 32));
         DCRW(VX_DCR_RASTER_FRAG_PARAM_LO, (uint32_t)(fa_dev & 0xffffffffu));
         DCRW(VX_DCR_RASTER_FRAG_PARAM_HI, (uint32_t)(fa_dev >> 32));
         /* Early-Z is the rasterizer's, which decodes this register itself, so
          * every draw it runs must set it -- the value is sticky, and a draw that
          * merges in software would otherwise cull against the depth buffer of
          * whichever earlier draw left it armed. The software merger keeps its
          * depth where the OM's depth registers do not point. */
         DCRW(VX_DCR_OM_EARLYZ_SAFE, (!sw_om && om->earlyz_safe) ? 1u : 0u);
#ifdef VX_ISA_EXT_GEOM
         /* Sticky: a draw the SIMT front end sets up disarms the geometry
          * front end an earlier draw armed. */
         if (has_geom && !geom) {
            DCRW(VX_DCR_GEOM_ARG_LO, 0u);
            DCRW(VX_DCR_GEOM_ARG_HI, 0u);
         }
#endif
         }

         /* FF OM config — skipped when OM is routed to software (the FS merges via
          * gfx_om_fragment_sw from the resident om descriptor instead). */
         if (!sw_om) {
         /* Sticky like the rest of the merger state, so every draw sets it. */
         DCRW(VX_DCR_OM_OCC_CTRL, rs->occ_count ? 1u : 0u);
         /* A multisample attachment holds an image per sample, a sample stride
          * apart, and an export names its sample. */
         DCRW(VX_DCR_OM_SAMPLES, om->samples);
         /* Per-attachment merger state. VX_DCR_OM_RT_SELECT latches which
          * attachment the colour/blend registers below land in, so each one is
          * programmed under its own select. Written even for a single attachment:
          * the select is sticky, and a stale one from a previous MRT draw would
          * silently retarget this draw's colour writes. */
         for (uint32_t k = 0; k < (mrt_active ? mrt->num_color : 1u); k++) {
            DCRW(VX_DCR_OM_RT_SELECT,     k);
            DCRW(VX_DCR_OM_CBUF_ADDR,     (uint32_t)((mrt_active ? mrt->color_dev[k]
                                                                 : color_dev) / 64));
            DCRW(VX_DCR_OM_CBUF_PITCH,    mrt_active ? mrt->pitch[k] : om->color_pitch);
            const uint32_t csstride = mrt_active ? mrt->sample_stride[k] : om->color_sample_stride;
            assert((csstride & 3u) == 0);
            DCRW(VX_DCR_OM_CBUF_SAMPLE_STRIDE, csstride);
            const uint32_t cfmt = mrt_active ? mrt->color_format[k] : om->color_format;
            uint32_t cmask = mrt_active ? mrt->colormask[k] : om->colormask;
            uint32_t bmode = mrt_active ? mrt->blend_mode[k] : om->blend_mode;
            uint32_t bfunc = mrt_active ? mrt->blend_func[k] : om->blend_func;
            /* An integer attachment never blends; its writemask covers the bytes
             * each channel was packed into. */
            if (vp_om_ff_int_format(cfmt)) {
               cmask = vp_om_ff_int_writemask(cfmt, cmask);
               if ((bmode & 0xffffu) != VX_OM_BLEND_MODE_LOGICOP) {
                  bmode = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
                  bfunc = (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16)
                        | (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
               }
            }
            const bool om_srgb = cfmt == VX_OM_COLOR_FORMAT_SRGB8A8 &&
                                 ((om->srgb_merge_mask >> k) & 1u);
            DCRW(VX_DCR_OM_CBUF_FORMAT,   om_srgb ? cfmt : vp_om_ff_store_format(cfmt));
            DCRW(VX_DCR_OM_CBUF_WRITEMASK, cmask);
            DCRW(VX_DCR_OM_BLEND_MODE,    bmode);
            DCRW(VX_DCR_OM_BLEND_FUNC,    bfunc);
            DCRW(VX_DCR_OM_BLEND_CONST,   mrt_active ? mrt->blend_const[k]
                                                     : om->blend_const);
            /* The logic op is pipeline-wide in Vulkan, so every attachment gets
             * the same one -- it is written per attachment only because the
             * register lives behind the select. */
            DCRW(VX_DCR_OM_LOGIC_OP,      om->logic_op);
         }
         DCRW(VX_DCR_OM_RT_SELECT,        0);
         DCRW(VX_DCR_OM_ZBUF_ADDR,        (uint32_t)(depth_dev / 64));
         DCRW(VX_DCR_OM_ZBUF_PITCH,       om->depth_pitch);
         assert((om->depth_sample_stride & 3u) == 0);
         DCRW(VX_DCR_OM_ZBUF_SAMPLE_STRIDE, om->depth_sample_stride);
         DCRW(VX_DCR_OM_DEPTH_FUNC,       om->depth_test ? om->depth_func : VX_OM_DEPTH_FUNC_ALWAYS);
         DCRW(VX_DCR_OM_DEPTH_WRITEMASK,  (om->depth_test && om->depth_write) ? 1u : 0u);
         DCRW(VX_DCR_OM_DEPTH_FORMAT,     om->depth_format);
         DCRW(VX_DCR_OM_STENCIL_FUNC,      om->stencil_func);
         DCRW(VX_DCR_OM_STENCIL_ZPASS,     om->stencil_zpass);
         DCRW(VX_DCR_OM_STENCIL_ZFAIL,     om->stencil_zfail);
         DCRW(VX_DCR_OM_STENCIL_FAIL,      om->stencil_fail);
         DCRW(VX_DCR_OM_STENCIL_REF,       om->stencil_ref);
         DCRW(VX_DCR_OM_STENCIL_MASK,      om->stencil_mask);
         DCRW(VX_DCR_OM_STENCIL_WRITEMASK, om->stencil_writemask);

         /* OM aperture: a fragment export is a store into a virtual address range
          * that the cluster's OM ingress peels off the L1->L2 trunk. The address is
          * shift-only (the pitch is padded to a power of two), so the ingress decodes
          * it by bit-slicing rather than dividing. Both sides must agree, so the same
          * geometry is programmed here and handed to the FS in its arg block. */
         DCRW(VX_DCR_OM_APERTURE_XBITS,        ap_xbits);
         DCRW(VX_DCR_OM_APERTURE_YBITS,        ap_ybits);
         DCRW(VX_DCR_OM_APERTURE_RECORD_SHIFT, ap_shift);
         DCRW(VX_DCR_OM_APERTURE_DEPTH_ONLY,   depth_only ? 1u : 0u);
         }

         /* TEX unit, one DCR bank per stage the FS samples: the texels are
          * residency-cached at tex_dev[s] -- A8R8G8B8 for the FF colour formats this
          * path serves, raw depth for the D16/D24/D32F views its compare stage
          * reads. SW-textured draws (sw_tex) skip the FF TEX config -- the FS
          * samples in software from the resident descriptors (argblk[1]). */
         const struct vp_screen *tf_vps = (const struct vp_screen *)vp_reg_get(screen);
         const bool tex_fmt = tf_vps && tf_vps->has_tex_fmt;
         for (uint32_t s = 0; s < num_tex && !sw_tex; ++s) {
            const struct vp_tex_params *ts = &tex[s];
            const bool depth = ts->format == VX_TEX_FORMAT_D16 ||
                               ts->format == VX_TEX_FORMAT_D24 ||
                               ts->format == VX_TEX_FORMAT_D32F;
            DCRW(VX_DCR_TEX_STAGE,        s);
            DCRW(VX_DCR_TEX_DIM,          (ts->height << 16) | ts->width);
            /* The format extension decodes the texture's own format where it
             * lives (hw_class), at the layout its pitches follow. */
            DCRW(VX_DCR_TEX_FORMAT,       (depth || ts->hw_class) ? ts->format
                                                                : (uint32_t)VX_TEX_FORMAT_A8R8G8B8);
            if (tex_fmt)
               DCRW(VX_DCR_TEX_LAYOUT,    ts->hw_class ? ts->hw_layout : 0u);
            DCRW(VX_DCR_TEX_FILTER,       ts->filter | (ts->reduction << VX_TEX_FILTER_REDUCTION_SHIFT) |
                                          ((ts->compare_func & ((1u << VX_TEX_FILTER_COMPARE_BITS) - 1u))
                                           << VX_TEX_FILTER_COMPARE_SHIFT));
            DCRW(VX_DCR_TEX_WRAP,         (ts->wrap_v << 16) | ts->wrap_u);
            /* The colour a tap outside [0,1) resolves to under WRAP_BORDER. The
             * unit substitutes it after the format decode, so it is already in the
             * decoded ARGB8888 the blend works in. Written unconditionally: it is
             * read only for a border wrap, and a stale value under any other wrap
             * would be a state leak between draws. */
            /* A depth stage's border is the depth a compare reads, as an f32. */
            DCRW(VX_DCR_TEX_BORDER,       depth ? ts->border_t[0] : ts->border);
            /* The unit's base is 64-byte granular, while a view's first level or
             * layer can start anywhere in the resident chain: the remainder rides
             * in every level's offset, which the unit adds after the layer. */
            const uint32_t base_rem = (uint32_t)(tex_dev[s] & 63u);
            DCRW(VX_DCR_TEX_ADDR,         (uint32_t)(tex_dev[s] / 64));
            DCRW(VX_DCR_TEX_LAYER_STRIDE, ts->slice_pitch[0]);
            /* Per-LOD mip byte offsets: the TEX unit indexes mipoff[selected lod]
             * (VX_tex_core) to reach that level's texels within the resident base. */
            for (uint32_t j = 0; j <= (uint32_t)VX_TEX_LOD_MAX; ++j)
               DCRW(VX_DCR_TEX_MIPOFF_BASE + j, ts->mip_off[j] + base_rem);
         }

      };
      auto ADD = [&](vx_kernel_h k, const void *args, uint32_t bytes, uint32_t grid,
                     uint32_t block) {
         lis.emplace_back();
         vx_launch_info_t &l = lis.back();
         l.struct_size  = sizeof(l);
         l.kernel       = k;
         l.args_host    = args;
         l.args_size    = bytes;
         l.ndim         = 1;
         l.grid_dim[0]  = grid;
         l.block_dim[0] = block;
         LAUNCH(&l);
      };
      /* A launch of `block`-thread CTAs, as many as the uint32 at word `word`
       * of the record at `record_addr` needs: the command processor sizes its
       * grid when the launch reaches it. `block` is a power of two. */
      std::deque<vx_launch_indirect_t> inds;
      auto ADD_COUNTED = [&](vx_kernel_h k, const void *args, uint32_t bytes,
                             uint64_t record_addr, uint8_t word, uint32_t block) {
         ADD(k, args, bytes, 1u, block);
         inds.emplace_back();
         vx_launch_indirect_t &x = inds.back();
         x = vx_launch_indirect_t{};
         x.struct_size   = sizeof(x);
         x.type          = VX_STRUCT_TYPE_LAUNCH_INDIRECT;
         x.record_addr   = record_addr;
         x.grid_word[0]  = word;
         x.grid_word[1]  = VX_INDIRECT_ONE;
         x.grid_word[2]  = VX_INDIRECT_ONE;
         x.grid_shift[0] = (uint8_t)util_logbase2(block);
         lis.back().next = &x;
      };
      /* One front-end pass over primitives [base, base + n) of the list setup
       * reads -- n a bound when the list's length is on the device at
       * count_addr -- and the fragment launch that shades them. */
      auto PASS = [&](uint32_t base, uint32_t n, uint64_t count_addr) {
#ifdef VX_ISA_EXT_GEOM
         if (geom) {
            /* The pass's pipe_arg_t in device memory, and the rasterizer armed
             * to set its primitives up from it at the fragment launch's kick:
             * no setup or binning launch. */
            kargs.push_back(arg);
            pipe_arg_t &ka = kargs.back();
            ka.stage = PIPE_STAGE_SETUP;
            ka.prim_base = base;
            ka.num_tris = n;
            ka.num_tris_addr = count_addr;
            const uint32_t gi = geom_passes++;
            const uint32_t chunk = gi / VP_GEOM_ARG_CHUNK;
            if (chunk >= pool->geom_chunks.size()) {
               vx_buffer_h gb = NULL;
               uint64_t gdev = 0;
               if (vx_buffer_create(dev, VP_GEOM_ARG_CHUNK * sizeof(pipe_arg_t), VX_MEM_READ,
                                    &gb) != VX_SUCCESS ||
                   vx_buffer_address(gb, &gdev) != VX_SUCCESS) {
                  if (gb)
                     vx_buffer_release(gb);
                  geom_err = true;
                  return;
               }
               pool->geom_chunks.push_back(gb);
               pool->geom_chunk_dev.push_back(gdev);
            }
            const uint64_t goff = (uint64_t)(gi % VP_GEOM_ARG_CHUNK) * sizeof(pipe_arg_t);
            const uint64_t gd = pool->geom_chunk_dev[chunk] + goff;
            if (stage_write(pool->geom_chunks[chunk], goff, &ka, sizeof(ka)) != VX_SUCCESS) {
               geom_err = true;
               return;
            }
            if (!unit_state) {
               UNIT_STATE();
               unit_state = true;
            }
            DCRW(VX_DCR_GEOM_ARG_LO, (uint32_t)(gd & 0xffffffffu));
            DCRW(VX_DCR_GEOM_ARG_HI, (uint32_t)(gd >> 32));
            LAUNCH(&fli);
            return;
         }
#endif
         if (G == 1) {
            /* A front end of one CTA runs its nine stages as one launch of
             * frontend_k, which hands each stage to the next at a barrier
             * rather than draining a launch per stage. A pass of at most a
             * warp's primitives takes a thread per primitive (a power of two,
             * at most one warp): the stages' serial scans walk one partial sum
             * per thread, which idle threads only lengthen. */
            kargs.push_back(arg);
            pipe_arg_t &ka = kargs.back();
            ka.stage = PIPE_STAGE_SETUP;
            ka.prim_base = base;
            ka.num_tris = n;
            ka.num_tris_addr = count_addr;
            const uint32_t fT = n <= (uint32_t)nt ? util_next_power_of_two(MAX2(n, 1u)) : T;
            ADD(k_setup == pool->k_setup_ia ? pool->k_fused_ia : pool->k_fused, &ka, sizeof(ka),
                1u, fT);
         } else {
            for (uint32_t st = 0; st < NSTAGE; ++st) {
               kargs.push_back(arg);
               pipe_arg_t &ka = kargs.back();
               ka.stage = st;
               ka.prim_base = base;
               ka.num_tris = n;
               ka.num_tris_addr = count_addr;
               ADD(st < PIPE_STAGE_BCOUNT ? k_setup : k_binning, &ka, sizeof(ka), sgrid[st], T);
            }
         }
         if (!unit_state) {
            UNIT_STATE();
            unit_state = true;
         }
         LAUNCH(&fli);
      };
      auto PASSES = [&](uint32_t n) {
         for (uint32_t base = 0; base < n; base += pass_cap)
            PASS(base, MIN2(n - base, pass_cap), 0);
      };
      /* A geometry launch of `threads` threads, one per invocation. */
      auto GS_LAUNCH = [&](vx_kernel_h k, const std::array<uint64_t, VP_GS_ARG_SLOTS> &a,
                           uint32_t threads) {
         uint32_t block = (threads + (uint32_t)nt - 1u) / (uint32_t)nt * (uint32_t)nt;
         if (block > cta_max) block = cta_max;
         if (block == 0)      block = (uint32_t)nt;
         ADD(k, a.data(), sizeof(a), (threads + block - 1u) / block, block);
      };
      /* The device-wide scan of a batch's per-thread counts, its totals added
       * to the open queries' counters. */
      auto SCAN = [&](uint32_t threads, uint64_t xfb_desc) {
         const uint32_t chunk = (threads + G - 1u) / G;
         for (uint32_t st = PIPE_SCAN_UP; st <= PIPE_SCAN_DOWN; ++st) {
            sargs.emplace_back();
            pipe_scan_arg_t &sa = sargs.back();
            sa.stage = st;
            sa.n = threads;
            sa.lanes = gi->nregions;
            sa.chunk = chunk;
            sa.parts = G;
            sa.in_addr = scan_dev + gsl.counts;
            sa.out_addr = scan_dev + gsl.offsets;
            sa.part_addr = scan_dev + gsl.part;
            sa.total_addr = scan_dev + gsl.totals;
            sa.scratch_addr = scan_dev + gsl.scratch;
            vp_gs_scan_queries(gi, gs->query_block, &sa);
            sa.xfb_addr = xfb_desc;
            sa.streams = gi->stream_mask;
            ADD(pool->k_scan, &sa, sizeof(sa), st == PIPE_SCAN_TOP ? 1u : G, T);
         }
      };
      /* A restart index's runs are found first: the VS assembles from them.
       * When they hold no primitive the device skips the rest of the draw from
       * the map's emission on, so a draw the restarts cut entirely costs the
       * count alone. A capturing VS still runs: its thread 0 commits the
       * filled sizes; a capturing geometry stage's scan and a capturing
       * evaluation stage commit them, so such a draw runs whole. */
      vx_launch_info_t ia_guard_li;
      vx_launch_indirect_t ia_guard_x;
      size_t ia_guard_at = SIZE_MAX;
      const struct vp_screen *ia_vps = (const struct vp_screen *)vp_reg_get(screen);
      const bool cp_ind = ia_vps && ia_vps->cp_indirect;
      const bool ia_guard = ia_restart && ia_vps && ia_vps->cp_indirect &&
                            !((gs || ts) && xfb_draw.mask);
      /* A device-evaluated predicate leads every bundle the draw submits and
       * skips all of it; the restart guard skips what follows the restart scan
       * in the first bundle, and every later bundle whole. */
      vx_launch_info_t guard_li;
      vx_launch_indirect_t guard_x;
      auto GUARD = [&]() {
         if (cmds.empty())
            return;
         if (ia_guard_at != SIZE_MAX) {
            vp_dev_args prims{};
            prims.pred_addr = ia_dev + offsetof(gfx_ia_t, prims);
            vp_dev_args_guard(&prims, (uint32_t)(cmds.size() - ia_guard_at), &ia_guard_li,
                              &ia_guard_x);
            vx_command_t g{};
            g.type = VX_COMMAND_LAUNCH;
            g.data.launch = &ia_guard_li;
            cmds.insert(cmds.begin() + ia_guard_at, g);
         }
         if (pred && pred->pred_addr) {
            vp_dev_args_guard(pred, (uint32_t)cmds.size(), &guard_li, &guard_x);
            vx_command_t g{};
            g.type = VX_COMMAND_LAUNCH;
            g.data.launch = &guard_li;
            cmds.insert(cmds.begin(), g);
         }
      };
      /* Submit what is recorded, wait for it, and start a new command list. */
      bool sub_ok = true;
      auto SUBMIT = [&]() {
         GUARD();
         sub_ok = vx_enqueue_draw(q, cmds.data(), (uint32_t)cmds.size(), 0, NULL, NULL)
                     == VX_SUCCESS &&
                  vx_queue_finish(q, VX_TIMEOUT_INFINITE) == VX_SUCCESS;
         cmds.clear();
         if (ia_guard_at != SIZE_MAX)
            ia_guard_at = 0;
         return sub_ok;
      };
      /* A launch of workgroups that take `lmem` bytes of local memory. */
      auto ADDL = [&](vx_kernel_h k, const void *args, uint32_t bytes, uint32_t grid,
                      uint32_t block, uint32_t lmem) {
         lis.emplace_back();
         vx_launch_info_t &l = lis.back();
         l.struct_size  = sizeof(l);
         l.kernel       = k;
         l.args_host    = args;
         l.args_size    = bytes;
         l.ndim         = 1;
         l.grid_dim[0]  = grid;
         l.block_dim[0] = block;
         l.lmem_size    = lmem;
         LAUNCH(&l);
      };
      /* The device-wide scan of n uint32 counts at `in` into their exclusive
       * prefixes at `out`, their total at `total`; it adds the total to query
       * counter `slot` and to the clipper's invocations and primitives, unless slot is
       * PIPE_SCAN_QC_NONE. */
      auto SCANV = [&](uint32_t n, uint64_t in, uint64_t out, uint64_t total, uint32_t slot,
                       uint64_t n_addr = 0) {
         for (uint32_t st = PIPE_SCAN_UP; st <= PIPE_SCAN_DOWN; ++st) {
            sargs.emplace_back();
            pipe_scan_arg_t &sa = sargs.back();
            sa.stage = st;
            sa.n = n;
            sa.n_addr = n_addr;
            sa.lanes = 1;
            sa.chunk = (n + G - 1u) / G;
            sa.parts = G;
            sa.in_addr = in;
            sa.out_addr = out;
            sa.part_addr = ms_dev + msl.part;
            sa.total_addr = total;
            sa.scratch_addr = ms_dev + msl.scratch;
            sa.query_addr = slot != PIPE_SCAN_QC_NONE ? ms->query_block : 0u;
            sa.query_sum = PIPE_SCAN_QC_NONE;
            sa.query_lane[0] = 0xffffff00u | slot;
            sa.query_lane[1] = 0xffffff00u | GFX_QC_CLIP_PRIMITIVES;
            sa.query_lane[2] = 0xffffff00u | GFX_QC_CLIP_INVOCATIONS;
            ADD(pool->k_scan, &sa, sizeof(sa), st == PIPE_SCAN_TOP ? 1u : G, T);
         }
      };
      /* Commands [at, end of the list) as one guarded range: skipped on the device
       * unless the uint32 at `pred_addr` is above `ref`. */
      std::deque<vx_launch_info_t> gli;
      std::deque<vx_launch_indirect_t> gx;
      auto GUARD_RANGE = [&](size_t at, uint64_t pred_addr, uint32_t ref) {
         gli.emplace_back();
         gx.emplace_back();
         vx_launch_info_t &li = gli.back();
         vx_launch_indirect_t &x = gx.back();
         li = vx_launch_info_t{};
         li.struct_size = sizeof(li);
         x = vx_launch_indirect_t{};
         x.struct_size = sizeof(x);
         x.type        = VX_STRUCT_TYPE_LAUNCH_INDIRECT;
         x.grid_word[0] = x.grid_word[1] = x.grid_word[2] = VX_INDIRECT_ONE;
         x.pred_addr   = pred_addr;
         x.pred_ref    = ref;
         x.flags       = VX_INDIRECT_NO_LAUNCH;
         x.skip_count  = (uint32_t)(cmds.size() - at);
         li.next = &x;
         vx_command_t g{};
         g.type = VX_COMMAND_LAUNCH;
         g.data.launch = &li;
         cmds.insert(cmds.begin() + at, g);
      };
      /* A uint32 of the mesh working set, once what is recorded has run. */
      auto READ32 = [&](uint64_t off, uint32_t *v) {
         /* A predicate that skips the batch leaves no count: none. */
         *v = 0;
         if (ms->host_reads)
            (*ms->host_reads)++;
         if (pred && pred->pred_addr &&
             vx_enqueue_write(q, msbuf, off, v, 4, 0, NULL, NULL) != VX_SUCCESS)
            return false;
         return SUBMIT() &&
                vx_enqueue_read(q, v, msbuf, off, 4, 0, NULL, NULL) == VX_SUCCESS &&
                vx_queue_finish(q, VX_TIMEOUT_INFINITE) == VX_SUCCESS;
      };
      /* The mesh workgroups [0, n) of a chunk, window by window: each window's
       * workgroups run, their primitives are put in order, and the front end
       * draws them before the next window's run. */
      auto MESH_WINDOWS = [&](uint32_t n, uint64_t meta) -> bool {
         const uint32_t lmem = vp_mesh_lmem_bytes(mi);
         for (uint32_t f0 = ti ? 0u : ms->first_mesh; f0 < n; f0 += ms_wgs) {
            const uint32_t cnt = MIN2(ms_wgs, n - f0);
            margs.push_back(ms_arg);
            gfx_mesh_arg_t &a = margs.back();
            a.meta = meta;
            a.first = f0;
            a.count = cnt;
            ADDL(k_ms, &a, sizeof a,
                 vp_stage_grid((uint32_t)nc, (uint32_t)nw, (uint32_t)nt, mi->invocations, lmem,
                               lmem_cap, cnt),
                 mi->invocations, lmem);
            if (ms_stat) {
               if (!vs_only && ms_per)
                  PASSES(cnt * ms_per * poly);
               continue;
            }
            if (vs_only && !ms->query_block)
               continue;
            SCANV(cnt, ms_dev + msl.pcnt, ms_dev + msl.pbase, ms_dev + msl.totals,
                  GFX_QC_PRIMS_GENERATED);
            if (vs_only)
               continue;
            pargs.emplace_back();
            gfx_mesh_post_arg_t &pa = pargs.back();
            pa.live  = ms_dev + msl.live;
            pa.pcnt  = ms_dev + msl.pcnt;
            pa.pbase = ms_dev + msl.pbase;
            pa.list  = ms_dev + msl.list;
            pa.count = cnt;
            pa.pmax  = mi->max_prims;
            pa.lanes = (uint32_t)nt;
            ADD(pool->k_mesh_post, &pa, sizeof pa,
                vp_stage_grid((uint32_t)nc, 1u, (uint32_t)nt, cta_max, 0u, 0u,
                              (uint32_t)(((uint64_t)cnt * nt + cta_max - 1u) / cta_max)),
                cta_max);
            const uint64_t bound = (uint64_t)cnt * mi->max_prims * poly;
            if (bound <= pass_cap) {
               PASS(0, (uint32_t)bound, ms_dev + msl.totals);
            } else if (cp_ind && bound <= (uint64_t)pass_cap * VP_MESH_PASSES) {
               /* As many passes as the bound takes, each after the first
                * skipped on the device when the scan's total does not reach
                * it: pass p runs while total * poly > p * pass_cap. The first
                * always runs, and carries the units' state. */
               const uint32_t np = (uint32_t)((bound + pass_cap - 1u) / pass_cap);
               std::vector<size_t> at(np);
               for (uint32_t p = 0; p < np; p++) {
                  at[p] = cmds.size();
                  PASS(p * pass_cap, pass_cap, ms_dev + msl.totals);
               }
               for (uint32_t p = np; p-- > 1;)
                  GUARD_RANGE(at[p], ms_dev + msl.totals, (uint32_t)((uint64_t)p * pass_cap / poly));
            } else {
               /* More primitives may come than one pass holds, so how many
                * passes they take is read back once the scan has counted them. */
               uint32_t total = 0;
               if (!READ32(msl.totals, &total)) {
                  mesa_loge("vortexpipe: raster: mesh primitive count read-back failed");
                  return false;
               }
               PASSES(total * poly);
            }
         }
         return true;
      };

      /* A task chunk's windows when only the device knows its mesh workgroups:
       * mesh_launch_k turns the scan's count into each window's grid (and
       * static primitives), every window launches from its word, and an empty
       * window skips the rest of the chunk. The passes of a window run while
       * the device's count reaches them. False when a window's primitives may
       * need more passes than it records; nothing is recorded then. */
      auto MESH_WINDOWS_DEV = [&](uint32_t nwin, uint64_t meta, bool draw_args) -> bool {
         const uint64_t wbound = (uint64_t)ms_wgs * (ms_stat ? ms_per : mi->max_prims) * poly;
         if (!vs_only && wbound > (uint64_t)pass_cap * VP_MESH_PASSES)
            return false;
         /* Set ahead of the windows: an empty window skips the rest of the
          * chunk, passes included, and a later chunk relies on the state. */
         if (!vs_only && !unit_state) {
            UNIT_STATE();
            unit_state = true;
         }
         const uint32_t lmem = vp_mesh_lmem_bytes(mi);
         lmargs.emplace_back();
         gfx_mesh_launch_arg_t &la = lmargs.back();
         la = gfx_mesh_launch_arg_t{};
         la.meta = meta;
         la.windows = ms_dev + msl.windows;
         la.nwin = nwin;
         la.window = ms_wgs;
         la.grid_max = vp_stage_grid((uint32_t)nc, (uint32_t)nw, (uint32_t)nt, mi->invocations,
                                     lmem, lmem_cap, ms_wgs);
         la.static_prims = ms_stat ? ms_per : 0u;
         if (draw_args) {
            la.record = ms->record_addr;
            la.draw_count = ms->count_addr;
            la.draw_index = ms->draw_index;
            la.overflow = ms_dev + msl.overflow;
         }
         ADD(pool->k_mesh_launch, &la, sizeof la, 1u, (uint32_t)nt);
         std::vector<const vx_launch_info_t *> wl(nwin);
         std::vector<vx_launch_indirect_t *> wx(nwin);
         for (uint32_t w = 0; w < nwin; w++) {
            const uint64_t word = ms_dev + msl.windows + (uint64_t)w * sizeof(gfx_mesh_window_t);
            margs.push_back(ms_arg);
            gfx_mesh_arg_t &a = margs.back();
            a.meta = meta;
            a.first = w * ms_wgs;
            a.count = ms_wgs;
            ADDL(k_ms, &a, sizeof a, 1u, mi->invocations, lmem);
            inds.emplace_back();
            vx_launch_indirect_t &x = inds.back();
            x = vx_launch_indirect_t{};
            x.struct_size  = sizeof(x);
            x.type         = VX_STRUCT_TYPE_LAUNCH_INDIRECT;
            x.record_addr  = word + offsetof(gfx_mesh_window_t, grid);
            x.grid_word[0] = 0;
            x.grid_word[1] = VX_INDIRECT_ONE;
            x.grid_word[2] = VX_INDIRECT_ONE;
            lis.back().next = &x;
            wl[w] = &lis.back();
            wx[w] = &x;
            uint64_t count_addr;
            if (ms_stat) {
               count_addr = word + offsetof(gfx_mesh_window_t, prims);
            } else {
               if (vs_only && !ms->query_block)
                  continue;
               /* The scan and the post pass take the window's workgroups
                * from its word, ms_wgs bounding them. */
               const uint64_t cnt_addr = word + offsetof(gfx_mesh_window_t, count);
               SCANV(ms_wgs, ms_dev + msl.pcnt, ms_dev + msl.pbase, ms_dev + msl.totals,
                     GFX_QC_PRIMS_GENERATED, cnt_addr);
               if (vs_only)
                  continue;
               pargs.emplace_back();
               gfx_mesh_post_arg_t &pa = pargs.back();
               pa.live  = ms_dev + msl.live;
               pa.pcnt  = ms_dev + msl.pcnt;
               pa.pbase = ms_dev + msl.pbase;
               pa.list  = ms_dev + msl.list;
               pa.count_addr = cnt_addr;
               pa.count = ms_wgs;
               pa.pmax  = mi->max_prims;
               pa.lanes = (uint32_t)nt;
               ADD(pool->k_mesh_post, &pa, sizeof pa,
                   vp_stage_grid((uint32_t)nc, 1u, (uint32_t)nt, cta_max, 0u, 0u,
                                 (uint32_t)(((uint64_t)ms_wgs * nt + cta_max - 1u) / cta_max)),
                   cta_max);
               count_addr = ms_dev + msl.totals;
            }
            if (vs_only || !wbound)
               continue;
            const uint32_t np = (uint32_t)((wbound + pass_cap - 1u) / pass_cap);
            std::vector<size_t> at(np);
            for (uint32_t p = 0; p < np; p++) {
               at[p] = cmds.size();
               PASS(p * pass_cap, pass_cap, count_addr);
            }
            for (uint32_t p = np; p-- > 1;)
               GUARD_RANGE(at[p], count_addr, (uint32_t)((uint64_t)p * pass_cap / poly));
         }
         /* An empty window skips every command of the chunk after it. */
         for (uint32_t w = 0; w < nwin; w++) {
            size_t i = cmds.size();
            while (i-- > 0 &&
                   (cmds[i].type != VX_COMMAND_LAUNCH || cmds[i].data.launch != wl[w])) {
            }
            wx[w]->skip_count = (uint32_t)(cmds.size() - i - 1u);
         }
         return true;
      };

      /* The geometry stage over `in_prims` input primitives, in batches of
       * whole primitives, each through the front end before the next. */
      auto GS_RUN = [&](uint32_t in_prims) {
         const uint32_t in_batch = MAX2(batch / gi->invocations, 1u);
         for (uint32_t p0 = 0; p0 < in_prims; p0 += in_batch) {
            const uint32_t threads = MIN2(in_batch, in_prims - p0) * gi->invocations;
            const uint64_t xd = gx_dev ? gx_dev + (uint64_t)(p0 / in_batch) * sizeof(gfx_xfb_desc_t)
                                       : 0u;
            gargs.push_back(gs_argblk);
            gargs.back()[VP_GS_ARG_THREADS]   = threads;
            gargs.back()[VP_GS_ARG_PRIM_BASE] = p0;
            gargs.back()[VP_ARG_VS_XFB]       = xd;
            GS_LAUNCH(k_gs, gargs.back(), threads);
            if (gs_dyn) {
               SCAN(threads, xd);
               GS_LAUNCH(k_gs_post, gargs.back(), threads);
            }
            if (vs_only)
               continue;
            const uint64_t bound = (uint64_t)threads * gs_per * poly;
            if (!gs_dyn) {
               PASSES((uint32_t)bound);
            } else if (bound <= pass_cap) {
               PASS(0, (uint32_t)bound, scan_dev + gsl.totals);
            } else {
               /* More primitives may come than one pass holds, so how many
                * passes they take is read back once the scan has counted them. */
               uint32_t total = 0;
               /* A predicate that skips the batch leaves no count: none. */
               if (((pred && pred->pred_addr) || ia_guard_at != SIZE_MAX) &&
                   vx_enqueue_write(q, scanbuf, gsl.totals, &total, 4, 0, NULL, NULL)
                      != VX_SUCCESS) {
                  mesa_loge("vortexpipe: raster: geometry primitive count reset failed");
                  return false;
               }
               if (!SUBMIT() ||
                   vx_enqueue_read(q, &total, scanbuf, gsl.totals, 4, 0, NULL, NULL)
                      != VX_SUCCESS ||
                   vx_queue_finish(q, VX_TIMEOUT_INFINITE) != VX_SUCCESS) {
                  mesa_loge("vortexpipe: raster: geometry primitive count read-back failed");
                  return false;
               }
               PASSES(total * poly);
            }
         }
         return true;
      };

      for (uint32_t st = 0; st < ia_nli; ++st) {
         if (st == IA_STAGE_EMIT && ia_guard && !xfb_draw.mask)
            ia_guard_at = cmds.size();
         LAUNCH(&ia_li[st]);
      }
      if (ia_nli == 1 && ia_guard && !xfb_draw.mask)
         ia_guard_at = cmds.size();
      /* A byte-count draw's counts come first: the vertex launch, which the
       * command processor sizes from them, and setup read them. */
      pipe_bytecount_arg_t bc_arg = {};
      vx_launch_indirect_t bc_x = {};
      if (byte_count) {
         bc_arg.counter_addr = pred->count_addr;
         bc_arg.rec_addr = bc_dev;
         bc_arg.bias = pred->count_bias;
         bc_arg.stride = pred->count_stride;
         bc_arg.per = pred->count_per;
         bc_arg.bound = verts_per_instance;
         ADD(pool->k_bytecount, &bc_arg, sizeof bc_arg, 1u, 1u);
         bc_x.struct_size   = sizeof(bc_x);
         bc_x.type          = VX_STRUCT_TYPE_LAUNCH_INDIRECT;
         bc_x.record_addr   = bc_dev;
         bc_x.grid_word[0]  = offsetof(pipe_bytecount_rec_t, verts) / 4u;
         bc_x.grid_word[1]  = VX_INDIRECT_ONE;
         bc_x.grid_word[2]  = VX_INDIRECT_ONE;
         bc_x.grid_shift[0] = (uint8_t)util_logbase2(vs_block);
         vsli.next = &bc_x;
      }
      if (!ms)
         LAUNCH(&vsli);   /* stage 0: vertex shader (folded into the draw) */
      if (ia_guard && xfb_draw.mask)
         ia_guard_at = cmds.size();
      if (ms_ind) {
         if (!MESH_WINDOWS_DEV(VP_MESH_DEV_WINDOWS, ms_dev + msl.meta, true)) {
            mesa_loge("vortexpipe: raster: an indirect mesh draw's windows take too many passes");
            goto done;
         }
      } else if (ms && !ti) {
         if (!MESH_WINDOWS(ms_meta[0].meshes, ms_dev + msl.meta))
            goto done;
      } else if (ms) {
         /* The draw's task workgroups chunk by chunk, each chunk's mesh
          * workgroups placed by a scan of the grids its tasks launch -- whose
          * total the host reads back to size the windows -- unless every task
          * launches the same grid. */
         for (uint32_t c = 0; c < chunks; c++) {
            const uint64_t meta = ms_dev + msl.meta + (uint64_t)c * sizeof(gfx_mesh_meta_t);
            targs.push_back(ts_arg);
            gfx_task_arg_t &a = targs.back();
            a.meta = meta;
            a.first = c * tc_cap;
            const uint32_t lmem = (ti->shared_size + 15u) & ~15u;
            ADDL(k_ts, &a, sizeof a,
                 vp_stage_grid((uint32_t)nc, (uint32_t)nw, (uint32_t)nt, ti->invocations, lmem,
                               lmem_cap, ms_meta[c].tasks),
                 ti->invocations, lmem);
            uint32_t meshes = ms_meta[c].meshes;
            if (!ti->fanout_fixed) {
               SCANV(ms_meta[c].tasks, ms_dev + msl.tcount, ms_dev + msl.tbase,
                     meta + offsetof(gfx_mesh_meta_t, meshes), PIPE_SCAN_QC_NONE);
               const uint64_t bound = (uint64_t)ms_meta[c].tasks * ti->fanout_max;
               const uint64_t nwin = (bound + ms_wgs - 1u) / ms_wgs;
               if (cp_ind && nwin && nwin <= VP_MESH_DEV_WINDOWS &&
                   MESH_WINDOWS_DEV((uint32_t)nwin, meta, false))
                  continue;
               if (!READ32(msl.meta + (uint64_t)c * sizeof(gfx_mesh_meta_t) +
                           offsetof(gfx_mesh_meta_t, meshes), &meshes)) {
                  mesa_loge("vortexpipe: raster: mesh workgroup count read-back failed");
                  goto done;
               }
            }
            if (!MESH_WINDOWS(meshes, meta))
               goto done;
         }
      } else if (ts) {
         const uint32_t M = ts->tcs->out_verts;
         const bool dyn = !ts->static_levels;
         /* The most a patch of the draw's domain makes: every level 64. */
         uint32_t ts_most[3] = { 0, 0, 0 };
         {
            const float l64[6] = { 64.0f, 64.0f, 64.0f, 64.0f, 64.0f, 64.0f };
            const uint32_t m = ts->tes->mode;
            vp_ts_counts(GFX_TESS_MODE(GFX_TESS_MODE_DOMAIN(m), GFX_TESS_SPACING_EVEN,
                                       GFX_TESS_MODE_OUT(m)), l64, ts_most);
         }
         /* Levels only the device knows, and a full batch's most fits the
          * records and one front-end pass: the stages after the scan run over
          * the counts it leaves on the device, with no read-back -- grids the
          * command processor sizes from them, a pass that reads its count. A
          * capture or a geometry stage needs the counts on the host. */
         const bool on_dev = dyn && !gs && !gx_dev && poly == 1u && ia_vps &&
                             ia_vps->cp_indirect && util_is_power_of_two_nonzero((uint32_t)nt) &&
                             util_is_power_of_two_nonzero(T) &&
                             (uint64_t)ts_batch * ((uint64_t)ts_most[0] * ts->tes->layout.stride +
                                                   (uint64_t)ts_most[1] *
                                                      sizeof(pipe_list_entry_t)) <=
                                vp_ts_budget() &&
                             (uint64_t)ts_batch * ts_most[1] <= pass_cap;
         /* The evaluation records and the primitive list, which grow when a
          * batch whose counts come from the device needs more. */
         uint64_t tes_cap = 0, tl_cap = 0, tes_dev = 0, tl_dev = 0;
         /* The stitch kernel's CTAs, grid-strided: as many as every core holds
          * at once. */
         const uint32_t stitch_ctas = G * MAX2(cta_max / T, 1u);
         /* Threads per CTA for n threads: whole warps, the CTAs spread over
          * every core. */
         auto SPREAD = [&](uint32_t n) {
            const uint32_t per_core = (uint32_t)((n + nc - 1u) / nc);
            const uint32_t b = (per_core + (uint32_t)nt - 1u) / (uint32_t)nt * (uint32_t)nt;
            return MIN2(MAX2(b, (uint32_t)nt), cta_max);
         };
         auto ensure = [&](vx_buffer_h *b, uint32_t access, uint64_t *cap, uint64_t *addr,
                           uint64_t bytes) {
            if (bytes <= *cap)
               return true;
            if (*b)
               vx_buffer_release(*b);
            *b = NULL;
            *cap = 0;
            if (vx_buffer_create(dev, bytes, access, b) != VX_SUCCESS ||
                vx_buffer_address(*b, addr) != VX_SUCCESS)
               return false;
            *cap = bytes;
            return true;
         };
         for (uint32_t c0 = 0, bi = 0; c0 < ts->patches; c0 += ts_batch, bi++) {
            const uint32_t np = MIN2(ts_batch, ts->patches - c0);
            /* Control: CTAs of k whole patches, then one for the rest. */
            const uint32_t k = MAX2(ts->cta_patches, 1u);
            const uint32_t full = np / k, tail = np % k;
            for (uint32_t part = 0; part < 2; part++) {
               const uint32_t grid = part ? (tail ? 1u : 0u) : full;
               if (!grid)
                  continue;
               tcargs.push_back(tcs_argblk);
               tcargs.back()[VP_TCS_ARG_PATCH_BASE] = part ? full * k : 0u;
               tcargs.back()[VP_TCS_ARG_DRAW_PATCH] = c0;
               ADD(k_tcs, tcargs.back().data(), sizeof(tcs_argblk), grid, (part ? tail : k) * M);
            }
            uint32_t V = np * ts_counts[0], P = np * ts_counts[1], S = np * ts_counts[2];
            if (on_dev) {
               V = np * ts_most[0];
               P = np * ts_most[1];
               S = np * ts_most[2];
            }
            if (dyn) {
               /* Each patch's points, primitives and stitch units, ordered by a
                * device-wide scan; the totals size what follows. */
               for (uint32_t st = PIPE_SCAN_UP; st <= PIPE_SCAN_DOWN; ++st) {
                  sargs.emplace_back();
                  pipe_scan_arg_t &sa = sargs.back();
                  sa.stage = st;
                  sa.n = np;
                  sa.lanes = 3;
                  sa.chunk = (np + G - 1u) / G;
                  sa.parts = G;
                  sa.in_addr = ts_dev + tsl.counts;
                  sa.out_addr = ts_dev + tsl.offsets;
                  sa.part_addr = ts_dev + tsl.part;
                  sa.total_addr = ts_dev + tsl.totals;
                  sa.scratch_addr = ts_dev + tsl.scratch;
                  sa.query_addr = ts->query_block;
                  sa.query_sum = PIPE_SCAN_QC_NONE;
                  sa.query_lane[0] = GFX_QC_TES_INVOCATIONS | (GFX_QC_PRIMS_GENERATED << 8) |
                                     (PIPE_SCAN_QC_NONE << 16) | (PIPE_SCAN_QC_NONE << 24);
                  sa.query_lane[1] = PIPE_SCAN_QC_NONE | (GFX_QC_CLIP_INVOCATIONS << 8) |
                                     (PIPE_SCAN_QC_NONE << 16) | (PIPE_SCAN_QC_NONE << 24);
                  sa.query_lane[2] = PIPE_SCAN_QC_NONE | (GFX_QC_CLIP_PRIMITIVES << 8) |
                                     (PIPE_SCAN_QC_NONE << 16) | (PIPE_SCAN_QC_NONE << 24);
                  ADD(pool->k_scan, &sa, sizeof(sa), st == PIPE_SCAN_TOP ? 1u : G, T);
               }
               uint32_t totals[3] = { 0, 0, 0 };
               if (on_dev) {
                  /* bounds, above */
               } else if ((((pred && pred->pred_addr) || ia_guard_at != SIZE_MAX) &&
                           /* A predicate that skips the batch leaves no count: none. */
                           vx_enqueue_write(q, tsbuf, tsl.totals, totals, sizeof totals, 0,
                                            NULL, NULL) != VX_SUCCESS) ||
                          !SUBMIT() ||
                   vx_enqueue_read(q, totals, tsbuf, tsl.totals, sizeof totals, 0, NULL, NULL)
                      != VX_SUCCESS ||
                   vx_queue_finish(q, VX_TIMEOUT_INFINITE) != VX_SUCCESS) {
                  mesa_loge("vortexpipe: raster: tessellation count read-back failed");
                  goto done;
               }
               if (!on_dev) {
                  V = totals[0];
                  P = totals[1];
                  S = totals[2];
               }
            }
            /* The batch's patches in ranges whose evaluation records and list
             * fit VP_TS_BATCH_BYTES: the whole batch, unless the counts the
             * device made say it holds more, when the scan's per-patch
             * offsets cut it -- with no control stage run again. */
            const uint64_t rstride = ts->tes->layout.stride;
            auto range_bytes = [&](uint64_t v, uint64_t p) {
               return v * rstride + p * sizeof(pipe_list_entry_t);
            };
            ts_cut.assign({ 0u, np });
            ts_off.assign({ 0u, 0u, 0u });
            if (dyn && !on_dev && range_bytes(V, P) > vp_ts_budget()) {
               ts_off.resize(3 * (size_t)np + 3);
               if (vx_enqueue_read(q, ts_off.data(), tsbuf, tsl.offsets, 12ull * np, 0, NULL,
                                   NULL) != VX_SUCCESS ||
                   vx_queue_finish(q, VX_TIMEOUT_INFINITE) != VX_SUCCESS) {
                  mesa_loge("vortexpipe: raster: tessellation offset read-back failed");
                  goto done;
               }
               ts_off[3 * (size_t)np] = V;
               ts_off[3 * (size_t)np + 1] = P;
               ts_off[3 * (size_t)np + 2] = S;
               ts_cut.assign(1, 0u);
               for (uint32_t a = 0, b = 1; a < np; a = b++) {
                  const uint32_t *fa = &ts_off[3 * (size_t)a];
                  while (b < np && range_bytes(ts_off[3 * (size_t)(b + 1)] - fa[0],
                                               ts_off[3 * (size_t)(b + 1) + 1] - fa[1]) <=
                                      vp_ts_budget())
                     b++;
                  ts_cut.push_back(b);
               }
            }
            const uint32_t nr = (uint32_t)ts_cut.size() - 1u;
            /* A range's first point, primitive and stitch unit in the batch. */
            auto range_first = [&](uint32_t r, uint32_t lane) {
               return nr == 1u ? (r ? (lane == 0 ? V : lane == 1 ? P : S) : 0u)
                               : ts_off[3 * (size_t)ts_cut[r] + lane];
            };
            uint64_t rv_max = 0, rp_max = 0;
            for (uint32_t r = 0; r < nr; r++) {
               rv_max = MAX2(rv_max, (uint64_t)(range_first(r + 1, 0) - range_first(r, 0)));
               rp_max = MAX2(rp_max, (uint64_t)(range_first(r + 1, 1) - range_first(r, 1)));
            }
            /* Everything recorded before is done when the counts come from the
             * device, so the buffers can grow and the descriptor slots start
             * again; with counts known on the host each batch has its slot. */
            const bool after_read = dyn && !on_dev;
            const uint32_t slot0 = after_read ? 0u : bi;
            if (!ensure(&tesbuf, VX_MEM_READ_WRITE, &tes_cap, &tes_dev,
                        MAX2(rv_max * rstride, (uint64_t)16)) ||
                !ensure(&tlbuf, VX_MEM_READ_WRITE, &tl_cap, &tl_dev,
                        MAX2(rp_max * sizeof(pipe_list_entry_t), (uint64_t)16)) ||
                (after_read &&
                 !ensure(&tdbuf, VX_MEM_READ, &td_cap, &td_dev, nr * sizeof(gfx_tess_draw_t))) ||
                (after_read && gx_dev && !gs &&
                 !ensure(&gxbuf, VX_MEM_READ, &gx_cap, &gx_dev, nr * sizeof(gfx_xfb_desc_t)))) {
               mesa_loge("vortexpipe: raster: no device memory for tessellated primitives");
               goto done;
            }
            /* The records and list this batch's front-end passes read -- or its
             * geometry stage, which makes the front end's. */
            if (gs) {
               gs_argblk[VP_GS_ARG_VSREC]   = tes_dev;
               gs_argblk[VP_GS_ARG_VSTRIDE] = ts->tes->layout.stride;
               gs_argblk[VP_GS_ARG_IN_LIST] = tl_dev;
            } else {
               arg.vsrec_addr = tes_dev;
               arg.prim_index_addr = tl_dev;
               if (arg.view_rec_addr)
                  arg.view_rec_addr = tes_dev;
            }
            if (!gs && argblk[GFX_FS_ARG_VSREC] != tes_dev) {
               argblk[GFX_FS_ARG_VSREC] = tes_dev;
               if (fabuf)
                  VP_CHECK(vx_enqueue_write(q, fabuf, 0, argblk, sizeof(argblk), 0, NULL, NULL),
                           "vx_enqueue_write(fragargs)");
            }
            for (uint32_t r = 0; r < nr; r++) {
               const uint32_t a = ts_cut[r], rn = ts_cut[r + 1] - a;
               const uint32_t rV = range_first(r + 1, 0) - range_first(r, 0);
               const uint32_t rP = range_first(r + 1, 1) - range_first(r, 1);
               uint32_t rS = range_first(r + 1, 2) - range_first(r, 2);
               if (dyn && gs && ts->made)
                  *ts->made += rP;
               const uint64_t td_at = td_dev + (uint64_t)(slot0 + r) * sizeof(gfx_tess_draw_t);
               tdraws.emplace_back();
               gfx_tess_draw_t &td = tdraws.back();
               td = gfx_tess_draw_t{};
               td.desc_addr = dyn ? ts_dev + tsl.desc + (uint64_t)a * sizeof(gfx_tess_patch_t)
                                  : tp_dev;
               td.scan_addr = dyn ? ts_dev + tsl.offsets + 12ull * a : 0u;
               td.list_addr = tl_dev;
               td.patches = rn;
               td.desc_stride = dyn ? (uint32_t)sizeof(gfx_tess_patch_t) : 0u;
               td.points = ts_counts[0];
               td.prims = ts_counts[1];
               td.units = dyn ? rS : ts_counts[2];
               td.patch_base = c0 + a;
               td.inst_patches = ts->inst_patches;
               td.first_point = range_first(r, 0);
               td.first_prim = range_first(r, 1);
               td.first_unit = range_first(r, 2);
               td.units_addr = on_dev ? ts_dev + tsl.totals + 8u : 0u;
               VP_CHECK(vx_enqueue_write(q, tdbuf, td_at - td_dev, &td, sizeof(td), 0, NULL,
                                         NULL), "vx_enqueue_write(ts draw)");
               /* The range's control-point and patch records. */
               const uint64_t cp_at = (uint64_t)a * M * ts->tcs->layout.stride;
               const uint64_t pr_at = (uint64_t)a * ts->tcs->patch_stride;
               if (rV) {
                  teargs.push_back(tes_argblk);
                  teargs.back()[VP_TES_ARG_CPREC] += cp_at;
                  teargs.back()[VP_TES_ARG_PATCH] += pr_at;
                  teargs.back()[VP_TES_ARG_DRAW] = td_at;
                  teargs.back()[VP_TES_ARG_OUT] = tes_dev;
                  teargs.back()[VP_TES_ARG_THREADS] = rV;
                  teargs.back()[VP_TES_ARG_LIST] =
                     ts->tes->prim == MESA_PRIM_POINTS ? tl_dev : 0u;
                  teargs.back()[VP_TES_ARG_COUNT_ADDR] = on_dev ? ts_dev + tsl.totals : 0u;
                  /* One warp a CTA for the points the device counted, which
                   * the command processor spreads over the cores; or CTAs that
                   * spread the counted points across them. */
                  if (on_dev) {
                     ADD_COUNTED(k_tes, teargs.back().data(), sizeof(tes_argblk),
                                 ts_dev + tsl.totals, 0, (uint32_t)nt);
                  } else {
                     const uint32_t block = SPREAD(rV);
                     ADD(k_tes, teargs.back().data(), sizeof(tes_argblk),
                         (rV + block - 1u) / block, block);
                  }
               }
               if (gx_dev && !gs && ts->tes_xfb_io && *ts->tes_xfb_io) {
                  /* The capture, in the range's primitive order, and its
                   * commit, each moving the sizes to the other half; one
                   * thread at least, to commit an empty range. */
                  const uint64_t gx_at =
                     gx_dev + (uint64_t)(slot0 + r) * sizeof(gfx_xfb_desc_t);
                  ts_xfb.push_back(xfb_draw);
                  gfx_xfb_desc_t &xd = ts_xfb.back();
                  if (xfb_commits & 1u) {
                     xd.off_rd = xfb_draw.off_wr;
                     xd.off_wr = xfb_draw.off_rd;
                  }
                  xd.stream_prims[0] = rP;
                  xfb_commits++;
                  VP_CHECK(vx_enqueue_write(q, gxbuf, gx_at - gx_dev, &xd, sizeof(xd), 0, NULL,
                                            NULL), "vx_enqueue_write(ts xfb)");
                  teargs.push_back(tes_argblk);
                  teargs.back()[VP_TES_ARG_OUT] = tes_dev;
                  teargs.back()[VP_TES_ARG_THREADS] = rP;
                  teargs.back()[VP_TES_ARG_LIST] = tl_dev;
                  teargs.back()[VP_ARG_VS_XFB] = gx_at;
                  const uint32_t n = MAX2(rP, 1u);
                  const uint32_t block = SPREAD(n);
                  if (rS && ts->tes->prim != MESA_PRIM_POINTS)
                     ADD(pool->k_stitch, &td, sizeof(td), MIN2(stitch_ctas, (rS + T - 1u) / T), T);
                  ADD(*ts->tes_xfb_io, teargs.back().data(), sizeof(tes_argblk),
                      (n + block - 1u) / block, block);
                  rS = 0;
               }
               if ((vs_only && !gs) || !rP)
                  continue;
               if (rS && on_dev)
                  ADD_COUNTED(pool->k_stitch, &td, sizeof(td), ts_dev + tsl.totals, 2, T);
               else if (rS)
                  ADD(pool->k_stitch, &td, sizeof(td), MIN2(stitch_ctas, (rS + T - 1u) / T), T);
               if (gs) {
                  if (!GS_RUN(rP))
                     goto done;
               } else if (on_dev) {
                  PASS(0, rP, ts_dev + tsl.totals + 4u);
               } else {
                  PASSES(rP * poly);
               }
            }
         }
      } else if (!gs) {
         if (byte_count && !vs_only)
            PASS(0, num_tris, bc_dev + offsetof(pipe_bytecount_rec_t, prims));
         else if (!vs_only)
            PASSES(num_tris);
      } else if (!GS_RUN(gs->in_prims)) {
         goto done;
      }

      if (geom_err) {
         mesa_loge("vortexpipe: raster: no device memory for a geometry front-end pass");
         goto done;
      }

      GUARD();

      /* Submit the whole draw as ONE device-orchestrated command: the CP
       * expands the resident descriptor and sequences setup→bin→
       * FF-config→FS on-device, draining each stage with no host round-trip. */
      if (!cmds.empty())
         VP_CHECK(vx_enqueue_draw(q, cmds.data(), (uint32_t)cmds.size(),
                                  0, NULL, NULL), "vx_enqueue_draw");

      /* Bring every written mirrored range home (an imported one is the host
       * memory already). Enqueued after the draw and before the finish so the
       * copy rides the same submission, and so a later draw uploading the same
       * resource starts from the bytes this one produced. */
      for (uint32_t i = 0; i < n_wb; i++) {
         VP_CHECK(vx_enqueue_read(q, (void *)(uintptr_t)wb[i].host, wb[i].buf,
                                  wb[i].off, wb[i].size, 0, NULL, NULL),
                  "vx_enqueue_read(desc)");
         VP_XFER_ADD(down_bytes, wb[i].size);
      }
      if (!vp_bda_enqueue_readback(q, &bda))
         goto done;

      /* The render lands in the resident colour buffer (color_dev); the caller
       * syncs it back to the framebuffer resource at present / pass end. No
       * per-draw colour readback. */
      VP_CHECK(vp_queue_finish(q), "vx_queue_finish");
      if (byte_count) {
         pipe_bytecount_rec_t rec = {};
         VP_CHECK(vx_enqueue_read(q, &rec, vsbuf, bc_off, sizeof rec, 0, NULL, NULL),
                  "vx_enqueue_read(byte count)");
         VP_CHECK(vp_queue_finish(q), "vx_queue_finish");
         pred->count_out[0] = rec.verts;
         pred->count_out[1] = rec.left;
      }
      if (ms_ind && ms->overflow_first) {
         uint32_t over = 0;
         VP_CHECK(vx_enqueue_read(q, &over, msbuf, msl.overflow, 4, 0, NULL, NULL),
                  "vx_enqueue_read(mesh overflow)");
         VP_CHECK(vp_queue_finish(q), "vx_queue_finish");
         *ms->overflow_first = over ? VP_MESH_DEV_WINDOWS * ms_wgs : 0u;
      }
      if (!vp_bda_writeback(q, &bda))
         goto done;
      for (uint32_t i = 0; i < n_wr; i++)
         vp_screen_tex_mirror_stale(screen, (const void *)(uintptr_t)wr[i].host, wr[i].size);
      vp_bda_written(screen, &bda);
      ok = true;
      if (xfb && xfb->mask && xfb->commits)
         *xfb->commits = ts && !gs ? xfb_commits : gs ? (uint32_t)gs_xfb.size() : 1u;
   }

done:
   /* the front-end working set, code modules and colour/depth/texture buffers
    * are resident (pool- / context-cached) and persist across draws; the
    * vertex-input and FS-resource buffers are now resident too (borrowed from
    * the screen), so only the per-draw VS-output and staging buffers are
    * released here. */
   /* Release drains the queue: every write it holds runs before the staging it
    * reads -- this function's, the BVH uploads', the descriptor heaps' -- is
    * freed below, on the error paths as on the finished one. */
   if (q)
      vx_queue_release(q);
   vp_as_end(asc);
   vp_bda_release(&bda);
   if (tbuf) vx_buffer_release(tbuf);
   if (vsbuf) vx_buffer_release(vsbuf);
   if (gsbuf) vx_buffer_release(gsbuf);
   if (plbuf) vx_buffer_release(plbuf);
   if (scanbuf) vx_buffer_release(scanbuf);
   if (gxbuf) vx_buffer_release(gxbuf);
   if (fabuf) vx_buffer_release(fabuf);
   if (ia_user_buf) vx_buffer_release(ia_user_buf);
   if (fs_desc_buf) vx_buffer_release(fs_desc_buf);
   for (vx_buffer_h b : fs_cbuf_bufs)
      if (b) vx_buffer_release(b);
   for (uint8_t *s : fs_desc_stage)
      if (s) free(s);
   for (vx_buffer_h b : fs_heap_bufs)
      if (b) vx_buffer_release(b);
   for (void *h : fs_heap_stage)
      free(h);
   if (fs_pair_buf) vx_buffer_release(fs_pair_buf);
   free(fs_pair_stage);
   if (fs_partner_buf) vx_buffer_release(fs_partner_buf);
   free(fs_partner_stage);
   vp_stage_bufs_release(&vs_bufs);
   vp_stage_bufs_release(&gs_bufs);
   vp_stage_bufs_release(&tcs_bufs);
   vp_stage_bufs_release(&tes_bufs);
   if (tsbuf) vx_buffer_release(tsbuf);
   if (tesbuf) vx_buffer_release(tesbuf);
   if (tlbuf) vx_buffer_release(tlbuf);
   if (tdbuf) vx_buffer_release(tdbuf);
   if (tpbuf) vx_buffer_release(tpbuf);
   if (mrtbuf) vx_buffer_release(mrtbuf);
   return ok;
}
