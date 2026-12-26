/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_raster -- drive the Vortex hardware RASTER unit.
 *
 * Triangle setup + binning (graphics::Binning) turn the VS-transformed
 * vertices into the tile + primitive buffers the RASTER unit walks;
 * the RASTER DCRs are programmed and the fragment-shader kernel is
 * dispatched. The C++ implementation links the Vortex `graphics`
 * library; the interface here is plain C for the rest of vortexpipe.
 */

#ifndef VP_RASTER_H
#define VP_RASTER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "vortex2.h"

struct vp_dev_args;
struct pipe_screen;
#include "VX_types.h"            /* VX_TEX_LOD_MAX */
#include "vp_nir_to_llvm.h"      /* struct vp_vs_layout */
#include "gfx_fs_desc_abi.h"     /* GFX_FS_DESC_SLOTS */
#include "gfx_sw_abi.h"          /* gfx_sw_texstate_t */
#include "gfx_frontend_abi.h"    /* blit_arg_t, blit_raw_arg_t, clear_arg_t, texel_copy_arg_t */
#include "vp_launch.h"           /* struct vp_tex_heap */

#ifdef __cplusplus
extern "C" {
#endif

/* Fragment-shader constant buffers: for each lavapipe fragment
 * constant-buffer index i (0 = push constants, 1 = descriptor set-0 blob,
 * …) the host pointer + byte size of its contents, or {NULL,0} if unbound.
 * vp_raster_draw uploads each to device memory and builds the resident FS
 * descriptor table (i64[VP_DESC_TABLE_SLOTS], the device base addresses first) the
 * fragment kernel reads via load_ubo / load_push_constant / load_ssbo. A
 * NULL vp_fs_consts* is the descriptor-free draw (an all-zero table). */
struct vp_fs_consts {
   const void *data[GFX_FS_DESC_SLOTS];
   uint32_t    size[GFX_FS_DESC_SLOTS];
   /* descriptors living inside the descriptor blobs in data[] (their
    * byte offsets + kinds from vp_scan_descriptors). vp_raster relocates each
    * buffer descriptor's lp_jit_buffer.ptr host->device so the FS's UBO/SSBO
    * dereference resolves on device. NULL/0 = no descriptors (push-only). */
   const struct vp_desc *descs;
   uint32_t              num_descs;
   /* Per blob: the bindless SW-sampler descriptors of its sampled images, for a
    * fragment shader that samples more than one texture (count 0 otherwise). */
   struct vp_tex_heap    heap[GFX_FS_DESC_SLOTS];
   /* The stage's (texture, separate sampler) pairs' SW-sampler descriptors, in
    * vp_nir_tex_pairs order, for descriptor-table slot VP_DESC_SLOT_TEXPAIR. */
   const gfx_sw_texstate_t *pairs;
   uint32_t              num_pairs;
   /* Its partner tables, for descriptor-table slot VP_DESC_SLOT_PARTNER. */
   struct vp_tex_partners partners;
   /* The stage translates host addresses at run time (vp_nir_uses_addr_table),
    * so the draw hands it the translation table (VP_DESC_SLOT_BDA). */
   bool                  uses_addr_table;
};

/* The vertex-buffer geometry feeding the VS stage (defined in vp_launch.h). */
struct vp_vertex_input;

/* The app's scissor rect, in window space, already intersected with nothing:
 * vp_raster_draw intersects it with the viewport's screen rect. minx==maxx or
 * miny==maxy is an empty rect and paints nothing. */
struct vp_scissor_rect {
   unsigned minx, miny, maxx, maxy;
};

/* One viewport slot of a draw: its transform (screen = ndc*scale + bias; a
 * negative sy is the Vulkan y-flip), its depth range, and the scissor that
 * applies to it when `scissor` is set. */
struct vp_viewport {
   float sx, tx, sy, ty;
   float min_z, max_z;
   bool  scissor;
   struct vp_scissor_rect sc;
};

/* A draw's viewport array, as many slots as its primitives may select by
 * gl_ViewportIndex (one when the vertex shader does not write it), and the last
 * framebuffer layer, which a primitive's gl_Layer is clamped to. */
struct vp_viewports {
   uint32_t count;
   struct vp_viewport vp[SETUP_MAX_VIEWPORTS];
   uint32_t layer_max;
};

/* Persistent front-end working set: the binning pipeline's resident
 * buffer set, laid out once over VX_MEM_PHYS and reused across the frame's
 * draws (grown on demand) instead of allocated per draw. Owned by the
 * context; opaque to the rest of vortexpipe. */
struct vp_raster_pool;
struct vp_raster_pool *vp_raster_pool_create(void);
void                   vp_raster_pool_destroy(struct vp_raster_pool *pool);

/* Release the front end shared by every context of `dev`; at device teardown. */
void vp_raster_frontend_release(vx_device_h dev);

/* The format the fixed-function merger is programmed with for an attachment it
 * stores. An sRGB attachment it does not blend arrives already encoded by the
 * shader, and an integer one packed into the byte format of its texel width, so
 * both store as plain bytes: a passthrough blend carries them exactly and the
 * logic op is bitwise. (A blended sRGB attachment on a merger that converts sRGB
 * keeps its format; see vp_om_params::srgb_merge_mask.) */
static inline uint32_t
vp_om_ff_store_format(uint32_t f)
{
   switch (f) {
   case VX_OM_COLOR_FORMAT_SRGB8A8:
      return VX_OM_COLOR_FORMAT_A8R8G8B8;
   case VX_OM_COLOR_FORMAT_R8UI:
   case VX_OM_COLOR_FORMAT_R8I:
      return VX_OM_COLOR_FORMAT_R8;
   case VX_OM_COLOR_FORMAT_RG8UI:
   case VX_OM_COLOR_FORMAT_RG8I:
   case VX_OM_COLOR_FORMAT_R16UI:
   case VX_OM_COLOR_FORMAT_R16I:
      return VX_OM_COLOR_FORMAT_RG8;
   case VX_OM_COLOR_FORMAT_RGBA8UI:
   case VX_OM_COLOR_FORMAT_RGBA8I:
   case VX_OM_COLOR_FORMAT_RG16UI:
   case VX_OM_COLOR_FORMAT_RG16I:
   case VX_OM_COLOR_FORMAT_R32UI:
   case VX_OM_COLOR_FORMAT_R32I:
   case VX_OM_COLOR_FORMAT_RGB10A2UI:
      return VX_OM_COLOR_FORMAT_A8R8G8B8;
   default:
      return f;
   }
}

/* An integer attachment the fixed-function merger stores (at most 32 bits). */
static inline bool
vp_om_ff_int_format(uint32_t f)
{
   return f >= VX_OM_COLOR_FORMAT_R8UI && vp_om_ff_store_format(f) != f;
}

/* An integer attachment's writemask (RGBA bits) as the merger's byte mask over
 * the packed word: each channel enables the bytes it occupies, and the one- and
 * two-byte formats sit where R8 and RG8 keep their red and green. */
static inline uint32_t
vp_om_ff_int_writemask(uint32_t f, uint32_t m)
{
   switch (f) {
   case VX_OM_COLOR_FORMAT_R8UI:
   case VX_OM_COLOR_FORMAT_R8I:
      return (m & 0x1u) << 2;
   case VX_OM_COLOR_FORMAT_RG8UI:
   case VX_OM_COLOR_FORMAT_RG8I:
      return ((m & 0x1u) << 2) | (m & 0x2u);
   case VX_OM_COLOR_FORMAT_R16UI:
   case VX_OM_COLOR_FORMAT_R16I:
      return (m & 0x1u) ? 0x6u : 0x0u;
   case VX_OM_COLOR_FORMAT_RG16UI:
   case VX_OM_COLOR_FORMAT_RG16I:
      return ((m & 0x1u) ? 0x3u : 0x0u) | ((m & 0x2u) ? 0xcu : 0x0u);
   case VX_OM_COLOR_FORMAT_R32UI:
   case VX_OM_COLOR_FORMAT_R32I:
      return (m & 0x1u) ? 0xfu : 0x0u;
   case VX_OM_COLOR_FORMAT_RGB10A2UI:
      return (m & 0xfu) ? 0xfu : 0x0u;
   default:
      return m & 0xfu;
   }
}

/* Output-merger state for a draw -- the Gallium depth-stencil + blend
 * state, translated to the Vortex OM encoding (see vp_context.c). */
struct vp_om_params {
   /* Samples per pixel for the pass. 1 keeps every multisample path out of the
    * way; above 1 each attachment holds one image per sample, its sample stride
    * apart. */
   uint32_t samples;
   /* The colour and depth/stencil attachments as the merger addresses them:
    * bytes per row, and bytes between sample images. */
   uint32_t color_pitch, color_sample_stride;
   uint32_t depth_pitch, depth_sample_stride;
   /* A layered draw (layers > 1) renders every layer in one pass: bytes
    * between each attachment's layers for the software merger, and the rows
    * one layer spans on the fixed-function merger, which sees the layers
    * stacked as one tall target (GFX_FS_ARG_LAYER_ROWS). */
   uint32_t layers;
   uint32_t color_layer_stride, depth_layer_stride;
   uint32_t layer_rows;
   /* A sparse attachment stored in tiles, which only the software merger
    * addresses: its tile shape (0 for rows) and width in blocks. */
   uint32_t color_tiles, color_tiles_w;
   uint32_t depth_tiles, depth_tiles_w;
   bool     depth_test;
   uint32_t depth_func;     /* VX_OM_DEPTH_FUNC_* */
   bool     depth_write;
   uint32_t blend_mode;     /* VX_DCR_OM_BLEND_MODE packed word */
   uint32_t blend_func;     /* VX_DCR_OM_BLEND_FUNC packed word */
   uint32_t colormask;      /* VX_DCR_OM_CBUF_WRITEMASK */
   /* Two-sided stencil and the blend constant, already packed as the DCRs
    * encode them: front in bits 15:0, back in bits 31:16. */
   uint32_t stencil_func;
   uint32_t stencil_fail;
   uint32_t stencil_zfail;
   uint32_t stencil_zpass;
   uint32_t stencil_ref;
   uint32_t stencil_mask;
   uint32_t stencil_writemask;
   uint32_t blend_const;    /* ARGB8888 constant-colour blend operand */
   float    blend_constf[4];/* the same constant unclamped, RGBA, for float blending */
   uint32_t logic_op;       /* VX_OM_LOGIC_OP_* */
   /* Colour attachment storage, for the software merger: how a texel is encoded
    * and how wide it is. The fixed-function merger has no format register and
    * writes A8R8G8B8 at four bytes, so anything else must have been routed to
    * software before it gets here. */
   uint32_t color_format;   /* VX_OM_COLOR_FORMAT_* */
   uint32_t color_bpp;      /* bytes per colour texel */
   /* The SRGB8A8 attachments, one bit per render target, the fixed-function
    * merger converts itself (decode on the read, encode on the write) because
    * it blends them; the others reach it encoded by the shader and store as
    * plain bytes. Set only on a merger with VX_ISA_EXT_OM_SRGB. */
   uint8_t  srgb_merge_mask;
   bool     earlyz_safe;    /* the rasterizer may cull provably-occluded quads */
   /* The depth/stencil attachment's VX_OM_DEPTH_FORMAT_*, stored as the API
    * defines it: D24S8 (Z24_UNORM_S8_UINT and X8_D24), D16, D32F, D32FS8 or
    * S8. */
   uint32_t depth_format;
   /* The shader declares early fragment tests: the depth/stencil state above is
    * tested by its wrapper ahead of the shader, not by the merger. */
   bool     early_tests;
   /* The stencil reference is each fragment's export, not stencil_ref. */
   bool     stencil_export;
};

/* The fragment stage's depth bounds for one viewport (GFX_FS_ARG_ZKILL, _ZCLAMP,
 * _ZCLAMPF; one GFX_FS_ARG_ZTABLE entry): raw depth-plane bounds in window z
 * Q7.24 -- outside zkill a fragment is dropped, and its depth is clamped into
 * zclamp -- and a float target's clamp in window depth, +-inf when off. */
struct vp_zbounds {
   int32_t  zkill_lo, zkill_hi;
   int32_t  zclamp_lo, zclamp_hi;
   float    zclampf_lo, zclampf_hi;
};

/* Rasterizer state for a draw, as setup and the fragment wrapper consume it. */
struct vp_rast_state {
   uint32_t cull_mode;          /* SETUP_CULL_* (0 = none / two-sided) */
   uint32_t front_face;         /* SETUP_FRONT_*: which winding is front */
   bool     halfz;              /* clip z in [0,w] (Vulkan), else [-w,w] */
   bool     near_clip_off;      /* the near plane does not clip */
   setup_depth_bias_t depth_bias;
   /* Viewport 0's depth bounds, and every viewport's when the draw's viewports
    * map different depth ranges (zslots > 0). */
   struct vp_zbounds z;
   struct vp_zbounds zslot[SETUP_MAX_VIEWPORTS];
   uint32_t zslots;
   uint32_t provoke;            /* record a flat input reads: 0 or 2 */
   uint32_t prim_type;          /* SETUP_PRIM_* the draw's vertices make */
   bool     adjacency;          /* the vertices come in adjacency groups (4 or 6) */
   uint32_t line_mode;          /* SETUP_LINE_* */
   uint32_t poly_front, poly_back; /* SETUP_POLY_* by facing, for SETUP_PRIM_POLYGON */
   float    line_width, point_size, point_size_max;
   bool     stipple_strip;       /* the lines are one stippled strip's segments */
   uint32_t rast;               /* GFX_FS_RAST_PACK: stipple, smoothing, centre */
   uint32_t sample_mask;        /* the pipeline's sample mask (GFX_FS_ARG_SMASK) */
   uint64_t query_block;        /* query counters to count into, 0 = none (GFX_FS_ARG_QUERY) */
   bool     occ_count;          /* the OM counts passing fragments (VX_DCR_OM_OCC_CTRL) */
};

/* Per-attachment output-merger state for a draw targeting >1 colour
 * attachment. num_color <= 1 (or a NULL pointer) selects the single-RT fast
 * path (the FF/SW OM writes one attachment via `om` + color_dev). num_color > 1
 * routes the FS to gfx_om_fragment_mrt_sw with a resident gfx_sw_omcolor_t[]:
 * one shared depth/stencil op (from `om`) then a per-attachment blend + colour
 * write. Requires the FS to be compiled for SW OM (sw_om). */
struct vp_mrt_params {
   uint32_t num_color;                       /* colour attachments (>1 => MRT) */
   uint64_t color_dev[GFX_OM_MAX_RT];        /* per-attachment device base */
   uint32_t pitch[GFX_OM_MAX_RT];            /* per-attachment row stride (bytes) */
   uint32_t sample_stride[GFX_OM_MAX_RT];    /* bytes between its sample images */
   uint32_t layer_stride[GFX_OM_MAX_RT];     /* bytes between its layers */
   uint32_t tiles[GFX_OM_MAX_RT];            /* a tiled sparse attachment's shape */
   uint32_t tiles_w[GFX_OM_MAX_RT];          /* ... and width in blocks */
   uint32_t blend_mode[GFX_OM_MAX_RT];       /* VX_DCR_OM_BLEND_MODE packed word */
   uint32_t blend_func[GFX_OM_MAX_RT];       /* VX_DCR_OM_BLEND_FUNC packed word */
   uint32_t colormask[GFX_OM_MAX_RT];        /* VX_DCR_OM_CBUF_WRITEMASK (RGBA) */
   /* The pipeline-wide blend constant, permuted into each attachment's channel
    * order. One source value, but the targets need not agree on the order. */
   uint32_t blend_const[GFX_OM_MAX_RT];      /* ARGB8888 constant-colour operand */
   /* Per-attachment storage format: every render target carries its own merger
    * state, so a set may mix formats, texel widths and channel orders. The
    * texel width is not carried -- the merger derives it from the format, and
    * the row stride it needs is already in pitch[]. */
   uint32_t color_format[GFX_OM_MAX_RT];     /* VX_OM_COLOR_FORMAT_* */
};

/* The texture bound to one TEX stage for a draw -- mip 0 dims + the sampler's
 * filter/wrap. The texels themselves are uploaded + kept device-resident by the
 * caller (vp_context texture residency) and passed to vp_raster_draw as a device
 * address; num_tex == 0 means an untextured draw. */
struct vp_tex_params {
   uint32_t    width;
   uint32_t    height;
   uint32_t    filter;      /* VX_TEX_FILTER_* -- the mag tap */
   uint32_t    min_filter;  /* VX_TEX_FILTER_* -- the min (minification) tap */
   uint32_t    wrap_u;      /* VX_TEX_WRAP_* */
   uint32_t    wrap_v;
   bool        mip_enable;  /* sampler has a mip chain (else FS forces LOD 0) */
   bool        mip_linear;  /* mip mode LINEAR (trilinear) rather than nearest */
   uint32_t    mip_off[VX_TEX_LOD_MAX + 1];  /* per-LOD byte offset from base */
   uint32_t    compare_func;  /* shadow compare op (VX_OM_DEPTH_FUNC_*); 0 => none */
   uint32_t    format;      /* VX_TEX_FORMAT_* (depth formats for shadow); 0 => A8R8G8B8 */
   uint32_t    swizzle;     /* view component map: r|g<<3|b<<6|a<<9 (0..3=RGBA, 4=0, 5=1) */
   uint32_t    row_pitch[VX_TEX_LOD_MAX + 1];   /* per-LOD bytes between rows (or block rows) */
   uint32_t    slice_pitch[VX_TEX_LOD_MAX + 1]; /* per-LOD bytes between layers / 3D slices */
   uint32_t    min_lod;     /* sampler LOD clamp lower bound, Q(VX_TEX_LOD_FRAC_BITS) */
   uint32_t    max_lod;     /* sampler LOD clamp upper bound, Q(VX_TEX_LOD_FRAC_BITS) */
   int32_t     lod_bias;    /* sampler LOD bias, signed Q(VX_TEX_LOD_FRAC_BITS) */
   uint32_t    depth;       /* 3D: base-level slice count; arrays: layer count; 0 otherwise */
   bool        is_3d;       /* depth counts 3D slices (minified per level), not layers */
   uint32_t    wrap_w;      /* VX_TEX_WRAP_* for the 3D depth (r) axis */
   uint32_t    border;      /* CLAMP_TO_BORDER colour, ARGB8888 */
   uint32_t    reduction;   /* VX_TEX_REDUCTION_* */
   bool        unnormalized; /* coordinates are in texels */
   bool        seamless;     /* cube filtering crosses face edges */
   uint32_t    aniso;        /* maxAnisotropy; 0 or 1 => isotropic */
   uint32_t    samples;      /* a multisample image's samples; 0 otherwise */
   uint32_t    sample_stride; /* bytes between its sample planes */
   uint32_t    border_t[4]; /* border colour R,G,B,A: float bits, or integers */
   uint32_t    levels;      /* mip levels the view exposes */
   /* The stage samples a null descriptor (robustness2 nullDescriptor): no view
    * at all. vp_raster_draw points it at a zeroed texel and gives it no levels,
    * as vp_null_texstate does a null bindless slot, so every read, size and
    * sample-count query of it answers 0. */
   bool        null_view;
   /* TEX format extension: the class the TEX unit samples this texture in
    * (gfx_tex::TEX_FMT_CLASS_*, 0 = not by the extension: the FF set, a pack,
    * or the software sampler) and the VX_DCR_TEX_LAYOUT reproducing its pitches. */
   uint32_t    hw_class;
   uint32_t    hw_layout;
   /* A sparse texture's residency, origin and tiles (gfx_sw_texstate_t::sparse);
    * bitmap 0 for any other. */
   gfx_sparse_t sparse;
};

/* Transform feedback for a capturing draw: the buffers the vertex kernel
 * captures into and the filled sizes it starts from (gfx_xfb_desc_t is what
 * the kernel reads). */
struct vp_xfb_params {
   uint32_t    mask;            /* buffers captured into */
   const void *host[4];         /* host bytes of each bound range */
   uint32_t    size[4];         /* bytes in each */
   uint32_t    per;             /* vertices per primitive: 1, 2 or 3 */
   uint32_t    group;           /* records per primitive: per, or 4 or 6 with adjacency */
   uint32_t    stride[4];       /* bytes per captured vertex in each buffer */
   uint32_t    buffer_stream[4];/* the vertex stream each buffer captures */
   uint32_t    streams;         /* the streams captured */
   uint64_t    query_block;     /* GFX_QC_* block to count into, 0 = none */
   /* The context's filled sizes, uint32_t[2][4]: the draw reads half `parity`
    * and writes the other. With `upload` set, `sizes` -- relayed from the host
    * since the last device draw -- go into the half read first. */
   vx_buffer_h state;
   uint32_t    parity;
   bool        upload;
   uint32_t    sizes[4];
   /* Set by a draw that captured: how many times it moved the sizes to the
    * other half. */
   uint32_t   *commits;
};

/* A draw's geometry stage: the kernel the vertex stage feeds and the front end
 * reads from, with what the draw tells it. */
struct vp_gs_params {
   const void  *vxbin;
   size_t       vxbin_size;
   vx_module_h *module_io;
   vx_kernel_h *kernel_io;
   vx_kernel_h *post_io;      /* gs_post, for counts that are not static */
   const struct vp_gs_info *info;
   uint32_t     in_prims;     /* input primitives of the draw, every instance */
   uint32_t     inst_prims;   /* input primitives per instance, 0 = one instance */
   uint64_t     inputs;       /* VP_GS_INPUTS_PACK of the vertex records */
   /* The query counters the stage's run-time counts are added to, 0 = none.
    * Each view of a multiview pass is a draw of its own and counts. */
   uint64_t     query_block;
   const struct vp_fs_consts *consts;
};

/* A draw's tessellation stages: the control and evaluation kernels between the
 * vertex kernel and the front end, with what the draw tells them. */
struct vp_ts_params {
   const void  *tcs_vxbin;
   size_t       tcs_vxbin_size;
   vx_module_h *tcs_module_io;
   vx_kernel_h *tcs_kernel_io;
   const void  *tes_vxbin;
   size_t       tes_vxbin_size;
   vx_module_h *tes_module_io;
   vx_kernel_h *tes_kernel_io;
   vx_kernel_h *tes_xfb_io;      /* the evaluation module's tes_xfb, when it captures */
   const struct vp_tcs_info *tcs;
   const struct vp_tes_info *tes;
   uint32_t     in_verts;      /* control points per input patch */
   uint32_t     patches;       /* patches of the draw, every instance */
   uint32_t     inst_patches;  /* patches per instance, 0 = one instance */
   uint32_t     cta_patches;   /* whole patches a control CTA holds */
   uint64_t     tcs_inputs;    /* VP_GS_INPUTS_PACK of the vertex records */
   uint64_t     tes_inputs;    /* ... and of the control-point records */
   /* Levels every patch shares (vp_tcs_info::static_levels): processed on the
    * host, so the batch needs no epilogue, no scan and no read-back. */
   bool         static_levels;
   /* The query counters the device's counts are added to, 0 = none. */
   uint64_t     query_block;
   const struct vp_fs_consts *tcs_consts;
   const struct vp_fs_consts *tes_consts;
   /* Added to by a draw whose levels only the device knows and a geometry
    * stage follows: the primitives the tessellator made, which the host
    * counts the geometry stage's invocations from. */
   uint64_t    *made;
};

/* A patch's domain points, primitives and stitch units, as the tessellator
 * makes them from levels outer[4], inner[2] for GFX_TESS_MODE `mode`. */
void vp_ts_counts(uint32_t mode, const float *levels, uint32_t counts[3]);

/* Whether one input primitive's geometry threads fit a batch of the draw. */
bool vp_gs_batch_fits(const struct vp_gs_info *gi, uint32_t stride);

/* A draw's input assembly (gfx_ia_t) as the host issues it. The device reads
 * the application's index buffer where it lives -- `index_host` is its bytes,
 * resident with the draw -- and assembles the primitives from it: a draw with
 * a restart index finds its runs on the device too, and counts its primitives
 * into `query_block` there, since only the device knows how many there are.
 * Memory the application owns outside any allocation (`index_user`) is copied
 * into a buffer of the draw's as it stands. */
struct vp_ia_params {
   const void *index_host;      /* the bound index buffer, NULL when not indexed */
   uint32_t    index_bytes;     /* its size */
   bool        index_user;
   uint32_t    index_size;      /* bytes per index, 0 when not indexed */
   uint32_t    first;           /* the draw's first index */
   uint32_t    count;           /* its index positions */
   int32_t     base_vertex;
   uint32_t    topology;        /* GFX_IA_* */
   uint32_t    per;             /* vertices per primitive, adjacent ones included */
   bool        restart;
   uint32_t    restart_index;
   uint32_t    prims;           /* primitives per instance; with restart, the bound */
   uint64_t    query_block;     /* with restart: GFX_QC_* counters, 0 = none */
   uint32_t    query_scale;     /* draws each primitive counts for */
   bool        query_xfb;       /* and as needed by a stream query */
   uint32_t    gs_invocations;  /* a geometry stage's per primitive, 0 = none */
   bool        tess;            /* the primitives are patches, the control stage's */
};

/* A mesh draw's task and mesh stages: the kernels that make the primitives the
 * front end reads, in place of the vertex stage, with what the draw tells
 * them. */
struct vp_mesh_params {
   const struct vp_mesh_info *ms, *ts;   /* ts NULL without a task stage */
   const void  *ms_vxbin, *ts_vxbin;
   size_t       ms_vxbin_size, ts_vxbin_size;
   vx_module_h *ms_module_io, *ts_module_io;
   vx_kernel_h *ms_kernel_io, *ts_kernel_io;
   const struct vp_fs_consts *ms_consts, *ts_consts;
   uint32_t     grid[3];       /* the draw's workgroup grid, of tasks or of meshes */
   /* The query counters the run-time counts are added to, 0 = none: a layered
    * draw's replays after the first count nothing again. */
   uint64_t     query_block;
   /* Added to for each count the host reads back to size what follows. */
   unsigned    *host_reads;
   /* An indirect draw without a task stage, its grid left on the device: the
    * command's uint32[3] grid at record_addr (grid above is unused), the count
    * buffer's word at count_addr (0 = none) and the command's index. The
    * windows recorded hold a bound of its workgroups: past them,
    * *overflow_first is the first workgroup left, which the caller draws as a
    * continuation (first_mesh), and 0 otherwise. */
   uint64_t     record_addr, count_addr;
   uint32_t     draw_index;
   uint32_t    *overflow_first;
   uint32_t     first_mesh;
};

/* Whether one mesh workgroup's records and list entries fit the memory a window
 * of them may hold. */
bool vp_mesh_workgroup_fits(const struct vp_mesh_info *mi);

/* Local memory a mesh workgroup takes: its shader's and its stage kernel's. */
uint32_t vp_mesh_lmem_bytes(const struct vp_mesh_info *mi);

/* Build the resident SW-sampler descriptor for a texture whose (rebased) chain
 * lives at device address `tex_dev`. */
void vp_texstate_fill(gfx_sw_texstate_t *ts, uint64_t tex_dev,
                      const struct vp_tex_params *tex);

/* Run the WHOLE draw as one device-orchestrated command: the vertex shader
 * `vs_vxbin` is stage 0 of the draw program (linked at VP_STARTUP_VS so it
 * co-resides with the FS + front end), so its transformed output is consumed
 * by the on-device front end (setup_k) with no host round-trip — the VS no
 * longer runs as a separate host-blocking launch. The hardware RASTER unit
 * walks the binned primitives and `fs_vxbin` shades them; the OM unit
 * depth-tests, blends and writes the colour buffer.
 *
 *   vs_vxbin      the compiled vertex shader; launched as stage 0, one thread
 *                 per vertex, writing layout->stride-byte records setup_k
 *                 consumes. VS->setup->bin->FF->FS is one OP_DRAW.
 *   vertex_count  vertices the VS shades per instance: per primitive, as
 *                 assembled (3 per triangle); with restart, for the bound.
 *   layout        VS output record layout (stride + slots) for setup_k and the FS.
 *   vin           vertex-buffer geometry the VS fetches inputs from, or NULL
 *                 for a self-contained VS (gl_VertexIndex only).
 *   ia            the draw's input assembly, or NULL for a list draw without
 *                 an index buffer, whose vertex is its position.
 *   color         a width*height R8G8B8A8 host buffer -- on entry the
 *                 cleared framebuffer, on return the rendered image.
 *   om            depth/blend state for the OM unit.
 *   tex           the texture bound to TEX stage 0, or NULL for an
 *                 untextured draw.
 *   rs            rasterizer state: face cull, clip-z convention, depth clamp,
 *                 bias and clipping, provoking vertex.
 *   view_index    gl_ViewIndex of this draw (the multiview view, else 0).
 *   draw_id       gl_DrawID of this draw within its multi-draw or indirect command.
 *   first_vertex_param  gl_BaseVertex: firstVertex, or vertexOffset when indexed.
 *   vps           the viewport array and its scissors; setup selects a slot
 *                 per primitive and confines it to the slot's rectangle.
 *   xfb           the transform feedback the vertex stage captures, or NULL
 *                 when the draw captures nothing.
 *   gs            the geometry stage, or NULL. With one, the vertex records
 *                 feed it rather than setup, and `layout` describes the vertex
 *                 kernel's records; setup and the fragment stage read the
 *                 geometry stage's (gs->info->layout) through its primitive
 *                 list.
 *   ms            a mesh draw's task and mesh stages, or NULL. With them there
 *                 is no vertex stage (vs_vxbin NULL): setup and the fragment
 *                 stage read the mesh stage's records, laid out as
 *                 ms->ms->layout says, through the list it makes.
 *
 * A draw no primitive of which can reach the rasterizer -- rasterizer discard,
 * or both faces culled -- still runs its vertex shader for its side effects:
 * memory stores and transform feedback. With fs_vxbin NULL the batch is that
 * vertex launch alone; the front end, the fixed-function state and the fragment
 * launch are left out, and the colour, depth, texture, OM and MRT arguments are
 * unused.
 *
 * Returns true on success; false leaves `color` untouched so the
 * caller can fall back. */
/* The VS/FS module + kernel handles are cached across draws via the *_io
 * pointers (the caller's CSO-resident slots): NULL on first use → loaded from
 * the vxbin and stored back; reused thereafter (compile-once / upload-once, no
 * /tmp round-trip). The front-end module is cached on `pool`. */
/* color_dev / depth_dev are the device addresses of the render-pass-resident
 * colour + depth buffers (vp_context framebuffer residency): the OM renders
 * straight into them — no per-draw colour upload / readback, no per-draw depth
 * clear (the caller clears/initialises them once per pass). tex_dev[s] and
 * tex[s] are the resident texture and sampler state of TEX stage s, for the
 * num_tex stages the FS samples (0 = untextured). */
bool vp_raster_draw(struct pipe_screen *screen, vx_device_h dev,
                    struct vp_raster_pool *pool,
                    const void *vs_vxbin, size_t vs_vxbin_size,
                    vx_module_h *vs_module_io, vx_kernel_h *vs_kernel_io,
                    const void *fs_vxbin, size_t fs_vxbin_size,
                    vx_module_h *fs_module_io, vx_kernel_h *fs_kernel_io,
                    uint32_t vertex_count, uint32_t first_vertex,
                    uint32_t instance_count, uint32_t first_instance,
                    const struct vp_vs_layout *layout,
                    const struct vp_vertex_input *vin,
                    const struct vp_ia_params *ia,
                    uint64_t color_dev, uint64_t depth_dev,
                    uint32_t width, uint32_t height,
                    const struct vp_om_params *om,
                    uint32_t num_tex, const uint64_t *tex_dev,
                    const struct vp_tex_params *tex,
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
                    const struct vp_dev_args *pred);

/* Count a draw's primitives into ia->query_block on the device, for a draw
 * with a restart index that otherwise does no device work. */
bool vp_raster_ia_count(struct pipe_screen *screen, vx_device_h dev,
                        struct vp_raster_pool *pool, const struct vp_ia_params *ia,
                        uint32_t instance_count, uint32_t first_instance);

struct vp_span;

/* Fold a multisample image -- one image per sample, `src_sample_stride` bytes
 * apart -- into the single-sample box `dst`, on the device. */
bool vp_raster_resolve_msaa(vx_device_h dev, struct vp_raster_pool *pool,
                            uint64_t src_dev, uint32_t src_pitch,
                            uint32_t src_sample_stride, const struct vp_span *dst,
                            uint32_t dst_pitch, uint32_t width, uint32_t height,
                            uint32_t samples, uint32_t color_format);

/* A byte range of resource memory a device transfer reads or writes. In device
 * memory -- an imported allocation -- it is `buf` at `off`; otherwise `buf` is
 * NULL and the transfer stages `host` through a device buffer of its own: in,
 * and for a destination back out, since the transfer may leave bytes of the
 * range untouched. */
struct vp_span {
   vx_buffer_h buf;
   uint32_t    off;
   void       *host;
   uint32_t    bytes;
};

/* Blit one source level into a destination box, on the device. `ts` describes
 * the source level; `arg` carries the box mapping, the destination format and
 * pitch (its addresses are filled here); `dst` is the box from its first texel. */
bool vp_raster_blit(vx_device_h dev, struct vp_raster_pool *pool,
                    const gfx_sw_texstate_t *ts, blit_arg_t *arg,
                    const struct vp_span *dst);

/* Raw nearest blit of one source slice into a destination box, on the device
 * (blit_raw_k); arg->src_addr and arg->dst_addr are filled here. */
bool vp_raster_blit_raw(vx_device_h dev, struct vp_raster_pool *pool,
                        blit_raw_arg_t *arg, const struct vp_span *src,
                        const struct vp_span *dst);

/* Encode an acceleration structure's RTU scene on the device
 * (pipe_context::encode_acceleration_structure). */
struct pipe_accel_encode_info;
bool vp_raster_as_encode(struct pipe_screen *screen, vx_device_h dev, struct vp_raster_pool *pool,
                         const struct pipe_accel_encode_info *info);

/* Fill a box on the device (clear_k): every texel of it takes arg->value under
 * arg->mask. arg->dst_addr is filled here. */
bool vp_raster_clear(vx_device_h dev, struct vp_raster_pool *pool, clear_arg_t *arg,
                     const struct vp_span *dst, const struct vp_dev_args *pred);

/* Copy a byte range of every texel of a box between two layouts, on the device
 * (texel_copy_k); arg->src_addr and dst_addr are filled here. */
bool vp_raster_texel_copy(vx_device_h dev, struct vp_raster_pool *pool,
                          texel_copy_arg_t *arg, const struct vp_span *src,
                          const struct vp_span *dst);

/* TEX format extension (vp_raster.cpp): the class the unit decodes a VX format
 * in, and the VX_DCR_TEX_LAYOUT that reproduces a texture's pitches. */
uint32_t vp_tex_fmt_class(uint32_t vx_format);
void vp_tex_fmt_set_bptc(bool on);
void vp_tex_fmt_set_unorm(bool on);
bool vp_tex_fmt_layout(const struct vp_tex_params *tp, uint32_t levels, uint32_t bytes, bool block,
                       uint32_t *layout);

/* Build the TEX unit's packed A8R8G8B8 copy of a texture on the device
 * (tex_pack_k): `ts` describes the source where it lives, `arg` the packed chain
 * at arg->dst_addr (arg->texstate_addr is filled here), `texels` the texels it
 * holds. Returns once the pack is complete. */
bool vp_raster_tex_pack(vx_device_h dev, struct vp_raster_pool *pool,
                        const gfx_sw_texstate_t *ts, tex_pack_arg_t *arg,
                        uint32_t texels);

/* A strided copy run by the device's DMA engine. `rect` is relative to the
 * spans: its buffer_* fields describe `dst`, its host_* fields `src`. */
bool vp_dev_copy_rect(vx_device_h dev, const struct vp_span *src,
                      const struct vp_span *dst, const vx_rect_info_t *rect);

/* A strided write of host bytes into a span by the device's DMA engine. `rect`
 * is relative to the span: its buffer_* fields describe `dst`, its host_*
 * fields `src`. */
bool vp_dev_write_rect(vx_device_h dev, const struct vp_span *dst, const void *src,
                       const vx_rect_info_t *rect);

#ifdef __cplusplus
}
#endif

#endif /* VP_RASTER_H */
