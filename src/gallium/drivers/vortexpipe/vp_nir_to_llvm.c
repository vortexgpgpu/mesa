/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_nir_to_llvm -- scalar NIR -> LLVM-IR translator (Shape C).
 *
 * Emits a Vortex KMU kernel: `void kernel_main(ptr %arg)`, marked
 * `vortex.kernel` via @llvm.global.annotations, targeting riscv32
 * or riscv64 depending on $MESA_VORTEX_XLEN (see vp_xlen_is_64). Two
 * shader stages are handled:
 *
 *   - Compute: one thread per work-item. SSBO base addresses come
 *     from the lavapipe descriptor buffer, reached through %arg.
 *   - Vertex: one thread per vertex. gl_VertexIndex is the
 *     CTA thread id; the kernel writes one padded-vec4 record per
 *     vertex into the output buffer whose device address is %arg[0].
 *
 * NIR SSA values are untyped bit patterns; each component is held as
 * an LLVM iN and ops bit-cast to the type they need. NIR derefs
 * resolve to iptr byte addresses (i32 on rv32, i64 on rv64).
 */

#include "gfx_tess.h"
#include "vp_nir_to_llvm.h"
#include "vp_compile.h"      /* vp_xlen_is_64 */
#include "vp_private.h"      /* vp_dbg */
#include "gfx_fs_desc_abi.h" /* GFX_FS_ARG_DESC, GFX_FS_ARG_APERTURE */
#include "gfx_frontend_abi.h" /* rast_vary_t */
#include "gfx_mesh_abi.h"    /* gfx_mesh_wg_t */
#include "gallivm/lp_bld_jit_types.h" /* lp_descriptor, lp_jit_image */
#include "gfx_sw_abi.h"      /* gfx_sw_texstate_t (logdim offset for auto-LOD) */
#include "gfx_sparse.h"      /* gfx_sparse_t: a sparse view's descriptor fields */
#include "VX_types.h"        /* VX_MEM_OM_BASE_ADDR */

#include <assert.h>          /* static_assert */
#include <math.h>            /* ldexp */
#include <stddef.h>          /* offsetof */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "compiler/glsl_types.h"
#include "util/log.h"
#include "util/format/u_formats.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "util/hash_table.h"
#include "c11/threads.h"      /* thread_local */

#include <llvm-c/Core.h>
#include <llvm-c/Analysis.h>

/* Max vector components per NIR def: a vec4 plus a sparse op's residency code. */
#define VP_MAXC 5
/* Max tracked variables per shader: room for an output or input variable per
 * component of maxVertexOutputComponents (128), as a shader declaring each one
 * with its own component qualifier has, plus its function temporaries. */
#define VP_MAXV 256

/* KMU CTA CSRs (VX_types.h): per-thread / per-block index registers. */
#define VX_CSR_CTA_THREAD_ID_X 0xCD3   /* local invocation id, +c for y/z */
#define VX_CSR_CTA_BLOCK_ID_X  0xCD6   /* workgroup id,        +c for y/z */
#define VX_CSR_CTA_BLOCK_DIM_X 0xCD9   /* workgroup size,      +c for y/z */
#define VX_CSR_CTA_ID          0xCD0   /* workgroup id (barrier id)        */
#define VX_CSR_CTA_SIZE        0xCD2   /* warps per workgroup              */
#define VX_CSR_CTA_GRID_DIM_X  0xCDC   /* workgroup count, +c for y/z      */
#define VX_CSR_CTA_LMEM_ADDR   0xCDF   /* shared-memory base for this CTA  */
#define VX_CSR_THREAD_ID       0xCC0   /* SIMD lane id (0..NUM_THREADS-1)  */
#define VX_CSR_WARP_ID         0xCC1   /* warp id within the core          */
#define VX_CSR_CORE_ID         0xCC2   /* core id within the device        */
#define VX_CSR_NUM_THREADS     0xFC0   /* threads per warp                 */
#define VX_CSR_NUM_WARPS       0xFC1   /* warps per core                   */

/* RISC-V custom-0 opcode -- vx_barrier lives here (custom-1 is graphics). */
#define VP_RISCV_CUSTOM0       11

/* RASTER CSRs (VX_types.h) -- latched per vx_rast() pop. */
#define VX_CSR_RASTER_BCOORD_X0 0x7C1  /* +i selects sub-pixel i (0..3) */
#define VX_CSR_RASTER_BCOORD_Y0 0x7C5
#define VX_CSR_RASTER_BCOORD_Z0 0x7C9
#define VX_CSR_RASTER_PID       0x7CD
#define VX_RASTER_DIM_BITS      15     /* pos_mask x/y field width + 1 */
/* A quad is 2x2 pixels, so a quad group is four adjacent lanes: lane L holds
 * corner L&3. Mirrors VX_FRAG_QUAD_LANES in the kernel ABI (sw/common/vx_gfx_abi.h).
 * The quad SHFL that carries a derivative permutes within this group. */
#define VX_FRAG_QUAD_LANES      4
/* Segment operands that scope a SHFL to a quad group: lane l's group is
 * [l & ~3, (l & ~3) | 3]. Mirrors VX_QUAD_CVAL / VX_QUAD_MASK in vx_intrinsics.h. */
#define VP_QUAD_SHFL_CVAL       3
#define VP_QUAD_SHFL_MASK       0x3c
/* frag_payload_t in the gfx window: word [0]=pos, [1]=pid.
 * The base sits outside the RTU object-ray range [8..13] at [19..20] so a
 * fragment shader can hold this record and an in-flight RTU query at once. Must
 * stay equal to the kernel ABI VX_GFX_FRAG_SLOT_BASE (VX_types.toml [gfx_window]). */
#define VP_FRAG_SLOT_BASE       19
/* gfx-window slot allocation for the FS (disjoint from the frag record 19..20):
 *   OM quad staging  : color[0..3] @ 0..3, depth[0..3] @ 4..7
 *   TEX windowed I/O : u @ 22, v @ 23, texel @ 24 */
#define VP_OM_SLOT_BASE         0
#define VP_TEX_IN_SLOT          22
#define VP_TEX_OUT_SLOT         24

/* The words of a primitive record the fragment shader reads are the read set
 * sw/common/gfx_frontend_abi.h defines (GFX_FS_PRIM_*): the fixed-function
 * geometry front end writes exactly those, so the offsets here are that set and
 * a word read outside it would read nothing the unit wrote.
 *
 * vortex::graphics::rast_prim_t layout (sw/common/vx_gfx_abi.h, FIXEDPOINT):
 * the scissor rectangle (8B), vec3e_t edges[3] (36B), then the depth plane
 * rast_attribs_t.z {x,y,z} of fixed24.
 * The varying planes after it belong to the native path; a vortexpipe draw leaves
 * them unset and interpolates the VS records through rast_vary_t instead. The
 * record pitch itself is VP_RAST_PRIM_STRIDE (vp_nir_to_llvm.h), shared with the
 * DCR writer in vp_raster.cpp. */
#define VP_RAST_ATTR_Z       GFX_FS_PRIM_ZPLANE
/* The depth bias the plane includes (SETUP_PRIM_DEPTH_BIAS): rast_attribs_t.r.x,
 * a plane a coverage-only record leaves unused. */
#define VP_RAST_ATTR_BIAS    GFX_FS_PRIM_BIAS
/* A point's window centre and size (SETUP_PRIM_POINT_PLANE): rast_attribs_t.g,
 * three floats. */
#define VP_RAST_ATTR_POINT   GFX_FS_PRIM_POINT
/* A line's stipple-counter plane (SETUP_PRIM_STIPPLE_PLANE): rast_attribs_t.b. */
#define VP_RAST_ATTR_STIPPLE GFX_FS_PRIM_STIPPLE
/* A smooth line's coverage terms (SETUP_PRIM_SMOOTH_*): rast_attribs_t.a, u, v. */
#define VP_RAST_ATTR_ACROSS  GFX_FS_PRIM_ACROSS
#define VP_RAST_ATTR_ALONG   GFX_FS_PRIM_ALONG
#define VP_RAST_ATTR_SMOOTH  GFX_FS_PRIM_SMOOTH
/* The depth plane in float (SETUP_PRIM_ZFLOAT_PLANE, _ORIGIN): rast_attribs_t.w0
 * holds the gradients and the depth at the origin w1 holds. */
#define VP_RAST_ATTR_ZFLOAT  GFX_FS_PRIM_ZFLOAT
#define VP_RAST_ATTR_ZORIGIN GFX_FS_PRIM_ZORIGIN
/* The per-primitive winding EdgeEquation flipped away, which is gl_FrontFacing. */
#define VP_RAST_PRIM_FACING    GFX_FS_PRIM_FACING

/* VS output record slots, keyed by location so the fragment stage finds an input
 * without knowing the vertex shader: slot 0 is gl_Position, slot 1+k is
 * VARYING_SLOT_VAR0+k. Other outputs (point size, clip distances, ...) take slots
 * past the generics, which no fragment input reads. */
#define VP_VARY_GENERIC_SLOTS 32u

static inline int
vp_vary_slot(unsigned location)
{
   if (location == VARYING_SLOT_POS)
      return 0;
   if (location >= VARYING_SLOT_VAR0 &&
       location < VARYING_SLOT_VAR0 + VP_VARY_GENERIC_SLOTS)
      return 1 + (int)(location - VARYING_SLOT_VAR0);
   return -1;
}

/* Record slots a varying occupies: its locations, of which the packed value
 * (glsl_bytes, one deref element after another) never needs more. */
static inline unsigned
vp_vary_nslots(const struct glsl_type *type)
{
   unsigned n = glsl_count_attribute_slots(type, false);
   return n ? n : 1u;
}

/* Where a mesh shader output variable lives: the vertex records, the primitive
 * records, or a primitive's list entry -- its vertex indices in words 0-2, its
 * cull flag in the aux word. */
enum vp_ms_out { VP_MS_VERTEX, VP_MS_PRIM, VP_MS_INDICES, VP_MS_CULL };

static enum vp_ms_out
vp_ms_out_class(const nir_variable *var)
{
   if (var->data.location == VARYING_SLOT_PRIMITIVE_INDICES)
      return VP_MS_INDICES;
   if (var->data.location == VARYING_SLOT_CULL_PRIMITIVE)
      return VP_MS_CULL;
   return var->data.per_primitive ? VP_MS_PRIM : VP_MS_VERTEX;
}

/* TEX unit: coordinates are S.23 fixed-point (VX_types.h VX_TEX_FXD_FRAC). */
#define VP_TEX_FXD_FRAC      23

/* Module target -- the LLVM triple + datalayout follow $MESA_VORTEX_XLEN.
 * rv32 datalayout: 32-bit pointers, 32-bit native int.
 * rv64 datalayout: 64-bit pointers (p:64:64), 64-bit native int (n64). */
static inline const char *vp_target_triple(void) {
   return vp_xlen_is_64() ? "riscv64-unknown-elf" : "riscv32-unknown-elf";
}
static inline const char *vp_target_datalayout(void) {
   return vp_xlen_is_64()
      ? "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
      : "e-m:e-p:32:32-i64:64-n32-S128";
}

/* A tracked NIR variable: either a function_temp (LLVM alloca) or a
 * shader_out (byte offset of its slot in the per-vertex record). */
struct vp_var {
   const nir_variable *var;
   LLVMValueRef        alloca;     /* function_temp storage, else NULL */
   int                 out_off;    /* shader_out slot offset, else -1 */
   int                 src_off;    /* FS input: byte offset in the VS record */
   /* FS input of gl_ClipDistance/gl_CullDistance: its first element's index in
    * the combined array, which sits at the draw's clip offset (GFX_FS_ARG_CLIP)
    * rather than at a fixed record slot. -1 otherwise. */
   int                 clip_elem;
};

struct vp_tr {
   LLVMContextRef ctx;
   LLVMModuleRef  mod;
   LLVMBuilderRef b;
   LLVMTypeRef    i8, i32, i64, f32, f64, ptr;
   /* iptr: pointer-sized int (i32 on rv32, i64 on rv64). Every value
    * that holds a *device byte address* uses this type, so the LLVM
    * Add/Mul/IntToPtr ops survive on both XLENs. */
   LLVMTypeRef    iptr;
   /* fexp2, flog2, fpow, fsin and fcos run on the TFU (vp_compile_tfu), with
    * tfu_div frcp too and with tfu_rsq frsq, at up to 32 bits (computed in
    * f32), unless the shader preserves 32-bit denormals, which the TFU reads
    * as zero. */
   bool           tfu;
   bool           tfu_div;
   bool           tfu_rsq;
   LLVMValueRef   arg;          /* the kernel's %arg parameter (ptr) */
   LLVMValueRef   lmem_base;    /* compute: shared-memory base (CTA LMEM) */
   /* Per-thread scratch: nir->scratch_size bytes as one entry-block alloca,
    * created lazily on the first load_scratch/store_scratch (indexed scratch
    * that nir_lower_scratch_to_var could not promote to SSA vars). */
   unsigned       scratch_size;
   LLVMValueRef   scratch_base; /* iptr addr of the scratch alloca, or NULL */
   /* A ray-tracing launch: scratch is the hardware thread's slice of the
    * launch's device scratch (arg[VP_ARG_SCRATCH]), not a stack allocation. */
   bool           scratch_device;
   LLVMBasicBlockRef entry;     /* function entry block (alloca home) */
   LLVMValueRef   tex_f32_slot; /* float[4] the float texture ABI writes, or NULL */
   LLVMValueRef   tex_i32_slot; /* int32[4] the integer texture ABI writes, or NULL */
   LLVMValueRef   zero_texel;   /* int32[4] of zeros a non-resident load reads, or NULL */
   LLVMValueRef   null_sink;    /* int32[4] a null image's stores and atomics land in */
   /* SSA map: [def index][component] -> iN value (bit pattern).
    * For a deref instr, component 0 holds the iptr byte address. */
   LLVMValueRef  *val;
   unsigned       nval;
   /* vertex-shader state (is_vs only) */
   bool           is_vs;
   /* Vertex-buffer format of each input location; NULL fetches raw 32-bit
    * components everywhere. */
   const struct vp_vs_fetch_key *vs_fetch;
   LLVMValueRef   vid;          /* i32 vertex id (index-resolved): gl_VertexIndex
                                 * + attribute fetch use this. */
   LLVMValueRef   vraw;         /* i32 sequential global id: VS output slot. For a
                                 * direct draw vraw == vid; for an indexed draw
                                 * vid = index_buf[vraw]. */
   /* Instancing (is_vs only). The VS runs instance_count × verts_per_instance
    * threads; instance = gid / vpi (0-based, gl_InstanceID) and first_instance =
    * gl_BaseInstance. gl_InstanceIndex = instance + first_instance (NIR lowers it
    * to load_instance_id + load_base_instance). Both null on the non-instanced
    * fast path (verts_per_instance == 0). */
   LLVMValueRef   instance;       /* i32 0-based instance id (gl_InstanceID) */
   LLVMValueRef   first_instance; /* i32 base instance (gl_BaseInstance) */
   LLVMValueRef   base_vertex;    /* i32 base vertex (gl_BaseVertex); added to
                                   * gl_VertexIndex only -- see the vid comment */
   LLVMValueRef   view_index;     /* i32 gl_ViewIndex: VS arg slot / FS wrapper arg */
   LLVMValueRef   draw_id;        /* i32 gl_DrawID: VS arg slot */
   /* The descriptor table, i64[VP_DESC_TABLE_SLOTS]: constant-buffer base
    * addresses first (push constants at 0, descriptor set N at N+1), then the
    * per-launch tables. The FS descriptor-table parameter, or the table at
    * arg[VP_ARG_DESC] for the vertex and compute stages. */
   LLVMValueRef   cbuf;
   /* The buffer-device-address translation table (compute: arg[VP_ARG_BDA];
    * vertex/fragment: descriptor-table slot VP_DESC_SLOT_BDA), and the module's
    * vp_bda_xlate, built on first use. */
   LLVMValueRef   bda_table;
   LLVMValueRef   bda_fn[2];    /* [is_write] */
   LLVMTypeRef    bda_fn_ty;
   /* The table's header, read once (emit_bda_header) on first use. */
   struct {
      LLVMValueRef count, nblk, base, shift, wsize, index;
   } bda_hdr;
   LLVMValueRef   first_vertex;   /* i32 gl_BaseVertex (firstVertex / vertexOffset) */
   LLVMValueRef   out_base;     /* iptr output-buffer device address */
   unsigned       out_stride;   /* bytes per output vertex record */
   /* Transform feedback: the draw's gfx_xfb_desc_t (iptr, 0 = not
    * capturing), and the block every path out of the shader ends in, where the
    * capture runs once the outputs are final. NULL for a shader with no
    * transform-feedback outputs. */
   LLVMValueRef   xfb_desc;
   const nir_xfb_info *xfb_info;
   LLVMBasicBlockRef vs_exit;
   /* The draw's gfx_ia_t (iptr; 0 for a list draw without an index buffer)
    * and verts-per-instance as the arguments give it (VS arg slots 2 and 3). */
   LLVMValueRef   ia_desc;
   LLVMValueRef   vpi_arg;
   LLVMValueRef   attr_table;   /* iptr addr of the {base,stride}[] table */
   /* fragment-shader state (is_fs only) */
   bool           is_fs;
   unsigned       fs_samples;   /* samples per pixel; 1 = single-sample */
   LLVMValueRef   depth_scr;    /* FS wrappers: i32[4] slot of per-sample depth words */
   unsigned       fs_ms_flags;  /* VP_FS_MS_* coverage modifiers, VP_FS_LAYERED */
   /* A layered draw's rows per layer on the fixed-function merger
    * (GFX_FS_ARG_LAYER_ROWS); NULL for a variant built for one layer. */
   LLVMValueRef   fs_layer_rows;
   int            fs_smask_off; /* gl_SampleMask's output slot; -1 if unwritten */
   LLVMValueRef   fs_sample_id; /* the sample a sample-rate invocation shades; NULL = 0 */
   /* The primitive-order bracket is held around a whole sample-rate loop, not
    * around each invocation in it: a warp takes one ticket. */
   bool           fs_order_outer;
   /* Sample-rate shading on the hardware rasterizer without early tests: each
    * invocation leaves its merge inputs in its sample's record here (VP_SR_REC_*),
    * and one bracketed loop merges them after the last invocation. NULL
    * otherwise. */
   LLVMValueRef   sr_scr;
   unsigned       sr_rec_words;
   /* Byte offset in the input record of what interpolateAt* re-interpolates from
    * (vp_fs_interp_at_record); -1 when the shader calls none. */
   int            fs_interp_off;
   LLVMValueRef   fs_smask;     /* the pipeline's sample mask (GFX_FS_ARG_SMASK) */
   LLVMValueRef   fs_query;     /* the query counter block's address, 0 = none (GFX_FS_ARG_QUERY) */
   LLVMValueRef   fs_ztab;      /* per-viewport depth bounds, 0 = none (GFX_FS_ARG_ZTABLE) */
   uint8_t        fs_bgra_mask; /* per-RT: blue-first, not red-first */
   uint8_t        fs_wide_mask; /* per-RT: merged from raw output lanes */
   uint8_t        fs_srgb_mask; /* per-RT: sRGB-encoded before packing */
   uint8_t        fs_int_fmt[GFX_OM_MAX_RT]; /* per-RT: integer format packed, or 0 */
   unsigned       fs_zfmt;      /* VP_FS_Z_*: how the fragment depth is formed */
   LLVMValueRef   fs_zclampf_lo, fs_zclampf_hi; /* a float target's depth clamp */
   /* The shader declares early fragment tests: the wrapper runs the exact
    * depth/stencil test and write ahead of it, against fs_early_ds. */
   bool           fs_early_tests;
   /* gl_SampleMaskIn is the coverage after the early depth/stencil test
    * (post_depth_coverage), not the rasterized coverage. */
   bool           fs_post_depth_coverage;
   LLVMValueRef   fs_early_ds;
   LLVMValueRef   fs_in_base;   /* iptr interpolated-varyings area */
   LLVMValueRef   fs_out_base;  /* iptr output-colour area */
   struct vp_var  vars[VP_MAXV];
   unsigned       nvars;
   /* Per-unit SW routing (FS only). fs_texstate is fs_main's 3rd
    * param: a resident gfx_sw_texstate_t[] (per sampler stage). The SW sampler
    * reads all of it; the HW-tex FS reads logdim/filter to derive the mip LOD and
    * the min/mag tap. Zero (unused) for an untextured draw. */
   bool           sw_tex;
   bool           sw_om;
   bool           sw_raster;  /* FS is the one-warp-per-tile SW-raster kernel */
   bool           tex_wide;   /* routing.tex_wide: HW samples carry the wide arm */
   /* Descriptor-mode TEX (emit_tex_desc): the HW arm names the warp's
    * VX_CSR_TEX_DESC descriptor instead of a DCR stage. */
   bool           tex_desc_mode;
   /* Texture-class variants (struct vp_tex_keys): the classes the kernel is
    * compiled for, NULL for the generic kernel; the key byte of the
    * descriptor-mode op being emitted (0: none, its tests read the
    * descriptor); and whether each keyed op checks its key at run time. */
   const struct vp_tex_keys *tex_keys;
   uint8_t        tex_key;
   bool           tex_key_check;
   /* A kernel that may sample through a software route (vp_nir_to_llvm_keyed
    * `plain`, and non-fragment graphics stages that sample textures): its
    * branches to a software sampler stay unweighted and launch data gets no
    * invariant marks (vp_launch_invariant_load). Both let LICM keep descriptor
    * fields live across the sampler call, where they spill. */
   bool           plain;
   /* nir_divergence_analysis ran on this shader, so nir_src_is_divergent is
    * meaningful (the uniform-handle descriptor path relies on it) */
   bool           divergence_valid;
   /* textureGrad (txd), which lavapipe keeps for vortexpipe: the explicit
    * gradients of the op being emitted, normalized units, [x/y][u/v]. The
    * footprint (lambda, anisotropy) is computed from them as from quad
    * derivatives. */
   bool           tex_has_grad;
   LLVMValueRef   tex_grad[2][2];
   /* The channels of the sample being emitted the shader reads (bit c), for
    * emit_tex_hw_f32 to skip a wide format's B,A op nobody reads; 0xf when
    * unknown. */
   unsigned       tex_read_mask;
   /* FS samples more textures than the TEX unit has stages: each op reaches its
    * own SW-sampler descriptor through its bindless handle. */
   bool           fs_bindless_tex;
   /* Otherwise descriptor k is TEX stage k, and tex_stage is the op's: its HW
    * arm names the stage, its SW arm reads fs_texstate[tex_stage]. */
   unsigned       num_tex_stages;
   unsigned       tex_stage_cbuf[VX_TEX_STAGE_COUNT];
   unsigned       tex_stage_off[VX_TEX_STAGE_COUNT];
   unsigned       tex_stage_smp_cbuf[VX_TEX_STAGE_COUNT];
   unsigned       tex_stage_smp_off[VX_TEX_STAGE_COUNT];
   unsigned       tex_stage;
   /* Bindless ops through a separate sampler reach their state at
    * pairs[k] of the descriptor table's VP_DESC_SLOT_TEXPAIR entry. */
   struct vp_tex_pair *tex_pairs;
   int            num_tex_pairs;
   struct vp_tex_partner tex_partners[VP_MAX_TEX_PARTNERS];
   int            num_tex_partners;
   LLVMValueRef   fs_texstate; /* ptr param (gfx_sw_texstate_t* table) */
   /* fs_main's 5th param: an i32 the body clears on discard/demote. A discarded
    * lane keeps running -- it is still a helper for its quad neighbours' derivatives
    * -- so the flag withholds its export rather than its execution. Its side effects
    * must still be withheld, though: a discarded invocation may not commit stores,
    * so an FS store retargets to fs_sink, a dead per-thread scratch word. */
   LLVMValueRef   fs_live;
   /* The live flag fs_main was entered with: clear for a helper invocation, a
    * quad lane outside the primitive's coverage. */
   LLVMValueRef   fs_live0;
   LLVMValueRef   fs_sink;   /* i64 addr of the scratch a discarded store lands in */

   /* OM aperture geometry, unpacked from the FS arg block (per-draw, so it cannot
    * be a JIT constant). A fragment export's address is formed by shifting. */
   LLVMValueRef   om_ap_xbits;
   LLVMValueRef   om_ap_shift;
   LLVMValueRef   om_ap_ybits;
   /* Number of colour attachments the FS writes (1 = single RT, the
    * byte-identical fast path). Colour output k occupies out slot k*16 in the
    * FS output area; the wrapper packs slots 0..num_color-1 into a src_colors[]
    * array and calls gfx_om_fragment_mrt_sw when num_color > 1. */
   unsigned       fs_num_color;
   /* Render targets the draw keeps: a colour output at or beyond this index has
    * no attachment, and Vulkan discards it, so it takes a scratch slot (as depth
    * and stencil do) instead of an export. 1..GFX_OM_MAX_RT. */
   unsigned       fs_color_limit;
   unsigned       fs_out_words;  /* i32 words in the FS output area (incl. scratch) */
   int            fs_depth_off;  /* byte offset of gl_FragDepth's slot; -1 if unwritten */
   int            fs_stencil_off; /* gl_FragStencilRefARB's slot; -1 if unwritten */
   int            fs_src1_off;    /* the second colour source's slot; -1 if unwritten */
   nir_tex_instr *cur_tex;        /* the texture op being emitted */
   /* The texel offset of the texture op being emitted, packed as the software
    * sampler's filter-word fields (GFX_SW_TEX_FILTER_OFFSET_SHIFT); NULL without
    * one. Every resolved software filter carries it. */
   LLVMValueRef   tex_off_bits;
   /* gl_FragCoord is declared as a shader input and so owns a slot in the input
    * record, but it is a system value: the wrapper synthesises it rather than
    * interpolating a plane. -1 when the shader does not read it. */
   int            fs_pos_off;
   /* gl_PointCoord's input slot, filled from the point primitive's record
    * (SETUP_PRIM_POINT_PLANE); -1 when the shader does not read it. */
   int            fs_pntc_off;
   /* gl_ViewportIndex's and gl_Layer's input slots, filled from the primitive's
    * varying record (rast_vary_t::vp_layer); -1 when the shader does not read
    * them. */
   int            fs_vpi_off, fs_layer_off;
   int            fs_primid_off;   /* gl_PrimitiveID's input slot, from rast_vary_t::prim_id */
   /* gl_FrontFacing arrives as an intrinsic, not a variable, so it has no slot
    * of its own. One is reserved past the declared inputs and filled by the
    * wrapper, which is where the primitive record is in scope. */
   unsigned       fs_sysval_off;
   unsigned       fs_in_words;   /* i32 words of the FS input record */
   /* The draw's varying sources (GFX_FS_ARG_VARY/VSREC/VSTRIDE), read in the
    * wrapper's entry block. */
   LLVMValueRef   fs_vary_base;
   LLVMValueRef   fs_vsrec_base;
   LLVMValueRef   fs_vstride;
   /* A mesh draw's per-primitive records and their stride (GFX_FS_ARG_PRIMREC),
    * the base 0 for any other draw. */
   LLVMValueRef   fs_primrec_base;
   LLVMValueRef   fs_primrec_stride;
   /* Per-draw fragment bounds (GFX_FS_ARG_ZKILL/ZCLAMP/CLIP/PROVOKE): the depth
    * kill and clamp ranges as raw plane values, the clip-distance word, and the
    * record a flat input reads. */
   LLVMValueRef   fs_zkill_lo, fs_zkill_hi, fs_zclamp_lo, fs_zclamp_hi;
   LLVMValueRef   fs_clip;
   LLVMValueRef   fs_provoke;
   LLVMValueRef   fs_rast;
   /* geometry-shader state (is_gs only) */
   bool           is_gs;
   struct vp_gs_info *gs_info;
   LLVMValueRef   gs_thread;    /* i32 thread of the batch */
   LLVMValueRef   gs_inv;       /* i32 gl_InvocationID */
   LLVMValueRef   gs_prim_in;   /* i32 gl_PrimitiveIDIn */
   LLVMValueRef   gs_in_base;   /* iptr: vertex 0 of the input primitive's records */
   LLVMValueRef   gs_in_stride; /* iptr: bytes between input vertex records */
   LLVMValueRef   gs_in_psize, gs_in_clip, gs_in_cull;  /* iptr: offsets in a vertex record */
   LLVMValueRef   gs_in_entry;  /* iptr: list_input: the input primitive's list entry */
   /* The capture of a stage that writes primitives from records: the records'
    * layout and the vertices per primitive (geometry and tessellation
    * evaluation stages). */
   const struct vp_vs_layout *cap_layout;
   unsigned       cap_per;
   LLVMValueRef   gs_cur;       /* iptr: the outputs of the vertex being formed */
   LLVMValueRef   gs_out_base;  /* iptr: the thread's first output record */
   LLVMValueRef   gs_rec0;      /* i32: the index of that record in the batch */
   LLVMValueRef   gs_rec_base;  /* iptr: the batch's first output record */
   LLVMValueRef   gs_list;      /* iptr: the thread's first primitive-list entry */
   LLVMValueRef   gs_counts;    /* iptr: the thread's per-region primitive counts */
   LLVMValueRef   gs_provoke_last; /* i1: flat inputs take a primitive's last vertex */
   /* The VP_GS_IN_* built-ins the stage's per-vertex inputs read, where the
    * stage records them (geometry, tessellation control or evaluation). */
   unsigned      *in_flags;
   /* tessellation state (is_tcs / is_tes only) */
   bool           is_tcs, is_tes;
   struct vp_tcs_info *tcs_info;
   struct vp_tes_info *tes_info;
   LLVMValueRef   ts_patch;     /* i32: the thread's patch in the batch */
   LLVMValueRef   ts_prim_id;   /* i32: gl_PrimitiveID */
   LLVMValueRef   ts_inv;       /* i32: TCS gl_InvocationID */
   LLVMValueRef   ts_in_verts;  /* i32: gl_PatchVerticesIn */
   LLVMValueRef   ts_cp_base;   /* iptr: TCS: the patch's first control-point record */
   LLVMValueRef   ts_patch_rec; /* iptr: the patch's patch record */
   LLVMValueRef   ts_coord[2];  /* i32: TES gl_TessCoord.xy, as bits */
   /* task- and mesh-shader state (is_ts / is_ms only) */
   bool           is_ts, is_ms;
   struct vp_mesh_info *ms_info;
   /* A task or mesh shader with DerivativeGroupQuadsKHR: each four adjacent
    * lanes, the quad a derivative reads, hold a 2x2 block of local IDs. */
   bool ms_quads;
   /* The stage has derivatives: a fragment shader, or a task or mesh shader
    * with a derivative group. Implicit-LOD texture ops take their λ from them. */
   bool derivs;
   /* Compute: the workgroups are single independent invocations
    * (vp_nir_wg_packable), which a dispatch may pack as the lanes of a CTA. */
   bool wg_pack;
   LLVMValueRef   ms_wg;        /* iptr: this workgroup's gfx_mesh_wg_t */
   LLVMValueRef   ms_payload;   /* iptr: its task payload */
   LLVMValueRef   ms_vrec;      /* iptr: its first vertex record */
   LLVMValueRef   ms_prec;      /* iptr: its first primitive record */
   LLVMValueRef   ms_prims;     /* iptr: its first list entry */
   LLVMValueRef   ms_vrec_index; /* i32: the first vertex record's index in the window */
   LLVMValueRef   ms_sink;      /* iptr: where an output past the declared array goes */
   bool           ok;
};

/* Every rejection names its site, so an untranslatable shader is diagnosable
 * from a VORTEXPIPE_DEBUG log instead of a bare "not translatable yet". */
#define VP_FAIL(tr) \
   do { vp_dbg("vortexpipe: vp_nir_to_llvm: rejected at %s:%d", __FILE__, __LINE__); \
        (tr)->ok = false; } while (0)

/* iptr-typed constant (i32 on rv32, i64 on rv64). */
static inline LLVMValueRef
vp_iptr_const(struct vp_tr *t, uint64_t v)
{
   return LLVMConstInt(t->iptr, v, false);
}

/* ZExt an i32 value to iptr (no-op on rv32). */
static inline LLVMValueRef
vp_to_iptr(struct vp_tr *t, LLVMValueRef v)
{
   if (t->iptr == t->i32)
      return v;
   return LLVMBuildZExt(t->b, v, t->iptr, "");
}

/* Narrow an iptr value to i32 (no-op on rv32). */
static inline LLVMValueRef
emit_to_i32(struct vp_tr *t, LLVMValueRef v)
{
   if (t->iptr == t->i32)
      return v;
   return LLVMBuildTrunc(t->b, v, t->i32, "");
}

static LLVMValueRef
ssa_get(struct vp_tr *t, unsigned idx, unsigned comp)
{
   if (idx >= t->nval || comp >= VP_MAXC)
      return NULL;
   return t->val[idx * VP_MAXC + comp];
}

static void
ssa_set(struct vp_tr *t, unsigned idx, unsigned comp, LLVMValueRef v)
{
   if (idx < t->nval && comp < VP_MAXC)
      t->val[idx * VP_MAXC + comp] = v;
}

static LLVMValueRef
alu_src(struct vp_tr *t, nir_alu_instr *alu, unsigned s, unsigned comp)
{
   return ssa_get(t, alu->src[s].src.ssa->index, alu->src[s].swizzle[comp]);
}

/* An operand of a bitwise op: a 1-bit op's operand may come from a producer
 * that carries its boolean as an i32 (bcsel tolerates the same), so it is
 * narrowed to the i1 the op works in. Seen in lavapipe's software ray-query
 * walk, which a device without the RTU (misa ext bit 11) compiles: iand of an
 * i1 phi and an i32 boolean failed the module verifier. */
static LLVMValueRef
alu_src_bits(struct vp_tr *t, nir_alu_instr *alu, unsigned s, unsigned comp)
{
   LLVMValueRef v = alu_src(t, alu, s, comp);
   LLVMTypeRef i1 = LLVMInt1TypeInContext(t->ctx);
   if (alu->def.bit_size == 1 && LLVMTypeOf(v) != i1)
      v = LLVMBuildICmp(t->b, LLVMIntNE, v, LLVMConstInt(LLVMTypeOf(v), 0, false), "");
   return v;
}

static LLVMValueRef
intr_src(struct vp_tr *t, nir_intrinsic_instr *in, unsigned s)
{
   return ssa_get(t, in->src[s].ssa->index, 0);
}

/* llvm.<base>.iN at the width of `v`: ctpop and bitreverse take one operand;
 * ctlz and cttz take a second, zero-is-not-poison (false), so a zero source
 * yields N. */
static LLVMValueRef
emit_int_intrin(struct vp_tr *t, const char *base, LLVMValueRef v)
{
   LLVMTypeRef  ty   = LLVMTypeOf(v);
   LLVMTypeRef  i1   = LLVMInt1TypeInContext(t->ctx);
   const bool   zflag = !strcmp(base, "ctlz") || !strcmp(base, "cttz");
   char         nm[32];
   snprintf(nm, sizeof nm, "llvm.%s.i%u", base, LLVMGetIntTypeWidth(ty));
   LLVMTypeRef  args[2] = { ty, i1 };
   LLVMTypeRef  fty  = LLVMFunctionType(ty, args, zflag ? 2 : 1, false);
   LLVMValueRef fn   = LLVMGetNamedFunction(t->mod, nm);
   if (!fn)
      fn = LLVMAddFunction(t->mod, nm, fty);
   LLVMValueRef a[2] = { v, LLVMConstInt(i1, 0, false) };
   return LLVMBuildCall2(t->b, fty, fn, a, zflag ? 2 : 1, base);
}

/* llvm.pow.f32 / llvm.pow.f64 (x**y) on a compute-typed float. Lowered by the
 * RISC-V backend to a powf / pow libcall. */
static LLVMValueRef
emit_fpow(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y)
{
   LLVMTypeRef  ft = LLVMTypeOf(x);
   const char  *nm = ft == t->f64 ? "llvm.pow.f64" : "llvm.pow.f32";
   LLVMTypeRef  args[2] = { ft, ft };
   LLVMTypeRef  fty = LLVMFunctionType(ft, args, 2, false);
   LLVMValueRef fn  = LLVMGetNamedFunction(t->mod, nm);
   if (!fn)
      fn = LLVMAddFunction(t->mod, nm, fty);
   LLVMValueRef a[2] = { x, y };
   return LLVMBuildCall2(t->b, fty, fn, a, 2, "fpow");
}

static LLVMValueRef emit_exp2_f32(struct vp_tr *t, LLVMValueRef x);
static LLVMValueRef emit_log2_f32(struct vp_tr *t, LLVMValueRef x);
static LLVMValueRef emit_sincos_f32(struct vp_tr *t, LLVMValueRef x, bool cosine);

static LLVMTypeRef cty(struct vp_tr *t, unsigned bits);

/* Width-aware unary float intrinsic (llvm.<base>.f32/f64). `base` is the
 * intrinsic stem without the type suffix ("floor","ceil","trunc","round",
 * "roundeven","exp2","log2","sin","cos"). `fa` is a compute-typed float (from
 * as_float, always f32/f64 — never half), and the result is the same type; the
 * caller rounds back to f16 via from_float. The RISC-V backend lowers these to
 * FPU sequences or libcalls. */
static LLVMValueRef
emit_fnary_intrin(struct vp_tr *t, const char *base, LLVMValueRef *args,
                  unsigned nargs, unsigned bits)
{
   const char  *suf = bits == 64 ? "f64" : "f32";
   char         nm[32];
   snprintf(nm, sizeof(nm), "llvm.%s.%s", base, suf);
   LLVMTypeRef  ft  = cty(t, bits);
   LLVMTypeRef  pt[3] = { ft, ft, ft };
   LLVMTypeRef  fnty = LLVMFunctionType(ft, pt, nargs, false);
   LLVMValueRef fn  = LLVMGetNamedFunction(t->mod, nm);
   if (!fn)
      fn = LLVMAddFunction(t->mod, nm, fnty);
   return LLVMBuildCall2(t->b, fnty, fn, args, nargs, base);
}

static LLVMValueRef
emit_funary_intrin(struct vp_tr *t, const char *base, LLVMValueRef fa,
                   unsigned bits)
{
   return emit_fnary_intrin(t, base, &fa, 1, bits);
}

/* llvm.minnum/maxnum: the non-NaN operand when one is NaN, and -0 < +0 --
 * RISC-V fmin/fmax semantics, which SPIR-V FMin/NMin/FMax/NMax all accept. */
static LLVMValueRef
emit_fminmax(struct vp_tr *t, bool is_max, LLVMValueRef fa, LLVMValueRef fb,
             unsigned bits)
{
   LLVMValueRef a[2] = { fa, fb };
   return emit_fnary_intrin(t, is_max ? "maxnum" : "minnum", a, 2, bits);
}

/* copysign on a compute float: magnitude of `mag`, sign of `sgn`. Implemented
 * with integer bit ops (clear the sign bit of mag, OR in the sign bit of sgn)
 * so it lowers cleanly in divergent codegen. Restores the sign of a zero result
 * from rounding (floor(-0.0) = -0.0, trunc(-0.3) = -0.0, ...). */
static LLVMValueRef
emit_fcopysign(struct vp_tr *t, LLVMValueRef mag, LLVMValueRef sgn, unsigned bits)
{
   int          is64 = (bits == 64);
   LLVMTypeRef  it   = is64 ? t->i64 : t->i32;
   LLVMTypeRef  ft   = is64 ? t->f64 : t->f32;
   uint64_t     smask = is64 ? 0x8000000000000000ull : 0x80000000ull;
   LLVMValueRef mb   = LLVMBuildBitCast(t->b, mag, it, "");
   LLVMValueRef sb   = LLVMBuildBitCast(t->b, sgn, it, "");
   LLVMValueRef absv = LLVMBuildAnd(t->b, mb,
                          LLVMConstInt(it, ~smask, false), "");
   LLVMValueRef sv   = LLVMBuildAnd(t->b, sb,
                          LLVMConstInt(it, smask, false), "");
   return LLVMBuildBitCast(t->b, LLVMBuildOr(t->b, absv, sv, ""), ft, "");
}

/* trunc / floor / ceil, synthesized from fptosi/sitofp. The Vortex LLVM backend
 * cannot lower llvm.trunc/floor/ceil/round in divergent codegen (they expand to
 * a rounding pseudo the divergent custom-inserter rejects), but int<->float
 * converts and float selects lower fine. A value with |x| >= 2^24 (f32) / 2^53
 * (f64) is already integral, so the round-trip (which would overflow the integer
 * range) is guarded off and x passes through unchanged; so does a NaN, which no
 * integer holds. `fa` is a compute float (f32/f64); the result is the same type. */
static LLVMValueRef
emit_ftrunc(struct vp_tr *t, LLVMValueRef fa, unsigned bits)
{
   LLVMTypeRef  ft   = cty(t, bits);
   int          is64 = (bits == 64);
   LLVMTypeRef  it   = is64 ? t->i64 : t->i32;
   LLVMValueRef iv   = LLVMBuildFPToSI(t->b, fa, it, "");
   LLVMValueRef rv   = LLVMBuildSIToFP(t->b, iv, ft, "");
   LLVMValueRef ax   = emit_funary_intrin(t, "fabs", fa, bits);
   LLVMValueRef small = LLVMBuildFCmp(t->b, LLVMRealOLT, ax,
                           LLVMConstReal(ft, is64 ? 9007199254740992.0
                                                  : 16777216.0), "");
   return emit_fcopysign(t, LLVMBuildSelect(t->b, small, rv, fa, "ftrunc"),
                         fa, bits);
}
/* roundEven, inline: once |x| < 2^p (p = 52 for f64, 23 for f32) the sum
 * |x| + 2^p has a unit ulp, so (|x| + 2^p) - 2^p is |x| rounded to an integer,
 * ties to even, in the default rounding mode; larger magnitudes, infinities and
 * NaN are integral already and pass through. The sign goes back last, so +0
 * stays +0 and -0 or -0.4 give -0. It replaces llvm.nearbyint, which lowers to
 * a libm call: the prebuilt RV64 libc's rint (musl, which nearbyint wraps) was
 * compiled with its `s ? -0.0 : 0` test inverted by operand swap (sgtz on the
 * bits), so rint(+0.0) returned -0.0 there. Toolchain v3.0.4 rebuilds that
 * libc with the fixed compiler and its rint is right again; the inline form
 * stays, as it is exact and needs no libm call. */
static LLVMValueRef
emit_fround_even(struct vp_tr *t, LLVMValueRef fa, unsigned bits)
{
   LLVMTypeRef  ft = cty(t, bits);
   LLVMValueRef c  = LLVMConstReal(ft, bits == 64 ? 4503599627370496.0 : 8388608.0);
   LLVMValueRef ax = emit_funary_intrin(t, "fabs", fa, bits);
   LLVMValueRef rn = LLVMBuildFSub(t->b, LLVMBuildFAdd(t->b, ax, c, ""), c, "");
   LLVMValueRef small = LLVMBuildFCmp(t->b, LLVMRealOLT, ax, c, "");
   return emit_fcopysign(t, LLVMBuildSelect(t->b, small, rn, fa, "fround_even"),
                         fa, bits);
}
static LLVMValueRef
emit_ffloor(struct vp_tr *t, LLVMValueRef fa, unsigned bits)
{
   LLVMTypeRef  ft = cty(t, bits);
   LLVMValueRef tr = emit_ftrunc(t, fa, bits);
   /* trunc rounds toward zero; for x<tr (negative non-integers) subtract one. */
   LLVMValueRef gt = LLVMBuildFCmp(t->b, LLVMRealOGT, tr, fa, "");
   LLVMValueRef m1 = LLVMBuildFSub(t->b, tr, LLVMConstReal(ft, 1.0), "");
   return emit_fcopysign(t, LLVMBuildSelect(t->b, gt, m1, tr, "ffloor"),
                         fa, bits);
}
static LLVMValueRef
emit_fceil(struct vp_tr *t, LLVMValueRef fa, unsigned bits)
{
   LLVMTypeRef  ft = cty(t, bits);
   LLVMValueRef tr = emit_ftrunc(t, fa, bits);
   LLVMValueRef lt = LLVMBuildFCmp(t->b, LLVMRealOLT, tr, fa, "");
   LLVMValueRef p1 = LLVMBuildFAdd(t->b, tr, LLVMConstReal(ft, 1.0), "");
   return emit_fcopysign(t, LLVMBuildSelect(t->b, lt, p1, tr, "fceil"),
                         fa, bits);
}

/* Coerce integer value `v` to integer type `ty` by trunc/zext (identity when
 * already `ty`). Used to match a shift amount to its value's width — NIR allows
 * a narrower shift amount, LLVM requires both shift operands the same type. */
static LLVMValueRef
vp_int_cast(struct vp_tr *t, LLVMValueRef v, LLVMTypeRef ty)
{
   LLVMTypeRef vt = LLVMTypeOf(v);
   if (vt == ty)
      return v;
   return LLVMGetIntTypeWidth(vt) > LLVMGetIntTypeWidth(ty)
      ? LLVMBuildTrunc(t->b, v, ty, "")
      : LLVMBuildZExt(t->b, v, ty, "");
}


/* A warp-level op acts for the lanes executing it as one: a ballot or shuffle
 * reads the active mask, a trace or wait takes its handle from the first active
 * lane. It must stay in the control flow it was written in -- a pass that sinks
 * it out of a divergent region or duplicates it into one runs it for another
 * set of lanes. */
static LLVMValueRef
vp_convergent(struct vp_tr *t, LLVMValueRef call)
{
   unsigned conv = LLVMGetEnumAttributeKindForName("convergent", 10);
   LLVMAddCallSiteAttribute(call, LLVMAttributeFunctionIndex,
                            LLVMCreateEnumAttribute(t->ctx, conv, 0));
   return call;
}

/* A conditional branch whose taken arm (`cold`) is rare: branch_weights 1 to
 * 2000 let the register allocator place the spills and reloads around the
 * cold arm's calls inside that arm, not on the hot path. */
static LLVMValueRef
emit_cold_branch(struct vp_tr *t, LLVMValueRef c, LLVMBasicBlockRef cold, LLVMBasicBlockRef hot)
{
   LLVMValueRef br = LLVMBuildCondBr(t->b, c, cold, hot);
   LLVMMetadataRef md[3] = {
      LLVMMDStringInContext2(t->ctx, "branch_weights", 14),
      LLVMValueAsMetadata(LLVMConstInt(t->i32, 1, false)),
      LLVMValueAsMetadata(LLVMConstInt(t->i32, 2000, false)),
   };
   LLVMSetMetadata(br, LLVMGetMDKindIDInContext(t->ctx, "prof", 4),
                   LLVMMetadataAsValue(t->ctx, LLVMMDNodeInContext2(t->ctx, md, 3)));
   return br;
}

/* A branch to a software-sampler fallback: cold (emit_cold_branch), except in
 * a `plain` kernel, where it stays unweighted. */
static LLVMValueRef
emit_tex_sw_branch(struct vp_tr *t, LLVMValueRef c, LLVMBasicBlockRef sw, LLVMBasicBlockRef hw)
{
   return t->plain ? LLVMBuildCondBr(t->b, c, sw, hw) : emit_cold_branch(t, c, sw, hw);
}

/* vx vote.any (custom-0, funct3=1, funct7=1): rd = 1 when the predicate is set
 * in any ACTIVE lane (the warp's thread mask; an inactive lane does not vote),
 * whatever the warp size -- unlike a ballot, whose bits stop at XLEN. */
static LLVMValueRef
emit_vote_any(struct vp_tr *t, LLVMValueRef pred_i32)
{
   char s[48];
   int n = snprintf(s, sizeof s, ".insn r %u, 1, 1, $0, $1, x0", VP_RISCV_CUSTOM0);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "=r,r", 4,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { pred_i32 };
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 1, "vote_any"));
}

/* An asm call that always returns and never unwinds: it keeps its side effect
 * (its order against the other side-effecting calls), but code after it still
 * counts as executed whenever the call is, so LICM may hoist an invariant load
 * that follows it out of a loop. Without it, a texture loop recomputes every
 * descriptor field it reads on each iteration. */
static LLVMValueRef
vp_returns(struct vp_tr *t, LLVMValueRef call)
{
   static const char *const kinds[] = { "nounwind", "willreturn" };
   for (unsigned i = 0; i < 2; i++) {
      unsigned k = LLVMGetEnumAttributeKindForName(kinds[i], strlen(kinds[i]));
      LLVMAddCallSiteAttribute(call, LLVMAttributeFunctionIndex,
                               LLVMCreateEnumAttribute(t->ctx, k, 0));
   }
   return call;
}

/* vx ballot (custom-0, funct3=3, funct7=1): rd = per-lane predicate reduced to
 * a warp bitmask (bit i = lane i's predicate). Side-effecting so the optimizer
 * cannot hoist it across the divergent control flow whose mask it reports. */
static LLVMValueRef
emit_ballot(struct vp_tr *t, LLVMValueRef pred_i32)
{
   char s[48];
   int n = snprintf(s, sizeof s, ".insn r %u, 3, 1, $0, $1, x0", VP_RISCV_CUSTOM0);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "=r,r", 4,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { pred_i32 };
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 1, "ballot"));
}

/* vx shuffle (custom-0, funct7=1): rd = value from a source lane selected by
 * `funct3` (4=up, 5=down, 6=bfly, 7=idx) and the packed `bc` control operand
 * (mask<<12 | cval<<6 | bval). Whole-warp scope uses cval=0x3f, mask=0 (both
 * truncated to the lane-index width by hardware) — since NUM_ALU_LANES ==
 * NUM_THREADS a warp is one shuffle group. Side-effecting so it is not hoisted
 * across the divergence whose active mask decides which source lanes are live. */
static LLVMValueRef
emit_shfl(struct vp_tr *t, unsigned funct3, LLVMValueRef value, LLVMValueRef bc)
{
   char s[48];
   int n = snprintf(s, sizeof s, ".insn r %u, %u, 1, $0, $1, $2",
                    VP_RISCV_CUSTOM0, funct3);
   LLVMTypeRef args[2] = { t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 2, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "=r,r,r", 6,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[2] = { value, bc };
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 2, "shfl"));
}

/* A shuffle of a value of any lane type: the shfl instruction moves 32 bits, so
 * a 64-bit value moves as two halves and a narrower one (a bool arrives as i1
 * from the subgroup lowerings) is widened for transport and narrowed back. Type
 * preserving, so every caller sees the value's original type. */
static LLVMValueRef
emit_shfl_typed(struct vp_tr *t, unsigned funct3, LLVMValueRef value, LLVMValueRef bc)
{
   LLVMTypeRef vt = LLVMTypeOf(value);
   if (vt == t->i64) {
      LLVMValueRef lo = LLVMBuildTrunc(t->b, value, t->i32, "");
      LLVMValueRef hi = LLVMBuildTrunc(t->b,
         LLVMBuildLShr(t->b, value, LLVMConstInt(t->i64, 32, false), ""), t->i32, "");
      lo = LLVMBuildZExt(t->b, emit_shfl(t, funct3, lo, bc), t->i64, "");
      hi = LLVMBuildZExt(t->b, emit_shfl(t, funct3, hi, bc), t->i64, "");
      return LLVMBuildOr(t->b, lo,
                         LLVMBuildShl(t->b, hi, LLVMConstInt(t->i64, 32, false), ""),
                         "shfl64");
   }
   LLVMValueRef v32 = (vt == t->i32) ? value : LLVMBuildZExt(t->b, value, t->i32, "shfl_w");
   LLVMValueRef r   = emit_shfl(t, funct3, v32, bc);
   return (vt == t->i32) ? r : LLVMBuildTrunc(t->b, r, vt, "shfl_n");
}

/* shfl_up by a constant delta: bval=delta, cval=0x3f, mask=0 -> 0xFC0|delta. */
static LLVMValueRef
emit_shfl_up(struct vp_tr *t, LLVMValueRef value, unsigned delta)
{
   return emit_shfl_typed(t, 4, value, LLVMConstInt(t->i32, 0xFC0u | delta, false));
}

/* shfl_idx (gather): every lane reads `value` from source lane `src` (dynamic).
 * bval=src, cval=0x3f, mask=0 -> 0xFC0 | src. */
static LLVMValueRef
emit_shfl_idx(struct vp_tr *t, LLVMValueRef value, LLVMValueRef src)
{
   /* the source lane is a 6-bit field; anything wider would spill into cval */
   LLVMValueRef bc = LLVMBuildOr(t->b, LLVMConstInt(t->i32, 0xFC0u, false),
                                 LLVMBuildAnd(t->b, src, LLVMConstInt(t->i32, 0x3fu, false), ""),
                                 "shflidx_bc");
   return emit_shfl_typed(t, 7, value, bc);
}

static LLVMValueRef as_float(struct vp_tr *t, LLVMValueRef laneval, unsigned bits);
static LLVMValueRef from_float(struct vp_tr *t, LLVMValueRef fval, unsigned bits);
static LLVMValueRef norm_int_src(struct vp_tr *t, LLVMValueRef v, unsigned bits, bool sgn);

/* Combine two lane values of `bits` bits under a subgroup reduction op. They
 * are lane bit patterns (an 8/16-bit integer or a 16-bit float in the low bits
 * of an i32, a 64-bit value in an i64, a bool in an i1): an order compare
 * normalises a narrow integer by its signedness first, and a float op runs in
 * its compute type. Returns NULL (and clears t->ok) for an unmapped op. */
static LLVMValueRef
emit_scan_combine(struct vp_tr *t, nir_op rop, LLVMValueRef a, LLVMValueRef b, unsigned bits)
{
   switch (rop) {
   case nir_op_imin: case nir_op_imax:
      a = norm_int_src(t, a, bits, true);
      b = norm_int_src(t, b, bits, true);
      break;
   case nir_op_umin: case nir_op_umax:
      a = norm_int_src(t, a, bits, false);
      b = norm_int_src(t, b, bits, false);
      break;
   default:
      break;
   }
   switch (rop) {
   case nir_op_iadd: return LLVMBuildAdd(t->b, a, b, "");
   case nir_op_imul: return LLVMBuildMul(t->b, a, b, "");
   case nir_op_iand: return LLVMBuildAnd(t->b, a, b, "");
   case nir_op_ior:  return LLVMBuildOr(t->b, a, b, "");
   case nir_op_ixor: return LLVMBuildXor(t->b, a, b, "");
   case nir_op_imin: return LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntSLT, a, b, ""), a, b, "");
   case nir_op_imax: return LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntSGT, a, b, ""), a, b, "");
   case nir_op_umin: return LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntULT, a, b, ""), a, b, "");
   case nir_op_umax: return LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntUGT, a, b, ""), a, b, "");
   case nir_op_fadd: case nir_op_fmul: case nir_op_fmin: case nir_op_fmax: {
      LLVMValueRef fa = as_float(t, a, bits);
      LLVMValueRef fb = as_float(t, b, bits);
      LLVMValueRef fr =
         rop == nir_op_fadd ? LLVMBuildFAdd(t->b, fa, fb, "")
       : rop == nir_op_fmul ? LLVMBuildFMul(t->b, fa, fb, "")
       :                      emit_fminmax(t, rop == nir_op_fmax, fa, fb, bits);
      return from_float(t, fr, bits);
   }
   default:
      mesa_logw("vortexpipe: subgroup scan op %d unsupported", rop);
      VP_FAIL(t);
      return NULL;
   }
}

/* The identity element of a subgroup reduction op for a `bits`-bit value, in
 * the lane type `lt`. Seeds the first lane of an exclusive scan. Returns NULL
 * (clears ok) for an op with no identity mapping. */
static LLVMValueRef
emit_scan_identity(struct vp_tr *t, nir_op rop, unsigned bits, LLVMTypeRef lt)
{
   const uint64_t ones = bits >= 64 ? ~0ull : (1ull << bits) - 1u;
   const uint64_t smax = ones >> 1;               /* the largest signed value */
   const uint64_t smin = ~smax;                   /* the smallest, sign-extended */
   uint64_t one_f, inf_f;
   switch (bits) {
   case 16: one_f = 0x3C00u;               inf_f = 0x7C00u;               break;
   case 64: one_f = 0x3FF0000000000000ull; inf_f = 0x7FF0000000000000ull; break;
   default: one_f = 0x3F800000u;           inf_f = 0x7F800000u;           break;
   }
   const uint64_t sign_f = 1ull << (bits - 1);
   switch (rop) {
   case nir_op_iadd: case nir_op_ior: case nir_op_ixor: case nir_op_umax:
   case nir_op_fadd:
      return LLVMConstInt(lt, 0, false);
   case nir_op_imul:
      return LLVMConstInt(lt, 1, false);
   case nir_op_iand: case nir_op_umin:
      return LLVMConstInt(lt, ones, false);
   case nir_op_imin:
      return LLVMConstInt(lt, smax, false);
   case nir_op_imax:
      return LLVMConstInt(lt, smin, false);
   case nir_op_fmul:
      return LLVMConstInt(lt, one_f, false);
   case nir_op_fmin:
      return LLVMConstInt(lt, inf_f, false);
   case nir_op_fmax:
      return LLVMConstInt(lt, inf_f | sign_f, false);
   default:
      mesa_logw("vortexpipe: subgroup scan op %d has no identity", rop);
      VP_FAIL(t);
      return NULL;
   }
}

/* read a RISC-V CSR via inline asm: `csrr <rd>, <csr>` -> `ty` */
static LLVMValueRef
emit_csr_read_typed(struct vp_tr *t, unsigned csr, LLVMTypeRef ty, const char *name)
{
   char s[32];
   int n = snprintf(s, sizeof s, "csrr $0, %u", csr);
   LLVMTypeRef fnty = LLVMFunctionType(ty, NULL, 0, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "=r", 2,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   return LLVMBuildCall2(t->b, fnty, ia, NULL, 0, name);
}

/* A CSR holding a count or an index: i32 at either XLEN. */
static LLVMValueRef
emit_csr_read(struct vp_tr *t, unsigned csr, const char *name)
{
   return emit_csr_read_typed(t, csr, t->i32, name);
}

/* A CSR holding a device address, read at its full XLEN width. On rv64 the
 * local-memory window sits above 4 GiB (VX_MEM_LMEM_BASE_ADDR = 0x1FFF80000):
 * an i32 read would drop bit 32 and turn every CTA's shared-memory base into an
 * ordinary global address -- the same one on every core, so the workgroups of
 * different cores would share their "shared" memory. */
static LLVMValueRef
emit_csr_read_iptr(struct vp_tr *t, unsigned csr, const char *name)
{
   return emit_csr_read_typed(t, csr, t->iptr, name);
}

/* The nearest lower active lane of every lane, or -1 when there is none: the
 * highest set bit of the active mask below the lane. */
static LLVMValueRef
emit_prev_active_lane(struct vp_tr *t, LLVMValueRef lane, LLVMValueRef active)
{
   LLVMValueRef below = LLVMBuildAnd(t->b, active,
      LLVMBuildSub(t->b, LLVMBuildShl(t->b, LLVMConstInt(t->i32, 1, false), lane, ""),
                   LLVMConstInt(t->i32, 1, false), ""), "below");
   return LLVMBuildSub(t->b, LLVMConstInt(t->i32, 31, false),
                       emit_int_intrin(t, "ctlz", below), "prev_lane");
}

/* Inclusive prefix scan of `val` across the warp (subgroup) under reduction op
 * `rop`, by pointer jumping over the active lanes: every lane starts linked to
 * its nearest lower active lane, and each step combines the value of the lane
 * it links to and takes over that lane's link, doubling the number of active
 * lanes covered. It walks active lanes rather than lane distances, so any active
 * mask scans exactly -- a shfl from an inactive lane returns the reader's own
 * value, and stepping over one by distance would drop or double-count lanes for
 * a non-idempotent op (add/mul/xor). Five steps cover NT up to 32.
 *
 * `cluster` is the width of the lane group a clustered reduction folds over, or
 * 0 for the whole warp. It is a power of two; a link that leaves the lane's
 * cluster is cut, so no lane combines across the cluster boundary, and a cluster
 * holds at most `cluster` active lanes, so the scan stops at d == cluster.
 *
 * Returns the inclusive result (NULL + clears ok on an unmapped op). */
static LLVMValueRef
emit_subgroup_incl_scan(struct vp_tr *t, nir_op rop, LLVMValueRef val,
                        unsigned bits, unsigned cluster)
{
   LLVMValueRef acc    = val;
   LLVMValueRef lane   = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
   LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
   LLVMValueRef none   = LLVMConstInt(t->i32, (unsigned long long)-1, true);
   LLVMValueRef prev   = emit_prev_active_lane(t, lane, active);
   /* The lowest lane of this lane's cluster; a link below it leaves the cluster. */
   LLVMValueRef base   = cluster
      ? LLVMBuildAnd(t->b, lane, LLVMConstInt(t->i32, ~(cluster - 1u), false), "cbase")
      : LLVMConstInt(t->i32, 0, false);
   unsigned span = cluster ? cluster : 32u;
   for (unsigned d = 1; d < span && d <= 16u; d <<= 1) {
      LLVMValueRef linked = LLVMBuildICmp(t->b, LLVMIntSGE, prev, base, "linked");
      LLVMValueRef src    = LLVMBuildSelect(t->b, linked, prev, lane, "");
      LLVMValueRef nbr    = emit_shfl_idx(t, acc, src);
      LLVMValueRef comb   = emit_scan_combine(t, rop, acc, nbr, bits);
      if (!t->ok)
         return NULL;
      acc = LLVMBuildSelect(t->b, linked, comb, acc, "scan");
      if ((d << 1) < span && d < 16u)
         prev = LLVMBuildSelect(t->b, linked, emit_shfl_idx(t, prev, src), none, "");
   }
   return acc;
}

/* vx_barrier(): a workgroup execution barrier (custom-0, funct3=4).
 * The barrier id is the CTA id and the count is the CTA's warp count,
 * matching vx_spawn2.h's __syncthreads(). */
static void
emit_vx_barrier(struct vp_tr *t)
{
   char s[40];
   int n = snprintf(s, sizeof s, ".insn r %u, 4, 0, x0, $0, $1",
                    VP_RISCV_CUSTOM0);
   LLVMTypeRef args[2] = { t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx),
                                       args, 2, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "r,r", 3,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[2] = { emit_csr_read(t, VX_CSR_CTA_ID,   "cta_id"),
                         emit_csr_read(t, VX_CSR_CTA_SIZE, "cta_warps") };
   LLVMValueRef call = LLVMBuildCall2(t->b, fnty, ia, a, 2, "");
   /* Mark the barrier convergent: it must execute with the CTA's lanes
    * converged, so mid-level CFG passes (SimplifyCFG merging two branches on the
    * same divergent condition) must not duplicate it into, or sink it out of,
    * divergent control flow. Without this the barrier is placed inside a
    * divergent if and the workgroup never actually synchronizes. */
   unsigned conv = LLVMGetEnumAttributeKindForName("convergent", 10);
   LLVMAddCallSiteAttribute(call, LLVMAttributeFunctionIndex,
                            LLVMCreateEnumAttribute(t->ctx, conv, 0));
}

/* vx_wsync (custom-0, funct3=7): the warp waits until its earlier instructions
 * retire, so its loads and atomics have completed. */
static void
emit_vx_wsync(struct vp_tr *t)
{
   char s[40];
   int n = snprintf(s, sizeof s, ".insn r %u, 7, 0, x0, x0, x0", VP_RISCV_CUSTOM0);
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), NULL, 0, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "", 0,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMBuildCall2(t->b, fnty, ia, NULL, 0, "");
}

/* A NIR barrier, mapped by what it orders.
 *
 * A workgroup execution barrier waits until the arriving warp's earlier
 * accesses have reached the core's L1 and shared memory, which keep a line's
 * accesses in order, so at workgroup memory scope it orders global and shared
 * memory alike and needs no fence.
 * Otherwise global memory (buffers, images, device addresses) is reached
 * through the core's write-through L1, which other cores do not keep coherent,
 * so ordering it needs the device fence: the RISC-V fence waits for the warp's
 * accesses, drains the core's stores to the device's coherence point and drops
 * the L1's lines. The fence is only as strong as the barrier's semantics: a
 * release alone owes the drain and not the drop (fence rw,w), an acquire alone
 * the drop and not the drain (fence r,rw). Each fence holds the warp's LSU
 * block until the core's L1 has quiesced, so a needless one costs a memory
 * round trip for every warp of the core.
 * At workgroup scope an acquire alone needs no fence either: the workgroup's
 * warps share the core's L1, the releasing warp's own fence (or execution
 * barrier) has already put its accesses there, and the acquiring warp only has
 * to wait for its loads, as below.
 * Alone, a shared-memory barrier only has to wait for the warp's own loads and
 * atomics (an atomic whose result is unused is not scoreboard-tracked).
 *
 * A subgroup is one warp, whose active lanes run in lockstep, so a subgroup
 * execution barrier synchronizes nothing; the workgroup barrier must not
 * stand in for it, as a warp whose lanes all returned would never arrive. */
static void
emit_barrier(struct vp_tr *t, nir_intrinsic_instr *in)
{
   const mesa_scope exec_scope = nir_intrinsic_execution_scope(in);
   const mesa_scope mem_scope  = nir_intrinsic_memory_scope(in);
   const nir_variable_mode modes = nir_intrinsic_memory_modes(in);
   const nir_memory_semantics sem = nir_intrinsic_memory_semantics(in) &
                                    (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE);
   const bool cta_exec = exec_scope >= SCOPE_WORKGROUP;
   const bool cta_ordered = cta_exec && mem_scope <= SCOPE_WORKGROUP;
   bool global_fence = false, local_wait = false;
   if (mem_scope > SCOPE_INVOCATION) {
      const bool global = (modes & ~nir_var_mem_shared) != 0 && !cta_ordered;
      const bool cta_acquire = global && mem_scope <= SCOPE_WORKGROUP &&
                               sem == NIR_MEMORY_ACQUIRE;
      global_fence = global && !cta_acquire;
      local_wait   = cta_acquire ||
                     (!global && (modes & nir_var_mem_shared) && !cta_exec);
   }
   if (global_fence)
      LLVMBuildFence(t->b, sem == NIR_MEMORY_ACQUIRE ? LLVMAtomicOrderingAcquire :
                           sem == NIR_MEMORY_RELEASE ? LLVMAtomicOrderingRelease :
                                                       LLVMAtomicOrderingSequentiallyConsistent,
                     /*singleThread*/ false, "");
   else if (local_wait)
      emit_vx_wsync(t);
   if (cta_exec)
      emit_vx_barrier(t);
}

/* The address of input `loc`'s attribute for this invocation, from its
 * attribute-table entry (VP_ATTR_ENTRY_WORDS). An index at or past the entry's
 * limit lies (at least partly) outside its buffer: *oob is set and the address
 * is redirected to the table entry itself, which is always readable, so the
 * caller can fetch unconditionally and zero the result. The fields are i32 on
 * the wire even on rv64, so base is widened to iptr before the arithmetic. */
static LLVMValueRef
emit_vs_attr_addr(struct vp_tr *t, unsigned loc, LLVMValueRef *oob)
{
   LLVMValueRef ent = LLVMBuildAdd(t->b, t->attr_table,
      vp_iptr_const(t, loc * VP_ATTR_ENTRY_BYTES), "");
   LLVMValueRef word[VP_ATTR_ENTRY_WORDS];
   static const char *const name[VP_ATTR_ENTRY_WORDS] = {
      "attrbase", "attrstride", "attrdiv", "attrlimit" };
   for (unsigned k = 0; k < VP_ATTR_ENTRY_WORDS; k++) {
      word[k] = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildIntToPtr(t->b, LLVMBuildAdd(t->b, ent, vp_iptr_const(t, 4 * k), ""),
                           t->ptr, ""), name[k]);
   }
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef per_vertex = LLVMBuildICmp(t->b, LLVMIntEQ, word[2], zero, "");
   /* The divide is guarded to 1 on the per-vertex path: it is dead there, but
    * a udiv by the zero that marks that path is poison, not an ignored value. */
   LLVMValueRef safe_div = LLVMBuildSelect(t->b, per_vertex,
      LLVMConstInt(t->i32, 1, false), word[2], "");
   /* An instance-rate attribute indexes from the first instance: divisor d
    * gives first + instance/d, and Vulkan's divisor 0 arrives as UINT32_MAX,
    * which leaves every instance on the first. */
   LLVMValueRef inst  = t->instance ? t->instance : zero;
   LLVMValueRef first = t->first_instance ? t->first_instance : zero;
   LLVMValueRef index = LLVMBuildSelect(t->b, per_vertex, t->vid,
      LLVMBuildAdd(t->b, first, LLVMBuildUDiv(t->b, inst, safe_div, ""), ""), "attridx");
   *oob = LLVMBuildICmp(t->b, LLVMIntUGE, index, word[3], "attroob");
   LLVMValueRef offset = LLVMBuildMul(t->b, index, word[1], "");
   LLVMValueRef addr = LLVMBuildAdd(t->b, vp_to_iptr(t, word[0]),
                                    vp_to_iptr(t, offset), "vsin");
   return LLVMBuildSelect(t->b, *oob, ent, addr, "vsin_safe");
}

/* Load `bytes` (1, 2, 4 or 8) at addr + off, widened to i32 (i64 for 8). An
 * unaligned load is compiled from byte loads. */
static LLVMValueRef
emit_vs_ld(struct vp_tr *t, LLVMValueRef addr, unsigned off, unsigned bytes, bool sgn,
           bool unaligned)
{
   LLVMTypeRef ty = bytes == 1 ? t->i8 :
                    bytes == 2 ? LLVMInt16TypeInContext(t->ctx) :
                    bytes == 4 ? t->i32 : t->i64;
   LLVMValueRef p = LLVMBuildIntToPtr(t->b,
      LLVMBuildAdd(t->b, addr, vp_iptr_const(t, off), ""), t->ptr, "");
   LLVMValueRef v = LLVMBuildLoad2(t->b, ty, p, "vin");
   LLVMSetAlignment(v, unaligned ? 1 : bytes);
   if (bytes >= 4)
      return v;
   return sgn ? LLVMBuildSExt(t->b, v, t->i32, "") : LLVMBuildZExt(t->b, v, t->i32, "");
}

/* An unsigned small float (5-bit exponent, `mbits` mantissa, optional sign at
 * bit `mbits`+5) to f32 bits: half floats and the 11/10-bit packed floats. */
static LLVMValueRef
emit_small_float(struct vp_tr *t, LLVMValueRef v, unsigned mbits, bool has_sign)
{
   LLVMValueRef e = LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, v,
      LLVMConstInt(t->i32, mbits, false), ""), LLVMConstInt(t->i32, 31, false), "");
   LLVMValueRef m = LLVMBuildAnd(t->b, v, LLVMConstInt(t->i32, (1u << mbits) - 1, false), "");
   LLVMValueRef mhi = LLVMBuildShl(t->b, m, LLVMConstInt(t->i32, 23 - mbits, false), "");
   LLVMValueRef norm = LLVMBuildOr(t->b, LLVMBuildShl(t->b,
      LLVMBuildAdd(t->b, e, LLVMConstInt(t->i32, 127 - 15, false), ""),
      LLVMConstInt(t->i32, 23, false), ""), mhi, "");
   LLVMValueRef inf = LLVMBuildOr(t->b, LLVMConstInt(t->i32, 0x7f800000, false), mhi, "");
   /* A denormal is m * 2^(-14 - mbits), exact in f32. */
   LLVMValueRef den = LLVMBuildBitCast(t->b, LLVMBuildFMul(t->b,
      LLVMBuildUIToFP(t->b, m, t->f32, ""),
      LLVMConstReal(t->f32, ldexp(1.0, -14 - (int)mbits)), ""), t->i32, "");
   LLVMValueRef r = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntEQ, e, LLVMConstInt(t->i32, 0, false), ""), den,
      LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntEQ, e, LLVMConstInt(t->i32, 31, false), ""), inf,
         norm, ""), "");
   if (has_sign) {
      LLVMValueRef sbit = LLVMBuildShl(t->b, LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, v,
         LLVMConstInt(t->i32, mbits + 5, false), ""), LLVMConstInt(t->i32, 1, false), ""),
         LLVMConstInt(t->i32, 31, false), "");
      r = LLVMBuildOr(t->b, r, sbit, "");
   }
   return r;
}

/* One format channel, already widened to i32 (sign-extended for a signed
 * channel), converted to what the shader reads: f32 bits for a float input,
 * the integer for a pure-integer one. */
static LLVMValueRef
emit_vs_convert(struct vp_tr *t, const struct util_format_channel_description *ch,
                LLVMValueRef v)
{
   const unsigned n = ch->size;
   switch (ch->type) {
   case UTIL_FORMAT_TYPE_FLOAT:
      if (n == 16)
         return emit_small_float(t, v, 10, true);
      if (n == 11 || n == 10)
         return emit_small_float(t, v, n - 5, false);
      if (n != 32 && n != 64)
         VP_FAIL(t);
      return v;
   case UTIL_FORMAT_TYPE_UNSIGNED:
   case UTIL_FORMAT_TYPE_SIGNED: {
      const bool sgn = ch->type == UTIL_FORMAT_TYPE_SIGNED;
      if (ch->pure_integer)
         return v;
      LLVMValueRef f = sgn ? LLVMBuildSIToFP(t->b, v, t->f32, "")
                           : LLVMBuildUIToFP(t->b, v, t->f32, "");
      if (ch->normalized) {
         const double max = sgn ? ldexp(1.0, n - 1) - 1.0 : ldexp(1.0, n) - 1.0;
         f = LLVMBuildFDiv(t->b, f, LLVMConstReal(t->f32, max), "");
         if (sgn) {
            /* The most negative code maps below -1; snorm clamps it. */
            LLVMValueRef m1 = LLVMConstReal(t->f32, -1.0);
            f = LLVMBuildSelect(t->b,
               LLVMBuildFCmp(t->b, LLVMRealOLT, f, m1, ""), m1, f, "");
         }
      }
      return LLVMBuildBitCast(t->b, f, t->i32, "");
   }
   default:
      VP_FAIL(t);
      return v;
   }
}

/* load_input of a vertex attribute stored as `fmt`: every channel the shader
 * reads is fetched at its own width, converted, and placed by the format's
 * swizzle; components the format lacks read 0, except the fourth, which reads
 * 1 (1.0 for a float input). An out-of-range fetch reads zeros. */
static void
emit_vs_fetch(struct vp_tr *t, unsigned loc, unsigned comp, unsigned ncomp,
              unsigned bits, unsigned def_index)
{
   const enum pipe_format fmt = (t->vs_fetch && loc < VP_MAX_VERTEX_ATTRIBS)
      ? (enum pipe_format)t->vs_fetch->format[loc] : PIPE_FORMAT_NONE;
   const bool unal = t->vs_fetch && loc < VP_MAX_VERTEX_ATTRIBS &&
                     (t->vs_fetch->unaligned >> loc & 1u);
   LLVMValueRef oob;
   LLVMValueRef addr = emit_vs_attr_addr(t, loc, &oob);
   LLVMTypeRef  ty   = bits == 64 ? t->i64 : t->i32;
   LLVMValueRef zero = LLVMConstInt(ty, 0, false);

   if (fmt == PIPE_FORMAT_NONE) {
      /* Raw components: 32-bit, or 64-bit with `comp` in 32-bit units. */
      for (unsigned c = 0; c < ncomp; c++) {
         const unsigned off = bits == 64 ? (comp + 2 * c) * 4u : (comp + c) * 4u;
         LLVMValueRef v = emit_vs_ld(t, addr, off, bits / 8, false, unal);
         ssa_set(t, def_index, c, LLVMBuildSelect(t->b, oob, zero, v, "in"));
      }
      return;
   }

   const struct util_format_description *desc = util_format_description(fmt);
   /* The packed floats are the two non-plain layouts a vertex buffer takes; the
    * 11/10-bit one decodes through the packed-word path like any plain format. */
   if (!desc || (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN &&
                 fmt != PIPE_FORMAT_R11G11B10_FLOAT &&
                 fmt != PIPE_FORMAT_R9G9B9E5_FLOAT)) {
      VP_FAIL(t);
      return;
   }
   const bool is_int = util_format_is_pure_integer(fmt);
   LLVMValueRef chan[4] = { NULL };
   LLVMValueRef word = NULL;
   if (!desc->is_array)
      word = emit_vs_ld(t, addr, 0, desc->block.bits / 8, false, unal);
   if (fmt == PIPE_FORMAT_R9G9B9E5_FLOAT) {
      /* Three 9-bit mantissas share the 5-bit exponent in bits 31:27, and a
       * channel is m * 2^(e - 15 - 9). 2^(e - 24) is a normal f32 for every e. */
      LLVMValueRef e = LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, 27, false), "");
      LLVMValueRef scale = LLVMBuildBitCast(t->b, LLVMBuildShl(t->b,
         LLVMBuildAdd(t->b, e, LLVMConstInt(t->i32, 127 - 24, false), ""),
         LLVMConstInt(t->i32, 23, false), ""), t->f32, "");
      for (unsigned c = 0; c < 3; c++) {
         LLVMValueRef m = LLVMBuildAnd(t->b,
            LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, 9 * c, false), ""),
            LLVMConstInt(t->i32, 0x1ff, false), "");
         chan[c] = LLVMBuildBitCast(t->b,
            LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, m, t->f32, ""), scale, ""),
            t->i32, "");
      }
   }
   for (unsigned c = 0; c < ncomp; c++) {
      const unsigned want = (bits == 64 ? comp / 2 : comp) + c;
      const unsigned sw = desc->swizzle[want];
      LLVMValueRef v;
      if (sw <= PIPE_SWIZZLE_W) {
         if (!chan[sw]) {
            const struct util_format_channel_description *ch = &desc->channel[sw];
            const bool sgn = ch->type == UTIL_FORMAT_TYPE_SIGNED;
            LLVMValueRef raw;
            if (word) {
               raw = LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, ch->shift, false), "");
               if (ch->size < 32) {
                  const unsigned up = 32 - ch->size;
                  raw = LLVMBuildShl(t->b, raw, LLVMConstInt(t->i32, up, false), "");
                  raw = sgn ? LLVMBuildAShr(t->b, raw, LLVMConstInt(t->i32, up, false), "")
                            : LLVMBuildLShr(t->b, raw, LLVMConstInt(t->i32, up, false), "");
               }
            } else {
               raw = emit_vs_ld(t, addr, ch->shift / 8, ch->size / 8, sgn, unal);
            }
            chan[sw] = emit_vs_convert(t, ch, raw);
         }
         v = chan[sw];
         if (LLVMTypeOf(v) != ty)
            v = bits == 64 ? LLVMBuildZExt(t->b, v, ty, "") : LLVMBuildTrunc(t->b, v, ty, "");
         v = LLVMBuildSelect(t->b, oob, zero, v, "in");
      } else if (sw == PIPE_SWIZZLE_1) {
         v = is_int ? LLVMConstInt(ty, 1, false)
           : bits == 64 ? LLVMConstInt(ty, 0x3ff0000000000000ull, false)
                        : LLVMConstInt(ty, 0x3f800000u, false);
      } else {
         v = zero;
      }
      ssa_set(t, def_index, c, v);
   }
}

/* A vertex-shader input deref resolved to its attribute location: a variable,
 * or a constant element of an input array or matrix (one location each).
 * False for anything else. */
static bool
vp_vs_input_deref_loc(nir_deref_instr *d, unsigned *loc, unsigned *comp)
{
   unsigned extra = 0;
   while (d->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(d->arr.index))
         return false;
      nir_deref_instr *parent = nir_deref_instr_parent(d);
      if (glsl_type_is_vector(parent->type))
         return false;
      extra += (unsigned)nir_src_as_uint(d->arr.index) *
               glsl_count_attribute_slots(d->type, true);
      d = parent;
   }
   if (d->deref_type != nir_deref_type_var || d->var->data.mode != nir_var_shader_in)
      return false;
   *loc  = d->var->data.driver_location + extra;
   *comp = d->var->data.location_frac;
   return true;
}

/* byte size of a glsl type (32- or 64-bit scalars/vectors, arrays). */
static unsigned
glsl_bytes(const struct glsl_type *gt)
{
   if (glsl_type_is_array(gt))
      return glsl_get_length(gt) * glsl_bytes(glsl_get_array_element(gt));
   if (glsl_type_is_struct_or_ifc(gt)) {
      unsigned n = 0;
      for (unsigned i = 0; i < glsl_get_length(gt); i++)
         n += glsl_bytes(glsl_get_struct_field(gt, i));
      return n;
   }
   /* A bool takes a word, as in the GLSL layouts, so what follows it stays
    * aligned: at 1/8 byte it took none, and every element of a bool array (a
    * ray-query array's committed front face, in lavapipe's software walk,
    * which a device without the RTU -- misa ext bit 11 -- runs) shared one
    * address. */
   return glsl_get_components(gt) *
          (glsl_get_bit_size(gt) == 1 ? 4u : glsl_get_bit_size(gt) / 8u);
}

/* Bytes a varying of type `gt` takes in a vertex record or a fragment input
 * record: a 16-byte slot per location. Array elements, matrix columns and
 * struct members each start on a location of their own, so a value's place is
 * 16 * location + 4 * component wherever it sits in its variable -- the place
 * the fragment stage, the capture and the other variables packed into the same
 * locations by component all agree on. */
static unsigned
vp_io_bytes(const struct glsl_type *gt)
{
   return 16u * MAX2(glsl_count_attribute_slots(gt, false), 1u);
}

/* Does the type hold a struct anywhere. */
static bool
vp_type_has_struct(const struct glsl_type *gt)
{
   return glsl_type_is_struct_or_ifc(glsl_without_array(gt));
}

/* Is the deref inside a variable laid out by location: a vertex output, a
 * fragment input or a fragment output (a 16-byte render-target slot per
 * element of an output array), other than a compact clip/cull array, which
 * packs four elements to a location; or a temporary holding a struct, which takes the
 * same layout so every member starts aligned. */
static bool
vp_deref_by_location(const struct vp_tr *t, nir_deref_instr *d)
{
   const nir_variable *root = nir_deref_instr_get_variable(d);
   if (!root || root->data.compact)
      return false;
   return ((t->is_vs || t->is_ms) && root->data.mode == nir_var_shader_out) ||
          (t->is_fs && (root->data.mode == nir_var_shader_in ||
                        root->data.mode == nir_var_shader_out)) ||
          ((t->is_gs || t->is_tcs || t->is_tes) &&
           (root->data.mode == nir_var_shader_out || root->data.mode == nir_var_shader_in)) ||
          (root->data.mode == nir_var_function_temp && vp_type_has_struct(root->type));
}

/* The vectors of a varying of type `gt` laid out by location from byte `off`:
 * each one's offset and its 32-bit words, appended to offs/words from *n, up to
 * `cap`. False past `cap`. */
static bool
vp_io_leaves(const struct glsl_type *gt, unsigned off, unsigned *offs, unsigned *words,
             unsigned *n, unsigned cap)
{
   if (glsl_type_is_array(gt) || glsl_type_is_matrix(gt)) {
      const struct glsl_type *e = glsl_type_is_array(gt) ? glsl_get_array_element(gt)
                                                         : glsl_get_column_type(gt);
      const unsigned len = glsl_type_is_array(gt) ? glsl_get_length(gt)
                                                  : glsl_get_matrix_columns(gt);
      for (unsigned i = 0; i < len; i++) {
         if (!vp_io_leaves(e, off + i * vp_io_bytes(e), offs, words, n, cap))
            return false;
      }
      return true;
   }
   if (glsl_type_is_struct_or_ifc(gt)) {
      for (unsigned i = 0; i < glsl_get_length(gt); i++) {
         const struct glsl_type *f = glsl_get_struct_field(gt, i);
         if (!vp_io_leaves(f, off, offs, words, n, cap))
            return false;
         off += vp_io_bytes(f);
      }
      return true;
   }
   if (*n >= cap)
      return false;
   offs[*n] = off;
   words[*n] = glsl_bytes(gt) / 4u;
   (*n)++;
   return true;
}

/* LLVM storage type for a glsl type; each scalar is an i32 or i64. */
static LLVMTypeRef
glsl_to_llvm(struct vp_tr *t, const struct glsl_type *gt)
{
   if (glsl_type_is_array(gt))
      return LLVMArrayType(glsl_to_llvm(t, glsl_get_array_element(gt)),
                           glsl_get_length(gt));
   LLVMTypeRef scalar = glsl_get_bit_size(gt) == 64 ? t->i64 : t->i32;
   unsigned n = glsl_get_components(gt);
   return n > 1 ? LLVMArrayType(scalar, n) : scalar;
}

static struct vp_var *
vp_var_find(struct vp_tr *t, const nir_variable *v)
{
   for (unsigned i = 0; i < t->nvars; i++)
      if (t->vars[i].var == v)
         return &t->vars[i];
   return NULL;
}

static void
emit_load_const(struct vp_tr *t, nir_load_const_instr *lc)
{
   for (unsigned c = 0; c < lc->def.num_components; c++) {
      LLVMValueRef v =
         lc->def.bit_size == 64 ? LLVMConstInt(t->i64, lc->value[c].u64, false)
       : lc->def.bit_size == 1  ? LLVMConstInt(LLVMInt1TypeInContext(t->ctx),
                                               lc->value[c].b, false)
       :                          LLVMConstInt(t->i32, lc->value[c].u32, false);
      ssa_set(t, lc->def.index, c, v);
   }
}

/* the LLVM float / integer type matching a NIR scalar bit size --
 * the translator carries f64 values as i64 bit patterns (rv32 has no
 * D extension; the .vxbin compiler lowers f64 ops to soft-float). */
static LLVMTypeRef
fty(struct vp_tr *t, unsigned bits) {
   return bits == 64 ? t->f64
        : bits == 16 ? LLVMHalfTypeInContext(t->ctx)
                     : t->f32;
}
static LLVMTypeRef
ity(struct vp_tr *t, unsigned bits) { return bits == 64 ? t->i64 : t->i32; }

/* Compute float type. Vortex has an f32/f64 FPU but NO half hardware (Zfh is
 * off), and the RISC-V backend cannot lower `half` ops in Vortex's divergent
 * codegen. So fp16 is computed in f32 exactly as a GPU without native f16 does:
 * promote to f32, do the op, round the single result back to f16. cty() is the
 * type the arithmetic runs in (f32 for 16- and 32-bit, f64 for 64-bit). */
static LLVMTypeRef
cty(struct vp_tr *t, unsigned bits) { return bits == 64 ? t->f64 : t->f32; }

/* Float ALU operands live in the lane as their IEEE bit pattern in an integer:
 * i32 for 16- and 32-bit (a 16-bit value occupies the low half), i64 for 64-bit.
 * as_float() recovers the compute-typed float for an op; from_float() packs a
 * result back. A 16-bit float is unpacked as its half bit pattern then widened
 * to f32 for the arithmetic; from_float() truncates the f32 result back to f16
 * (one correctly-rounded step), so denormals and rounding stay f16-accurate
 * without ever emitting a native `half` operation. */
static LLVMValueRef
as_float(struct vp_tr *t, LLVMValueRef laneval, unsigned bits) {
   if (bits == 16) {
      LLVMValueRef h = LLVMBuildTrunc(t->b, laneval,
                                      LLVMInt16TypeInContext(t->ctx), "");
      LLVMValueRef hf = LLVMBuildBitCast(t->b, h,
                                         LLVMHalfTypeInContext(t->ctx), "");
      return LLVMBuildFPExt(t->b, hf, t->f32, "");
   }
   return LLVMBuildBitCast(t->b, laneval, fty(t, bits), "");
}
static LLVMValueRef
from_float(struct vp_tr *t, LLVMValueRef fval, unsigned bits) {
   if (bits == 16) {
      LLVMValueRef hf = LLVMBuildFPTrunc(t->b, fval,
                                         LLVMHalfTypeInContext(t->ctx), "");
      LLVMValueRef h  = LLVMBuildBitCast(t->b, hf,
                                         LLVMInt16TypeInContext(t->ctx), "");
      return LLVMBuildZExt(t->b, h, t->i32, "");
   }
   return LLVMBuildBitCast(t->b, fval, ity(t, bits), "");
}

/* Normalize a `bits`-wide integer held in the i32 lane before a signed (sgn) or
 * unsigned read. Sub-32-bit arithmetic (iadd/imul/ishl/...) is done in i32 and
 * can leave dirty high bits, so a signed consumer must sign-extend and an
 * unsigned consumer must mask from the true width. No-op for >=32-bit sources
 * or values already at their native LLVM width (i64). */
static LLVMValueRef
norm_int_src(struct vp_tr *t, LLVMValueRef v, unsigned bits, bool sgn) {
   if (bits >= 32 || LLVMTypeOf(v) != t->i32)
      return v;
   if (sgn) {
      unsigned sh = 32 - bits;
      return LLVMBuildAShr(t->b,
                LLVMBuildShl(t->b, v, LLVMConstInt(t->i32, sh, false), ""),
                LLVMConstInt(t->i32, sh, false), "sext");
   }
   return LLVMBuildAnd(t->b, v, LLVMConstInt(t->i32, (1u << bits) - 1, false),
                       "zext");
}

/* ALU source `s`, normalized from its NIR width for a signed or unsigned read. */
static LLVMValueRef
alu_src_int(struct vp_tr *t, nir_alu_instr *alu, unsigned s, unsigned comp,
            bool sgn)
{
   return norm_int_src(t, alu_src(t, alu, s, comp),
                       nir_src_bit_size(alu->src[s].src), sgn);
}

/* A NIR shift count is taken modulo the shifted operand's width; an LLVM shift
 * by the full width or more is poison. */
static LLVMValueRef
alu_shift_count(struct vp_tr *t, nir_alu_instr *alu, unsigned comp,
                LLVMTypeRef ty)
{
   const unsigned bits = nir_src_bit_size(alu->src[0].src);
   return LLVMBuildAnd(t->b, vp_int_cast(t, alu_src(t, alu, 1, comp), ty),
                       LLVMConstInt(ty, bits - 1, false), "shcnt");
}

/* Exact-width integer type for a memory access element (i8/i16/i32/i64).
 * Distinct from the lane ABI type ity() (only i32/i64): a sub-32-bit access
 * must touch exactly bit_size/8 bytes. Loading/storing at the wider lane type
 * would over-read or over-write the neighbouring element — and a widened store
 * that straddles a 64B device block corrupts memory outright. */
static LLVMTypeRef
mem_ty(struct vp_tr *t, unsigned bits) {
   return LLVMIntTypeInContext(t->ctx, bits);
}

static LLVMValueRef vp_invariant_load(struct vp_tr *t, LLVMValueRef load);
static LLVMValueRef vp_launch_invariant_load(struct vp_tr *t, LLVMValueRef load);

/* Load a bit_size-wide integer from p, widened (zero-extended) to the lane ABI
 * type so downstream ops see a normal i32/i64 SSA value. A bool stays i1, the
 * type of every other 1-bit SSA value (constants, compares, phis, undefs): an
 * i32 bool met an i1 phi wherever a loaded bool crossed a branch (a ray-query
 * array's committed front face in lavapipe's software walk, which a device
 * without the RTU -- misa ext bit 11 -- runs), the module failed to verify and
 * the launch fell back to llvmpipe. `invariant`: launch data the host writes
 * before the launch (vp_launch_invariant_load). */
static LLVMValueRef
vp_load_mem_ex(struct vp_tr *t, unsigned bits, LLVMValueRef p, const char *nm, bool invariant) {
   LLVMValueRef raw = LLVMBuildLoad2(t->b, mem_ty(t, bits), p, nm);
   if (invariant)
      vp_launch_invariant_load(t, raw);
   if (bits > 1 && bits < 32)
      return LLVMBuildZExt(t->b, raw, ity(t, bits), "");
   return raw;
}

static LLVMValueRef
vp_load_mem(struct vp_tr *t, unsigned bits, LLVMValueRef p, const char *nm) {
   return vp_load_mem_ex(t, bits, p, nm, false);
}

/* Truncate a lane ABI value to the bit_size-wide memory element before storing,
 * so the backend emits a byte/half store rather than a full word. */
static LLVMValueRef
vp_store_mem_val(struct vp_tr *t, unsigned bits, LLVMValueRef v) {
   if (bits < 32)
      return LLVMBuildTrunc(t->b, v, mem_ty(t, bits), "");
   return v;
}

/* quad-derivative helper (defined with the other Vortex intrinsics, below). */
static LLVMValueRef emit_quad_deriv(struct vp_tr *t, LLVMValueRef value,
                                    unsigned dir);

/* i32 load from an iptr address (defined with the fragment wrapper, below). */
static LLVMValueRef emit_load_i32(struct vp_tr *t, LLVMValueRef addr);
static void emit_store_i32(struct vp_tr *t, LLVMValueRef addr, LLVMValueRef val);

/* An identity the optimizer cannot see through: an empty asm whose output is
 * tied to its input, so it costs no instruction and yields a value with no
 * known provenance. */
static LLVMValueRef
emit_opaque(struct vp_tr *t, LLVMValueRef v)
{
   LLVMTypeRef ty = LLVMTypeOf(v);
   LLVMTypeRef args[1] = { ty };
   LLVMTypeRef fnty = LLVMFunctionType(ty, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, "", 0, "=r,0", 4,
                                      /*HasSideEffects*/ false, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { v };
   return LLVMBuildCall2(t->b, fnty, ia, a, 1, "opaque");
}

/* Mark `v` warp-uniform for the Vortex divergence analysis: a branch on it
 * takes no split/join. llvm.riscv.vx.uniform is a hint the backend strips
 * before instruction selection; only a value that is the same in every active
 * lane may carry it. */
static LLVMValueRef
emit_vx_uniform(struct vp_tr *t, LLVMValueRef v)
{
   LLVMTypeRef ty = LLVMTypeOf(v);
   const unsigned w = LLVMGetIntTypeWidth(ty);
   char nm[48];
   snprintf(nm, sizeof nm, "llvm.riscv.vx.uniform.i%u.i%u", w, w);
   LLVMTypeRef fty = LLVMFunctionType(ty, &ty, 1, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, nm);
   if (!fn)
      fn = LLVMAddFunction(t->mod, nm, fty);
   return LLVMBuildCall2(t->b, fty, fn, &v, 1, "uni");
}

/* A TFU function of an f32: "rcp" (0.834 ULP), "rsqrt" (1.257 ULP), "ex2"
 * (0.964 ULP), "lg2" (1.093 ULP; absolute 2^-23.25 in [0.5, 2]), "sinpi" or
 * "cospi" (absolute 2^-22.33). Specials are IEEE's, with NaN the canonical
 * quiet NaN; a subnormal input reads as zero. */
static LLVMValueRef
emit_tfu(struct vp_tr *t, const char *op, LLVMValueRef x)
{
   char nm[32];
   snprintf(nm, sizeof nm, "llvm.riscv.vx.tfu.%s", op);
   LLVMTypeRef fty = LLVMFunctionType(t->f32, &t->f32, 1, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, nm);
   if (!fn)
      fn = LLVMAddFunction(t->mod, nm, fty);
   return LLVMBuildCall2(t->b, fty, fn, &x, 1, op);
}

/* Say a load reads memory nothing changes while the shader runs, so the
 * optimizer may share it with another load of the same address across the
 * stores and side-effecting asm between them, and hoist it out of a loop.
 * Used for the translation table (only a range's dirty word is ever stored),
 * the launch's arg block and constant-buffer table, descriptors, and the data
 * of load_ubo and load_push_constant (NIR: CAN_REORDER): the host writes all
 * of them before the launch and no shader store reaches them. Without it any
 * side-effecting asm in a loop (RTU, CSR, texture: LLVM must assume it touches
 * memory) pins these loads in the loop, and everything computed from them
 * with it. */
static LLVMValueRef
vp_invariant_load(struct vp_tr *t, LLVMValueRef load)
{
   LLVMSetMetadata(load, LLVMGetMDKindIDInContext(t->ctx, "invariant.load", 14),
                   LLVMMetadataAsValue(t->ctx, LLVMMDNodeInContext2(t->ctx, NULL, 0)));
   return load;
}

/* vp_invariant_load for host-written launch data: the arg block, the
 * constant-buffer table, descriptors, UBO and push-constant data. A `plain`
 * kernel leaves them unmarked; the translation-table marks above stay. */
static LLVMValueRef
vp_launch_invariant_load(struct vp_tr *t, LLVMValueRef load)
{
   return t->plain ? load : vp_invariant_load(t, load);
}

/* The translation's result, computed where it is: an empty asm (no
 * instruction) the optimizer can neither look through nor move. Left free,
 * it sinks the result's arithmetic to the access, so between a translation
 * and its access the pieces stay live (the hit, the offset, the device
 * address) instead of one value, and a shader that translates many addresses
 * before using any spills (binding_model.buffer_device_address set7 depth2
 * convertuvec2: 93 translations, spills 1041 words, +34% cycles without it).
 * Only the low, pointer-sized half is pinned: it is all the device uses. */
static LLVMValueRef
emit_bda_pin(struct vp_tr *t, LLVMBuilderRef b, LLVMValueRef v)
{
   LLVMTypeRef ty = t->iptr;
   LLVMTypeRef fnty = LLVMFunctionType(ty, &ty, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, "", 0, "=r,0", 4,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a = LLVMTypeOf(v) == ty ? v : LLVMBuildTrunc(b, v, ty, "");
   LLVMValueRef r = LLVMBuildCall2(b, fnty, ia, &a, 1, "pinned");
   return LLVMTypeOf(v) == ty ? r : LLVMBuildZExt(b, r, LLVMTypeOf(v), "");
}

/* vp_bda_xlate_{r,w}(table, addr, count, nblk, base, shift, wsize, index):
 * find the range of the translation table holding `addr` and return that
 * memory's device address for it (marking the range dirty on a write), or
 * `addr` itself when no range holds it -- a device address the driver formed,
 * not an application's. The table header's fields come in as arguments: the
 * stage reads them once (emit_bda_header), not at every translation.
 *
 * The ranges are sorted and disjoint, so the only one that can hold `addr` is
 * the last whose start is <= addr: the candidate. Every lane finds it without
 * a branch that depends on its address -- a branchy per-lane search costs a
 * split/join and a predicate re-check at every step even when the lanes agree.
 * With a block index (vp_bda_begin) the candidate is one load: the block
 * holding the address names it, and an address outside the window names the
 * sentinel; the candidate's window-relative start and size then decide in
 * 32 bits. Without an index, a lower-bound search whose loop runs on the
 * range count alone (the same in every lane) has each lane select which half
 * to keep, and the candidate's host start and size decide. Either way the
 * table's empty sentinel range after the last one keeps the candidate a
 * readable entry, even in an empty table, and a store that hits no range
 * marks the sentinel, which the host never reads.
 *
 * So a translation is two dependent loads (index, then the range's start,
 * size and device address) after the header -- the old binary search's
 * first probe alone was three (count, then start, then end). */
static void
emit_bda_fn(struct vp_tr *t, bool is_write)
{
   LLVMTypeRef params[8] = { t->ptr, t->i64, t->i32, t->i32, t->i64,
                             t->i32, t->i32, t->ptr };
   t->bda_fn_ty = LLVMFunctionType(t->i64, params, 8, false);
   LLVMValueRef fn = LLVMAddFunction(t->mod, is_write ? "vp_bda_xlate_w" : "vp_bda_xlate_r",
                                     t->bda_fn_ty);
   t->bda_fn[is_write] = fn;
   LLVMSetLinkage(fn, LLVMInternalLinkage);
   /* A read translation reads only the table, which nothing changes while the
    * shader runs: to the optimizer it is a pure function of its arguments, so
    * a second translation of the same address -- a load after a store to it,
    * say -- reuses the first across the stores between them. A write
    * translation marks its range and stays as it is. */
   if (!is_write) {
      LLVMAddAttributeAtIndex(fn, LLVMAttributeFunctionIndex,
         LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName("memory", 6), 0));
      static const char *const fn_attrs[] = { "nounwind", "willreturn" };
      for (unsigned i = 0; i < ARRAY_SIZE(fn_attrs); i++)
         LLVMAddAttributeAtIndex(fn, LLVMAttributeFunctionIndex,
            LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName(fn_attrs[i],
                                    strlen(fn_attrs[i])), 0));
   }
   LLVMValueRef tab = LLVMGetParam(fn, 0);
   LLVMValueRef addr = LLVMGetParam(fn, 1);
   LLVMValueRef count = LLVMGetParam(fn, 2);
   LLVMValueRef nblk = LLVMGetParam(fn, 3);
   LLVMValueRef wbase = LLVMGetParam(fn, 4);
   LLVMValueRef shift = LLVMGetParam(fn, 5);
   LLVMValueRef wsize = LLVMGetParam(fn, 6);
   LLVMValueRef index = LLVMGetParam(fn, 7);

   LLVMBuilderRef b = LLVMCreateBuilderInContext(t->ctx);
   LLVMBuilderRef saved_b = t->b;
   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");
   LLVMBasicBlockRef direct = LLVMAppendBasicBlockInContext(t->ctx, fn, "direct");
   LLVMBasicBlockRef search = LLVMAppendBasicBlockInContext(t->ctx, fn, "search");
   LLVMBasicBlockRef loop  = LLVMAppendBasicBlockInContext(t->ctx, fn, "loop");
   LLVMBasicBlockRef body  = LLVMAppendBasicBlockInContext(t->ctx, fn, "body");
   LLVMBasicBlockRef scand = LLVMAppendBasicBlockInContext(t->ctx, fn, "scand");
   LLVMBasicBlockRef found = LLVMAppendBasicBlockInContext(t->ctx, fn, "found");
   LLVMBasicBlockRef mark  = is_write ? LLVMAppendBasicBlockInContext(t->ctx, fn, "mark") : NULL;
   LLVMBasicBlockRef done  = LLVMAppendBasicBlockInContext(t->ctx, fn, "done");
   LLVMTypeRef i8 = LLVMInt8TypeInContext(t->ctx);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef kwlo = LLVMConstInt(t->i64, offsetof(struct vp_bda_range, wlo), false);
   LLVMValueRef kdev = LLVMConstInt(t->i64, offsetof(struct vp_bda_range, dev_lo), false);
   LLVMValueRef kdirty = LLVMConstInt(t->i64, offsetof(struct vp_bda_range, dirty), false);
   LLVMValueRef ksize = LLVMConstInt(t->i64, offsetof(struct vp_bda_range, size), false);
   LLVMValueRef rsz = LLVMConstInt(t->i64, sizeof(struct vp_bda_range), false);
   LLVMValueRef hsz = LLVMConstInt(t->i64, sizeof(struct vp_bda_table), false);

   /* The table and its header are the same in every lane (the table comes
    * from the arg block): said so, a call the compiler keeps out of line does
    * not take them for divergent, and the branches on them stay uniform. */
   LLVMPositionBuilderAtEnd(b, entry);
   t->b = b;
   tab = LLVMBuildIntToPtr(b, emit_vx_uniform(t, LLVMBuildPtrToInt(b, tab, t->i64, "")),
                           t->ptr, "tabu");
   count = emit_vx_uniform(t, count);
   nblk = emit_vx_uniform(t, nblk);
   t->b = saved_b;
   LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, nblk, zero, ""), direct, search);

   /* rel = addr - base; i = rel >> shift inside the window (under 4 GiB, so
    * rel is 32-bit there), nblk -- the sentinel -- outside it. The candidate
    * starts at wlo <= rel within the window, so rel - wlo does not wrap. */
   LLVMPositionBuilderAtEnd(b, direct);
   LLVMValueRef rel = LLVMBuildSub(b, addr, wbase, "rel");
   LLVMValueRef inwin = LLVMBuildICmp(b, LLVMIntULT, rel,
                                      LLVMBuildZExt(b, wsize, t->i64, ""), "inwin");
   LLVMValueRef rel32 = LLVMBuildTrunc(b, rel, t->i32, "rel32");
   LLVMValueRef blk = LLVMBuildSelect(b, inwin, LLVMBuildLShr(b, rel32, shift, ""), nblk, "blk");
   LLVMValueRef ioff = LLVMBuildShl(b, LLVMBuildZExt(b, blk, t->i64, ""),
                                    LLVMConstInt(t->i64, 1, false), "ioff");
   LLVMValueRef dcand = LLVMBuildZExt(b, vp_invariant_load(t,
      LLVMBuildLoad2(b, LLVMInt16TypeInContext(t->ctx),
                     LLVMBuildGEP2(b, i8, index, &ioff, 1, ""), "cand")), t->i64, "dcand");
   LLVMValueRef deoff = LLVMBuildAdd(b, LLVMBuildMul(b, dcand, rsz, ""), hsz, "deoff");
   LLVMValueRef de = LLVMBuildGEP2(b, i8, tab, &deoff, 1, "de");
   LLVMValueRef dwlo = vp_invariant_load(t,
      LLVMBuildLoad2(b, t->i32, LLVMBuildGEP2(b, i8, de, &kwlo, 1, ""), "wlo"));
   LLVMValueRef dsz = vp_invariant_load(t,
      LLVMBuildLoad2(b, t->i32, LLVMBuildGEP2(b, i8, de, &ksize, 1, ""), "dsz"));
   LLVMValueRef doff32 = LLVMBuildSub(b, rel32, dwlo, "doff32");
   LLVMValueRef dhit = LLVMBuildICmp(b, LLVMIntULT, doff32, dsz, "dhit");
   LLVMValueRef doff = LLVMBuildZExt(b, doff32, t->i64, "doff");
   LLVMBuildBr(b, found);

   LLVMPositionBuilderAtEnd(b, search);
   LLVMBuildBr(b, loop);

   /* while (n > 1) { half = n / 2; if (r[base + half].lo <= addr) base += half;
    *                 n -= half; } */
   LLVMPositionBuilderAtEnd(b, loop);
   LLVMValueRef base = LLVMBuildPhi(b, t->i32, "base");
   LLVMValueRef n = LLVMBuildPhi(b, t->i32, "n");
   LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, n, one, ""), body, scand);

   LLVMPositionBuilderAtEnd(b, body);
   LLVMValueRef half = LLVMBuildLShr(b, n, one, "half");
   LLVMValueRef probe = LLVMBuildAdd(b, base, half, "probe");
   LLVMValueRef poff = LLVMBuildAdd(b,
      LLVMBuildMul(b, LLVMBuildZExt(b, probe, t->i64, ""), rsz, ""), hsz, "poff");
   LLVMValueRef plo = vp_invariant_load(t,
      LLVMBuildLoad2(b, t->i64, LLVMBuildGEP2(b, i8, tab, &poff, 1, ""), "plo"));
   LLVMValueRef base1 = LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULE, plo, addr, ""),
                                        probe, base, "base1");
   LLVMValueRef n1 = LLVMBuildSub(b, n, half, "n1");
   LLVMBuildBr(b, loop);

   /* The searched candidate (in an empty table, base 0 is the sentinel): addr
    * is in it iff addr - lo, taken unsigned, is below its size (an address
    * under lo wraps to a huge offset). */
   LLVMPositionBuilderAtEnd(b, scand);
   LLVMValueRef seoff = LLVMBuildAdd(b,
      LLVMBuildMul(b, LLVMBuildZExt(b, base, t->i64, ""), rsz, ""), hsz, "seoff");
   LLVMValueRef se = LLVMBuildGEP2(b, i8, tab, &seoff, 1, "se");
   LLVMValueRef slo = vp_invariant_load(t, LLVMBuildLoad2(b, t->i64, se, "slo"));
   LLVMValueRef ssz = vp_invariant_load(t,
      LLVMBuildLoad2(b, t->i32, LLVMBuildGEP2(b, i8, se, &ksize, 1, ""), "ssz"));
   LLVMValueRef soff = LLVMBuildSub(b, addr, slo, "soff");
   LLVMValueRef shit = LLVMBuildICmp(b, LLVMIntULT, soff,
                                     LLVMBuildZExt(b, ssz, t->i64, ""), "shit");
   LLVMBuildBr(b, found);

   LLVMPositionBuilderAtEnd(b, found);
   LLVMValueRef e = LLVMBuildPhi(b, t->ptr, "e");
   LLVMValueRef off = LLVMBuildPhi(b, t->i64, "off");
   LLVMValueRef hit = LLVMBuildPhi(b, LLVMInt1TypeInContext(t->ctx), "hit");
   LLVMBasicBlockRef cand_from[2] = { direct, scand };
   LLVMValueRef e_in[2] = { de, se }, off_in[2] = { doff, soff }, hit_in[2] = { dhit, shit };
   LLVMAddIncoming(e, e_in, cand_from, 2);
   LLVMAddIncoming(off, off_in, cand_from, 2);
   LLVMAddIncoming(hit, hit_in, cand_from, 2);
   /* A device address is pointer-sized. */
   LLVMValueRef dev = LLVMBuildZExtOrBitCast(b, vp_invariant_load(t,
      LLVMBuildLoad2(b, t->iptr, LLVMBuildGEP2(b, i8, e, &kdev, 1, ""), "dev")), t->i64, "dev64");
   LLVMValueRef res = emit_bda_pin(t, b,
      LLVMBuildSelect(b, hit, LLVMBuildAdd(b, dev, off, ""), addr, "res"));
   LLVMBuildBr(b, is_write ? mark : done);

   /* A store marks its range dirty; a lane that hit none marks the sentinel. */
   if (is_write) {
      LLVMPositionBuilderAtEnd(b, mark);
      LLVMValueRef stoff = LLVMBuildAdd(b,
         LLVMBuildMul(b, LLVMBuildZExt(b, count, t->i64, ""), rsz, ""), hsz, "stoff");
      LLVMValueRef sent = LLVMBuildGEP2(b, i8, tab, &stoff, 1, "sentinel");
      LLVMValueRef mrk = LLVMBuildSelect(b, hit, e, sent, "markrange");
      LLVMBuildStore(b, one, LLVMBuildGEP2(b, i8, mrk, &kdirty, 1, ""));
      LLVMBuildBr(b, done);
   }

   LLVMPositionBuilderAtEnd(b, done);
   LLVMBuildRet(b, res);

   LLVMValueRef base_in[2] = { zero, base1 };
   LLVMValueRef n_in[2] = { count, n1 };
   LLVMBasicBlockRef from[2] = { search, body };
   LLVMAddIncoming(base, base_in, from, 2);
   LLVMAddIncoming(n, n_in, from, 2);
   LLVMDisposeBuilder(b);
}

/* The data base of raw shader-buffer slot `slot`, from the compute arg block
 * (VP_ARG_SSBO_BASE + slot). Only compute has those slots: the vertex and
 * fragment stages give the arg block other meanings, and a slot past
 * VP_MAX_SSBO has no home, so either is refused rather than read wrongly. */
static LLVMValueRef
emit_raw_ssbo_base(struct vp_tr *t, unsigned slot)
{
   if (t->is_vs || t->is_fs || t->is_ts || t->is_ms || !t->arg || slot >= VP_MAX_SSBO) {
      mesa_logw("vortexpipe: raw shader-buffer slot %u has no device binding here", slot);
      VP_FAIL(t);
      return LLVMConstInt(t->i64, 0, false);
   }
   LLVMValueRef idx = LLVMConstInt(t->i64, VP_ARG_SSBO_BASE + slot, false);
   LLVMValueRef gep = LLVMBuildGEP2(t->b, t->i64, t->arg, &idx, 1, "");
   return vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64, gep, "ssbobase"));
}

static int vp_desc_indexed(const nir_intrinsic_instr *in);
static int vp_desc_addr_cbuf(nir_def *def, unsigned depth);
static LLVMValueRef emit_bda_xlate(struct vp_tr *t, LLVMValueRef addr, bool is_write);

/* The data pointer at the front of a buffer or image descriptor (`desc` is the
 * descriptor's address, operand `src` of `in`). The relocation rewrote it to the
 * device address when the descriptor sits at a constant place in its set; one
 * indexed at run time still holds llvmpipe's host pointer, so it goes through
 * the translation table, which also marks the range for write-back on a store. */
static LLVMValueRef
emit_desc_base(struct vp_tr *t, const nir_intrinsic_instr *in, LLVMValueRef desc,
               bool is_write, const char *name)
{
   LLVMValueRef base = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64,
                                      LLVMBuildIntToPtr(t->b, desc, t->ptr, ""), name));
   if (vp_desc_indexed(in) >= 0)
      base = emit_bda_xlate(t, base, is_write);
   return base;
}

/* The device address of the slot sideband entry (struct vp_desc_sideband) of the
 * descriptor at `desc`, whose NIR value is `def`: its blob's table, at the
 * descriptor's slot in the blob. NULL, failing the translation, when the address
 * is not computed from one known blob. */
static LLVMValueRef
emit_desc_sideband(struct vp_tr *t, nir_def *def, LLVMValueRef desc)
{
   const int ci = vp_desc_addr_cbuf(def, 0);
   if (ci < 0 || ci >= (int)GFX_FS_DESC_SLOTS || !t->cbuf) {
      mesa_logw("vortexpipe: vp_nir_to_llvm: descriptor address from no known "
                "descriptor set");
      VP_FAIL(t);
      return NULL;
   }
   if (LLVMTypeOf(desc) != t->i64)
      desc = LLVMBuildZExt(t->b, desc, t->i64, "");
   LLVMValueRef bi = LLVMConstInt(t->i32, (unsigned)ci, false);
   LLVMValueRef si = LLVMConstInt(t->i32, VP_DESC_SLOT_SIDEBAND + (unsigned)ci, false);
   LLVMValueRef base = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64,
      LLVMBuildGEP2(t->b, t->i64, t->cbuf, &bi, 1, ""), "setbase"));
   LLVMValueRef side = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64,
      LLVMBuildGEP2(t->b, t->i64, t->cbuf, &si, 1, ""), "sideband"));
   LLVMValueRef slot = LLVMBuildLShr(t->b, LLVMBuildSub(t->b, desc, base, ""),
      LLVMConstInt(t->i64, util_logbase2(sizeof(struct lp_descriptor)), false), "slot");
   return LLVMBuildAdd(t->b, side,
      LLVMBuildMul(t->b, slot, LLVMConstInt(t->i64, sizeof(struct vp_desc_sideband), false),
                   ""), "sideentry");
}

/* Vertex or fragment stage: the translation table from slot VP_DESC_SLOT_BDA
 * of the stage's descriptor table, read only by a shader that needs it. */
static void
emit_stage_bda_table(struct vp_tr *t, struct nir_shader *nir)
{
   if (!vp_nir_uses_addr_table(nir))
      return;
   LLVMValueRef k = LLVMConstInt(t->i32, VP_DESC_SLOT_BDA, false);
   t->bda_table = LLVMBuildIntToPtr(t->b,
      LLVMBuildLoad2(t->b, t->i64, LLVMBuildGEP2(t->b, t->i64, t->cbuf, &k, 1, ""),
                     "bdatab64"), t->ptr, "bdatab");
}

/* The translation table's header, read once per invocation right where the
 * stage's table pointer is defined (so it dominates every translation),
 * instead of again at every translation behind the stores between them: the
 * range count, the block count, the window base, shift and size, and the
 * block index's address. */
static void
emit_bda_header(struct vp_tr *t)
{
   LLVMBuilderRef b = LLVMCreateBuilderInContext(t->ctx);
   LLVMValueRef next = LLVMGetNextInstruction(t->bda_table);
   if (next)
      LLVMPositionBuilderBefore(b, next);
   else
      LLVMPositionBuilderAtEnd(b, LLVMGetInstructionParent(t->bda_table));
   LLVMTypeRef i8 = LLVMInt8TypeInContext(t->ctx);
   LLVMValueRef tab = t->bda_table;
#define VP_BDA_HDR_FIELD(ty, field, name) \
   vp_invariant_load(t, LLVMBuildLoad2(b, ty, LLVMBuildGEP2(b, i8, tab, (LLVMValueRef[]){ \
      LLVMConstInt(t->i64, offsetof(struct vp_bda_table, field), false) }, 1, ""), name))
   t->bda_hdr.count = VP_BDA_HDR_FIELD(t->i32, count, "bda.count");
   t->bda_hdr.nblk  = VP_BDA_HDR_FIELD(t->i32, nblk, "bda.nblk");
   t->bda_hdr.base  = VP_BDA_HDR_FIELD(t->i64, base, "bda.base");
   t->bda_hdr.shift = VP_BDA_HDR_FIELD(t->i32, shift, "bda.shift");
   t->bda_hdr.wsize = VP_BDA_HDR_FIELD(t->i32, wsize, "bda.wsize");
#undef VP_BDA_HDR_FIELD
   /* The index follows the ranges and the sentinel. */
   LLVMValueRef ioff = LLVMBuildAdd(b,
      LLVMBuildMul(b, LLVMBuildZExt(b, LLVMBuildAdd(b, t->bda_hdr.count,
                                                    LLVMConstInt(t->i32, 1, false), ""),
                                    t->i64, ""),
                   LLVMConstInt(t->i64, sizeof(struct vp_bda_range), false), ""),
      LLVMConstInt(t->i64, sizeof(struct vp_bda_table), false), "");
   t->bda_hdr.index = LLVMBuildGEP2(b, i8, tab, &ioff, 1, "bda.index");
   LLVMDisposeBuilder(b);
}

/* A global memory address as the device must use it: through the translation
 * table when the stage has one, unchanged otherwise. */
static LLVMValueRef
emit_bda_xlate(struct vp_tr *t, LLVMValueRef addr, bool is_write)
{
   if (!t->bda_table)
      return addr;
   if (!t->bda_fn[is_write])
      emit_bda_fn(t, is_write);
   if (!t->bda_hdr.count)
      emit_bda_header(t);
   LLVMValueRef a64 = LLVMTypeOf(addr) == t->i64 ? addr
                    : LLVMBuildZExt(t->b, addr, t->i64, "");
   LLVMValueRef args[8] = { t->bda_table, a64, t->bda_hdr.count, t->bda_hdr.nblk, t->bda_hdr.base,
                            t->bda_hdr.shift, t->bda_hdr.wsize, t->bda_hdr.index };
   return LLVMBuildCall2(t->b, t->bda_fn_ty, t->bda_fn[is_write], args, 8, "bda");
}

/* The address a store should actually use. A discarded fragment invocation keeps
 * running so its quad neighbours can still shuffle from it, but it may not commit
 * side effects -- so its stores are steered into a dead per-thread word instead.
 * Outside a fragment shader there is nothing to discard and the address stands. */
static LLVMValueRef
emit_store_addr(struct vp_tr *t, LLVMValueRef addr)
{
   if (!t->is_fs || !t->fs_live || !t->fs_sink)
      return addr;
   LLVMValueRef live = LLVMBuildLoad2(t->b, t->i32, t->fs_live, "live.v");
   LLVMValueRef ok = LLVMBuildICmp(t->b, LLVMIntNE, live,
                                   LLVMConstInt(t->i32, 0, false), "");
   /* the sink is pointer-sized; a store address may be wider (ssbo bases are i64) */
   LLVMValueRef sink = LLVMBuildZExtOrBitCast(t->b, t->fs_sink,
                                              LLVMTypeOf(addr), "sink");
   return LLVMBuildSelect(t->b, ok, addr, sink, "store_addr");
}

static LLVMValueRef entry_texel_slot(struct vp_tr *t, const char *name, bool zero);

/* What a buffer access through the descriptor at `desc` is checked against:
 * NULL when nothing -- lavapipe marks it ACCESS_IN_BOUNDS, the pipeline asking
 * for no robustness, and no descriptor can be null. Otherwise the buffer's size
 * from its lp_jit_buffer.num_elements, 0 for a null descriptor: in bytes
 * (`unit`-byte elements) for an access left unmarked, which is bounds-checked,
 * and as stored for one in bounds unless its descriptor is null
 * (*null_only: ACCESS_IN_BOUNDS with ACCESS_MAY_BE_NULL), which only has to
 * miss a null descriptor. */
static LLVMValueRef
emit_buf_limit(struct vp_tr *t, const nir_intrinsic_instr *in, LLVMValueRef desc,
               unsigned unit, bool *null_only)
{
   const enum gl_access_qualifier access = nir_intrinsic_access(in);
   *null_only = (access & ACCESS_IN_BOUNDS) && (access & ACCESS_MAY_BE_NULL);
   if ((access & ACCESS_IN_BOUNDS) && !*null_only)
      return NULL;
   LLVMValueRef np = LLVMBuildIntToPtr(t->b,
      LLVMBuildAdd(t->b, desc, LLVMConstInt(LLVMTypeOf(desc),
                                            offsetof(struct lp_jit_buffer, num_elements),
                                            false), ""),
      t->ptr, "");
   LLVMValueRef n = LLVMBuildZExt(t->b, LLVMBuildLoad2(t->b, t->i32, np, "bufelems"),
                                  t->i64, "");
   if (*null_only)
      return n;
   return LLVMBuildMul(t->b, n, LLVMConstInt(t->i64, unit, false), "buflimit");
}

/* Whether the `bytes` at byte `off` lie inside a buffer of `limit` bytes, or,
 * for a null-only check, whether the buffer is there at all. */
static LLVMValueRef
emit_buf_in_bounds(struct vp_tr *t, LLVMValueRef limit, bool null_only, LLVMValueRef off,
                   unsigned bytes)
{
   if (null_only)
      return LLVMBuildICmp(t->b, LLVMIntNE, limit, LLVMConstInt(t->i64, 0, false), "bufnn");
   LLVMValueRef end = LLVMBuildAdd(t->b, off, LLVMConstInt(t->i64, bytes, false), "");
   return LLVMBuildICmp(t->b, LLVMIntULE, end, limit, "bufinb");
}

/* The address a robust access at `addr` uses: its own inside the buffer, else
 * a zeroed private slot for a load, or one nothing reads for a store or an
 * atomic, so an access past the end reads zero and writes nothing. */
static LLVMValueRef
emit_buf_guard(struct vp_tr *t, LLVMValueRef inb, LLVMValueRef addr, bool write)
{
   if (!inb)
      return addr;
   LLVMValueRef *slot = write ? &t->null_sink : &t->zero_texel;
   if (!*slot)
      *slot = entry_texel_slot(t, write ? "null_sink" : "zero_texel", !write);
   LLVMValueRef saddr = LLVMBuildPtrToInt(t->b, *slot, LLVMTypeOf(addr), "");
   return LLVMBuildSelect(t->b, inb, addr, saddr, write ? "buf_waddr" : "buf_raddr");
}

static void
emit_alu(struct vp_tr *t, nir_alu_instr *alu)
{
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      LLVMValueRef r = NULL;
      switch (alu->op) {
      case nir_op_mov:
         r = alu_src(t, alu, 0, c);
         break;
      /* vecN: component c is built from source operand c. */
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
         r = alu_src(t, alu, c, 0);
         break;
      case nir_op_iadd:
         r = LLVMBuildAdd(t->b, alu_src(t, alu, 0, c),
                                alu_src(t, alu, 1, c), "iadd");
         break;
      case nir_op_imul:
         r = LLVMBuildMul(t->b, alu_src(t, alu, 0, c),
                                alu_src(t, alu, 1, c), "imul");
         break;
      case nir_op_ishl: {
         LLVMValueRef v = alu_src(t, alu, 0, c);
         r = LLVMBuildShl(t->b, v, alu_shift_count(t, alu, c, LLVMTypeOf(v)),
                          "ishl");
         break;
      }
      case nir_op_fadd: case nir_op_fmul: {
         unsigned bs = alu->def.bit_size;
         LLVMValueRef a = as_float(t, alu_src(t, alu, 0, c), bs);
         LLVMValueRef b = as_float(t, alu_src(t, alu, 1, c), bs);
         LLVMValueRef res = alu->op == nir_op_fadd
            ? LLVMBuildFAdd(t->b, a, b, "fadd")
            : LLVMBuildFMul(t->b, a, b, "fmul");
         r = from_float(t, res, bs);
         break;
      }
      case nir_op_isub:
         r = LLVMBuildSub(t->b, alu_src(t, alu, 0, c),
                                alu_src(t, alu, 1, c), "isub");
         break;
      case nir_op_iand:
         r = LLVMBuildAnd(t->b, alu_src_bits(t, alu, 0, c),
                                alu_src_bits(t, alu, 1, c), "iand");
         break;
      case nir_op_ior:
         r = LLVMBuildOr(t->b, alu_src_bits(t, alu, 0, c),
                               alu_src_bits(t, alu, 1, c), "ior");
         break;
      case nir_op_ixor:
         r = LLVMBuildXor(t->b, alu_src_bits(t, alu, 0, c),
                                alu_src_bits(t, alu, 1, c), "ixor");
         break;
      case nir_op_inot:
         r = LLVMBuildNot(t->b, alu_src_bits(t, alu, 0, c), "inot");
         break;
      case nir_op_ishr: {
         LLVMValueRef v = alu_src_int(t, alu, 0, c, true);
         r = LLVMBuildAShr(t->b, v, alu_shift_count(t, alu, c, LLVMTypeOf(v)),
                           "ishr");
         break;
      }
      case nir_op_ushr: {
         LLVMValueRef v = alu_src_int(t, alu, 0, c, false);
         r = LLVMBuildLShr(t->b, v, alu_shift_count(t, alu, c, LLVMTypeOf(v)),
                           "ushr");
         break;
      }
      /* integer comparisons -> a NIR bool (i1, or sign-extended i32). */
      case nir_op_ieq: case nir_op_ine:
      case nir_op_ilt: case nir_op_ige:
      case nir_op_ult: case nir_op_uge: {
         LLVMIntPredicate p = alu->op == nir_op_ieq ? LLVMIntEQ
                            : alu->op == nir_op_ine ? LLVMIntNE
                            : alu->op == nir_op_ilt ? LLVMIntSLT
                            : alu->op == nir_op_ige ? LLVMIntSGE
                            : alu->op == nir_op_ult ? LLVMIntULT
                                                    : LLVMIntUGE;
         /* Normalize sub-32-bit operands by width: signed compares sign-extend,
          * unsigned/equality mask. Sub-32-bit arithmetic runs in the i32 lane
          * and leaves dirty high bits (e.g. a 16-bit iadd that overflowed in a
          * saturating-dot), which would corrupt an i32 icmp. */
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         bool sgn = (alu->op == nir_op_ilt || alu->op == nir_op_ige);
         LLVMValueRef ca = norm_int_src(t, alu_src(t, alu, 0, c), sbs, sgn);
         LLVMValueRef cb = norm_int_src(t, alu_src(t, alu, 1, c), sbs, sgn);
         LLVMValueRef cmp = LLVMBuildICmp(t->b, p, ca, cb, "icmp");
         r = (alu->def.bit_size == 1) ? cmp
           : LLVMBuildSExt(t->b, cmp, t->i32, "");
         break;
      }
      /* float comparisons (operands are float bit patterns). */
      case nir_op_feq: case nir_op_fneu:
      case nir_op_flt: case nir_op_fge: {
         LLVMRealPredicate p = alu->op == nir_op_feq ? LLVMRealOEQ
                             : alu->op == nir_op_fneu ? LLVMRealUNE
                             : alu->op == nir_op_flt ? LLVMRealOLT
                                                     : LLVMRealOGE;
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         LLVMValueRef a = as_float(t, alu_src(t, alu, 0, c), sbs);
         LLVMValueRef b = as_float(t, alu_src(t, alu, 1, c), sbs);
         LLVMValueRef cmp = LLVMBuildFCmp(t->b, p, a, b, "fcmp");
         r = (alu->def.bit_size == 1) ? cmp
           : LLVMBuildSExt(t->b, cmp, t->i32, "");
         break;
      }
      /* integer min / max / abs / neg */
      case nir_op_imax: case nir_op_imin:
      case nir_op_umax: case nir_op_umin: {
         const bool sgn = alu->op == nir_op_imax || alu->op == nir_op_imin;
         LLVMValueRef a = alu_src_int(t, alu, 0, c, sgn);
         LLVMValueRef b = alu_src_int(t, alu, 1, c, sgn);
         LLVMIntPredicate p = alu->op == nir_op_imax ? LLVMIntSGT
                            : alu->op == nir_op_imin ? LLVMIntSLT
                            : alu->op == nir_op_umax ? LLVMIntUGT
                                                     : LLVMIntULT;
         r = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, p, a, b, ""),
                             a, b, "minmax");
         break;
      }
      case nir_op_iabs: {
         LLVMValueRef a = alu_src_int(t, alu, 0, c, true);
         LLVMValueRef neg = LLVMBuildNeg(t->b, a, "");
         r = LLVMBuildSelect(t->b,
            LLVMBuildICmp(t->b, LLVMIntSLT, a,
                          LLVMConstInt(LLVMTypeOf(a), 0, false), ""),
            neg, a, "iabs");
         break;
      }
      case nir_op_isign: {
         LLVMValueRef v = alu_src_int(t, alu, 0, c, true);
         LLVMValueRef z = LLVMConstInt(LLVMTypeOf(v), 0, false);
         r = LLVMBuildSub(t->b,
            LLVMBuildZExt(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, v, z, ""),
                          LLVMTypeOf(v), ""),
            LLVMBuildZExt(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, v, z, ""),
                          LLVMTypeOf(v), ""), "isign");
         break;
      }
      case nir_op_ineg:
         r = LLVMBuildNeg(t->b, alu_src(t, alu, 0, c), "ineg");
         break;
      /* integer <-> float conversions (floats held as i32 bit patterns) */
      case nir_op_i2f16: case nir_op_i2f32: case nir_op_i2f64: {
         unsigned db  = alu->def.bit_size;
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         LLVMValueRef s = norm_int_src(t, alu_src(t, alu, 0, c), sbs, true);
         r = from_float(t, LLVMBuildSIToFP(t->b, s, cty(t, db), ""), db);
         break;
      }
      case nir_op_u2f16: case nir_op_u2f32: case nir_op_u2f64: {
         unsigned db  = alu->def.bit_size;
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         LLVMValueRef s = norm_int_src(t, alu_src(t, alu, 0, c), sbs, false);
         r = from_float(t, LLVMBuildUIToFP(t->b, s, cty(t, db), ""), db);
         break;
      }
      case nir_op_f2i8:  case nir_op_f2i16:
      case nir_op_f2i32: case nir_op_f2i64: {
         unsigned db = alu->def.bit_size;
         LLVMValueRef v = LLVMBuildFPToSI(t->b,
            as_float(t, alu_src(t, alu, 0, c), nir_src_bit_size(alu->src[0].src)),
            LLVMIntTypeInContext(t->ctx, db), "");
         r = db < 32 ? LLVMBuildZExt(t->b, v, t->i32, "") : v;
         break;
      }
      case nir_op_f2u8:  case nir_op_f2u16:
      case nir_op_f2u32: case nir_op_f2u64: {
         unsigned db = alu->def.bit_size;
         LLVMValueRef v = LLVMBuildFPToUI(t->b,
            as_float(t, alu_src(t, alu, 0, c), nir_src_bit_size(alu->src[0].src)),
            LLVMIntTypeInContext(t->ctx, db), "");
         r = db < 32 ? LLVMBuildZExt(t->b, v, t->i32, "") : v;
         break;
      }
      /* float neg / div / min / max / abs / fused-multiply-add / sign */
      case nir_op_fneg: case nir_op_fdiv:
      case nir_op_fmin: case nir_op_fmax:
      case nir_op_fabs: case nir_op_ffma: case nir_op_fsign:
      case nir_op_fsqrt: case nir_op_frsq: {
         unsigned     bs = alu->def.bit_size;
         LLVMTypeRef  ft = cty(t, bs);
         LLVMValueRef fa = as_float(t, alu_src(t, alu, 0, c), bs);
         LLVMValueRef z  = LLVMConstReal(ft, 0.0);
         LLVMValueRef res;
         if (alu->op == nir_op_fsqrt) {
            res = emit_funary_intrin(t, "sqrt", fa, bs);
         } else if (alu->op == nir_op_frsq && t->tfu_rsq && bs <= 32 && !alu->exact) {
            res = emit_tfu(t, "rsqrt", fa);
         } else if (alu->op == nir_op_frsq) {
            res = LLVMBuildFDiv(t->b, LLVMConstReal(ft, 1.0),
                                emit_funary_intrin(t, "sqrt", fa, bs), "frsq");
         } else if (alu->op == nir_op_fneg) {
            res = LLVMBuildFNeg(t->b, fa, "");
         } else if (alu->op == nir_op_fabs) {
            /* llvm.fabs clears the sign bit outright; a select(x<0,-x,x) would
             * mishandle -0.0 (-0.0 < 0.0 is false, so it would keep the sign). */
            res = emit_funary_intrin(t, "fabs", fa, bs);
         } else if (alu->op == nir_op_fsign) {
            res = LLVMBuildSelect(t->b,
               LLVMBuildFCmp(t->b, LLVMRealOGT, fa, z, ""),
               LLVMConstReal(ft, 1.0),
               LLVMBuildSelect(t->b,
                  LLVMBuildFCmp(t->b, LLVMRealOLT, fa, z, ""),
                  LLVMConstReal(ft, -1.0), z, ""), "");
         } else {
            LLVMValueRef fb = as_float(t, alu_src(t, alu, 1, c), bs);
            if (alu->op == nir_op_fdiv)
               res = LLVMBuildFDiv(t->b, fa, fb, "");
            else if (alu->op == nir_op_fmin || alu->op == nir_op_fmax)
               res = emit_fminmax(t, alu->op == nir_op_fmax, fa, fb, bs);
            else { /* ffma: fused where the FPU has fmadd */
               LLVMValueRef fma[3] = {
                  fa, fb, as_float(t, alu_src(t, alu, 2, c), bs) };
               res = emit_fnary_intrin(t, "fmuladd", fma, 3, bs);
            }
         }
         r = from_float(t, res, bs);
         break;
      }
      /* float width conversions — branch on the actual LLVM operand width so
       * the bitcasts stay legal even when the source value was materialized at
       * a different width than its NIR bit_size (a same-width convert is the
       * identity on the bit pattern). */
      /* Float width conversions. Drive off the NIR source/dest bit sizes (not the
       * LLVM operand type — a 16-bit float shares the i32 lane rep with f32) so
       * f2f16/f2f32/f2f64 pick the right FPExt/FPTrunc/identity in every case. */
      /* f2f16_rtne is f2f16 with an explicit round-to-nearest-even request;
       * from_float's FPTrunc-to-half already rounds RTNE under the default mode,
       * so it shares the f2f16 path. SPIR-V OpQuantizeToF16 lowers to this. */
      case nir_op_f2f16_rtne:
      case nir_op_f2f16:
      case nir_op_f2f32:
      case nir_op_f2f64: {
         unsigned sb = nir_src_bit_size(alu->src[0].src);
         unsigned db = alu->def.bit_size;
         /* as_float yields the compute type (f32 for 16/32, f64 for 64); convert
          * between compute types, then from_float rounds to f16 when db==16. An
          * f16<->f32 convert is a no-op here — the round happens in from_float. */
         LLVMValueRef s = as_float(t, alu_src(t, alu, 0, c), sb);
         LLVMValueRef res =
              (cty(t, db) == cty(t, sb)) ? s
            : (db == 64) ? LLVMBuildFPExt(t->b, s, t->f64, "f2f")
                         : LLVMBuildFPTrunc(t->b, s, t->f32, "f2f");
         r = from_float(t, res, db);
         break;
      }
      /* integer modulo + 64-bit pack */
      case nir_op_idiv:
         r = LLVMBuildSDiv(t->b, alu_src_int(t, alu, 0, c, true),
                                 alu_src_int(t, alu, 1, c, true), "idiv");
         break;
      case nir_op_udiv:
         r = LLVMBuildUDiv(t->b, alu_src_int(t, alu, 0, c, false),
                                 alu_src_int(t, alu, 1, c, false), "udiv");
         break;
      case nir_op_irem:
         r = LLVMBuildSRem(t->b, alu_src_int(t, alu, 0, c, true),
                                 alu_src_int(t, alu, 1, c, true), "irem");
         break;
      case nir_op_imod: {
         /* modulo takes the divisor's sign: a non-zero remainder whose sign
          * differs from the divisor's is moved by one divisor */
         LLVMValueRef a = alu_src_int(t, alu, 0, c, true);
         LLVMValueRef b = alu_src_int(t, alu, 1, c, true);
         LLVMValueRef rem = LLVMBuildSRem(t->b, a, b, "");
         LLVMValueRef z = LLVMConstInt(LLVMTypeOf(rem), 0, false);
         LLVMValueRef fix = LLVMBuildAnd(t->b,
            LLVMBuildICmp(t->b, LLVMIntNE, rem, z, ""),
            LLVMBuildICmp(t->b, LLVMIntSLT, LLVMBuildXor(t->b, rem, b, ""), z, ""),
            "");
         r = LLVMBuildSelect(t->b, fix, LLVMBuildAdd(t->b, rem, b, ""), rem, "imod");
         break;
      }
      case nir_op_umod:
         r = LLVMBuildURem(t->b, alu_src_int(t, alu, 0, c, false),
                                 alu_src_int(t, alu, 1, c, false), "umod");
         break;
      case nir_op_pack_64_2x32_split:
         r = LLVMBuildOr(t->b,
            LLVMBuildZExt(t->b, alu_src(t, alu, 0, c), t->i64, ""),
            LLVMBuildShl(t->b,
               LLVMBuildZExt(t->b, alu_src(t, alu, 1, c), t->i64, ""),
               LLVMConstInt(t->i64, 32, false), ""), "pack64");
         break;
      case nir_op_unpack_64_2x32_split_x:
         r = LLVMBuildTrunc(t->b, alu_src(t, alu, 0, c), t->i32, "lo32");
         break;
      case nir_op_unpack_64_2x32_split_y:
         r = LLVMBuildTrunc(t->b,
            LLVMBuildLShr(t->b, alu_src(t, alu, 0, c),
                          LLVMConstInt(t->i64, 32, false), ""), t->i32, "hi32");
         break;
      /* bool -> int / float (any result width). Floats round through from_float
       * so b2f16 lands as a valid f16 bit pattern; sub-32-bit ints are held in
       * the i32 lane. */
      case nir_op_b2i8: case nir_op_b2i16:
      case nir_op_b2i32: case nir_op_b2i64:
      case nir_op_b2f16: case nir_op_b2f32: case nir_op_b2f64: {
         unsigned db = alu->def.bit_size;
         LLVMValueRef v = alu_src(t, alu, 0, c);
         LLVMValueRef cond = (LLVMTypeOf(v) == LLVMInt1TypeInContext(t->ctx))
            ? v
            : LLVMBuildICmp(t->b, LLVMIntNE, v,
                            LLVMConstInt(LLVMTypeOf(v), 0, false), "");
         int is_float = (alu->op == nir_op_b2f16 || alu->op == nir_op_b2f32 ||
                         alu->op == nir_op_b2f64);
         if (is_float) {
            LLVMTypeRef ft = cty(t, db);
            r = from_float(t, LLVMBuildSelect(t->b, cond,
                   LLVMConstReal(ft, 1.0), LLVMConstReal(ft, 0.0), ""), db);
         } else {
            LLVMTypeRef it = (db == 64) ? t->i64 : t->i32;
            r = LLVMBuildSelect(t->b, cond, LLVMConstInt(it, 1, false),
                                LLVMConstInt(it, 0, false), "");
         }
         break;
      }
      /* width conversions. Widening normalizes the source from its true bit size
       * first (sign- or zero-extend), because sub-32-bit arithmetic runs in i32
       * and can leave dirty high bits (e.g. a 16-bit iadd that wrapped). */
      case nir_op_u2u64:
         r = LLVMBuildZExt(t->b,
               norm_int_src(t, alu_src(t, alu, 0, c),
                            nir_src_bit_size(alu->src[0].src), false),
               t->i64, "u2u64");
         break;
      case nir_op_i2i64:
         r = LLVMBuildSExt(t->b,
               norm_int_src(t, alu_src(t, alu, 0, c),
                            nir_src_bit_size(alu->src[0].src), true),
               t->i64, "i2i64");
         break;
      case nir_op_u2u32: case nir_op_i2i32: {
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         LLVMValueRef s = alu_src(t, alu, 0, c);
         /* 64-bit source -> 32: truncate; otherwise normalize from sbs. */
         r = (LLVMTypeOf(s) == t->i64)
            ? LLVMBuildTrunc(t->b, s, t->i32, "")
            : norm_int_src(t, s, sbs, alu->op == nir_op_i2i32);
         break;
      }
      /* Sub-32-bit int conversions. The lane ABI keeps every integer in an i32
       * (ity() never yields i16/i8). Both the SOURCE and DEST widths matter: the
       * source is first normalized from its own bit size (an i8 source may sit in
       * the lane zero-extended, so a signed i2i16 must sign-extend from bit 8, not
       * bit 16), then the result is produced at the destination width. Used by
       * packed 8/16-bit math (16bit_storage add-immediate, integer-dot-product). */
      case nir_op_u2u16: case nir_op_u2u8: {
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         unsigned dbs = (alu->op == nir_op_u2u16) ? 16u : 8u;
         LLVMValueRef s = alu_src(t, alu, 0, c);
         if (LLVMTypeOf(s) == t->i64)
            s = LLVMBuildTrunc(t->b, s, t->i32, "");
         s = norm_int_src(t, s, sbs, false);           /* clean unsigned source */
         r = LLVMBuildAnd(t->b, s,
                LLVMConstInt(t->i32, (1u << dbs) - 1u, false), "u2u");
         break;
      }
      case nir_op_i2i16: case nir_op_i2i8: {
         unsigned sbs = nir_src_bit_size(alu->src[0].src);
         unsigned dbs = (alu->op == nir_op_i2i16) ? 16u : 8u;
         LLVMValueRef s = alu_src(t, alu, 0, c);
         if (LLVMTypeOf(s) == t->i64)
            s = LLVMBuildTrunc(t->b, s, t->i32, "");
         s = norm_int_src(t, s, sbs, true);            /* signed value from source */
         unsigned sh = 32u - dbs;                       /* canonicalize as dbs-bit signed */
         r = LLVMBuildAShr(t->b,
                LLVMBuildShl(t->b, s, LLVMConstInt(t->i32, sh, false), ""),
                LLVMConstInt(t->i32, sh, false), "i2i");
         break;
      }
      /* high half of a full-width multiply */
      case nir_op_umul_high: case nir_op_imul_high: {
         /* the high `bits` of the 2*bits-wide product, from normalized sources
          * widened to twice the lane width */
         const bool   sgn  = alu->op == nir_op_imul_high;
         const unsigned bits = alu->def.bit_size;
         LLVMValueRef a0 = alu_src_int(t, alu, 0, c, sgn);
         LLVMValueRef b0 = alu_src_int(t, alu, 1, c, sgn);
         LLVMTypeRef  lane = LLVMTypeOf(a0);
         LLVMTypeRef  ext = LLVMIntTypeInContext(t->ctx, 2 * LLVMGetIntTypeWidth(lane));
         LLVMValueRef a = sgn ? LLVMBuildSExt(t->b, a0, ext, "")
                              : LLVMBuildZExt(t->b, a0, ext, "");
         LLVMValueRef b = sgn ? LLVMBuildSExt(t->b, b0, ext, "")
                              : LLVMBuildZExt(t->b, b0, ext, "");
         r = LLVMBuildTrunc(t->b,
            LLVMBuildLShr(t->b, LLVMBuildMul(t->b, a, b, ""),
                          LLVMConstInt(ext, bits, false), ""), lane, "mulhi");
         break;
      }
      /* float reciprocal */
      case nir_op_frcp: {
         unsigned bs = alu->def.bit_size;
         LLVMValueRef fa = as_float(t, alu_src(t, alu, 0, c), bs);
         r = from_float(t, t->tfu_div && bs <= 32 && !alu->exact
                           ? emit_tfu(t, "rcp", fa)
                           : LLVMBuildFDiv(t->b, LLVMConstReal(cty(t, bs), 1.0), fa, ""),
                        bs);
         break;
      }
      /* The bit-index ops return a 32-bit result for any source width; their
       * sub-32-bit sources are zero-extended first so dirty high lane bits
       * do not count. ufind_msb is (width-1) - ctlz, and ctlz(0) == width
       * yields -1 for a zero source. */
      case nir_op_ufind_msb: {
         LLVMValueRef v = alu_src_int(t, alu, 0, c, false);
         LLVMTypeRef  ty = LLVMTypeOf(v);
         LLVMValueRef msb = LLVMBuildSub(t->b,
            LLVMConstInt(ty, LLVMGetIntTypeWidth(ty) - 1, false),
            emit_int_intrin(t, "ctlz", v), "");
         r = vp_int_cast(t, msb, t->i32);
         break;
      }
      case nir_op_bit_count:
         r = vp_int_cast(t, emit_int_intrin(t, "ctpop",
                                            alu_src_int(t, alu, 0, c, false)),
                         t->i32);
         break;
      case nir_op_bitfield_reverse: {
         /* reverse in the lane, then bring a narrower field back down */
         const unsigned bits = alu->def.bit_size;
         LLVMValueRef v = emit_int_intrin(t, "bitreverse", alu_src(t, alu, 0, c));
         unsigned lw = LLVMGetIntTypeWidth(LLVMTypeOf(v));
         r = bits < lw ? LLVMBuildLShr(t->b, v,
                            LLVMConstInt(LLVMTypeOf(v), lw - bits, false), "")
                       : v;
         break;
      }
      /* find_lsb: index of the lowest set bit, -1 when the source is 0. */
      case nir_op_find_lsb: {
         LLVMValueRef v  = alu_src_int(t, alu, 0, c, false);
         LLVMTypeRef  ty = LLVMTypeOf(v);
         LLVMValueRef tz = vp_int_cast(t, emit_int_intrin(t, "cttz", v), t->i32);
         r = LLVMBuildSelect(t->b,
             LLVMBuildICmp(t->b, LLVMIntEQ, v, LLVMConstInt(ty, 0, false), ""),
             LLVMConstInt(t->i32, -1, true), tz, "find_lsb");
         break;
      }
      /* pow as exp2(y log2(x)), inline for 16- and 32-bit floats: Vulkan defines
       * its precision as inherited from exactly that, and the libm powf the
       * backend would call is soft double on a core without D. */
      case nir_op_fpow: {
         unsigned bs = alu->def.bit_size;
         LLVMValueRef x = as_float(t, alu_src(t, alu, 0, c), bs);
         LLVMValueRef y = as_float(t, alu_src(t, alu, 1, c), bs);
         if (bs == 64)
            r = from_float(t, emit_fpow(t, x, y), bs);
         else if (t->tfu)
            r = from_float(t, emit_tfu(t, "ex2", LLVMBuildFMul(t->b, y, emit_tfu(t, "lg2", x), "")),
                           bs);
         else
            r = from_float(t, emit_exp2_f32(t, LLVMBuildFMul(t->b, y, emit_log2_f32(t, x), "")),
                           bs);
         break;
      }
      /* Unary float rounding + transcendentals. floor/ceil/trunc are synthesized
       * (see emit_ftrunc) because their intrinsics don't lower in divergent
       * codegen; so is fround_even (emit_fround_even: no libm call); exp2/log2/sin/cos are evaluated inline up to
       * 32 bits and use LLVM intrinsics that lower to libcalls at 64. */
      case nir_op_ffloor: case nir_op_fceil: case nir_op_ftrunc:
      case nir_op_fround_even:
      case nir_op_fexp2: case nir_op_flog2:
      case nir_op_fsin: case nir_op_fcos: {
         unsigned     bs = alu->def.bit_size;
         LLVMValueRef fa = as_float(t, alu_src(t, alu, 0, c), bs);
         LLVMValueRef res;
         switch (alu->op) {
         case nir_op_ffloor:      res = emit_ffloor(t, fa, bs); break;
         case nir_op_fceil:       res = emit_fceil(t, fa, bs);  break;
         case nir_op_ftrunc:      res = emit_ftrunc(t, fa, bs); break;
         case nir_op_fround_even: res = emit_fround_even(t, fa, bs); break;
         /* exp2/log2 inline below 64 bits (libm exp2f/log2f are soft double here). */
         case nir_op_fexp2:       res = bs == 64 ? emit_funary_intrin(t, "exp2", fa, bs)
                                       : t->tfu  ? emit_tfu(t, "ex2", fa)
                                                 : emit_exp2_f32(t, fa); break;
         case nir_op_flog2:       res = bs == 64 ? emit_funary_intrin(t, "log2", fa, bs)
                                       : t->tfu  ? emit_tfu(t, "lg2", fa)
                                                 : emit_log2_f32(t, fa); break;
         /* sin/cos inline below 64 bits too (libm sinf/cosf are soft double here).
          * On the TFU, sin(x) = sinpi(x * (1/pi)): the two roundings move the
          * argument by at most 2^-23.2 for |x| <= pi, the result by pi times
          * that, so with sinpi's 2^-22.33 the error stays within 2^-20.9. */
         case nir_op_fsin:        res = bs == 64 ? emit_funary_intrin(t, "sin", fa, bs)
                                       : t->tfu  ? emit_tfu(t, "sinpi", LLVMBuildFMul(t->b, fa,
                                                      LLVMConstReal(t->f32, M_1_PI), ""))
                                                 : emit_sincos_f32(t, fa, false); break;
         default:                 res = bs == 64 ? emit_funary_intrin(t, "cos", fa, bs)
                                       : t->tfu  ? emit_tfu(t, "cospi", LLVMBuildFMul(t->b, fa,
                                                      LLVMConstReal(t->f32, M_1_PI), ""))
                                                 : emit_sincos_f32(t, fa, true); break;
         }
         r = from_float(t, res, bs);
         break;
      }
      /* ffract: x - floor(x). */
      case nir_op_ffract: {
         unsigned     bs = alu->def.bit_size;
         LLVMValueRef fa = as_float(t, alu_src(t, alu, 0, c), bs);
         LLVMValueRef fl = emit_ffloor(t, fa, bs);
         r = from_float(t, LLVMBuildFSub(t->b, fa, fl, "ffract"), bs);
         break;
      }
      /* b2b32: a bool as a 32-bit bool (0 / ~0), as a value spilled to memory. */
      case nir_op_b2b32: {
         LLVMValueRef v = alu_src(t, alu, 0, c);
         if (LLVMTypeOf(v) != LLVMInt1TypeInContext(t->ctx))
            v = LLVMBuildICmp(t->b, LLVMIntNE, v, LLVMConstInt(LLVMTypeOf(v), 0, false), "");
         r = LLVMBuildSExt(t->b, v, t->i32, "b2b32");
         break;
      }
      /* b2b1: normalize a bool to a 1-bit bool (nonzero -> true). */
      case nir_op_b2b1: {
         LLVMValueRef v = alu_src(t, alu, 0, c);
         r = (LLVMTypeOf(v) == LLVMInt1TypeInContext(t->ctx))
            ? v
            : LLVMBuildICmp(t->b, LLVMIntNE, v,
                            LLVMConstInt(LLVMTypeOf(v), 0, false), "b2b1");
         break;
      }
      /* bcsel: select(cond, a, b) -- cond is a NIR bool. */
      case nir_op_bcsel: {
         LLVMValueRef cond = alu_src(t, alu, 0, c);
         if (LLVMTypeOf(cond) != LLVMInt1TypeInContext(t->ctx))
            cond = LLVMBuildICmp(t->b, LLVMIntNE, cond,
                                 LLVMConstInt(LLVMTypeOf(cond), 0, false), "");
         r = LLVMBuildSelect(t->b, cond, alu_src(t, alu, 1, c),
                             alu_src(t, alu, 2, c), "bcsel");
         break;
      }
      default:
         mesa_logw("vortexpipe: vp_nir_to_llvm: unhandled nir_op '%s'",
                   nir_op_infos[alu->op].name);
         VP_FAIL(t);
         return;
      }
      ssa_set(t, alu->def.index, c, r);
   }
}

/* A per-patch tessellation variable: a patch varying or a level. */
static bool
vp_ts_patch_var(const nir_variable *v)
{
   return v->data.patch || v->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
          v->data.location == VARYING_SLOT_TESS_LEVEL_INNER;
}

/* Where patch variable `v` sits in a patch record (VP_TS_PATCH_*), -1 when it
 * has no place there. */
static int
vp_ts_patch_off(const nir_variable *v)
{
   const unsigned loc = v->data.location;
   const unsigned frac = 4u * v->data.location_frac;
   if (loc == VARYING_SLOT_TESS_LEVEL_OUTER)
      return (int)(VP_TS_PATCH_OUTER + frac);
   if (loc == VARYING_SLOT_TESS_LEVEL_INNER)
      return (int)(VP_TS_PATCH_INNER + frac);
   if (loc >= VARYING_SLOT_PATCH0 && loc < VARYING_SLOT_PATCH0 + 32u)
      return (int)(VP_TS_PATCH_VARYINGS + 16u * (loc - VARYING_SLOT_PATCH0) + frac);
   return -1;
}

/* A tessellation variable with one element per control point, which an outer
 * array index selects: every input but a patch one, and the control stage's
 * per-vertex outputs. */
static bool
vp_ts_arrayed(const struct vp_tr *t, const nir_variable *v)
{
   if (vp_ts_patch_var(v))
      return false;
   return (v->data.mode == nir_var_shader_in && (t->is_tcs || t->is_tes)) ||
          (v->data.mode == nir_var_shader_out && t->is_tcs);
}

/* Where geometry input `v` sits in a vertex record: the position at the
 * start, a generic varying in its location's slot as the fragment stage finds
 * it, and the point size and clip and cull distances where the bound vertex
 * shader put them, which the draw passes in (VP_GS_ARG_INPUTS). NULL for an
 * input no vertex shader output can feed. */
static LLVMValueRef
emit_gs_input_offset(struct vp_tr *t, const nir_variable *v)
{
   const unsigned loc = v->data.location;
   const unsigned frac = 4u * v->data.location_frac;
   const int slot = vp_vary_slot(loc);
   if (slot >= 0)
      return vp_iptr_const(t, 16u * (unsigned)slot + frac);
   LLVMValueRef base;
   unsigned at;
   if (loc == VARYING_SLOT_PSIZ) {
      *t->in_flags |= VP_GS_IN_PSIZE;
      base = t->gs_in_psize;
      at = 0;
   } else if (loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1) {
      *t->in_flags |= VP_GS_IN_CLIP;
      base = t->gs_in_clip;
      at = 16u * (loc - VARYING_SLOT_CLIP_DIST0);
   } else if (loc == VARYING_SLOT_CULL_DIST0 || loc == VARYING_SLOT_CULL_DIST1) {
      *t->in_flags |= VP_GS_IN_CULL;
      base = t->gs_in_cull;
      at = 16u * (loc - VARYING_SLOT_CULL_DIST0);
   } else {
      mesa_logw("vortexpipe: geometry input at location %u has no vertex record slot", loc);
      return NULL;
   }
   return LLVMBuildAdd(t->b, base, vp_iptr_const(t, at + frac), "gsinoff");
}

static LLVMValueRef ms_out_element(struct vp_tr *t, const nir_variable *var, LLVMValueRef base,
                                   LLVMValueRef idx);

/* A NIR deref resolves to an i32 byte address, stored in component 0
 * of its SSA def. function_temp vars are LLVM allocas; shader_out
 * vars address into the per-vertex output record. */
static void
emit_deref(struct vp_tr *t, nir_deref_instr *d)
{
   LLVMValueRef addr = NULL;

   switch (d->deref_type) {
   case nir_deref_type_var: {
      nir_variable *v = d->var;
      if (v->data.mode == nir_var_function_temp) {
         struct vp_var *e = vp_var_find(t, v);
         if (!e) {
            if (t->nvars >= VP_MAXV) { VP_FAIL(t); return; }
            /* allocas must sit in the entry block so every deref --
             * including ones inside loops/branches -- is dominated. */
            LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
            LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
            if (first)
               LLVMPositionBuilderBefore(t->b, first);
            else
               LLVMPositionBuilderAtEnd(t->b, t->entry);
            const bool by_location = vp_type_has_struct(v->type);
            LLVMValueRef a = LLVMBuildAlloca(t->b,
               by_location ? LLVMArrayType(t->i32, vp_io_bytes(v->type) / 4u)
                           : glsl_to_llvm(t, v->type),
               v->name ? v->name : "tmp");
            if (by_location)
               LLVMSetAlignment(a, 16);
            LLVMPositionBuilderAtEnd(t->b, cur);
            e = &t->vars[t->nvars++];
            e->var = v; e->alloca = a; e->out_off = -1;
         }
         addr = LLVMBuildPtrToInt(t->b, e->alloca, t->iptr, "");
      } else if (v->data.mode == nir_var_shader_out) {
         struct vp_var *e = vp_var_find(t, v);
         if (!e || e->out_off < 0) { VP_FAIL(t); return; }
         LLVMValueRef off = vp_iptr_const(t, (unsigned)e->out_off);
         if (t->is_ms) {
            /* The output's element 0 in the workgroup's records or entries;
             * the element index (the outer array) steps them. */
            const enum vp_ms_out cls = vp_ms_out_class(v);
            LLVMValueRef base = cls == VP_MS_VERTEX ? t->ms_vrec
                              : cls == VP_MS_PRIM   ? t->ms_prec : t->ms_prims;
            addr = LLVMBuildAdd(t->b, base, off, "msvar");
         } else if (t->is_tcs) {
            /* A patch output in the patch's record; a per-vertex one in the
             * patch's first control-point record, which the vertex index
             * (the outer array) steps from. */
            addr = LLVMBuildAdd(t->b, vp_ts_patch_var(v) ? t->ts_patch_rec : t->ts_cp_base,
                                off, "tcsout");
         } else if (t->is_gs) {
            /* The vertex being formed: EmitVertex copies it to its record. */
            addr = LLVMBuildAdd(t->b, t->gs_cur, off, "gsout");
         } else if (t->is_vs || t->is_tes) {
            /* vertex shader: out_base + vraw * stride + slot_offset. The output
             * slot is the sequential global id (vraw), not the index-resolved
             * vid, so an indexed draw writes records[0..count) in draw order for
             * in-order triangle assembly. */
            LLVMValueRef voff = LLVMBuildMul(t->b, vp_to_iptr(t, t->vraw),
               vp_iptr_const(t, t->out_stride), "");
            addr = LLVMBuildAdd(t->b, t->out_base, voff, "");
            addr = LLVMBuildAdd(t->b, addr, off, "vsout");
         } else {
            /* fragment shader: fs_out_base + slot_offset */
            addr = LLVMBuildAdd(t->b, t->fs_out_base, off, "fsout");
         }
      } else if (v->data.mode == nir_var_shader_in && t->is_fs) {
         /* fragment shader input: an interpolated varying. */
         struct vp_var *e = vp_var_find(t, v);
         if (!e || e->out_off < 0) { VP_FAIL(t); return; }
         addr = LLVMBuildAdd(t->b, t->fs_in_base,
            vp_iptr_const(t, (unsigned)e->out_off), "fsin");
      } else if (v->data.mode == nir_var_shader_in && t->is_vs) {
         /* vertex shader input: load_deref fetches it by location
          * (emit_vs_fetch), so the deref carries no address. */
         addr = vp_iptr_const(t, 0);
      } else if (v->data.mode == nir_var_shader_in && t->is_tes && vp_ts_patch_var(v)) {
         /* An evaluation input the control stage wrote per patch. */
         const int off = vp_ts_patch_off(v);
         if (off < 0) { VP_FAIL(t); return; }
         addr = LLVMBuildAdd(t->b, t->ts_patch_rec, vp_iptr_const(t, (unsigned)off), "tesin");
      } else if (v->data.mode == nir_var_shader_in && (t->is_tcs || t->is_tes)) {
         /* A control-point input: the variable in the patch's first input
          * record, as a geometry input is found in a vertex record. */
         LLVMValueRef off = emit_gs_input_offset(t, v);
         if (!off) { VP_FAIL(t); return; }
         addr = LLVMBuildAdd(t->b, t->gs_in_base, off, "tsin");
      } else if (v->data.mode == nir_var_shader_in && t->is_gs) {
         /* geometry shader input: the variable in the first input vertex's
          * record; the per-vertex index (the outer array) steps records. */
         LLVMValueRef off = emit_gs_input_offset(t, v);
         if (!off) { VP_FAIL(t); return; }
         addr = LLVMBuildAdd(t->b, t->gs_in_base, off, "gsin");
      } else if (v->data.mode == nir_var_uniform) {
         /* a combined image-sampler handle. gfx-v1 binds a single
          * texture to TEX stage 0 through DCRs, so the deref carries
          * no address -- emit_tex ignores the texture/sampler deref
          * sources. A placeholder keeps the SSA chain well-formed. */
         addr = vp_iptr_const(t, 0);
      } else {
         mesa_logw("vortexpipe: vp_nir_to_llvm: deref of unsupported "
                   "var mode %d", (int)v->data.mode);
         VP_FAIL(t);
         return;
      }
      break;
   }
   case nir_deref_type_array: {
      LLVMValueRef base = ssa_get(t, d->parent.ssa->index, 0);
      LLVMValueRef idx  = ssa_get(t, d->arr.index.ssa->index, 0);
      if (!base || !idx) { VP_FAIL(t); return; }
      nir_deref_instr *parent = nir_deref_instr_parent(d);
      if ((t->is_tcs || t->is_tes) && parent->deref_type == nir_deref_type_var &&
          vp_ts_arrayed(t, parent->var)) {
         /* A control point's index selects its record. */
         LLVMValueRef stride = parent->var->data.mode == nir_var_shader_in
                             ? t->gs_in_stride : vp_iptr_const(t, t->out_stride);
         addr = LLVMBuildAdd(t->b, base,
            LLVMBuildMul(t->b, vp_to_iptr(t, idx), stride, ""), "tscp");
         break;
      }
      if (t->is_ms && parent->deref_type == nir_deref_type_var &&
          parent->var->data.mode == nir_var_shader_out) {
         addr = ms_out_element(t, parent->var, base, idx);
         break;
      }
      if (t->is_gs && parent->deref_type == nir_deref_type_var &&
          parent->var->data.mode == nir_var_shader_in) {
         /* A geometry input's vertex index selects a vertex record: the next
          * consecutive one, or the one the input primitive's list entry names. */
         LLVMValueRef rec = idx;
         if (t->gs_in_entry)
            rec = emit_load_i32(t, LLVMBuildAdd(t->b, t->gs_in_entry,
               LLVMBuildMul(t->b, vp_to_iptr(t, idx), vp_iptr_const(t, 4), ""), ""));
         addr = LLVMBuildAdd(t->b, base,
            LLVMBuildMul(t->b, vp_to_iptr(t, rec), t->gs_in_stride, ""), "gsvtx");
         break;
      }
      const unsigned stride = vp_deref_by_location(t, d) ? vp_io_bytes(d->type)
                                                         : glsl_bytes(d->type);
      LLVMValueRef off = LLVMBuildMul(t->b, vp_to_iptr(t, idx),
         vp_iptr_const(t, stride), "");
      addr = LLVMBuildAdd(t->b, base, off, "elem");
      break;
   }
   case nir_deref_type_struct: {
      /* A member of a struct or block: after the locations of the members
       * before it. */
      LLVMValueRef base = ssa_get(t, d->parent.ssa->index, 0);
      if (!base || !vp_deref_by_location(t, d)) {
         VP_FAIL(t);
         return;
      }
      const struct glsl_type *st = nir_deref_instr_parent(d)->type;
      unsigned off = 0;
      for (unsigned i = 0; i < d->strct.index; i++)
         off += vp_io_bytes(glsl_get_struct_field(st, i));
      addr = LLVMBuildAdd(t->b, base, vp_iptr_const(t, off), "member");
      break;
   }
   default:
      mesa_logw("vortexpipe: vp_nir_to_llvm: unhandled deref type %d",
                (int)d->deref_type);
      VP_FAIL(t);
      return;
   }

   ssa_set(t, d->def.index, 0, addr);
}

static void emit_image_load_typeless(struct vp_tr *t, nir_intrinsic_instr *in);
static void emit_image_store_typeless(struct vp_tr *t, nir_intrinsic_instr *in);
static void emit_image_access(struct vp_tr *t, nir_intrinsic_instr *in, bool store,
                              bool sparse, enum pipe_format fmt);
static bool img_may_take_view_format(nir_intrinsic_instr *in, bool store, bool sparse,
                                     enum pipe_format fmt);
static LLVMValueRef emit_image_texel_off(struct vp_tr *t, nir_intrinsic_instr *in,
                                         LLVMValueRef desc, unsigned bpp,
                                         LLVMValueRef coords[3], LLVMValueRef *resident,
                                         LLVMValueRef skip);
static LLVMValueRef emit_image_null(struct vp_tr *t, nir_intrinsic_instr *in,
                                    LLVMValueRef base);
static LLVMValueRef emit_image_skip(struct vp_tr *t, nir_intrinsic_instr *in,
                                    LLVMValueRef desc, LLVMValueRef null);
static LLVMValueRef emit_image_skip_addr(struct vp_tr *t, LLVMValueRef skip,
                                         LLVMValueRef addr, bool write);
static LLVMValueRef emit_image_load_addr(struct vp_tr *t, LLVMValueRef addr,
                                         LLVMValueRef resident);

/* A storage image access's texel coordinates, i32: x; the row y, none for a
 * buffer or 1D image; and the layer -- an array layer (taken from y for a 1D
 * array), a cube face (6 * cube + face in a cube array), a 3D slice, or a
 * subpass input's view layer. A component the coordinate lacks is 0. */
static void
img_texel_coords(struct vp_tr *t, nir_intrinsic_instr *in,
                 LLVMValueRef *x, LLVMValueRef *y, LLVMValueRef *layer)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   const bool array = nir_intrinsic_image_array(in);
   const unsigned n = in->src[1].ssa->num_components;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef c[3];
   for (unsigned i = 0; i < 3; i++)
      c[i] = i < n ? ssa_get(t, in->src[1].ssa->index, i) : zero;
   *x = c[0];
   *y = (dim == GLSL_SAMPLER_DIM_BUF || dim == GLSL_SAMPLER_DIM_1D) ? zero : c[1];
   if (dim == GLSL_SAMPLER_DIM_1D && array)
      *layer = c[1];
   else if (array || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE ||
            dim == GLSL_SAMPLER_DIM_SUBPASS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      *layer = c[2];
   else
      *layer = zero;
}

static bool
img_is_sparse_load(const nir_intrinsic_instr *in)
{
   return in->intrinsic == nir_intrinsic_image_sparse_load ||
          in->intrinsic == nir_intrinsic_bindless_image_sparse_load;
}

/* A sparse image load's residency code, its last component: `resident`, the
 * i32 emit_image_texel_off answered with. */
static void
emit_image_residency(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef resident)
{
   ssa_set(t, in->def.index, in->def.num_components - 1,
           LLVMBuildIntCast2(t->b, resident,
                             LLVMIntTypeInContext(t->ctx, in->def.bit_size), false, ""));
}

/* A storage-image value in the 32-bit lane the encoders take: a 16-bit float
 * widened to f32 bits, a 16-bit integer extended by the format's sign. */
static LLVMValueRef
img_lane_in(struct vp_tr *t, LLVMValueRef v, unsigned bits, bool is_float, bool sint)
{
   if (bits != 16)
      return v;
   LLVMTypeRef i16 = LLVMInt16TypeInContext(t->ctx);
   v = LLVMBuildTruncOrBitCast(t->b, v, i16, "");
   if (is_float)
      return LLVMBuildBitCast(t->b, LLVMBuildFPExt(t->b,
         LLVMBuildBitCast(t->b, v, LLVMHalfTypeInContext(t->ctx), ""), t->f32, ""), t->i32, "");
   return sint ? LLVMBuildSExt(t->b, v, t->i32, "") : LLVMBuildZExt(t->b, v, t->i32, "");
}

/* A decoded 32-bit lane narrowed to a 16-bit result: a float rounded to half,
 * an integer's low half. */
static LLVMValueRef
img_lane_out(struct vp_tr *t, LLVMValueRef v, unsigned bits, bool is_float)
{
   if (bits != 16)
      return v;
   LLVMTypeRef i16 = LLVMInt16TypeInContext(t->ctx);
   if (is_float)
      return LLVMBuildBitCast(t->b, LLVMBuildFPTrunc(t->b,
         LLVMBuildBitCast(t->b, v, t->f32, ""), LLVMHalfTypeInContext(t->ctx), ""), i16, "");
   return LLVMBuildTrunc(t->b, v, i16, "");
}

/* An integer lane saturated to a field of `bits`, unsigned or signed. */
static LLVMValueRef
img_int_sat(struct vp_tr *t, LLVMValueRef v, unsigned bits, bool sint)
{
   if (bits >= 32)
      return v;
   if (sint) {
      LLVMValueRef hi = LLVMConstInt(t->i32, (1u << (bits - 1)) - 1u, false);
      LLVMValueRef lo = LLVMConstInt(t->i32, (uint64_t)(int64_t)-(1 << (bits - 1)), true);
      v = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, v, hi, ""), hi, v, "");
      return LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, v, lo, ""), lo, v, "");
   }
   LLVMValueRef hi = LLVMConstInt(t->i32, (1u << bits) - 1u, false);
   return LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, v, hi, ""), hi, v, "");
}

/* RTU emit helpers (defined after the TEX emitters, below). */
static LLVMValueRef emit_vx_rt_get(struct vp_tr *t, unsigned slot, LLVMValueRef status);
static LLVMValueRef emit_vx_rt_wtrace(struct vp_tr *t, LLVMValueRef scene,
                                      LLVMValueRef flags_cull,
                                      LLVMValueRef ray[8]);
static LLVMValueRef emit_vx_rt_wtrace_pl(struct vp_tr *t, LLVMValueRef scene,
                                         LLVMValueRef flags_cull,
                                         LLVMValueRef ray[8]);
static LLVMValueRef emit_vx_rt_wait(struct vp_tr *t, LLVMValueRef handle);
static void         emit_vx_rt_cb_ret(struct vp_tr *t, LLVMValueRef action);
static void         emit_vx_rt_continue(struct vp_tr *t, LLVMValueRef action,
                                        LLVMValueRef tval, LLVMValueRef attr);

/* A float add has no AMO: retry a compare-and-swap of the word until no other
 * writer came between the read and the swap. Each attempt is one amocas, so the
 * lanes of a warp contending for one word retire at least one per pass. The
 * compare is bitwise, which a NaN or a signed zero in memory needs. Returns the
 * word this lane's add replaced. */
static LLVMValueRef
emit_atomic_fadd(struct vp_tr *t, LLVMValueRef p, LLVMValueRef v)
{
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_loop = LLVMAppendBasicBlockInContext(t->ctx, fn, "fadd_cas");
   LLVMBasicBlockRef bb_done = LLVMAppendBasicBlockInContext(t->ctx, fn, "fadd_done");
   LLVMValueRef first = LLVMBuildLoad2(t->b, t->i32, p, "fadd_ld");
   LLVMSetOrdering(first, LLVMAtomicOrderingMonotonic);
   LLVMSetAlignment(first, 4);
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_loop);

   LLVMPositionBuilderAtEnd(t->b, bb_loop);
   LLVMValueRef cur = LLVMBuildPhi(t->b, t->i32, "fadd_cur");
   LLVMValueRef sum = LLVMBuildBitCast(t->b, LLVMBuildFAdd(t->b,
      LLVMBuildBitCast(t->b, cur, t->f32, ""), LLVMBuildBitCast(t->b, v, t->f32, ""), ""),
      t->i32, "fadd_sum");
   LLVMValueRef r = LLVMBuildAtomicCmpXchg(t->b, p, cur, sum,
      LLVMAtomicOrderingMonotonic,
      LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   LLVMValueRef seen = LLVMBuildExtractValue(t->b, r, 0, "fadd_seen");
   LLVMBuildCondBr(t->b, LLVMBuildExtractValue(t->b, r, 1, "fadd_ok"), bb_done, bb_loop);
   LLVMValueRef iv[2] = { first, seen };
   LLVMBasicBlockRef ib[2] = { bb_pre, bb_loop };
   LLVMAddIncoming(cur, iv, ib, 2);

   LLVMPositionBuilderAtEnd(t->b, bb_done);
   return cur;
}

/* Float min/max as one integer AMO. Ordered as floats, non-negative values sort
 * like their bit patterns read as signed integers, and negative values (sign bit
 * set) sort in reverse of their patterns read as unsigned. So a non-negative
 * operand takes amomax (amomin for min) and a negative one amominu (amomaxu):
 * either way every memory value orders correctly against it, signed zeros
 * included (-0 < +0). A NaN operand leaves memory alone, so it is replaced by
 * the identity of the integer op it would take.
 *
 * A NaN already in memory is the one case the integer order gets wrong: the
 * result must be the operand, but the AMO may keep the NaN. That is visible from
 * the returned word alone, and only then is the operand stored by a
 * compare-and-swap loop on the float result; this lane's result is the word the
 * winning swap replaced. Returns the word this lane's operation replaced. */
static LLVMValueRef
emit_atomic_fminmax(struct vp_tr *t, LLVMValueRef p, LLVMValueRef v, bool is_max)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fv   = LLVMBuildBitCast(t->b, v, t->f32, "");
   LLVMValueRef vnan = LLVMBuildFCmp(t->b, LLVMRealUNO, fv, fv, "fmm_vnan");
   LLVMValueRef vneg = LLVMBuildICmp(t->b, LLVMIntSLT, v, zero, "fmm_vneg");

   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_pos = LLVMAppendBasicBlockInContext(t->ctx, fn, "fmm_pos");
   LLVMBasicBlockRef bb_neg = LLVMAppendBasicBlockInContext(t->ctx, fn, "fmm_neg");
   LLVMBasicBlockRef bb_amo = LLVMAppendBasicBlockInContext(t->ctx, fn, "fmm_amo");
   LLVMBasicBlockRef bb_cas = LLVMAppendBasicBlockInContext(t->ctx, fn, "fmm_cas");
   LLVMBasicBlockRef bb_done = LLVMAppendBasicBlockInContext(t->ctx, fn, "fmm_done");
   LLVMBuildCondBr(t->b, vneg, bb_neg, bb_pos);

   LLVMPositionBuilderAtEnd(t->b, bb_pos);
   LLVMValueRef opos = LLVMBuildSelect(t->b, vnan,
      LLVMConstInt(t->i32, is_max ? 0x80000000u : 0x7fffffffu, false), v, "");
   LLVMValueRef old_pos = LLVMBuildAtomicRMW(t->b,
      is_max ? LLVMAtomicRMWBinOpMax : LLVMAtomicRMWBinOpMin, p, opos,
      LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   /* Whether the AMO stored the operand: it beat the old word in signed order. */
   LLVMValueRef st_pos = LLVMBuildICmp(t->b, is_max ? LLVMIntSGT : LLVMIntSLT,
                                       opos, old_pos, "");
   LLVMBuildBr(t->b, bb_amo);

   LLVMPositionBuilderAtEnd(t->b, bb_neg);
   LLVMValueRef oneg = LLVMBuildSelect(t->b, vnan,
      LLVMConstInt(t->i32, is_max ? 0xffffffffu : 0u, false), v, "");
   LLVMValueRef old_neg = LLVMBuildAtomicRMW(t->b,
      is_max ? LLVMAtomicRMWBinOpUMin : LLVMAtomicRMWBinOpUMax, p, oneg,
      LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   LLVMValueRef st_neg = LLVMBuildICmp(t->b, is_max ? LLVMIntULT : LLVMIntUGT,
                                       oneg, old_neg, "");
   LLVMBuildBr(t->b, bb_amo);

   LLVMPositionBuilderAtEnd(t->b, bb_amo);
   LLVMValueRef old = LLVMBuildPhi(t->b, t->i32, "fmm_old");
   LLVMValueRef stored = LLVMBuildPhi(t->b, LLVMInt1TypeInContext(t->ctx), "fmm_st");
   {
      LLVMValueRef iv[2] = { old_pos, old_neg };
      LLVMValueRef is[2] = { st_pos, st_neg };
      LLVMBasicBlockRef ib[2] = { bb_pos, bb_neg };
      LLVMAddIncoming(old, iv, ib, 2);
      LLVMAddIncoming(stored, is, ib, 2);
   }
   LLVMValueRef fold = LLVMBuildBitCast(t->b, old, t->f32, "");
   LLVMValueRef onan = LLVMBuildFCmp(t->b, LLVMRealUNO, fold, fold, "fmm_onan");
   LLVMValueRef need = LLVMBuildAnd(t->b, onan,
      LLVMBuildAnd(t->b, LLVMBuildNot(t->b, vnan, ""), LLVMBuildNot(t->b, stored, ""), ""),
      "fmm_need");
   LLVMBasicBlockRef bb_amo_end = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, need, bb_cas, bb_done);

   LLVMPositionBuilderAtEnd(t->b, bb_cas);
   LLVMValueRef cur = LLVMBuildPhi(t->b, t->i32, "fmm_cur");
   LLVMValueRef want = LLVMBuildBitCast(t->b,
      emit_fminmax(t, is_max, LLVMBuildBitCast(t->b, cur, t->f32, ""), fv, 32),
      t->i32, "fmm_want");
   LLVMValueRef r = LLVMBuildAtomicCmpXchg(t->b, p, cur, want,
      LLVMAtomicOrderingMonotonic,
      LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   LLVMValueRef seen = LLVMBuildExtractValue(t->b, r, 0, "fmm_seen");
   LLVMBuildCondBr(t->b, LLVMBuildExtractValue(t->b, r, 1, ""), bb_done, bb_cas);
   {
      LLVMValueRef iv[2] = { old, seen };
      LLVMBasicBlockRef ib[2] = { bb_amo_end, bb_cas };
      LLVMAddIncoming(cur, iv, ib, 2);
   }

   LLVMPositionBuilderAtEnd(t->b, bb_done);
   LLVMValueRef res = LLVMBuildPhi(t->b, t->i32, "fmm_res");
   LLVMValueRef iv[2] = { old, cur };
   LLVMBasicBlockRef ib[2] = { bb_amo_end, bb_cas };
   LLVMAddIncoming(res, iv, ib, 2);
   return res;
}

/* A 64-bit integer atomic on a 32-bit device: the .D atomic encodings run on
 * even-aligned register pairs ("R"), the RV32 pairing Zacas defines for
 * amocas.d and the device's AMO64 extension extends to every .D atomic. The
 * toolchain does not lower an i64 atomicrmw or cmpxchg to them on rv32, so they
 * are emitted as raw encodings (funct7 = funct5 << 2 | aq | rl), relaxed (no
 * aq/rl) like every other device atomic (see emit_atomic_at). `cmp` is the
 * compare-and-swap comparand, which rides in rd. */
static LLVMValueRef
emit_atomic64_pair(struct vp_tr *t, unsigned funct5, LLVMValueRef p,
                   LLVMValueRef v, LLVMValueRef cmp)
{
   char s[64];
   int n = snprintf(s, sizeof s, ".insn r 0x2f, 3, 0x%x, $0, $1, $2",
                    funct5 << 2);
   LLVMTypeRef args[3] = { t->ptr, t->i64, t->i64 };
   unsigned nargs = cmp ? 3 : 2;
   const char *cons = cmp ? "=R,r,R,0,~{memory}" : "=R,r,R,~{memory}";
   LLVMTypeRef fnty = LLVMFunctionType(t->i64, args, nargs, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, (char *)cons, strlen(cons),
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[3] = { p, v, cmp };
   return LLVMBuildCall2(t->b, fnty, ia, a, nargs, "amo64");
}

/* A SPIR-V 64-bit atomic load or store on a 32-bit device (ACCESS_ATOMIC on
 * the lowered load/store, see spirv_to_nir) must be one indivisible access,
 * which rv32 cannot do with a plain i64 load/store (the backend tears it into
 * two words). Lower it to a read-modify-write that leaves the value unchanged:
 * a load is amoor.d with 0 (returns the word), a store is amoswap.d (the old
 * value is discarded). `addr` is the integer device address. Returns the loaded
 * i64 for a load, NULL for a store. Caller has checked bit_size==64, rv32 and
 * vp_has_int64_atomics(). */
static LLVMValueRef
emit_atomic64_access(struct vp_tr *t, LLVMValueRef addr, LLVMValueRef store_val)
{
   LLVMValueRef p = LLVMBuildIntToPtr(t->b, addr, t->ptr, "");
   if (store_val) {
      emit_atomic64_pair(t, 0x01 /* amoswap */, p, store_val, NULL);
      return NULL;
   }
   return emit_atomic64_pair(t, 0x08 /* amoor */, p, LLVMConstInt(t->i64, 0, false), NULL);
}

/* True when this load/store carries a SPIR-V atomic marker and must be widened
 * to a read-modify-write on a 32-bit device (a 64-bit atomic load or store). */
static bool
vp_is_atomic64_access(struct vp_tr *t, const nir_intrinsic_instr *in, unsigned bit_size,
                      unsigned num_components)
{
   if (!(bit_size == 64 && !vp_xlen_is_64()
         && nir_intrinsic_has_access(in)
         && (nir_intrinsic_access(in) & ACCESS_ATOMIC)
         && vp_has_int64_atomics()))
      return false;
   /* An atomic access is one scalar; anything wider has no indivisible form. */
   if (num_components != 1) {
      mesa_logw("vortexpipe: %u-component 64-bit atomic access unsupported",
                num_components);
      VP_FAIL(t);
   }
   return true;
}

/* Emit an atomic at device pointer p, setting the intrinsic's def to the old
 * value. Data sources start at src index `di` (rmw: [di]=value; swap:
 * [di]=compare, [di+1]=new). The integer ops and exchange map to one AMO each,
 * .W for 32 bits and .D for 64 (register pairs on a 32-bit device,
 * emit_atomic64_pair); the 32-bit float ops are built from AMOs
 * (emit_atomic_fadd, emit_atomic_fminmax). Shared by the SSBO, global, shared
 * and image atomic intrinsics, which differ only in how p is formed.
 *
 * Every atomic is relaxed (monotonic: an AMO without aq/rl). A NIR atomic
 * orders nothing by itself; SPIR-V's acquire and release semantics reach the
 * shader as barriers around it (vtn_emit_memory_barrier), which emit_barrier
 * maps to fences. On the device an AMO's .aq/.rl is a fence of its own, which
 * holds the warp's LSU block until the core's L1 has quiesced, so ordering the
 * AMO as well would pay two more fences for every atomic, a relaxed counter's
 * or a shared-memory one's included. The AMO is coherent without them: it is
 * performed at the last-level cache, and the L1 drops its copy of the line on
 * the way. */
static void
emit_atomic_at(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef p,
               unsigned di, bool is_swap)
{
   nir_atomic_op aop = nir_intrinsic_atomic_op(in);
   if (in->def.bit_size != 32 && in->def.bit_size != 64) {
      mesa_logw("vortexpipe: %u-bit atomic unsupported", in->def.bit_size);
      VP_FAIL(t);
      return;
   }
   if (in->def.bit_size == 64 && !vp_xlen_is_64()) {
      if (!vp_has_int64_atomics()) {
         /* The device has no register-pair 64-bit atomic (no AMO64, or no
          * Zacas for the comparand); there is no correct lowering, so fail
          * visibly rather than emit a form the device would trap. */
         mesa_logw("vortexpipe: 64-bit atomic but the device has no int64 atomics");
         VP_FAIL(t);
         return;
      }
      unsigned funct5;
      switch (is_swap ? nir_atomic_op_cmpxchg : aop) {
      case nir_atomic_op_iadd:    funct5 = 0x00; break;
      case nir_atomic_op_xchg:    funct5 = 0x01; break;
      case nir_atomic_op_cmpxchg: funct5 = 0x05; break;
      case nir_atomic_op_ixor:    funct5 = 0x04; break;
      case nir_atomic_op_ior:     funct5 = 0x08; break;
      case nir_atomic_op_iand:    funct5 = 0x0c; break;
      case nir_atomic_op_imin:    funct5 = 0x10; break;
      case nir_atomic_op_imax:    funct5 = 0x14; break;
      case nir_atomic_op_umin:    funct5 = 0x18; break;
      case nir_atomic_op_umax:    funct5 = 0x1c; break;
      default:
         mesa_logw("vortexpipe: 64-bit atomic op %d unsupported", aop);
         VP_FAIL(t);
         return;
      }
      LLVMValueRef r = is_swap
         ? emit_atomic64_pair(t, funct5, p, intr_src(t, in, di + 1), intr_src(t, in, di))
         : emit_atomic64_pair(t, funct5, p, intr_src(t, in, di), NULL);
      ssa_set(t, in->def.index, 0, r);
      return;
   }
   if (in->def.bit_size == 64 && nir_atomic_op_type(aop) == nir_type_float) {
      mesa_logw("vortexpipe: 64-bit float atomic unsupported");
      VP_FAIL(t);
      return;
   }
   if (is_swap) {
      if (aop != nir_atomic_op_cmpxchg) {
         mesa_logw("vortexpipe: atomic_swap op %d unsupported", aop);
         VP_FAIL(t);
         return;
      }
      LLVMValueRef r = LLVMBuildAtomicCmpXchg(t->b, p,
         intr_src(t, in, di), intr_src(t, in, di + 1),
         LLVMAtomicOrderingMonotonic,
         LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
      ssa_set(t, in->def.index, 0, LLVMBuildExtractValue(t->b, r, 0, "amocas"));
      return;
   }
   LLVMValueRef v = intr_src(t, in, di);
   LLVMAtomicRMWBinOp op;
   switch (aop) {
   case nir_atomic_op_iadd: op = LLVMAtomicRMWBinOpAdd;  break;
   case nir_atomic_op_xchg: op = LLVMAtomicRMWBinOpXchg; break;
   case nir_atomic_op_iand: op = LLVMAtomicRMWBinOpAnd;  break;
   case nir_atomic_op_ior:  op = LLVMAtomicRMWBinOpOr;   break;
   case nir_atomic_op_ixor: op = LLVMAtomicRMWBinOpXor;  break;
   case nir_atomic_op_imin: op = LLVMAtomicRMWBinOpMin;  break;
   case nir_atomic_op_imax: op = LLVMAtomicRMWBinOpMax;  break;
   case nir_atomic_op_umin: op = LLVMAtomicRMWBinOpUMin; break;
   case nir_atomic_op_umax: op = LLVMAtomicRMWBinOpUMax; break;
   case nir_atomic_op_fadd:
      ssa_set(t, in->def.index, 0, emit_atomic_fadd(t, p, v));
      return;
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      ssa_set(t, in->def.index, 0,
              emit_atomic_fminmax(t, p, v, aop == nir_atomic_op_fmax));
      return;
   default:
      mesa_logw("vortexpipe: atomic op %d unsupported", aop);
      VP_FAIL(t);
      return;
   }
   LLVMValueRef r = LLVMBuildAtomicRMW(t->b, op, p, v,
      LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   ssa_set(t, in->def.index, 0, r);
}

/* Lazily allocate the per-thread scratch region (nir->scratch_size bytes) as an
 * entry-block alloca; return its base as an iptr byte address. */
static LLVMValueRef
emit_scratch_base(struct vp_tr *t)
{
   if (!t->scratch_base && t->scratch_device) {
      /* Hardware thread (core, warp, lane) -> its slice, computed once on entry
       * so every scratch access is one add. */
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
      LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
      if (first)
         LLVMPositionBuilderBefore(t->b, first);
      else
         LLVMPositionBuilderAtEnd(t->b, t->entry);
      LLVMValueRef core  = emit_csr_read(t, VX_CSR_CORE_ID, "core");
      LLVMValueRef warp  = emit_csr_read(t, VX_CSR_WARP_ID, "warp");
      LLVMValueRef lane  = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
      LLVMValueRef nw    = emit_csr_read(t, VX_CSR_NUM_WARPS, "nw");
      LLVMValueRef nt    = emit_csr_read(t, VX_CSR_NUM_THREADS, "nt");
      LLVMValueRef hart  = LLVMBuildAdd(t->b,
         LLVMBuildMul(t->b, LLVMBuildAdd(t->b, LLVMBuildMul(t->b, core, nw, ""), warp, ""),
                      nt, ""), lane, "hart");
      LLVMValueRef bk = LLVMConstInt(t->i64, VP_ARG_SCRATCH, false);
      LLVMValueRef sk = LLVMConstInt(t->i64, VP_ARG_SCRATCH_STRIDE, false);
      LLVMValueRef base = LLVMBuildLoad2(t->b, t->i64,
         LLVMBuildGEP2(t->b, t->i64, t->arg, &bk, 1, ""), "scratch_base");
      LLVMValueRef stride = LLVMBuildLoad2(t->b, t->i64,
         LLVMBuildGEP2(t->b, t->i64, t->arg, &sk, 1, ""), "scratch_stride");
      base   = LLVMBuildTruncOrBitCast(t->b, base, t->iptr, "");
      stride = LLVMBuildTruncOrBitCast(t->b, stride, t->iptr, "");
      hart   = LLVMBuildZExtOrBitCast(t->b, hart, t->iptr, "");
      t->scratch_base = LLVMBuildAdd(t->b, base, LLVMBuildMul(t->b, hart, stride, ""),
                                     "scratch");
      LLVMPositionBuilderAtEnd(t->b, cur);
   }
   if (!t->scratch_base) {
      unsigned sz = t->scratch_size ? t->scratch_size : 4u;
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
      LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
      if (first)
         LLVMPositionBuilderBefore(t->b, first);
      else
         LLVMPositionBuilderAtEnd(t->b, t->entry);
      LLVMValueRef a = LLVMBuildArrayAlloca(t->b, t->i8,
         LLVMConstInt(t->i32, sz, false), "scratch");
      LLVMPositionBuilderAtEnd(t->b, cur);
      t->scratch_base = LLVMBuildPtrToInt(t->b, a, t->iptr, "");
   }
   return t->scratch_base;
}

/* Load a 32-bit lp_jit_image field at `byte_off` from the descriptor address. */
static LLVMValueRef
img_desc_u32(struct vp_tr *t, LLVMValueRef desc, unsigned byte_off)
{
   LLVMValueRef a = LLVMBuildAdd(t->b, desc,
      LLVMConstInt(LLVMTypeOf(desc), byte_off, false), "");
   LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
   return LLVMBuildLoad2(t->b, t->i32, p, "imgfld");
}

/* f32 -> unsigned-normalized integer of `bits` width, value given as its i32 bit
 * pattern (Vulkan "Conversion From Floating-Point to Normalized Fixed-Point":
 * clamp to [0,1], NaN -> 0, then the integer nearest f * (2^b - 1)). Covers the
 * 8-bit channels of RGBA8_UNORM and the 10/2-bit channels of R10G10B10A2_UNORM.
 *
 * The product is rounded to nearest, ties to even, from its exact value. The fp32
 * product p = f*m can itself round onto a half-integer the exact product is not
 * on (or round f*m + 0.5 up to the next integer, as trunc(f*m + 0.5) did: f =
 * 0.49999997/255 gave 1), so the rounding error e = fma(f, m, -p), which is
 * exact, settles a tie p sits on: e > 0 rounds up, e < 0 down, e == 0 is a real
 * tie and goes to even. Away from a half-integer p rounds like the exact value
 * (|e| <= ulp(p)/2 and half-integers are fp32 values below 2^23). */
static LLVMValueRef
f32bits_to_unorm(struct vp_tr *t, LLVMValueRef vi, unsigned bits)
{
   const unsigned mask = (1u << bits) - 1u;
   LLVMValueRef f    = LLVMBuildBitCast(t->b, vi, t->f32, "");
   LLVMValueRef z    = LLVMConstReal(t->f32, 0.0);
   LLVMValueRef one  = LLVMConstReal(t->f32, 1.0);
   LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
   LLVMValueRef m    = LLVMConstReal(t->f32, (double)mask);
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, f, z, ""), f, z, "");
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, f, one, ""), f, one, "");

   LLVMValueRef p = LLVMBuildFMul(t->b, f, m, "unorm_p");
   LLVMTypeRef  fargs[3] = { t->f32, t->f32, t->f32 };
   LLVMTypeRef  fmaty = LLVMFunctionType(t->f32, fargs, 3, false);
   LLVMValueRef fmafn = LLVMGetNamedFunction(t->mod, "llvm.fma.f32");
   if (!fmafn)
      fmafn = LLVMAddFunction(t->mod, "llvm.fma.f32", fmaty);
   LLVMValueRef fa[3] = { f, m, LLVMBuildFNeg(t->b, p, "") };
   LLVMValueRef e = LLVMBuildCall2(t->b, fmaty, fmafn, fa, 3, "unorm_err");

   LLVMValueRef n = emit_funary_intrin(t, "nearbyint", p, 32);
   LLVMValueRef d = LLVMBuildFSub(t->b, p, n, "");
   LLVMValueRef tie = LLVMBuildOr(t->b,
      LLVMBuildFCmp(t->b, LLVMRealOEQ, d, half, ""),
      LLVMBuildFCmp(t->b, LLVMRealOEQ, d, LLVMConstReal(t->f32, -0.5), ""), "");
   LLVMValueRef up = LLVMBuildAnd(t->b, tie,
      LLVMBuildFCmp(t->b, LLVMRealOGT, e, z, ""), "");
   LLVMValueRef dn = LLVMBuildAnd(t->b, tie,
      LLVMBuildFCmp(t->b, LLVMRealOLT, e, z, ""), "");
   n = LLVMBuildSelect(t->b, up, LLVMBuildFAdd(t->b, p, half, ""), n, "");
   n = LLVMBuildSelect(t->b, dn, LLVMBuildFSub(t->b, p, half, ""), n, "unorm_n");
   LLVMValueRef b = LLVMBuildFPToUI(t->b, n, t->i32, "");
   return LLVMBuildAnd(t->b, b, LLVMConstInt(t->i32, mask, false), "");
}

/* `bits`-wide unsigned-normalized field (low bits of `word`) -> f32 in [0,1],
 * returned as its i32 bit pattern. */
static LLVMValueRef
unorm_to_f32bits(struct vp_tr *t, LLVMValueRef word, unsigned bits)
{
   LLVMValueRef m = LLVMBuildAnd(t->b, word,
      LLVMConstInt(t->i32, (1u << bits) - 1u, false), "");
   LLVMValueRef f = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, m, t->f32, ""),
      LLVMConstReal(t->f32, 1.0 / (double)((1u << bits) - 1u)), "");
   return LLVMBuildBitCast(t->b, f, t->i32, "");
}

/* f32 (as i32 bits) -> `bits`-wide signed-normalized field: clamp to [-1,1], scale
 * by 2^(bits-1)-1 and round to nearest. Returned in the low bits of an i32. */
static LLVMValueRef
f32bits_to_snorm(struct vp_tr *t, LLVMValueRef vi, unsigned bits)
{
   const double scale = (double)((1u << (bits - 1)) - 1u);
   LLVMValueRef f   = LLVMBuildBitCast(t->b, vi, t->f32, "");
   LLVMValueRef lo  = LLVMConstReal(t->f32, -1.0);
   LLVMValueRef hi  = LLVMConstReal(t->f32, 1.0);
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, f, lo, ""), f, lo, "");
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, f, hi, ""), f, hi, "");
   LLVMValueRef p = emit_funary_intrin(t, "nearbyint",
      LLVMBuildFMul(t->b, f, LLVMConstReal(t->f32, scale), ""), 32);
   return LLVMBuildAnd(t->b, LLVMBuildFPToSI(t->b, p, t->i32, ""),
                       LLVMConstInt(t->i32, (1u << bits) - 1u, false), "");
}

/* `bits`-wide signed-normalized field (low bits of `word`) -> f32 in [-1,1], as its
 * i32 bit pattern. The most negative code maps to -1 like the next one up. */
static LLVMValueRef
snorm_to_f32bits(struct vp_tr *t, LLVMValueRef word, unsigned bits)
{
   LLVMValueRef sh = LLVMConstInt(t->i32, 32u - bits, false);
   LLVMValueRef v = LLVMBuildAShr(t->b, LLVMBuildShl(t->b, word, sh, ""), sh, "");
   LLVMValueRef f = LLVMBuildFMul(t->b, LLVMBuildSIToFP(t->b, v, t->f32, ""),
      LLVMConstReal(t->f32, 1.0 / (double)((1u << (bits - 1)) - 1u)), "");
   LLVMValueRef m1 = LLVMConstReal(t->f32, -1.0);
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, f, m1, ""), m1, f, "");
   return LLVMBuildBitCast(t->b, f, t->i32, "");
}

/* f32 (as i32 bits) -> unsigned float, 5-bit exponent + `mbits` mantissa, no sign
 * (the packed floats of R11G11B10: R,G use mbits=6, B uses mbits=5). These share
 * the IEEE half's 5-bit exponent, so the value is relayed through a half: fptrunc
 * supplies correct rounding/denormals/overflow, and the field is the top (5+mbits)
 * bits of the half with the always-zero sign dropped. */
static LLVMValueRef
f32bits_to_ufloat(struct vp_tr *t, LLVMValueRef vi, unsigned mbits)
{
   unsigned shift = 10 - mbits;                 /* a half carries 10 mantissa bits */
   unsigned mask  = (1u << (5 + mbits)) - 1u;
   LLVMValueRef f = LLVMBuildBitCast(t->b, vi, t->f32, "");
   f = LLVMBuildSelect(t->b,                    /* unsigned: clamp <=0 and NaN to 0 */
      LLVMBuildFCmp(t->b, LLVMRealOGT, f, LLVMConstReal(t->f32, 0.0), ""),
      f, LLVMConstReal(t->f32, 0.0), "");
   LLVMValueRef hi = LLVMBuildZExt(t->b,
      LLVMBuildBitCast(t->b, LLVMBuildFPTrunc(t->b, f,
         LLVMHalfTypeInContext(t->ctx), ""), LLVMInt16TypeInContext(t->ctx), ""),
      t->i32, "");
   /* round the dropped low mantissa bits (round half up); a carry propagates
    * through the mantissa into the exponent, matching IEEE overflow to inf. */
   hi = LLVMBuildAdd(t->b, hi, LLVMConstInt(t->i32, 1u << (shift - 1), false), "");
   return LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, hi, LLVMConstInt(t->i32, shift, false), ""),
      LLVMConstInt(t->i32, mask, false), "");
}

/* inverse of f32bits_to_ufloat: unsigned-float field (low bits of `word`) -> f32
 * bit pattern, via the same half relay. */
static LLVMValueRef
ufloat_to_f32bits(struct vp_tr *t, LLVMValueRef word, unsigned mbits)
{
   unsigned shift = 10 - mbits;
   unsigned mask  = (1u << (5 + mbits)) - 1u;
   LLVMValueRef fld = LLVMBuildAnd(t->b, word,
      LLVMConstInt(t->i32, mask, false), "");
   LLVMValueRef h16 = LLVMBuildTrunc(t->b,
      LLVMBuildShl(t->b, fld, LLVMConstInt(t->i32, shift, false), ""),
      LLVMInt16TypeInContext(t->ctx), "");
   LLVMValueRef ff = LLVMBuildFPExt(t->b,
      LLVMBuildBitCast(t->b, h16, LLVMHalfTypeInContext(t->ctx), ""), t->f32, "");
   return LLVMBuildBitCast(t->b, ff, t->i32, "");
}

/* gl_LocalInvocationIndex: the row-major linearization (z*dimY + y)*dimX + x
 * of the CTA-local thread id. Not warp_id*NT + lane: VX_CSR_WARP_ID is the
 * PHYSICAL warp, and a CTA need not start on warp 0. */
static LLVMValueRef
emit_local_invocation_index(struct vp_tr *t)
{
   LLVMValueRef x  = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X,     "ltx");
   LLVMValueRef y  = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X + 1, "lty");
   LLVMValueRef z  = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X + 2, "ltz");
   LLVMValueRef dx = emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X,     "bdx");
   LLVMValueRef dy = emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X + 1, "bdy");
   return LLVMBuildAdd(t->b,
      LLVMBuildMul(t->b,
         LLVMBuildAdd(t->b, LLVMBuildMul(t->b, z, dy, ""), y, ""), dx, ""),
      x, "lii");
}

/* What the wrapper leaves in the input record for interpolateAt*: the pixel,
 * the primitive's edge planes (rast_vary_t) and its three VS records, from
 * which an input is evaluated anywhere in the pixel exactly as the wrapper
 * evaluates it at the centre. Pointers take 8 bytes at either XLEN. */
#define VP_INTERP_REC_PX    0u
#define VP_INTERP_REC_PY    4u
#define VP_INTERP_REC_VARY  8u
#define VP_INTERP_REC_VREC  16u
#define VP_INTERP_REC_SMASK 40u   /* the raster coverage centroid inputs see */
#define VP_INTERP_REC_BYTES 48u

static LLVMValueRef addk(struct vp_tr *t, LLVMValueRef v, unsigned k);
static LLVMValueRef emit_load_f32(struct vp_tr *t, LLVMValueRef addr);
static void emit_sample_offset(struct vp_tr *t, LLVMValueRef id, LLVMValueRef *dx,
                               LLVMValueRef *dy);
static void emit_fs_bary_at(struct vp_tr *t, LLVMValueRef vary, const LLVMValueRef rec[3],
                            LLVMValueRef xf, LLVMValueRef yf, LLVMValueRef beta[3],
                            LLVMValueRef lambda[3], LLVMValueRef *wsum_out);

/* An attribute with vertex values a[k] under weights wt[k] that sum to one, as
 * a0 + wt1*(a1 - a0) + wt2*(a2 - a0): the float weights sum to one only within
 * an ulp, so sum(wt_k*a_k) misses a constant attribute by an ulp, where this
 * form returns it exactly (the integer conversion of an interpolated 1.0 would
 * otherwise read 0). */
static LLVMValueRef
emit_bary_combine(struct vp_tr *t, LLVMValueRef *const wt, const LLVMValueRef a[3])
{
   LLVMValueRef d1 = LLVMBuildFMul(t->b, wt[1], LLVMBuildFSub(t->b, a[1], a[0], ""), "");
   LLVMValueRef d2 = LLVMBuildFMul(t->b, wt[2], LLVMBuildFSub(t->b, a[2], a[0], ""), "");
   return LLVMBuildFAdd(t->b, a[0], LLVMBuildFAdd(t->b, d1, d2, ""), "interp");
}

static void emit_gs_emit_vertex(struct vp_tr *t, nir_intrinsic_instr *in);
static void emit_gs_set_counts(struct vp_tr *t, nir_intrinsic_instr *in);
static LLVMValueRef ms_wg_u32(struct vp_tr *t, unsigned off);
static LLVMValueRef ms_local_id(struct vp_tr *t, unsigned c);
static void emit_ts_launch(struct vp_tr *t, nir_intrinsic_instr *in);
static void emit_ms_set_counts(struct vp_tr *t, nir_intrinsic_instr *in);
static void vp_emit_ms_rec_pad(struct vp_tr *t, LLVMValueRef vcount, LLVMValueRef pcount);
static LLVMValueRef ms_payload_addr(struct vp_tr *t, nir_intrinsic_instr *in, unsigned src);
static LLVMValueRef ms_index_value(struct vp_tr *t, LLVMValueRef v);

static void
emit_intrinsic(struct vp_tr *t, nir_intrinsic_instr *in)
{
   switch (in->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter:
      if (!t->is_gs) { VP_FAIL(t); break; }
      emit_gs_emit_vertex(t, in);
      break;
   /* A strip ends where the next vertex's per-primitive count restarts, which
    * the lowering keeps; nothing is written at the end itself. */
   case nir_intrinsic_end_primitive_with_counter:
      if (!t->is_gs) { VP_FAIL(t); break; }
      break;
   case nir_intrinsic_set_vertex_and_primitive_count:
      if (t->is_ms) {
         emit_ms_set_counts(t, in);
         break;
      }
      if (!t->is_gs) { VP_FAIL(t); break; }
      emit_gs_set_counts(t, in);
      break;
   case nir_intrinsic_launch_mesh_workgroups:
      if (!t->is_ts) { VP_FAIL(t); break; }
      emit_ts_launch(t, in);
      break;
   case nir_intrinsic_load_task_payload: {
      if (!t->ms_payload) { VP_FAIL(t); break; }
      LLVMValueRef addr = ms_payload_addr(t, in, 0);
      const unsigned esz = in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, addk(t, addr, c * esz), t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem(t, in->def.bit_size, p, "pld"));
      }
      break;
   }
   case nir_intrinsic_store_task_payload: {
      if (!t->is_ts || !t->ms_payload) { VP_FAIL(t); break; }
      LLVMValueRef addr = ms_payload_addr(t, in, 1);
      const unsigned mask = nir_intrinsic_write_mask(in);
      const unsigned esz = nir_src_bit_size(in->src[0]) / 8u;
      for (unsigned c = 0; c < nir_src_num_components(in->src[0]); c++) {
         if (!(mask & (1u << c)))
            continue;
         LLVMValueRef v = ssa_get(t, in->src[0].ssa->index, c);
         if (!v) { VP_FAIL(t); break; }
         LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[0]), v),
                        LLVMBuildIntToPtr(t->b, addk(t, addr, c * esz), t->ptr, ""));
      }
      break;
   }
   /* The payload is device memory every core reaches, so its atomics are
    * global ones. */
   case nir_intrinsic_task_payload_atomic:
   case nir_intrinsic_task_payload_atomic_swap: {
      if (!t->is_ts || !t->ms_payload) { VP_FAIL(t); break; }
      LLVMValueRef p = LLVMBuildIntToPtr(t->b, ms_payload_addr(t, in, 0), t->ptr, "");
      emit_atomic_at(t, in, p, 1, in->intrinsic == nir_intrinsic_task_payload_atomic_swap);
      break;
   }
   case nir_intrinsic_load_primitive_id:
      if (t->is_tcs || t->is_tes) {
         ssa_set(t, in->def.index, 0, t->ts_prim_id);
         break;
      }
      if (!t->is_gs) { VP_FAIL(t); break; }
      ssa_set(t, in->def.index, 0, t->gs_prim_in);
      break;
   case nir_intrinsic_load_invocation_id:
      if (t->is_tcs) {
         ssa_set(t, in->def.index, 0, t->ts_inv);
         break;
      }
      if (!t->is_gs) { VP_FAIL(t); break; }
      ssa_set(t, in->def.index, 0, t->gs_inv);
      break;
   case nir_intrinsic_load_patch_vertices_in:
      if (t->is_tcs) {
         ssa_set(t, in->def.index, 0, t->ts_in_verts);
      } else if (t->is_tes) {
         ssa_set(t, in->def.index, 0, t->ts_in_verts);
      } else {
         VP_FAIL(t);
      }
      break;
   /* gl_TessCoord, as the domain point's thread placed it; z is 1 - u - v on a
    * triangle and 0 otherwise, exactly, the coordinates being multiples of
    * 2^-16. */
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_tess_coord_xy: {
      if (!t->is_tes) { VP_FAIL(t); break; }
      ssa_set(t, in->def.index, 0, t->ts_coord[0]);
      ssa_set(t, in->def.index, 1, t->ts_coord[1]);
      if (in->def.num_components > 2) {
         LLVMValueRef z = LLVMConstReal(t->f32, 0.0);
         if (GFX_TESS_MODE_DOMAIN(t->tes_info->mode) == GFX_TESS_DOMAIN_TRI) {
            LLVMValueRef u = LLVMBuildBitCast(t->b, t->ts_coord[0], t->f32, "");
            LLVMValueRef v = LLVMBuildBitCast(t->b, t->ts_coord[1], t->f32, "");
            z = LLVMBuildFSub(t->b, LLVMBuildFSub(t->b, LLVMConstReal(t->f32, 1.0), u, ""),
                              v, "tcz");
         }
         ssa_set(t, in->def.index, 2, LLVMBuildBitCast(t->b, z, t->i32, ""));
      }
      break;
   }
   /* The levels the control stage wrote, unprocessed, from the patch record. */
   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner: {
      if (!t->is_tes) { VP_FAIL(t); break; }
      const unsigned at = in->intrinsic == nir_intrinsic_load_tess_level_outer
                        ? VP_TS_PATCH_OUTER : VP_TS_PATCH_INNER;
      for (unsigned c = 0; c < in->def.num_components; c++)
         ssa_set(t, in->def.index, c, emit_load_i32(t, addk(t, t->ts_patch_rec, at + 4u * c)));
      break;
   }
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_num_workgroups: {
      /* A task or mesh workgroup is one iteration of its stage kernel's grid,
       * which hands it its place in the draw's grid. */
      if (t->is_ts || t->is_ms) {
         for (unsigned c = 0; c < in->def.num_components; c++) {
            LLVMValueRef v =
               in->intrinsic == nir_intrinsic_load_workgroup_id
                  ? ms_wg_u32(t, offsetof(gfx_mesh_wg_t, wg_id) + 4u * c)
             : in->intrinsic == nir_intrinsic_load_num_workgroups
                  ? ms_wg_u32(t, offsetof(gfx_mesh_wg_t, num_wg) + 4u * c)
                  : ms_local_id(t, c);
            ssa_set(t, in->def.index, c, v);
         }
         break;
      }
      unsigned base =
         in->intrinsic == nir_intrinsic_load_workgroup_id ? VX_CSR_CTA_BLOCK_ID_X
       : in->intrinsic == nir_intrinsic_load_num_workgroups ? VX_CSR_CTA_GRID_DIM_X
                                                          : VX_CSR_CTA_THREAD_ID_X;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef id = emit_csr_read(t, base + c, "id");
         /* Packed single-invocation workgroups: a CTA's lanes along x are
          * consecutive workgroups, each its own (0,0,0) local invocation. */
         if (t->wg_pack) {
            if (in->intrinsic == nir_intrinsic_load_local_invocation_id) {
               id = LLVMConstInt(t->i32, 0, false);
            } else if (c == 0) {
               LLVMValueRef bdim = emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X, "bdim");
               id = in->intrinsic == nir_intrinsic_load_num_workgroups
                  ? LLVMBuildMul(t->b, id, bdim, "ngx")
                  : LLVMBuildAdd(t->b, LLVMBuildMul(t->b, id, bdim, ""),
                                 emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "tid"), "wgx");
            }
         }
         /* gl_WorkGroupID must include the vkCmdDispatchBase base offset
          * (arg[2]=base_x|base_y<<32, arg[3]=base_z). The hardware block id is
          * base-relative; the base rides in as a kernel dispatch parameter so
          * this works identically on SimX and RTL with no KMU change. */
         if (in->intrinsic == nir_intrinsic_load_workgroup_id && t->arg) {
            unsigned slot = (c == 2) ? VP_ARG_GRID_BASE_Z : VP_ARG_GRID_BASE_XY;
            LLVMValueRef gep = LLVMBuildGEP2(t->b, t->i64, t->arg,
               (LLVMValueRef[]){ LLVMConstInt(t->i64, slot, false) }, 1, "");
            LLVMValueRef packed = LLVMBuildLoad2(t->b, t->i64, gep, "gbase");
            if (c == 1)
               packed = LLVMBuildLShr(t->b, packed, LLVMConstInt(t->i64, 32, false), "");
            LLVMValueRef off = LLVMBuildTrunc(t->b, packed, t->i32, "");
            id = LLVMBuildAdd(t->b, id, off, "wgid");
         }
         ssa_set(t, in->def.index, c, id);
      }
      break;
   }
   /* gl_VertexIndex is firstVertex + the draw position, while the vid is the
    * 0-based position (the host folds firstVertex into the attribute bases, so
    * the fetch must not see it twice). The base is zero on an indexed draw,
    * where the vid is already the absolute index value, and on the
    * zero-base opcode, which is 0-based by definition. */
   case nir_intrinsic_load_vertex_id:
      ssa_set(t, in->def.index, 0,
              t->base_vertex ? LLVMBuildAdd(t->b, t->vid, t->base_vertex, "vidx")
                             : t->vid);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      ssa_set(t, in->def.index, 0, t->vid);
      break;
   case nir_intrinsic_load_base_vertex:
      ssa_set(t, in->def.index, 0,
              t->base_vertex ? t->base_vertex : LLVMConstInt(t->i32, 0, false));
      break;
   /* Instancing. gl_InstanceIndex lowers (nir_lower_system_values) to
    * load_instance_id + load_base_instance; the VS prologue resolves the
    * 0-based instance id and the base-instance from arg slots 3/4. On the
    * non-instanced fast path instance == 0 and first_instance == 0. */
   /* gl_FrontFacing: the wrapper resolved the primitive's winding into the
    * reserved system-value slot, because the primitive record is in scope there
    * and not here. NIR wants a 1-bit value. */
   case nir_intrinsic_load_front_face:
      ssa_set(t, in->def.index, 0,
              LLVMBuildICmp(t->b, LLVMIntNE,
                 emit_load_i32(t, LLVMBuildAdd(t->b, t->fs_in_base,
                    vp_iptr_const(t, t->fs_sysval_off), "")),
                 LLVMConstInt(t->i32, 0, false), "frontface"));
      break;
   case nir_intrinsic_load_instance_id:
      ssa_set(t, in->def.index, 0,
              t->instance ? t->instance : LLVMConstInt(t->i32, 0, false));
      break;
   /* gl_SampleMaskIn and gl_SampleID: the wrapper writes both into the
    * system-value slot, after gl_FrontFacing and gl_ViewIndex. */
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_id:
      if (!t->is_fs) {
         VP_FAIL(t);
         break;
      }
      ssa_set(t, in->def.index, 0,
              emit_load_i32(t, LLVMBuildAdd(t->b, t->fs_in_base,
                 vp_iptr_const(t, t->fs_sysval_off +
                    (in->intrinsic == nir_intrinsic_load_sample_id ? 12u : 8u)), "")));
      break;
   /* gl_SamplePosition: sample gl_SampleID's standard position in the pixel. */
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_or_center: {
      if (!t->is_fs) {
         VP_FAIL(t);
         break;
      }
      LLVMValueRef id = emit_load_i32(t, LLVMBuildAdd(t->b, t->fs_in_base,
                                      vp_iptr_const(t, t->fs_sysval_off + 12u), ""));
      static const int dx16[4] = GFX_MSAA4_SAMPLE_DX16;
      static const int dy16[4] = GFX_MSAA4_SAMPLE_DY16;
      const bool ms = t->fs_samples > 1;
      LLVMValueRef px = LLVMConstReal(t->f32, 0.5), py = LLVMConstReal(t->f32, 0.5);
      for (unsigned k = 0; ms && k < 4; k++) {
         LLVMValueRef is_k = LLVMBuildICmp(t->b, LLVMIntEQ, id,
                                           LLVMConstInt(t->i32, k, false), "");
         px = LLVMBuildSelect(t->b, is_k, LLVMConstReal(t->f32, (8 + dx16[k]) / 16.0), px, "");
         py = LLVMBuildSelect(t->b, is_k, LLVMConstReal(t->f32, (8 + dy16[k]) / 16.0), py, "");
      }
      ssa_set(t, in->def.index, 0, LLVMBuildBitCast(t->b, px, t->i32, ""));
      ssa_set(t, in->def.index, 1, LLVMBuildBitCast(t->b, py, t->i32, ""));
      break;
   }
   /* gl_ViewIndex: the vertex stage reads its arg slot; the fragment wrapper
    * copies its own into the system-value slot beside gl_FrontFacing. */
   case nir_intrinsic_load_view_index:
      if (t->is_fs) {
         ssa_set(t, in->def.index, 0,
                 emit_load_i32(t, LLVMBuildAdd(t->b, t->fs_in_base,
                    vp_iptr_const(t, t->fs_sysval_off + 4u), "")));
      } else {
         ssa_set(t, in->def.index, 0,
                 t->view_index ? t->view_index : LLVMConstInt(t->i32, 0, false));
      }
      break;
   case nir_intrinsic_load_first_vertex:
      ssa_set(t, in->def.index, 0,
              t->first_vertex ? t->first_vertex : LLVMConstInt(t->i32, 0, false));
      break;
   case nir_intrinsic_load_draw_id:
      ssa_set(t, in->def.index, 0,
              t->draw_id ? t->draw_id : LLVMConstInt(t->i32, 0, false));
      break;
   case nir_intrinsic_load_base_instance:
      ssa_set(t, in->def.index, 0,
              t->first_instance ? t->first_instance : LLVMConstInt(t->i32, 0, false));
      break;
   /* vertex-attribute fetch (lowered-IO NIR path): read each component
    * from the bound vertex buffer at attr base + component offset. */
   case nir_intrinsic_load_input: {
      emit_vs_fetch(t, nir_intrinsic_base(in), nir_intrinsic_component(in),
                    in->def.num_components, in->def.bit_size, in->def.index);
      break;
   }
   case nir_intrinsic_load_const_buf_base_addr_lvp: {
      /* Base device address of constant buffer `index` = cbuf[index]: index
       * N+1 is descriptor set N's blob, which feeds the UBO/SSBO descriptor
       * dereference. A shader with no table keeps it well-formed with 0. */
      if (!t->cbuf) {
         ssa_set(t, in->def.index, 0, LLVMConstInt(t->i64, 0, false));
         break;
      }
      LLVMValueRef idx = intr_src(t, in, 0);
      LLVMValueRef gep = LLVMBuildGEP2(t->b, t->i64, t->cbuf, &idx, 1, "");
      LLVMValueRef v   = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64, gep, "bufbase"));
      ssa_set(t, in->def.index, 0, v);
      break;
   }
   /* buffer load: base (i64) + offset; one load per component, the
    * width taken from the def's bit size (32- or 64-bit).
    *
    * load_ssbo and load_ubo differ in operand 0:
    *  - load_ubo's is a constant-buffer INDEX; the descriptor lives at
    *    arg[index] + offset and IS the value the shader wants (lavapipe
    *    lowers an acceleration-structure read to load_ubo(cbuf,0), and
    *    the descriptor slot holds the AS device address verbatim).
    *  - load_ssbo's is the device ADDRESS of the buffer's descriptor
    *    (a struct lp_descriptor / lp_jit_buffer); the buffer's data
    *    pointer is the first 8 bytes of that descriptor, so the access
    *    dereferences one level: data = *(i64*)desc + offset.
    * vp_launch builds the device descriptor buffer with these pointer
    * fields rewritten from host to Vortex device addresses. */
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo: {
      LLVMValueRef base, limit = NULL;
      bool null_only = false;
      if (in->intrinsic == nir_intrinsic_load_ubo &&
          nir_src_is_const(in->src[0])) {
         /* Constant-buffer index form: base = cbuf[index] read directly. Push
          * constants (load_ubo(0, off)) take this path (src[0] is the constant
          * 0); the compute acceleration-structure read load_ubo(1, 0) does too
          * (src[0] is the constant cbuf index). A UBO reached through a computed
          * const_buf_base+binding address (src[0] non-constant) is a descriptor
          * dereference — the else branch below. */
         if (t->cbuf) {
            LLVMValueRef idx = intr_src(t, in, 0);
            LLVMValueRef gep = LLVMBuildGEP2(t->b, t->i64, t->cbuf, &idx, 1, "");
            base = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64, gep, "ubobase"));
         } else {
            base = LLVMConstInt(t->i64, 0, false);
         }
      } else if (in->intrinsic == nir_intrinsic_load_ssbo &&
                 nir_src_is_const(in->src[0])) {
         /* Raw shader-buffer slot: a constant src[0] is a set_shader_buffers
          * binding index (not a descriptor address), so its data base is
          * arg[VP_ARG_SSBO_BASE + slot] directly — no descriptor dereference.
          * lavapipe binds the RT trace-ray command buffer this way and reads it
          * as load_ssbo(imm 0, off); vp_launch relocates it into that arg slot. */
         unsigned slot = (unsigned)nir_src_as_uint(in->src[0]);
         base = emit_raw_ssbo_base(t, slot);
      } else {
         /* Descriptor-address form: src[0] is a descriptor's device address —
          * load_ssbo, and a UBO (FS or compute) whose NIR is
          * load_ubo(load_const_buf_base_addr_lvp(set)+binding, off). The buffer's
          * data base is the descriptor's lp_jit_buffer.ptr (its first 8 bytes),
          * which vp_launch relocates host->device before upload. */
         base = emit_desc_base(t, in, intr_src(t, in, 0), false, "ssbobase");
         limit = emit_buf_limit(t, in, intr_src(t, in, 0),
                                in->intrinsic == nir_intrinsic_load_ubo ? 4u : 1u, &null_only);
      }
      LLVMValueRef off  = LLVMBuildZExt(t->b, intr_src(t, in, 1),
                                        t->i64, "");
      LLVMValueRef addr = LLVMBuildAdd(t->b, base, off, "");
      if (vp_is_atomic64_access(t, in, in->def.bit_size, in->def.num_components)) {
         addr = emit_buf_guard(t, limit ? emit_buf_in_bounds(t, limit, null_only, off, 8) : NULL,
                               addr, false);
         ssa_set(t, in->def.index, 0, emit_atomic64_access(t, addr, NULL));
         break;
      }
      unsigned     esz  = in->def.bit_size / 8u;
      /* No shader store reaches a UBO. An SSBO is left alone even when NIR
       * calls it reorderable: nir_opt_access infers that from `readonly`
       * alone, and a readonly binding may alias one that this dispatch
       * writes. A bounds-checked access is left alone too: past the end it
       * reads the entry block's zero slot, an alloca the entry block stores. */
      const bool inv = !limit && in->intrinsic == nir_intrinsic_load_ubo;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            LLVMConstInt(t->i64, c * esz, false), "");
         if (limit)
            a = emit_buf_guard(t, emit_buf_in_bounds(t, limit, null_only,
               LLVMBuildAdd(t->b, off, LLVMConstInt(t->i64, c * esz, false), ""), esz),
               a, false);
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem_ex(t, in->def.bit_size, p, "buf", inv));
      }
      break;
   }
   case nir_intrinsic_get_ssbo_size: {
      /* Runtime length of an unsized SSBO array (GLSL .length()). src[0] is the
       * buffer's descriptor device address; its lp_jit_buffer.num_elements
       * (u32 at offset 8, == byte size for an SSBO) is what the intrinsic
       * returns. The frontend divides by the array stride to get the count. */
      LLVMValueRef desc = intr_src(t, in, 0);
      LLVMValueRef sp = LLVMBuildIntToPtr(t->b,
         LLVMBuildAdd(t->b, desc, LLVMConstInt(t->i64, 8, false), ""),
         t->ptr, "");
      ssa_set(t, in->def.index, 0, LLVMBuildLoad2(t->b, t->i32, sp, "ssbosize"));
      break;
   }
   case nir_intrinsic_store_ssbo: {
      /* operand 1 is the buffer descriptor's device address; the data
       * pointer is its first 8 bytes (see load_ssbo above). A constant
       * operand 1 is a raw shader-buffer slot: its data base is
       * arg[VP_ARG_SSBO_BASE + slot] directly (see load_ssbo). */
      LLVMValueRef base, limit = NULL;
      bool null_only = false;
      if (nir_src_is_const(in->src[1])) {
         unsigned slot = (unsigned)nir_src_as_uint(in->src[1]);
         base = emit_raw_ssbo_base(t, slot);
      } else {
         base = emit_desc_base(t, in, intr_src(t, in, 1), true, "ssbobase");
         limit = emit_buf_limit(t, in, intr_src(t, in, 1), 1u, &null_only);
      }
      LLVMValueRef off  = LLVMBuildZExt(t->b, intr_src(t, in, 2),
                                        t->i64, "");
      LLVMValueRef addr = emit_store_addr(t, LLVMBuildAdd(t->b, base, off, ""));
      if (vp_is_atomic64_access(t, in, nir_src_bit_size(in->src[0]),
                                nir_src_num_components(in->src[0]))) {
         addr = emit_buf_guard(t, limit ? emit_buf_in_bounds(t, limit, null_only, off, 8) : NULL,
                               addr, true);
         emit_atomic64_access(t, addr, ssa_get(t, in->src[0].ssa->index, 0));
         break;
      }
      unsigned mask = nir_intrinsic_write_mask(in);
      unsigned nc   = nir_src_num_components(in->src[0]);
      unsigned esz  = nir_src_bit_size(in->src[0]) / 8u;
      for (unsigned c = 0; c < nc; c++) {
         if (!(mask & (1u << c))) continue;
         LLVMValueRef v = ssa_get(t, in->src[0].ssa->index, c);
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            LLVMConstInt(t->i64, c * esz, false), "");
         if (limit)
            a = emit_buf_guard(t, emit_buf_in_bounds(t, limit, null_only,
               LLVMBuildAdd(t->b, off, LLVMConstInt(t->i64, c * esz, false), ""), esz),
               a, true);
         if (v)
            LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[0]), v),
                           LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
      }
      break;
   }
   /* SSBO atomics: read-modify-write at the SSBO byte address *(desc)+off,
    * exactly as store_ssbo forms it (src[0]=descriptor addr, src[1]=byte offset,
    * src[2]=data; the _swap form has src[2]=compare, src[3]=new value). The
    * device dcache is the atomic ordering point. */
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap: {
      LLVMValueRef base = emit_desc_base(t, in, intr_src(t, in, 0), true, "ssbobase");
      LLVMValueRef off  = LLVMBuildZExt(t->b, intr_src(t, in, 1), t->i64, "");
      /* A suppressed fragment may not touch memory, and an atomic is a write
       * like any other -- steer it to the sink exactly as store_ssbo is. */
      LLVMValueRef addr = emit_store_addr(t, LLVMBuildAdd(t->b, base, off, ""));
      bool null_only;
      LLVMValueRef limit = emit_buf_limit(t, in, intr_src(t, in, 0), 1u, &null_only);
      LLVMValueRef inb = limit ? emit_buf_in_bounds(t, limit, null_only, off,
                                                    in->def.bit_size / 8u)
                               : NULL;
      LLVMValueRef p    = LLVMBuildIntToPtr(t->b, emit_buf_guard(t, inb, addr, true),
                                            t->ptr, "");
      emit_atomic_at(t, in, p, 2, in->intrinsic == nir_intrinsic_ssbo_atomic_swap);
      /* Past the end an atomic returns zero, not what the sink held. */
      LLVMValueRef r = inb ? ssa_get(t, in->def.index, 0) : NULL;
      if (r)
         ssa_set(t, in->def.index, 0,
                 LLVMBuildSelect(t->b, inb, r, LLVMConstNull(LLVMTypeOf(r)), "atomres"));
      break;
   }
   /* Raw global-address atomics: src[0] is the device address; data follows
    * at src[1] (swap: src[1]=compare, src[2]=new). */
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap: {
      LLVMValueRef p = LLVMBuildIntToPtr(t->b,
         emit_store_addr(t, emit_bda_xlate(t, intr_src(t, in, 0), true)), t->ptr, "");
      emit_atomic_at(t, in, p, 1,
                     in->intrinsic == nir_intrinsic_global_atomic_swap);
      break;
   }
   /* Shared-memory atomics: addr = CTA local-mem base + nir_base + src[0];
    * data follows at src[1] (swap: src[1]=compare, src[2]=new). */
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap: {
      if (!t->lmem_base) { VP_FAIL(t); break; }
      LLVMValueRef addr = LLVMBuildAdd(t->b,
         LLVMBuildAdd(t->b, t->lmem_base,
            vp_iptr_const(t, nir_intrinsic_base(in)), ""),
         vp_to_iptr(t, intr_src(t, in, 0)), "shatomaddr");
      LLVMValueRef p = LLVMBuildIntToPtr(t->b, emit_store_addr(t, addr),
                                         t->ptr, "");
      emit_atomic_at(t, in, p, 1,
                     in->intrinsic == nir_intrinsic_shared_atomic_swap);
      break;
   }
   /* Push constants: lavapipe usually lowers these to load_ubo(0, off), but
    * a load_push_constant survives on some paths. Read table[0] (the push-
    * constant constant-buffer base) + off directly, mirroring load_ubo(0). */
   case nir_intrinsic_load_push_constant: {
      LLVMValueRef base;
      if (t->cbuf) {
         LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
         LLVMValueRef gep  = LLVMBuildGEP2(t->b, t->i64, t->cbuf, &zero, 1, "");
         base = vp_launch_invariant_load(t, LLVMBuildLoad2(t->b, t->i64, gep, "pushbase"));
      } else {
         base = LLVMConstInt(t->i64, 0, false);
      }
      LLVMValueRef off  = LLVMBuildZExt(t->b, intr_src(t, in, 0), t->i64, "");
      LLVMValueRef addr = LLVMBuildAdd(t->b, base, off, "");
      unsigned     esz  = in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            LLVMConstInt(t->i64, c * esz, false), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem_ex(t, in->def.bit_size, p, "push", true));
      }
      break;
   }
   /* raw global memory: the operand is a buffer device address, translated
    * onto the device copy when the stage carries a table. */
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      LLVMValueRef addr = emit_bda_xlate(t, intr_src(t, in, 0), false);
      if (vp_is_atomic64_access(t, in, in->def.bit_size, in->def.num_components)) {
         ssa_set(t, in->def.index, 0, emit_atomic64_access(t, addr, NULL));
         break;
      }
      unsigned     esz  = in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            LLVMConstInt(LLVMTypeOf(addr), c * esz, false), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem(t, in->def.bit_size, p, "gld"));
      }
      break;
   }
   case nir_intrinsic_store_global: {
      LLVMValueRef addr = emit_store_addr(t, emit_bda_xlate(t, intr_src(t, in, 1), true));
      if (vp_is_atomic64_access(t, in, nir_src_bit_size(in->src[0]),
                                nir_src_num_components(in->src[0]))) {
         emit_atomic64_access(t, addr, ssa_get(t, in->src[0].ssa->index, 0));
         break;
      }
      unsigned mask = nir_intrinsic_write_mask(in);
      unsigned nc   = nir_src_num_components(in->src[0]);
      unsigned esz  = nir_src_bit_size(in->src[0]) / 8u;
      for (unsigned c = 0; c < nc; c++) {
         if (!(mask & (1u << c))) continue;
         LLVMValueRef v = ssa_get(t, in->src[0].ssa->index, c);
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            LLVMConstInt(LLVMTypeOf(addr), c * esz, false), "");
         if (v)
            LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[0]), v),
                           LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
      }
      break;
   }
   /* shared memory: addr = CTA local-mem base + nir_base + dynamic off. */
   case nir_intrinsic_load_shared: {
      if (!t->lmem_base) { VP_FAIL(t); break; }
      LLVMValueRef addr = LLVMBuildAdd(t->b,
         LLVMBuildAdd(t->b, t->lmem_base,
            vp_iptr_const(t, nir_intrinsic_base(in)), ""),
         vp_to_iptr(t, intr_src(t, in, 0)), "shaddr");
      if (vp_is_atomic64_access(t, in, in->def.bit_size, in->def.num_components)) {
         ssa_set(t, in->def.index, 0,
                 emit_atomic64_access(t, LLVMBuildZExt(t->b, addr, t->i64, ""), NULL));
         break;
      }
      unsigned    esz = in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            vp_iptr_const(t, c * esz), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem(t, in->def.bit_size, p, "sld"));
      }
      break;
   }
   case nir_intrinsic_store_shared: {
      if (!t->lmem_base) { VP_FAIL(t); break; }
      LLVMValueRef addr = LLVMBuildAdd(t->b,
         LLVMBuildAdd(t->b, t->lmem_base,
            vp_iptr_const(t, nir_intrinsic_base(in)), ""),
         vp_to_iptr(t, intr_src(t, in, 1)), "shaddr");
      if (vp_is_atomic64_access(t, in, nir_src_bit_size(in->src[0]),
                                nir_src_num_components(in->src[0]))) {
         emit_atomic64_access(t, LLVMBuildZExt(t->b, addr, t->i64, ""),
                              ssa_get(t, in->src[0].ssa->index, 0));
         break;
      }
      unsigned mask = nir_intrinsic_write_mask(in);
      unsigned nc   = nir_src_num_components(in->src[0]);
      unsigned esz  = nir_src_bit_size(in->src[0]) / 8u;
      for (unsigned c = 0; c < nc; c++) {
         if (!(mask & (1u << c))) continue;
         LLVMValueRef v = ssa_get(t, in->src[0].ssa->index, c);
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            vp_iptr_const(t, c * esz), "");
         if (v)
            LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[0]), v),
                           LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
      }
      break;
   }
   /* Per-thread scratch: addr = scratch base + dynamic offset. */
   case nir_intrinsic_load_scratch: {
      LLVMValueRef addr = LLVMBuildAdd(t->b, emit_scratch_base(t),
         vp_to_iptr(t, intr_src(t, in, 0)), "scaddr");
      unsigned    esz = in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr, vp_iptr_const(t, c * esz), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem(t, in->def.bit_size, p, "scld"));
      }
      break;
   }
   case nir_intrinsic_store_scratch: {
      LLVMValueRef addr = LLVMBuildAdd(t->b, emit_scratch_base(t),
         vp_to_iptr(t, intr_src(t, in, 1)), "scaddr");
      unsigned mask = nir_intrinsic_write_mask(in);
      unsigned nc   = nir_src_num_components(in->src[0]);
      unsigned esz  = nir_src_bit_size(in->src[0]) / 8u;
      for (unsigned c = 0; c < nc; c++) {
         if (!(mask & (1u << c))) continue;
         LLVMValueRef v = ssa_get(t, in->src[0].ssa->index, c);
         LLVMValueRef a = LLVMBuildAdd(t->b, addr, vp_iptr_const(t, c * esz), "");
         if (v)
            LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[0]), v),
                           LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
      }
      break;
   }
   /* A Vortex warp is a subgroup: the warp ballot reduces each lane's
    * predicate to a lane bitmask. The NIR predicate is a bool; widen to the
    * i32 the instruction consumes. */
   case nir_intrinsic_ballot: {
      LLVMValueRef pred = intr_src(t, in, 0);
      if (LLVMTypeOf(pred) == LLVMInt1TypeInContext(t->ctx))
         pred = LLVMBuildZExt(t->b, pred, t->i32, "");
      ssa_set(t, in->def.index, 0, emit_ballot(t, pred));
      break;
   }
   /* subgroup == warp, and a CTA fills its warps in linear invocation order,
    * so the subgroup index is the linear index over the warp width. The
    * physical warp id is not: a CTA need not start on warp 0. */
   case nir_intrinsic_load_subgroup_id:
      ssa_set(t, in->def.index, 0,
              LLVMBuildUDiv(t->b, emit_local_invocation_index(t),
                            emit_csr_read(t, VX_CSR_NUM_THREADS, "nt"),
                            "subgroup_id"));
      break;
   /* subgroups per workgroup = the CTA's warp count */
   case nir_intrinsic_load_num_subgroups:
      ssa_set(t, in->def.index, 0,
              emit_csr_read(t, VX_CSR_CTA_SIZE, "num_subgroups"));
      break;
   /* lane index within the subgroup (warp) = Vortex thread id. */
   case nir_intrinsic_load_subgroup_invocation:
      ssa_set(t, in->def.index, 0,
              emit_csr_read(t, VX_CSR_THREAD_ID, "subgroup_inv"));
      break;
   /* read_invocation: broadcast src[0] from the lane src[1] to all lanes. */
   case nir_intrinsic_read_invocation:
      ssa_set(t, in->def.index, 0,
              emit_shfl_idx(t, intr_src(t, in, 0), intr_src(t, in, 1)));
      break;
   /* read_first_invocation: broadcast from the lowest active lane (lowest set
    * bit of the active-lane ballot). */
   case nir_intrinsic_read_first_invocation: {
      LLVMValueRef low = emit_int_intrin(t, "cttz",
         emit_ballot(t, LLVMConstInt(t->i32, 1, false)));
      ssa_set(t, in->def.index, 0, emit_shfl_idx(t, intr_src(t, in, 0), low));
      break;
   }
   /* elect: exactly the lowest active lane returns true. The active-lane
    * ballot's lowest set bit is that lane; compare against this lane's id. */
   case nir_intrinsic_elect: {
      LLVMValueRef mask = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
      LLVMValueRef low  = emit_int_intrin(t, "cttz", mask);
      LLVMValueRef lane = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
      ssa_set(t, in->def.index, 0,
              LLVMBuildICmp(t->b, LLVMIntEQ, lane, low, "elect"));
      break;
   }
   /* shuffle: each lane reads src[0] from the lane numbered src[1]. shfl_idx
    * takes a dynamic source lane and preserves the value type, so this is a
    * direct gather. */
   case nir_intrinsic_shuffle:
      ssa_set(t, in->def.index, 0,
              emit_shfl_idx(t, intr_src(t, in, 0), intr_src(t, in, 1)));
      break;
   /* vote_all / vote_any: reduce a per-lane predicate over the ACTIVE lanes.
    * active = ballot(1); votes = ballot(pred). all = (votes & active)==active;
    * any = (votes & active)!=0. Restricting to the active mask is what makes the
    * result correct under divergence. */
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any: {
      LLVMValueRef pred = intr_src(t, in, 0);
      if (LLVMTypeOf(pred) == LLVMInt1TypeInContext(t->ctx))
         pred = LLVMBuildZExt(t->b, pred, t->i32, "");
      LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
      LLVMValueRef votes  = LLVMBuildAnd(t->b, emit_ballot(t, pred), active, "");
      LLVMValueRef r = in->intrinsic == nir_intrinsic_vote_all
         ? LLVMBuildICmp(t->b, LLVMIntEQ, votes, active, "vote_all")
         : LLVMBuildICmp(t->b, LLVMIntNE, votes,
                         LLVMConstInt(t->i32, 0, false), "vote_any");
      ssa_set(t, in->def.index, 0, r);
      break;
   }
   /* vote_ieq / vote_feq: true iff src[0] is equal across all active lanes.
    * Broadcast the lowest active lane's value, compare per-lane, then vote_all
    * that comparison. feq uses ordered float equality (NaN => not-all-equal,
    * which is the defined result). */
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq: {
      LLVMValueRef val    = intr_src(t, in, 0);
      LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
      LLVMValueRef low    = emit_int_intrin(t, "cttz", active);
      LLVMValueRef first  = emit_shfl_idx(t, val, low);
      LLVMValueRef eq;
      if (in->intrinsic == nir_intrinsic_vote_feq) {
         unsigned bs = in->src[0].ssa->bit_size;
         eq = LLVMBuildFCmp(t->b, LLVMRealOEQ,
                            as_float(t, val, bs), as_float(t, first, bs), "");
      } else {
         eq = LLVMBuildICmp(t->b, LLVMIntEQ, val, first, "");
      }
      LLVMValueRef votes = LLVMBuildAnd(t->b,
         emit_ballot(t, LLVMBuildZExt(t->b, eq, t->i32, "")), active, "");
      ssa_set(t, in->def.index, 0,
              LLVMBuildICmp(t->b, LLVMIntEQ, votes, active, "vote_eq"));
      break;
   }
   /* Subgroup scans/reduction over the warp. All three share the inclusive
    * Hillis-Steele scan (emit_subgroup_incl_scan):
    *   inclusive[i] = combine(lanes 0..i)
    *   exclusive[i] = combine(lanes 0..i-1); lane 0 = identity  (= incl shifted up 1)
    *   reduce       = combine(all active lanes) = inclusive of the highest active lane
    * Any lane width: the shuffles move a 64-bit value as two halves and a
    * narrower one widened (emit_shfl_typed), and the combine runs at its width.
    *
    * A reduce may additionally carry a cluster size: it then folds over each
    * group of that many consecutive lanes independently rather than over the
    * whole warp. Only reduce carries one — the scans never do — and a cluster
    * spanning the entire subgroup has already been normalised to 0 upstream. */
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_reduce: {
      const unsigned bits = in->def.bit_size;
      unsigned cluster = in->intrinsic == nir_intrinsic_reduce
         ? nir_intrinsic_cluster_size(in) : 0u;
      /* The cluster arithmetic below builds a power-of-two lane mask that must
       * fit the 32-bit ballot, both of which Vulkan guarantees for a cluster no
       * wider than the subgroup. Refuse anything else rather than fold over the
       * wrong lanes. */
      if ((cluster & (cluster - 1u)) || cluster > 32u) {
         mesa_logw("vortexpipe: unsupported subgroup reduce cluster size %u",
                   cluster);
         VP_FAIL(t);
         break;
      }
      if (cluster == 1u) {
         /* Each lane is its own cluster: the reduction is the lane's own value. */
         ssa_set(t, in->def.index, 0, intr_src(t, in, 0));
         break;
      }
      nir_op rop  = nir_intrinsic_reduction_op(in);
      LLVMValueRef incl = emit_subgroup_incl_scan(t, rop, intr_src(t, in, 0), bits,
                                                  cluster);
      if (!t->ok)
         break;
      LLVMValueRef r;
      if (in->intrinsic == nir_intrinsic_inclusive_scan) {
         r = incl;
      } else if (in->intrinsic == nir_intrinsic_exclusive_scan) {
         /* exclusive[i] = the inclusive value of the nearest lower active lane;
          * the first active lane gets the op identity. */
         LLVMValueRef lane   = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
         LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
         LLVMValueRef prev   = emit_prev_active_lane(t, lane, active);
         LLVMValueRef ident  = emit_scan_identity(t, rop, bits, LLVMTypeOf(incl));
         if (!t->ok)
            break;
         LLVMValueRef has = LLVMBuildICmp(t->b, LLVMIntSGE, prev,
                                          LLVMConstInt(t->i32, 0, false), "");
         LLVMValueRef cand = emit_shfl_idx(t, incl,
                                           LLVMBuildSelect(t->b, has, prev, lane, ""));
         r = LLVMBuildSelect(t->b, has, cand, ident, "excl");
      } else { /* reduce: broadcast the highest active lane's inclusive value */
         LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
         if (cluster) {
            /* Confine the search to this lane's cluster, or the broadcast would
             * pull in the inclusive value of a lane the cluster does not
             * contain -- which is the whole-warp answer, not the cluster's. */
            LLVMValueRef lane = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
            LLVMValueRef base = LLVMBuildAnd(t->b, lane,
               LLVMConstInt(t->i32, ~(cluster - 1u), false), "cbase");
            LLVMValueRef cmask = LLVMBuildShl(t->b,
               LLVMConstInt(t->i32, cluster < 32u ? (1u << cluster) - 1u : ~0u, false),
               base, "cmask");
            active = LLVMBuildAnd(t->b, active, cmask, "cactive");
         }
         LLVMValueRef hi = LLVMBuildSub(t->b, LLVMConstInt(t->i32, 31, false),
                                        emit_int_intrin(t, "ctlz", active), "hi_lane");
         r = emit_shfl_idx(t, incl, hi);
      }
      ssa_set(t, in->def.index, 0, r);
      break;
   }
   case nir_intrinsic_load_local_invocation_index:
      if (t->ms_quads) {
         /* x + y*bx + z*bx*by of the quad-ordered IDs. */
         const unsigned bx = MAX2(t->ms_info->block[0], 1u);
         const unsigned by = MAX2(t->ms_info->block[1], 1u);
         LLVMValueRef v = LLVMBuildAdd(t->b, ms_local_id(t, 0),
            LLVMBuildMul(t->b, ms_local_id(t, 1), LLVMConstInt(t->i32, bx, false), ""), "");
         v = LLVMBuildAdd(t->b, v,
            LLVMBuildMul(t->b, ms_local_id(t, 2), LLVMConstInt(t->i32, bx * by, false), ""), "qlii");
         ssa_set(t, in->def.index, 0, v);
         break;
      }
      ssa_set(t, in->def.index, 0, t->wg_pack ? LLVMConstInt(t->i32, 0, false)
                                              : emit_local_invocation_index(t));
      break;
   case nir_intrinsic_barrier:
      emit_barrier(t, in);
      break;
   /* deref load/store: the deref operand is an iptr byte address; each
    * component is a separate scalar load/store, width from bit size. */
   case nir_intrinsic_load_deref: {
      nir_deref_instr *vd = nir_src_as_deref(in->src[0]);
      if (t->is_vs && nir_deref_mode_is(vd, nir_var_shader_in)) {
         unsigned vloc, vcomp;
         if (!vp_vs_input_deref_loc(vd, &vloc, &vcomp)) {
            VP_FAIL(t);
            break;
         }
         emit_vs_fetch(t, vloc, vcomp, in->def.num_components, in->def.bit_size,
                       in->def.index);
         break;
      }
      LLVMValueRef addr = intr_src(t, in, 0);
      if (!addr) { VP_FAIL(t); break; }
      if (vp_is_atomic64_access(t, in, in->def.bit_size, in->def.num_components)) {
         ssa_set(t, in->def.index, 0, emit_atomic64_access(t, addr, NULL));
         break;
      }
      /* A bool component takes a word (glsl_bytes). */
      unsigned    esz = in->def.bit_size == 1 ? 4u : in->def.bit_size / 8u;
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            vp_iptr_const(t, c * esz), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         ssa_set(t, in->def.index, c, vp_load_mem(t, in->def.bit_size, p, "ld"));
      }
      break;
   }
   /* interpolateAtOffset/AtSample/AtCentroid: the input evaluated where asked,
    * from the planes and VS records the wrapper left in the input record, the
    * same arithmetic the wrapper uses at the centre. The deref's address in the
    * record maps one-to-one onto the VS record, both being slotted in 16 bytes. */
   case nir_intrinsic_interp_deref_at_offset:
   case nir_intrinsic_interp_deref_at_sample:
   case nir_intrinsic_interp_deref_at_centroid: {
      nir_deref_instr *vd = nir_src_as_deref(in->src[0]);
      nir_variable *ivar = vd ? nir_deref_instr_get_variable(vd) : NULL;
      int vi = -1;
      for (unsigned i = 0; ivar && i < t->nvars; i++) {
         if (t->vars[i].var == ivar)
            vi = (int)i;
      }
      LLVMValueRef addr = intr_src(t, in, 0);
      if (!t->is_fs || t->fs_interp_off < 0 || vi < 0 || !addr || t->vars[vi].src_off < 0 ||
          t->vars[vi].clip_elem >= 0 || ivar->data.interpolation == INTERP_MODE_FLAT) {
         VP_FAIL(t);
         break;
      }
      LLVMValueRef r = LLVMBuildAdd(t->b, t->fs_in_base,
                                    vp_iptr_const(t, (unsigned)t->fs_interp_off), "");
      LLVMValueRef vary = LLVMBuildLoad2(t->b, t->iptr,
         LLVMBuildIntToPtr(t->b, addk(t, r, VP_INTERP_REC_VARY), t->ptr, ""), "ivary");
      LLVMValueRef rec[3];
      for (unsigned k = 0; k < 3; k++)
         rec[k] = LLVMBuildLoad2(t->b, t->iptr,
            LLVMBuildIntToPtr(t->b, addk(t, r, VP_INTERP_REC_VREC + 8u * k), t->ptr, ""), "irec");
      LLVMValueRef ox = LLVMConstReal(t->f32, 0.0), oy = LLVMConstReal(t->f32, 0.0);
      LLVMValueRef sysv = LLVMBuildAdd(t->b, t->fs_in_base, vp_iptr_const(t, t->fs_sysval_off), "");
      const bool rate = t->fs_samples > 1 && (t->fs_ms_flags & VP_FS_MS_SAMPLE_RATE);
      if (in->intrinsic == nir_intrinsic_interp_deref_at_offset) {
         ox = LLVMBuildBitCast(t->b, ssa_get(t, in->src[1].ssa->index, 0), t->f32, "");
         oy = LLVMBuildBitCast(t->b, ssa_get(t, in->src[1].ssa->index, 1), t->f32, "");
      } else if (t->fs_samples > 1 && (in->intrinsic == nir_intrinsic_interp_deref_at_sample || rate)) {
         /* At a sample, or at the centroid of a sample-rate invocation, which
          * covers its own sample alone. */
         LLVMValueRef id = in->intrinsic == nir_intrinsic_interp_deref_at_sample
            ? ssa_get(t, in->src[1].ssa->index, 0) : emit_load_i32(t, addk(t, sysv, 12));
         emit_sample_offset(t, id, &ox, &oy);
      } else if (t->fs_samples > 1) {
         /* The coverage a centroid-qualified input is placed by, so the two
          * agree. */
         LLVMValueRef smask = emit_load_i32(t, addk(t, r, VP_INTERP_REC_SMASK));
         LLVMValueRef first = vp_int_cast(t, emit_int_intrin(t, "cttz", smask), t->i32);
         LLVMValueRef sx, sy;
         emit_sample_offset(t, first, &sx, &sy);
         LLVMValueRef full = LLVMBuildICmp(t->b, LLVMIntEQ, smask,
            LLVMConstInt(t->i32, (1u << t->fs_samples) - 1u, false), "full");
         ox = LLVMBuildSelect(t->b, full, ox, sx, "");
         oy = LLVMBuildSelect(t->b, full, oy, sy, "");
      }
      LLVMValueRef xf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b,
         emit_load_i32(t, addk(t, r, VP_INTERP_REC_PX)), t->f32, ""), ox, "");
      LLVMValueRef yf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b,
         emit_load_i32(t, addk(t, r, VP_INTERP_REC_PY)), t->f32, ""), oy, "");
      const bool noperspective = ivar->data.interpolation == INTERP_MODE_NOPERSPECTIVE;
      LLVMValueRef beta[3], lambda[3];
      emit_fs_bary_at(t, vary, rec, xf, yf, beta, noperspective ? lambda : NULL, NULL);
      LLVMValueRef *wt = noperspective ? lambda : beta;
      /* The VS-record offset of the component the deref names. */
      LLVMValueRef src = LLVMBuildAdd(t->b,
         LLVMBuildSub(t->b, addr, LLVMBuildAdd(t->b, t->fs_in_base,
                         vp_iptr_const(t, (unsigned)t->vars[vi].out_off), ""), ""),
         vp_iptr_const(t, (unsigned)t->vars[vi].src_off), "isrc");
      for (unsigned c = 0; c < in->def.num_components; c++) {
         LLVMValueRef a[3];
         for (unsigned k = 0; k < 3; k++)
            a[k] = emit_load_f32(t, LLVMBuildAdd(t->b, LLVMBuildAdd(t->b, rec[k], src, ""),
                                                 vp_iptr_const(t, c * 4u), ""));
         ssa_set(t, in->def.index, c,
                 LLVMBuildBitCast(t->b, emit_bary_combine(t, wt, a), t->i32, ""));
      }
      break;
   }
   case nir_intrinsic_store_deref: {
      LLVMValueRef addr = intr_src(t, in, 0);
      if (!addr) { VP_FAIL(t); break; }
      if (vp_is_atomic64_access(t, in, nir_src_bit_size(in->src[1]),
                                nir_src_num_components(in->src[1]))) {
         emit_atomic64_access(t, addr, ssa_get(t, in->src[1].ssa->index, 0));
         break;
      }
      unsigned mask = nir_intrinsic_write_mask(in);
      unsigned nc   = nir_src_num_components(in->src[1]);
      /* A bool component takes a word (glsl_bytes). */
      unsigned esz  = nir_src_bit_size(in->src[1]) == 1 ? 4u : nir_src_bit_size(in->src[1]) / 8u;
      /* A mesh primitive's vertex indices and cull flag are list-entry words. */
      const nir_variable *ov = t->is_ms ? nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]))
                                        : NULL;
      const bool ms_indices = ov && ov->data.mode == nir_var_shader_out &&
                              vp_ms_out_class(ov) == VP_MS_INDICES;
      const bool ms_cull = ov && ov->data.mode == nir_var_shader_out &&
                           vp_ms_out_class(ov) == VP_MS_CULL;
      for (unsigned c = 0; c < nc; c++) {
         if (!(mask & (1u << c)))
            continue;
         LLVMValueRef v = ssa_get(t, in->src[1].ssa->index, c);
         if (!v) { VP_FAIL(t); break; }
         LLVMValueRef a = LLVMBuildAdd(t->b, addr,
            vp_iptr_const(t, c * esz), "");
         LLVMValueRef p = LLVMBuildIntToPtr(t->b, a, t->ptr, "");
         if (ms_indices) {
            LLVMBuildStore(t->b, ms_index_value(t, vp_int_cast(t, v, t->i32)), p);
            continue;
         }
         if (ms_cull) {
            LLVMBuildStore(t->b, LLVMBuildZExt(t->b, LLVMBuildICmp(t->b, LLVMIntNE, v,
                                  LLVMConstNull(LLVMTypeOf(v)), ""), t->i32, "mscull"), p);
            continue;
         }
         LLVMBuildStore(t->b, vp_store_mem_val(t, nir_src_bit_size(in->src[1]), v), p);
      }
      break;
   }
   case nir_intrinsic_vortex_rt_get: {
      unsigned slot = nir_intrinsic_base(in);
      LLVMValueRef status = ssa_get(t, in->src[0].ssa->index, 0);
      ssa_set(t, in->def.index, 0, emit_vx_rt_get(t, slot, status));
      break;
   }
   case nir_intrinsic_vortex_rt_wtrace: {
      /* src = { scene, flags|cull, origin(3), dir(3), tmin, tmax } */
      LLVMValueRef scene = ssa_get(t, in->src[0].ssa->index, 0);
      LLVMValueRef fc    = ssa_get(t, in->src[1].ssa->index, 0);
      LLVMValueRef ray[8] = {
         ssa_get(t, in->src[2].ssa->index, 0),   /* origin.x */
         ssa_get(t, in->src[2].ssa->index, 1),   /* origin.y */
         ssa_get(t, in->src[2].ssa->index, 2),   /* origin.z */
         ssa_get(t, in->src[3].ssa->index, 0),   /* dir.x    */
         ssa_get(t, in->src[3].ssa->index, 1),   /* dir.y    */
         ssa_get(t, in->src[3].ssa->index, 2),   /* dir.z    */
         ssa_get(t, in->src[4].ssa->index, 0),   /* tmin     */
         ssa_get(t, in->src[5].ssa->index, 0),   /* tmax     */
      };
      /* A config that may differ between lanes takes the per-lane form; the
       * warp-uniform one would trace every lane with one lane's. */
      bool per_lane = nir_src_is_divergent(&in->src[0]) || nir_src_is_divergent(&in->src[1]);
      ssa_set(t, in->def.index, 0, per_lane ? emit_vx_rt_wtrace_pl(t, scene, fc, ray)
                                            : emit_vx_rt_wtrace(t, scene, fc, ray));
      break;
   }
   case nir_intrinsic_vortex_rt_wait: {
      LLVMValueRef h = ssa_get(t, in->src[0].ssa->index, 0);
      ssa_set(t, in->def.index, 0, emit_vx_rt_wait(t, h));
      break;
   }
   case nir_intrinsic_vortex_rt_cb_ret:
      emit_vx_rt_cb_ret(t, ssa_get(t, in->src[0].ssa->index, 0));
      break;

   case nir_intrinsic_vortex_rt_continue:
      emit_vx_rt_continue(t, ssa_get(t, in->src[0].ssa->index, 0),
                             ssa_get(t, in->src[1].ssa->index, 0),
                             ssa_get(t, in->src[2].ssa->index, 0));
      break;

   /* Screen-space derivatives: the difference against this lane's quad neighbour
    * (dir 1 = horizontal, 2 = vertical). One lane is one pixel and a quad is four
    * adjacent lanes, so this is a single SHFL -- fine and coarse are the same
    * permute on Vortex. */
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
      for (unsigned c = 0; c < in->def.num_components; c++)
         ssa_set(t, in->def.index, c,
                 emit_quad_deriv(t, ssa_get(t, in->src[0].ssa->index, c), 1));
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      for (unsigned c = 0; c < in->def.num_components; c++)
         ssa_set(t, in->def.index, c,
                 emit_quad_deriv(t, ssa_get(t, in->src[0].ssa->index, c), 2));
      break;

   /* helperInvocation: a lane entered without coverage; after a demote,
    * is_helper_invocation also counts the lanes it demoted. */
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation: {
      LLVMValueRef live = !t->is_fs ? NULL
         : (in->intrinsic == nir_intrinsic_load_helper_invocation) ? t->fs_live0
         : t->fs_live ? LLVMBuildLoad2(t->b, t->i32, t->fs_live, "live.v") : NULL;
      if (!live) {
         ssa_set(t, in->def.index, 0, LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 0, false));
         break;
      }
      ssa_set(t, in->def.index, 0, LLVMBuildICmp(t->b, LLVMIntEQ, live,
                                                 LLVMConstInt(t->i32, 0, false), "helper"));
      break;
   }
   /* discard / demote: clear this lane's live flag. The lane keeps executing --
    * a covered neighbour in its quad may still shuffle a value out of it for a
    * derivative -- and the wrapper ANDs the flag into coverage, so the export is
    * what gets withheld, not the shader. */
   case nir_intrinsic_demote:
   case nir_intrinsic_terminate:
      LLVMBuildStore(t->b, LLVMConstInt(t->i32, 0, false), t->fs_live);
      break;
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if: {
      LLVMValueRef cond = ssa_get(t, in->src[0].ssa->index, 0);
      if (LLVMTypeOf(cond) != LLVMInt1TypeInContext(t->ctx))
         cond = LLVMBuildICmp(t->b, LLVMIntNE, cond,
                              LLVMConstInt(LLVMTypeOf(cond), 0, false), "");
      LLVMValueRef cur = LLVMBuildLoad2(t->b, t->i32, t->fs_live, "live.v");
      LLVMBuildStore(t->b,
         LLVMBuildSelect(t->b, cond, LLVMConstInt(t->i32, 0, false), cur, "live"),
         t->fs_live);
      break;
   }
   /* A storage view has one level; its sample count rides in the descriptor,
    * where a single-sample image may hold 0. */
   case nir_intrinsic_image_levels:
   case nir_intrinsic_bindless_image_levels:
      ssa_set(t, in->def.index, 0, LLVMConstInt(t->i32, 1, false));
      break;
   case nir_intrinsic_image_samples:
   case nir_intrinsic_bindless_image_samples: {
      LLVMValueRef desc = intr_src(t, in, 0);
      LLVMValueRef a = LLVMBuildAdd(t->b, desc, LLVMConstInt(LLVMTypeOf(desc),
                                    offsetof(struct lp_jit_image, num_samples), false), "");
      LLVMValueRef ns = LLVMBuildZExt(t->b,
         LLVMBuildLoad2(t->b, LLVMInt8TypeInContext(t->ctx),
                        LLVMBuildIntToPtr(t->b, a, t->ptr, ""), "img_samples"),
         t->i32, "");
      LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
      LLVMValueRef n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, ns, one, ""),
                                       ns, one, "");
      /* A null descriptor, its base cleared, has no samples. */
      if (nir_intrinsic_access(in) & ACCESS_MAY_BE_NULL) {
         LLVMValueRef base = LLVMBuildLoad2(t->b, t->i64,
            LLVMBuildIntToPtr(t->b, desc, t->ptr, ""), "imgbase");
         n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, base,
                                                 LLVMConstInt(t->i64, 0, false), ""),
                             LLVMConstInt(t->i32, 0, false), n, "samples");
      }
      ssa_set(t, in->def.index, 0, n);
      break;
   }
   /* imageSize: the extent lavapipe recorded in the descriptor's lp_jit_image --
    * elements for a texel buffer, then width/height, with the layer count of an
    * array image (depth) as its last component; a cube array counts cubes. */
   case nir_intrinsic_image_size:
   case nir_intrinsic_bindless_image_size: {
      LLVMValueRef desc = intr_src(t, in, 0);
      LLVMValueRef w = img_desc_u32(t, desc, offsetof(struct lp_jit_image, width));
      LLVMValueRef hd = img_desc_u32(t, desc, offsetof(struct lp_jit_image, height));
      LLVMValueRef h = LLVMBuildAnd(t->b, hd, LLVMConstInt(t->i32, 0xffff, false), "imgh");
      LLVMValueRef d = LLVMBuildLShr(t->b, hd, LLVMConstInt(t->i32, 16, false), "imgd");
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
      const bool array = nir_intrinsic_image_array(in);
      if (dim == GLSL_SAMPLER_DIM_CUBE && array)
         d = LLVMBuildUDiv(t->b, d, LLVMConstInt(t->i32, 6, false), "cubes");
      LLVMValueRef comps[3];
      unsigned n = 0;
      comps[n++] = w;
      if (dim == GLSL_SAMPLER_DIM_1D) {
         if (array)
            comps[n++] = d;
      } else if (dim != GLSL_SAMPLER_DIM_BUF) {
         comps[n++] = h;
         if (array || dim == GLSL_SAMPLER_DIM_3D)
            comps[n++] = d;
      }
      for (unsigned c = 0; c < in->def.num_components; c++)
         ssa_set(t, in->def.index, c, c < n ? comps[c] : LLVMConstInt(t->i32, 1, false));
      break;
   }
   /* Storage-image load/store. The image is a bindless descriptor whose device
    * address is src[0]; the texel is at base + emit_image_texel_off (row, layer
    * or slice, and sample). A format outside the table fails loud rather than
    * writing wrong pixels. A sparse load also returns the texel's residency code
    * as its last component. */
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store: {
      bool store = (in->intrinsic == nir_intrinsic_image_store ||
                    in->intrinsic == nir_intrinsic_bindless_image_store);
      const bool sparse = img_is_sparse_load(in);
      enum pipe_format fmt = nir_intrinsic_format(in);
      if (fmt == PIPE_FORMAT_NONE) {
         if (store)
            emit_image_store_typeless(t, in);
         else
            emit_image_load_typeless(t, in);
         break;
      }
      emit_image_access(t, in, store, sparse, fmt);
      break;
   }
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap: {
      /* Storage-image atomics. Vulkan permits them only on 32-bit single-channel
       * formats (R32_UINT/SINT, R32_FLOAT), so the pixel is one 4-byte word at
       * the same address as image load/store. The RMW reuses the
       * device A-extension path: src[0]=image descriptor, src[1]=coordinate,
       * src[2]=sample, src[3]=data (swap: src[3]=compare, src[4]=new). */
      bool is_swap = (in->intrinsic == nir_intrinsic_image_atomic_swap ||
                      in->intrinsic == nir_intrinsic_bindless_image_atomic_swap);
      LLVMValueRef desc = intr_src(t, in, 0);
      LLVMValueRef base = emit_desc_base(t, in, desc, true, "imgbase");
      LLVMValueRef skip = emit_image_skip(t, in, desc, emit_image_null(t, in, base));
      LLVMValueRef addr = emit_store_addr(t, emit_image_skip_addr(t, skip,
         LLVMBuildAdd(t->b, base, emit_image_texel_off(t, in, desc, 4, NULL, NULL, skip), ""),
         true));
      LLVMValueRef p = LLVMBuildIntToPtr(t->b, addr, t->ptr, "");
      emit_atomic_at(t, in, p, 3, is_swap);
      /* An atomic on a null image, or outside one, returns 0. */
      LLVMValueRef old = ssa_get(t, in->def.index, 0);
      if (old && skip && t->ok) {
         ssa_set(t, in->def.index, 0,
                 LLVMBuildSelect(t->b, skip, LLVMConstNull(LLVMTypeOf(old)), old, "imgatom"));
      }
      break;
   }
   /* A sparse op's residency code is nonzero when every texel it read is on a
    * bound page, so codes combine with AND. */
   case nir_intrinsic_is_sparse_texels_resident: {
      LLVMValueRef code = ssa_get(t, in->src[0].ssa->index, 0);
      if (LLVMGetTypeKind(LLVMTypeOf(code)) == LLVMFloatTypeKind)
         code = LLVMBuildBitCast(t->b, code, t->i32, "");
      ssa_set(t, in->def.index, 0, LLVMBuildZExt(t->b,
         LLVMBuildICmp(t->b, LLVMIntNE, code, LLVMConstInt(LLVMTypeOf(code), 0, false), ""),
         t->i32, "resident"));
      break;
   }
   case nir_intrinsic_sparse_residency_code_and: {
      LLVMValueRef a = ssa_get(t, in->src[0].ssa->index, 0);
      LLVMValueRef b = ssa_get(t, in->src[1].ssa->index, 0);
      if (LLVMGetTypeKind(LLVMTypeOf(a)) == LLVMFloatTypeKind)
         a = LLVMBuildBitCast(t->b, a, t->i32, "");
      if (LLVMGetTypeKind(LLVMTypeOf(b)) == LLVMFloatTypeKind)
         b = LLVMBuildBitCast(t->b, b, t->i32, "");
      ssa_set(t, in->def.index, 0, LLVMBuildAnd(t->b, a, b, "res_and"));
      break;
   }
   default:
      mesa_logw("vortexpipe: vp_nir_to_llvm: unhandled intrinsic '%s'",
                nir_intrinsic_infos[in->intrinsic].name);
      VP_FAIL(t);
   }
}

/* vx_gfx_set(slot, val): write one gfx-window slot (SETW, custom-1 funct3=6
 * funct2=1; slot in funct7[6:2], value in rs1, no rd). */
static void
emit_vx_gfx_set(struct vp_tr *t, unsigned slot, LLVMValueRef val)
{
   char s[48];
   snprintf(s, sizeof s, ".insn r 43, 6, %u, x0, $0, x0", (slot << 2) | 1u);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx),
                                       args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "r", 1,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[1] = { val };
   LLVMBuildCall2(t->b, fnty, ia, a, 1, "");
}

/* vx_gfx_get_after(slot, handle): read one gfx-window slot into rd (single-slot
 * GETW, custom-1 funct3=6 funct2=3, count=1 via rs2=x1), chained on `handle`
 * (rs1) so the scoreboard stalls the read until the producer wrote the slot. */
static LLVMValueRef
emit_vx_gfx_get_after(struct vp_tr *t, unsigned slot, LLVMValueRef handle)
{
   char s[48];
   snprintf(s, sizeof s, ".insn r 43, 6, %u, $0, $1, x1", (slot << 2) | 3u);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "=r,r", 4,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[1] = { handle };
   return LLVMBuildCall2(t->b, fnty, ia, a, 1, "texw");
}

/* vx_tex as the toolchain's llvm.riscv.vx.tex intrinsic, which its LLVM
 * schedules with the TEX latency (an inline asm counts as one cycle, so nothing
 * fills the sample's shadow). Used when the LLVM vortexpipe runs on has the
 * intrinsic: the device compiler comes from the same toolchain. An older
 * toolchain keeps the inline asm, with the same encoding.
 * VORTEXPIPE_TEX_INTRINSIC=0/1 forces either form (for testing a device
 * compiler newer than the linked LLVM). */
static bool
vp_has_vx_tex_intrinsic(void)
{
   static int has = -1;
   if (has < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_INTRINSIC");
      if (e && (e[0] == '0' || e[0] == '1'))
         has = e[0] == '1';
      else
         has = LLVMLookupIntrinsicID("llvm.riscv.vx.tex.i64", 21) != 0 &&
               LLVMLookupIntrinsicID("llvm.riscv.vx.tex.i32", 21) != 0;
   }
   return has;
}

/* vx_tex: sample the op's TEX stage (custom-1 funct3=5, R4-type, the stage in
 * funct2). u/v ride rs1/rs2 and rs3 carries the level, the lane's tap and mip
 * mode, the layer and the gather fields; the packed A8R8G8B8 texel returns in rd. */
static LLVMValueRef
emit_tex_hw(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef lod)
{
   static_assert(VX_TEX_STAGE_COUNT == 2, "one encoding per TEX stage");
   static const char *const insn[VX_TEX_STAGE_COUNT] = {
      ".insn r4 43, 5, 0, $0, $1, $2, $3",
      ".insn r4 43, 5, 1, $0, $1, $2, $3",
   };
   /* Descriptor-mode TEX: funct2 bit VX_TEX_FUNCT2_DESC names the warp's
    * VX_CSR_TEX_DESC descriptor (emit_tex_desc). */
   static_assert(VX_TEX_FUNCT2_DESC == 2, "descriptor-mode funct2");
   const char *s = t->tex_desc_mode ? ".insn r4 43, 5, 2, $0, $1, $2, $3"
                                    : insn[t->tex_stage];
   const bool desc = t->tex_desc_mode;
   if (vp_has_vx_tex_intrinsic()) {
      /* llvm.riscv.vx.tex.<ixlen>(funct2, u, v, lod): the TEX unit reads the
       * low 32 bits of each operand and returns the texel in them. */
      const bool x64 = vp_xlen_is_64();
      LLVMTypeRef ty = x64 ? t->i64 : t->i32;
      const char *nm = x64 ? "llvm.riscv.vx.tex.i64" : "llvm.riscv.vx.tex.i32";
      LLVMTypeRef at[4] = { ty, ty, ty, ty };
      LLVMTypeRef fty = LLVMFunctionType(ty, at, 4, false);
      LLVMValueRef fn = LLVMGetNamedFunction(t->mod, nm);
      if (!fn)
         fn = LLVMAddFunction(t->mod, nm, fty);
      LLVMValueRef a[4] = {
         LLVMConstInt(ty, desc ? VX_TEX_FUNCT2_DESC : t->tex_stage, false),
         LLVMBuildSExtOrBitCast(t->b, u, ty, ""),
         LLVMBuildSExtOrBitCast(t->b, v, ty, ""),
         LLVMBuildSExtOrBitCast(t->b, lod, ty, ""),
      };
      LLVMValueRef c = LLVMBuildCall2(t->b, fty, fn, a, 4, "texel");
      if (desc)
         vp_convergent(t, c);
      return x64 ? LLVMBuildTrunc(t->b, c, t->i32, "") : c;
   }
   LLVMTypeRef args[3] = { t->i32, t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 3, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "=r,r,r,r", 8,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[3] = { u, v, lod };
   LLVMValueRef c = LLVMBuildCall2(t->b, fnty, ia, a, 3, "texel");
   /* A descriptor-mode request reads the warp's VX_CSR_TEX_DESC: keep it in the
    * trip of the handle loop whose lanes set it (emit_tex_desc). */
   return desc ? vp_convergent(t, c) : c;
}

/* 3D textureLod on the TEX unit in descriptor mode, through its array
 * addressing with the slice as the layer (emit_tex_3d_arms). On by default;
 * VORTEXPIPE_TEX_3D_HW=0 keeps every 3D sample on the software sampler (A/B
 * runs). */
static bool
vp_tex_3d_hw_on(void)
{
   static int env = -1;
   if (env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_3D_HW");
      env = !(e && e[0] == '0');
   }
   return env;
}

/* vx_tex_cmp: a depth-compare sample on the op's TEX stage (custom-1 funct3=1,
 * R4-type, the stage in funct2). rs1/rs2 carry the S.23 coordinates with the
 * layer, level and lane filter above them, rs3 the f32 reference; rd returns the
 * filtered 0/1 result as an f32. */
static LLVMValueRef
emit_tex_cmp_hw(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef ref)
{
   static_assert(VX_TEX_STAGE_COUNT == 2, "one encoding per TEX stage");
   static const char *const insn[VX_TEX_STAGE_COUNT] = {
      ".insn r4 43, 1, 0, $0, $1, $2, $3",
      ".insn r4 43, 1, 1, $0, $1, $2, $3",
   };
   /* in descriptor mode, funct2 bit VX_TEX_FUNCT2_DESC names the warp's
    * VX_CSR_TEX_DESC descriptor, as for vx_tex (emit_tex_hw). */
   const bool desc = t->tex_desc_mode;
   const char *s = desc ? ".insn r4 43, 1, 2, $0, $1, $2, $3" : insn[t->tex_stage];
   LLVMTypeRef args[3] = { t->i32, t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 3, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "=r,r,r,r", 8,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[3] = { u, v, ref };
   LLVMValueRef c = LLVMBuildCall2(t->b, fnty, ia, a, 3, "cmp");
   return desc ? vp_convergent(t, c) : c;
}

/* A shadow sample on the TEX unit, as tex_shadow_sw computes it: one compare at
 * the resolved level, or under a mip-linear filter the two bracketing levels
 * blended by the LOD fraction. `lod` is the integer level, or the Q(LOD_FRAC)
 * LOD under mip-linear, exactly as the software entry takes it. */
static LLVMValueRef
emit_tex_shadow_hw(struct vp_tr *t, LLVMValueRef ux, LLVMValueRef vx, LLVMValueRef layer,
                   LLVMValueRef ref, LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMValueRef lo = LLVMConstInt(t->i32, (1u << VX_TEX_CMP_COORD_BITS) - 1u, false);
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef u = LLVMBuildOr(t->b, LLVMBuildAnd(t->b, ux, lo, ""),
      LLVMBuildShl(t->b, layer, LLVMConstInt(t->i32, VX_TEX_CMP_U_LAYER_SHIFT, false), ""),
      "cmp_u");
   LLVMValueRef vb = LLVMBuildOr(t->b, LLVMBuildAnd(t->b, vx, lo, ""),
      LLVMConstInt(t->i32, 1u << VX_TEX_CMP_V_LANE_FILTER, false), "");
   vb = LLVMBuildOr(t->b, vb, LLVMBuildShl(t->b, LLVMBuildAnd(t->b, filter, one, ""),
      LLVMConstInt(t->i32, VX_TEX_CMP_V_BILINEAR, false), ""), "cmp_v");
   LLVMValueRef lshift = LLVMConstInt(t->i32, VX_TEX_CMP_V_LEVEL_SHIFT, false);
   LLVMValueRef mip_linear = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, filter, LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""),
      LLVMConstInt(t->i32, 0, false), "mip_linear");
   LLVMValueRef li = LLVMBuildSelect(t->b, mip_linear,
      LLVMBuildLShr(t->b, lod, LLVMConstInt(t->i32, VX_TEX_LOD_FRAC_BITS, false), ""),
      lod, "level");
   LLVMValueRef r0 = LLVMBuildBitCast(t->b,
      emit_tex_cmp_hw(t, u, LLVMBuildOr(t->b, vb, LLVMBuildShl(t->b, li, lshift, ""), ""), ref),
      t->f32, "r0");
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_lin = LLVMAppendBasicBlockInContext(t->ctx, fn, "cmp_lin");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "cmp_merge");
   LLVMBasicBlockRef bb_one = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, mip_linear, bb_lin, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_lin);
   LLVMValueRef lmax = LLVMConstInt(t->i32, VX_TEX_LOD_MAX, false);
   LLVMValueRef lj = LLVMBuildAdd(t->b, li, one, "");
   lj = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, lj, lmax, ""), lj, lmax, "level1");
   LLVMValueRef r1 = LLVMBuildBitCast(t->b,
      emit_tex_cmp_hw(t, u, LLVMBuildOr(t->b, vb, LLVMBuildShl(t->b, lj, lshift, ""), ""), ref),
      t->f32, "r1");
   LLVMValueRef frac = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b,
      LLVMBuildAnd(t->b, lod, LLVMConstInt(t->i32, (1u << VX_TEX_LOD_FRAC_BITS) - 1u, false), ""),
      t->f32, ""), LLVMConstReal(t->f32, 1.0 / (double)(1u << VX_TEX_LOD_FRAC_BITS)), "frac");
   LLVMValueRef blend = LLVMBuildFAdd(t->b,
      LLVMBuildFMul(t->b, r0, LLVMBuildFSub(t->b, LLVMConstReal(t->f32, 1.0), frac, ""), ""),
      LLVMBuildFMul(t->b, r1, frac, ""), "blend");
   LLVMBasicBlockRef bb_lin_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   LLVMValueRef res = LLVMBuildPhi(t->b, t->f32, "shadow_hw");
   LLVMValueRef iv[2] = { r0, blend };
   LLVMBasicBlockRef ib[2] = { bb_one, bb_lin_end };
   LLVMAddIncoming(res, iv, ib, 2);
   return LLVMBuildBitCast(t->b, res, t->i32, "");
}

static LLVMValueRef emit_tex_filter_word(struct vp_tr *t);
static LLVMValueRef emit_tex_swizzle_word(struct vp_tr *t);
static int vp_desc_addr_offset(nir_def *def, unsigned *cbuf_index);

/* A texture op's (texture, sampler) descriptor pair, when both sit at constant
 * places in their sets; an op with no sampler handle (a fetch, a query) pairs
 * its texture with itself. False when either is indexed at run time. */
static bool
vp_tex_instr_pair(const nir_tex_instr *tex, struct vp_tex_pair *p)
{
   const int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (ti < 0)
      return false;
   unsigned cb = 0;
   int off = vp_desc_addr_offset(tex->src[ti].src.ssa, &cb);
   if (off < 0)
      return false;
   p->tex_cbuf = p->smp_cbuf = cb;
   p->tex_off = p->smp_off = (unsigned)off;
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (si >= 0) {
      off = vp_desc_addr_offset(tex->src[si].src.ssa, &cb);
      if (off < 0)
         return false;
      p->smp_cbuf = cb;
      p->smp_off = (unsigned)off;
   }
   return true;
}

/* Do two NIR values compute the same thing from the same inputs? Enough to see
 * that a combined image-sampler's texture and sampler addresses, which lavapipe
 * builds twice from one deref, agree when no pass has merged them. */
static bool
vp_defs_equal(const nir_def *a, const nir_def *b, unsigned depth)
{
   if (a == b)
      return true;
   if (depth > 16 || a->num_components != b->num_components || a->bit_size != b->bit_size)
      return false;
   const nir_instr *ia = a->parent_instr, *ib = b->parent_instr;
   if (ia->type != ib->type)
      return false;
   if (ia->type == nir_instr_type_load_const) {
      const nir_load_const_instr *ca = nir_instr_as_load_const(ia);
      const nir_load_const_instr *cb = nir_instr_as_load_const(ib);
      for (unsigned c = 0; c < a->num_components; c++)
         if (nir_const_value_as_uint(ca->value[c], a->bit_size) !=
             nir_const_value_as_uint(cb->value[c], b->bit_size))
            return false;
      return true;
   }
   if (ia->type == nir_instr_type_alu) {
      const nir_alu_instr *xa = nir_instr_as_alu(ia), *xb = nir_instr_as_alu(ib);
      if (xa->op != xb->op)
         return false;
      for (unsigned i = 0; i < nir_op_infos[xa->op].num_inputs; i++) {
         if (memcmp(xa->src[i].swizzle, xb->src[i].swizzle, sizeof xa->src[i].swizzle) ||
             !vp_defs_equal(xa->src[i].src.ssa, xb->src[i].src.ssa, depth + 1))
            return false;
      }
      return true;
   }
   if (ia->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *xa = nir_instr_as_intrinsic(ia);
      const nir_intrinsic_instr *xb = nir_instr_as_intrinsic(ib);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[xa->intrinsic];
      if (xa->intrinsic != xb->intrinsic || !(info->flags & NIR_INTRINSIC_CAN_REORDER) ||
          memcmp(xa->const_index, xb->const_index, sizeof xa->const_index))
         return false;
      for (unsigned i = 0; i < info->num_srcs; i++)
         if (!vp_defs_equal(xa->src[i].ssa, xb->src[i].ssa, depth + 1))
            return false;
      return true;
   }
   return false;
}

/* An op's partner (vp_nir_tex_partners): 1 with *out filled when one of its
 * texture and separate sampler is indexed at run time and the other is not, 0
 * when it has none -- both fixed, or one combined descriptor -- and -1 when a
 * texture and a separate sampler are both indexed. */
static int
vp_tex_instr_partner(const nir_tex_instr *tex, struct vp_tex_partner *out)
{
   const int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (ti < 0 || si < 0)
      return 0;
   nir_def *td = tex->src[ti].src.ssa, *sd = tex->src[si].src.ssa;
   unsigned tcb = 0, scb = 0;
   const int toff = vp_desc_addr_offset(td, &tcb);
   const int soff = vp_desc_addr_offset(sd, &scb);
   if ((toff >= 0) == (soff >= 0))
      return (toff >= 0 || vp_defs_equal(td, sd, 0)) ? 0 : -1;
   if (toff < 0)
      *out = (struct vp_tex_partner){ VP_TEX_PARTNER_SAMPLER, scb, (unsigned)soff };
   else
      *out = (struct vp_tex_partner){ VP_TEX_PARTNER_TEXTURE, tcb, (unsigned)toff };
   return 1;
}

/* The vx_tex lod operand for a resolved level and filter: the lane's tap and mip
 * mode override the stage's FILTER, and `layer` (NULL for none) selects the
 * array slice. Only the filter's tap and mip bits travel; the offset fields are
 * the software sampler's. */
static LLVMValueRef
emit_tex_hw_op(struct vp_tr *t, LLVMValueRef lod, LLVMValueRef filter, LLVMValueRef layer)
{
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef op = LLVMBuildOr(t->b, lod,
      LLVMConstInt(t->i32, 1u << VX_TEX_ARG_LANE_FILTER, false), "");
   op = LLVMBuildOr(t->b, op, LLVMBuildShl(t->b, LLVMBuildAnd(t->b, filter, one, ""),
      LLVMConstInt(t->i32, VX_TEX_ARG_BILINEAR, false), ""), "");
   op = LLVMBuildOr(t->b, op, LLVMBuildShl(t->b,
      LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, filter, one, ""), one, ""),
      LLVMConstInt(t->i32, VX_TEX_ARG_MIP_LINEAR, false), ""), "");
   if (layer)
      op = LLVMBuildOr(t->b, op, LLVMBuildShl(t->b, layer,
         LLVMConstInt(t->i32, VX_TEX_ARG_LAYER_SHIFT, false), ""), "tex_op");
   return op;
}

static LLVMValueRef emit_fsel(struct vp_tr *t, LLVMValueRef cond, LLVMValueRef a,
                              LLVMValueRef b, const char *name);

/* a + (b - a) * f, fused as the software sampler computes its lerps
 * (TexFilterLinearF4, TexLodLerpF4): the driver builds it at -O3 with clang's
 * default contraction, which turns the product and the sum into one fmadd;
 * llvm.fmuladd gives the same where the FPU has fmadd. */
static LLVMValueRef
emit_flerp(struct vp_tr *t, LLVMValueRef a, LLVMValueRef b, LLVMValueRef f)
{
   LLVMValueRef args[3] = { LLVMBuildFSub(t->b, b, a, ""), f, a };
   return emit_fnary_intrin(t, "fmuladd", args, 3, 32);
}

/* The cube face a direction selects and its S.FXD_FRAC face coordinates, as the
 * software sampler's cube_face_uv computes them (uc * inv + 1/2 fused, as its
 * build contracts it), so the TEX unit reads the same texel: faces
 * +X,-X,+Y,-Y,+Z,-Z are layers 0..5. */
static void
emit_cube_face_fx(struct vp_tr *t, LLVMValueRef sc, LLVMValueRef tc, LLVMValueRef rc,
                  LLVMValueRef *u, LLVMValueRef *v, LLVMValueRef *face)
{
   LLVMValueRef z = LLVMConstReal(t->f32, 0.0);
   LLVMValueRef asx = emit_funary_intrin(t, "fabs", sc, 32);
   LLVMValueRef asy = emit_funary_intrin(t, "fabs", tc, 32);
   LLVMValueRef asz = emit_funary_intrin(t, "fabs", rc, 32);
   LLVMValueRef xmaj = LLVMBuildAnd(t->b, LLVMBuildFCmp(t->b, LLVMRealOGE, asx, asy, ""),
                                    LLVMBuildFCmp(t->b, LLVMRealOGE, asx, asz, ""), "xmaj");
   LLVMValueRef ymaj = LLVMBuildAnd(t->b, LLVMBuildNot(t->b, xmaj, ""),
                                    LLVMBuildFCmp(t->b, LLVMRealOGE, asy, asz, ""), "ymaj");
   LLVMValueRef sp = LLVMBuildFCmp(t->b, LLVMRealOGE, sc, z, "");
   LLVMValueRef tp = LLVMBuildFCmp(t->b, LLVMRealOGE, tc, z, "");
   LLVMValueRef rp = LLVMBuildFCmp(t->b, LLVMRealOGE, rc, z, "");
   LLVMValueRef nsc = LLVMBuildFNeg(t->b, sc, ""), ntc = LLVMBuildFNeg(t->b, tc, "");
   LLVMValueRef nrc = LLVMBuildFNeg(t->b, rc, "");
   LLVMTypeRef i32 = t->i32;
   LLVMValueRef fx = LLVMBuildSelect(t->b, sp, LLVMConstInt(i32, 0, false), LLVMConstInt(i32, 1, false), "");
   LLVMValueRef fy = LLVMBuildSelect(t->b, tp, LLVMConstInt(i32, 2, false), LLVMConstInt(i32, 3, false), "");
   LLVMValueRef fz = LLVMBuildSelect(t->b, rp, LLVMConstInt(i32, 4, false), LLVMConstInt(i32, 5, false), "");
   *face = LLVMBuildSelect(t->b, xmaj, fx, LLVMBuildSelect(t->b, ymaj, fy, fz, ""), "face");
   LLVMValueRef ma = emit_fsel(t, xmaj, asx, emit_fsel(t, ymaj, asy, asz, ""), "ma");
   LLVMValueRef uc = emit_fsel(t, xmaj, emit_fsel(t, sp, nrc, rc, ""),
                               emit_fsel(t, ymaj, sc, emit_fsel(t, rp, sc, nsc, ""), ""), "uc");
   LLVMValueRef vc = emit_fsel(t, ymaj, emit_fsel(t, tp, rc, nrc, ""), ntc, "vc");
   LLVMValueRef inv = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealONE, ma, z, ""),
                                LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 0.5), ma, ""), z, "inv");
   LLVMValueRef one = LLVMConstReal(t->f32, (double)(1u << VP_TEX_FXD_FRAC));
   LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
   LLVMValueRef fu[3] = { uc, inv, half }, fv[3] = { vc, inv, half };
   *u = LLVMBuildFPToSI(t->b, LLVMBuildFMul(t->b,
      emit_fnary_intrin(t, "fmuladd", fu, 3, 32), one, ""), i32, "cu");
   *v = LLVMBuildFPToSI(t->b, LLVMBuildFMul(t->b,
      emit_fnary_intrin(t, "fmuladd", fv, 3, 32), one, ""), i32, "cv");
}

/* A branch condition computed from the sampled descriptor alone, marked
 * warp-uniform so the Vortex divergence pass emits a plain branch, with no
 * vx_split/vx_join. In descriptor mode every active lane holds the same
 * descriptor (one handle per request, emit_tex_desc), so such a condition is
 * the same in every active lane. Other modes keep the condition as is. */
static LLVMValueRef
tex_uni(struct vp_tr *t, LLVMValueRef c)
{
   /* A condition a texture-class variant folded (t->tex_key) stays a
    * constant, so its branch folds away: the marker would hide it. */
   if (!t->tex_desc_mode || LLVMIsConstant(c))
      return c;
   LLVMValueRef z = LLVMBuildZExt(t->b, c, t->i32, "");
   return LLVMBuildICmp(t->b, LLVMIntNE, emit_vx_uniform(t, z),
                        LLVMConstInt(t->i32, 0, false), "uni_c");
}

/* Texture-class variants: an i1 constant for a descriptor test the key of the
 * op being emitted (t->tex_key, VP_TEXKEY_*) answers, and the key's route. The
 * tests fold the same way vp_tex_key_of (vp_context.c) classifies the
 * descriptor; a test without a key reads the descriptor as before. */
static LLVMValueRef
tex_key_const(struct vp_tr *t, bool v)
{
   return LLVMConstInt(LLVMInt1TypeInContext(t->ctx), v ? 1 : 0, false);
}

static unsigned
tex_key_route(const struct vp_tr *t)
{
   return t->tex_key & VP_TEXKEY_ROUTE;
}

/* Whether a sample takes the software sampler for its descriptor: the TEX unit
 * decodes its own formats only, addresses linear levels only, and applies a
 * texel offset at the base level only, so a mipmapped texture sampled with one
 * is software. */
static LLVMValueRef
emit_tex_use_sw(struct vp_tr *t)
{
   if (t->tex_desc_mode) {
      /* a keyed variant is hardware-route (tex_key_for) */
      if (t->tex_key && !t->tex_off_bits)
         return tex_key_const(t, false);
      /* Descriptor mode: the unit reads the descriptors the driver marked
       * (GFX_SW_TEX_FILTER_HW_DESC); a texel offset into a mipmapped texture
       * stays software, as on the stage path. */
      LLVMValueRef fw = emit_tex_filter_word(t);
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      LLVMValueRef no_desc = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, fw,
         LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_DESC, false), ""), zero, "no_hw_desc");
      if (!t->tex_off_bits)
         return no_desc;
      return LLVMBuildOr(t->b, no_desc, LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, fw,
         LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_MIP_ENABLE, false), ""), zero, ""), "tex_use_sw");
   }
   const uint32_t bits = GFX_SW_TEX_FILTER_EXT_FORMAT | GFX_SW_TEX_FILTER_TILED |
                         (t->tex_off_bits ? GFX_SW_TEX_FILTER_MIP_ENABLE : 0u);
   return LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, emit_tex_filter_word(t), LLVMConstInt(t->i32, bits, false), ""),
      LLVMConstInt(t->i32, 0, false), "tex_use_sw");
}

/* The float[4] slot the float-returning texture ABI writes through. Allocated once
 * in the entry block and reused: an alloca built at the emit site would be dynamic,
 * growing the stack on every trip of a loop containing the fetch. The slot is dead
 * across calls -- each fetch fills all four channels before they are read. */
static LLVMValueRef
tex_f32_scratch(struct vp_tr *t)
{
   if (!t->tex_f32_slot) {
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
      LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
      if (first)
         LLVMPositionBuilderBefore(t->b, first);
      else
         LLVMPositionBuilderAtEnd(t->b, t->entry);
      t->tex_f32_slot = LLVMBuildAlloca(t->b, LLVMArrayType(t->f32, 4), "texel_f32");
      LLVMPositionBuilderAtEnd(t->b, cur);
   }
   return t->tex_f32_slot;
}

/* Declare a C function of the device's graphics library (sw/gfx, built by
 * clang). The RV64 psABI passes and returns every 32-bit integer sign-extended
 * to 64 bits, and the library's code relies on it; LLVM extends an i32 operand
 * only when the declaration says so, and otherwise passes whatever the upper
 * register half holds (a truncated i64 keeps its high word there). */
static LLVMValueRef
vp_lib_fn(struct vp_tr *t, const char *name, LLVMTypeRef fty)
{
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, name);
   if (fn)
      return fn;
   fn = LLVMAddFunction(t->mod, name, fty);
   if (t->iptr != t->i64)
      return fn;
   const unsigned sext = LLVMGetEnumAttributeKindForName("signext", 7);
   const unsigned n = LLVMCountParamTypes(fty);
   LLVMTypeRef params[16];
   assert(n <= ARRAY_SIZE(params));
   LLVMGetParamTypes(fty, params);
   for (unsigned i = 0; i < n; i++) {
      if (params[i] == t->i32)
         LLVMAddAttributeAtIndex(fn, i + 1, LLVMCreateEnumAttribute(t->ctx, sext, 0));
   }
   if (LLVMGetReturnType(fty) == t->i32)
      LLVMAddAttributeAtIndex(fn, LLVMAttributeReturnIndex,
                              LLVMCreateEnumAttribute(t->ctx, sext, 0));
   return fn;
}

/* Declare one of the software sampler's per-texel entry points, f(texstate, ...,
 * out): it reads the texture state and the texels, writes only the four
 * channels at `out`, and returns. Saying so lets the kernel keep what it loaded
 * from the texture state, its descriptors and memory across the call -- in a
 * loop of samples, hoisted out of the loop with everything computed from it --
 * where an opaque call forces all of it to be reloaded and recomputed after
 * every texel. That includes the LOD's log2 of the texture's size, a libm call
 * of some 2700 instructions on a core without double-precision floats. */
static LLVMValueRef
tex_sampler_decl(struct vp_tr *t, const char *name, LLVMTypeRef fty)
{
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, name);
   if (fn)
      return fn;
   fn = vp_lib_fn(t, name, fty);
   /* memory(read, argmem: readwrite): ModRef on argument memory, Ref on the
    * rest (IRMemLocation ArgMem, InaccessibleMem, Other at bits 0, 2, 4). */
   const uint64_t mem_read_argmem_rw = 3u | (1u << 2) | (1u << 4);
   LLVMAddAttributeAtIndex(fn, LLVMAttributeFunctionIndex,
      LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName("memory", 6),
                              mem_read_argmem_rw));
   static const char *const fn_attrs[] = { "nounwind", "willreturn" };
   for (unsigned i = 0; i < ARRAY_SIZE(fn_attrs); i++)
      LLVMAddAttributeAtIndex(fn, LLVMAttributeFunctionIndex,
         LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName(fn_attrs[i],
                                 strlen(fn_attrs[i])), 0));
   const unsigned nocap = LLVMGetEnumAttributeKindForName("nocapture", 9);
   const unsigned n = LLVMCountParamTypes(fty);
   /* The texture state is only read; the texel slot is only written. */
   LLVMAddAttributeAtIndex(fn, 1,
      LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName("readonly", 8), 0));
   LLVMAddAttributeAtIndex(fn, 1, LLVMCreateEnumAttribute(t->ctx, nocap, 0));
   LLVMAddAttributeAtIndex(fn, n,
      LLVMCreateEnumAttribute(t->ctx, LLVMGetEnumAttributeKindForName("writeonly", 9), 0));
   LLVMAddAttributeAtIndex(fn, n, LLVMCreateEnumAttribute(t->ctx, nocap, 0));
   return fn;
}

/* Try the software sampler's word-format fast path, then the general entry.
 * gfx_tex_fetch_words(st, x, y, layer, lod, out), gfx_tex_sample_words_f32(st, u,
 * v, layer, lod, filter, out) and gfx_tex_sample_3d_words_f32(st, u, v, w, lod,
 * filter, out) handle a texture of a 32-bit float or integer format that is not
 * sparse -- fetched, or point-sampled at one level -- without
 * the general entry's frames and calls, writing `out` as it would, and return 0;
 * anything else returns 1 and the general call follows. Those frames are what
 * made sampling loops slow: each stack word of a lone lane takes a cache line. */
static void
emit_tex_words_or(struct vp_tr *t, const char *name, LLVMValueRef st, LLVMValueRef a,
                  LLVMValueRef b, LLVMValueRef layer, LLVMValueRef lod, LLVMValueRef filter,
                  LLVMValueRef out, LLVMTypeRef gen_fty, LLVMValueRef gen_fn,
                  LLVMValueRef *gen_args, unsigned gen_n)
{
   const bool sample = strcmp(name, "gfx_tex_fetch_words") != 0;
   LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
   const unsigned n = sample ? 7 : 6;
   if (!sample)
      params[5] = t->ptr;
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, n, false);
   LLVMValueRef fn = tex_sampler_decl(t, name, fty);
   LLVMValueRef args[7] = { st, a, b, layer, lod, sample ? filter : out, out };
   LLVMValueRef declined = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildCall2(t->b, fty, fn, args, n, "tex_words"),
      LLVMConstInt(t->i32, 0, false), "tex_words_declined");
   LLVMValueRef func = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_gen = LLVMAppendBasicBlockInContext(t->ctx, func, "tex_general");
   LLVMBasicBlockRef bb_done = LLVMAppendBasicBlockInContext(t->ctx, func, "tex_done");
   LLVMBuildCondBr(t->b, declined, bb_gen, bb_done);
   LLVMPositionBuilderAtEnd(t->b, bb_gen);
   LLVMBuildCall2(t->b, gen_fty, gen_fn, gen_args, gen_n, "");
   LLVMBuildBr(t->b, bb_done);
   LLVMPositionBuilderAtEnd(t->b, bb_done);
}

/* texelFetch returning floats: gfx_tex_fetch_f32(&texstate[0], x, y, lod, out) --
 * the exact texel at integer (x,y) of integer lod, decoded to four float channels
 * in RGBA order. Returns the scratch slot the callee filled. */
static LLVMValueRef
emit_tex_fetch_f32(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y, LLVMValueRef lod)
{
   LLVMTypeRef params[5] = { t->ptr, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 5, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_fetch_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[5] = { t->fs_texstate, x, y, lod, out };
   emit_tex_words_or(t, "gfx_tex_fetch_words", t->fs_texstate, x, y,
                     LLVMConstInt(t->i32, 0, false), lod, NULL, out, fty, fn, a, 5);
   return out;
}

/* The SW sampler delivered as four floats: gfx_tex_sample_f32(&texstate[0], u, v,
 * lod, filter, out). A float-format texture holds values outside [0,1] and cannot be
 * filtered through the 8-bit ARGB working space; the callee decodes and blends it in
 * float, and delegates every other format to the packed sampler so those results stay
 * bit-identical. Returns the scratch slot the callee filled. */
static LLVMValueRef
emit_tex_sw_f32(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef lod,
                LLVMValueRef filter)
{
   LLVMTypeRef params[6] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 6, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_sample_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[6] = { t->fs_texstate, u, v, lod, filter, out };
   emit_tex_words_or(t, "gfx_tex_sample_words_f32", t->fs_texstate, u, v,
                     LLVMConstInt(t->i32, 0, false), lod, filter, out, fty, fn, a, 6);
   return out;
}

/* The int32[4] slot the integer texture ABI writes through; entry-block allocated
 * and reused for the same reason as tex_f32_scratch. */
static LLVMValueRef
tex_i32_scratch(struct vp_tr *t)
{
   if (!t->tex_i32_slot) {
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
      LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
      if (first)
         LLVMPositionBuilderBefore(t->b, first);
      else
         LLVMPositionBuilderAtEnd(t->b, t->entry);
      t->tex_i32_slot = LLVMBuildAlloca(t->b, LLVMArrayType(t->i32, 4), "texel_i32");
      LLVMPositionBuilderAtEnd(t->b, cur);
   }
   return t->tex_i32_slot;
}

/* texelFetch for an integer sampler: gfx_tex_fetch_i32(&texstate[0], x, y, lod,
 * layer, out) -- the texel's four channels as raw 0..255 values. Returns the
 * scratch slot the callee filled. */
static LLVMValueRef
emit_tex_fetch_i32(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y,
                   LLVMValueRef lod, LLVMValueRef layer)
{
   LLVMTypeRef params[6] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 6, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_fetch_i32", fty);
   LLVMValueRef out = tex_i32_scratch(t);
   LLVMValueRef a[6] = { t->fs_texstate, x, y, lod, layer, out };
   emit_tex_words_or(t, "gfx_tex_fetch_words", t->fs_texstate, x, y, layer, lod, NULL, out,
                     fty, fn, a, 6);
   return out;
}

/* The VX texel format of a typeless access's view. A relocated descriptor carries
 * it in its function-table slot (vp_desc_image_stamp_format); one indexed at run
 * time is never relocated, and its slot's sideband entry carries it instead. */
static LLVMValueRef
emit_image_typeless_format(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef desc)
{
   if (vp_desc_indexed(in) < 0)
      return img_desc_u32(t, desc, offsetof(struct lp_descriptor, functions));
   LLVMValueRef ent = emit_desc_sideband(t, in->src[0].ssa, desc);
   if (!ent)
      return NULL;
   ent = LLVMBuildAdd(t->b, ent,
      LLVMConstInt(t->i64, offsetof(struct vp_desc_sideband, image_format), false), "");
   return LLVMBuildLoad2(t->b, t->i32, LLVMBuildIntToPtr(t->b, ent, t->ptr, ""), "imgfmt");
}

/* A typeless access emit_image_skip drops: the format-aware callee is steered
 * to a private texel -- zeroed for a load, never read for a store -- at its
 * origin (emit_image_texel_off zeroed the coordinates). Through a null
 * descriptor, whose format word holds none, in a format of known size. */
static void
emit_image_typeless_skip(struct vp_tr *t, LLVMValueRef skip, LLVMValueRef null,
                         LLVMValueRef *addr, LLVMValueRef *fmt, bool write)
{
   *addr = emit_image_skip_addr(t, skip, *addr, write);
   if (null)
      *fmt = LLVMBuildSelect(t->b, null,
                             LLVMConstInt(t->i32, VX_TEX_FORMAT_A8R8G8B8, false), *fmt, "");
}

/* A load from an image whose format the shader does not know -- an input
 * attachment, or a storage image read without a format. gfx_image_load_sw sizes
 * and decodes the texel by the view's VX texel format: four lanes, floats or the
 * stored integers. A sparse view's texel is located here, by its tile shape,
 * and handed over with no coordinates. */
static void
emit_image_load_typeless(struct vp_tr *t, nir_intrinsic_instr *in)
{
   if (in->def.bit_size != 32) {
      mesa_logw("vortexpipe: typeless image load of %u-bit lanes", in->def.bit_size);
      VP_FAIL(t);
      return;
   }
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   const bool sparse = img_is_sparse_load(in);
   LLVMValueRef desc = intr_src(t, in, 0);
   LLVMValueRef addr = emit_desc_base(t, in, desc, false, "imgbase");
   LLVMValueRef null = emit_image_null(t, in, addr);
   LLVMValueRef skip = emit_image_skip(t, in, desc, null);
   if (dim == GLSL_SAMPLER_DIM_MS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      LLVMValueRef sample = LLVMBuildZExt(t->b, ssa_get(t, in->src[2].ssa->index, 0),
                                          t->i64, "");
      LLVMValueRef sstride = LLVMBuildZExt(t->b,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, sample_stride)), t->i64, "");
      addr = LLVMBuildAdd(t->b, addr, LLVMBuildMul(t->b, sample, sstride, ""), "imgaddr");
   }
   LLVMValueRef row = img_desc_u32(t, desc, offsetof(struct lp_jit_image, row_stride));
   LLVMValueRef istride = img_desc_u32(t, desc, offsetof(struct lp_jit_image, img_stride));
   LLVMValueRef fmt = emit_image_typeless_format(t, in, desc);
   if (!fmt)
      return;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef c[3];
   img_texel_coords(t, in, &c[0], &c[1], &c[2]);
   LLVMValueRef resident = NULL;
   addr = LLVMBuildAdd(t->b, addr,
      emit_image_texel_off(t, in, desc, 0, c, sparse ? &resident : NULL, skip), "");
   if (sparse)
      addr = emit_image_load_addr(t, addr, resident);
   if (skip)
      emit_image_typeless_skip(t, skip, null, &addr, &fmt, false);
   if (t->iptr != t->i64)
      addr = LLVMBuildTrunc(t->b, addr, t->iptr, "");

   LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32,
                             t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 8, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_image_load_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_image_load_sw", fty);
   LLVMValueRef out = tex_i32_scratch(t);
   LLVMValueRef a[8] = { LLVMBuildIntToPtr(t->b, addr, t->ptr, ""), row, istride,
                         c[0], c[1], c[2], fmt, out };
   LLVMBuildCall2(t->b, fty, fn, a, 8, "");
   const unsigned ncomp = in->def.num_components - (sparse ? 1u : 0u);
   for (unsigned k = 0; k < ncomp && k < 4; k++) {
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, k, false) };
      LLVMValueRef p = LLVMBuildGEP2(t->b, LLVMArrayType(t->i32, 4), out, idx, 2, "");
      LLVMValueRef v = LLVMBuildLoad2(t->b, t->i32, p, "texel");
      /* A null descriptor reads 0 in every lane, alpha included. */
      if (null)
         v = LLVMBuildSelect(t->b, null, zero, v, "");
      ssa_set(t, in->def.index, k, v);
   }
   if (sparse)
      emit_image_residency(t, in, resident);
}

/* The 64-bit field at `byte_off` of the descriptor at `desc`. */
static LLVMValueRef
img_desc_u64(struct vp_tr *t, LLVMValueRef desc, unsigned byte_off)
{
   LLVMValueRef a = LLVMBuildAdd(t->b, desc,
      LLVMConstInt(LLVMTypeOf(desc), byte_off, false), "");
   return LLVMBuildLoad2(t->b, t->i64, LLVMBuildIntToPtr(t->b, a, t->ptr, ""), "imgfld64");
}

/* gfx_sparse_off for the texel at (x, y, layer) of a sparse view, in i32: x, y
 * and a 3D view's slice through the tiles, from a first slice Z0 slices into
 * its tile (gfx_sparse_t); an array layer, cube face or 1D array row at the
 * view's image stride, a whole number of tiles. */
static LLVMValueRef
emit_sparse_off(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef desc,
                LLVMValueRef shape, LLVMValueRef x, LLVMValueRef y, LLVMValueRef layer)
{
   const bool is3d = nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_3D;
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
#define SP_FIELD(sh, m) LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, shape, \
      LLVMConstInt(t->i32, sh, false), ""), LLVMConstInt(t->i32, m, false), "")
   LLVMValueRef lw = SP_FIELD(0, 0xf), lh = SP_FIELD(4, 0xf), ld = SP_FIELD(8, 0xf);
   LLVMValueRef bpp = SP_FIELD(16, 0x1f);
#undef SP_FIELD
   LLVMValueRef mw = LLVMBuildSub(t->b, LLVMBuildShl(t->b, one, lw, ""), one, "");
   LLVMValueRef mh = LLVMBuildSub(t->b, LLVMBuildShl(t->b, one, lh, ""), one, "");
   LLVMValueRef w = img_desc_u32(t, desc, offsetof(struct lp_jit_image, width));
   LLVMValueRef tx = LLVMBuildLShr(t->b, LLVMBuildAdd(t->b, w, mw, ""), lw, "tiles_x");
   LLVMValueRef rows = LLVMBuildLShr(t->b, y, lh, "");
   LLVMValueRef in_tile = LLVMBuildAdd(t->b, LLVMBuildAnd(t->b, x, mw, ""),
      LLVMBuildShl(t->b, LLVMBuildAnd(t->b, y, mh, ""), lw, ""), "");
   LLVMValueRef z0 = NULL;
   if (is3d) {
      z0 = LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, shape,
                        LLVMConstInt(t->i32, GFX_SPARSE_Z0_SHIFT, false), ""),
                        LLVMConstInt(t->i32, 0x1f, false), "z0");
      layer = LLVMBuildAdd(t->b, layer, z0, "");
      LLVMValueRef md = LLVMBuildSub(t->b, LLVMBuildShl(t->b, one, ld, ""), one, "");
      LLVMValueRef h = LLVMBuildAnd(t->b,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, height)),
         LLVMConstInt(t->i32, 0xffff, false), "");
      LLVMValueRef ty = LLVMBuildLShr(t->b, LLVMBuildAdd(t->b, h, mh, ""), lh, "tiles_y");
      rows = LLVMBuildAdd(t->b, rows,
         LLVMBuildMul(t->b, LLVMBuildLShr(t->b, layer, ld, ""), ty, ""), "");
      in_tile = LLVMBuildAdd(t->b, in_tile,
         LLVMBuildShl(t->b, LLVMBuildAnd(t->b, layer, md, ""),
                      LLVMBuildAdd(t->b, lw, lh, ""), ""), "");
   }
   LLVMValueRef tile = LLVMBuildAdd(t->b, LLVMBuildLShr(t->b, x, lw, ""),
                                    LLVMBuildMul(t->b, rows, tx, ""), "tile");
   LLVMValueRef off = LLVMBuildAdd(t->b,
      LLVMBuildShl(t->b, tile, LLVMConstInt(t->i32, 16, false), ""),
      LLVMBuildMul(t->b, in_tile, bpp, ""), "sparse_off");
   if (!is3d)
      off = LLVMBuildAdd(t->b, off, LLVMBuildMul(t->b, layer,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, img_stride)), ""), "");
   else
      off = LLVMBuildSub(t->b, off, LLVMBuildMul(t->b,
         LLVMBuildShl(t->b, z0, LLVMBuildAdd(t->b, lw, lh, ""), ""), bpp, ""), "");
   return off;
}

/* A storage image texel's byte offset from the image base, which already points
 * at the view's level and first layer. Linearly: x by the texel size `bpp`, y by
 * the row stride, the layer (img_texel_coords) by the image stride, and a
 * multisample image's sample by the sample stride. A typeless access (`bpp` 0)
 * passes its coordinates, `coords`, to the format-aware callee instead, and its
 * linear offset is 0.
 *
 * A sparse view, which the launch marks with its residency bitmap
 * (vp_screen_image_sparse), is tiled: the branch on the bitmap is uniform per
 * descriptor, and the tiled offset replaces the linear one -- zeroing `coords`
 * -- for every texel. `resident`, when asked, receives the texel's residency
 * as an i32, 1 for an image that is not sparse. A descriptor reached through a
 * run-time index is never a sparse view (vp_storage_images_addressable). An
 * access `skip` drops (emit_image_skip) is located at the origin: its
 * coordinates, `coords` included, read as 0. */
static LLVMValueRef
emit_image_texel_off(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef desc,
                     unsigned bpp, LLVMValueRef coords[3], LLVMValueRef *resident,
                     LLVMValueRef skip)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   LLVMValueRef c[3];
   img_texel_coords(t, in, &c[0], &c[1], &c[2]);
   /* An access emit_image_skip drops is located at the origin, so nothing --
    * a sparse view's residency word, or a typeless callee's texel, included --
    * is read at its coordinates. */
   if (skip) {
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      for (unsigned i = 0; i < 3; i++) {
         c[i] = LLVMBuildSelect(t->b, skip, zero, c[i], "");
         if (coords)
            coords[i] = LLVMBuildSelect(t->b, skip, zero, coords[i], "");
      }
   }
   LLVMValueRef off = LLVMConstInt(t->i64, 0, false);
   if (bpp) {
      LLVMValueRef c64[3];
      for (unsigned i = 0; i < 3; i++)
         c64[i] = LLVMBuildZExt(t->b, c[i], t->i64, "");
      LLVMValueRef row = LLVMBuildZExt(t->b,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, row_stride)), t->i64, "");
      LLVMValueRef istride = LLVMBuildZExt(t->b,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, img_stride)), t->i64, "");
      off = LLVMBuildMul(t->b, c64[0], LLVMConstInt(t->i64, bpp, false), "");
      off = LLVMBuildAdd(t->b, off, LLVMBuildMul(t->b, c64[1], row, ""), "");
      off = LLVMBuildAdd(t->b, off, LLVMBuildMul(t->b, c64[2], istride, ""), "");
      if (dim == GLSL_SAMPLER_DIM_MS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
         LLVMValueRef sample = LLVMBuildZExt(t->b, ssa_get(t, in->src[2].ssa->index, 0),
                                             t->i64, "");
         LLVMValueRef sstride = LLVMBuildZExt(t->b,
            img_desc_u32(t, desc, offsetof(struct lp_jit_image, sample_stride)), t->i64, "");
         off = LLVMBuildAdd(t->b, off, LLVMBuildMul(t->b, sample, sstride, ""), "");
      }
   }
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   if (vp_desc_indexed(in) >= 0 || dim == GLSL_SAMPLER_DIM_BUF ||
       dim == GLSL_SAMPLER_DIM_SUBPASS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      if (resident)
         *resident = one;
      return off;
   }

   const unsigned res_off = offsetof(struct lp_descriptor, image) +
                            offsetof(struct lp_jit_image, residency);
   LLVMValueRef bitmap = img_desc_u64(t, desc, res_off);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_lin = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_sp = LLVMAppendBasicBlockInContext(t->ctx, fn, "img_sparse");
   LLVMBasicBlockRef bb_join = LLVMAppendBasicBlockInContext(t->ctx, fn, "img_sparse_done");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, bitmap,
                                       LLVMConstInt(t->i64, 0, false), ""), bb_sp, bb_join);

   LLVMPositionBuilderAtEnd(t->b, bb_sp);
   LLVMValueRef shape = img_desc_u32(t, desc, res_off + offsetof(gfx_sparse_t, shape));
   LLVMValueRef toff = emit_sparse_off(t, in, desc, shape, c[0], c[1], c[2]);
   /* A sample's tiled image is sample_stride past sample 0's; a typeless access
    * has already moved its base there. */
   if (bpp && dim == GLSL_SAMPLER_DIM_MS)
      toff = LLVMBuildAdd(t->b, toff, LLVMBuildMul(t->b,
         LLVMBuildIntCast2(t->b, ssa_get(t, in->src[2].ssa->index, 0), t->i32, false, ""),
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, sample_stride)), ""), "");
   LLVMValueRef bit = one;
   if (resident) {
      LLVMValueRef boff = LLVMBuildAdd(t->b,
         img_desc_u32(t, desc, res_off + offsetof(gfx_sparse_t, view_base)), toff, "");
      LLVMValueRef waddr = LLVMBuildAdd(t->b, bitmap, LLVMBuildZExt(t->b,
         LLVMBuildShl(t->b, LLVMBuildLShr(t->b, boff, LLVMConstInt(t->i32, 21, false), ""),
                      LLVMConstInt(t->i32, 2, false), ""), t->i64, ""), "");
      LLVMValueRef word = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildIntToPtr(t->b, waddr, t->ptr, ""), "residency");
      LLVMValueRef sh = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, boff, LLVMConstInt(t->i32, 16, false), ""),
         LLVMConstInt(t->i32, 31, false), "");
      bit = LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, word, sh, ""), one, "resident");
   }
   LLVMValueRef toff64 = LLVMBuildZExt(t->b, toff, t->i64, "");
   LLVMBasicBlockRef bb_sp_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_join);

   LLVMPositionBuilderAtEnd(t->b, bb_join);
   LLVMBasicBlockRef from[2] = { bb_lin, bb_sp_end };
   LLVMValueRef phi = LLVMBuildPhi(t->b, t->i64, "texel_off");
   LLVMValueRef offs[2] = { off, toff64 };
   LLVMAddIncoming(phi, offs, from, 2);
   if (resident) {
      LLVMValueRef rphi = LLVMBuildPhi(t->b, t->i32, "texel_resident");
      LLVMValueRef rs[2] = { one, bit };
      LLVMAddIncoming(rphi, rs, from, 2);
      *resident = rphi;
   }
   if (coords) {
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      for (unsigned i = 0; i < 3; i++) {
         LLVMValueRef cphi = LLVMBuildPhi(t->b, t->i32, "texel_coord");
         LLVMValueRef cs[2] = { coords[i], zero };
         LLVMAddIncoming(cphi, cs, from, 2);
         coords[i] = cphi;
      }
   }
   return phi;
}

/* A private int32[4] in the entry block, zeroed when `zero`. */
static LLVMValueRef
entry_texel_slot(struct vp_tr *t, const char *name, bool zero)
{
   LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
   LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
   if (first)
      LLVMPositionBuilderBefore(t->b, first);
   else
      LLVMPositionBuilderAtEnd(t->b, t->entry);
   LLVMTypeRef ty = LLVMArrayType(t->i32, 4);
   LLVMValueRef slot = LLVMBuildAlloca(t->b, ty, name);
   LLVMSetAlignment(slot, 16);
   if (zero)
      LLVMBuildStore(t->b, LLVMConstNull(ty), slot);
   LLVMPositionBuilderAtEnd(t->b, cur);
   return slot;
}

/* Whether a storage image access goes through a null descriptor (robustness2
 * nullDescriptor), whose base lavapipe clears: NULL when the access cannot
 * (lavapipe marks only those that may ACCESS_MAY_BE_NULL). */
static LLVMValueRef
emit_image_null(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef base)
{
   if (!(nir_intrinsic_access(in) & ACCESS_MAY_BE_NULL))
      return NULL;
   return LLVMBuildICmp(t->b, LLVMIntEQ, base, LLVMConstInt(LLVMTypeOf(base), 0, false),
                        "imgnull");
}

/* Whether a storage image access goes nowhere: through a null descriptor
 * (`null`, from emit_image_null), or, unless lavapipe marks it ACCESS_IN_BOUNDS
 * (a load or atomic with no robustness asked for; never a store to an image,
 * which Vulkan discards outside it regardless), to a texel outside the view --
 * x past the width (elements of a texel buffer), y past the height, the layer
 * past the layer count, the sample past the sample count. NULL when it cannot. A null
 * descriptor's extent is 0, so the bounds catch it as well. */
static LLVMValueRef
emit_image_skip(struct vp_tr *t, nir_intrinsic_instr *in, LLVMValueRef desc, LLVMValueRef null)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   if ((nir_intrinsic_access(in) & ACCESS_IN_BOUNDS) ||
       dim == GLSL_SAMPLER_DIM_SUBPASS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      return null;
   const bool array = nir_intrinsic_image_array(in);
   LLVMValueRef x, y, layer;
   img_texel_coords(t, in, &x, &y, &layer);
   LLVMValueRef hd = img_desc_u32(t, desc, offsetof(struct lp_jit_image, height));
   LLVMValueRef in_b = LLVMBuildICmp(t->b, LLVMIntULT, x,
      img_desc_u32(t, desc, offsetof(struct lp_jit_image, width)), "");
   if (dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_1D)
      in_b = LLVMBuildAnd(t->b, in_b, LLVMBuildICmp(t->b, LLVMIntULT, y,
         LLVMBuildAnd(t->b, hd, LLVMConstInt(t->i32, 0xffff, false), ""), ""), "");
   if (array || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE)
      in_b = LLVMBuildAnd(t->b, in_b, LLVMBuildICmp(t->b, LLVMIntULT, layer,
         LLVMBuildLShr(t->b, hd, LLVMConstInt(t->i32, 16, false), ""), ""), "");
   if (dim == GLSL_SAMPLER_DIM_MS) {
      LLVMValueRef ns = LLVMBuildZExt(t->b, LLVMBuildLoad2(t->b, LLVMInt8TypeInContext(t->ctx),
         LLVMBuildIntToPtr(t->b, LLVMBuildAdd(t->b, desc, LLVMConstInt(LLVMTypeOf(desc),
            offsetof(struct lp_jit_image, num_samples), false), ""), t->ptr, ""),
         "img_samples"), t->i32, "");
      LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
      ns = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, ns, one, ""), ns, one, "");
      in_b = LLVMBuildAnd(t->b, in_b, LLVMBuildICmp(t->b, LLVMIntULT,
         ssa_get(t, in->src[2].ssa->index, 0), ns, ""), "");
   }
   LLVMValueRef oob = LLVMBuildNot(t->b, in_b, "imgoob");
   return null ? LLVMBuildOr(t->b, null, oob, "imgskip") : oob;
}

/* The address an access emit_image_skip drops takes instead of its texel's: a
 * load reads a zeroed texel, a store or an atomic lands in a private word
 * nothing reads. */
static LLVMValueRef
emit_image_skip_addr(struct vp_tr *t, LLVMValueRef skip, LLVMValueRef addr, bool write)
{
   if (!skip)
      return addr;
   LLVMValueRef *slot = write ? &t->null_sink : &t->zero_texel;
   if (!*slot)
      *slot = entry_texel_slot(t, write ? "null_sink" : "zero_texel", !write);
   LLVMValueRef saddr = LLVMBuildPtrToInt(t->b, *slot, LLVMTypeOf(addr), "");
   return LLVMBuildSelect(t->b, skip, saddr, addr, write ? "img_waddr" : "img_raddr");
}

/* The address a sparse load reads: the texel's when it is resident, else a
 * zeroed texel, so a texel on an unbound tile reads as zero whatever was last
 * stored to that tile's host page. */
static LLVMValueRef
emit_image_load_addr(struct vp_tr *t, LLVMValueRef addr, LLVMValueRef resident)
{
   if (!t->zero_texel)
      t->zero_texel = entry_texel_slot(t, "zero_texel", true);
   LLVMValueRef zaddr = LLVMBuildPtrToInt(t->b, t->zero_texel, LLVMTypeOf(addr), "");
   return LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntNE, resident,
                                              LLVMConstInt(t->i32, 0, false), ""),
                          addr, zaddr, "load_addr");
}

/* A store to an image whose format the shader does not know: gfx_image_store_sw
 * encodes the four lanes by the view's VX texel format, the one the descriptor
 * carries for a typeless load. A sparse view's texel is located as for the
 * load. A discarded fragment skips it, as it skips every side effect. */
static void
emit_image_store_typeless(struct vp_tr *t, nir_intrinsic_instr *in)
{
   if (nir_src_bit_size(in->src[3]) != 32) {
      mesa_logw("vortexpipe: typeless image store of %u-bit lanes", nir_src_bit_size(in->src[3]));
      VP_FAIL(t);
      return;
   }
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   LLVMValueRef desc = intr_src(t, in, 0);
   LLVMValueRef addr = emit_desc_base(t, in, desc, true, "imgbase");
   LLVMValueRef null = emit_image_null(t, in, addr);
   LLVMValueRef skip = emit_image_skip(t, in, desc, null);
   if (dim == GLSL_SAMPLER_DIM_MS) {
      LLVMValueRef sample = LLVMBuildZExt(t->b, ssa_get(t, in->src[2].ssa->index, 0),
                                          t->i64, "");
      LLVMValueRef sstride = LLVMBuildZExt(t->b,
         img_desc_u32(t, desc, offsetof(struct lp_jit_image, sample_stride)), t->i64, "");
      addr = LLVMBuildAdd(t->b, addr, LLVMBuildMul(t->b, sample, sstride, ""), "imgaddr");
   }
   LLVMValueRef row = img_desc_u32(t, desc, offsetof(struct lp_jit_image, row_stride));
   LLVMValueRef istride = img_desc_u32(t, desc, offsetof(struct lp_jit_image, img_stride));
   LLVMValueRef fmt = emit_image_typeless_format(t, in, desc);
   if (!fmt)
      return;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef c[3];
   img_texel_coords(t, in, &c[0], &c[1], &c[2]);
   addr = LLVMBuildAdd(t->b, addr, emit_image_texel_off(t, in, desc, 0, c, NULL, skip), "");
   if (skip)
      emit_image_typeless_skip(t, skip, null, &addr, &fmt, true);
   if (t->iptr != t->i64)
      addr = LLVMBuildTrunc(t->b, addr, t->iptr, "");
   LLVMValueRef lanes = tex_i32_scratch(t);
   for (unsigned k = 0; k < 4; k++) {
      LLVMValueRef v = k < nir_src_num_components(in->src[3])
                     ? ssa_get(t, in->src[3].ssa->index, k) : NULL;
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, k, false) };
      LLVMBuildStore(t->b, v ? v : zero,
                     LLVMBuildGEP2(t->b, LLVMArrayType(t->i32, 4), lanes, idx, 2, ""));
   }
   LLVMBasicBlockRef bb_done = NULL;
   if (t->is_fs && t->fs_live) {
      LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
      LLVMBasicBlockRef bb_st = LLVMAppendBasicBlockInContext(t->ctx, fn, "imgst");
      bb_done = LLVMAppendBasicBlockInContext(t->ctx, fn, "imgst_done");
      LLVMValueRef live = LLVMBuildLoad2(t->b, t->i32, t->fs_live, "live.v");
      LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, live, zero, ""), bb_st, bb_done);
      LLVMPositionBuilderAtEnd(t->b, bb_st);
   }
   LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32,
                             t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 8, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_image_store_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_image_store_sw", fty);
   LLVMValueRef a[8] = { LLVMBuildIntToPtr(t->b, addr, t->ptr, ""), row, istride,
                         c[0], c[1], c[2], fmt, lanes };
   LLVMBuildCall2(t->b, fty, fn, a, 8, "");
   if (bb_done) {
      LLVMBuildBr(t->b, bb_done);
      LLVMPositionBuilderAtEnd(t->b, bb_done);
   }
}

/* texelFetch on a 2D array returning floats: the layer selects the slice, the
 * channels come back as gfx_tex_fetch_f32's do. */
static LLVMValueRef
emit_tex_fetch_array_f32(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y,
                         LLVMValueRef layer, LLVMValueRef lod)
{
   LLVMTypeRef params[6] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 6, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_fetch_array_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[6] = { t->fs_texstate, x, y, layer, lod, out };
   emit_tex_words_or(t, "gfx_tex_fetch_words", t->fs_texstate, x, y, layer, lod, NULL, out,
                     fty, fn, a, 6);
   return out;
}

/* textureGather: gfx_tex_gather_f32(&texstate, x, y, comp, layer, one, out) -- the
 * four taps of channel `comp` of the 2x2 footprint at (x,y), base level, in GL
 * gather order, each at the format's own precision: float bits for a float or
 * normalized format, the stored integer for an integer sampler. A plain 2D sampler
 * passes layer 0. */
static void
emit_tex_gather(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef x, LLVMValueRef y,
                LLVMValueRef layer)
{
   /* A NULL `tex` fills the scratch slot only; the caller writes the def. */
   nir_tex_instr *gtex = tex ? tex : t->cur_tex;
   const nir_alu_type base = nir_alu_type_get_base_type(gtex->dest_type);
   const bool is_int = base == nir_type_int || base == nir_type_uint;
   LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 7, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_gather_f32");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_gather_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[7] = { t->fs_texstate, x, y,
                         LLVMConstInt(t->i32, gtex->component, false),
                         layer ? layer : LLVMConstInt(t->i32, 0, false),
                         LLVMConstInt(t->i32, is_int ? 1u : 0x3f800000u, false), out };
   LLVMBuildCall2(t->b, fty, fn, a, 7, "");
   for (unsigned c = 0; tex && c < tex->def.num_components && c < 4; c++) {
      LLVMValueRef idx = LLVMConstInt(t->i32, c, false);
      LLVMValueRef p = LLVMBuildGEP2(t->b, t->i32, out, &idx, 1, "");
      ssa_set(t, tex->def.index, c, LLVMBuildLoad2(t->b, t->i32, p, "gather"));
   }
}

/* textureGather through the TEX unit or the software sampler, per descriptor. The
 * unit returns the chosen channel of its taps as bytes in GL gather order; the
 * view's swizzle picks the channel, and a constant arm is 0 or 1 outright. The
 * unit's formats are 8-bit normalized, so byte/255 is the exact value. */
static void
emit_tex_gather_arms(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef x, LLVMValueRef y,
                     LLVMValueRef layer)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "tg4_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "tg4_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "tg4_merge");
   /* The unit gathers bytes: a wide (half-float) format gathers in software. */
   LLVMValueRef g_wide = vp_compile_tex_fmt()
      ? LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, emit_tex_filter_word(t),
           LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE, false), ""), zero, "tg4_wide")
      : LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 0, false);
   emit_tex_sw_branch(t, LLVMBuildOr(t->b, emit_tex_use_sw(t), g_wide, ""), bb_sw, bb_hw);

   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   emit_tex_gather(t, NULL, x, y, layer);
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   LLVMValueRef map = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, emit_tex_swizzle_word(t),
                    LLVMConstInt(t->i32, 3u * (tex->component & 3u), false), ""),
      LLVMConstInt(t->i32, 7, false), "gmap");
   LLVMValueRef op = LLVMBuildOr(t->b,
      LLVMConstInt(t->i32, 1u << VX_TEX_ARG_GATHER, false),
      LLVMBuildShl(t->b, LLVMBuildAnd(t->b, map, LLVMConstInt(t->i32, 3, false), ""),
                   LLVMConstInt(t->i32, VX_TEX_ARG_GATHER_COMP, false), ""), "");
   if (layer) {
      LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
      LLVMValueRef nl = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "layers");
      LLVMValueRef last = LLVMBuildSub(t->b, nl, LLVMConstInt(t->i32, 1, false), "");
      LLVMValueRef hl = LLVMBuildSelect(t->b,
         LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, nl, zero, ""),
                      LLVMBuildICmp(t->b, LLVMIntUGT, layer, last, ""), ""), last, layer, "");
      op = LLVMBuildOr(t->b, op, LLVMBuildShl(t->b, hl,
         LLVMConstInt(t->i32, VX_TEX_ARG_LAYER_SHIFT, false), ""), "tg4_op");
   }
   LLVMValueRef packed = emit_tex_hw(t, x, y, op);
   LLVMValueRef is_const = LLVMBuildICmp(t->b, LLVMIntUGE, map, LLVMConstInt(t->i32, 4, false), "");
   LLVMValueRef cval = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 5, false), ""),
      LLVMConstInt(t->i32, 0x3f800000u, false), zero, "");
   LLVMValueRef out = tex_f32_scratch(t);
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef byte = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, packed, LLVMConstInt(t->i32, c * 8, false), ""),
         LLVMConstInt(t->i32, 0xff, false), "");
      LLVMValueRef f = LLVMBuildBitCast(t->b, LLVMBuildFMul(t->b,
         LLVMBuildUIToFP(t->b, byte, t->f32, ""), LLVMConstReal(t->f32, 1.0 / 255.0), ""),
         t->i32, "");
      LLVMValueRef ci = LLVMConstInt(t->i32, c, false);
      LLVMBuildStore(t->b, LLVMBuildSelect(t->b, is_const, cval, f, ""),
                     LLVMBuildGEP2(t->b, t->i32, out, &ci, 1, ""));
   }
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   LLVMValueRef slot = tex_f32_scratch(t);
   for (unsigned c = 0; c < tex->def.num_components && c < 4; c++) {
      LLVMValueRef ci = LLVMConstInt(t->i32, c, false);
      ssa_set(t, tex->def.index, c, LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i32, slot, &ci, 1, ""), "gather"));
   }
}

/* Cube textureGather / textureGatherCmp: the direction in coord.xyz, the cube
 * index of a cube array in coord.w; the device picks the face. */
static void
emit_tex_gather_cube(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa,
                     LLVMValueRef cmp)
{
   LLVMValueRef sc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 0), t->f32, "");
   LLVMValueRef tc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 1), t->f32, "");
   LLVMValueRef rc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "");
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef idx = zero;
   if (tex->is_array) {
      LLVMValueRef wf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 3), t->f32, "");
      idx = LLVMBuildFPToSI(t->b,
         LLVMBuildFAdd(t->b, wf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "cubeidx");
      idx = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, idx, zero, ""), zero, idx, "");
   }
   if (tex->is_shadow) {
      LLVMTypeRef params[6] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32 };
      LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 6, false);
      LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_gather_cmp_cube_sw");
      if (!fn)
         fn = vp_lib_fn(t, "gfx_tex_gather_cmp_cube_sw", fty);
      LLVMValueRef ref = cmp ? cmp : ssa_get(t, coord_ssa, tex->is_array ? 4 : 3);
      LLVMValueRef a[6] = { t->fs_texstate, sc, tc, rc, idx, ref };
      LLVMValueRef packed = LLVMBuildCall2(t->b, fty, fn, a, 6, "gathercmp");
      for (unsigned c = 0; c < tex->def.num_components && c < 4; c++) {
         LLVMValueRef hit = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, packed,
            LLVMConstInt(t->i32, 0xffu << (c * 8), false), ""), zero, "");
         ssa_set(t, tex->def.index, c, LLVMBuildSelect(t->b, hit,
            LLVMConstInt(t->i32, 0x3f800000u, false), zero, ""));
      }
      return;
   }
   const nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   const bool is_int = base == nir_type_int || base == nir_type_uint;
   LLVMTypeRef params[8] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 8, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_gather_cube_f32");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_gather_cube_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[8] = { t->fs_texstate, sc, tc, rc, idx,
                         LLVMConstInt(t->i32, tex->component, false),
                         LLVMConstInt(t->i32, is_int ? 1u : 0x3f800000u, false), out };
   LLVMBuildCall2(t->b, fty, fn, a, 8, "");
   for (unsigned c = 0; c < tex->def.num_components && c < 4; c++) {
      LLVMValueRef ci = LLVMConstInt(t->i32, c, false);
      ssa_set(t, tex->def.index, c, LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i32, out, &ci, 1, ""), "gather"));
   }
}

/* textureGatherCmp: compare each of the 2x2 depth taps against ref_bits and
 * return the vec4 of 0/1 results (gfx_tex_gather_cmp_sw packs 0xff/0x00 per tap;
 * the /255 unpack yields 0.0/1.0, matching the colour gather). */
static void
emit_tex_gather_cmp(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef x,
                    LLVMValueRef y, LLVMValueRef ref_bits, LLVMValueRef layer)
{
   unsigned n = layer ? 5 : 4;
   LLVMTypeRef params[5] = { t->ptr, t->i32, t->i32, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, n, false);
   const char *name = layer ? "gfx_tex_gather_cmp_array_sw" : "gfx_tex_gather_cmp_sw";
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, name);
   if (!fn)
      fn = vp_lib_fn(t, name, fty);
   LLVMValueRef a[5] = { t->fs_texstate, x, y, ref_bits, layer };
   LLVMValueRef packed = LLVMBuildCall2(t->b, fty, fn, a, n, "gathercmp");
   for (unsigned c = 0; c < tex->def.num_components && c < 4; c++) {
      LLVMValueRef byte = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, packed, LLVMConstInt(t->i32, c * 8, false), ""),
         LLVMConstInt(t->i32, 0xff, false), "");
      LLVMValueRef f = LLVMBuildFMul(t->b,
         LLVMBuildUIToFP(t->b, byte, t->f32, ""),
         LLVMConstReal(t->f32, 1.0 / 255.0), "");
      ssa_set(t, tex->def.index, c, LLVMBuildBitCast(t->b, f, t->i32, ""));
   }
}

/* ── RTU (ray-tracing unit) ops — ISA v2 window ABI ──────────────────
 * CUSTOM1 (opcode 43). vortex_rt_wtrace (funct3=7, funct2=0) issues one ray:
 * the per-trace config lane-packs into rs1 via wgather, the per-thread ray
 * geometry rides the a0..a7 integer register window (Zfinx). vortex_rt_wait (funct3=7,
 * funct2=1) is a single-op block. vortex_rt_get reads one hit slot post-
 * terminal (GETW, funct3=6 funct2=3, count=1). funct3=6 funct2=0 is cb_ret.
 * Mirrors sw/kernel/include/vx_raytrace.h. */


/* vx_wgather: lane-scatter {self,v1,v2,v3} across 4 lanes of one register
 * (lane0<-self, lane1<-v1, lane2<-v2, lane3<-v3). R4-type, funct3=0, funct2=0;
 * rd is tied in/out (holds self on input, the gathered result on output). */
static LLVMValueRef
emit_vx_wgather(struct vp_tr *t, LLVMValueRef self, LLVMValueRef v1,
                LLVMValueRef v2, LLVMValueRef v3)
{
   /* rd=$0 (tied to the self input, "0" below). The matching/tied input
    * consumes operand index $1, so the three scatter sources v1/v2/v3 are
    * $2/$3/$4 — referencing $1/$2/$3 here would alias the self register and
    * drop v3 (lane3). rs1<-v1(lane1), rs2<-v2(lane2), rs3<-v3(lane3). */
   /* The gather writes every lane of rd, active or not (so the unit reading the
    * packed operand across the warp sees all of it), which would clobber an
    * inactive lane's live value in any allocatable register. x31 is the
    * warp-gather register, withheld from allocation for the whole kernel
    * (vp_compile_vxbin passes -ffixed-x31). */
   const char *s = ".insn r4 43, 0, 0, $0, $2, $3, $4";
   const char *c = "={x31},0,r,r,r";
   LLVMTypeRef args[4] = { t->iptr, t->iptr, t->iptr, t->iptr };
   LLVMTypeRef fnty = LLVMFunctionType(t->iptr, args, 4, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), c, strlen(c),
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[4] = { self, v1, v2, v3 };
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 4, "wgather"));
}

/* vx_rt_get: rd <- hit slot (GETW, funct3=6 funct2=3, count=1; rs2=x1); rs1 =
 * status (scoreboard ordering token so the read stalls until wait's terminal
 * staged the hit). Reads the f32-bit slot into a GP register. */
static LLVMValueRef
emit_vx_rt_get(struct vp_tr *t, unsigned slot, LLVMValueRef status)
{
   char s[48];
   int n = snprintf(s, sizeof s, ".insn r 43, 6, %u, $0, $1, x1",
                    ((slot & 0x1f) << 2) | 3u);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "=r,r", 4,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { status };
   return LLVMBuildCall2(t->b, fnty, ia, a, 1, "rtget");
}

/* vx_rt_trace: rd = handle <- trace(rs1 = lane-packed config; a0..a7 = ray).
 * config = wgather(0, scene, 0, flags|cull): lane1=scene, lane2=payload(0),
 * lane3=flags|cull (the RTU reads rs1 lanes 1/2/3). The config register is XLEN
 * wide, so the scene address reaches the RTU whole on rv64. The eight ray floats
 * are bound to a0..a7 (x10..x17; Zfinx has no f registers) — read by HW
 * convention, like the tensor unit's fragment window; the encoding itself only
 * names rd/rs1, so the window operands ride the operand list unreferenced. The
 * RTU reads each as the 32-bit pattern of the float (the low word on rv64), and
 * SSA values are i32 bit-patterns already. The handle is early-clobber: its
 * beat writes it before the later beats read the ray, so it must not land in
 * a0..a7 (vx_raytrace.h). */
static LLVMValueRef
emit_vx_rt_wtrace(struct vp_tr *t, LLVMValueRef scene, LLVMValueRef flags_cull,
                  LLVMValueRef ray[8])
{
   LLVMValueRef z   = LLVMConstInt(t->iptr, 0, false);
   LLVMValueRef sc  = LLVMBuildIntCast2(t->b, scene, t->iptr, false, "");
   LLVMValueRef fc  = LLVMBuildIntCast2(t->b, flags_cull, t->iptr, false, "");
   LLVMValueRef cfg = emit_vx_wgather(t, z, sc, z, fc);

   const char *s = ".insn r 43, 7, 0, $0, $1, x0";
   /* cfg is read straight from the gather register: a copy elsewhere would be
    * written on active lanes only, leaving the packed lanes the RTU reads stale. */
   const char *c = "=&r,{x31},{x10},{x11},{x12},{x13},{x14},{x15},{x16},{x17}";
   LLVMTypeRef args[9];
   args[0] = t->iptr;                             /* cfg (rs1) */
   for (int i = 0; i < 8; i++) args[1 + i] = t->i32;  /* a0..a7 */
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 9, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), c, strlen(c),
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[9];
   a[0] = cfg;
   for (int i = 0; i < 8; i++)
      a[1 + i] = LLVMBuildBitCast(t->b, ray[i], t->i32, "");
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 9, "rttrace"));
}

/* vx_rt_wtrace_pl: as vx_rt_wtrace, for a trace whose scene, flags or cull mask
 * may differ between lanes: each lane's flags|cull rides rs2 and its scene rs3
 * (funct3=7, funct2=2, R4-type), at the cost of two more bus beats. rs1 would
 * carry only the payload pointer, which is 0 here, so it is x0. */
static LLVMValueRef
emit_vx_rt_wtrace_pl(struct vp_tr *t, LLVMValueRef scene, LLVMValueRef flags_cull,
                     LLVMValueRef ray[8])
{
   const char *s = ".insn r4 43, 7, 2, $0, x0, $1, $2";
   const char *c = "=&r,r,r,{x10},{x11},{x12},{x13},{x14},{x15},{x16},{x17}";
   LLVMTypeRef args[10];
   args[0] = t->iptr;                             /* flags|cull (rs2) */
   args[1] = t->iptr;                             /* scene (rs3) */
   for (int i = 0; i < 8; i++) args[2 + i] = t->i32;  /* a0..a7 */
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 10, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), c, strlen(c),
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[10];
   a[0] = LLVMBuildIntCast2(t->b, flags_cull, t->iptr, false, "");
   a[1] = LLVMBuildIntCast2(t->b, scene, t->iptr, false, "");
   for (int i = 0; i < 8; i++)
      a[2 + i] = LLVMBuildBitCast(t->b, ray[i], t->i32, "");
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 10, "rttrace_pl"));
}

/* vx_rt_wait: rd = status <- wait(rs1 = handle). Single-op block (funct3=7,
 * funct2=1); it parks/revives like the regfile WAIT so it survives a callback
 * trap. The hit-window reads (vortex_rt_get/GETW) chain on the returned status. */
static LLVMValueRef
emit_vx_rt_wait(struct vp_tr *t, LLVMValueRef handle)
{
   const char *s = ".insn r 43, 7, 1, $0, $1, x0";
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "=r,r", 4,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { handle };
   return vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 1, "rtwait"));
}

/* vx_rt_cb_ret: release the parked context with rs1 = action. No result. */
static void
emit_vx_rt_cb_ret(struct vp_tr *t, LLVMValueRef action)
{
   const char *s = ".insn r 43, 6, 0, x0, $0, x0";
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "r", 1,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { action };
   vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 1, ""));
}

/* CONTINUE: resume traversal for the candidate this lane was handed, with its
 * verdict in rs1, the hit distance in the FP operand and the attribute in rs3.
 * An any-hit lane computes no distance of its own and passes the candidate's
 * back. No result — the next vx_rt_wait on the handle collects the response. */
static void
emit_vx_rt_continue(struct vp_tr *t, LLVMValueRef action, LLVMValueRef tval,
                    LLVMValueRef attr)
{
   const char *s = ".insn r4 43, 6, 0, x0, $0, $1, $2";
   LLVMTypeRef args[3] = { t->i32, t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), args, 3, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "r,r,r", 5,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   /* The FP operand is an x register under Zfinx and the RTU reads the
    * float's 32-bit pattern, so a distance passes as its bits. */
   if (LLVMTypeOf(tval) != t->i32)
      tval = LLVMBuildBitCast(t->b, tval, t->i32, "rtcont_t");
   LLVMValueRef a[3] = { action, tval, attr };
   vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, a, 3, ""));
}

/* Load the resident TEX descriptor's filter word (fs_texstate). */
static LLVMValueRef
emit_tex_filter_word(struct vp_tr *t)
{
   LLVMValueRef off = LLVMConstInt(t->i32,
      offsetof(gfx_sw_texstate_t, filter), false);
   LLVMValueRef p = LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off, 1, "filter_p");
   return LLVMBuildLoad2(t->b, t->i32, p, "filter");
}

/* The bound view's component swizzle word (gfx_sw_texstate_t.swizzle):
 * r | g<<3 | b<<6 | a<<9, each field a PIPE_SWIZZLE_* (0..3 = R/G/B/A source
 * channel, 4 = 0.0, 5 = 1.0). Identity packs to 1672. */
static LLVMValueRef
emit_tex_swizzle_word(struct vp_tr *t)
{
   LLVMValueRef off = LLVMConstInt(t->i32,
      offsetof(gfx_sw_texstate_t, swizzle), false);
   LLVMValueRef p = LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off, 1, "swz_p");
   return LLVMBuildLoad2(t->b, t->i32, p, "swizzle");
}

/* Read the sampler's LOD bias (signed Q(VX_TEX_LOD_FRAC_BITS)) from texstate. */
static LLVMValueRef
emit_tex_lod_bias(struct vp_tr *t)
{
   LLVMValueRef o = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, lod_bias), false);
   return LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o, 1, ""), "lod_bias");
}

/* Clamp a signed Q(VX_TEX_LOD_FRAC_BITS) λ to the sampler's [min_lod, max_lod].
 * Default sampler (min_lod=0, max_lod=LOD_MAX) makes this the identity for a
 * minified λ and pins magnified/uniform λ (<0) to level 0. */
static LLVMValueRef
emit_tex_lod_clamp(struct vp_tr *t, LLVMValueRef lam)
{
   LLVMValueRef o_min = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, min_lod), false);
   LLVMValueRef o_max = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, max_lod), false);
   LLVMValueRef vmin = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_min, 1, ""), "min_lod");
   LLVMValueRef vmax = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_max, 1, ""), "max_lod");
   lam = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, lam, vmin, ""), vmin, lam, "");
   lam = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, lam, vmax, ""), vmax, lam, "");
   return lam;
}

/* A per-lane float select done on the bits: the FP select pseudo expands into a
 * branch, which a divergent condition cannot take. */
static LLVMValueRef
emit_fsel(struct vp_tr *t, LLVMValueRef cond, LLVMValueRef a, LLVMValueRef b,
          const char *name)
{
   return LLVMBuildBitCast(t->b,
      LLVMBuildSelect(t->b, cond, LLVMBuildBitCast(t->b, a, t->i32, ""),
                      LLVMBuildBitCast(t->b, b, t->i32, ""), ""), t->f32, name);
}

/* log2 of a positive float: the exponent field, plus the mantissa's log2 from a
 * cubic fit (error about 1e-4) -- well inside the LOD tolerances, which a linear
 * mantissa misses. Zero gives a large negative value. */
static LLVMValueRef
emit_log2_f(struct vp_tr *t, LLVMValueRef x)
{
   LLVMValueRef bits = LLVMBuildBitCast(t->b, x, t->i32, "");
   LLVMValueRef e = LLVMBuildSub(t->b,
      LLVMBuildLShr(t->b, bits, LLVMConstInt(t->i32, 23, false), ""),
      LLVMConstInt(t->i32, 127, false), "");
   LLVMValueRef mb = LLVMBuildOr(t->b,
      LLVMBuildAnd(t->b, bits, LLVMConstInt(t->i32, 0x007fffff, false), ""),
      LLVMConstInt(t->i32, 0x3f800000, false), "");
   LLVMValueRef m = LLVMBuildFSub(t->b, LLVMBuildBitCast(t->b, mb, t->f32, ""),
                                  LLVMConstReal(t->f32, 1.0), "m");
   LLVMValueRef poly = LLVMBuildFAdd(t->b, LLVMConstReal(t->f32, -0.71814525),
      LLVMBuildFMul(t->b, m, LLVMConstReal(t->f32, 0.27560692), ""), "");
   poly = LLVMBuildFAdd(t->b, LLVMConstReal(t->f32, 1.44254843),
                        LLVMBuildFMul(t->b, m, poly, ""), "");
   poly = LLVMBuildFMul(t->b, m, poly, "log2m");
   LLVMValueRef l = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, e, t->f32, ""), poly, "log2");
   return emit_fsel(t,
      LLVMBuildFCmp(t->b, LLVMRealOGT, x, LLVMConstReal(t->f32, 0.0), ""),
      l, LLVMConstReal(t->f32, -64.0), "");
}

/* Horner step acc * x + c in f32. */
static LLVMValueRef
emit_horner_f32(struct vp_tr *t, LLVMValueRef acc, LLVMValueRef x, double c)
{
   return LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b, acc, x, ""), LLVMConstReal(t->f32, c), "");
}

/* exp2 of an f32, inline. The device has no D extension, so the libm exp2f
 * (and powf, log2f) the backend would call runs its double arithmetic in
 * software: hundreds of times the cost of the polynomial below. Cephes exp2f:
 * x = i + f with i = round(x), f in [-0.5, 0.5]; 2^f = 1 + f P(f) (degree 6,
 * relative error about 1.7e-7, within Vulkan's 3 + 2|x| ULP); 2^i is applied as
 * two exponent-field scales so that i = 128 still overflows to +Inf and i down
 * to -150 underflows through the denormals. NaN returns NaN. */
static LLVMValueRef
emit_exp2_f32(struct vp_tr *t, LLVMValueRef x)
{
   LLVMValueRef nan = LLVMBuildFCmp(t->b, LLVMRealUNO, x, x, "e2nan");
   /* Clamp to [-150, 128]; a NaN takes 0 so the integer conversions stay defined. */
   LLVMValueRef xc = emit_fsel(t, nan, LLVMConstReal(t->f32, 0.0), x, "");
   xc = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, xc, LLVMConstReal(t->f32, 128.0), ""),
                  LLVMConstReal(t->f32, 128.0), xc, "");
   xc = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, xc, LLVMConstReal(t->f32, -150.0), ""),
                  LLVMConstReal(t->f32, -150.0), xc, "e2x");
   LLVMValueRef fi = emit_ffloor(t, LLVMBuildFAdd(t->b, xc, LLVMConstReal(t->f32, 0.5), ""), 32);
   LLVMValueRef i = LLVMBuildFPToSI(t->b, fi, t->i32, "e2i");
   LLVMValueRef f = LLVMBuildFSub(t->b, xc, fi, "e2f");
   LLVMValueRef p = LLVMConstReal(t->f32, 1.535336188319500E-004);
   p = emit_horner_f32(t, p, f, 1.339887440266574E-003);
   p = emit_horner_f32(t, p, f, 9.618437357674640E-003);
   p = emit_horner_f32(t, p, f, 5.550332471162809E-002);
   p = emit_horner_f32(t, p, f, 2.402264791363012E-001);
   p = emit_horner_f32(t, p, f, 6.931472028550421E-001);
   LLVMValueRef r = LLVMBuildFAdd(t->b, LLVMConstReal(t->f32, 1.0),
                                  LLVMBuildFMul(t->b, p, f, ""), "e2r");
   LLVMValueRef i1 = LLVMBuildAShr(t->b, i, LLVMConstInt(t->i32, 1, false), "");
   LLVMValueRef i2 = LLVMBuildSub(t->b, i, i1, "");
   LLVMValueRef s1 = LLVMBuildBitCast(t->b, LLVMBuildShl(t->b,
      LLVMBuildAdd(t->b, i1, LLVMConstInt(t->i32, 127, false), ""), LLVMConstInt(t->i32, 23, false), ""),
      t->f32, "");
   LLVMValueRef s2 = LLVMBuildBitCast(t->b, LLVMBuildShl(t->b,
      LLVMBuildAdd(t->b, i2, LLVMConstInt(t->i32, 127, false), ""), LLVMConstInt(t->i32, 23, false), ""),
      t->f32, "");
   r = LLVMBuildFMul(t->b, LLVMBuildFMul(t->b, r, s1, ""), s2, "exp2");
   return emit_fsel(t, nan, x, r, "exp2n");
}

/* log2 of an f32, inline (see emit_exp2_f32 for why). Cephes log2f: x = m 2^e
 * with m in [sqrt(1/2), sqrt(2)); z = m - 1; ln(m) = z - z^2/2 + z^3 P(z)
 * (degree 8); log2 = e + z + y + (z + y) (log2(e) - 1), summed small terms
 * first. Error below 1 ULP outside [0.5, 2] and below 1e-7 absolute inside
 * (Vulkan: 3 ULP, 2^-21). Zero and denormals give -Inf, negatives NaN, +Inf
 * +Inf, NaN NaN. */
static LLVMValueRef
emit_log2_f32(struct vp_tr *t, LLVMValueRef x)
{
   LLVMValueRef bits = LLVMBuildBitCast(t->b, x, t->i32, "");
   LLVMValueRef ef = LLVMBuildLShr(t->b, bits, LLVMConstInt(t->i32, 23, false), "");
   LLVMValueRef e = LLVMBuildSub(t->b, LLVMBuildAnd(t->b, ef, LLVMConstInt(t->i32, 0xff, false), ""),
                                 LLVMConstInt(t->i32, 127, false), "");
   LLVMValueRef m = LLVMBuildBitCast(t->b, LLVMBuildOr(t->b,
      LLVMBuildAnd(t->b, bits, LLVMConstInt(t->i32, 0x007fffff, false), ""),
      LLVMConstInt(t->i32, 0x3f800000, false), ""), t->f32, "l2m");
   LLVMValueRef big = LLVMBuildFCmp(t->b, LLVMRealOGT, m, LLVMConstReal(t->f32, 1.41421356237), "");
   m = emit_fsel(t, big, LLVMBuildFMul(t->b, m, LLVMConstReal(t->f32, 0.5), ""), m, "");
   e = LLVMBuildAdd(t->b, e, LLVMBuildZExt(t->b, big, t->i32, ""), "l2e");
   LLVMValueRef z = LLVMBuildFSub(t->b, m, LLVMConstReal(t->f32, 1.0), "l2z");
   LLVMValueRef z2 = LLVMBuildFMul(t->b, z, z, "");
   LLVMValueRef p = LLVMConstReal(t->f32, 7.0376836292E-2);
   p = emit_horner_f32(t, p, z, -1.1514610310E-1);
   p = emit_horner_f32(t, p, z, 1.1676998740E-1);
   p = emit_horner_f32(t, p, z, -1.2420140846E-1);
   p = emit_horner_f32(t, p, z, 1.4249322787E-1);
   p = emit_horner_f32(t, p, z, -1.6668057665E-1);
   p = emit_horner_f32(t, p, z, 2.0000714765E-1);
   p = emit_horner_f32(t, p, z, -2.4999993993E-1);
   p = emit_horner_f32(t, p, z, 3.3333331174E-1);
   LLVMValueRef y = LLVMBuildFMul(t->b, LLVMBuildFMul(t->b, z, z2, ""), p, "");
   y = LLVMBuildFAdd(t->b, y, LLVMBuildFMul(t->b, LLVMConstReal(t->f32, -0.5), z2, ""), "l2y");
   const double log2ea = 0.44269504088896340736; /* log2(e) - 1 */
   LLVMValueRef r = LLVMBuildFMul(t->b, y, LLVMConstReal(t->f32, log2ea), "");
   r = LLVMBuildFAdd(t->b, r, LLVMBuildFMul(t->b, z, LLVMConstReal(t->f32, log2ea), ""), "");
   r = LLVMBuildFAdd(t->b, r, y, "");
   r = LLVMBuildFAdd(t->b, r, z, "");
   r = LLVMBuildFAdd(t->b, r, LLVMBuildSIToFP(t->b, e, t->f32, ""), "log2");
   /* Specials, on the bits: exponent field 0 (zero, denormal) -> -Inf; sign set
    * (below -0) -> NaN; exponent 0xff -> the input itself (+Inf, NaN; -Inf and
    * negative NaN already took the sign rule). */
   LLVMValueRef expf = LLVMBuildAnd(t->b, ef, LLVMConstInt(t->i32, 0xff, false), "");
   LLVMValueRef zero = LLVMBuildICmp(t->b, LLVMIntEQ, expf, LLVMConstInt(t->i32, 0, false), "");
   LLVMValueRef inf_nan = LLVMBuildICmp(t->b, LLVMIntEQ, expf, LLVMConstInt(t->i32, 0xff, false), "");
   LLVMValueRef neg = LLVMBuildICmp(t->b, LLVMIntSLT, bits, LLVMConstInt(t->i32, 0, false), "");
   r = emit_fsel(t, inf_nan, x, r, "");
   r = emit_fsel(t, zero, LLVMConstReal(t->f32, -INFINITY), r, "");
   LLVMValueRef negnz = LLVMBuildAnd(t->b, neg, LLVMBuildNot(t->b, zero, ""), "");
   return emit_fsel(t, negnz, LLVMConstReal(t->f32, NAN), r, "log2s");
}

/* Fused a * b + c in f32 (fmadd.s / fnmsub.s). */
static LLVMValueRef
emit_fma_f32(struct vp_tr *t, LLVMValueRef a, LLVMValueRef b, LLVMValueRef c)
{
   LLVMValueRef args[3] = { a, b, c };
   return emit_fnary_intrin(t, "fma", args, 3, 32);
}

/* sin (cosine = false) or cos of an f32, inline. The libm sinf/cosf the backend
 * would call evaluate in double (__sindf, __cosdf, __rem_pio2f and, for large
 * arguments, __rem_pio2_large/scalbn/floor), which a core without D runs through
 * the soft-float __adddf3/__muldf3: thousands of instructions per call.
 *
 * Range reduction (Cody-Waite, fused): j = rne(x 2/pi) by the 1.5 * 2^23 rounding
 * constant (exact for |x 2/pi| <= 2^22), r = (x - j P1) - j P2 with pi/2 = P1 + P2
 * - 1.7e-15 (P1 = pi/2 rounded down to f32, so P2 > 0 and the reduction keeps the
 * sign of -0). Each fused step rounds once, so r carries an absolute error of a few
 * 1e-8 for every |x| <= 2^22. Then Cephes' sinf/cosf polynomials in z = r^2:
 * sin r = r (1 + z S(z)), cos r = 1 - z/2 + z^2 C(z); the quadrant j mod 4 picks sin
 * or cos and the sign.
 *
 * A float32 model of this exact sequence over every float with |x| <= 2^22, against
 * double sin/cos: absolute error <= 9.3e-8 for |x| <= 8192, [-pi, pi] included
 * (Vulkan: 2^-11 = 4.9e-4), and <= 3.2e-6 up to 2^22 (CTS outside [-pi, pi]:
 * |x| 2^-12). |x| > 2^22, where adjacent floats lie at least 0.5 rad apart, saturates
 * to +-2^22, so every finite argument returns a value in [-1, 1]; +-Inf and NaN
 * return NaN (z takes x - x); sin(-0) = -0. */
static LLVMValueRef
emit_sincos_f32(struct vp_tr *t, LLVMValueRef x, bool cosine)
{
#define SC_F(v) LLVMConstReal(t->f32, (v))
   LLVMValueRef g = LLVMBuildFSub(t->b, x, x, "sc_g");
   LLVMValueRef xc = emit_fminmax(t, false, emit_fminmax(t, true, x, SC_F(-4194304.0), 32),
                                  SC_F(4194304.0), 32);
   LLVMValueRef j = LLVMBuildFMul(t->b, xc, SC_F(0.636619772367581343), "");
   j = LLVMBuildFSub(t->b, LLVMBuildFAdd(t->b, j, SC_F(12582912.0), ""), SC_F(12582912.0), "sc_j");
   LLVMValueRef q = LLVMBuildFPToSI(t->b, j, t->i32, "sc_q");
   LLVMValueRef nj = LLVMBuildFNeg(t->b, j, "");
   LLVMValueRef r = emit_fma_f32(t, nj, SC_F(1.57079625129699707031), xc);
   r = emit_fma_f32(t, nj, SC_F(7.54978995489188216e-8), r);
   LLVMValueRef z = emit_fma_f32(t, r, r, g);
   LLVMValueRef ps = emit_fma_f32(t, z, SC_F(-1.9515295891E-4), SC_F(8.3321608736E-3));
   ps = emit_fma_f32(t, ps, z, SC_F(-1.6666654611E-1));
   LLVMValueRef s = LLVMBuildFMul(t->b, r, emit_fma_f32(t, z, ps, SC_F(1.0)), "sc_s");
   LLVMValueRef pc = emit_fma_f32(t, z, SC_F(2.443315711809948E-5), SC_F(-1.388731625493765E-3));
   pc = emit_fma_f32(t, pc, z, SC_F(4.166664568298827E-2));
   LLVMValueRef c = emit_fma_f32(t, LLVMBuildFMul(t->b, z, z, ""), pc,
                                 emit_fma_f32(t, SC_F(-0.5), z, SC_F(1.0)));
#undef SC_F
   LLVMValueRef n = LLVMBuildAdd(t->b, q, LLVMConstInt(t->i32, cosine, false), "");
   LLVMValueRef swap = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, n, LLVMConstInt(t->i32, 1, false), ""), LLVMConstInt(t->i32, 0, false), "");
   LLVMValueRef v = LLVMBuildSelect(t->b, swap, LLVMBuildBitCast(t->b, c, t->i32, ""),
                                    LLVMBuildBitCast(t->b, s, t->i32, ""), "");
   LLVMValueRef sgn = LLVMBuildShl(t->b, LLVMBuildAnd(t->b, n, LLVMConstInt(t->i32, 2, false), ""),
                                   LLVMConstInt(t->i32, 30, false), "");
   return LLVMBuildBitCast(t->b, LLVMBuildXor(t->b, v, sgn, ""), t->f32, cosine ? "cos" : "sin");
}

static void
emit_tex_mip0_dims(struct vp_tr *t, LLVMValueRef *out_w, LLVMValueRef *out_h);

/* A normalized coordinate as the samplers' S.FXD_FRAC fixed point, folded into the
 * fixed range by its axis's wrap (0 = u, 1 = v, 2 = w) without changing what it
 * samples: repeat and mirror both repeat every 2, so the coordinate keeps its
 * value modulo 2; clamp and border read the edge or the border past [0, 1], so it
 * is clamped to [-2, 3]. Neighbouring lanes may fold differently, so a derivative
 * must be taken before the fold, never from its result. */
static LLVMValueRef
emit_tex_coord_fx(struct vp_tr *t, LLVMValueRef f, unsigned axis)
{
   const size_t woff = axis == 2 ? offsetof(gfx_sw_texstate_t, wrap_w)
                                 : offsetof(gfx_sw_texstate_t, wrap);
   LLVMValueRef o = LLVMConstInt(t->i32, woff, false);
   LLVMValueRef wrap = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o, 1, ""), "wrap");
   if (axis == 1)
      wrap = LLVMBuildLShr(t->b, wrap, LLVMConstInt(t->i32, 16, false), "");
   wrap = LLVMBuildAnd(t->b, wrap, LLVMConstInt(t->i32, 0xffff, false), "");
   LLVMValueRef periodic = LLVMBuildOr(t->b,
      LLVMBuildICmp(t->b, LLVMIntEQ, wrap, LLVMConstInt(t->i32, VX_TEX_WRAP_REPEAT, false), ""),
      LLVMBuildICmp(t->b, LLVMIntEQ, wrap, LLVMConstInt(t->i32, VX_TEX_WRAP_MIRROR, false), ""),
      "periodic");
   /* Past 2^24 a float holds only even integers, which fold to 0 anyway; bounding
    * it keeps the conversions below in range. */
   LLVMValueRef big = LLVMConstReal(t->f32, 16777216.0);
   if (t->tex_desc_mode && t->iptr == t->i64) {
      /* No fold at XLEN 64. The unit (VX_tex_addr) and the SW sampler
       * (tex_axis_taps) wrap any S.FXD_FRAC value themselves: repeat keeps the
       * fraction bits, mirror the fraction and bit FXD_FRAC, clamp/border
       * saturate to [-1, 2). So the coordinate only has to be converted:
       * floor(f * 2^FXD_FRAC) through a 64-bit integer (fcvt.l.s, rdn), whose
       * low 32 bits keep the fraction and parity bits for any |f| <= 2^24
       * (past 2^24 every float is an even integer, 0 mod 2: the bound keeps the
       * conversion exact). A clamp/border axis is bounded to [-2, 3] as the
       * fold bounds it. The bounds are uniform per descriptor (CSE'd across
       * samples). Against the fold the result differs only for a negative
       * clamp-axis coordinate, by one 2^-FXD_FRAC unit (floor, not truncation,
       * as the unit's own texel addressing rounds). */
      LLVMValueRef pf = LLVMBuildUIToFP(t->b, periodic, t->f32, "periodic_f");
      LLVMValueRef lo = LLVMBuildFSub(t->b, LLVMConstReal(t->f32, -2.0),
         LLVMBuildFMul(t->b, pf, LLVMConstReal(t->f32, 16777214.0), ""), "fx_lo");
      LLVMValueRef hi = LLVMBuildFAdd(t->b, LLVMConstReal(t->f32, 3.0),
         LLVMBuildFMul(t->b, pf, LLVMConstReal(t->f32, 16777213.0), ""), "fx_hi");
      LLVMValueRef g = emit_fminmax(t, true, emit_fminmax(t, false, f, hi, 32), lo, 32);
      LLVMValueRef x = LLVMBuildFMul(t->b, g,
         LLVMConstReal(t->f32, (double)(1u << VP_TEX_FXD_FRAC)), "");
      LLVMValueRef xi = LLVMBuildFPToSI(t->b, emit_funary_intrin(t, "floor", x, 32), t->i64, "");
      return LLVMBuildTrunc(t->b, xi, t->i32, "coord_fx");
   }
   if (t->tex_desc_mode) {
      /* The same fold without a float select: LLVM turns emit_fsel's bit select
       * back into an FP select, which RISC-V lowers to a branch diamond (a
       * vx_split/vx_join pair per select under the divergence pass). Clamps are
       * fmin/fmax; the r < 0 fix and the periodic choice are exact arithmetic on
       * a 0/1 float (0 * x = 0 and x + 0 = x for the finite values here). */
      LLVMValueRef fbf = emit_fminmax(t, true, emit_fminmax(t, false, f, big, 32),
                                      LLVMBuildFNeg(t->b, big, ""), 32);
      LLVMValueRef ht = LLVMBuildSIToFP(t->b, LLVMBuildFPToSI(t->b,
         LLVMBuildFMul(t->b, fbf, LLVMConstReal(t->f32, 0.5), ""), t->i32, ""), t->f32, "");
      LLVMValueRef rf = LLVMBuildFSub(t->b, fbf,
         LLVMBuildFMul(t->b, ht, LLVMConstReal(t->f32, 2.0), ""), "fold");
      LLVMValueRef neg = LLVMBuildUIToFP(t->b,
         LLVMBuildFCmp(t->b, LLVMRealOLT, rf, LLVMConstReal(t->f32, 0.0), ""), t->f32, "");
      rf = LLVMBuildFAdd(t->b, rf, LLVMBuildFMul(t->b, neg, LLVMConstReal(t->f32, 2.0), ""), "");
      LLVMValueRef cf = emit_fminmax(t, true, emit_fminmax(t, false, fbf,
         LLVMConstReal(t->f32, 3.0), 32), LLVMConstReal(t->f32, -2.0), 32);
      LLVMValueRef pf = LLVMBuildUIToFP(t->b, periodic, t->f32, "periodic_f");
      LLVMValueRef gf = LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b, pf, rf, ""),
         LLVMBuildFMul(t->b, LLVMBuildFSub(t->b, LLVMConstReal(t->f32, 1.0), pf, ""), cf, ""),
         "folded");
      return LLVMBuildFPToSI(t->b,
         LLVMBuildFMul(t->b, gf, LLVMConstReal(t->f32, (double)(1u << VP_TEX_FXD_FRAC)), ""),
         t->i32, "coord_fx");
   }
   LLVMValueRef fb = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, f, big, ""), big, f, "");
   fb = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, fb, LLVMBuildFNeg(t->b, big, ""), ""),
                  LLVMBuildFNeg(t->b, big, ""), fb, "");
   LLVMValueRef half_t = LLVMBuildSIToFP(t->b, LLVMBuildFPToSI(t->b,
      LLVMBuildFMul(t->b, fb, LLVMConstReal(t->f32, 0.5), ""), t->i32, ""), t->f32, "");
   LLVMValueRef r = LLVMBuildFSub(t->b, fb,
      LLVMBuildFMul(t->b, half_t, LLVMConstReal(t->f32, 2.0), ""), "fold");
   r = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, r, LLVMConstReal(t->f32, 0.0), ""),
                 LLVMBuildFAdd(t->b, r, LLVMConstReal(t->f32, 2.0), ""), r, "");
   LLVMValueRef c = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, fb, LLVMConstReal(t->f32, -2.0), ""),
                              LLVMConstReal(t->f32, -2.0), fb, "");
   c = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, c, LLVMConstReal(t->f32, 3.0), ""),
                 LLVMConstReal(t->f32, 3.0), c, "");
   LLVMValueRef g = emit_fsel(t, periodic, r, c, "folded");
   return LLVMBuildFPToSI(t->b,
      LLVMBuildFMul(t->b, g, LLVMConstReal(t->f32, (double)(1u << VP_TEX_FXD_FRAC)), ""),
      t->i32, "coord_fx");
}

/* The base-level dimensions of the bound view as floats, the real (NPOT-aware)
 * width and height and, for 3D, the slice count. */
static void
emit_tex_dims_f(struct vp_tr *t, LLVMValueRef dims[3])
{
   LLVMValueRef w0, h0;
   emit_tex_mip0_dims(t, &w0, &h0);
   LLVMValueRef off_d = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
   LLVMValueRef d0 = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_d, 1, ""), "tdepth");
   dims[0] = LLVMBuildUIToFP(t->b, w0, t->f32, "");
   dims[1] = LLVMBuildUIToFP(t->b, h0, t->f32, "");
   dims[2] = LLVMBuildUIToFP(t->b, d0, t->f32, "");
}

/* Implicit λ from the quad's derivatives of `n` float coordinates, each scaled to
 * texels by dims[c]: log2 of the larger of the two screen directions' gradient
 * lengths. The neighbours arrive through the quad-scoped SHFL, so the whole quad
 * must be active. */
static LLVMValueRef
emit_tex_lambda_coords(struct vp_tr *t, unsigned n, LLVMValueRef c[3], LLVMValueRef dims[3])
{
   LLVMValueRef bc[2] = {
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 1, false),
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 2, false),
   };
   LLVMValueRef len2[2];
   for (unsigned dir = 0; dir < 2; dir++) {
      len2[dir] = LLVMConstReal(t->f32, 0.0);
      for (unsigned k = 0; k < n; k++) {
         /* textureGrad: the op's own gradient (n <= 2 for the 1D/2D txd kept) */
         LLVMValueRef dd = (t->tex_has_grad && k < 2) ? t->tex_grad[dir][k] : NULL;
         if (!dd) {
            LLVMValueRef nb = LLVMBuildBitCast(t->b,
               emit_shfl(t, 6, LLVMBuildBitCast(t->b, c[k], t->i32, ""), bc[dir]), t->f32, "");
            dd = LLVMBuildFSub(t->b, nb, c[k], "");
         }
         LLVMValueRef d = LLVMBuildFMul(t->b, dd, dims[k], "");
         len2[dir] = LLVMBuildFAdd(t->b, len2[dir], LLVMBuildFMul(t->b, d, d, ""), "");
      }
   }
   LLVMValueRef rho2 = emit_fsel(t,
      LLVMBuildFCmp(t->b, LLVMRealOGT, len2[0], len2[1], ""), len2[0], len2[1], "rho2");
   return LLVMBuildFMul(t->b, emit_log2_f(t, rho2), LLVMConstReal(t->f32, 0.5), "lambda_f");
}

static void
emit_tex_resolve_lod_for(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa,
                         LLVMValueRef lod_bits, LLVMValueRef bias_q8,
                         LLVMValueRef *out_lod, LLVMValueRef *out_filter);
static void
emit_tex_resolve_lambda(struct vp_tr *t, LLVMValueRef lam_q, LLVMValueRef *out_lod,
                        LLVMValueRef *out_filter);

/* VORTEXPIPE_TEX_ANISO_FAULT: a deliberate anisotropic-filtering bug, for the
 * negative controls of tests/vulkan/tex_aniso_ff and tex_aniso only (CI runs them
 * as expect_fail cases); unset in any real use. The composition faults (offset,
 * isolod, droplast, noscale) break only the TEX route, so the test's comparison
 * against the software route must catch them; the footprint faults (n_minus,
 * n_plus, axis, lod_plus, lod_minus) break both routes alike and only an absolute
 * oracle can. */
enum vp_aniso_fault {
   VP_ANISO_FAULT_NONE,
   VP_ANISO_FAULT_OFFSET,      /* probes at (2k - N) / 2N instead of (2k + 1 - N) / 2N */
   VP_ANISO_FAULT_ISOLOD,      /* probes at the isotropic level, not Pmax / N's */
   VP_ANISO_FAULT_DROPLAST,    /* the last probe left out of the sum */
   VP_ANISO_FAULT_NOSCALE,     /* the sum not scaled by 1/N */
   VP_ANISO_FAULT_N_MINUS,     /* N one less (at least 1) */
   VP_ANISO_FAULT_N_PLUS,      /* N one more (at most 16) */
   VP_ANISO_FAULT_AXIS,        /* probes along the minor axis */
   VP_ANISO_FAULT_LOD_PLUS,    /* lambda one level up */
   VP_ANISO_FAULT_LOD_MINUS,   /* lambda one level down */
};

static enum vp_aniso_fault
vp_aniso_fault(void)
{
   static const char *const names[] = {
      "none", "offset", "isolod", "droplast", "noscale", "n_minus", "n_plus", "axis",
      "lod_plus", "lod_minus",
   };
   static int fault = -1;
   if (fault < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_ANISO_FAULT");
      int f = VP_ANISO_FAULT_NONE;
      for (unsigned k = 1; e && k < ARRAY_SIZE(names); k++)
         if (!strcmp(e, names[k]))
            f = (int)k;
      if (f != VP_ANISO_FAULT_NONE)
         mesa_logw("vortexpipe: VORTEXPIPE_TEX_ANISO_FAULT=%s: anisotropic filtering is "
                   "deliberately wrong (negative control)", e);
      fault = f;
   }
   return (enum vp_aniso_fault)fault;
}

/* Bound of the anisotropic major axis in S.FXD_FRAC units: 64 normalized units, so
 * the probe offsets (under half the axis) stay far inside 32 bits and the probe
 * coordinate arithmetic of every route has one defined domain. */
#define VP_TEX_ANISO_AXIS_MAX (1 << 29)

/* One component of the anisotropic major axis, a normalized-coordinate delta, as
 * S.FXD_FRAC fixed point clamped to +/-VP_TEX_ANISO_AXIS_MAX (an unbounded
 * conversion is poison from 256 normalized units up; NaN reads -MAX). */
static LLVMValueRef
emit_tex_aniso_axis_fx(struct vp_tr *t, LLVMValueRef d, const char *name)
{
   LLVMValueRef hi = LLVMConstReal(t->f32, (double)VP_TEX_ANISO_AXIS_MAX);
   LLVMValueRef lo = LLVMConstReal(t->f32, -(double)VP_TEX_ANISO_AXIS_MAX);
   LLVMValueRef x = LLVMBuildFMul(t->b, d,
      LLVMConstReal(t->f32, (double)(1u << VP_TEX_FXD_FRAC)), "");
   x = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, x, lo, ""), x, lo, "");
   x = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, x, hi, ""), x, hi, "");
   return LLVMBuildFPToSI(t->b, x, t->i32, name);
}

/* The anisotropic footprint of a 2D implicit-LOD sample, for a sampler whose
 * maxAnisotropy is above 1: the two screen directions' gradients in texels, Pmax
 * and Pmin their lengths, N = min(ceil(Pmax / Pmin), maxAnisotropy) probes along
 * the longer one, and the level of Pmax / N. Returns whether the descriptor asks
 * for it; the probes' axis comes back in S.23 normalized units, bounded by
 * VP_TEX_ANISO_AXIS_MAX. Computed before any branch, as the gradients need the
 * whole quad. */
static LLVMValueRef
emit_tex_aniso(struct vp_tr *t, LLVMValueRef uf, LLVMValueRef vf, LLVMValueRef bias_q8,
               LLVMValueRef *n_out, LLVMValueRef *du_out, LLVMValueRef *dv_out,
               LLVMValueRef *lod_out, LLVMValueRef *filter_out)
{
   LLVMValueRef oa = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, aniso), false);
   LLVMValueRef amax = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &oa, 1, ""), "aniso_max");
   LLVMValueRef on = t->tex_key ? tex_key_const(t, t->tex_key & VP_TEXKEY_ANISO)
      : LLVMBuildICmp(t->b, LLVMIntUGT, amax, LLVMConstInt(t->i32, 1, false), "aniso_on");
   LLVMValueRef w0, h0;
   emit_tex_mip0_dims(t, &w0, &h0);
   LLVMValueRef wf = LLVMBuildUIToFP(t->b, w0, t->f32, ""), hf = LLVMBuildUIToFP(t->b, h0, t->f32, "");
   LLVMValueRef bc[2] = {
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 1, false),
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 2, false),
   };
   LLVMValueRef du[2], dv[2], len2[2];
   for (unsigned dir = 0; dir < 2; dir++) {
      if (t->tex_has_grad) {
         /* textureGrad: the op's explicit gradients */
         du[dir] = t->tex_grad[dir][0];
         dv[dir] = t->tex_grad[dir][1];
      } else {
         LLVMValueRef nu = LLVMBuildBitCast(t->b,
            emit_shfl(t, 6, LLVMBuildBitCast(t->b, uf, t->i32, ""), bc[dir]), t->f32, "");
         LLVMValueRef nv = LLVMBuildBitCast(t->b,
            emit_shfl(t, 6, LLVMBuildBitCast(t->b, vf, t->i32, ""), bc[dir]), t->f32, "");
         du[dir] = LLVMBuildFSub(t->b, nu, uf, "");
         dv[dir] = LLVMBuildFSub(t->b, nv, vf, "");
      }
      LLVMValueRef tu = LLVMBuildFMul(t->b, du[dir], wf, "");
      LLVMValueRef tv = LLVMBuildFMul(t->b, dv[dir], hf, "");
      len2[dir] = LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b, tu, tu, ""),
                                LLVMBuildFMul(t->b, tv, tv, ""), "");
   }
   LLVMValueRef xmaj = LLVMBuildFCmp(t->b, LLVMRealOGT, len2[0], len2[1], "x_major");
   LLVMValueRef pmax2 = emit_fsel(t, xmaj, len2[0], len2[1], "pmax2");
   LLVMValueRef pmin2 = emit_fsel(t, xmaj, len2[1], len2[0], "pmin2");
   /* N = 1 + #{k in [1, max) : k^2 < Pmax^2 / Pmin^2}, i.e. ceil of the ratio,
    * capped at maxAnisotropy; a zero minor axis takes the cap. */
   LLVMValueRef n = LLVMConstInt(t->i32, 1, false);
   for (unsigned k = 1; k < 16; k++) {
      LLVMValueRef kk = LLVMConstReal(t->f32, (double)(k * k));
      LLVMValueRef more = LLVMBuildAnd(t->b,
         LLVMBuildFCmp(t->b, LLVMRealOLT, LLVMBuildFMul(t->b, kk, pmin2, ""), pmax2, ""),
         LLVMBuildICmp(t->b, LLVMIntUGT, amax, LLVMConstInt(t->i32, k, false), ""), "");
      n = LLVMBuildAdd(t->b, n, LLVMBuildZExt(t->b, more, t->i32, ""), "");
   }
   const enum vp_aniso_fault fault = vp_aniso_fault();
   if (fault == VP_ANISO_FAULT_N_MINUS || fault == VP_ANISO_FAULT_N_PLUS) {
      const bool minus = fault == VP_ANISO_FAULT_N_MINUS;
      LLVMValueRef edge = LLVMConstInt(t->i32, minus ? 1 : 16, false);
      n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, n, edge, ""), n,
         LLVMBuildAdd(t->b, n, LLVMConstInt(t->i32, minus ? -1 : 1, true), ""), "n_fault");
   }
   *n_out = n;
   LLVMValueRef lam = LLVMBuildFSub(t->b,
      LLVMBuildFMul(t->b, emit_log2_f(t, pmax2), LLVMConstReal(t->f32, 0.5), ""),
      emit_log2_f(t, LLVMBuildUIToFP(t->b, n, t->f32, "")), "lambda_aniso");
   LLVMValueRef lam_q = LLVMBuildFPToSI(t->b, LLVMBuildFMul(t->b, lam,
      LLVMConstReal(t->f32, (double)(1u << VX_TEX_LOD_FRAC_BITS)), ""), t->i32, "");
   if (bias_q8)
      lam_q = LLVMBuildAdd(t->b, lam_q, bias_q8, "");
   if (fault == VP_ANISO_FAULT_LOD_PLUS || fault == VP_ANISO_FAULT_LOD_MINUS)
      lam_q = LLVMBuildAdd(t->b, lam_q, LLVMConstInt(t->i32,
         fault == VP_ANISO_FAULT_LOD_PLUS ? 1 << VX_TEX_LOD_FRAC_BITS
                                          : -(1 << VX_TEX_LOD_FRAC_BITS), true), "lam_fault");
   emit_tex_resolve_lambda(t, lam_q, lod_out, filter_out);
   if (fault == VP_ANISO_FAULT_AXIS)
      xmaj = LLVMBuildNot(t->b, xmaj, "x_major_fault");
   *du_out = emit_tex_aniso_axis_fx(t, emit_fsel(t, xmaj, du[0], du[1], ""), "aniso_du");
   *dv_out = emit_tex_aniso_axis_fx(t, emit_fsel(t, xmaj, dv[0], dv[1], ""), "aniso_dv");
   return on;
}

/* ---- Anisotropic filtering on the TEX unit: composition ---------------------
 *
 * When the TEX unit reads the texture (emit_tex_use_sw false -- the capability
 * check every TEX route takes, so a format the unit learns to decode is composed
 * with no change here), an anisotropic sampler's footprint (emit_tex_aniso) is
 * walked one of these ways:
 *
 *   sw      the software sampler walks it (gfx_tex_sample_aniso_f32)
 *   a       composition: N ordinary vx_tex probes along the major axis at the
 *           probe level, averaged in the shader operation for operation as the
 *           software sampler averages its probes, so both give the same bits
 *   a_lazy  a, resolving the isotropic level only on the isotropic arms and the
 *           footprint only on the anisotropic one; a TEX stage's descriptor is
 *           draw-uniform, so each arm holds the whole quad its shuffles need
 *
 * VORTEXPIPE_TEX_ANISO=sw|a|a_lazy chooses (default a_lazy). A texture the unit
 * cannot read, a texel offset, and every non-2D, explicit-LOD or bindless sample
 * keep today's route. */
static LLVMValueRef emit_tex_argb_to_f32_scratch(struct vp_tr *t, LLVMValueRef texel);
static LLVMValueRef emit_tex_hw_f32(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef op);

enum vp_aniso_mode {
   VP_ANISO_SW,
   VP_ANISO_A,
   VP_ANISO_A_LAZY,
};

static enum vp_aniso_mode
vp_aniso_mode(void)
{
   static int mode = -1;
   if (mode < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_ANISO");
      int m = VP_ANISO_A_LAZY;
      if (e && !strcmp(e, "sw"))
         m = VP_ANISO_SW;
      else if (e && !strcmp(e, "a"))
         m = VP_ANISO_A;
      else if (e && strcmp(e, "a_lazy"))
         mesa_logw("vortexpipe: VORTEXPIPE_TEX_ANISO=%s is not sw, a or a_lazy; using a_lazy", e);
      mode = m;
   }
   return (enum vp_aniso_mode)mode;
}

bool
vp_tex_aniso_sw(void)
{
   return vp_aniso_mode() == VP_ANISO_SW;
}

/* The descriptor's maxAnisotropy is above 1 (emit_tex_aniso's flag, alone). */
static LLVMValueRef
emit_tex_aniso_on(struct vp_tr *t)
{
   if (t->tex_key)
      return tex_key_const(t, t->tex_key & VP_TEXKEY_ANISO);
   LLVMValueRef oa = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, aniso), false);
   LLVMValueRef amax = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &oa, 1, ""), "aniso_max");
   return LLVMBuildICmp(t->b, LLVMIntUGT, amax, LLVMConstInt(t->i32, 1, false), "aniso_on");
}

/* The reciprocals that replace the probes' divides: (uint32_t)ceil(2^32 / n) for
 * n = 1..16 (n = 1 wraps to 0; its one probe has m = 0, so q and r never count).
 * A private constant table, indexed by the lane's n. */
static LLVMValueRef
emit_aniso_recip(struct vp_tr *t, LLVMValueRef n)
{
   LLVMTypeRef ty = LLVMArrayType(t->i32, 17);
   LLVMValueRef g = LLVMGetNamedGlobal(t->mod, "vp_aniso_recip");
   if (!g) {
      LLVMValueRef v[17];
      for (unsigned k = 0; k < 17; k++)
         v[k] = LLVMConstInt(t->i32, k ? (uint32_t)((((uint64_t)1 << 32) + k - 1) / k) : 0u,
                             false);
      g = LLVMAddGlobal(t->mod, ty, "vp_aniso_recip");
      LLVMSetInitializer(g, LLVMConstArray2(t->i32, v, 17));
      LLVMSetGlobalConstant(g, true);
      LLVMSetLinkage(g, LLVMPrivateLinkage);
   }
   LLVMValueRef gi[2] = { LLVMConstInt(t->i32, 0, false), n };
   return LLVMBuildLoad2(t->b, t->i32, LLVMBuildGEP2(t->b, ty, g, gi, 2, ""), "aniso_recip");
}

/* The high word of a 32x32-bit product, signed or unsigned (one mulh/mulhu). */
static LLVMValueRef
emit_mul_hi(struct vp_tr *t, LLVMValueRef a, LLVMValueRef b, bool is_signed)
{
   LLVMValueRef a64 = is_signed ? LLVMBuildSExt(t->b, a, t->i64, "") : LLVMBuildZExt(t->b, a, t->i64, "");
   LLVMValueRef b64 = is_signed ? LLVMBuildSExt(t->b, b, t->i64, "") : LLVMBuildZExt(t->b, b, t->i64, "");
   LLVMValueRef p = LLVMBuildMul(t->b, a64, b64, "");
   p = is_signed ? LLVMBuildAShr(t->b, p, LLVMConstInt(t->i64, 32, false), "")
                 : LLVMBuildLShr(t->b, p, LLVMConstInt(t->i64, 32, false), "");
   return LLVMBuildTrunc(t->b, p, t->i32, "mulhi");
}

/* d = q * 2n + r, both truncated toward zero (r takes d's sign), with no divide:
 * q = sign(d) * floor((|d| >> 1) * recip(n) / 2^32), since floor(|d| / 2n) =
 * floor(floor(|d| / 2) / n) and a multiply by ceil(2^32 / n) is exact for
 * (|d| >> 1) * (error < n) < 2^32 -- every |d| <= VP_TEX_ANISO_AXIS_MAX. Both
 * steps, and every probe offset they give, were checked against the 64-bit
 * expression exhaustively on the host: all such d, all n <= 16, all k. */
static void
emit_aniso_divmod(struct vp_tr *t, LLVMValueRef d, LLVMValueRef n, LLVMValueRef recip,
                  LLVMValueRef *q, LLVMValueRef *r)
{
   LLVMValueRef s = LLVMBuildAShr(t->b, d, LLVMConstInt(t->i32, 31, false), "");
   LLVMValueRef a = LLVMBuildSub(t->b, LLVMBuildXor(t->b, d, s, ""), s, "");
   LLVMValueRef y = LLVMBuildLShr(t->b, a, LLVMConstInt(t->i32, 1, false), "");
   LLVMValueRef qa = emit_mul_hi(t, y, recip, false);
   *q = LLVMBuildSub(t->b, LLVMBuildXor(t->b, qa, s, ""), s, "aniso_q");
   *r = LLVMBuildSub(t->b, d,
      LLVMBuildMul(t->b, *q, LLVMBuildShl(t->b, n, LLVMConstInt(t->i32, 1, false), ""), ""),
      "aniso_r");
}

/* Probe coordinate c + trunc(d * m / 2n), m = 2k + 1 - n, which is the software
 * sampler's 64-bit expression, in 32-bit operations: with d = q * 2n + r,
 * d * m / 2n = q * m + r * m / 2n exactly, and q * m * 2n and r * m share a sign,
 * so truncating the second term truncates the sum. That term, x = r * m with
 * |x| <= 31 * 15, divides by 2n as mulh(x, recip2) + (x < 0), recip2 =
 * (recip(n) >> 1) + 1 > 2^31 / n: the signed form is exact when recip2 * 2n
 * exceeds 2^32 by an error e > 0 with |x| * e < 2^32 (here e <= 4n). */
static LLVMValueRef
emit_aniso_probe_coord(struct vp_tr *t, LLVMValueRef c, LLVMValueRef q, LLVMValueRef r,
                       LLVMValueRef m, LLVMValueRef recip2)
{
   LLVMValueRef x = LLVMBuildMul(t->b, r, m, "");
   LLVMValueRef b = LLVMBuildAdd(t->b, emit_mul_hi(t, x, recip2, true),
      LLVMBuildLShr(t->b, x, LLVMConstInt(t->i32, 31, false), ""), "");
   LLVMValueRef a = LLVMBuildMul(t->b, q, m, "");
   return LLVMBuildAdd(t->b, c, LLVMBuildAdd(t->b, a, b, ""), "probe");
}

/* One composed probe as four floats: the HW sampling arm's own float[4] read
 * (emit_tex_hw_f32), so a probe takes whatever result class the unit returns for
 * the format. The A8R8G8B8 class reads as byte * 1/255, so composition stays
 * bit-identical to the SW sampler; a wide format (two halves per op, B,A with
 * VX_TEX_ARG_PAIR) composes the wide filter's results and so carries the wide
 * filter's precision class, not the SW sampler's bits. */
static void
emit_tex_probe_f32(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef op,
                   LLVMValueRef f[4])
{
   LLVMValueRef slot = emit_tex_hw_f32(t, u, v, op);
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false), LLVMConstInt(t->i32, s, false) };
      f[s] = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), slot, idx, 2, ""), "probe");
   }
}

/* Composition: emit_tex_aniso's n probes at (ux, vx) + (2k + 1 - n) / 2n * (du, dv),
 * k = 0..n-1, each a vx_tex at the footprint's level and filter, summed in probe
 * order and scaled by 1/n into the float[4] scratch slot: tex_sample_aniso_f32
 * (gfx_sw.h) operation for operation. n differs per lane, so the loop diverges. */
static void
emit_tex_aniso_compose(struct vp_tr *t, LLVMValueRef ux, LLVMValueRef vx, LLVMValueRef n,
                       LLVMValueRef du, LLVMValueRef dv, LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef op = emit_tex_hw_op(t, lod, filter, NULL);
   LLVMValueRef recip = emit_aniso_recip(t, n);
   LLVMValueRef recip2 = LLVMBuildAdd(t->b, LLVMBuildLShr(t->b, recip, one, ""), one, "recip2");
   LLVMValueRef qu, ru, qv, rv;
   emit_aniso_divmod(t, du, n, recip, &qu, &ru);
   emit_aniso_divmod(t, dv, n, recip, &qv, &rv);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMValueRef zf = LLVMConstReal(t->f32, 0.0);

   /* for (k = 0; k < n; k++): n >= 1, so the body runs first */
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_l = LLVMAppendBasicBlockInContext(t->ctx, fn, "aniso_probe");
   LLVMBasicBlockRef bb_x = LLVMAppendBasicBlockInContext(t->ctx, fn, "aniso_done");
   LLVMBuildBr(t->b, bb_l);
   LLVMPositionBuilderAtEnd(t->b, bb_l);
   LLVMValueRef k = LLVMBuildPhi(t->b, t->i32, "k");
   LLVMValueRef acc[4], nacc[4];
   for (unsigned s = 0; s < 4; s++)
      acc[s] = LLVMBuildPhi(t->b, t->f32, "acc");
   const enum vp_aniso_fault fault = vp_aniso_fault();
   LLVMValueRef m = LLVMBuildSub(t->b, LLVMBuildAdd(t->b, LLVMBuildShl(t->b, k, one, ""),
      fault == VP_ANISO_FAULT_OFFSET ? LLVMConstInt(t->i32, 0, false) : one, ""), n, "m");
   LLVMValueRef f[4];
   emit_tex_probe_f32(t, emit_aniso_probe_coord(t, ux, qu, ru, m, recip2),
                      emit_aniso_probe_coord(t, vx, qv, rv, m, recip2), op, f);
   for (unsigned s = 0; s < 4; s++)
      nacc[s] = LLVMBuildFAdd(t->b, acc[s], f[s], "acc_next");
   LLVMValueRef k1 = LLVMBuildAdd(t->b, k, one, "k_next");
   LLVMBasicBlockRef bb_end = LLVMGetInsertBlock(t->b);
   LLVMValueRef k_end = fault == VP_ANISO_FAULT_DROPLAST ? LLVMBuildSub(t->b, n, one, "") : n;
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, k1, k_end, ""), bb_l, bb_x);
   LLVMValueRef kin[2] = { LLVMConstInt(t->i32, 0, false), k1 };
   LLVMBasicBlockRef kbb[2] = { bb_pre, bb_end };
   LLVMAddIncoming(k, kin, kbb, 2);
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef ain[2] = { zf, nacc[s] };
      LLVMAddIncoming(acc[s], ain, kbb, 2);
   }

   LLVMPositionBuilderAtEnd(t->b, bb_x);
   LLVMValueRef inv = fault == VP_ANISO_FAULT_NOSCALE ? LLVMConstReal(t->f32, 1.0)
      : LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 1.0), LLVMBuildUIToFP(t->b, n, t->f32, ""),
                      "inv_n");
   LLVMValueRef out = tex_f32_scratch(t);
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false), LLVMConstInt(t->i32, s, false) };
      LLVMBuildStore(t->b, LLVMBuildFMul(t->b, nacc[s], inv, ""),
                     LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, ""));
   }
}

/* The level and tap for a Q(VX_TEX_LOD_FRAC_BITS) λ, implicit or explicit. The
 * Vulkan LOD pipeline adds the sampler's mipLodBias and clamps to [minLod, maxLod];
 * min-vs-mag follows the CLAMPED λ (so minLod > 0 forces minification), and a
 * non-mipmapped sampler always reads the base level. */
static void
emit_tex_resolve_lambda(struct vp_tr *t, LLVMValueRef lam_q, LLVMValueRef *out_lod,
                        LLVMValueRef *out_filter)
{
   LLVMValueRef filt = emit_tex_filter_word(t);
   LLVMValueRef zero32 = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef mip_lin = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, filt,
         LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""),
      zero32, "mip_lin");
   LLVMValueRef mip_en = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, filt,
         LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_MIP_ENABLE, false), ""),
      zero32, "mip_en");
   LLVMValueRef lam_b = LLVMBuildAdd(t->b, lam_q, emit_tex_lod_bias(t), "lam_biased");
   LLVMValueRef lam_c = emit_tex_lod_clamp(t, lam_b);
   LLVMValueRef minified = LLVMBuildICmp(t->b, LLVMIntSGT, lam_c, zero32, "minified");
   LLVMValueRef lam = LLVMBuildSelect(t->b, mip_en, lam_c, zero32, "");

   /* tap: min (bit3) when minified, mag (bit0) otherwise. */
   LLVMValueRef mag_tap = LLVMBuildAnd(t->b, filt, LLVMConstInt(t->i32, 1, false), "mag_tap");
   LLVMValueRef min_tap = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, filt, LLVMConstInt(t->i32, 3, false), ""),
      LLVMConstInt(t->i32, 1, false), "min_tap");
   LLVMValueRef tap = LLVMBuildSelect(t->b, minified, min_tap, mag_tap, "tap");

   /* Inter-level blend only for a minified fragment of a mip-linear sampler with a
    * real mip chain (mip-enable). mip-linear consumes the Q8 λ; otherwise the
    * rounded integer level (0 when magnified or non-mipmapped). */
   LLVMValueRef mip_active = LLVMBuildAnd(t->b, LLVMBuildAnd(t->b, minified, mip_lin, ""),
                                          mip_en, "mip_active");
   LLVMValueRef level = LLVMBuildAShr(t->b,
      LLVMBuildAdd(t->b, lam,
         LLVMConstInt(t->i32, 1 << (VX_TEX_LOD_FRAC_BITS - 1), false), ""),
      LLVMConstInt(t->i32, VX_TEX_LOD_FRAC_BITS, false), "level");
   LLVMValueRef lod = LLVMBuildSelect(t->b, mip_active, lam, level, "lod");
   LLVMValueRef mip_bit = LLVMBuildSelect(t->b, mip_active,
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), zero32, "");
   *out_filter = LLVMBuildOr(t->b, tap, mip_bit, "sw_filter");
   if (t->tex_off_bits)
      *out_filter = LLVMBuildOr(t->b, *out_filter, t->tex_off_bits, "sw_filter_off");
   *out_lod = lod;
}

/* An explicit float λ (the lod source's raw f32 bits) as the signed
 * Q(VX_TEX_LOD_FRAC_BITS) value the shared resolution takes. Bounded first, so a
 * huge or infinite lod cannot overflow the conversion. */
static LLVMValueRef
emit_explicit_lambda_q(struct vp_tr *t, LLVMValueRef lam_bits)
{
   LLVMValueRef lam = LLVMBuildBitCast(t->b, lam_bits, t->f32, "lambda");
   LLVMValueRef lo = LLVMConstReal(t->f32, -64.0), hi = LLVMConstReal(t->f32, 64.0);
   lam = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, lam, lo, ""), lam, lo, "");
   lam = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, lam, hi, ""), lam, hi, "");
   return LLVMBuildFPToSI(t->b,
      LLVMBuildFMul(t->b, lam, LLVMConstReal(t->f32, (double)(1u << VX_TEX_LOD_FRAC_BITS)), ""),
      t->i32, "lambda_q");
}

/* textureLod: the tap and level for an explicit λ, through the same sampler
 * bias, clamp and min/mag decision as an implicit one. */
static void
emit_tex_resolve_explicit_lod(struct vp_tr *t, LLVMValueRef lam_bits,
                              LLVMValueRef *out_lod, LLVMValueRef *out_filter)
{
   emit_tex_resolve_lambda(t, emit_explicit_lambda_q(t, lam_bits), out_lod, out_filter);
}

/* mip-0 {width,height} from the resident TEX descriptor, as i32. A descriptor
 * whose width/height is 0 is a power-of-two texture; derive the dim from logdim. */
static void
emit_tex_mip0_dims(struct vp_tr *t, LLVMValueRef *out_w, LLVMValueRef *out_h)
{
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef off_ld = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, logdim), false);
   LLVMValueRef logdim = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_ld, 1, ""), "logdim");
   LLVMValueRef off_w = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, width), false);
   LLVMValueRef w0 = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_w, 1, ""), "twidth");
   LLVMValueRef off_h = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, height), false);
   LLVMValueRef h0 = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_h, 1, ""), "theight");
   LLVMValueRef potw = LLVMBuildShl(t->b, one,
      LLVMBuildAnd(t->b, logdim, LLVMConstInt(t->i32, 0xffff, false), ""), "");
   LLVMValueRef poth = LLVMBuildShl(t->b, one,
      LLVMBuildLShr(t->b, logdim, LLVMConstInt(t->i32, 16, false), ""), "");
   *out_w = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntNE, w0, zero, ""), w0, potw, "w0");
   *out_h = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntNE, h0, zero, ""), h0, poth, "h0");
}

/* textureSize (also the intermediate emitted when textureGrad's txd is lowered to
 * a size query + explicit-LOD sample): the (width,height) of mip level `lod` from
 * the resident TEX descriptor -- no sample. The def is integer: component c =
 * max(dim >> lod, 1). */
static void
emit_tex_size(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef lod_int)
{
   LLVMValueRef lod = lod_int ? lod_int : LLVMConstInt(t->i32, 0, false);
   LLVMValueRef one  = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef w0, h0;
   emit_tex_mip0_dims(t, &w0, &h0);

   /* level dim = max(dim >> lod, 1). */
   LLVMValueRef wl = LLVMBuildLShr(t->b, w0, lod, "");
   LLVMValueRef hl = LLVMBuildLShr(t->b, h0, lod, "");
   wl = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, wl, one, ""), one, wl, "wl");
   hl = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, hl, one, ""), one, hl, "hl");

   /* Third component: the descriptor's depth field carries the layer count for
    * arrays (cube count for cube arrays) and the slice count for 3D. Layers do
    * not shrink with the mip level; 3D slices halve like the other axes. */
   LLVMValueRef dims[3] = { wl, hl, one };
   /* A 1D array reports its layer count where a 2D texture reports its height. */
   const unsigned layer_c = (tex->sampler_dim == GLSL_SAMPLER_DIM_1D) ? 1u : 2u;
   if (tex->is_array || tex->def.num_components >= 3) {
      LLVMValueRef off_d = LLVMConstInt(t->i32,
         offsetof(gfx_sw_texstate_t, depth), false);
      LLVMValueRef d0 = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_d, 1, ""), "tdepth");
      LLVMValueRef dl = (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
         ? LLVMBuildLShr(t->b, d0, lod, "")
         : d0;
      dims[layer_c] = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntULT, dl, one, ""), one, dl, "dl");
   }
   /* A null view has no levels (vp_null_texstate), and no size. */
   LLVMValueRef off_l = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
   LLVMValueRef levels = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &off_l, 1, ""), "tlevels");
   LLVMValueRef null = LLVMBuildICmp(t->b, LLVMIntEQ, levels,
                                     LLVMConstInt(t->i32, 0, false), "tnull");
   for (unsigned c = 0; c < tex->def.num_components && c < 3; c++)
      ssa_set(t, tex->def.index, c,
              LLVMBuildSelect(t->b, null, LLVMConstInt(t->i32, 0, false), dims[c], ""));
}

/* Write a sampled vec4 to the def, applying the view's component swizzle. `chan`
 * holds the four source channels (R,G,B,A) as i32 bit patterns, and `czero`/`cone`
 * are the swizzle's constant arms in the same encoding -- a float sampler passes
 * bitcast 0.0/1.0, an integer sampler passes 0/1. Output component c takes source
 * channel map (0..3 = R/G/B/A), or a constant (map 4 -> czero, map 5 -> cone);
 * those stay literals, so a VK_COMPONENT_SWIZZLE_ONE returns one whatever the texel
 * holds. Identity (1672) is a passthrough. */
static void
emit_tex_swizzle_store(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef chan[4],
                       LLVMValueRef czero, LLVMValueRef cone)
{
   LLVMValueRef swz = emit_tex_swizzle_word(t);
   const unsigned nc = MIN2(tex->def.num_components, 4);
   LLVMBasicBlockRef bb_pre = NULL, bb_mg = NULL;
   if (t->tex_desc_mode) {
      /* The identity view (the common case) skips the 20 per-sample selects:
       * one branch on the descriptor's swizzle, uniform for a uniform handle. */
      LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
      LLVMBasicBlockRef bb_gen = LLVMAppendBasicBlockInContext(t->ctx, fn, "swz_gen");
      bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "swz_merge");
      bb_pre = LLVMGetInsertBlock(t->b);
      LLVMBuildCondBr(t->b, tex_uni(t, LLVMBuildICmp(t->b, LLVMIntEQ, swz,
                      LLVMConstInt(t->i32, VP_TEX_SWIZZLE_IDENTITY, false), "swz_id")),
                      bb_mg, bb_gen);
      LLVMPositionBuilderAtEnd(t->b, bb_gen);
   }
   LLVMValueRef outv[4] = { NULL, NULL, NULL, NULL };
   for (unsigned c = 0; c < nc; c++) {
      LLVMValueRef map = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, swz, LLVMConstInt(t->i32, c * 3, false), ""),
         LLVMConstInt(t->i32, 0x7, false), "map");
      LLVMValueRef is0 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 0, false), "");
      LLVMValueRef is1 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 1, false), "");
      LLVMValueRef is2 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 2, false), "");
      LLVMValueRef v = LLVMBuildSelect(t->b, is0, chan[0],
                       LLVMBuildSelect(t->b, is1, chan[1],
                       LLVMBuildSelect(t->b, is2, chan[2], chan[3], ""), ""), "src_chan");
      LLVMValueRef is4 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 4, false), "");
      LLVMValueRef is5 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 5, false), "");
      v = LLVMBuildSelect(t->b, is4, czero, v, "");
      v = LLVMBuildSelect(t->b, is5, cone, v, "");
      outv[c] = v;
   }
   if (bb_mg) {
      LLVMBasicBlockRef bb_gen_end = LLVMGetInsertBlock(t->b);
      LLVMBuildBr(t->b, bb_mg);
      LLVMPositionBuilderAtEnd(t->b, bb_mg);
      for (unsigned c = 0; c < nc; c++) {
         LLVMValueRef phi = LLVMBuildPhi(t->b, t->i32, "swz");
         LLVMValueRef in[2] = { chan[c], outv[c] };
         LLVMBasicBlockRef bbs[2] = { bb_pre, bb_gen_end };
         LLVMAddIncoming(phi, in, bbs, 2);
         outv[c] = phi;
      }
   }
   for (unsigned c = 0; c < nc; c++)
      ssa_set(t, tex->def.index, c, outv[c]);
}

/* The swizzle constants for a float sampler: 0.0 and 1.0 as i32 bit patterns. */
static void
tex_swizzle_float_consts(struct vp_tr *t, LLVMValueRef *czero, LLVMValueRef *cone)
{
   *czero = LLVMBuildBitCast(t->b, LLVMConstReal(t->f32, 0.0), t->i32, "");
   *cone  = LLVMBuildBitCast(t->b, LLVMConstReal(t->f32, 1.0), t->i32, "");
}

/* The swizzled channels of a float sample whose four channels are f32 values
 * in registers, as f32 phis in the merge block. The identity view (one uniform
 * branch) passes the floats through, so the shader's float uses read them
 * without an integer round trip (fmv.w.x); any other view takes the integer
 * selects of emit_tex_swizzle_store. */
static void
emit_tex_swizzle_vals_f(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef fv[4],
                        LLVMValueRef phis[4])
{
   const unsigned nc = MIN2(tex->def.num_components, 4);
   LLVMValueRef chan[4], czero, cone;
   for (unsigned c = 0; c < 4; c++)
      chan[c] = LLVMBuildBitCast(t->b, fv[c], t->i32, "");
   tex_swizzle_float_consts(t, &czero, &cone);
   LLVMValueRef swz = emit_tex_swizzle_word(t);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_gen = LLVMAppendBasicBlockInContext(t->ctx, fn, "swzf_gen");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "swzf_merge");
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, tex_uni(t, LLVMBuildICmp(t->b, LLVMIntEQ, swz,
                   LLVMConstInt(t->i32, VP_TEX_SWIZZLE_IDENTITY, false), "swz_id")),
                   bb_mg, bb_gen);
   LLVMPositionBuilderAtEnd(t->b, bb_gen);
   LLVMValueRef outv[4];
   for (unsigned c = 0; c < nc; c++) {
      LLVMValueRef map = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, swz, LLVMConstInt(t->i32, c * 3, false), ""),
         LLVMConstInt(t->i32, 0x7, false), "map");
      LLVMValueRef is0 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 0, false), "");
      LLVMValueRef is1 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 1, false), "");
      LLVMValueRef is2 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 2, false), "");
      LLVMValueRef v = LLVMBuildSelect(t->b, is0, chan[0],
                       LLVMBuildSelect(t->b, is1, chan[1],
                       LLVMBuildSelect(t->b, is2, chan[2], chan[3], ""), ""), "src_chan");
      LLVMValueRef is4 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 4, false), "");
      LLVMValueRef is5 = LLVMBuildICmp(t->b, LLVMIntEQ, map, LLVMConstInt(t->i32, 5, false), "");
      v = LLVMBuildSelect(t->b, is4, czero, v, "");
      v = LLVMBuildSelect(t->b, is5, cone, v, "");
      outv[c] = LLVMBuildBitCast(t->b, v, t->f32, "");
   }
   LLVMBasicBlockRef bb_gen_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   for (unsigned c = 0; c < nc; c++) {
      phis[c] = LLVMBuildPhi(t->b, t->f32, "swzf");
      LLVMValueRef in[2] = { fv[c], outv[c] };
      LLVMBasicBlockRef bbs[2] = { bb_pre, bb_gen_end };
      LLVMAddIncoming(phis[c], in, bbs, 2);
   }
}

/* Does this sampler yield integers (isampler/usampler) rather than floats? Decides
 * which carrier a sample travels in and how it is written to the def.
 *
 * The BASE type only, never the size bits: lavapipe runs nir_opt_16bit_tex_image with
 * int/uint in opt_tex_dest_types, so dest_type may arrive narrowed. */
static bool
tex_dest_is_int(const nir_tex_instr *tex)
{
   nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   return base == nir_type_int || base == nir_type_uint;
}

/* Unpack a four-lane scratch slot (the SW sampler's float-carrier entry points) to
 * the def's vec4. The lanes are already the sampled values -- no /255 -- so a
 * float-format texel keeps its real magnitude and an integer one its value, carried
 * as the lane's bits; only the constant a ZERO/ONE swizzle selects follows the
 * sampler's result type. */
static void
emit_tex_unpack_f32(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef out)
{
   LLVMValueRef chan[4];
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false),
                              LLVMConstInt(t->i32, s, false) };
      LLVMValueRef p = LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, "");
      chan[s] = LLVMBuildBitCast(t->b,
         LLVMBuildLoad2(t->b, t->f32, p, "texel_f"), t->i32, "");
   }
   LLVMValueRef czero, cone;
   if (tex_dest_is_int(tex)) {
      czero = LLVMConstInt(t->i32, 0, false);
      cone  = LLVMConstInt(t->i32, 1, false);
   } else {
      tex_swizzle_float_consts(t, &czero, &cone);
   }
   emit_tex_swizzle_store(t, tex, chan, czero, cone);
}

/* emit_tex_unpack_f32 for four lanes already in registers (f32 values). */
static void
emit_tex_unpack_vals_f32(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef fv[4])
{
   LLVMValueRef chan[4];
   for (unsigned s = 0; s < 4; s++)
      chan[s] = LLVMBuildBitCast(t->b, fv[s], t->i32, "");
   LLVMValueRef czero, cone;
   if (tex_dest_is_int(tex)) {
      czero = LLVMConstInt(t->i32, 0, false);
      cone  = LLVMConstInt(t->i32, 1, false);
   } else {
      tex_swizzle_float_consts(t, &czero, &cone);
   }
   emit_tex_swizzle_store(t, tex, chan, czero, cone);
}

/* Unpack an int32[4] scratch slot (emit_tex_fetch_i32) to an integer sampler's
 * def. The channels arrive as the stored integers, sign-extended for a signed
 * format. */
static void
emit_tex_unpack_i32(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef out)
{
   LLVMValueRef chan[4];
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false),
                              LLVMConstInt(t->i32, s, false) };
      LLVMValueRef p = LLVMBuildGEP2(t->b, LLVMArrayType(t->i32, 4), out, idx, 2, "");
      chan[s] = LLVMBuildLoad2(t->b, t->i32, p, "texel_i");
   }
   emit_tex_swizzle_store(t, tex, chan, LLVMConstInt(t->i32, 0, false),
                          LLVMConstInt(t->i32, 1, false));
}

/* texelFetch of a multisample image: gfx_tex_fetch_ms_{f32,i32}(st, x, y, layer,
 * sample, out), then the usual unpack into the destination. */
static void
emit_tex_fetch_ms(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef x, LLVMValueRef y,
                  LLVMValueRef layer, LLVMValueRef sample, bool is_int)
{
   const char *name = is_int ? "gfx_tex_fetch_ms_i32" : "gfx_tex_fetch_ms_f32";
   LLVMTypeRef params[6] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 6, false);
   LLVMValueRef fn = tex_sampler_decl(t, name, fty);
   LLVMValueRef out = is_int ? tex_i32_scratch(t) : tex_f32_scratch(t);
   LLVMValueRef a[6] = { t->fs_texstate, x, y, layer, sample, out };
   LLVMBuildCall2(t->b, fty, fn, a, 6, "");
   if (is_int)
      emit_tex_unpack_i32(t, tex, out);
   else
      emit_tex_unpack_f32(t, tex, out);
}

/* Split a packed A8R8G8B8 word into its four source channel bytes (R,G,B,A). */
static void
tex_argb_bytes(struct vp_tr *t, LLVMValueRef texel, LLVMValueRef byte[4])
{
   static const unsigned shift[4] = { 16, 8, 0, 24 };
   for (unsigned s = 0; s < 4; s++)
      byte[s] = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, texel, LLVMConstInt(t->i32, shift[s], false), ""),
         LLVMConstInt(t->i32, 0xff, false), "");
}

/* Scale four channel bytes to [0,1]. The multiply-by-reciprocal (not a divide) is
 * what the SW sampler's float decode also uses, so the two agree bit-for-bit on a
 * non-float format. */
static void
tex_bytes_to_f32(struct vp_tr *t, LLVMValueRef byte[4], LLVMValueRef out[4])
{
   LLVMValueRef c1 = LLVMConstReal(t->f32, 1.0 / 255.0);
   for (unsigned s = 0; s < 4; s++)
      out[s] = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, byte[s], t->f32, ""), c1, "");
}

/* Expand a packed A8R8G8B8 texel into the float[4] scratch slot, so a packed
 * producer (the HW TEX unit) can feed the same float unpack the float-returning SW
 * sampler feeds. Returns the slot. */
static LLVMValueRef
emit_tex_argb_to_f32_scratch(struct vp_tr *t, LLVMValueRef texel)
{
   LLVMValueRef byte[4], f[4];
   tex_argb_bytes(t, texel, byte);
   tex_bytes_to_f32(t, byte, f);
   LLVMValueRef out = tex_f32_scratch(t);
   for (unsigned s = 0; s < 4; s++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false),
                              LLVMConstInt(t->i32, s, false) };
      LLVMValueRef p = LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, "");
      LLVMBuildStore(t->b, f[s], p);
   }
   return out;
}

/* An IEEE half (the low 16 bits of `h`) as f32 bits. With Zfhmin it is one
 * fcvt.s.h, exact for every half (a NaN comes back quiet). Otherwise its
 * magnitude moves into an f32's fields scaled by 2^112, exact for normal and
 * subnormal halves; an infinity or NaN keeps an all-ones exponent; the sign
 * copies. */
static LLVMValueRef
emit_half_to_f32_bits(struct vp_tr *t, LLVMValueRef h)
{
   if (vp_compile_zfhmin()) {
      LLVMValueRef hh = LLVMBuildBitCast(t->b,
         LLVMBuildTrunc(t->b, h, LLVMInt16TypeInContext(t->ctx), ""),
         LLVMHalfTypeInContext(t->ctx), "");
      return LLVMBuildBitCast(t->b, LLVMBuildFPExt(t->b, hh, t->f32, ""), t->i32, "half_f32");
   }
   LLVMValueRef mag = LLVMBuildAnd(t->b, h, LLVMConstInt(t->i32, 0x7fff, false), "");
   LLVMValueRef sh = LLVMBuildShl(t->b, mag, LLVMConstInt(t->i32, 13, false), "");
   LLVMValueRef f = LLVMBuildFMul(t->b, LLVMBuildBitCast(t->b, sh, t->f32, ""),
                                  LLVMConstReal(t->f32, 0x1p112), "");
   LLVMValueRef bits = LLVMBuildBitCast(t->b, f, t->i32, "");
   LLVMValueRef special = LLVMBuildICmp(t->b, LLVMIntUGE, mag,
                                        LLVMConstInt(t->i32, 0x7c00, false), "");
   bits = LLVMBuildSelect(t->b, special,
      LLVMBuildOr(t->b, sh, LLVMConstInt(t->i32, 0x7f800000u, false), ""), bits, "");
   LLVMValueRef sign = LLVMBuildShl(t->b,
      LLVMBuildAnd(t->b, h, LLVMConstInt(t->i32, 0x8000, false), ""),
      LLVMConstInt(t->i32, 16, false), "");
   return LLVMBuildOr(t->b, bits, sign, "half_f32");
}

/* Store the two halves of a wide TEX result into float[4] scratch lanes c, c+1. */
static void
emit_tex_halves_to_scratch(struct vp_tr *t, LLVMValueRef out, LLVMValueRef pair, unsigned c)
{
   for (unsigned k = 0; k < 2; k++) {
      LLVMValueRef h = k ? LLVMBuildLShr(t->b, pair, LLVMConstInt(t->i32, 16, false), "") : pair;
      LLVMValueRef f = LLVMBuildBitCast(t->b, emit_half_to_f32_bits(t, h), t->f32, "");
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false), LLVMConstInt(t->i32, c + k, false) };
      LLVMBuildStore(t->b, f, LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, ""));
   }
}

/* Whether the view's swizzle (uniform) maps any channel of `read` to the
 * source's B or A, i.e. the B,A op of a wide format is needed. */
static LLVMValueRef
emit_tex_reads_ba(struct vp_tr *t, unsigned read)
{
   LLVMValueRef swz = emit_tex_swizzle_word(t);
   LLVMValueRef need = LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 0, false);
   for (unsigned c = 0; c < 4; c++) {
      if (!((read >> c) & 1u))
         continue;
      LLVMValueRef map = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, swz, LLVMConstInt(t->i32, c * 3, false), ""),
         LLVMConstInt(t->i32, 0x6, false), "");
      /* PIPE_SWIZZLE_Z (2) or W (3): bits 2:1 = 01 */
      need = LLVMBuildOr(t->b, need, LLVMBuildICmp(t->b, LLVMIntEQ, map,
                         LLVMConstInt(t->i32, 0x2, false), ""), "reads_ba");
   }
   return need;
}

/* A TEX-unit sample into the float[4] scratch slot. An A8R8G8B8 texel -- the FF
 * formats and the format extension's narrow ones -- expands as it always has. A
 * wide format (GFX_SW_TEX_FILTER_HW_WIDE) returns two IEEE halves per op: R,G,
 * then B,A from a second op with VX_TEX_ARG_PAIR when the format has them
 * (HW_WIDE4) and the shader reads them through the view's swizzle, else (0, 1). The branches are on
 * uniform descriptor bits. A draw that binds no wide-format texture
 * (routing.tex_wide clear) gets the A8R8G8B8 arm alone. Every HW sampling arm
 * goes through here, so a composition of HW probes (an anisotropic footprint)
 * inherits every format the unit decodes. */
static LLVMValueRef
emit_tex_hw_f32(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef op)
{
   /* A unit without the format extension, or a draw with no wide texture
    * bound, never sees a wide format. */
   if (!vp_compile_tex_fmt() || !t->tex_wide)
      return emit_tex_argb_to_f32_scratch(t, emit_tex_hw(t, u, v, op));
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fw = emit_tex_filter_word(t);
   LLVMValueRef wide = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, fw,
      LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE, false), ""), zero, "hw_wide");
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "texhw_argb");
   LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, "texhw_wide");
   LLVMBasicBlockRef bb_w4 = LLVMAppendBasicBlockInContext(t->ctx, fn, "texhw_wide4");
   LLVMBasicBlockRef bb_w2 = LLVMAppendBasicBlockInContext(t->ctx, fn, "texhw_wide2");
   LLVMBasicBlockRef bb_m = LLVMAppendBasicBlockInContext(t->ctx, fn, "texhw_done");
   LLVMBuildCondBr(t->b, tex_uni(t, wide), bb_w, bb_n);

   LLVMPositionBuilderAtEnd(t->b, bb_n);
   emit_tex_argb_to_f32_scratch(t, emit_tex_hw(t, u, v, op));
   LLVMBuildBr(t->b, bb_m);

   LLVMPositionBuilderAtEnd(t->b, bb_w);
   LLVMValueRef out = tex_f32_scratch(t);
   emit_tex_halves_to_scratch(t, out, emit_tex_hw(t, u, v, op), 0);
   LLVMValueRef wide4 = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, fw,
      LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE4, false), ""), zero, "hw_wide4");
   /* A shader that reads every channel needs B,A unless the swizzle repeats
    * R or G; one that reads fewer skips the op when the swizzle maps none of
    * them to B or A. */
   if ((t->tex_read_mask & 0xfu) != 0xfu)
      wide4 = LLVMBuildAnd(t->b, wide4, emit_tex_reads_ba(t, t->tex_read_mask), "");
   LLVMBuildCondBr(t->b, tex_uni(t, wide4), bb_w4, bb_w2);

   LLVMPositionBuilderAtEnd(t->b, bb_w4);
   emit_tex_halves_to_scratch(t, out, emit_tex_hw(t, u, v, LLVMBuildOr(t->b, op,
      LLVMConstInt(t->i32, 1u << VX_TEX_ARG_PAIR, false), "")), 2);
   LLVMBuildBr(t->b, bb_m);

   LLVMPositionBuilderAtEnd(t->b, bb_w2);
   for (unsigned c = 2; c < 4; c++) {
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, c, false) };
      LLVMBuildStore(t->b, LLVMConstReal(t->f32, c == 3 ? 1.0 : 0.0),
                     LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, ""));
   }
   LLVMBuildBr(t->b, bb_m);

   LLVMPositionBuilderAtEnd(t->b, bb_m);
   return tex_f32_scratch(t);
}

/* The uniform wide-format class tests of emit_tex_hw_f32. NULL when no wide
 * format can reach the unit. */
static void
emit_tex_wide_conds(struct vp_tr *t, LLVMValueRef *wide, LLVMValueRef *wide4)
{
   *wide = *wide4 = NULL;
   if (!vp_compile_tex_fmt() || !t->tex_wide)
      return;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef w4;
   if (t->tex_key) {
      /* a texture-class variant: the key's route */
      const unsigned r = tex_key_route(t);
      *wide = tex_key_const(t, r == VP_TEXKEY_ROUTE_W2 || r == VP_TEXKEY_ROUTE_W4);
      w4 = tex_key_const(t, r == VP_TEXKEY_ROUTE_W4);
   } else {
      LLVMValueRef fw = emit_tex_filter_word(t);
      *wide = tex_uni(t, LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, fw,
         LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE, false), ""), zero, "hw_wide"));
      w4 = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, fw,
         LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE4, false), ""), zero, "hw_wide4");
   }
   if ((t->tex_read_mask & 0xfu) != 0xfu)
      w4 = LLVMBuildAnd(t->b, w4, emit_tex_reads_ba(t, t->tex_read_mask), "");
   *wide4 = tex_uni(t, w4);
}

/* A wide-format TEX-unit sample (wide4, else wide2) as four f32 values: its
 * halves assembled in the scratch slot and read back. */
static void
emit_tex_hw_wide_vals(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef op,
                      LLVMValueRef wide4, LLVMValueRef out[4])
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_w4 = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_wide4");
   LLVMBasicBlockRef bb_w2 = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_wide2");
   LLVMBasicBlockRef bb_wm = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_wdone");
   LLVMValueRef slot = tex_f32_scratch(t);
   emit_tex_halves_to_scratch(t, slot, emit_tex_hw(t, u, v, op), 0);
   LLVMBuildCondBr(t->b, wide4, bb_w4, bb_w2);

   LLVMPositionBuilderAtEnd(t->b, bb_w4);
   emit_tex_halves_to_scratch(t, slot, emit_tex_hw(t, u, v, LLVMBuildOr(t->b, op,
      LLVMConstInt(t->i32, 1u << VX_TEX_ARG_PAIR, false), "")), 2);
   LLVMBuildBr(t->b, bb_wm);

   LLVMPositionBuilderAtEnd(t->b, bb_w2);
   for (unsigned c = 2; c < 4; c++) {
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, c, false) };
      LLVMBuildStore(t->b, LLVMConstReal(t->f32, c == 3 ? 1.0 : 0.0),
                     LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), slot, idx, 2, ""));
   }
   LLVMBuildBr(t->b, bb_wm);

   LLVMPositionBuilderAtEnd(t->b, bb_wm);
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, c, false) };
      out[c] = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), slot, idx, 2, ""), "texv_w");
   }
}

/* A TEX-unit sample as four f32 values in registers, no scratch slot on the
 * A8R8G8B8 arm (the common one); the wide arms still assemble their halves in
 * the slot and read it back (emit_tex_hw_wide_vals). Same results as
 * emit_tex_hw_f32. */
static void
emit_tex_hw_vals(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef op,
                 LLVMValueRef wide, LLVMValueRef wide4, LLVMValueRef out[4])
{
   if (!wide) {
      LLVMValueRef byte[4];
      tex_argb_bytes(t, emit_tex_hw(t, u, v, op), byte);
      tex_bytes_to_f32(t, byte, out);
      return;
   }
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_argb");
   LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_wide");
   LLVMBasicBlockRef bb_m = LLVMAppendBasicBlockInContext(t->ctx, fn, "texv_done");
   LLVMBuildCondBr(t->b, wide, bb_w, bb_n);

   LLVMPositionBuilderAtEnd(t->b, bb_n);
   LLVMValueRef byte[4], vn[4], vw[4];
   tex_argb_bytes(t, emit_tex_hw(t, u, v, op), byte);
   tex_bytes_to_f32(t, byte, vn);
   LLVMBasicBlockRef bb_n_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_m);

   LLVMPositionBuilderAtEnd(t->b, bb_w);
   emit_tex_hw_wide_vals(t, u, v, op, wide4, vw);
   LLVMBasicBlockRef bb_wm_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_m);

   LLVMPositionBuilderAtEnd(t->b, bb_m);
   for (unsigned c = 0; c < 4; c++) {
      out[c] = LLVMBuildPhi(t->b, t->f32, "texv");
      LLVMValueRef in[2] = { vn[c], vw[c] };
      LLVMBasicBlockRef bbs[2] = { bb_n_end, bb_wm_end };
      LLVMAddIncoming(out[c], in, bbs, 2);
   }
}

/* Four TEX-unit samples of an A8R8G8B8 descriptor as four f32 values each, in
 * one block the scheduler can order: the four ops back to back, then the
 * unpacks. */
static void
emit_tex_hw_argb4(struct vp_tr *t, LLVMValueRef u[4], LLVMValueRef v[4], LLVMValueRef op[4],
                  LLVMValueRef out[4][4])
{
   LLVMValueRef texel[4];
   for (unsigned k = 0; k < 4; k++)
      texel[k] = emit_tex_hw(t, u[k], v[k], op[k]);
   for (unsigned k = 0; k < 4; k++) {
      LLVMValueRef byte[4];
      tex_argb_bytes(t, texel[k], byte);
      tex_bytes_to_f32(t, byte, out[k]);
   }
}

/* The software arm of a 2D sampling op, in the four-lane carrier: textureLod
 * samples the explicit lambda, textureBias adds its bias to the quad-gradient
 * LOD, and plain texture() takes the gradient alone. */
static LLVMValueRef
emit_tex_sw_arm(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa, LLVMValueRef ux,
                LLVMValueRef vx, LLVMValueRef lod_bits, LLVMValueRef bias_q8)
{
   LLVMValueRef lod, filter;
   emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &lod, &filter);
   return emit_tex_sw_f32(t, ux, vx, lod, filter);
}

/* An array layer clamped to the view's last, as the API defines it; the
 * descriptor's depth field carries the layer (or cube) count. */
static LLVMValueRef
emit_tex_clamp_layer(struct vp_tr *t, LLVMValueRef layer)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
   LLVMValueRef nl = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "layers");
   LLVMValueRef last = LLVMBuildSub(t->b, nl, LLVMConstInt(t->i32, 1, false), "");
   return LLVMBuildSelect(t->b,
      LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, nl, zero, ""),
                   LLVMBuildICmp(t->b, LLVMIntUGT, layer, last, ""), ""),
      last, layer, "clamped_layer");
}

/* A shadow op's result to every component of its def. */
static void
emit_tex_shadow_store(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef res)
{
   for (unsigned c = 0; c < tex->def.num_components && c < 4; c++)
      ssa_set(t, tex->def.index, c, res);
}

/* Whether a shadow op samples in software rather than on the TEX unit's compare
 * stage: the unit compares D16, D24 and D32F texels, and its layer field holds
 * VX_TEX_CMP_LAYER_BITS. */
static LLVMValueRef
emit_tex_shadow_use_sw(struct vp_tr *t, LLVMValueRef layer)
{
   LLVMValueRef of = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, format), false);
   LLVMValueRef fmt = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &of, 1, ""), "tfmt");
   LLVMValueRef depth = LLVMBuildOr(t->b,
      LLVMBuildICmp(t->b, LLVMIntEQ, fmt, LLVMConstInt(t->i32, VX_TEX_FORMAT_D16, false), ""),
      LLVMBuildOr(t->b,
         LLVMBuildICmp(t->b, LLVMIntEQ, fmt, LLVMConstInt(t->i32, VX_TEX_FORMAT_D24, false), ""),
         LLVMBuildICmp(t->b, LLVMIntEQ, fmt, LLVMConstInt(t->i32, VX_TEX_FORMAT_D32F, false), ""),
         ""), "depth_fmt");
   LLVMValueRef fits = LLVMBuildICmp(t->b, LLVMIntULT, layer,
      LLVMConstInt(t->i32, 1u << VX_TEX_CMP_LAYER_BITS, false), "layer_fits");
   LLVMValueRef hw = LLVMBuildAnd(t->b, depth, fits, "");
   if (t->tex_desc_mode) {
      /* the unit reads only a descriptor the driver marked, which then
       * carries the compare function (vp_texstate_desc_mark) */
      hw = LLVMBuildAnd(t->b, hw, LLVMBuildICmp(t->b, LLVMIntNE,
         LLVMBuildAnd(t->b, emit_tex_filter_word(t),
                      LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_DESC, false), ""),
         LLVMConstInt(t->i32, 0, false), ""), "hw_desc");
   }
   return LLVMBuildNot(t->b, hw, "shadow_sw");
}

/* Open a shadow op's choice of arm: branch on emit_tex_shadow_use_sw and leave
 * the builder in the software arm; emit_tex_shadow_arms_end closes it. */
struct vp_shadow_arms {
   LLVMBasicBlockRef hw, mg;
};

static struct vp_shadow_arms
emit_tex_shadow_arms_begin(struct vp_tr *t, LLVMValueRef layer)
{
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "shadow_sw");
   struct vp_shadow_arms a = {
      LLVMAppendBasicBlockInContext(t->ctx, fn, "shadow_hw"),
      LLVMAppendBasicBlockInContext(t->ctx, fn, "shadow_merge"),
   };
   emit_tex_sw_branch(t, emit_tex_shadow_use_sw(t, layer), bb_sw, a.hw);
   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   return a;
}

/* Close the choice: `sw` is the software arm's result, built since the begin;
 * the unit's compare runs in the other arm. */
static void
emit_tex_shadow_arms_end(struct vp_tr *t, nir_tex_instr *tex, struct vp_shadow_arms a,
                         LLVMValueRef sw, LLVMValueRef ux, LLVMValueRef vx,
                         LLVMValueRef layer, LLVMValueRef ref, LLVMValueRef lod,
                         LLVMValueRef filter)
{
   LLVMBasicBlockRef sw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, a.mg);
   LLVMPositionBuilderAtEnd(t->b, a.hw);
   LLVMValueRef hw = emit_tex_shadow_hw(t, ux, vx, layer, ref, lod, filter);
   LLVMBasicBlockRef hw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, a.mg);
   LLVMPositionBuilderAtEnd(t->b, a.mg);
   LLVMValueRef res = LLVMBuildPhi(t->b, t->i32, "shadow");
   LLVMValueRef iv[2] = { sw, hw };
   LLVMBasicBlockRef ib[2] = { sw_end, hw_end };
   LLVMAddIncoming(res, iv, ib, 2);
   emit_tex_shadow_store(t, tex, res);
}

/* sampler2DShadow: gfx_tex_shadow_sw(&texstate[0], x, y, ref_bits, filter) --
 * sample the depth texture at (x,y), compare each tap against ref with the
 * descriptor's compare_func, and return the 0..1 result as a float bit-pattern
 * (0/1 point, PCF fraction for a bilinear sampler). The result is a scalar float,
 * which emit_tex_shadow_store writes to every def component. */
static LLVMValueRef
emit_tex_shadow(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y,
                LLVMValueRef ref_bits, LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMTypeRef params[6] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 6, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_shadow_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_shadow_sw", fty);
   LLVMValueRef a[6] = { t->fs_texstate, x, y, ref_bits, filter, lod };
   return LLVMBuildCall2(t->b, fty, fn, a, 6, "shadow");
}

/* sampler2DArrayShadow: like emit_tex_shadow, but the integer `layer` selects the
 * array slice before the depth compare (gfx_tex_shadow_array_sw). */
static LLVMValueRef
emit_tex_shadow_array(struct vp_tr *t, LLVMValueRef x,
                      LLVMValueRef y, LLVMValueRef layer, LLVMValueRef ref_bits,
                      LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 7, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_shadow_array_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_shadow_array_sw", fty);
   LLVMValueRef a[7] = { t->fs_texstate, x, y, layer, ref_bits,
                         filter, lod };
   return LLVMBuildCall2(t->b, fty, fn, a, 7, "shadowarray");
}

/* samplerCubeShadow: the (sc,tc,rc) direction picks the face + projects; compare
 * against ref at that face's slice (gfx_tex_shadow_cube_sw). */
static LLVMValueRef
emit_tex_shadow_cube(struct vp_tr *t, LLVMValueRef sc,
                     LLVMValueRef tc, LLVMValueRef rc, LLVMValueRef ref_bits,
                     LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMTypeRef params[7] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 7, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_shadow_cube_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_shadow_cube_sw", fty);
   LLVMValueRef a[7] = { t->fs_texstate, sc, tc, rc, ref_bits,
                         filter, lod };
   return LLVMBuildCall2(t->b, fty, fn, a, 7, "shadowcube");
}

/* samplerCubeArrayShadow: array_index selects the cube, (sc,tc,rc) the face;
 * compare against ref at slice array_index*6 + face. */
static LLVMValueRef
emit_tex_shadow_cube_array(struct vp_tr *t, LLVMValueRef sc,
                           LLVMValueRef tc, LLVMValueRef rc, LLVMValueRef array_index,
                           LLVMValueRef ref_bits, LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMTypeRef params[8] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32, t->i32,
                             t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 8, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_shadow_cube_array_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_shadow_cube_array_sw", fty);
   LLVMValueRef a[8] = { t->fs_texstate, sc, tc, rc, array_index, ref_bits,
                         filter, lod };
   return LLVMBuildCall2(t->b, fty, fn, a, 8, "shadowcubearray");
}

/* sampler2DArray: gfx_tex_sample_array_sw(&texstate[0], x, y, layer, lod) -- sample
 * the integer `layer` slice at (x,y) of the given LOD, then unpack the A8R8G8B8
 * texel to the def's vec4. The layer stride comes from the resident descriptor. */
static void
emit_tex_array(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef x, LLVMValueRef y,
               LLVMValueRef layer, LLVMValueRef lod, LLVMValueRef filter)
{
   /* Four 32-bit lanes: a float-format texel leaves [0,1] and cannot survive the
    * packed word, and an integer texel rides as its value's bits. This is the
    * software arm; the caller merges it with the TEX unit's. */
   LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 7, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_sample_array_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[7] = { t->fs_texstate, x, y, layer, lod, filter, out };
   emit_tex_words_or(t, "gfx_tex_sample_words_f32", t->fs_texstate, x, y, layer, lod, filter,
                     out, fty, fn, a, 7);
   if (tex)
      emit_tex_unpack_f32(t, tex, out);
}

/* samplerCube: gfx_tex_sample_cube_sw(&texstate[0], sc, tc, rc, lod) -- pick the
 * face from the major axis of the (sc,tc,rc) direction, project, and sample; the
 * six faces are slices of the resident descriptor (slice_pitch apart). Unpack the
 * A8R8G8B8 texel to the def's vec4. */
static void
emit_tex_cube(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef sc, LLVMValueRef tc,
              LLVMValueRef rc, LLVMValueRef lod, LLVMValueRef filter)
{
   /* Four 32-bit lanes (see emit_tex_array); the software arm of a cube sample. */
   LLVMTypeRef params[7] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 7, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_sample_cube_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[7] = { t->fs_texstate, sc, tc, rc, lod, filter, out };
   LLVMBuildCall2(t->b, fty, fn, a, 7, "");
   if (tex)
      emit_tex_unpack_f32(t, tex, out);
}

/* samplerCubeArray: `array_index` selects the cube, (sc,tc,rc) the face; the SW
 * entry addresses the slice array_index*6 + face. */
static void
emit_tex_cube_array(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef sc,
                    LLVMValueRef tc, LLVMValueRef rc, LLVMValueRef array_index,
                    LLVMValueRef lod, LLVMValueRef filter)
{
   /* Four 32-bit lanes (see emit_tex_array); the software arm of a cube-array
    * sample. */
   LLVMTypeRef params[8] = { t->ptr, t->f32, t->f32, t->f32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 8, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_sample_cube_array_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[8] = { t->fs_texstate, sc, tc, rc, array_index, lod, filter, out };
   LLVMBuildCall2(t->b, fty, fn, a, 8, "");
   if (tex)
      emit_tex_unpack_f32(t, tex, out);
}

/* sampler3D: sample at S.23 (u,v,w). The LOD and the min/mag tap come from the
 * shared resolvers, so a 3D sample follows the same lambda rules as a 2D one. A
 * mip-linear sampler passes the Q8 lambda with the mip-linear bit set so the sampler
 * blends the two bracketing levels (full trilinear = 2 levels x 2 slices x bilinear);
 * otherwise it passes the rounded integer level (nearest-mip). The sampler picks the
 * depth slice from w (nearest slice, or a linear blend of the two bracketing slices
 * on a linear tap). A non-mipmapped sampler forces level 0.
 */
static void
emit_tex_3d(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa, LLVMValueRef u,
            LLVMValueRef v, LLVMValueRef w, LLVMValueRef lod_bits, LLVMValueRef bias_q8)
{
   /* Resolve the mip level and per-fragment tap exactly as the 2D path does -- same
    * op-to-resolver mapping as emit_tex_sw_arm -- so every sampler shape derives its
    * LOD through one implementation. textureLod takes the explicit lambda; texture()
    * and textureBias take the quad gradient, the latter adding the shader bias. */
   LLVMValueRef lod, sw_filter;
   emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &lod, &sw_filter);

   /* A float sampler takes the four-float form (see emit_tex_array); a 3D sample is
    * always software, so there is no second arm to merge. The lambda and tap above
    * are shared -- only the final call differs. */
   LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 7, false);
   LLVMValueRef fn = tex_sampler_decl(t, "gfx_tex_sample_3d_f32", fty);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef a[7] = { t->fs_texstate, u, v, w, lod, sw_filter, out };
   emit_tex_words_or(t, "gfx_tex_sample_3d_words_f32", t->fs_texstate, u, v, w, lod,
                     sw_filter, out, fty, fn, a, 7);
   emit_tex_unpack_f32(t, tex, out);
}

/* One axis's two taps, integer slice indices and the 8-bit weight of
 * the second, as gfx_tex::tex_axis_taps computes them for the repeat, mirror
 * and clamp-to-edge wraps (the driver keeps border and mirror-clamp 3D views
 * on the software sampler). `c` is the folded S.FXD_FRAC coordinate. */
static void
emit_tex_axis_taps(struct vp_tr *t, LLVMValueRef c, LLVMValueRef dim, LLVMValueRef wrap,
                   LLVMValueRef linear, LLVMValueRef *i0, LLVMValueRef *i1, LLVMValueRef *frac)
{
   LLVMTypeRef i32 = t->i32, i64 = t->i64;
   const int one = 1 << VP_TEX_FXD_FRAC;
   LLVMValueRef mask = LLVMConstInt(i32, one - 1, false);
   LLVMValueRef is_rep = LLVMBuildICmp(t->b, LLVMIntEQ, wrap,
      LLVMConstInt(i32, VX_TEX_WRAP_REPEAT, false), "w_rep");
   LLVMValueRef is_mir = LLVMBuildICmp(t->b, LLVMIntEQ, wrap,
      LLVMConstInt(i32, VX_TEX_WRAP_MIRROR, false), "w_mir");
   LLVMValueRef f_rep = LLVMBuildAnd(t->b, c, mask, "");
   LLVMValueRef sgn = LLVMBuildAShr(t->b,
      LLVMBuildShl(t->b, c, LLVMConstInt(i32, 31 - VP_TEX_FXD_FRAC, false), ""),
      LLVMConstInt(i32, 31, false), "");
   LLVMValueRef f_mir = LLVMBuildAnd(t->b, LLVMBuildXor(t->b, c, sgn, ""), mask, "");
   LLVMValueRef lo = LLVMConstInt(i32, (uint64_t)(int64_t)-one, true);
   LLVMValueRef hi = LLVMConstInt(i32, 2 * one - 1, false);
   LLVMValueRef f_clp = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, c, lo, ""), lo,
      LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, c, hi, ""), hi, c, ""), "");
   LLVMValueRef f = LLVMBuildSelect(t->b, is_rep, f_rep,
                                    LLVMBuildSelect(t->b, is_mir, f_mir, f_clp, ""), "w_f");
   LLVMValueRef x = LLVMBuildAShr(t->b,
      LLVMBuildMul(t->b, LLVMBuildSExt(t->b, f, i64, ""), LLVMBuildZExt(t->b, dim, i64, ""), ""),
      LLVMConstInt(i64, VP_TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS, false), "");
   x = LLVMBuildSub(t->b, x, LLVMBuildSelect(t->b, linear,
      LLVMConstInt(i64, 1u << (VX_TEX_SUBPIXEL_BITS - 1), false), LLVMConstInt(i64, 0, false), ""),
      "w_x");
   LLVMValueRef a = LLVMBuildTrunc(t->b,
      LLVMBuildAShr(t->b, x, LLVMConstInt(i64, VX_TEX_SUBPIXEL_BITS, false), ""), i32, "w_i0");
   *frac = LLVMBuildSelect(t->b, linear, LLVMBuildTrunc(t->b,
      LLVMBuildAnd(t->b, x, LLVMConstInt(i64, (1u << VX_TEX_SUBPIXEL_BITS) - 1, false), ""), i32, ""),
      LLVMConstInt(i32, 0, false), "w_frac");
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef last = LLVMBuildSub(t->b, dim, LLVMConstInt(i32, 1, false), "");
   for (unsigned k = 0; k < 2; k++) {
      LLVMValueRef i = k ? LLVMBuildAdd(t->b, a, LLVMConstInt(i32, 1, false), "") : a;
      LLVMValueRef neg = LLVMBuildICmp(t->b, LLVMIntSLT, i, zero, "");
      LLVMValueRef in = LLVMBuildICmp(t->b, LLVMIntULT, i, dim, "");
      LLVMValueRef rep = LLVMBuildSelect(t->b, neg, LLVMBuildAdd(t->b, i, dim, ""),
                                         LLVMBuildSub(t->b, i, dim, ""), "");
      LLVMValueRef clp = LLVMBuildSelect(t->b, neg, zero, last, "");
      LLVMValueRef r = LLVMBuildSelect(t->b, in, i,
                                       LLVMBuildSelect(t->b, is_rep, rep, clp, ""), "w_tap");
      if (k)
         *i1 = r;
      else
         *i0 = r;
   }
}

/* One HW sample of slice `z` of level `lvl` (in-slice tap `tap`), its
 * four floats in registers (emit_tex_hw_vals; `wide`/`wide4` from
 * emit_tex_wide_conds). */
static void
emit_tex_3d_slice_hw(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef lvl,
                     LLVMValueRef tap, LLVMValueRef z, LLVMValueRef wide, LLVMValueRef wide4,
                     LLVMValueRef out[4])
{
   emit_tex_hw_vals(t, u, v, emit_tex_hw_op(t, lvl, tap, z), wide, wide4, out);
}

/* c0 + (c1 - c0) * frac / 256, c0 itself where frac is 0 (TexLodLerpF4). */
static void
emit_tex_lerp4(struct vp_tr *t, LLVMValueRef c0[4], LLVMValueRef c1[4], LLVMValueRef frac,
               LLVMValueRef out[4])
{
   LLVMValueRef f = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, frac, t->f32, ""),
                                  LLVMConstReal(t->f32, 1.0 / 256.0), "t3_w");
   LLVMValueRef z = LLVMBuildICmp(t->b, LLVMIntEQ, frac, LLVMConstInt(t->i32, 0, false), "");
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef l = LLVMBuildFAdd(t->b, c0[c],
         LLVMBuildFMul(t->b, LLVMBuildFSub(t->b, c1[c], c0[c], ""), f, ""), "t3_l");
      out[c] = LLVMBuildSelect(t->b, z, c0[c], l, "");
   }
}

/* One 3D level on the unit -- the slice taps of w at the level's depth,
 * the first slice, and under a linear tap the second, blended by the slice
 * weight. `lin_any` is uniform: whether any lane can take a linear tap. */
static void
emit_tex_3d_level_hw(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef w,
                     LLVMValueRef lvl, LLVMValueRef tap, LLVMValueRef depth, LLVMValueRef wrap_w,
                     LLVMValueRef lin_any, LLVMValueRef wide, LLVMValueRef wide4,
                     LLVMValueRef out[4])
{
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef dl = LLVMBuildLShr(t->b, depth, lvl, "");
   dl = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, dl, LLVMConstInt(t->i32, 0, false), ""),
                        one, dl, "t3_dl");
   LLVMValueRef linear = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, tap, one, ""),
                                       LLVMConstInt(t->i32, 0, false), "t3_lin");
   LLVMValueRef z0, z1, fz;
   emit_tex_axis_taps(t, w, dl, wrap_w, linear, &z0, &z1, &fz);
   LLVMValueRef c0[4];
   emit_tex_3d_slice_hw(t, u, v, lvl, tap, z0, wide, wide4, c0);
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMValueRef fn = LLVMGetBasicBlockParent(bb_pre);
   LLVMBasicBlockRef bb_l = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_slice2");
   LLVMBasicBlockRef bb_m = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_slice_m");
   LLVMBuildCondBr(t->b, lin_any, bb_l, bb_m);
   LLVMPositionBuilderAtEnd(t->b, bb_l);
   LLVMValueRef c1[4], cl[4];
   emit_tex_3d_slice_hw(t, u, v, lvl, tap, z1, wide, wide4, c1);
   emit_tex_lerp4(t, c0, c1, fz, cl);
   LLVMBasicBlockRef bb_l_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_m);
   LLVMPositionBuilderAtEnd(t->b, bb_m);
   for (unsigned c = 0; c < 4; c++) {
      out[c] = LLVMBuildPhi(t->b, t->f32, "t3_lv");
      LLVMValueRef in[2] = { c0[c], cl[c] };
      LLVMBasicBlockRef bbs[2] = { bb_pre, bb_l_end };
      LLVMAddIncoming(out[c], in, bbs, 2);
   }
}

/* A nearest-only 3D sample at level `lvl`: the slice w falls in -- the folded
 * coordinate times the level's depth, which repeat and mirror keep in range and
 * clamp to edge limits to [0, depth - 1], as tex_axis_taps' nearest tap -- one
 * op, its four floats in registers. */
static void
emit_tex_3d_near_hw(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef w,
                    LLVMValueRef lvl, LLVMValueRef depth, LLVMValueRef wrap,
                    LLVMValueRef wide, LLVMValueRef wide4, LLVMValueRef out[4])
{
   LLVMTypeRef i32 = t->i32, i64 = t->i64;
   const int one = 1 << VP_TEX_FXD_FRAC;
   LLVMValueRef zero = LLVMConstInt(i32, 0, false);
   LLVMValueRef dl = LLVMBuildLShr(t->b, depth, lvl, "");
   dl = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, dl, zero, ""),
                        LLVMConstInt(i32, 1, false), dl, "t3n_dl");
   LLVMValueRef mask = LLVMConstInt(i32, one - 1, false);
   LLVMValueRef is_rep = LLVMBuildICmp(t->b, LLVMIntEQ, wrap,
      LLVMConstInt(i32, VX_TEX_WRAP_REPEAT, false), "");
   LLVMValueRef is_mir = LLVMBuildICmp(t->b, LLVMIntEQ, wrap,
      LLVMConstInt(i32, VX_TEX_WRAP_MIRROR, false), "");
   LLVMValueRef sgn = LLVMBuildAShr(t->b,
      LLVMBuildShl(t->b, w, LLVMConstInt(i32, 31 - VP_TEX_FXD_FRAC, false), ""),
      LLVMConstInt(i32, 31, false), "");
   LLVMValueRef f = LLVMBuildSelect(t->b, is_rep, LLVMBuildAnd(t->b, w, mask, ""),
      LLVMBuildSelect(t->b, is_mir, LLVMBuildAnd(t->b, LLVMBuildXor(t->b, w, sgn, ""), mask, ""),
                      w, ""), "t3n_f");
   LLVMValueRef z = LLVMBuildTrunc(t->b, LLVMBuildAShr(t->b,
      LLVMBuildMul(t->b, LLVMBuildSExt(t->b, f, i64, ""), LLVMBuildZExt(t->b, dl, i64, ""), ""),
      LLVMConstInt(i64, VP_TEX_FXD_FRAC, false), ""), i32, "");
   z = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, z, zero, ""), zero, z, "");
   LLVMValueRef last = LLVMBuildSub(t->b, dl, LLVMConstInt(i32, 1, false), "");
   z = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, z, last, ""), last, z, "t3n_z");
   emit_tex_hw_vals(t, u, v, emit_tex_hw_op(t, lvl, zero, z), wide, wide4, out);
}

/* sampler3D textureLod in descriptor mode (vp_tex_3d_hw_on). A descriptor the
 * driver marked HW_DESC (vp_texstate_desc_mark: a 3D view whose slices the
 * canonical layout addresses as layers, wrap_w not border or mirror-clamp)
 * samples on the TEX unit, the slice as the layer:
 * nearest is 1 op, linear 2 ops and a lerp, trilinear 2 levels x 2 slices
 * (4 ops, 3 lerps) -- the software sampler's slice-then-level order. Any other
 * descriptor takes emit_tex_3d's software sampler. */
static void
emit_tex_3d_arms(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa, LLVMValueRef u,
                 LLVMValueRef v, LLVMValueRef w, LLVMValueRef lod_bits, LLVMValueRef bias_q8)
{
   LLVMValueRef lod, filt;
   emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &lod, &filt);
   LLVMValueRef out = tex_f32_scratch(t);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_merge");
   /* the route reads the descriptor alone: uniform, no split/join */
   emit_tex_sw_branch(t, tex_uni(t, emit_tex_use_sw(t)), bb_sw, bb_hw);

   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   {
      LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
      LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 7, false);
      LLVMValueRef sfn = tex_sampler_decl(t, "gfx_tex_sample_3d_f32", fty);
      LLVMValueRef a[7] = { t->fs_texstate, u, v, w, lod, filt, out };
      emit_tex_words_or(t, "gfx_tex_sample_3d_words_f32", t->fs_texstate, u, v, w, lod, filt,
                        out, fty, sfn, a, 7);
   }
   /* The SW sampler returns through the slot; the HW arms keep their four
    * floats in registers and meet it in phis at the merge. */
   LLVMValueRef sv[4], nv[4];
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef idx[2] = { LLVMConstInt(t->i32, 0, false), LLVMConstInt(t->i32, c, false) };
      sv[c] = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), out, idx, 2, ""), "t3_sw");
   }
   LLVMBasicBlockRef bb_sw_end = LLVMGetInsertBlock(t->b), bb_n_end;
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
   LLVMValueRef depth = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "t3_depth");
   depth = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, depth, zero, ""),
                           LLVMConstInt(t->i32, 1, false), depth, "");
   LLVMValueRef ow = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, wrap_w), false);
   LLVMValueRef wrap_w = LLVMBuildAnd(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &ow, 1, ""), ""),
      LLVMConstInt(t->i32, 0xffff, false), "t3_wrapw");
   /* uniform: whether any lane may take a linear tap or blend two levels */
   LLVMValueRef fw = emit_tex_filter_word(t);
   LLVMValueRef lin_any = tex_uni(t, LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, fw, LLVMConstInt(t->i32, 1u | GFX_SW_TEX_FILTER_MIN_BILINEAR, false), ""),
      zero, "t3_lin_any"));
   LLVMValueRef mip_any = tex_uni(t, LLVMBuildICmp(t->b, LLVMIntEQ,
      LLVMBuildAnd(t->b, fw, LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR |
                                                  GFX_SW_TEX_FILTER_MIP_ENABLE, false), ""),
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR | GFX_SW_TEX_FILTER_MIP_ENABLE, false),
      "t3_mip_any"));
   LLVMValueRef wide, wide4;
   emit_tex_wide_conds(t, &wide, &wide4);
   LLVMValueRef mip = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, filt,
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""), zero, "t3_mip");
   LLVMValueRef li = LLVMBuildSelect(t->b, mip,
      LLVMBuildLShr(t->b, lod, LLVMConstInt(t->i32, VX_TEX_LOD_FRAC_BITS, false), ""), lod, "t3_li");
   /* A nearest-only descriptor takes one op on the slice nearest w at the
    * lane's level: no second slice, no level blend. It branches off before
    * the filtered arm's level math, so that arm keeps its code but for this
    * one branch. */
   {
      LLVMValueRef near = LLVMBuildNot(t->b, LLVMBuildOr(t->b, lin_any, mip_any, ""), "t3_near");
      LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_near");
      LLVMBasicBlockRef bb_f = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_filt");
      LLVMBuildCondBr(t->b, near, bb_n, bb_f);
      LLVMPositionBuilderAtEnd(t->b, bb_n);
      emit_tex_3d_near_hw(t, u, v, w, li, depth, wrap_w, wide, wide4, nv);
      bb_n_end = LLVMGetInsertBlock(t->b);
      LLVMBuildBr(t->b, bb_mg);
      LLVMPositionBuilderAtEnd(t->b, bb_f);
   }
   LLVMValueRef tap = LLVMBuildAnd(t->b, filt, LLVMConstInt(t->i32, 1, false), "t3_tap");
   LLVMValueRef fl = LLVMBuildSelect(t->b, mip, LLVMBuildAnd(t->b, lod,
      LLVMConstInt(t->i32, (1u << VX_TEX_LOD_FRAC_BITS) - 1, false), ""), zero, "t3_fl");
   LLVMValueRef lj = LLVMBuildAdd(t->b, li, LLVMConstInt(t->i32, 1, false), "");
   lj = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, lj,
      LLVMConstInt(t->i32, VX_TEX_LOD_MAX, false), ""), lj,
      LLVMConstInt(t->i32, VX_TEX_LOD_MAX, false), "t3_lj");
   LLVMValueRef ci[4];
   emit_tex_3d_level_hw(t, u, v, w, li, tap, depth, wrap_w, lin_any, wide, wide4, ci);
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_l2 = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_level2");
   LLVMBasicBlockRef bb_lm = LLVMAppendBasicBlockInContext(t->ctx, fn, "t3_level_m");
   LLVMBuildCondBr(t->b, mip_any, bb_l2, bb_lm);
   LLVMPositionBuilderAtEnd(t->b, bb_l2);
   LLVMValueRef cj[4], cb[4];
   emit_tex_3d_level_hw(t, u, v, w, lj, tap, depth, wrap_w, lin_any, wide, wide4, cj);
   emit_tex_lerp4(t, ci, cj, fl, cb);
   LLVMBasicBlockRef bb_l2_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_lm);
   LLVMPositionBuilderAtEnd(t->b, bb_lm);
   LLVMValueRef r[4];
   for (unsigned c = 0; c < 4; c++) {
      r[c] = LLVMBuildPhi(t->b, t->f32, "t3_v");
      LLVMValueRef in[2] = { ci[c], cb[c] };
      LLVMBasicBlockRef bbs[2] = { bb_pre, bb_l2_end };
      LLVMAddIncoming(r[c], in, bbs, 2);
   }
   LLVMBasicBlockRef bb_lm_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   LLVMValueRef fv[4];
   for (unsigned c = 0; c < 4; c++) {
      fv[c] = LLVMBuildPhi(t->b, t->f32, "t3_r");
      LLVMValueRef in[3] = { sv[c], nv[c], r[c] };
      LLVMBasicBlockRef bbs[3] = { bb_sw_end, bb_n_end, bb_lm_end };
      LLVMAddIncoming(fv[c], in, bbs, 3);
   }
   emit_tex_unpack_vals_f32(t, tex, fv);
}

/* The coordinates an implicit LOD differentiates, as floats, with each axis's
 * base-level size in texels: u (1D), u,v (2D, arrays) or u,v,w (3D). A cube's λ
 * is emit_tex_lambda_cube's. Returns how many there are. */
static unsigned
emit_tex_lod_coords(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa,
                    LLVMValueRef c[3], LLVMValueRef dims[3])
{
   const unsigned n = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1u
                    : (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) ? 3u : 2u;
   for (unsigned k = 0; k < 3; k++) {
      c[k] = k < n ? LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, k), t->f32, "") : NULL;
   }
   emit_tex_dims_f(t, dims);
   return n;
}

/* Implicit λ of a cube sample, as the reference computes it
 * (computeCubeLodFromDerivates) and llvmpipe does (lp_build_cube_lookup): the
 * quad's derivatives of the direction itself, which are smooth across a face
 * edge, carried onto each lane's own face by the quotient rule,
 * d(s/ma) = (ds * ma - s * dma) / ma^2, half a face per unit, in texels of the
 * face. Differencing the per-lane projections instead would step across the
 * edge between two faces whenever a quad straddles one. */
static LLVMValueRef
emit_tex_lambda_cube(struct vp_tr *t, unsigned coord_ssa)
{
   LLVMValueRef d[3];
   for (unsigned k = 0; k < 3; k++)
      d[k] = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, k), t->f32, "");
   LLVMValueRef dims[3];
   emit_tex_dims_f(t, dims);
   /* The face selection emit_cube_face_fx makes: x, then y, then z major. */
   LLVMValueRef ax = emit_funary_intrin(t, "fabs", d[0], 32);
   LLVMValueRef ay = emit_funary_intrin(t, "fabs", d[1], 32);
   LLVMValueRef az = emit_funary_intrin(t, "fabs", d[2], 32);
   LLVMValueRef xmaj = LLVMBuildAnd(t->b, LLVMBuildFCmp(t->b, LLVMRealOGE, ax, ay, ""),
                                    LLVMBuildFCmp(t->b, LLVMRealOGE, ax, az, ""), "cxmaj");
   LLVMValueRef ymaj = LLVMBuildAnd(t->b, LLVMBuildNot(t->b, xmaj, ""),
                                    LLVMBuildFCmp(t->b, LLVMRealOGE, ay, az, ""), "cymaj");
   /* major m, minors s and r: x-major (x; y, z), y-major (y; x, z), z-major (z; x, y) */
   LLVMValueRef m = emit_fsel(t, xmaj, d[0], emit_fsel(t, ymaj, d[1], d[2], ""), "cm");
   LLVMValueRef s = emit_fsel(t, xmaj, d[1], d[0], "cs");
   LLVMValueRef r = emit_fsel(t, xmaj, d[2], emit_fsel(t, ymaj, d[2], d[1], ""), "cr");
   LLVMValueRef inv2 = LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 0.5),
                                     LLVMBuildFMul(t->b, m, m, ""), "cinv2");
   LLVMValueRef bc[2] = {
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 1, false),
      LLVMConstInt(t->i32, (0x3c << 12) | (3 << 6) | 2, false),
   };
   LLVMValueRef len2[2];
   for (unsigned dir = 0; dir < 2; dir++) {
      LLVMValueRef dd[3];
      for (unsigned k = 0; k < 3; k++) {
         LLVMValueRef nb = LLVMBuildBitCast(t->b,
            emit_shfl(t, 6, LLVMBuildBitCast(t->b, d[k], t->i32, ""), bc[dir]), t->f32, "");
         dd[k] = LLVMBuildFSub(t->b, nb, d[k], "");
      }
      LLVMValueRef dm = emit_fsel(t, xmaj, dd[0], emit_fsel(t, ymaj, dd[1], dd[2], ""), "");
      LLVMValueRef ds = emit_fsel(t, xmaj, dd[1], dd[0], "");
      LLVMValueRef dr = emit_fsel(t, xmaj, dd[2], emit_fsel(t, ymaj, dd[2], dd[1], ""), "");
      LLVMValueRef du = LLVMBuildFMul(t->b, LLVMBuildFMul(t->b,
         LLVMBuildFSub(t->b, LLVMBuildFMul(t->b, ds, m, ""), LLVMBuildFMul(t->b, s, dm, ""), ""),
         inv2, ""), dims[0], "");
      LLVMValueRef dv = LLVMBuildFMul(t->b, LLVMBuildFMul(t->b,
         LLVMBuildFSub(t->b, LLVMBuildFMul(t->b, dr, m, ""), LLVMBuildFMul(t->b, r, dm, ""), ""),
         inv2, ""), dims[0], "");
      len2[dir] = LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b, du, du, ""),
                                LLVMBuildFMul(t->b, dv, dv, ""), "");
   }
   LLVMValueRef rho2 = emit_fsel(t,
      LLVMBuildFCmp(t->b, LLVMRealOGT, len2[0], len2[1], ""), len2[0], len2[1], "rho2");
   return LLVMBuildFMul(t->b, emit_log2_f(t, rho2), LLVMConstReal(t->f32, 0.5), "lambda_f");
}

/* The implicit λ of a sample from its coordinates' quad derivatives. */
static LLVMValueRef
emit_tex_implicit_lambda(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      return emit_tex_lambda_cube(t, coord_ssa);
   LLVMValueRef c[3], dims[3];
   const unsigned n = emit_tex_lod_coords(t, tex, coord_ssa, c, dims);
   return emit_tex_lambda_coords(t, n, c, dims);
}

/* The level and tap of a sample: textureLod's explicit λ,
 * else the implicit one from the coordinate derivatives (textureBias adds its
 * bias). A stage without derivatives has λ 0. */
static void
emit_tex_resolve_lod_for(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa,
                         LLVMValueRef lod_bits, LLVMValueRef bias_q8,
                         LLVMValueRef *out_lod, LLVMValueRef *out_filter)
{
   if (tex->op == nir_texop_txl && lod_bits) {
      emit_tex_resolve_explicit_lod(t, lod_bits, out_lod, out_filter);
      return;
   }
   LLVMValueRef lam_q = LLVMConstInt(t->i32, 0, false);
   if (t->derivs || (t->tex_has_grad && tex->op == nir_texop_txd)) {
      lam_q = LLVMBuildFPToSI(t->b, LLVMBuildFMul(t->b, emit_tex_implicit_lambda(t, tex, coord_ssa),
         LLVMConstReal(t->f32, (double)(1u << VX_TEX_LOD_FRAC_BITS)), ""), t->i32, "lambda_q");
      if (tex->op == nir_texop_txb && bias_q8) {
         lam_q = LLVMBuildAdd(t->b, lam_q, bias_q8, "lam_shbias");
      }
   }
   emit_tex_resolve_lambda(t, lam_q, out_lod, out_filter);
}

/* textureQueryLod, as the reference sampler computes it: y is the implicit λ plus
 * the sampler's mipLodBias, unclamped; x is the level that λ selects -- clamped to
 * [minLod, maxLod] (maxLod is already bounded by the view's last level), rounded
 * for a mip-nearest sampler, and 0 for a non-mipmapped one. A cube's λ comes from
 * the derivatives of the major-axis-projected direction across the face. */
static void
emit_tex_query_lod(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa)
{
   LLVMValueRef q_inv = LLVMConstReal(t->f32, 1.0 / (double)(1u << VX_TEX_LOD_FRAC_BITS));
   LLVMValueRef lam = LLVMBuildFAdd(t->b, emit_tex_implicit_lambda(t, tex, coord_ssa),
      LLVMBuildFMul(t->b, LLVMBuildSIToFP(t->b, emit_tex_lod_bias(t), t->f32, ""), q_inv, ""),
      "lodq_y");

   LLVMValueRef o_min = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, min_lod), false);
   LLVMValueRef o_max = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, max_lod), false);
   LLVMValueRef fmin = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_min, 1, ""), ""), t->f32, ""), q_inv, "");
   LLVMValueRef fmax = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_max, 1, ""), ""), t->f32, ""), q_inv, "");
   LLVMValueRef x = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOLT, lam, fmin, ""),
                                    fmin, lam, "");
   x = emit_fsel(t, LLVMBuildFCmp(t->b, LLVMRealOGT, x, fmax, ""), fmax, x, "");

   LLVMValueRef filt = emit_tex_filter_word(t);
   LLVMValueRef zero32 = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef mip_lin = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, filt,
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""), zero32, "");
   LLVMValueRef mip_en = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, filt,
      LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_MIP_ENABLE, false), ""), zero32, "");
   /* x >= 0 after the minLod clamp, so truncating x + 0.5 rounds it. */
   LLVMValueRef rounded = LLVMBuildSIToFP(t->b, LLVMBuildFPToSI(t->b,
      LLVMBuildFAdd(t->b, x, LLVMConstReal(t->f32, 0.5), ""), t->i32, ""), t->f32, "");
   x = emit_fsel(t, mip_lin, x, rounded, "");
   x = emit_fsel(t, mip_en, x, LLVMConstReal(t->f32, 0.0), "lodq_x");

   /* A null view (no levels, vp_null_texstate) has no LOD to report: both read 0. */
   LLVMValueRef o_lv = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
   LLVMValueRef tnull = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_lv, 1, ""), "tlevels"), zero32, "tnull");
   x = emit_fsel(t, tnull, LLVMConstReal(t->f32, 0.0), x, "lodq_x");
   lam = emit_fsel(t, tnull, LLVMConstReal(t->f32, 0.0), lam, "lodq_y");

   ssa_set(t, tex->def.index, 0, LLVMBuildBitCast(t->b, x, t->i32, ""));
   ssa_set(t, tex->def.index, 1, LLVMBuildBitCast(t->b, lam, t->i32, ""));
}

/* Whether a lane's sample of a cube face reads only texels of that face: a
 * nearest tap always does; a bilinear tap at (u, v) (S.VP_TEX_FXD_FRAC face
 * coordinates) does when its 2x2 footprint, floor(u * w - 1/2) and the texel
 * after it, lies inside the face at the coarsest level the sample reads -- the
 * one after the λ's integer part under a mip-linear filter, clamped to the
 * view's last level -- where a face texel is widest, so the finer level of the
 * pair is inside too. In i64: u * w reaches 2^(VP_TEX_FXD_FRAC + 14). */
static LLVMValueRef
emit_cube_lane_inside(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v,
                      LLVMValueRef lod, LLVMValueRef filter)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef mip = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, filter,
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""), zero, "cube_mip");
   LLVMValueRef up = LLVMBuildZExt(t->b, LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, lod,
      LLVMConstInt(t->i32, (1u << VX_TEX_LOD_FRAC_BITS) - 1u, false), ""), zero, ""), t->i32, "");
   LLVMValueRef lc = LLVMBuildSelect(t->b, mip, LLVMBuildAdd(t->b, LLVMBuildAShr(t->b, lod,
      LLVMConstInt(t->i32, VX_TEX_LOD_FRAC_BITS, false), ""), up, ""), lod, "cube_lc");
   LLVMValueRef o_lv = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
   LLVMValueRef last = LLVMBuildSub(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_lv, 1, ""), "clevels"), one, "");
   lc = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, lc, last, ""), last, lc, "");
   LLVMValueRef w0, h0;
   emit_tex_mip0_dims(t, &w0, &h0);
   LLVMValueRef fone = LLVMConstInt(t->i64, 1ull << VP_TEX_FXD_FRAC, false);
   LLVMValueRef in[2], c[2] = { u, v }, d[2] = { w0, h0 };
   for (unsigned a = 0; a < 2; a++) {
      LLVMValueRef wl = LLVMBuildLShr(t->b, d[a], lc, "");
      wl = LLVMBuildZExt(t->b, LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, wl, zero, ""),
                                               one, wl, ""), t->i64, "cube_wl");
      /* 2 u w >= 1 and 2 u w + 1 < 2 w, in units of 2^-VP_TEX_FXD_FRAC */
      LLVMValueRef x2 = LLVMBuildShl(t->b, LLVMBuildMul(t->b,
         LLVMBuildSExt(t->b, c[a], t->i64, ""), wl, ""), LLVMConstInt(t->i64, 1, false), "");
      LLVMValueRef hi = LLVMBuildShl(t->b, wl, LLVMConstInt(t->i64, VP_TEX_FXD_FRAC + 1, false), "");
      in[a] = LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntSGE, x2, fone, ""),
                           LLVMBuildICmp(t->b, LLVMIntSLT, LLVMBuildAdd(t->b, x2, fone, ""), hi, ""), "");
   }
   LLVMValueRef nearest = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, filter, one, ""),
                                        zero, "");
   return LLVMBuildOr(t->b, nearest, LLVMBuildAnd(t->b, in[0], in[1], ""), "cube_inside");
}

/* The neighbour of each cube face edge, for a texel one past it: entry
 * 4 * face + edge (edge 0: i = -1, 1: i = n, 2: j = -1, 3: j = n) holds the
 * neighbour face (bits 0-2) and the codes of its texel's i (bits 3-4) and j
 * (bits 5-6) as a function of the texel's index k along the edge: VP_ADJ_K k,
 * VP_ADJ_NK n - 1 - k, VP_ADJ_0 0, VP_ADJ_N1 n - 1. A code's low bit selects
 * n - 1 - k over k, its high bit a constant, 0 or n - 1 by the low bit; on a
 * face of n = 2^m texels n - 1 - k is k ^ (n - 1), so a coordinate is
 * (const ? 0 : k) ^ (low ? n - 1 : 0). This is the exact cube adjacency of GL
 * and Vulkan; the software sampler's float round trip through cube_face_dir
 * and cube_face_uv reproduces it. */
enum { VP_ADJ_K, VP_ADJ_NK, VP_ADJ_0, VP_ADJ_N1 };
#define VP_ADJ(f, ci, cj) ((uint8_t)((f) | (VP_ADJ_##ci) << 3 | (VP_ADJ_##cj) << 5))
static const uint8_t vp_cube_adj[24] = {
   /*            i = -1           i = n            j = -1           j = n */
   /* +X */ VP_ADJ(4, N1, K),  VP_ADJ(5, 0, K),   VP_ADJ(2, N1, NK), VP_ADJ(3, N1, K),
   /* -X */ VP_ADJ(5, N1, K),  VP_ADJ(4, 0, K),   VP_ADJ(2, 0, K),   VP_ADJ(3, 0, NK),
   /* +Y */ VP_ADJ(1, K, 0),   VP_ADJ(0, NK, 0),  VP_ADJ(5, NK, 0),  VP_ADJ(4, K, 0),
   /* -Y */ VP_ADJ(1, NK, N1), VP_ADJ(0, K, N1),  VP_ADJ(4, K, N1),  VP_ADJ(5, NK, N1),
   /* +Z */ VP_ADJ(1, N1, K),  VP_ADJ(0, 0, K),   VP_ADJ(2, K, N1),  VP_ADJ(3, K, 0),
   /* -Z */ VP_ADJ(0, N1, K),  VP_ADJ(1, 0, K),   VP_ADJ(2, NK, 0),  VP_ADJ(3, NK, N1),
};
#undef VP_ADJ

/* The neighbour entry of `face`'s edge `edge` (vp_cube_adj), from a private
 * constant table. */
static LLVMValueRef
emit_cube_adj(struct vp_tr *t, LLVMValueRef face, LLVMValueRef edge)
{
   LLVMTypeRef ty = LLVMArrayType(t->i8, 24);
   LLVMValueRef g = LLVMGetNamedGlobal(t->mod, "vp_cube_adj");
   if (!g) {
      LLVMValueRef e[24];
      for (unsigned k = 0; k < 24; k++)
         e[k] = LLVMConstInt(t->i8, vp_cube_adj[k], false);
      g = LLVMAddGlobal(t->mod, ty, "vp_cube_adj");
      LLVMSetInitializer(g, LLVMConstArray2(t->i8, e, 24));
      LLVMSetGlobalConstant(g, true);
      LLVMSetLinkage(g, LLVMPrivateLinkage);
   }
   /* frozen: `edge` derives from fptosi, which is poison for a NaN coordinate
    * (`face` does not); the index must not be (in range at run time: fcvt
    * saturates) */
   LLVMValueRef gi[2] = { LLVMConstInt(t->i32, 0, false), LLVMBuildFreeze(t->b,
      LLVMBuildAdd(t->b, LLVMBuildShl(t->b, face, LLVMConstInt(t->i32, 2, false), ""),
                   edge, ""), "cube_adj_i") };
   return LLVMBuildZExt(t->b, LLVMBuildLoad2(t->b, t->i8,
      LLVMBuildGEP2(t->b, ty, g, gi, 2, ""), ""), t->i32, "cube_adj");
}

/* A decoded neighbour entry: the face, and per axis the constant-select flag
 * and the n - 1 mask the along-edge index is XORed with. */
struct vp_cube_nb {
   LLVMValueRef face, cst[2], flip[2];
};

static struct vp_cube_nb
emit_cube_nb(struct vp_tr *t, LLVMValueRef ent, LLVMValueRef nm1)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   struct vp_cube_nb nb;
   nb.face = LLVMBuildAnd(t->b, ent, LLVMConstInt(t->i32, 7, false), "nb_face");
   for (unsigned a = 0; a < 2; a++) {
      nb.flip[a] = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, ent,
         LLVMConstInt(t->i32, 8u << (2 * a), false), ""), zero, ""), nm1, zero, "nb_flip");
      nb.cst[a] = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, ent,
         LLVMConstInt(t->i32, 16u << (2 * a), false), ""), zero, "nb_cst");
   }
   return nb;
}

/* The neighbour texel's coordinate on axis `a` for along-edge index k. */
static LLVMValueRef
emit_cube_nb_coord(struct vp_tr *t, const struct vp_cube_nb *nb, unsigned a, LLVMValueRef k)
{
   return LLVMBuildXor(t->b, LLVMBuildSelect(t->b, nb->cst[a], LLVMConstInt(t->i32, 0, false),
                                             k, ""), nb->flip[a], "nb_coord");
}

/* The bilinear blend of a cube level's four taps A, B, C, D (emit_cube_edge_level)
 * with the weights from the inside column (row) to the other, in float with the
 * software sampler's fused lerps (TexFilterLinearF4). The taps and weights are
 * the software sampler's; on an axis whose first column (row) is past the low
 * edge the lerp runs from the inside texel, the other way from the software
 * sampler's, so the result may differ from it in the last bits. On 8-bit texels
 * the column lerp differs by at most 2 ulp (1 in 6 texel pairs and weights);
 * the row lerp takes those full-precision results, and can differ by a few
 * hundred ulp of a near-zero result but always by less than 1.2e-7 absolute
 * (~3e-5 of an 8-bit step). On a wide format the gap scales with the texels'
 * magnitude (65504 and 2^-10 at weight 255/256: 255.875 against 255.875977),
 * within Vulkan's filtering precision.
 * A tap past two edges (D in a `corner` lane) is first the mean of the three
 * texels that meet at the corner (tex_cube_texel): A, then B, then C, summed in
 * that order; only a warp with a corner lane forms it, behind one vote (a plain
 * branch in descriptor mode, where tex_uni marks it uniform; a split and join
 * otherwise). */
static void
emit_cube_blend(struct vp_tr *t, LLVMValueRef tv[4][4], LLVMValueRef corner,
                LLVMValueRef w[2], LLVMValueRef out[4])
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_cor = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_corner");
   LLVMBasicBlockRef bb_cend = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_corner_end");
   LLVMValueRef any_cor = LLVMBuildICmp(t->b, LLVMIntNE,
      emit_vote_any(t, LLVMBuildZExt(t->b, corner, t->i32, "")), zero, "cube_any_corner");
   LLVMBasicBlockRef bb_taps = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, tex_uni(t, any_cor), bb_cor, bb_cend);
   LLVMPositionBuilderAtEnd(t->b, bb_cor);
   LLVMValueRef third = LLVMConstReal(t->f32, 1.0 / 3.0);
   LLVMValueRef dm[4];
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef m = LLVMBuildFMul(t->b, LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b,
         tv[0][c], tv[1][c], ""), tv[2][c], ""), third, "cube_cmean");
      dm[c] = emit_fsel(t, corner, m, tv[3][c], "");
   }
   LLVMBasicBlockRef bb_cor_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_cend);
   LLVMPositionBuilderAtEnd(t->b, bb_cend);
   LLVMValueRef d[4];
   for (unsigned c = 0; c < 4; c++) {
      d[c] = LLVMBuildPhi(t->b, t->f32, "cube_tap");
      LLVMValueRef inc[2] = { tv[3][c], dm[c] };
      LLVMBasicBlockRef bbs[2] = { bb_taps, bb_cor_end };
      LLVMAddIncoming(d[c], inc, bbs, 2);
   }
   LLVMValueRef sub = LLVMConstReal(t->f32, 1.0 / (1u << VX_TEX_SUBPIXEL_BITS));
   LLVMValueRef fa = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, w[0], t->f32, ""), sub, "");
   LLVMValueRef fb = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, w[1], t->f32, ""), sub, "");
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef r0 = emit_flerp(t, tv[0][c], tv[1][c], fa);
      LLVMValueRef r1 = emit_flerp(t, tv[2][c], d[c], fa);
      out[c] = emit_flerp(t, r0, r1, fb);
   }
}

/* One level of a seamless bilinear cube sample from four nearest taps of the
 * TEX unit, each on the face that holds it, and their blend (emit_cube_blend).
 * On a power-of-two face of 2^logn texels the footprint's first texel is
 * (i0, j0), with VX_TEX_SUBPIXEL_BITS weights, as tex_cube_footprint forms
 * them (u * n >> (VP_TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS) is
 * u >> (VP_TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS - logn)). Per axis one of its two
 * columns (rows) is inside the face; the other is inside too, or one past an
 * edge (i0 = -1: before it, i0 + 1 = n: after it). The taps go by that:
 * A inside on both axes, B the other column, C the other row, D both others.
 * A tap past one edge reads the neighbour face's edge texel with the same index
 * along the edge (vp_cube_adj): one neighbour per axis serves B and D, or C and
 * D. For a tap past two edges (D) the unit reads A's texel, and emit_cube_blend
 * puts the corner mean in its place. A wide format takes its own arm, so the
 * A8R8G8B8 one stays one block. */
static void
emit_cube_edge_level(struct vp_tr *t, LLVMValueRef u, LLVMValueRef v, LLVMValueRef face,
                     LLVMValueRef cube6, LLVMValueRef logn, LLVMValueRef level,
                     LLVMValueRef wide, LLVMValueRef wide4, LLVMValueRef out[4])
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false), one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef wmax = LLVMConstInt(t->i32, 1u << VX_TEX_SUBPIXEL_BITS, false);
   LLVMValueRef sh = LLVMBuildSub(t->b,
      LLVMConstInt(t->i32, VP_TEX_FXD_FRAC - VX_TEX_SUBPIXEL_BITS, false), logn, "");
   LLVMValueRef nm1 = LLVMBuildSub(t->b, LLVMBuildShl(t->b, one, logn, ""), one, "cube_nm1");
   LLVMValueRef c[2] = { u, v }, in[2], ot[2], past[2], hi[2], w[2];
   for (unsigned a = 0; a < 2; a++) {
      LLVMValueRef q = LLVMBuildSub(t->b, LLVMBuildLShr(t->b, c[a], sh, ""),
         LLVMConstInt(t->i32, 1u << (VX_TEX_SUBPIXEL_BITS - 1), false), "");
      LLVMValueRef i0 = LLVMBuildAShr(t->b, q,
         LLVMConstInt(t->i32, VX_TEX_SUBPIXEL_BITS, false), "");
      LLVMValueRef wt = LLVMBuildAnd(t->b, q,
         LLVMConstInt(t->i32, (1u << VX_TEX_SUBPIXEL_BITS) - 1u, false), "");
      LLVMValueRef lo = LLVMBuildICmp(t->b, LLVMIntSLT, i0, zero, "cube_lo");
      hi[a] = LLVMBuildICmp(t->b, LLVMIntSGE, i0, nm1, "cube_hi");
      past[a] = LLVMBuildOr(t->b, lo, hi[a], "cube_past");
      LLVMValueRef lo1 = LLVMBuildZExt(t->b, lo, t->i32, "");
      in[a] = LLVMBuildAdd(t->b, i0, lo1, "cube_in");
      ot[a] = LLVMBuildSub(t->b, LLVMBuildAdd(t->b, i0, one, ""), lo1, "cube_ot");
      w[a] = LLVMBuildSelect(t->b, lo, LLVMBuildSub(t->b, wmax, wt, ""), wt, "cube_w");
   }
   LLVMValueRef corner = LLVMBuildAnd(t->b, past[0], past[1], "cube_corner");
   LLVMValueRef only[2] = {
      LLVMBuildAnd(t->b, past[0], LLVMBuildNot(t->b, past[1], ""), ""),
      LLVMBuildAnd(t->b, past[1], LLVMBuildNot(t->b, past[0], ""), ""),
   };
   /* the neighbour across the i edge (edge 0 or 1) and the j edge (2 or 3) */
   struct vp_cube_nb nb[2];
   for (unsigned a = 0; a < 2; a++)
      nb[a] = emit_cube_nb(t, emit_cube_adj(t, face, LLVMBuildAdd(t->b,
         LLVMConstInt(t->i32, 2 * a, false), LLVMBuildZExt(t->b, hi[a], t->i32, ""), "")), nm1);

   /* A, B, C, D: the face and the (i, j) each reads */
   LLVMValueRef tf[4], ti[4], tj[4];
   tf[0] = face; ti[0] = in[0]; tj[0] = in[1];
   tf[1] = LLVMBuildSelect(t->b, past[0], nb[0].face, face, "");
   ti[1] = LLVMBuildSelect(t->b, past[0], emit_cube_nb_coord(t, &nb[0], 0, in[1]), ot[0], "");
   tj[1] = LLVMBuildSelect(t->b, past[0], emit_cube_nb_coord(t, &nb[0], 1, in[1]), in[1], "");
   tf[2] = LLVMBuildSelect(t->b, past[1], nb[1].face, face, "");
   ti[2] = LLVMBuildSelect(t->b, past[1], emit_cube_nb_coord(t, &nb[1], 0, in[0]), in[0], "");
   tj[2] = LLVMBuildSelect(t->b, past[1], emit_cube_nb_coord(t, &nb[1], 1, in[0]), ot[1], "");
   tf[3] = LLVMBuildSelect(t->b, only[0], nb[0].face,
                           LLVMBuildSelect(t->b, only[1], nb[1].face, face, ""), "");
   ti[3] = LLVMBuildSelect(t->b, only[0], emit_cube_nb_coord(t, &nb[0], 0, ot[1]),
      LLVMBuildSelect(t->b, only[1], emit_cube_nb_coord(t, &nb[1], 0, ot[0]),
                      LLVMBuildSelect(t->b, corner, in[0], ot[0], ""), ""), "");
   tj[3] = LLVMBuildSelect(t->b, only[0], emit_cube_nb_coord(t, &nb[0], 1, ot[1]),
      LLVMBuildSelect(t->b, only[1], emit_cube_nb_coord(t, &nb[1], 1, ot[0]),
                      LLVMBuildSelect(t->b, corner, in[1], ot[1], ""), ""), "");

   /* each texel's centre, (2 x + 1) / 2n, in S.VP_TEX_FXD_FRAC */
   LLVMValueRef csh1 = LLVMBuildSub(t->b, LLVMConstInt(t->i32, VP_TEX_FXD_FRAC, false),
                                    logn, "");
   LLVMValueRef half = LLVMBuildShl(t->b, one, LLVMBuildSub(t->b, csh1, one, ""), "");
   LLVMValueRef tu[4], tw[4], top[4], tv[4][4];
   for (unsigned k = 0; k < 4; k++) {
      tu[k] = LLVMBuildAdd(t->b, LLVMBuildShl(t->b, ti[k], csh1, ""), half, "");
      tw[k] = LLVMBuildAdd(t->b, LLVMBuildShl(t->b, tj[k], csh1, ""), half, "");
      top[k] = emit_tex_hw_op(t, level, zero, LLVMBuildAdd(t->b, cube6, tf[k], ""));
   }
   if (!wide) {
      emit_tex_hw_argb4(t, tu, tw, top, tv);
      emit_cube_blend(t, tv, corner, w, out);
      return;
   }
   /* the wide formats on their own arm, so the A8R8G8B8 one is one block */
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_argb");
   LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_wide");
   LLVMBasicBlockRef bb_m = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_blended");
   LLVMBuildCondBr(t->b, wide, bb_w, bb_n);
   LLVMValueRef on[4], ow[4];
   LLVMPositionBuilderAtEnd(t->b, bb_w);
   for (unsigned k = 0; k < 4; k++)
      emit_tex_hw_wide_vals(t, tu[k], tw[k], top[k], wide4, tv[k]);
   emit_cube_blend(t, tv, corner, w, ow);
   LLVMBasicBlockRef bb_w_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_m);
   LLVMPositionBuilderAtEnd(t->b, bb_n);
   emit_tex_hw_argb4(t, tu, tw, top, tv);
   emit_cube_blend(t, tv, corner, w, on);
   LLVMBasicBlockRef bb_n_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_m);
   LLVMPositionBuilderAtEnd(t->b, bb_m);
   for (unsigned c = 0; c < 4; c++) {
      out[c] = LLVMBuildPhi(t->b, t->f32, "cube_edge");
      LLVMValueRef inc[2] = { on[c], ow[c] };
      LLVMBasicBlockRef bbs[2] = { bb_n_end, bb_w_end };
      LLVMAddIncoming(out[c], inc, bbs, 2);
   }
}

/* A cube or cube-array colour sample through the TEX unit or the software
 * sampler, per descriptor: the unit reads the face the shader selects as a
 * layer (6 * cube + face, the cube index clamped to the array). A seamless
 * cube with a linear tap votes once per warp (a plain branch in descriptor
 * mode, where tex_uni marks the vote uniform; a split and join otherwise): a
 * warp whose lanes all stay inside their faces samples the unit; a warp with
 * a footprint across a face edge or corner takes four unit point taps a
 * level, each on the face that holds it, and blends them in the shader
 * (emit_cube_edge_level), when the faces are powers of two and the sampler
 * averages; any other such warp samples in software whole. A nearest tap
 * never leaves its face. */
static void
emit_tex_cube_arms(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef sc, LLVMValueRef tc,
                   LLVMValueRef rc, LLVMValueRef idx, LLVMValueRef lod, LLVMValueRef filter)
{
   t->tex_read_mask = nir_def_components_read(&tex->def) & 0xfu;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef cube = zero;
   if (idx) {
      LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
      LLVMValueRef nc = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "cubes");
      LLVMValueRef last = LLVMBuildSub(t->b, nc, LLVMConstInt(t->i32, 1, false), "");
      cube = LLVMBuildSelect(t->b,
         LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, nc, zero, ""),
                      LLVMBuildICmp(t->b, LLVMIntUGT, idx, last, ""), ""), last, idx, "cube");
   }
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_merge");
   LLVMBasicBlockRef bb_chk = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_face");
   LLVMBasicBlockRef bb_vote = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_vote");
   LLVMValueRef fw = emit_tex_filter_word(t);
   /* A texture-class variant knows it (VP_TEXKEY_SEAM_LINEAR): a nearest one
    * folds the vote and the edge arm away, and with them their registers. A
    * linear one keeps the test as it was: folded to true, the same code
    * allocated its registers worse (v_cube_l at 16 SMs: 17 stack reloads a
    * sample instead of 8, 0.64x). */
   LLVMValueRef seamless_linear = t->tex_key && !(t->tex_key & VP_TEXKEY_SEAM_LINEAR) ?
      tex_key_const(t, false) :
      LLVMBuildAnd(t->b,
         LLVMBuildICmp(t->b, LLVMIntNE,
            LLVMBuildAnd(t->b, fw, LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_SEAMLESS, false), ""),
            zero, ""),
         LLVMBuildICmp(t->b, LLVMIntNE,
            LLVMBuildAnd(t->b, fw, LLVMConstInt(t->i32,
               VX_TEX_FILTER_BILINEAR | GFX_SW_TEX_FILTER_MIN_BILINEAR, false), ""),
            zero, ""), "seamless_linear");
   /* Both tests read the descriptor alone: uniform in descriptor mode. */
   emit_tex_sw_branch(t, tex_uni(t, emit_tex_use_sw(t)), bb_sw, bb_chk);
   LLVMPositionBuilderAtEnd(t->b, bb_chk);
   LLVMValueRef u, v, face, wide, wide4;
   emit_cube_face_fx(t, sc, tc, rc, &u, &v, &face);
   LLVMBuildCondBr(t->b, tex_uni(t, seamless_linear), bb_vote, bb_hw);
   /* vote.any counts the active lanes only: an inactive lane's stale
    * coordinates send no warp to software. */
   LLVMPositionBuilderAtEnd(t->b, bb_vote);
   LLVMValueRef edge = LLVMBuildNot(t->b, emit_cube_lane_inside(t, u, v, lod, filter), "");
   LLVMValueRef any_edge = LLVMBuildICmp(t->b, LLVMIntNE,
      emit_vote_any(t, LLVMBuildZExt(t->b, edge, t->i32, "")), zero, "cube_any_edge");
   LLVMBasicBlockRef bb_echk = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_echk");
   LLVMBasicBlockRef bb_edge = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_edge");
   LLVMBuildCondBr(t->b, tex_uni(t, any_edge), bb_echk, bb_hw);

   /* A warp with a footprint across an edge or a corner: four unit taps a
    * level when the faces are powers of two and the sampler averages. */
   LLVMPositionBuilderAtEnd(t->b, bb_echk);
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef o_ld = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, logdim), false);
   LLVMValueRef o_w = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, width), false);
   LLVMValueRef o_lv = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
   LLVMValueRef logw0 = LLVMBuildAnd(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_ld, 1, ""), ""),
      LLVMConstInt(t->i32, 0xffff, false), "cube_logw");
   /* the texstate's width is the mip-0 width; a power of two equals 1 << log_w */
   LLVMValueRef pot = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_w, 1, ""), ""),
      LLVMBuildShl(t->b, one, logw0, ""), "cube_pot");
   LLVMValueRef avg = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, fw,
      LLVMConstInt(t->i32, 3u << VX_TEX_FILTER_REDUCTION_SHIFT, false), ""), zero, "");
   LLVMValueRef last = LLVMBuildSub(t->b, LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o_lv, 1, ""), ""), one, "");
   LLVMValueRef mip = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, filter,
      LLVMConstInt(t->i32, VX_TEX_FILTER_MIP_LINEAR, false), ""), zero, "");
   LLVMValueRef li = LLVMBuildSelect(t->b, mip, LLVMBuildAShr(t->b, lod,
      LLVMConstInt(t->i32, VX_TEX_LOD_FRAC_BITS, false), ""), lod, "cube_li");
   LLVMValueRef frac = LLVMBuildSelect(t->b, mip, LLVMBuildAnd(t->b, lod,
      LLVMConstInt(t->i32, (1u << VX_TEX_LOD_FRAC_BITS) - 1u, false), ""), zero, "cube_lf");
   LLVMValueRef lj = LLVMBuildAdd(t->b, li, one, "");
   lj = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, lj, last, ""), last, lj, "cube_lj");
   LLVMValueRef blend = LLVMBuildICmp(t->b, LLVMIntNE, frac, zero, "");
   LLVMValueRef logn[2], lv[2] = { li, lj };
   for (unsigned l = 0; l < 2; l++) {
      LLVMValueRef d = LLVMBuildSub(t->b, logw0, lv[l], "");
      logn[l] = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, d, zero, ""), zero, d, "");
   }
   /* a nearest tap (a lane's magnified sample under a nearest mag filter)
    * has a one-texel footprint the four-tap blend does not form */
   LLVMValueRef nearest = LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, filter, one, ""),
                                        zero, "");
   LLVMValueRef any_bad = LLVMBuildICmp(t->b, LLVMIntNE,
      emit_vote_any(t, LLVMBuildZExt(t->b, nearest, t->i32, "")), zero, "cube_any_nearest");
   LLVMValueRef edge_ok = LLVMBuildAnd(t->b, LLVMBuildAnd(t->b, pot, avg, ""),
                                       LLVMBuildNot(t->b, any_bad, ""), "cube_edge_ok");
   emit_tex_sw_branch(t, tex_uni(t, LLVMBuildNot(t->b, edge_ok, "")), bb_sw, bb_edge);

   LLVMPositionBuilderAtEnd(t->b, bb_edge);
   LLVMValueRef ew, ew4, ev[4], ev2[4];
   emit_tex_wide_conds(t, &ew, &ew4);
   LLVMValueRef cube6 = LLVMBuildMul(t->b, cube, LLVMConstInt(t->i32, 6, false), "");
   emit_cube_edge_level(t, u, v, face, cube6, logn[0], li, ew, ew4, ev);
   LLVMBasicBlockRef bb_e2 = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_edge2");
   LLVMBasicBlockRef bb_e_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "texc_edge_end");
   LLVMValueRef any_blend = LLVMBuildICmp(t->b, LLVMIntNE,
      emit_vote_any(t, LLVMBuildZExt(t->b, blend, t->i32, "")), zero, "cube_any_blend");
   LLVMBasicBlockRef bb_e1_end = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, tex_uni(t, any_blend), bb_e2, bb_e_end);
   LLVMPositionBuilderAtEnd(t->b, bb_e2);
   emit_cube_edge_level(t, u, v, face, cube6, logn[1], lj, ew, ew4, ev2);
   /* TexLodLerpF4's lerp. A lane without mip-linear filtering (frac 0), in a
    * warp where another lane blends, reads level lj too and gets ev back, except
    * that a non-finite tap at either level gives NaN ((ev2 - ev) * 0) and a -0
    * at level li may come back +0, where the software sampler returns level li:
    * only in a wide-format warp (an 8-bit texel is finite and never -0). */
   LLVMValueRef ff = LLVMBuildFMul(t->b, LLVMBuildUIToFP(t->b, frac, t->f32, ""),
      LLVMConstReal(t->f32, 1.0 / (1u << VX_TEX_LOD_FRAC_BITS)), "");
   for (unsigned c = 0; c < 4; c++)
      ev2[c] = emit_flerp(t, ev[c], ev2[c], ff);
   LLVMBasicBlockRef bb_e2_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_e_end);
   LLVMPositionBuilderAtEnd(t->b, bb_e_end);
   LLVMValueRef edv[4];
   for (unsigned c = 0; c < 4; c++) {
      edv[c] = LLVMBuildPhi(t->b, t->f32, "texc_edge");
      LLVMValueRef in[2] = { ev[c], ev2[c] };
      LLVMBasicBlockRef bbs[2] = { bb_e1_end, bb_e2_end };
      LLVMAddIncoming(edv[c], in, bbs, 2);
   }
   LLVMBasicBlockRef bb_edge_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   if (idx)
      emit_tex_cube_array(t, NULL, sc, tc, rc, idx, lod, filter);
   else
      emit_tex_cube(t, NULL, sc, tc, rc, lod, filter);
   /* The SW sampler returns through the slot; the HW arm keeps its four floats
    * in registers and meets it in phis at the merge. */
   LLVMValueRef slot = tex_f32_scratch(t), sv[4], hv[4], fv[4];
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef ix[2] = { zero, LLVMConstInt(t->i32, c, false) };
      sv[c] = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), slot, ix, 2, ""), "texc_sw");
   }
   LLVMBasicBlockRef bb_sw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   LLVMValueRef layer = LLVMBuildAdd(t->b,
      LLVMBuildMul(t->b, cube, LLVMConstInt(t->i32, 6, false), ""), face, "cube_layer");
   emit_tex_wide_conds(t, &wide, &wide4);
   emit_tex_hw_vals(t, u, v, emit_tex_hw_op(t, lod, filter, layer), wide, wide4, hv);
   LLVMBasicBlockRef bb_hw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   for (unsigned c = 0; c < 4; c++) {
      fv[c] = LLVMBuildPhi(t->b, t->f32, "texc");
      LLVMValueRef in[3] = { sv[c], hv[c], edv[c] };
      LLVMBasicBlockRef bbs[3] = { bb_sw_end, bb_hw_end, bb_edge_end };
      LLVMAddIncoming(fv[c], in, bbs, 3);
   }
   emit_tex_unpack_vals_f32(t, tex, fv);
}

/* (uf, vf) moved by a constant texel offset at the base level: offset/dim of
 * mip 0, the part of a texel offset the TEX unit's coordinate carries. */
static void
emit_tex_offset_uv(struct vp_tr *t, LLVMValueRef off_x, LLVMValueRef off_y,
                   LLVMValueRef *uf, LLVMValueRef *vf)
{
   if (!off_x && !off_y)
      return;
   LLVMValueRef w0, h0;
   emit_tex_mip0_dims(t, &w0, &h0);
   if (off_x)
      *uf = LLVMBuildFAdd(t->b, *uf,
         LLVMBuildFDiv(t->b, LLVMBuildSIToFP(t->b, off_x, t->f32, ""),
                       LLVMBuildUIToFP(t->b, w0, t->f32, ""), ""), "uoff");
   if (off_y)
      *vf = LLVMBuildFAdd(t->b, *vf,
         LLVMBuildFDiv(t->b, LLVMBuildSIToFP(t->b, off_y, t->f32, ""),
                       LLVMBuildUIToFP(t->b, h0, t->f32, ""), ""), "voff");
}

/* emit_tex_sample's 2D implicit-LOD tail when the anisotropic mode is not sw. The
 * format check (emit_tex_use_sw) picks the software sampler or the TEX unit
 * exactly as for an isotropic sample, and the software arm is today's; on the
 * unit an anisotropic descriptor composes its footprint from vx_tex probes. Under
 * a_lazy the shader resolves the level and the footprint only on the arms that
 * use them; the branches test descriptor bits, which a TEX stage's (draw-bound)
 * descriptor holds uniform, so every arm keeps the whole quad. */
static void
emit_tex_2d_ff_aniso(struct vp_tr *t, nir_tex_instr *tex, unsigned coord_ssa,
                     enum vp_aniso_mode mode, LLVMValueRef uf, LLVMValueRef vf,
                     LLVMValueRef ux, LLVMValueRef vx, LLVMValueRef ux_hw, LLVMValueRef vx_hw,
                     LLVMValueRef lod_bits, LLVMValueRef bias_q8)
{
   const bool lazy = mode == VP_ANISO_A_LAZY;
   LLVMValueRef bias_an = tex->op == nir_texop_txb ? bias_q8 : NULL;
   LLVMValueRef h_lod = NULL, h_filter = NULL;
   LLVMValueRef an_n = NULL, an_du = NULL, an_dv = NULL, an_lod = NULL, an_filter = NULL;
   LLVMValueRef use_sw = emit_tex_use_sw(t);
   LLVMValueRef an_on;
   if (!lazy) {
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &h_lod, &h_filter);
      an_on = emit_tex_aniso(t, uf, vf, bias_an, &an_n, &an_du, &an_dv, &an_lod, &an_filter);
   } else {
      an_on = emit_tex_aniso_on(t);
   }
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw");
   LLVMBasicBlockRef bb_swa = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw_aniso");
   LLVMBasicBlockRef bb_swi = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw_iso");
   LLVMBasicBlockRef bb_hw  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_hw");
   LLVMBasicBlockRef bb_hwa = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_hw_aniso");
   LLVMBasicBlockRef bb_hwi = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_hw_iso");
   LLVMBasicBlockRef bb_mg  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_merge");
   emit_tex_sw_branch(t, use_sw, bb_sw, bb_hw);

   /* software sampler: the format is beyond the unit */
   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   LLVMValueRef texel = tex_f32_scratch(t);
   if (lazy) {
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &h_lod, &h_filter);
      emit_tex_aniso(t, uf, vf, bias_an, &an_n, &an_du, &an_dv, &an_lod, &an_filter);
   }
   LLVMBuildCondBr(t->b, an_on, bb_swa, bb_swi);
   LLVMPositionBuilderAtEnd(t->b, bb_swa);
   LLVMTypeRef params[10] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32,
                              t->i32, t->i32, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 10, false);
   LLVMValueRef afn = tex_sampler_decl(t, "gfx_tex_sample_aniso_f32", fty);
   LLVMValueRef a[10] = { t->fs_texstate, ux, vx, an_du, an_dv, an_n,
                          LLVMConstInt(t->i32, 0, false), an_lod, an_filter, texel };
   LLVMBuildCall2(t->b, fty, afn, a, 10, "");
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_swi);
   emit_tex_sw_f32(t, ux, vx, h_lod, h_filter);
   LLVMBuildBr(t->b, bb_mg);

   /* TEX unit: composed footprint, or one isotropic sample */
   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   LLVMBuildCondBr(t->b, an_on, bb_hwa, bb_hwi);
   LLVMPositionBuilderAtEnd(t->b, bb_hwa);
   if (lazy)
      emit_tex_aniso(t, uf, vf, bias_an, &an_n, &an_du, &an_dv, &an_lod, &an_filter);
   if (vp_aniso_fault() == VP_ANISO_FAULT_ISOLOD) {
      if (lazy)
         emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &h_lod, &h_filter);
      an_lod = h_lod;
      an_filter = h_filter;
   }
   emit_tex_aniso_compose(t, ux, vx, an_n, an_du, an_dv, an_lod, an_filter);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_hwi);
   if (lazy)
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &h_lod, &h_filter);
   emit_tex_hw_f32(t, ux_hw, vx_hw, emit_tex_hw_op(t, h_lod, h_filter, NULL));
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   emit_tex_unpack_f32(t, tex, texel);
}

/* The descriptor-mode float sample, its channels in registers. One uniform
 * predicate, built from invariant descriptor loads (so one value serves every
 * sample of the shader), picks the fast arm: the unit reads the format (no
 * software fallback), the format is narrow (A8R8G8B8 return) and the view is
 * the identity swizzle. That arm is the bare HW sample: lod operand, vx_tex,
 * unpack. Every other descriptor takes the general arm: the SW/HW branch,
 * whose HW side keeps its channels in registers (emit_tex_hw_vals) and meets
 * the SW side's (read back from its slot) in float phis, then the swizzle. */
static void
emit_tex_sample_desc_f32(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef use_sw,
                         LLVMValueRef ux, LLVMValueRef vx, LLVMValueRef ux_hw,
                         LLVMValueRef vx_hw, LLVMValueRef h_lod, LLVMValueRef h_filter)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fast = LLVMBuildNot(t->b, use_sw, "");
   if (t->tex_key) {
      /* a texture-class variant: the fast arm is the narrow class with the
       * identity swizzle, which the key names */
      const unsigned r = tex_key_route(t);
      /* use_sw is the route's constant here: an op with a texel offset never
       * takes descriptor mode (emit_tex_desc_eligible), so tex_off_bits is
       * NULL. Kept in the predicate so the fast arm stays exact if that
       * changes (emit_tex_use_sw keeps the offset's mip test dynamic). */
      assert(!t->tex_off_bits);
      fast = LLVMBuildAnd(t->b, fast, tex_key_const(t, (r == VP_TEXKEY_ROUTE_N ||
                               !(vp_compile_tex_fmt() && t->tex_wide)) &&
                              (t->tex_key & VP_TEXKEY_SWZ_ID)), "tex_fast");
   } else {
      if (vp_compile_tex_fmt() && t->tex_wide) {
         LLVMValueRef fw = emit_tex_filter_word(t);
         fast = LLVMBuildAnd(t->b, fast, LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, fw,
            LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE, false), ""), zero, ""), "");
      }
      fast = LLVMBuildAnd(t->b, fast, LLVMBuildICmp(t->b, LLVMIntEQ, emit_tex_swizzle_word(t),
                          LLVMConstInt(t->i32, VP_TEX_SWIZZLE_IDENTITY, false), ""), "tex_fast");
   }
   const unsigned nc = MIN2(tex->def.num_components, 4);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_f = LLVMAppendBasicBlockInContext(t->ctx, fn, "texf_fast");
   LLVMBasicBlockRef bb_g = LLVMAppendBasicBlockInContext(t->ctx, fn, "texf_gen");
   LLVMBasicBlockRef bb_fm = LLVMAppendBasicBlockInContext(t->ctx, fn, "texf_merge");
   LLVMBuildCondBr(t->b, tex_uni(t, fast), bb_f, bb_g);

   LLVMPositionBuilderAtEnd(t->b, bb_f);
   LLVMValueRef byte[4], fq[4];
   tex_argb_bytes(t, emit_tex_hw(t, ux_hw, vx_hw, emit_tex_hw_op(t, h_lod, h_filter, NULL)),
                  byte);
   tex_bytes_to_f32(t, byte, fq);
   LLVMBasicBlockRef bb_f_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_fm);

   LLVMPositionBuilderAtEnd(t->b, bb_g);
   LLVMValueRef op = emit_tex_hw_op(t, h_lod, h_filter, NULL), wide = NULL, wide4 = NULL;
   emit_tex_wide_conds(t, &wide, &wide4);
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texd_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texd_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "texd_merge");
   emit_tex_sw_branch(t, tex_uni(t, use_sw), bb_sw, bb_hw);
   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   LLVMValueRef slot = emit_tex_sw_f32(t, ux, vx, h_lod, h_filter);
   LLVMValueRef sv[4], hv[4], fv[4], gv[4];
   for (unsigned c = 0; c < 4; c++) {
      LLVMValueRef idx[2] = { zero, LLVMConstInt(t->i32, c, false) };
      sv[c] = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, LLVMArrayType(t->f32, 4), slot, idx, 2, ""), "texd_sw");
   }
   LLVMBasicBlockRef bb_sw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   emit_tex_hw_vals(t, ux_hw, vx_hw, op, wide, wide4, hv);
   LLVMBasicBlockRef bb_hw_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_mg);
   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   for (unsigned c = 0; c < 4; c++) {
      fv[c] = LLVMBuildPhi(t->b, t->f32, "texd");
      LLVMValueRef in[2] = { sv[c], hv[c] };
      LLVMBasicBlockRef bbs[2] = { bb_sw_end, bb_hw_end };
      LLVMAddIncoming(fv[c], in, bbs, 2);
   }
   emit_tex_swizzle_vals_f(t, tex, fv, gv);
   LLVMBasicBlockRef bb_g_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_fm);

   LLVMPositionBuilderAtEnd(t->b, bb_fm);
   LLVMValueRef rp[4];
   for (unsigned c = 0; c < nc; c++) {
      rp[c] = LLVMBuildPhi(t->b, t->f32, "texf");
      LLVMValueRef in[2] = { fq[c], gv[c] };
      LLVMBasicBlockRef bbs[2] = { bb_f_end, bb_g_end };
      LLVMAddIncoming(rp[c], in, bbs, 2);
   }
   for (unsigned c = 0; c < nc; c++)
      ssa_set(t, tex->def.index, c, LLVMBuildBitCast(t->b, rp[c], t->i32, ""));
}

/* Descriptor-mode texelFetch of a 2D, non-array view through the unit: the
 * texel centre of integer (x, y) at integer level `lod` as a normalized Q9.23
 * coordinate, (2x + 1) << (22 - log2(level width)), sampled with the lane's
 * filter forced to point at that level. The software fetch keeps what that
 * cannot express: wide formats and descriptors the unit does not read
 * (emit_tex_use_sw); an NPOT view, whose texel centres are no shift of the
 * level's log2 size (a uniform test: the descriptor's integer width or height
 * is not the power of two its logdim names); and a warp with any lane fetching
 * outside the view -- past the level's last row or column, at a negative
 * coordinate (unsigned compare) or past the last level -- which robust image
 * access reads as zero where the unit would wrap. */
static LLVMValueRef
emit_tex_fetch_desc_f32(struct vp_tr *t, LLVMValueRef x, LLVMValueRef y, LLVMValueRef lod)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "txf_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "txf_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "txf_merge");
   LLVMValueRef wide = LLVMBuildICmp(t->b, LLVMIntNE, LLVMBuildAnd(t->b, emit_tex_filter_word(t),
      LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_HW_WIDE, false), ""), zero, "txf_wide");
   LLVMValueRef ow = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, width), false);
   LLVMValueRef oh = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, height), false);
   LLVMValueRef on = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
   LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, logdim), false);
   /* NPOT: the integer mip-0 size is not the power of two of logdim (which
    * rounds up, vp_log2u); a 0 size names a POT view by logdim alone */
   LLVMValueRef ld = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "logdim0");
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false), c15 = LLVMConstInt(t->i32, 15, false);
   LLVMValueRef p2w = LLVMBuildShl(t->b, one,
      LLVMBuildAnd(t->b, ld, LLVMConstInt(t->i32, 0xffff, false), ""), "");
   LLVMValueRef p2h = LLVMBuildShl(t->b, one,
      LLVMBuildLShr(t->b, ld, LLVMConstInt(t->i32, 16, false), ""), "");
   LLVMValueRef w0 = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &ow, 1, ""), "w0");
   LLVMValueRef h0 = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &oh, 1, ""), "h0");
   LLVMValueRef npot = LLVMBuildOr(t->b,
      LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, w0, zero, ""),
                   LLVMBuildICmp(t->b, LLVMIntNE, w0, p2w, ""), ""),
      LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, h0, zero, ""),
                   LLVMBuildICmp(t->b, LLVMIntNE, h0, p2h, ""), ""), "txf_npot");
   /* the level's size from the mip-0 log2 size; a level past 15 is outside
    * every view (VX_TEX_LOD_MAX) and is caught by the level test */
   LLVMValueRef lc = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, lod, c15, ""), lod, c15, "");
   LLVMValueRef wl = LLVMBuildLShr(t->b, p2w, lc, "");
   LLVMValueRef hl = LLVMBuildLShr(t->b, p2h, lc, "");
   LLVMValueRef nlev = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &on, 1, ""), "levels");
   /* x >= max(1, wl) is x >= wl except at wl = 0, where only x = 0 is inside */
   LLVMValueRef oob = LLVMBuildOr(t->b,
      LLVMBuildOr(t->b,
         LLVMBuildICmp(t->b, LLVMIntUGT, x, LLVMBuildSub(t->b,
            LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, wl, zero, ""), one, wl, ""), one, ""), ""),
         LLVMBuildICmp(t->b, LLVMIntUGT, y, LLVMBuildSub(t->b,
            LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, hl, zero, ""), one, hl, ""), one, ""), ""),
         ""),
      LLVMBuildICmp(t->b, LLVMIntUGE, lod, nlev, ""), "txf_oob");
   /* A warp with any active lane outside the view takes the software fetch
    * whole (it fetches the inside lanes too): vote.any counts the active lanes
    * only, so an inactive lane's stale coordinates move nothing, and the warp
    * never diverges here. The branch takes no tex_uni hint all the same: the
    * split/join the divergence pass puts around it is faster than a hinted
    * plain branch. The software arm is cold (emit_cold_branch), so the register
    * allocator keeps the saves of the values live across its calls inside that
    * arm, off the hardware path. */
   LLVMValueRef any_oob = LLVMBuildICmp(t->b, LLVMIntNE,
      emit_vote_any(t, LLVMBuildZExt(t->b, oob, t->i32, "")), zero, "txf_any_oob");
   if (t->tex_key) {
      /* a texture-class variant: the route and NPOT tests are the key's */
      const unsigned r = tex_key_route(t);
      wide = tex_key_const(t, r == VP_TEXKEY_ROUTE_W2 || r == VP_TEXKEY_ROUTE_W4);
      npot = tex_key_const(t, t->tex_key & VP_TEXKEY_NPOT);
   }
   LLVMValueRef sw = LLVMBuildOr(t->b, LLVMBuildOr(t->b, emit_tex_use_sw(t), wide, ""),
                                 LLVMBuildOr(t->b, npot, any_oob, ""), "txf_sw");
   emit_cold_branch(t, sw, bb_sw, bb_hw);

   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   LLVMValueRef out = emit_tex_fetch_f32(t, x, y, lod);
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   LLVMValueRef ol = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, logdim), false);
   LLVMValueRef logdim = LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &ol, 1, ""), "logdim");
   LLVMValueRef m16 = LLVMConstInt(t->i32, 0xffff, false);
   LLVMValueRef lw = LLVMBuildSub(t->b, LLVMBuildAnd(t->b, logdim, m16, ""), lod, "");
   LLVMValueRef lh = LLVMBuildSub(t->b, LLVMBuildLShr(t->b, logdim,
      LLVMConstInt(t->i32, 16, false), ""), lod, "");
   lw = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, lw, zero, ""), zero, lw, "");
   lh = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, lh, zero, ""), zero, lh, "");
   LLVMValueRef c22 = LLVMConstInt(t->i32, 22, false);
   LLVMValueRef u = LLVMBuildShl(t->b, LLVMBuildOr(t->b, LLVMBuildShl(t->b, x, one, ""), one, ""),
                                 LLVMBuildSub(t->b, c22, lw, ""), "txf_u");
   LLVMValueRef v = LLVMBuildShl(t->b, LLVMBuildOr(t->b, LLVMBuildShl(t->b, y, one, ""), one, ""),
                                 LLVMBuildSub(t->b, c22, lh, ""), "txf_v");
   /* point filter at level `lod` (the lane's filter: tap 0, mip 0) */
   LLVMValueRef op = LLVMBuildOr(t->b, LLVMBuildAnd(t->b, lod, LLVMConstInt(t->i32, 0xf, false), ""),
      LLVMConstInt(t->i32, 1u << VX_TEX_ARG_LANE_FILTER, false), "txf_op");
   /* the same scratch slot as the software arm's */
   emit_tex_argb_to_f32_scratch(t, emit_tex_hw(t, u, v, op));
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   return out;
}

/* A NIR texture op on the op's TEX stage (t->tex_stage) and its descriptor
 * (t->fs_texstate). The implicit λ comes from the quad's coordinate gradients, an
 * explicit one from the op, and both take the sampler's bias and LOD clamp. The
 * result is four 32-bit lanes; a shadow op returns a single depth-compare float
 * (emit_tex_shadow). */
/* An op whose level comes from a footprint: an implicit-LOD sample with quad
 * derivatives, or a textureGrad with its own gradients. Such an op may take an
 * anisotropic footprint (N probes at the level of Pmax / N). */
static bool
vp_tex_footprint_op(const struct vp_tr *t, const nir_tex_instr *tex)
{
   return (t->derivs && (tex->op == nir_texop_tex || tex->op == nir_texop_txb)) ||
          (t->tex_has_grad && tex->op == nir_texop_txd);
}

static void
emit_tex_sample(struct vp_tr *t, nir_tex_instr *tex)
{
   /* The channels the shader reads of this sample (emit_tex_hw_f32). */
   t->tex_read_mask = nir_def_components_read(&tex->def) & 0xfu;
   /* Every texture route -- the SW sampler and the HW TEX path alike -- reads the
    * resident descriptor for the filter word and the log2 dimensions. */
   if (!t->fs_texstate) {
      VP_FAIL(t);
      return;
   }
   LLVMValueRef u = NULL, v = NULL, lod_int = NULL, bias_f = NULL;
   LLVMValueRef off_x = NULL, off_y = NULL, off_z = NULL, cmp = NULL, ms_index = NULL;
   t->tex_off_bits = NULL;
   t->cur_tex = tex;
   t->tex_has_grad = false;
   unsigned coord_ssa = 0;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_coord) {
         coord_ssa = tex->src[i].src.ssa->index;
         u = ssa_get(t, tex->src[i].src.ssa->index, 0);
         v = ssa_get(t, tex->src[i].src.ssa->index, 1);
      } else if (tex->src[i].src_type == nir_tex_src_lod) {
         lod_int = ssa_get(t, tex->src[i].src.ssa->index, 0);
      } else if (tex->src[i].src_type == nir_tex_src_bias) {
         bias_f = ssa_get(t, tex->src[i].src.ssa->index, 0);
      } else if (tex->src[i].src_type == nir_tex_src_offset) {
         off_x = ssa_get(t, tex->src[i].src.ssa->index, 0);
         if (nir_src_num_components(tex->src[i].src) > 1)
            off_y = ssa_get(t, tex->src[i].src.ssa->index, 1);
         if (nir_src_num_components(tex->src[i].src) > 2)
            off_z = ssa_get(t, tex->src[i].src.ssa->index, 2);
      } else if (tex->src[i].src_type == nir_tex_src_comparator) {
         cmp = ssa_get(t, tex->src[i].src.ssa->index, 0);
      } else if (tex->src[i].src_type == nir_tex_src_ms_index) {
         ms_index = ssa_get(t, tex->src[i].src.ssa->index, 0);
      } else if (tex->op == nir_texop_txd &&
                 (tex->src[i].src_type == nir_tex_src_ddx ||
                  tex->src[i].src_type == nir_tex_src_ddy)) {
         const unsigned dir = tex->src[i].src_type == nir_tex_src_ddy;
         const unsigned nc = nir_src_num_components(tex->src[i].src);
         for (unsigned k = 0; k < 2; k++)
            t->tex_grad[dir][k] = k < nc
               ? LLVMBuildBitCast(t->b, ssa_get(t, tex->src[i].src.ssa->index, k), t->f32, "grad")
               : LLVMConstReal(t->f32, 0.0);
         t->tex_has_grad = true;
      }
   }
   /* An unnormalized-coordinate sampler (1D/2D, not arrayed) takes texel
    * coordinates: they are normalized by the level-0 dims here, so every arm
    * below sees the usual form. It is a descriptor bit, uniform per draw. */
   if (u && t->fs_texstate && !tex->is_array && tex->op != nir_texop_txf &&
       tex->op != nir_texop_txs && tex->op != nir_texop_query_levels &&
       tex->op != nir_texop_texture_samples &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || tex->sampler_dim == GLSL_SAMPLER_DIM_1D)) {
      LLVMValueRef unnorm = t->tex_key ? tex_key_const(t, t->tex_key & VP_TEXKEY_UNNORM)
         : LLVMBuildICmp(t->b, LLVMIntNE,
              LLVMBuildAnd(t->b, emit_tex_filter_word(t),
                           LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_UNNORM, false), ""),
              LLVMConstInt(t->i32, 0, false), "unnorm");
      LLVMValueRef w0, h0;
      emit_tex_mip0_dims(t, &w0, &h0);
      LLVMValueRef uf = LLVMBuildBitCast(t->b, u, t->f32, "");
      const bool has_v = v && tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
      if (t->tex_desc_mode) {
         /* The descriptor's unnormalized bit is uniform: one plain branch
          * around the divides instead of a float select per coordinate (a
          * vx_split diamond each). */
         LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
         LLVMBasicBlockRef bb_un = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_unnorm");
         LLVMBasicBlockRef bb_um = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_unnorm_m");
         LLVMValueRef vfo = has_v ? LLVMBuildBitCast(t->b, v, t->f32, "") : NULL;
         LLVMBuildCondBr(t->b, tex_uni(t, unnorm), bb_un, bb_um);
         LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
         LLVMPositionBuilderAtEnd(t->b, bb_un);
         LLVMValueRef un = LLVMBuildFDiv(t->b, uf, LLVMBuildUIToFP(t->b, w0, t->f32, ""), "");
         LLVMValueRef vn = has_v ? LLVMBuildFDiv(t->b, vfo,
                                      LLVMBuildUIToFP(t->b, h0, t->f32, ""), "") : NULL;
         LLVMBuildBr(t->b, bb_um);
         LLVMPositionBuilderAtEnd(t->b, bb_um);
         /* both phis first: a block's phis must lead it */
         LLVMValueRef pu = LLVMBuildPhi(t->b, t->f32, "u_norm");
         LLVMValueRef pv = has_v ? LLVMBuildPhi(t->b, t->f32, "v_norm") : NULL;
         LLVMValueRef iu[2] = { uf, un };
         LLVMBasicBlockRef ib[2] = { bb_pre, bb_un };
         LLVMAddIncoming(pu, iu, ib, 2);
         u = LLVMBuildBitCast(t->b, pu, t->i32, "");
         if (has_v) {
            LLVMValueRef iv[2] = { vfo, vn };
            LLVMAddIncoming(pv, iv, ib, 2);
            v = LLVMBuildBitCast(t->b, pv, t->i32, "");
         }
      } else {
         u = LLVMBuildBitCast(t->b, emit_fsel(t, unnorm,
            LLVMBuildFDiv(t->b, uf, LLVMBuildUIToFP(t->b, w0, t->f32, ""), ""), uf, "u_norm"),
            t->i32, "");
         if (has_v) {
            LLVMValueRef vf = LLVMBuildBitCast(t->b, v, t->f32, "");
            v = LLVMBuildBitCast(t->b, emit_fsel(t, unnorm,
               LLVMBuildFDiv(t->b, vf, LLVMBuildUIToFP(t->b, h0, t->f32, ""), ""), vf, "v_norm"),
               t->i32, "");
         }
      }
   }
   if (tex->op == nir_texop_query_levels) {
      LLVMValueRef o = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
      ssa_set(t, tex->def.index, 0, LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o, 1, ""), "levels"));
      return;
   }
   if (tex->op == nir_texop_texture_samples) {
      /* The descriptor's count; 0 marks a single-sample view, which has 1. */
      LLVMValueRef n = LLVMConstInt(t->i32, 1, false);
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS) {
         LLVMValueRef o = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, samples), false);
         n = LLVMBuildLoad2(t->b, t->i32,
            LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o, 1, ""), "samples");
         n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, n,
                                LLVMConstInt(t->i32, 0, false), ""),
                             LLVMConstInt(t->i32, 1, false), n, "");
      }
      /* A null view (no levels, vp_null_texstate) has no samples: robustness2
       * nullDescriptor queries read 0, not the single-sample 1 above. */
      LLVMValueRef ol = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, levels), false);
      LLVMValueRef levels = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &ol, 1, ""), "tlevels");
      n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, levels,
                             LLVMConstInt(t->i32, 0, false), "tnull"),
                          LLVMConstInt(t->i32, 0, false), n, "samples");
      ssa_set(t, tex->def.index, 0, n);
      return;
   }
   if (tex->op == nir_texop_lod) {
      emit_tex_query_lod(t, tex, coord_ssa);
      return;
   }
   /* A cube gather is taken in the face the direction selects; it precedes the
    * cube sample branches, which would otherwise take it as a plain sample. */
   if (tex->op == nir_texop_tg4 && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && u && v) {
      emit_tex_gather_cube(t, tex, coord_ssa, cmp);
      return;
   }

   /* A texel offset reaches the software sampler in the resolved filter word, which
    * applies it in texels of each level it reads. A fetch and a gather apply their
    * own (integer, or at the base level). */
   if ((off_x || off_y || off_z) && tex->op != nir_texop_txf && tex->op != nir_texop_tg4) {
      LLVMValueRef offs[3] = { off_x, off_y, off_z };
      LLVMValueRef bits = LLVMConstInt(t->i32, 0, false);
      for (unsigned k = 0; k < 3; k++) {
         if (!offs[k])
            continue;
         bits = LLVMBuildOr(t->b, bits, LLVMBuildShl(t->b,
            LLVMBuildAnd(t->b, offs[k], LLVMConstInt(t->i32, 0xf, false), ""),
            LLVMConstInt(t->i32, GFX_SW_TEX_FILTER_OFFSET_SHIFT + 4u * k, false), ""), "");
      }
      t->tex_off_bits = bits;
   }

   /* textureBias(): the shader LOD bias as signed Q(VX_TEX_LOD_FRAC_BITS). */
   LLVMValueRef bias_q8 = bias_f
      ? LLVMBuildFPToSI(t->b,
           LLVMBuildFMul(t->b, LLVMBuildBitCast(t->b, bias_f, t->f32, ""),
              LLVMConstReal(t->f32, (double)(1 << VX_TEX_LOD_FRAC_BITS)), ""),
           t->i32, "bias_q8")
      : NULL;

   /* Every array, cube and shadow sample resolves its level and tap the way the 2D
    * path does (emit_tex_resolve_lod_for). */
   LLVMValueRef r_lod = NULL, r_filter = NULL;

   /* A 1D texture is the single row of a 2D one, so it is sampled at that row's
    * centre and every 2D path -- filter, mips, wrap, compare -- applies as it
    * stands. A 1D array carries its layer, and a folded shadow reference, one
    * component earlier than a 2D one. */
   const bool is_1d = tex->sampler_dim == GLSL_SAMPLER_DIM_1D;
   const unsigned layer_comp = is_1d ? 1u : 2u;
   if (is_1d && u) {
      v = (tex->op == nir_texop_txf) ? LLVMConstInt(t->i32, 0, false)
                                     : LLVMConstInt(t->i32, 0x3f000000, false);
   }
   /* A texel buffer is a one-row texture of its elements. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF && u && tex->op == nir_texop_txf) {
      v = LLVMConstInt(t->i32, 0, false);
   }

   /* sampler2DArrayShadow: coord.z is the array layer, the comparator src (or, when
    * folded into the coord, component 3) is the reference. Select the layer slice,
    * then compare. Handled before the plain 2D-shadow branch (which drops the
    * layer) and before the array-colour branch (which drops the compare). */
   if (tex->is_shadow && tex->is_array && tex->op != nir_texop_tg4 &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || is_1d) && u && v) {
      LLVMValueRef ref = cmp ? cmp : ssa_get(t, coord_ssa, layer_comp + 1);
      LLVMValueRef zf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, layer_comp), t->f32, "");
      LLVMValueRef layer = LLVMBuildFPToSI(t->b,
         LLVMBuildFAdd(t->b, zf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "layer");
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      layer = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, layer, zero, ""), zero, layer, "");
      LLVMValueRef uf = LLVMBuildBitCast(t->b, u, t->f32, "uf");
      LLVMValueRef vf = LLVMBuildBitCast(t->b, v, t->f32, "vf");
      LLVMValueRef ux = emit_tex_coord_fx(t, uf, 0);
      LLVMValueRef vx = emit_tex_coord_fx(t, vf, 1);
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      layer = emit_tex_clamp_layer(t, layer);
      if (t->sw_tex || off_x || off_y) {
         emit_tex_shadow_store(t, tex,
            emit_tex_shadow_array(t, ux, vx, layer, ref, r_lod, r_filter));
         return;
      }
      struct vp_shadow_arms arms = emit_tex_shadow_arms_begin(t, layer);
      emit_tex_shadow_arms_end(t, tex, arms,
         emit_tex_shadow_array(t, ux, vx, layer, ref, r_lod, r_filter),
         ux, vx, layer, ref, r_lod, r_filter);
      return;
   }

   /* samplerCubeArrayShadow: coord.xyz is the direction, coord.w the array index,
    * the comparator src the reference. Select the face + project, then compare at
    * slice array_index*6 + face. Handled before the plain cube-shadow (!is_array). */
   if (tex->is_shadow && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
       tex->is_array && u && v) {
      LLVMValueRef sc = LLVMBuildBitCast(t->b, u, t->f32, "sc");
      LLVMValueRef tc = LLVMBuildBitCast(t->b, v, t->f32, "tc");
      LLVMValueRef rc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "rc");
      LLVMValueRef wf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 3), t->f32, "");
      LLVMValueRef idx = LLVMBuildFPToSI(t->b,
         LLVMBuildFAdd(t->b, wf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "cubeidx");
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      idx = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, idx, zero, ""), zero, idx, "");
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex) {
         emit_tex_shadow_store(t, tex,
            emit_tex_shadow_cube_array(t, sc, tc, rc, idx, cmp, r_lod, r_filter));
         return;
      }
      /* The unit reads the face the shader selects, as the colour cube arm. */
      LLVMValueRef fu, fv, face;
      emit_cube_face_fx(t, sc, tc, rc, &fu, &fv, &face);
      LLVMValueRef layer = LLVMBuildAdd(t->b,
         LLVMBuildMul(t->b, emit_tex_clamp_layer(t, idx), LLVMConstInt(t->i32, 6, false), ""),
         face, "cube_layer");
      struct vp_shadow_arms arms = emit_tex_shadow_arms_begin(t, layer);
      emit_tex_shadow_arms_end(t, tex, arms,
         emit_tex_shadow_cube_array(t, sc, tc, rc, idx, cmp, r_lod, r_filter),
         fu, fv, layer, cmp, r_lod, r_filter);
      return;
   }

   /* samplerCubeShadow: coord.xyz is the direction vector, the comparator src (or
    * folded coord component 3) is the reference. Select the face + project, then
    * compare. Handled before the plain 2D-shadow branch and the cube-colour branch. */
   if (tex->is_shadow && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
       !tex->is_array && u && v) {
      LLVMValueRef ref = cmp ? cmp : ssa_get(t, coord_ssa, 3);
      LLVMValueRef sc = LLVMBuildBitCast(t->b, u, t->f32, "sc");
      LLVMValueRef tc = LLVMBuildBitCast(t->b, v, t->f32, "tc");
      LLVMValueRef rc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "rc");
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex) {
         emit_tex_shadow_store(t, tex,
            emit_tex_shadow_cube(t, sc, tc, rc, ref, r_lod, r_filter));
         return;
      }
      LLVMValueRef fu, fv, face;
      emit_cube_face_fx(t, sc, tc, rc, &fu, &fv, &face);
      struct vp_shadow_arms arms = emit_tex_shadow_arms_begin(t, face);
      emit_tex_shadow_arms_end(t, tex, arms,
         emit_tex_shadow_cube(t, sc, tc, rc, ref, r_lod, r_filter),
         fu, fv, face, ref, r_lod, r_filter);
      return;
   }

   /* sampler2DShadow: the depth-compare reference is the comparator src, or, when
    * a lowering folds it in, coord component 2. Sample the depth texture, compare
    * against ref per the sampler's compareOp, and return the 0..1 result (scalar).
    * A shadow op is still nir_texop_tex/txl, so handle it before that dispatch. A
    * textureGatherCmp (tg4) is a 2x2 gather, not a single compare -- fall through. */
   if (tex->is_shadow && tex->op != nir_texop_tg4 && u && v) {
      LLVMValueRef ref = cmp ? cmp : ssa_get(t, coord_ssa, layer_comp);
      LLVMValueRef uf = LLVMBuildBitCast(t->b, u, t->f32, "uf");
      LLVMValueRef vf = LLVMBuildBitCast(t->b, v, t->f32, "vf");
      LLVMValueRef ux = emit_tex_coord_fx(t, uf, 0);
      LLVMValueRef vx = emit_tex_coord_fx(t, vf, 1);
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex || off_x || off_y) {
         emit_tex_shadow_store(t, tex, emit_tex_shadow(t, ux, vx, ref, r_lod, r_filter));
         return;
      }
      LLVMValueRef layer0 = LLVMConstInt(t->i32, 0, false);
      struct vp_shadow_arms arms = emit_tex_shadow_arms_begin(t, layer0);
      emit_tex_shadow_arms_end(t, tex, arms,
         emit_tex_shadow(t, ux, vx, ref, r_lod, r_filter),
         ux, vx, layer0, ref, r_lod, r_filter);
      return;
   }

   /* sampler2DArray: coord.z is the array layer (round to nearest, clamp >= 0);
    * that slice is sampled on the TEX unit or in software, per descriptor. Handled
    * before the 2D dispatch since an array sample is still nir_texop_tex/txl. */
   if (tex->is_array && (tex->sampler_dim == GLSL_SAMPLER_DIM_2D || is_1d) &&
       tex->op != nir_texop_txf && tex->op != nir_texop_tg4 && u && v) {
      LLVMValueRef zf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, layer_comp), t->f32, "");
      LLVMValueRef layer = LLVMBuildFPToSI(t->b,
         LLVMBuildFAdd(t->b, zf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "layer");
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      layer = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, layer, zero, ""), zero, layer, "");
      LLVMValueRef uf = LLVMBuildBitCast(t->b, u, t->f32, "");
      LLVMValueRef vf = LLVMBuildBitCast(t->b, v, t->f32, "");
      LLVMValueRef ux = emit_tex_coord_fx(t, uf, 0);
      LLVMValueRef vx = emit_tex_coord_fx(t, vf, 1);
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex) {
         emit_tex_array(t, tex, ux, vx, layer, r_lod, r_filter);
         return;
      }
      /* The TEX unit selects the slice from the layer field; it does not bound
       * it, so the layer is clamped to the array here, as the software sampler
       * clamps it. */
      LLVMValueRef od = LLVMConstInt(t->i32, offsetof(gfx_sw_texstate_t, depth), false);
      LLVMValueRef nl = LLVMBuildLoad2(t->b, t->i32,
         LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &od, 1, ""), "layers");
      LLVMValueRef last = LLVMBuildSub(t->b, nl, LLVMConstInt(t->i32, 1, false), "");
      LLVMValueRef hw_layer = LLVMBuildSelect(t->b,
         LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, nl, zero, ""),
                      LLVMBuildICmp(t->b, LLVMIntUGT, layer, last, ""), ""),
         last, layer, "hw_layer");
      LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
      LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texa_sw");
      LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "texa_hw");
      LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "texa_merge");
      emit_tex_sw_branch(t, emit_tex_use_sw(t), bb_sw, bb_hw);
      LLVMPositionBuilderAtEnd(t->b, bb_sw);
      emit_tex_array(t, NULL, ux, vx, layer, r_lod, r_filter);
      LLVMBuildBr(t->b, bb_mg);
      LLVMPositionBuilderAtEnd(t->b, bb_hw);
      /* The unit's arm samples the base level, so it takes the offset in its
       * coordinate (see the 2D arm). */
      LLVMValueRef uh = uf, vh = vf;
      emit_tex_offset_uv(t, off_x, off_y, &uh, &vh);
      emit_tex_hw_f32(t,
         (off_x || off_y) ? emit_tex_coord_fx(t, uh, 0) : ux,
         (off_x || off_y) ? emit_tex_coord_fx(t, vh, 1) : vx,
         emit_tex_hw_op(t, r_lod, r_filter, hw_layer));
      LLVMBuildBr(t->b, bb_mg);
      LLVMPositionBuilderAtEnd(t->b, bb_mg);
      emit_tex_unpack_f32(t, tex, tex_f32_scratch(t));
      return;
   }

   /* samplerCube: coord.xyz is the direction vector; the SW cube entry selects the
    * face and projects. Handled before the 2D dispatch (a cube sample is still
    * nir_texop_tex/txl). */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !tex->is_array &&
       tex->op != nir_texop_txf && u && v) {
      LLVMValueRef sc = LLVMBuildBitCast(t->b, u, t->f32, "");
      LLVMValueRef tc = LLVMBuildBitCast(t->b, v, t->f32, "");
      LLVMValueRef rc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "");
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex) {
         emit_tex_cube(t, tex, sc, tc, rc, r_lod, r_filter);
         return;
      }
      emit_tex_cube_arms(t, tex, sc, tc, rc, NULL, r_lod, r_filter);
      return;
   }

   /* samplerCubeArray: coord.xyz is the direction, coord.w the array index. The
    * SW entry addresses the slice array_index*6 + face. Handled before the plain
    * cube (which requires !is_array) and the 2D dispatch. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && tex->is_array &&
       !tex->is_shadow && tex->op != nir_texop_txf && u && v) {
      LLVMValueRef sc = LLVMBuildBitCast(t->b, u, t->f32, "");
      LLVMValueRef tc = LLVMBuildBitCast(t->b, v, t->f32, "");
      LLVMValueRef rc = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "");
      LLVMValueRef wf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 3), t->f32, "");
      LLVMValueRef idx = LLVMBuildFPToSI(t->b,
         LLVMBuildFAdd(t->b, wf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "cubeidx");
      LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
      idx = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, idx, zero, ""), zero, idx, "");
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_int, bias_q8, &r_lod, &r_filter);
      if (t->sw_tex) {
         emit_tex_cube_array(t, tex, sc, tc, rc, idx, r_lod, r_filter);
         return;
      }
      emit_tex_cube_arms(t, tex, sc, tc, rc, idx, r_lod, r_filter);
      return;
   }

   /* texelFetch: integer (x,y,lod), no wrap/filter/mip -- the coord and lod are
    * already integers, so skip the float->fixed conversion below. */
   if (tex->op == nir_texop_txf) {
      if (!u || !v) {
         mesa_logw("vortexpipe: vp_nir_to_llvm: texelFetch missing coord");
         VP_FAIL(t);
         return;
      }
      LLVMValueRef lod = lod_int ? lod_int : LLVMConstInt(t->i32, 0, false);
      /* texelFetchOffset: the offset is a texel delta added to the integer coord. */
      LLVMValueRef x = off_x ? LLVMBuildAdd(t->b, u, off_x, "") : u;
      LLVMValueRef y = off_y ? LLVMBuildAdd(t->b, v, off_y, "") : v;
      /* 2D array: coord.z is the integer layer slice; 3D: the depth slice,
       * which the fetch addresses as a layer of the level. */
      const bool fetch_3d = tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
      LLVMValueRef layer = tex->is_array ? ssa_get(t, coord_ssa, layer_comp)
                         : fetch_3d ? ssa_get(t, coord_ssa, 2)
                                    : LLVMConstInt(t->i32, 0, false);
      if (fetch_3d && off_z)
         layer = LLVMBuildAdd(t->b, layer, off_z, "");
      /* An isampler/usampler must yield the stored integer; everything else takes
       * the float path, where a float-format texel keeps its real magnitude (its
       * range is not [0,1]) and a non-float format decodes to the same [0,1]
       * channels the packed-ARGB unpack yields. Branch on the base type only --
       * the size bits are not guaranteed. */
      nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
      if (base == nir_type_int || base == nir_type_uint) {
         emit_tex_unpack_i32(t, tex, emit_tex_fetch_i32(t, x, y, lod, layer));
      } else if (tex->is_array || fetch_3d) {
         emit_tex_unpack_f32(t, tex, emit_tex_fetch_array_f32(t, x, y, layer, lod));
      } else if (t->tex_desc_mode && !t->sw_tex) {
         emit_tex_unpack_f32(t, tex, emit_tex_fetch_desc_f32(t, x, y, lod));
      } else {
         emit_tex_unpack_f32(t, tex, emit_tex_fetch_f32(t, x, y, lod));
      }
      return;
   }

   /* texelFetch of a multisample image: the texel in sample ms_index's plane. */
   if (tex->op == nir_texop_txf_ms) {
      if (!u || !v || !ms_index) {
         mesa_logw("vortexpipe: vp_nir_to_llvm: multisample texelFetch missing coord");
         VP_FAIL(t);
         return;
      }
      LLVMValueRef layer = tex->is_array ? ssa_get(t, coord_ssa, 2)
                                         : LLVMConstInt(t->i32, 0, false);
      const bool is_int = nir_alu_type_get_base_type(tex->dest_type) == nir_type_int ||
                          nir_alu_type_get_base_type(tex->dest_type) == nir_type_uint;
      emit_tex_fetch_ms(t, tex, u, v, layer, ms_index, is_int);
      return;
   }

   /* textureSize: a dimension query from the descriptor, no coord/sample. Also the
    * intermediate a lowered textureGrad emits to scale its gradients. */
   if (tex->op == nir_texop_txs) {
      emit_tex_size(t, tex, lod_int);
      return;
   }

   /* textureGather: the 2x2 footprint's `comp` channel at the base level. */
   if (tex->op == nir_texop_tg4) {
      if (!u || !v) {
         mesa_logw("vortexpipe: vp_nir_to_llvm: textureGather missing coord");
         VP_FAIL(t);
         return;
      }
      LLVMValueRef guf = LLVMBuildBitCast(t->b, u, t->f32, "");
      LLVMValueRef gvf = LLVMBuildBitCast(t->b, v, t->f32, "");
      /* textureGatherOffset: the 2x2 footprint shifts by whole texels. */
      emit_tex_offset_uv(t, off_x, off_y, &guf, &gvf);
      LLVMValueRef gux = emit_tex_coord_fx(t, guf, 0);
      LLVMValueRef gvx = emit_tex_coord_fx(t, gvf, 1);
      LLVMValueRef glayer = NULL;
      if (tex->is_array) {
         LLVMValueRef zf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "");
         LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
         glayer = LLVMBuildFPToSI(t->b,
            LLVMBuildFAdd(t->b, zf, LLVMConstReal(t->f32, 0.5), ""), t->i32, "glayer");
         glayer = LLVMBuildSelect(t->b,
            LLVMBuildICmp(t->b, LLVMIntSLT, glayer, zero, ""), zero, glayer, "");
      }
      /* textureGatherCmp (sampler2DShadow): compare each tap against the reference. */
      if (tex->is_shadow) {
         emit_tex_gather_cmp(t, tex, gux, gvx,
            cmp ? cmp : ssa_get(t, coord_ssa, tex->is_array ? 3 : 2), glayer);
      } else if (t->sw_tex || nir_alu_type_get_base_type(tex->dest_type) != nir_type_float) {
         emit_tex_gather(t, tex, gux, gvx, glayer);
      } else {
         emit_tex_gather_arms(t, tex, gux, gvx, glayer);
      }
      return;
   }

   /* Accept auto-LOD (tex) and explicit-LOD/bias (txl/txb) sampling. Ray-tracing
    * and compute shaders emit txl since they have no implicit derivatives. */
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txb &&
       !(tex->op == nir_texop_txd && t->tex_has_grad)) {
      mesa_logw("vortexpipe: vp_nir_to_llvm: unsupported texture op %d", tex->op);
      VP_FAIL(t);
      return;
   }
   if (!u || !v) {
      mesa_logw("vortexpipe: vp_nir_to_llvm: texture op %d: no %s coordinate "
                "component (unsupported sampler dimensionality)",
                tex->op, u ? "second" : "first");
      VP_FAIL(t);
      return;
   }

   LLVMValueRef uf = LLVMBuildBitCast(t->b, u, t->f32, "uf");
   LLVMValueRef vf = LLVMBuildBitCast(t->b, v, t->f32, "vf");

   /* float UV -> the TEX unit's S.23 fixed-point coordinate. */
   LLVMValueRef ux = emit_tex_coord_fx(t, uf, 0);
   LLVMValueRef vx = emit_tex_coord_fx(t, vf, 1);

   /* The fixed-function arm samples the base level only, so its texel offset is
    * offset/dim of that level, added to the coordinate. */
   LLVMValueRef ux_hw = ux, vx_hw = vx;
   if (off_x || off_y) {
      LLVMValueRef uh = uf, vh = vf;
      emit_tex_offset_uv(t, off_x, off_y, &uh, &vh);
      ux_hw = emit_tex_coord_fx(t, uh, 0);
      vx_hw = emit_tex_coord_fx(t, vh, 1);
   }

   /* The explicit-LOD source, as the raw f32 bits every LOD resolver expects; an op
    * without one never reads it. */
   LLVMValueRef lod_bits = lod_int ? lod_int : LLVMConstInt(t->i32, 0, false);

   /* sampler3D: the third coordinate selects the depth slice (SW-sampled). */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array) {
      LLVMValueRef wf = LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, "wf");
      LLVMValueRef wx = emit_tex_coord_fx(t, wf, 2);
      if (!t->sw_tex && t->tex_desc_mode && vp_tex_3d_hw_on()) {
         emit_tex_3d_arms(t, tex, coord_ssa, ux, vx, wx, lod_bits, bias_q8);
         return;
      }
      emit_tex_3d(t, tex, coord_ssa, ux, vx, wx, lod_bits, bias_q8);
      return;
   }

   /* Sample. Implicit-LOD `texture()` on a HW-TEX device: a mipmapped sampler
    * (texstate.filter mip-enable bit) routes to the SW sampler, which resolves the
    * min/mag tap per fragment and the mip level (nearest or trilinear); a non-
    * mipmapped sampler stays on the fast HW TEX path at the base level. mip-enable is
    * a uniform descriptor bit, so the branch never diverges. On a TEX-less device
    * (t->sw_tex) every sample is software. Explicit-LOD/bias (txl/txb) have no
    * derivatives and take the base level.
    *
    * The sample travels as four 32-bit lanes -- a float-format texel leaves [0,1] and
    * cannot survive the packed 8-bit word, and an integer texel rides as its value's
    * bits -- so the HW arm expands its packed word into the same lanes. */
   if (t->sw_tex) {
      /* TEX-less device: software always. The SW arm resolves min/mag + mip itself
       * (a non-mipmapped sampler falls out as magnified -> base level). An
       * anisotropic sampler walks its footprint in software (the sw route's
       * gfx_tex_sample_aniso_f32), as on a TEX device. */
      if (vp_tex_footprint_op(t, tex)) {
         LLVMValueRef an_n, an_du, an_dv, an_lod, an_filter;
         LLVMValueRef an_on = emit_tex_aniso(t, uf, vf, tex->op == nir_texop_txb ? bias_q8 : NULL,
                                             &an_n, &an_du, &an_dv, &an_lod, &an_filter);
         LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
         LLVMBasicBlockRef bb_an  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw_aniso");
         LLVMBasicBlockRef bb_iso = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw_iso");
         LLVMBasicBlockRef bb_mg  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw_merge");
         LLVMValueRef texel = tex_f32_scratch(t);
         LLVMBuildCondBr(t->b, an_on, bb_an, bb_iso);
         LLVMPositionBuilderAtEnd(t->b, bb_an);
         LLVMTypeRef params[10] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32,
                                    t->i32, t->i32, t->ptr };
         LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 10, false);
         LLVMValueRef afn = tex_sampler_decl(t, "gfx_tex_sample_aniso_f32", fty);
         LLVMValueRef a[10] = { t->fs_texstate, ux, vx, an_du, an_dv, an_n,
                                LLVMConstInt(t->i32, 0, false), an_lod, an_filter, texel };
         LLVMBuildCall2(t->b, fty, afn, a, 10, "");
         LLVMBuildBr(t->b, bb_mg);
         LLVMPositionBuilderAtEnd(t->b, bb_iso);
         emit_tex_sw_arm(t, tex, coord_ssa, ux, vx, lod_bits, bias_q8);
         LLVMBuildBr(t->b, bb_mg);
         LLVMPositionBuilderAtEnd(t->b, bb_mg);
         emit_tex_unpack_f32(t, tex, texel);
         return;
      }
      emit_tex_unpack_f32(t, tex,
                          emit_tex_sw_arm(t, tex, coord_ssa, ux, vx, lod_bits, bias_q8));
      return;
   }

   /* Route to the SW sampler when the format is above the FF set (the FF unit has
    * no decoder or texel stride for it), or a texel offset meets a mipmapped
    * sampler; otherwise the fast HW path. All are uniform
    * descriptor bits, so the branch never diverges (derivatives safe). Every integer
    * and float format sets the extended-format bit, so the HW unit never sees one.
    *
    * A border wrap is NOT among them: the unit carries a border colour of its own
    * and substitutes the taps that leave the texture. A mipmapped border sampler
    * still lands in software, on the mip bit -- which is the one border combination
    * the unit has no test for. */
   /* An implicit-LOD 2D sample without a texel offset may walk an anisotropic
    * footprint on the TEX unit (VORTEXPIPE_TEX_ANISO, emit_tex_2d_ff_aniso). */
   const enum vp_aniso_mode amode =
      (!t->tex_off_bits && vp_tex_footprint_op(t, tex))
      ? vp_aniso_mode() : VP_ANISO_SW;
   if (amode != VP_ANISO_SW) {
      emit_tex_2d_ff_aniso(t, tex, coord_ssa, amode, uf, vf, ux, vx, ux_hw, vx_hw, lod_bits,
                           bias_q8);
      return;
   }
   /* The level and tap are resolved once, before the branch (the derivatives
    * need the whole quad), and both arms sample with them: the TEX unit takes
    * them in its lod operand. */
   LLVMValueRef h_lod, h_filter;
   emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_bits, bias_q8, &h_lod, &h_filter);
   LLVMValueRef use_sw = emit_tex_use_sw(t);
   /* An anisotropic sampler walks its footprint in software; it is a descriptor
    * property, so the branch below stays uniform. */
   LLVMValueRef an_on = NULL, an_n = NULL, an_du = NULL, an_dv = NULL, an_lod = NULL, an_filter = NULL;
   if (vp_tex_footprint_op(t, tex)) {
      an_on = emit_tex_aniso(t, uf, vf, tex->op == nir_texop_txb ? bias_q8 : NULL,
                             &an_n, &an_du, &an_dv, &an_lod, &an_filter);
      use_sw = LLVMBuildOr(t->b, use_sw, an_on, "");
   }
   if (t->tex_desc_mode && !an_on && !tex_dest_is_int(tex)) {
      emit_tex_sample_desc_f32(t, tex, use_sw, ux, vx, ux_hw, vx_hw, h_lod, h_filter);
      return;
   }
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_sw = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_sw");
   LLVMBasicBlockRef bb_hw = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_hw");
   LLVMBasicBlockRef bb_mg = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_merge");
   emit_tex_sw_branch(t, use_sw, bb_sw, bb_hw);

   LLVMPositionBuilderAtEnd(t->b, bb_sw);
   LLVMValueRef texel_sw = tex_f32_scratch(t);
   if (an_on) {
      LLVMBasicBlockRef bb_an = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_aniso");
      LLVMBasicBlockRef bb_iso = LLVMAppendBasicBlockInContext(t->ctx, fn, "tex_iso");
      LLVMBuildCondBr(t->b, an_on, bb_an, bb_iso);
      LLVMPositionBuilderAtEnd(t->b, bb_an);
      LLVMTypeRef params[10] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32,
                                 t->i32, t->i32, t->ptr };
      LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), params, 10, false);
      LLVMValueRef afn = tex_sampler_decl(t, "gfx_tex_sample_aniso_f32", fty);
      LLVMValueRef a[10] = { t->fs_texstate, ux, vx, an_du, an_dv, an_n,
                             LLVMConstInt(t->i32, 0, false), an_lod, an_filter, texel_sw };
      LLVMBuildCall2(t->b, fty, afn, a, 10, "");
      LLVMBuildBr(t->b, bb_mg);
      LLVMPositionBuilderAtEnd(t->b, bb_iso);
   }
   emit_tex_sw_f32(t, ux, vx, h_lod, h_filter);
   LLVMBuildBr(t->b, bb_mg);

   LLVMPositionBuilderAtEnd(t->b, bb_hw);
   emit_tex_hw_f32(t, ux_hw, vx_hw, emit_tex_hw_op(t, h_lod, h_filter, NULL));
   LLVMBuildBr(t->b, bb_mg);

   /* Both arms filled the one scratch slot, so there is nothing to merge: the slot
    * is the entry block's alloca, which dominates this block whichever arm ran. */
   LLVMPositionBuilderAtEnd(t->b, bb_mg);
   emit_tex_unpack_f32(t, tex, texel_sw);
}

/* A sparse op's residency code, its last result component: whether the texels the
 * op reads lie on bound pages, asked at the coordinates and level the op itself
 * takes. A gather reads the base level. */
static void
emit_tex_residency(struct vp_tr *t, nir_tex_instr *tex)
{
   unsigned coord_ssa = 0;
   bool has_coord = false;
   LLVMValueRef lod_src = NULL, bias_f = NULL;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_coord) {
         coord_ssa = tex->src[i].src.ssa->index;
         has_coord = true;
      } else if (tex->src[i].src_type == nir_tex_src_lod) {
         lod_src = ssa_get(t, tex->src[i].src.ssa->index, 0);
      } else if (tex->src[i].src_type == nir_tex_src_bias) {
         bias_f = ssa_get(t, tex->src[i].src.ssa->index, 0);
      }
   }
   const unsigned rc = tex->def.num_components - 1;
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   if (!has_coord) {
      ssa_set(t, tex->def.index, rc, LLVMConstInt(t->i32, 1, false));
      return;
   }
   const bool is_1d = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                      tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
   const bool is_3d = tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
   const bool is_cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const unsigned layer_comp = is_1d ? 1u : 2u;
   LLVMValueRef u, v, w = zero, z = zero, lod = zero, filter = zero;
   uint32_t flags = 0;
   if (tex->op == nir_texop_txf) {
      u = ssa_get(t, coord_ssa, 0);
      v = is_1d ? zero : ssa_get(t, coord_ssa, 1);
      if (is_3d) {
         w = ssa_get(t, coord_ssa, 2);
         flags |= GFX_SW_TEX_RES_3D;
      } else if (tex->is_array) {
         z = ssa_get(t, coord_ssa, layer_comp);
      }
      lod = lod_src ? lod_src : zero;
      flags |= GFX_SW_TEX_RES_FETCH;
   } else if (is_cube) {
      u = ssa_get(t, coord_ssa, 0);
      v = ssa_get(t, coord_ssa, 1);
      w = ssa_get(t, coord_ssa, 2);
      if (tex->is_array) {
         z = LLVMBuildFPToSI(t->b, LLVMBuildFAdd(t->b,
            LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 3), t->f32, ""),
            LLVMConstReal(t->f32, 0.5), ""), t->i32, "");
      }
      flags |= GFX_SW_TEX_RES_CUBE;
   } else {
      u = emit_tex_coord_fx(t, LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 0), t->f32, ""), 0);
      v = is_1d ? LLVMConstInt(t->i32, 1u << (VP_TEX_FXD_FRAC - 1), false)
                : emit_tex_coord_fx(t,
                     LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 1), t->f32, ""), 1);
      if (is_3d) {
         w = emit_tex_coord_fx(t, LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, 2), t->f32, ""), 2);
         flags |= GFX_SW_TEX_RES_3D;
      } else if (tex->is_array) {
         z = LLVMBuildFPToSI(t->b, LLVMBuildFAdd(t->b,
            LLVMBuildBitCast(t->b, ssa_get(t, coord_ssa, layer_comp), t->f32, ""),
            LLVMConstReal(t->f32, 0.5), ""), t->i32, "");
      }
   }
   if (tex->op != nir_texop_txf && tex->op != nir_texop_tg4) {
      LLVMValueRef bias_q8 = bias_f
         ? LLVMBuildFPToSI(t->b, LLVMBuildFMul(t->b, LLVMBuildBitCast(t->b, bias_f, t->f32, ""),
              LLVMConstReal(t->f32, (double)(1 << VX_TEX_LOD_FRAC_BITS)), ""), t->i32, "")
         : NULL;
      emit_tex_resolve_lod_for(t, tex, coord_ssa, lod_src, bias_q8, &lod, &filter);
   } else if (tex->op == nir_texop_tg4) {
      /* A gather reads the 2x2 footprint of the base level whatever the
       * sampler's filter. */
      filter = LLVMConstInt(t->i32, VX_TEX_FILTER_BILINEAR, false);
   }
   z = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, z, zero, ""), zero, z, "");
   LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 8, false);
   LLVMValueRef fn = LLVMGetNamedFunction(t->mod, "gfx_tex_residency_sw");
   if (!fn)
      fn = vp_lib_fn(t, "gfx_tex_residency_sw", fty);
   LLVMValueRef a[8] = { t->fs_texstate, u, v, w, z, lod, filter,
                         LLVMConstInt(t->i32, flags, false) };
   ssa_set(t, tex->def.index, rc, LLVMBuildCall2(t->b, fty, fn, a, 8, "resident"));
}

/* Round a float texture result to the 16-bit destination NIR may have narrowed it
 * to. lavapipe runs nir_opt_16bit_tex_image, which turns a float tex/txb/txd/txl/
 * txf/txf_ms/tg4 whose every use is an f2f16 or pack_half_2x16 into one with a
 * 16-bit def (Quake II RTX's TAA packs texelFetch(motion).xy so). Every sample path
 * above leaves each component as its f32 bit pattern, but a 16-bit float lane holds
 * the half's bits (as_float), so a consumer would read the f32's low mantissa half.
 * Convert once here, after the op, for every path including the swizzle's 0.0/1.0.
 * An integer def needs nothing: a 16-bit integer consumer reads the low half
 * (norm_int_src), which is what the folded i2i16/u2u16 kept. */
static void
emit_tex_narrow_dest(struct vp_tr *t, nir_tex_instr *tex)
{
   if (tex->def.bit_size != 16 ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return;
   for (unsigned c = 0; c < tex->def.num_components && c < VP_MAXC; c++) {
      LLVMValueRef v = ssa_get(t, tex->def.index, c);
      if (!v)
         continue;
      LLVMValueRef f = LLVMTypeOf(v) == t->f32 ? v : LLVMBuildBitCast(t->b, v, t->f32, "");
      ssa_set(t, tex->def.index, c, from_float(t, f, 16));
   }
}

/* Whether `def` is computed from a read_first_invocation (searched through
 * every source, `depth` levels deep; true when the search gives up). */
static bool vp_def_reads_first_lane(nir_def *def, unsigned depth);

struct vp_first_lane_walk {
   unsigned depth;
   bool found;
};

static bool
vp_src_reads_first_lane(nir_src *src, void *data)
{
   struct vp_first_lane_walk *w = data;
   w->found = vp_def_reads_first_lane(src->ssa, w->depth);
   return !w->found;
}

static bool
vp_def_reads_first_lane(nir_def *def, unsigned depth)
{
   nir_instr *in = def->parent_instr;
   if (in->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(in)->intrinsic == nir_intrinsic_read_first_invocation)
      return true;
   if (in->type == nir_instr_type_load_const || in->type == nir_instr_type_undef)
      return false;
   if (in->type == nir_instr_type_phi || depth == 0)
      return true;
   struct vp_first_lane_walk w = { depth - 1, false };
   nir_foreach_src(in, vp_src_reads_first_lane, &w);
   return w.found;
}

/* The op's texture and sampler handles are uniform across the warp (NIR
 * divergence analysis): its descriptor-mode sample needs no handle loop, as one
 * VX_CSR_TEX_DESC write serves the warp. A handle that is uniform only through
 * nir_lower_non_uniform_access's read_first_invocation does not count: inside
 * that lowering's `first == handle` branch the device compiler may substitute
 * the lane's own handle for the broadcast one, so only the handle loop keeps
 * the CSR write uniform there. */
static bool
emit_tex_handle_uniform(struct vp_tr *t, nir_tex_instr *tex)
{
   if (!t->divergence_valid)
      return false;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if ((tex->src[i].src_type == nir_tex_src_texture_handle ||
           tex->src[i].src_type == nir_tex_src_sampler_handle) &&
          (nir_src_is_divergent(&tex->src[i].src) ||
           vp_def_reads_first_lane(tex->src[i].src.ssa, 16)))
         return false;
   }
   return true;
}

/* Descriptor-mode TEX (VX_ISA_EXT_TEX_DESC): which bindless ops of a non-fragment
 * stage go through emit_tex_desc. An explicit-LOD float sample (textureLod, and
 * textureGrad, which lavapipe lowers to it) of a 1D/2D, array or cube view, a
 * textureGather of a non-array view and a texelFetch of a 2D non-array view,
 * without a comparison, texel offset or residency code: the ops the stage path
 * samples on the unit with the LOD resolved in the shader. Everything else (and
 * a fragment shader, whose quads need the derivatives the per-handle loop would
 * split) keeps the software sampler. VORTEXPIPE_TEX_DESC=0 turns it off. */
static bool
emit_tex_desc_eligible(struct vp_tr *t, nir_tex_instr *tex)
{
   static int env = -1;
   if (env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_DESC");
      env = !(e && e[0] == '0');
   }
   if (!env || !vp_compile_tex_desc() || t->is_fs)
      return false;
   /* a 2D shadow textureLod, compared on the unit against the descriptor's
    * compare function (VX_ISA_EXT_TEX_DESC_CMP: a vx_tex_cmp naming the warp's
    * VX_CSR_TEX_DESC, the function in the filter word, vp_texstate_desc_mark) */
   const bool shadow = tex->is_shadow && vp_compile_tex_desc_cmp() && tex->op == nir_texop_txl &&
                       !tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
   const bool tg4 = tex->op == nir_texop_tg4 && !tex->is_array;
   const bool txf = tex->op == nir_texop_txf && !tex->is_array &&
                    tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
   /* textureGrad kept by lavapipe (1D/2D, not arrayed or shadow): its
    * footprint takes the anisotropic route (emit_tex_2d_ff_aniso) */
   const bool txd = tex->op == nir_texop_txd && !tex->is_array &&
                    tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE;
   if ((tex->op != nir_texop_txl && !tg4 && !txf && !txd) || (tex->is_shadow && !shadow) || tex->is_sparse ||
       tex->def.bit_size != 32)
      return false;
   if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return false;
   if (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       (nir_tex_instr_src_index(tex, nir_tex_src_comparator) >= 0 && !shadow))
      return false;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
      return true;
   case GLSL_SAMPLER_DIM_CUBE:
      return !tex->is_array;
   case GLSL_SAMPLER_DIM_3D:
      return !tex->is_array && vp_tex_3d_hw_on();
   default:
      return false;
   }
}

/* Descriptor-mode TEX: one request for the active lanes, which all hold the
 * handle `h` (the descriptor's address): set the warp's VX_CSR_TEX_DESC and emit
 * the stage path's sample with `h` as its uniform descriptor, the HW arm naming
 * the descriptor (t->tex_desc_mode). The result lands in tex->def. */
static void
emit_tex_desc_csrw(struct vp_tr *t, LLVMValueRef h)
{
   char s[48];
   snprintf(s, sizeof s, "csrw %u, $0", (unsigned)VX_CSR_TEX_DESC);
   /* VX_CSR_TEX_DESC is XLEN bits wide: the handle is a full device address */
   LLVMTypeRef at[1] = { LLVMTypeOf(h) };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), at, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fty, s, strlen(s), "r", 1, true, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[1] = { h };
   LLVMValueRef call = vp_convergent(t, LLVMBuildCall2(t->b, fty, ia, a, 1, ""));
   /* Only a keyed (hardware-route) variant lets LICM hoist the descriptor
    * fields past the csrw: in a loop that can call the software sampler they
    * stay live across the call and spill. Other kernels keep them in the loop. */
   if (t->tex_key)
      vp_returns(t, call);
}

/* VORTEXPIPE_TEX_DESC_BAD=1: a known-bad control for tests/vulkan/tex_desc --
 * the warp's VX_CSR_TEX_DESC is written once, ahead of the handle loop, with
 * its first active lane's handle, instead of on every trip. */
static bool
emit_tex_desc_bad_csrw(void)
{
   static int bad = -1;
   if (bad < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_DESC_BAD");
      bad = e && e[0] == '1';
   }
   return bad;
}

/* Texture-class variants: the key byte the kernel is compiled with for `tex`,
 * from the fixed descriptor pair it names (vp_nir_tex_keyed), or 0 for none. */
static uint8_t
tex_key_for(const struct vp_tr *t, const nir_tex_instr *tex)
{
   struct vp_tex_pair p;
   if (!t->tex_keys || !vp_tex_instr_pair(tex, &p))
      return 0;
   for (unsigned i = 0; i < t->tex_keys->n; i++) {
      if (!memcmp(&t->tex_keys->pair[i], &p, sizeof p)) {
         const uint8_t k = t->tex_keys->key[i];
         /* vp_cs_select keys hardware routes only: a software route runs the
          * generic kernel */
         assert(!(k & VP_TEXKEY_VALID) || (k & VP_TEXKEY_ROUTE) != VP_TEXKEY_ROUTE_SW);
         return (k & VP_TEXKEY_VALID) ? k : 0;
      }
   }
   return 0;
}

static LLVMValueRef
tex_desc_u32(struct vp_tr *t, size_t off, const char *name)
{
   LLVMValueRef o = LLVMConstInt(t->i32, off, false);
   return LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildGEP2(t->b, t->i8, t->fs_texstate, &o, 1, ""), name);
}

/* VORTEXPIPE_TEX_KEY_CHECK: classify the descriptor the op reads, as
 * vp_tex_key_of does on the host, and OR 1 into the word at
 * VP_DESC_SLOT_TEXKEY when it is not the class t->tex_key names. */
static void
emit_tex_key_check(struct vp_tr *t)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false), one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef fw = emit_tex_filter_word(t);
#define TK_BIT(v, m) LLVMBuildICmp(t->b, LLVMIntNE, \
      LLVMBuildAnd(t->b, (v), LLVMConstInt(t->i32, (m), false), ""), zero, "")
   LLVMValueRef desc = TK_BIT(fw, GFX_SW_TEX_FILTER_HW_DESC);
   LLVMValueRef wide = TK_BIT(fw, GFX_SW_TEX_FILTER_HW_WIDE);
   LLVMValueRef wide4 = TK_BIT(fw, GFX_SW_TEX_FILTER_HW_WIDE4);
   LLVMValueRef route = LLVMBuildSelect(t->b, desc,
      LLVMBuildSelect(t->b, wide,
         LLVMBuildSelect(t->b, wide4, LLVMConstInt(t->i32, VP_TEXKEY_ROUTE_W4, false),
                         LLVMConstInt(t->i32, VP_TEXKEY_ROUTE_W2, false), ""),
         LLVMConstInt(t->i32, VP_TEXKEY_ROUTE_N, false), ""),
      LLVMConstInt(t->i32, VP_TEXKEY_ROUTE_SW, false), "tk_route");
   LLVMValueRef k = LLVMBuildOr(t->b, route, LLVMConstInt(t->i32, VP_TEXKEY_VALID, false), "");
#define TK_OR(c, m) k = LLVMBuildOr(t->b, k, LLVMBuildSelect(t->b, (c), \
      LLVMConstInt(t->i32, (m), false), zero, ""), "")
   TK_OR(LLVMBuildICmp(t->b, LLVMIntEQ, emit_tex_swizzle_word(t),
                       LLVMConstInt(t->i32, VP_TEX_SWIZZLE_IDENTITY, false), ""), VP_TEXKEY_SWZ_ID);
   TK_OR(TK_BIT(fw, GFX_SW_TEX_FILTER_UNNORM), VP_TEXKEY_UNNORM);
   TK_OR(LLVMBuildICmp(t->b, LLVMIntUGT, tex_desc_u32(t, offsetof(gfx_sw_texstate_t, aniso), ""),
                       one, ""), VP_TEXKEY_ANISO);
   LLVMValueRef ld = tex_desc_u32(t, offsetof(gfx_sw_texstate_t, logdim), "");
   LLVMValueRef c31 = LLVMConstInt(t->i32, 31, false);
   LLVMValueRef p2w = LLVMBuildShl(t->b, one,
      LLVMBuildAnd(t->b, ld, c31, ""), "");
   LLVMValueRef p2h = LLVMBuildShl(t->b, one,
      LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, ld, LLVMConstInt(t->i32, 16, false), ""), c31, ""), "");
   LLVMValueRef w0 = tex_desc_u32(t, offsetof(gfx_sw_texstate_t, width), "");
   LLVMValueRef h0 = tex_desc_u32(t, offsetof(gfx_sw_texstate_t, height), "");
   LLVMValueRef npot = LLVMBuildOr(t->b,
      LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, w0, zero, ""),
                   LLVMBuildICmp(t->b, LLVMIntNE, w0, p2w, ""), ""),
      LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntNE, h0, zero, ""),
                   LLVMBuildICmp(t->b, LLVMIntNE, h0, p2h, ""), ""), "");
   TK_OR(npot, VP_TEXKEY_NPOT);
   TK_OR(LLVMBuildAnd(t->b, TK_BIT(fw, GFX_SW_TEX_FILTER_SEAMLESS),
                      TK_BIT(fw, VX_TEX_FILTER_BILINEAR | GFX_SW_TEX_FILTER_MIN_BILINEAR), ""),
         VP_TEXKEY_SEAM_LINEAR);
#undef TK_OR
#undef TK_BIT
   LLVMValueRef si = LLVMConstInt(t->i32, VP_DESC_SLOT_TEXKEY, false);
   LLVMValueRef flag = LLVMBuildLoad2(t->b, t->i64,
      LLVMBuildGEP2(t->b, t->i64, t->cbuf, &si, 1, ""), "texkey_flag");
   LLVMValueRef bad = LLVMBuildAnd(t->b,
      LLVMBuildICmp(t->b, LLVMIntNE, k, LLVMConstInt(t->i32, t->tex_key, false), ""),
      LLVMBuildICmp(t->b, LLVMIntNE, flag, LLVMConstInt(t->i64, 0, false), ""), "texkey_bad");
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_bad = LLVMAppendBasicBlockInContext(t->ctx, fn, "texkey_bad");
   LLVMBasicBlockRef bb_ok = LLVMAppendBasicBlockInContext(t->ctx, fn, "texkey_ok");
   emit_cold_branch(t, bad, bb_bad, bb_ok);
   LLVMPositionBuilderAtEnd(t->b, bb_bad);
   LLVMBuildAtomicRMW(t->b, LLVMAtomicRMWBinOpOr, LLVMBuildIntToPtr(t->b, flag, t->ptr, ""),
                      one, LLVMAtomicOrderingMonotonic, /*singleThread*/ false);
   LLVMBuildBr(t->b, bb_ok);
   LLVMPositionBuilderAtEnd(t->b, bb_ok);
}

static void
emit_tex_desc_take(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef h)
{
   if (!emit_tex_desc_bad_csrw())
      emit_tex_desc_csrw(t, h);
   LLVMValueRef saved_ts = t->fs_texstate;
   const bool saved_sw = t->sw_tex, saved_wide = t->tex_wide;
   const unsigned saved_stage = t->tex_stage;
   t->fs_texstate = LLVMBuildIntToPtr(t->b, LLVMBuildZExtOrBitCast(t->b, h, t->i64, ""), t->ptr,
                                      "desc_texstate");
   t->sw_tex = false;
   t->tex_wide = true;
   t->tex_stage = 0;
   t->tex_desc_mode = true;
   if (t->tex_key && t->tex_key_check && t->cbuf)
      emit_tex_key_check(t);
   emit_tex_sample(t, tex);
   t->tex_desc_mode = false;
   t->fs_texstate = saved_ts;
   t->sw_tex = saved_sw;
   t->tex_wide = saved_wide;
   t->tex_stage = saved_stage;
}

/* Descriptor-mode TEX: a bindless sample of a non-fragment stage. The handle --
 * the address of the texture's resident descriptor, `ts_addr` -- may differ per
 * lane, while the unit reads one descriptor per request (VX_CSR_TEX_DESC is
 * warp-uniform). So the warp walks its distinct handles: each trip takes the
 * handle of the lowest lane still to sample, and the lanes holding it sample
 * with that descriptor as a uniform one -- the stage path's TEX/software routing
 * on its bits (emit_tex_use_sw, descriptor mode), its wide-format arms on its
 * class -- writing their result to a private slot. A dynamically uniform handle
 * takes one trip. */
static void
emit_tex_desc(struct vp_tr *t, nir_tex_instr *tex, LLVMValueRef ts_addr)
{
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   const unsigned nc = tex->def.num_components;
   LLVMTypeRef i1 = LLVMInt1TypeInContext(t->ctx);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   /* the handle at XLEN bits: at XLEN 64 a descriptor's address needs 64 */
   LLVMValueRef h = LLVMBuildIntCast2(t->b, ts_addr, t->iptr, false, "desc_h");
   /* A warp-uniform handle: one trip, so no loop, ballots or result slots. */
   if (emit_tex_handle_uniform(t, tex) && !emit_tex_desc_bad_csrw()) {
      /* a texture-class variant samples its fixed pairs as the key's class */
      t->tex_key = tex_key_for(t, tex);
      emit_tex_desc_take(t, tex, h);
      t->tex_key = 0;
      return;
   }
   /* Any other op takes the loop, a dynamically uniform handle one trip: NIR's own
    * non-uniform lowering (nir_lower_non_uniform_access, which clears
    * texture_non_uniform) wraps the op in a readfirstlane loop whose body the
    * device compiler runs once for all lanes after predication -- each with its
    * own handle, which is right for a per-lane access and wrong for a
    * warp-uniform VX_CSR_TEX_DESC. Only this loop's trips make it uniform. */
   /* The per-lane result slots, allocated in the entry block (tex_f32_scratch). */
   LLVMValueRef res[4];
   {
      LLVMBasicBlockRef cur = LLVMGetInsertBlock(t->b);
      LLVMValueRef first = LLVMGetFirstInstruction(t->entry);
      if (first)
         LLVMPositionBuilderBefore(t->b, first);
      else
         LLVMPositionBuilderAtEnd(t->b, t->entry);
      for (unsigned c = 0; c < nc; c++)
         res[c] = LLVMBuildAlloca(t->b, t->i32, "desc_res");
      LLVMPositionBuilderAtEnd(t->b, cur);
   }
   if (emit_tex_desc_bad_csrw()) {
      LLVMValueRef all = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
      emit_tex_desc_csrw(t, emit_shfl_idx(t, h, emit_int_intrin(t, "cttz", all)));
   }
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_loop = LLVMAppendBasicBlockInContext(t->ctx, fn, "desc_loop");
   LLVMBasicBlockRef bb_take = LLVMAppendBasicBlockInContext(t->ctx, fn, "desc_take");
   LLVMBasicBlockRef bb_next = LLVMAppendBasicBlockInContext(t->ctx, fn, "desc_next");
   LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(t->ctx, fn, "desc_exit");
   LLVMBuildBr(t->b, bb_loop);

   /* done: this lane has sampled. The loop runs while any lane has not. */
   LLVMPositionBuilderAtEnd(t->b, bb_loop);
   LLVMValueRef done = LLVMBuildPhi(t->b, i1, "desc_done");
   LLVMValueRef todo = emit_ballot(t, LLVMBuildZExt(t->b, LLVMBuildNot(t->b, done, ""),
                                                   t->i32, ""));
   LLVMValueRef low = emit_int_intrin(t, "cttz", todo);
   LLVMValueRef h0 = emit_shfl_idx(t, h, low);
   LLVMValueRef take = LLVMBuildAnd(t->b, LLVMBuildNot(t->b, done, ""),
                                    LLVMBuildICmp(t->b, LLVMIntEQ, h, h0, ""), "desc_take");
   LLVMBuildCondBr(t->b, take, bb_take, bb_next);

   LLVMPositionBuilderAtEnd(t->b, bb_take);
   emit_tex_desc_take(t, tex, h0);
   for (unsigned c = 0; c < nc; c++) {
      LLVMValueRef v = ssa_get(t, tex->def.index, c);
      if (LLVMTypeOf(v) != t->i32)
         v = LLVMBuildBitCast(t->b, v, t->i32, "");
      LLVMBuildStore(t->b, v, res[c]);
   }
   LLVMBasicBlockRef bb_take_end = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_next);

   LLVMPositionBuilderAtEnd(t->b, bb_next);
   LLVMValueRef done2 = LLVMBuildPhi(t->b, i1, "desc_done2");
   LLVMValueRef in2[2] = { LLVMConstInt(i1, 1, false), done };
   LLVMBasicBlockRef bb2[2] = { bb_take_end, bb_loop };
   LLVMAddIncoming(done2, in2, bb2, 2);
   LLVMValueRef left = emit_ballot(t, LLVMBuildZExt(t->b, LLVMBuildNot(t->b, done2, ""),
                                                   t->i32, ""));
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, left, zero, ""), bb_loop, bb_exit);

   LLVMValueRef in1[2] = { LLVMConstInt(i1, 0, false), done2 };
   LLVMBasicBlockRef bb1[2] = { bb_pre, bb_next };
   LLVMAddIncoming(done, in1, bb1, 2);

   LLVMPositionBuilderAtEnd(t->b, bb_exit);
   for (unsigned c = 0; c < nc; c++)
      ssa_set(t, tex->def.index, c, LLVMBuildLoad2(t->b, t->i32, res[c], "desc_r"));
}

/* Descriptors and texture headers do not change while a dispatch runs (the
 * tcache and descriptor rows never see writes either), so a load from a
 * texture header (the descriptor-mode texstate) or of a header's address from
 * a descriptor sideband is marked !invariant.load: LLVM then CSEs and hoists the
 * per-descriptor fields (LOD clamp, level sizes, swizzle, format class) across
 * the samples instead of re-reading them per sample, past the software
 * fallback's calls. */
static bool
vp_value_name_is(LLVMValueRef v, const char *prefix)
{
   size_t n = 0;
   const char *nm = LLVMGetValueName2(v, &n);
   return nm && n >= strlen(prefix) && !strncmp(nm, prefix, strlen(prefix));
}

static void
mark_texstate_invariant(struct vp_tr *t, LLVMValueRef fn)
{
   const unsigned kind = LLVMGetMDKindIDInContext(t->ctx, "invariant.load", 14);
   LLVMValueRef md = LLVMMetadataAsValue(t->ctx, LLVMMDNodeInContext2(t->ctx, NULL, 0));
   for (LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(fn); bb; bb = LLVMGetNextBasicBlock(bb)) {
      for (LLVMValueRef in = LLVMGetFirstInstruction(bb); in; in = LLVMGetNextInstruction(in)) {
         if (LLVMGetInstructionOpcode(in) != LLVMLoad)
            continue;
         if (vp_value_name_is(in, "texstate_addr") || vp_value_name_is(in, "cbuftab64")) {
            LLVMSetMetadata(in, kind, md);
            continue;
         }
         LLVMValueRef p = LLVMGetOperand(in, 0);
         while (p && LLVMIsAGetElementPtrInst(p))
            p = LLVMGetOperand(p, 0);
         /* a texture header, or the stage's descriptor table (set bases,
          * sidebands: the descriptor sets do not change during a dispatch) */
         if (p && ((LLVMIsAIntToPtrInst(p) && vp_value_name_is(p, "desc_texstate")) ||
                   (t->cbuf && p == t->cbuf)))
            LLVMSetMetadata(in, kind, md);
      }
   }
}

/* A texture op. The fragment entry is handed its resident texture descriptor as a
 * kernel argument. Every other stage (compute, and the ray-tracing megashader built
 * on it) samples bindlessly: the texture handle is the device address of the
 * sampled image's lp_descriptor, and its slot in the blob indexes that blob's
 * sideband (VP_DESC_SLOT_SIDEBAND) for the device address of the texture's
 * resident gfx_sw_texstate_t -- a modern GPU's texture header pool, indexed by
 * handle. The handle may differ per lane, so the sample runs
 * on the per-thread SW sampler; the FF TEX unit's DCR-banked stages cannot be
 * indexed by a descriptor. In a stage without derivatives only explicit-LOD,
 * fetch and query ops are well defined. */
static void
emit_tex(struct vp_tr *t, nir_tex_instr *tex)
{
   if (t->is_fs && !t->fs_bindless_tex) {
      /* The op's stage: the one its descriptor was given. An op with no
       * handle samples the stage-0 texture the draw captured. */
      t->tex_stage = 0;
      struct vp_tex_pair p;
      if (vp_tex_instr_pair(tex, &p)) {
         for (unsigned k = 0; k < t->num_tex_stages; k++) {
            if (t->tex_stage_off[k] == p.tex_off && t->tex_stage_cbuf[k] == p.tex_cbuf &&
                t->tex_stage_smp_off[k] == p.smp_off && t->tex_stage_smp_cbuf[k] == p.smp_cbuf)
               t->tex_stage = k;
         }
      }
      LLVMValueRef saved_ts = t->fs_texstate;
      if (t->tex_stage && t->fs_texstate)
         t->fs_texstate = LLVMBuildGEP2(t->b, t->i8, t->fs_texstate,
            (LLVMValueRef[]){ LLVMConstInt(t->i32,
               t->tex_stage * sizeof(gfx_sw_texstate_t), false) }, 1, "texstate_stage");
      emit_tex_sample(t, tex);
      if (tex->is_sparse && t->fs_texstate)
         emit_tex_residency(t, tex);
      t->fs_texstate = saved_ts;
      t->tex_stage = 0;
      return;
   }
   LLVMValueRef handle = NULL;
   for (unsigned i = 0; i < tex->num_srcs; i++)
      if (tex->src[i].src_type == nir_tex_src_texture_handle)
         handle = ssa_get(t, tex->src[i].src.ssa->index, 0);
   if (!handle ||
       (!t->derivs &&
        tex->op != nir_texop_txl && tex->op != nir_texop_txf &&
        tex->op != nir_texop_txf_ms && tex->op != nir_texop_txd &&
        tex->op != nir_texop_txs && tex->op != nir_texop_tg4 &&
        tex->op != nir_texop_query_levels && tex->op != nir_texop_texture_samples)) {
      mesa_logw("vortexpipe: vp_nir_to_llvm: texture op %d in a stage without "
                "derivatives needs a bindless handle and an explicit LOD", tex->op);
      VP_FAIL(t);
      return;
   }
   if (LLVMTypeOf(handle) != t->i64)
      handle = LLVMBuildZExt(t->b, handle, t->i64, "");
   LLVMValueRef ts_addr = NULL;
   struct vp_tex_pair p;
   if (vp_tex_instr_pair(tex, &p) &&
       (p.smp_cbuf != p.tex_cbuf || p.smp_off != p.tex_off)) {
      /* A separate sampler: the pair's own entry, built from both descriptors. */
      for (int k = 0; k < t->num_tex_pairs; k++) {
         const struct vp_tex_pair *q = &t->tex_pairs[k];
         if (q->tex_cbuf == p.tex_cbuf && q->tex_off == p.tex_off &&
             q->smp_cbuf == p.smp_cbuf && q->smp_off == p.smp_off) {
            LLVMValueRef si = LLVMConstInt(t->i32, VP_DESC_SLOT_TEXPAIR, false);
            LLVMValueRef base = LLVMBuildLoad2(t->b, t->i64,
               LLVMBuildGEP2(t->b, t->i64, t->cbuf, &si, 1, ""), "texpairs");
            ts_addr = LLVMBuildAdd(t->b, base,
               LLVMConstInt(t->i64, (uint64_t)k * sizeof(gfx_sw_texstate_t), false), "texpair");
            break;
         }
      }
   }
   struct vp_tex_partner pt;
   if (!ts_addr && vp_tex_instr_partner(tex, &pt) > 0) {
      /* One half indexed, the other fixed: the indexed descriptor's slot in
       * the fixed one's partner table. */
      int j = 0;
      while (j < t->num_tex_partners && memcmp(&t->tex_partners[j], &pt, sizeof pt))
         j++;
      const nir_tex_src_type idx_src = pt.kind == VP_TEX_PARTNER_SAMPLER
         ? nir_tex_src_texture_handle : nir_tex_src_sampler_handle;
      const int ii = nir_tex_instr_src_index(tex, idx_src);
      nir_def *idef = tex->src[ii].src.ssa;
      const int ci = vp_desc_addr_cbuf(idef, 0);
      if (j == t->num_tex_partners || ci < 0 || ci >= (int)GFX_FS_DESC_SLOTS || !t->cbuf) {
         mesa_logw("vortexpipe: vp_nir_to_llvm: texture partner not found");
         VP_FAIL(t);
         return;
      }
      LLVMValueRef iv = ssa_get(t, idef->index, 0);
      if (LLVMTypeOf(iv) != t->i64)
         iv = LLVMBuildZExt(t->b, iv, t->i64, "");
      LLVMValueRef pi = LLVMConstInt(t->i32, VP_DESC_SLOT_PARTNER, false);
      LLVMValueRef bi = LLVMConstInt(t->i32, (unsigned)ci, false);
      LLVMValueRef dir = LLVMBuildLoad2(t->b, t->i64,
         LLVMBuildGEP2(t->b, t->i64, t->cbuf, &pi, 1, ""), "partners");
      LLVMValueRef tab = LLVMBuildLoad2(t->b, t->i64, LLVMBuildIntToPtr(t->b,
         LLVMBuildAdd(t->b, dir, LLVMConstInt(t->i64,
            ((uint64_t)j * GFX_FS_DESC_SLOTS + (unsigned)ci) * sizeof(uint64_t), false), ""),
         t->ptr, ""), "partnertab");
      LLVMValueRef base = LLVMBuildLoad2(t->b, t->i64,
         LLVMBuildGEP2(t->b, t->i64, t->cbuf, &bi, 1, ""), "setbase");
      LLVMValueRef slot = LLVMBuildLShr(t->b, LLVMBuildSub(t->b, iv, base, ""),
         LLVMConstInt(t->i64, util_logbase2(sizeof(struct lp_descriptor)), false), "slot");
      ts_addr = LLVMBuildLoad2(t->b, t->i64, LLVMBuildIntToPtr(t->b,
         LLVMBuildAdd(t->b, tab, LLVMBuildShl(t->b, slot, LLVMConstInt(t->i64, 3, false), ""), ""),
         t->ptr, ""), "texstate_addr");
   }
   if (!ts_addr) {
      /* The texture header of the handle's slot, from its blob's sideband. */
      nir_def *hdef = NULL;
      for (unsigned i = 0; i < tex->num_srcs; i++)
         if (tex->src[i].src_type == nir_tex_src_texture_handle)
            hdef = tex->src[i].src.ssa;
      LLVMValueRef ent = emit_desc_sideband(t, hdef, handle);
      if (!ent)
         return;
      ts_addr = LLVMBuildLoad2(t->b, t->i64,
         LLVMBuildIntToPtr(t->b, ent, t->ptr, ""), "texstate_addr");
   }
   if (emit_tex_desc_eligible(t, tex)) {
      emit_tex_desc(t, tex, ts_addr);
      return;
   }
   LLVMValueRef saved_ts = t->fs_texstate;
   bool saved_sw = t->sw_tex;
   t->fs_texstate = LLVMBuildIntToPtr(t->b, ts_addr, t->ptr, "texstate");
   t->sw_tex = true;
   emit_tex_sample(t, tex);
   if (tex->is_sparse)
      emit_tex_residency(t, tex);
   t->fs_texstate = saved_ts;
   t->sw_tex = saved_sw;
}

/* A NIR phi -> one LLVM phi per component. The incoming values are
 * wired up by emit_cfg's deferred pass, once every block + value
 * exists (a loop's header phi reads a value defined in its body). */
static void
emit_phi(struct vp_tr *t, nir_phi_instr *phi)
{
   LLVMTypeRef ty = (phi->def.bit_size == 64) ? t->i64
                  : (phi->def.bit_size == 1)
                       ? LLVMInt1TypeInContext(t->ctx) : t->i32;
   for (unsigned c = 0; c < phi->def.num_components; c++)
      ssa_set(t, phi->def.index, c, LLVMBuildPhi(t->b, ty, "phi"));
}

static bool
emit_instr(struct vp_tr *t, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      emit_load_const(t, nir_instr_as_load_const(instr));
      break;
   case nir_instr_type_alu:
      emit_alu(t, nir_instr_as_alu(instr));
      break;
   case nir_instr_type_deref:
      emit_deref(t, nir_instr_as_deref(instr));
      break;
   case nir_instr_type_intrinsic:
      emit_intrinsic(t, nir_instr_as_intrinsic(instr));
      break;
   case nir_instr_type_tex:
      emit_tex(t, nir_instr_as_tex(instr));
      emit_tex_narrow_dest(t, nir_instr_as_tex(instr));
      break;
   case nir_instr_type_phi:
      emit_phi(t, nir_instr_as_phi(instr));
      break;
   case nir_instr_type_undef: {
      /* an undefined SSA value -- zero of the def's width is a safe
       * materialization (the type must match its later uses / phis). */
      nir_undef_instr *u = nir_instr_as_undef(instr);
      LLVMTypeRef ut = u->def.bit_size == 64 ? t->i64
                     : u->def.bit_size == 1  ? LLVMInt1TypeInContext(t->ctx)
                                             : t->i32;
      for (unsigned c = 0; c < u->def.num_components; c++)
         ssa_set(t, u->def.index, c, LLVMConstInt(ut, 0, false));
      break;
   }
   case nir_instr_type_jump:
      break;   /* the branch is realised from the block's successors */
   default:
      mesa_logw("vortexpipe: vp_nir_to_llvm: unhandled nir_instr_type %d",
                (int)instr->type);
      VP_FAIL(t);
      break;
   }
   return t->ok;
}

/* Translate a function's control-flow graph. One LLVM basic block per
 * NIR block; the branch out of each is taken straight from NIR's
 * per-block successors -- a following nir_if becomes a conditional
 * branch, a lone successor an unconditional one, the end block a
 * return. NIR phis become LLVM phis whose incoming edges are wired in
 * a deferred pass, once every block + value exists. */
static void
emit_cfg(struct vp_tr *t, nir_function_impl *impl,
         LLVMValueRef fn, LLVMBasicBlockRef entry)
{
   nir_metadata_require(impl, nir_metadata_block_index);
   LLVMBasicBlockRef *bb = calloc(impl->num_blocks, sizeof(*bb));
   /* The block each NIR block's control leaves from. An instruction that
    * branches internally (a texture HW/SW route, a sampler call split) moves
    * the insert point into a block of its own, and that block -- not the one
    * the NIR block started in -- is the phi's predecessor. */
   LLVMBasicBlockRef *bb_exit = calloc(impl->num_blocks, sizeof(*bb_exit));
   if (!bb || !bb_exit) { VP_FAIL(t); free(bb); free(bb_exit); return; }

   /* one LLVM block per NIR block; block 0 reuses `entry` so the
    * kernel prologue stays contiguous with the first NIR block. */
   unsigned n = 0;
   nir_foreach_block(blk, impl)
      bb[blk->index] = (n++ == 0) ? entry
         : LLVMAppendBasicBlockInContext(t->ctx, fn, "b");

   /* instructions + a terminator for every block */
   nir_foreach_block(blk, impl) {
      LLVMPositionBuilderAtEnd(t->b, bb[blk->index]);
      nir_foreach_instr(instr, blk) {
         if (!emit_instr(t, instr)) { free(bb); free(bb_exit); return; }
      }
      bb_exit[blk->index] = LLVMGetInsertBlock(t->b);
      nir_if *nif = nir_block_get_following_if(blk);
      if (nif) {
         LLVMValueRef c = ssa_get(t, nif->condition.ssa->index, 0);
         if (!c) { VP_FAIL(t); free(bb); free(bb_exit); return; }
         if (LLVMGetTypeKind(LLVMTypeOf(c)) == LLVMFloatTypeKind)
            c = LLVMBuildBitCast(t->b, c, t->i32, "");
         if (LLVMTypeOf(c) != LLVMInt1TypeInContext(t->ctx))
            c = LLVMBuildICmp(t->b, LLVMIntNE, c,
                   LLVMConstInt(LLVMTypeOf(c), 0, false), "");
         LLVMBuildCondBr(t->b, c, bb[blk->successors[0]->index],
                                  bb[blk->successors[1]->index]);
      } else if (blk->successors[0] &&
                 blk->successors[0] != impl->end_block) {
         LLVMBuildBr(t->b, bb[blk->successors[0]->index]);
      } else if (t->vs_exit) {
         LLVMBuildBr(t->b, t->vs_exit);
      } else {
         LLVMBuildRetVoid(t->b);
      }
   }

   /* deferred pass: wire each phi's incoming { value, predecessor }. */
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         for (unsigned c = 0; c < phi->def.num_components; c++) {
            LLVMValueRef llphi = ssa_get(t, phi->def.index, c);
            if (!llphi)
               continue;
            nir_foreach_phi_src(src, phi) {
               LLVMValueRef     v    = ssa_get(t, src->src.ssa->index, c);
               LLVMBasicBlockRef pred = bb_exit[src->pred->index];
               if (v)
                  LLVMAddIncoming(llphi, &v, &pred, 1);
            }
         }
      }
   }
   free(bb);
   free(bb_exit);
}

/* Mark `fn` as a Vortex kernel entry: emit the @llvm.global.annotations
 * record carrying "vortex.kernel" (what __attribute__((annotate(...)))
 * lowers to -- the llvm_vortex backend keys on it, emitting the
 * __vx_kentry_<name> alias the VXSYMTAB footer records). Also place `fn`
 * in @llvm.used so it survives --gc-sections: the device dispatches by
 * address, so nothing references the kernel statically. */
static void
emit_kernel_annotation(struct vp_tr *t, LLVMValueRef *fns, unsigned nfns)
{
   const char *tag = "vortex.kernel";
   const char *file = "vortexpipe";

   LLVMValueRef tag_g = LLVMAddGlobal(t->mod,
      LLVMArrayType(t->i8, strlen(tag) + 1), ".vp.anno.tag");
   LLVMSetInitializer(tag_g,
      LLVMConstStringInContext(t->ctx, tag, strlen(tag), false));
   LLVMSetLinkage(tag_g, LLVMPrivateLinkage);

   LLVMValueRef file_g = LLVMAddGlobal(t->mod,
      LLVMArrayType(t->i8, strlen(file) + 1), ".vp.anno.file");
   LLVMSetInitializer(file_g,
      LLVMConstStringInContext(t->ctx, file, strlen(file), false));
   LLVMSetLinkage(file_g, LLVMPrivateLinkage);

   LLVMTypeRef elem_fields[5] = { t->ptr, t->ptr, t->ptr, t->i32, t->ptr };
   LLVMTypeRef elem_ty = LLVMStructTypeInContext(t->ctx, elem_fields, 5, false);
   LLVMValueRef elems[2];
   assert(nfns <= ARRAY_SIZE(elems));
   for (unsigned i = 0; i < nfns; i++) {
      LLVMValueRef elem_vals[5] = {
         fns[i], tag_g, file_g,
         LLVMConstInt(t->i32, 0, false),
         LLVMConstNull(t->ptr),
      };
      elems[i] = LLVMConstNamedStruct(elem_ty, elem_vals, 5);
   }

   LLVMValueRef arr = LLVMConstArray2(elem_ty, elems, nfns);
   LLVMValueRef g = LLVMAddGlobal(t->mod, LLVMArrayType(elem_ty, nfns),
                                  "llvm.global.annotations");
   LLVMSetInitializer(g, arr);
   LLVMSetLinkage(g, LLVMAppendingLinkage);
   LLVMSetSection(g, "llvm.metadata");

   /* @llvm.used = appending global [n x ptr] [ptr @fn...] -> SHF_GNU_RETAIN. */
   LLVMValueRef used_arr = LLVMConstArray2(t->ptr, fns, nfns);
   LLVMValueRef used_g = LLVMAddGlobal(t->mod, LLVMArrayType(t->ptr, nfns),
                                       "llvm.used");
   LLVMSetInitializer(used_g, used_arr);
   LLVMSetLinkage(used_g, LLVMAppendingLinkage);
   LLVMSetSection(used_g, "llvm.metadata");
}

/* Locate the clip and cull distances in the record. Each is a compact float
 * array, or vec4s at consecutive locations, which vs_scan_outputs places in
 * consecutive slots, so element i sits 4*i bytes past element 0 either way. A
 * cull array merged into the clip array follows its clip elements. */
static void
vs_scan_clip_cull(struct vp_tr *t, struct nir_shader *nir, struct vp_vs_layout *out_vs)
{
   int off[4] = { -1, -1, -1, -1 };   /* slot of CLIP_DIST0/1, CULL_DIST0/1 */
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      const unsigned loc = var->data.location;
      const int base = t->vars[i].out_off - 4 * (int)var->data.location_frac;
      if (loc >= VARYING_SLOT_CLIP_DIST0 && loc <= VARYING_SLOT_CLIP_DIST1)
         off[loc - VARYING_SLOT_CLIP_DIST0] = base;
      else if (loc >= VARYING_SLOT_CULL_DIST0 && loc <= VARYING_SLOT_CULL_DIST1)
         off[2 + loc - VARYING_SLOT_CULL_DIST0] = base;
   }
   const unsigned nclip = nir->info.clip_distance_array_size;
   const unsigned ncull = nir->info.cull_distance_array_size;
   vp_dbg("vortexpipe: VS clip=%u cull=%u offsets clip0=%d clip1=%d cull0=%d cull1=%d",
          nclip, ncull, off[0], off[1], off[2], off[3]);
   out_vs->clip_count = out_vs->cull_count = 0;
   out_vs->clip_present = off[0] >= 0;
   if (off[0] >= 0)
      out_vs->clip_off = (unsigned)off[0];
   if ((off[1] >= 0 && off[1] != off[0] + 16) || (off[3] >= 0 && off[3] != off[2] + 16)) {
      mesa_logw("vortexpipe: VS clip/cull distances are not contiguous; "
                "this draw runs on llvmpipe");
      VP_FAIL(t);
      return;
   }
   if (nclip && off[0] >= 0)
      out_vs->clip_count = nclip;
   if (ncull && off[2] >= 0) {
      out_vs->cull_off = (unsigned)off[2];
      out_vs->cull_count = ncull;
   } else if (ncull && off[0] >= 0) {
      out_vs->cull_off = (unsigned)off[0] + 4u * nclip;
      out_vs->cull_count = ncull;
   }
}

/* Record slots an output takes: a compact array (clip and cull distances)
 * packs four elements to a slot. */
static unsigned
vp_out_nslots(const struct vp_tr *t, const nir_variable *var)
{
   const struct glsl_type *type = vp_ts_arrayed(t, var) ? glsl_get_array_element(var->type)
                                                       : var->type;
   if (var->data.compact)
      return DIV_ROUND_UP(glsl_get_length(type) + var->data.location_frac, 4);
   return vp_vary_nslots(type);
}

/* Place the shader's outputs in the per-vertex record by location
 * (vp_vary_slot): generic varyings at 16*(1+k) plus their component offset, so a
 * fragment input finds its source from its own location. Outputs no fragment
 * input can read go past the last generic slot. */
static void
vs_scan_outputs(struct vp_tr *t, struct nir_shader *nir,
                struct vp_vs_layout *out_vs)
{
   unsigned end = 1;   /* slots in use; slot 0 is gl_Position */
   nir_foreach_shader_out_variable(var, nir) {
      if (t->is_tcs && vp_ts_patch_var(var))
         continue;
      const int slot = vp_vary_slot(var->data.location);
      if (slot > 0) {
         const unsigned e = (unsigned)slot + vp_out_nslots(t, var);
         if (e > end)
            end = e;
      }
   }
   if (out_vs) {
      for (unsigned k = 0; k < VP_VS_MAX_SLOTS; k++)
         out_vs->slot_loc[k] = -1;
   }
   /* Slots are per location: variables packed into one location by component
    * (a cull array following the clip array in CLIP_DIST0) share its slot. */
   int loc_slot[NUM_TOTAL_VARYING_SLOTS];
   for (unsigned k = 0; k < NUM_TOTAL_VARYING_SLOTS; k++)
      loc_slot[k] = -1;
   nir_foreach_shader_out_variable(var, nir) {
      if (t->is_tcs && vp_ts_patch_var(var))
         continue;
      if (t->nvars >= VP_MAXV) { VP_FAIL(t); return; }
      int slot = vp_vary_slot(var->data.location);
      if (slot < 0) {
         const unsigned loc = var->data.location;
         const unsigned n = vp_out_nslots(t, var);
         if (loc + n > NUM_TOTAL_VARYING_SLOTS) { VP_FAIL(t); return; }
         slot = loc_slot[loc] >= 0 ? loc_slot[loc] : (int)end;
         for (unsigned k = 0; k < n; k++)
            loc_slot[loc + k] = slot + (int)k;
         if ((unsigned)slot + n > end)
            end = (unsigned)slot + n;
      }
      if (end > VP_VS_MAX_SLOTS) {
         mesa_logw("vortexpipe: VS output record needs %u slots, more than %u; "
                   "this draw runs on llvmpipe", end, VP_VS_MAX_SLOTS);
         VP_FAIL(t); return;
      }
      if (out_vs) {
         for (unsigned k = 0; k < vp_out_nslots(t, var); k++)
            out_vs->slot_loc[slot + k] = (int)(var->data.location + k);
      }
      t->vars[t->nvars].var     = var;
      t->vars[t->nvars].alloca  = NULL;
      t->vars[t->nvars].out_off = 16 * slot + 4 * (int)var->data.location_frac;
      t->nvars++;
   }
   t->out_stride = 16u * end;
   if (out_vs) {
      out_vs->stride = t->out_stride;
      out_vs->nslots = end;
      out_vs->psize_off = out_vs->vpi_off = out_vs->layer_off = out_vs->primid_off = -1;
      for (unsigned i = 0; i < t->nvars; i++) {
         const unsigned loc = t->vars[i].var->data.location;
         if (loc == VARYING_SLOT_PSIZ)
            out_vs->psize_off = t->vars[i].out_off;
         else if (loc == VARYING_SLOT_VIEWPORT)
            out_vs->vpi_off = t->vars[i].out_off;
         else if (loc == VARYING_SLOT_LAYER)
            out_vs->layer_off = t->vars[i].out_off;
         else if (loc == VARYING_SLOT_PRIMITIVE_ID)
            out_vs->primid_off = t->vars[i].out_off;
      }
      vs_scan_clip_cull(t, nir, out_vs);
   }
}

/* The record byte offset of 32-bit component `comp` (0-3, of the slot) of
 * output location `loc`, or -1 when no output covers the location. Records are
 * laid out by location (vp_io_bytes), compact arrays included. */
static int
vs_out_comp_off(const struct vp_tr *t, unsigned loc, unsigned comp)
{
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      if (var->data.mode != nir_var_shader_out || t->vars[i].out_off < 0)
         continue;
      const unsigned first = var->data.location;
      if (loc < first || loc >= first + vp_out_nslots(t, var))
         continue;
      const int slot = (t->vars[i].out_off - 4 * (int)var->data.location_frac) / 16;
      return 16 * (slot + (int)(loc - first)) + 4 * (int)comp;
   }
   return -1;
}

/* Record the shader's transform-feedback buffers in the layout and check every
 * captured output has a record slot to be read from. False when the kernel
 * captures nothing: the shader has no transform-feedback output, or one the
 * capture cannot carry, which the layout reports so that only the draws that
 * capture leave the device. */
static bool
vs_scan_xfb(struct vp_tr *t, const struct nir_shader *nir, struct vp_vs_layout *out_vs)
{
   const nir_xfb_info *xfb = nir->xfb_info;
   if (out_vs) {
      out_vs->xfb_mask = 0;
      out_vs->xfb_streams = 0;
      out_vs->xfb_unsupported = false;
      memset(out_vs->xfb_stride, 0, sizeof out_vs->xfb_stride);
      memset(out_vs->xfb_buffer_stream, 0, sizeof out_vs->xfb_buffer_stream);
   }
   if (!xfb || !xfb->output_count)
      return false;
   unsigned mask = 0, streams = 0;
   for (unsigned i = 0; i < xfb->output_count; i++) {
      const nir_xfb_output_info *o = &xfb->outputs[i];
      /* Only a geometry shader emits to another vertex stream, and a 16-bit
       * output shares its record word with another. */
      bool placed = true;
      for (unsigned c = 0; c < 4; c++) {
         if ((o->component_mask >> c) & 1u)
            placed &= vs_out_comp_off(t, o->location, c) >= 0;
      }
      if (o->buffer >= 4 || (!t->is_gs && xfb->buffer_to_stream[o->buffer] != 0) ||
          o->high_16bits || !xfb->buffers[o->buffer].stride || !placed) {
         if (out_vs)
            out_vs->xfb_unsupported = true;
         return false;
      }
      mask |= 1u << o->buffer;
      streams |= 1u << xfb->buffer_to_stream[o->buffer];
   }
   /* Lines and triangles go to vertex stream 0 alone
    * (transformFeedbackStreamsLinesTriangles). */
   if (t->is_gs && util_bitcount(streams) > 1 && t->gs_info->out_verts != 1) {
      if (out_vs)
         out_vs->xfb_unsupported = true;
      return false;
   }
   if (out_vs) {
      out_vs->xfb_mask = mask;
      out_vs->xfb_streams = streams;
      for (unsigned b = 0; b < 4; b++) {
         out_vs->xfb_stride[b] = (mask >> b) & 1u ? xfb->buffers[b].stride : 0u;
         out_vs->xfb_buffer_stream[b] = (mask >> b) & 1u ? xfb->buffer_to_stream[b] : 0u;
      }
   }
   return true;
}

/* Add `n` to 64-bit counter `slot` of the block at `block` with 32-bit
 * atomics: the low word, then the high word when that carried. Leaves the
 * builder in the block both paths join. */
static void
emit_counter_amo(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef block, unsigned slot,
                 LLVMValueRef n)
{
   LLVMBasicBlockRef bb_hi   = LLVMAppendBasicBlockInContext(t->ctx, fn, "qc_carry");
   LLVMBasicBlockRef bb_done = LLVMAppendBasicBlockInContext(t->ctx, fn, "qc_done");
   LLVMValueRef old = LLVMBuildAtomicRMW(t->b, LLVMAtomicRMWBinOpAdd,
                                         LLVMBuildIntToPtr(t->b, addk(t, block, slot * 8u),
                                                           t->ptr, "qc_lo"),
                                         n, LLVMAtomicOrderingMonotonic, false);
   LLVMValueRef carry = LLVMBuildICmp(t->b, LLVMIntULT,
                                      LLVMBuildAdd(t->b, old, n, ""), old, "qc_c");
   LLVMBuildCondBr(t->b, carry, bb_hi, bb_done);
   LLVMPositionBuilderAtEnd(t->b, bb_hi);
   LLVMBuildAtomicRMW(t->b, LLVMAtomicRMWBinOpAdd,
                      LLVMBuildIntToPtr(t->b, addk(t, block, slot * 8u + 4u), t->ptr, "qc_hi"),
                      LLVMConstInt(t->i32, 1, false), LLVMAtomicOrderingMonotonic, false);
   LLVMBuildBr(t->b, bb_done);
   LLVMPositionBuilderAtEnd(t->b, bb_done);
}

/* Add `n` to 64-bit counter `slot` of the query block at `block` (0: none),
 * from one thread. */
static void
emit_counter_add(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef block, unsigned slot,
                 LLVMValueRef n)
{
   LLVMBasicBlockRef bb_add = LLVMAppendBasicBlockInContext(t->ctx, fn, "qc_add");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "qc_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, block,
                                       LLVMConstNull(LLVMTypeOf(block)), "qc_on"),
                   bb_add, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_add);
   emit_counter_amo(t, fn, block, slot, n);
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* A 64-bit device address field of a descriptor in device memory, as an iptr. */
static LLVMValueRef
desc_addr_field(struct vp_tr *t, LLVMValueRef d, unsigned off)
{
   LLVMValueRef v = LLVMBuildLoad2(t->b, t->i64,
                                   LLVMBuildIntToPtr(t->b, addk(t, d, off), t->ptr, ""), "");
   return t->iptr == t->i64 ? v : LLVMBuildTrunc(t->b, v, t->i32, "");
}

uint32_t
vp_ia_topology(unsigned mode, unsigned patch_vertices, uint32_t *per)
{
   switch ((enum mesa_prim)mode) {
   case MESA_PRIM_PATCHES:                 *per = patch_vertices; return GFX_IA_LIST;
   case MESA_PRIM_POINTS:                  *per = 1; return GFX_IA_LIST;
   case MESA_PRIM_LINES:                   *per = 2; return GFX_IA_LIST;
   case MESA_PRIM_LINE_STRIP:              *per = 2; return GFX_IA_LINE_STRIP;
   case MESA_PRIM_TRIANGLE_STRIP:          *per = 3; return GFX_IA_TRI_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:            *per = 3; return GFX_IA_TRI_FAN;
   case MESA_PRIM_LINES_ADJACENCY:         *per = 4; return GFX_IA_LIST;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:    *per = 4; return GFX_IA_LINE_STRIP;
   case MESA_PRIM_TRIANGLES_ADJACENCY:     *per = 6; return GFX_IA_LIST;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: *per = 6; return GFX_IA_TRI_STRIP_ADJ;
   default:                                *per = 3; return GFX_IA_LIST;
   }
}

/* The input assembly a vertex-shader variant is compiled for. */
struct vp_ia_spec {
   bool     on;
   uint32_t topo, per, isz;
   bool     restart, prov, gs_input;
};

static struct vp_ia_spec
vs_ia_spec(const struct vp_tr *t)
{
   struct vp_ia_spec sp = { 0 };
   if (!t->vs_fetch || !t->vs_fetch->ia_mode)
      return sp;
   sp.on      = true;
   sp.topo    = vp_ia_topology(t->vs_fetch->ia_mode - 1u, t->vs_fetch->ia_patch_vertices,
                               &sp.per);
   sp.isz     = t->vs_fetch->ia_index_size;
   sp.restart = t->vs_fetch->ia_restart;
   sp.prov    = t->vs_fetch->ia_provoke_last;
   sp.gs_input = t->vs_fetch->ia_gs_input;
   return sp;
}

/* The draw's assembled counts (gfx_ia_t): primitives per instance, instances
 * and the first instance, with the variant's vertices per primitive. */
struct vp_ia_counts {
   LLVMValueRef per, prims, instances, first_instance;
};

static struct vp_ia_counts
emit_vs_ia_counts(struct vp_tr *t)
{
   struct vp_ia_counts c;
   c.per = LLVMConstInt(t->i32, vs_ia_spec(t).per, false);
   c.prims = emit_load_i32(t, addk(t, t->ia_desc, offsetof(gfx_ia_t, prims)));
   c.instances = emit_load_i32(t, addk(t, t->ia_desc, offsetof(gfx_ia_t, instances)));
   c.first_instance = emit_load_i32(t, addk(t, t->ia_desc, offsetof(gfx_ia_t, first_instance)));
   return c;
}

/* Thread `gid` of a draw `vpi` vertices per instance -- 0 for one instance at
 * the base -- shades vertex *vert of instance *inst. */
static void
emit_vs_instance(struct vp_tr *t, LLVMValueRef gid, LLVMValueRef vpi, LLVMValueRef *inst,
                 LLVMValueRef *vert)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef vpi_is0 = LLVMBuildICmp(t->b, LLVMIntEQ, vpi, zero, "vpi0");
   /* guard the div/rem against a zero divisor on the non-instanced fast path */
   LLVMValueRef vpi_safe = LLVMBuildSelect(t->b, vpi_is0, LLVMConstInt(t->i32, 1, false), vpi,
                                           "vpisafe");
   *inst = LLVMBuildSelect(t->b, vpi_is0, zero, LLVMBuildUDiv(t->b, gid, vpi_safe, "instq"),
                           "instance");
   *vert = LLVMBuildSelect(t->b, vpi_is0, gid, LLVMBuildURem(t->b, gid, vpi_safe, "vertr"),
                           "logvert");
}

/* Whether the thread shades a vertex of the primitives the draw's assembly
 * made, a count only the device knows under a restart index. */
static LLVMValueRef
emit_vs_ia_in_draw(struct vp_tr *t, const struct vp_ia_counts *c)
{
   LLVMValueRef verts = LLVMBuildMul(t->b, c->prims, c->per, "ia_verts");
   LLVMValueRef inst_on = LLVMBuildICmp(t->b, LLVMIntNE, t->vpi_arg,
                                        LLVMConstInt(t->i32, 0, false), "");
   LLVMValueRef limit = LLVMBuildSelect(t->b, inst_on,
                                        LLVMBuildMul(t->b, verts, c->instances, ""), verts,
                                        "ia_limit");
   return LLVMBuildICmp(t->b, LLVMIntULT, t->vraw, limit, "ia_in_draw");
}

#define IA_K(v) LLVMConstInt(t->i32, (v), false)
#define IA_FIELD(f) emit_load_i32(t, addk(t, t->ia_desc, offsetof(gfx_ia_t, f)))

/* The application's index at draw position `pos`, 0 past the bound buffer. A
 * narrow index is read as the aligned word that holds it. Leaves the builder
 * in the block the paths join. */
static LLVMValueRef
emit_vs_ia_index(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef pos, uint32_t isz)
{
   LLVMBasicBlockRef bb_fetch = LLVMAppendBasicBlockInContext(t->ctx, fn, "ia_fetch");
   LLVMBasicBlockRef bb_got   = LLVMAppendBasicBlockInContext(t->ctx, fn, "ia_fetched");
   LLVMValueRef at = LLVMBuildAdd(t->b, LLVMBuildZExt(t->b, IA_FIELD(first), t->i64, ""),
                                  LLVMBuildZExt(t->b, pos, t->i64, ""), "ia_at");
   LLVMValueRef inb = LLVMBuildICmp(t->b, LLVMIntULT, at,
                                    LLVMBuildZExt(t->b, IA_FIELD(index_limit), t->i64, ""),
                                    "ia_inb");
   LLVMBasicBlockRef from = LLVMGetInsertBlock(t->b);
   LLVMBuildCondBr(t->b, inb, bb_fetch, bb_got);

   LLVMPositionBuilderAtEnd(t->b, bb_fetch);
   LLVMValueRef at_i = t->iptr == t->i64 ? at : LLVMBuildTrunc(t->b, at, t->i32, "");
   LLVMValueRef ea = LLVMBuildAdd(t->b,
      desc_addr_field(t, t->ia_desc, offsetof(gfx_ia_t, index_addr)),
      LLVMBuildMul(t->b, at_i, vp_iptr_const(t, isz), ""), "ia_ea");
   LLVMValueRef v;
   if (isz == 4) {
      v = emit_load_i32(t, ea);
   } else {
      LLVMValueRef word = emit_load_i32(t, LLVMBuildAnd(t->b, ea, vp_iptr_const(t, ~(uint64_t)3), ""));
      LLVMValueRef sh = LLVMBuildShl(t->b,
         emit_to_i32(t, LLVMBuildAnd(t->b, ea, vp_iptr_const(t, 3), "")), IA_K(3), "");
      v = LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, word, sh, ""), IA_K((1u << (8 * isz)) - 1u),
                       "ia_raw");
   }
   LLVMBasicBlockRef fetch_tail = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_got);

   LLVMPositionBuilderAtEnd(t->b, bb_got);
   LLVMValueRef raw = LLVMBuildPhi(t->b, t->i32, "ia_index");
   LLVMValueRef rv[2] = { IA_K(0), v };
   LLVMBasicBlockRef rb[2] = { from, fetch_tail };
   LLVMAddIncoming(raw, rv, rb, 2);
   return raw;
}

/* Strip-with-adjacency corner k of the triangle whose last position is `last`
 * in the run beginning at `run` (gfx_frontend_abi.h, GFX_IA_TRI_STRIP_ADJ). The
 * last triangle of a run takes b+5 for its second adjacent vertex: it is last
 * when the two positions after it are not both in its run. */
static LLVMValueRef
emit_vs_ia_strip_adj(struct vp_tr *t, LLVMValueRef fn, const struct vp_ia_spec *sp,
                     LLVMValueRef last, LLVMValueRef run, LLVMValueRef k)
{
   LLVMValueRef b = LLVMBuildSub(t->b, last, IA_K(5), "ia_b");
   LLVMValueRef next = LLVMBuildICmp(t->b, LLVMIntULT, LLVMBuildAdd(t->b, last, IA_K(2), ""),
                                     IA_FIELD(count), "ia_next");
   if (sp->restart) {
      LLVMValueRef ri = IA_FIELD(restart_index);
      LLVMValueRef i1 = emit_vs_ia_index(t, fn, LLVMBuildAdd(t->b, last, IA_K(1), ""), sp->isz);
      LLVMValueRef i2 = emit_vs_ia_index(t, fn, LLVMBuildAdd(t->b, last, IA_K(2), ""), sp->isz);
      LLVMValueRef cut = LLVMBuildOr(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, i1, ri, ""),
                                     LLVMBuildICmp(t->b, LLVMIntEQ, i2, ri, ""), "ia_cut");
      next = LLVMBuildAnd(t->b, next, LLVMBuildNot(t->b, cut, ""), "");
   }
   LLVMValueRef slot[6] = {
      b,
      LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, b, run, ""),
                      LLVMBuildAdd(t->b, b, IA_K(1), ""), LLVMBuildSub(t->b, b, IA_K(2), ""), ""),
      LLVMBuildAdd(t->b, b, IA_K(2), ""),
      LLVMBuildAdd(t->b, b, LLVMBuildSelect(t->b, next, IA_K(6), IA_K(5), ""), ""),
      LLVMBuildAdd(t->b, b, IA_K(4), ""),
      LLVMBuildAdd(t->b, b, IA_K(3), ""),
   };
   /* An odd triangle of its run reverses its winding: (0, 5, 4, 3, 2, 1) of the
    * slots, the order a geometry shader reads it in whatever the provoking
    * vertex; drawn without one in last-vertex mode, (2, 1, 0, 5, 4, 3), which
    * puts the provoking vertex where flat inputs read it. */
   LLVMValueRef odd = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, LLVMBuildSub(t->b, b, run, ""), IA_K(2), ""), IA_K(0), "ia_adj_odd");
   LLVMValueRef k_odd = sp->prov && !sp->gs_input
      ? LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, k, IA_K(3), ""),
                        LLVMBuildSub(t->b, IA_K(2), k, ""), LLVMBuildSub(t->b, IA_K(8), k, ""), "")
      : LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, k, IA_K(0), ""),
                        IA_K(0), LLVMBuildSub(t->b, IA_K(6), k, ""), "");
   LLVMValueRef ks = LLVMBuildSelect(t->b, odd, k_odd, k, "ia_adj_k");
   LLVMValueRef pos = slot[0];
   for (unsigned i = 1; i < 6; i++)
      pos = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, ks, IA_K(i), ""), slot[i], pos, "");
   return pos;
}

/* The vertex the draw's assembly places at vertex j of the thread's instance:
 * corner j % per of primitive j / per, at the position the topology puts it --
 * in closed form, or from ia_k's map under a restart index -- and there the
 * application's index plus the base vertex, or the position itself without an
 * index buffer. The variant's topology, index size, restart and provoking mode
 * are compiled in. */
static LLVMValueRef
emit_vs_ia_vertex(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef j)
{
   const struct vp_ia_spec sp = vs_ia_spec(t);
   LLVMValueRef pos;
   if (sp.topo == GFX_IA_LIST && !sp.restart) {
      pos = j;
   } else {
      LLVMValueRef per = IA_K(sp.per);
      LLVMValueRef p = LLVMBuildUDiv(t->b, j, per, "ia_p");
      LLVMValueRef k = LLVMBuildSub(t->b, j, LLVMBuildMul(t->b, p, per, ""), "ia_k");
      LLVMValueRef last, run;
      if (sp.restart) {
         LLVMValueRef ent = LLVMBuildAdd(t->b,
            desc_addr_field(t, t->ia_desc, offsetof(gfx_ia_t, map_addr)),
            LLVMBuildMul(t->b, vp_to_iptr(t, p), vp_iptr_const(t, sizeof(gfx_ia_prim_t)), ""), "");
         last = emit_load_i32(t, addk(t, ent, offsetof(gfx_ia_prim_t, last)));
         run  = emit_load_i32(t, addk(t, ent, offsetof(gfx_ia_prim_t, run)));
      } else {
         last = sp.topo == GFX_IA_LIST
              ? LLVMBuildAdd(t->b, LLVMBuildMul(t->b, p, per, ""), IA_K(sp.per - 1u), "")
              : sp.topo == GFX_IA_TRI_STRIP_ADJ
              ? LLVMBuildAdd(t->b, LLVMBuildShl(t->b, p, IA_K(1), ""), IA_K(5), "")
              : LLVMBuildAdd(t->b, p, IA_K(sp.per - 1u), "");
         run = IA_K(0);
      }
      LLVMValueRef base = LLVMBuildSub(t->b, last, IA_K(sp.per - 1u), "ia_base");
      switch (sp.topo) {
      case GFX_IA_TRI_STRIP: {
         /* An odd triangle of a strip's run swaps two vertices to keep its
          * winding: the first two when the provoking vertex is last, else the
          * last two. */
         LLVMValueRef odd = LLVMBuildICmp(t->b, LLVMIntNE,
            LLVMBuildAnd(t->b, LLVMBuildSub(t->b, last, run, ""), IA_K(1), ""), IA_K(0), "ia_odd");
         LLVMValueRef k_swap = sp.prov
            ? LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, k, IA_K(2), ""),
                              LLVMBuildSub(t->b, IA_K(1), k, ""), k, "")
            : LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, k, IA_K(0), ""), IA_K(0),
                              LLVMBuildSub(t->b, IA_K(3), k, ""), "");
         pos = LLVMBuildAdd(t->b, base, LLVMBuildSelect(t->b, odd, k_swap, k, ""), "ia_pos");
         break;
      }
      case GFX_IA_TRI_FAN:
         /* A fan's hub is its run's first vertex: first, or last when the
          * provoking vertex is last. */
         pos = sp.prov
            ? LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, k, IA_K(0), ""), run,
                              LLVMBuildAdd(t->b, LLVMBuildSub(t->b, last, IA_K(2), ""), k, ""), "")
            : LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, k, IA_K(2), ""), run,
                              LLVMBuildAdd(t->b, LLVMBuildSub(t->b, last, IA_K(1), ""), k, ""), "");
         break;
      case GFX_IA_TRI_STRIP_ADJ:
         pos = emit_vs_ia_strip_adj(t, fn, &sp, last, run, k);
         break;
      default:
         pos = LLVMBuildAdd(t->b, base, k, "ia_pos");
         break;
      }
   }
   if (!sp.isz)
      return pos;
   LLVMValueRef raw = emit_vs_ia_index(t, fn, pos, sp.isz);
   return LLVMBuildAdd(t->b, raw, IA_FIELD(base_vertex), "ia_vid");
}

#undef IA_FIELD
#undef IA_K

/* Transform-feedback capture (gfx_xfb_desc_t): each thread whose vertex is
 * one of its primitive's own copies the vertex's captured components from its
 * record into every buffer with room for the whole primitive, at its
 * closed-form slot past the filled size; thread 0 then commits the advanced
 * sizes and the written count. A thread past the draw's assembled vertices
 * comes here with no vertex, for thread 0's commit. */
static void
emit_vs_xfb(struct vp_tr *t, LLVMValueRef fn, const nir_xfb_info *xfb)
{
   LLVMBasicBlockRef bb_on  = LLVMAppendBasicBlockInContext(t->ctx, fn, "xfb_on");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "xfb_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, t->xfb_desc,
                                       LLVMConstNull(t->iptr), "xfb_capture"),
                   bb_on, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_on);

   const LLVMValueRef d = t->xfb_desc;
   const LLVMValueRef gid = t->vraw;
   const bool has_ia = vs_ia_spec(t).on;
   struct vp_ia_counts iac = { 0 };
   if (has_ia)
      iac = emit_vs_ia_counts(t);
   LLVMValueRef per  = emit_load_i32(t, addk(t, d, VP_XFB_PER));
   LLVMValueRef mask = emit_load_i32(t, addk(t, d, VP_XFB_MASK));
   LLVMValueRef off_rd = desc_addr_field(t, d, VP_XFB_OFF_RD);
   /* The thread's record is vertex k of its primitive's group. An adjacency
    * group captures only the primitive's own vertices: the middle two of a
    * line's four, the even three of a triangle's six. */
   LLVMValueRef group = emit_load_i32(t, addk(t, d, VP_XFB_GROUP));
   LLVMValueRef prim = LLVMBuildUDiv(t->b, gid, group, "xfb_prim");
   LLVMValueRef k = LLVMBuildSub(t->b, gid, LLVMBuildMul(t->b, prim, group, ""), "xfb_k");
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef g4 = LLVMBuildICmp(t->b, LLVMIntEQ, group, LLVMConstInt(t->i32, 4, false), "");
   LLVMValueRef g6 = LLVMBuildICmp(t->b, LLVMIntEQ, group, LLVMConstInt(t->i32, 6, false), "");
   LLVMValueRef km1 = LLVMBuildSub(t->b, k, one, "");
   LLVMValueRef j = LLVMBuildSelect(t->b, g4, km1,
                       LLVMBuildSelect(t->b, g6, LLVMBuildLShr(t->b, k, one, ""), k, ""),
                       "xfb_j");
   LLVMValueRef own = LLVMBuildSelect(t->b, g4,
      LLVMBuildICmp(t->b, LLVMIntULT, km1, LLVMConstInt(t->i32, 2, false), ""),
      LLVMBuildSelect(t->b, g6,
         LLVMBuildICmp(t->b, LLVMIntEQ, LLVMBuildAnd(t->b, k, one, ""),
                       LLVMConstInt(t->i32, 0, false), ""),
         LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 1, false), ""),
      "xfb_own");
   LLVMValueRef slot = LLVMBuildAdd(t->b, LLVMBuildMul(t->b, prim, per, ""), j, "xfb_slot");
   /* The vertex count up to the end of this thread's primitive, in 64 bits: a
    * buffer may be 4 GiB, past which an RV32 product would wrap. */
   LLVMValueRef endv = LLVMBuildZExt(t->b,
      LLVMBuildMul(t->b, LLVMBuildAdd(t->b, prim, LLVMConstInt(t->i32, 1, false), ""),
                   per, ""), t->i64, "xfb_endv");

   LLVMValueRef live[4] = { NULL }, off[4] = { NULL }, size[4] = { NULL };
   LLVMValueRef fits_all = has_ia ? emit_vs_ia_in_draw(t, &iac)
                                  : LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 1, false);
   for (unsigned b = 0; b < 4; b++) {
      if (!(xfb->buffers_written & (1u << b)))
         continue;
      live[b] = LLVMBuildICmp(t->b, LLVMIntNE,
                              LLVMBuildAnd(t->b, mask, LLVMConstInt(t->i32, 1u << b, false), ""),
                              LLVMConstInt(t->i32, 0, false), "xfb_live");
      off[b]  = emit_load_i32(t, addk(t, off_rd, 4u * b));
      size[b] = emit_load_i32(t, addk(t, d, VP_XFB_SIZE + 4u * b));
      LLVMValueRef need = LLVMBuildAdd(t->b, LLVMBuildZExt(t->b, off[b], t->i64, ""),
         LLVMBuildMul(t->b, endv, LLVMConstInt(t->i64, xfb->buffers[b].stride, false), ""),
         "xfb_need");
      LLVMValueRef fits = LLVMBuildICmp(t->b, LLVMIntULE, need,
                                        LLVMBuildZExt(t->b, size[b], t->i64, ""), "");
      fits_all = LLVMBuildAnd(t->b, fits_all,
                              LLVMBuildOr(t->b, LLVMBuildNot(t->b, live[b], ""), fits, ""),
                              "xfb_fits");
   }

   LLVMValueRef rec = LLVMBuildAdd(t->b, t->out_base,
      LLVMBuildMul(t->b, vp_to_iptr(t, gid), vp_iptr_const(t, t->out_stride), ""), "xfb_rec");
   for (unsigned b = 0; b < 4; b++) {
      if (!live[b])
         continue;
      LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, "xfb_write");
      LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "xfb_next");
      LLVMBuildCondBr(t->b, LLVMBuildAnd(t->b, LLVMBuildAnd(t->b, fits_all, live[b], ""),
                                         own, ""), bb_w, bb_n);
      LLVMPositionBuilderAtEnd(t->b, bb_w);
      LLVMValueRef dst = LLVMBuildAdd(t->b, desc_addr_field(t, d, VP_XFB_BASE + 8u * b),
         LLVMBuildAdd(t->b, vp_to_iptr(t, off[b]),
                      LLVMBuildMul(t->b, vp_to_iptr(t, slot),
                                   vp_iptr_const(t, xfb->buffers[b].stride), ""), ""),
         "xfb_dst");
      for (unsigned i = 0; i < xfb->output_count; i++) {
         const nir_xfb_output_info *o = &xfb->outputs[i];
         if (o->buffer != b)
            continue;
         unsigned k = 0;
         for (unsigned c = 0; c < 4; c++) {
            if (!(o->component_mask & (1u << c)))
               continue;
            const unsigned src = (unsigned)vs_out_comp_off(t, o->location, c);
            emit_store_i32(t, addk(t, dst, o->offset + 4u * k++),
                           emit_load_i32(t, addk(t, rec, src)));
         }
      }
      LLVMBuildBr(t->b, bb_n);
      LLVMPositionBuilderAtEnd(t->b, bb_n);
   }

   /* Thread 0 exists in every non-empty draw. W = min(P, the primitives each
    * captured buffer has room for): a buffer filled past its size has room for
    * none. */
   LLVMBasicBlockRef bb_c = LLVMAppendBasicBlockInContext(t->ctx, fn, "xfb_commit");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, gid, LLVMConstInt(t->i32, 0, false), ""),
                   bb_c, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_c);
   LLVMValueRef w = has_ia ? LLVMBuildMul(t->b, iac.prims, iac.instances, "xfb_prims")
                           : emit_load_i32(t, addk(t, d, VP_XFB_PRIMS));
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   for (unsigned b = 0; b < 4; b++) {
      if (!live[b])
         continue;
      LLVMValueRef room = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntULE, off[b], size[b], ""),
         LLVMBuildSub(t->b, size[b], off[b], ""), zero, "xfb_room");
      LLVMValueRef fit = LLVMBuildUDiv(t->b, room,
         LLVMBuildMul(t->b, per, LLVMConstInt(t->i32, xfb->buffers[b].stride, false), ""),
         "xfb_fit");
      w = LLVMBuildSelect(t->b,
                          LLVMBuildAnd(t->b, live[b],
                                       LLVMBuildICmp(t->b, LLVMIntULT, fit, w, ""), ""),
                          fit, w, "xfb_w");
   }
   LLVMValueRef off_wr = desc_addr_field(t, d, VP_XFB_OFF_WR);
   LLVMValueRef wverts = LLVMBuildMul(t->b, w, per, "xfb_wverts");
   for (unsigned b = 0; b < 4; b++) {
      LLVMValueRef v = live[b]
         ? LLVMBuildSelect(t->b, live[b],
              LLVMBuildAdd(t->b, off[b],
                 LLVMBuildMul(t->b, wverts,
                              LLVMConstInt(t->i32, xfb->buffers[b].stride, false), ""), ""),
              off[b], "")
         : emit_load_i32(t, addk(t, off_rd, 4u * b));
      emit_store_i32(t, addk(t, off_wr, 4u * b), v);
   }
   emit_counter_add(t, fn, desc_addr_field(t, d, VP_XFB_QUERY), GFX_QC_XFB_WRITTEN, w);
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

static void emit_counter_add(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef block,
                             unsigned slot, LLVMValueRef n);

/* Whether geometry-stage buffer b captures vertex stream `stream`. */
static bool
gs_xfb_buffer(const struct vp_tr *t, unsigned b, unsigned stream)
{
   const struct vp_vs_layout *l = t->cap_layout;
   return ((l->xfb_mask >> b) & 1u) && l->xfb_buffer_stream[b] == stream;
}

/* Capture one primitive of a geometry stream: its `per` records (batch record
 * indices `recs`, from the batch's first record at rec_base) become primitive
 * `n` of the stream in every buffer that captures it, when all of them have
 * room for it. Leaves the builder where both paths join. */
static void
emit_gs_xfb_prim(struct vp_tr *t, LLVMValueRef rec_base, unsigned stream, LLVMValueRef n,
                 const LLVMValueRef *recs)
{
   const nir_xfb_info *xfb = t->xfb_info;
   const unsigned per = t->cap_per;
   const LLVMValueRef d = t->xfb_desc;
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_on  = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_on");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, d, LLVMConstNull(t->iptr), ""),
                   bb_on, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_on);
   LLVMValueRef mask = emit_load_i32(t, addk(t, d, VP_XFB_MASK));
   LLVMValueRef off_rd = desc_addr_field(t, d, VP_XFB_OFF_RD);
   LLVMValueRef endv = LLVMBuildZExt(t->b,
      LLVMBuildMul(t->b, LLVMBuildAdd(t->b, n, LLVMConstInt(t->i32, 1, false), ""),
                   LLVMConstInt(t->i32, per, false), ""), t->i64, "gsxfb_endv");
   LLVMValueRef live[4] = { NULL }, off[4] = { NULL };
   LLVMValueRef fits_all = LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 1, false);
   for (unsigned b = 0; b < 4; b++) {
      if (!gs_xfb_buffer(t, b, stream))
         continue;
      live[b] = LLVMBuildICmp(t->b, LLVMIntNE,
                              LLVMBuildAnd(t->b, mask, LLVMConstInt(t->i32, 1u << b, false), ""),
                              LLVMConstInt(t->i32, 0, false), "");
      off[b] = emit_load_i32(t, addk(t, off_rd, 4u * b));
      LLVMValueRef size = emit_load_i32(t, addk(t, d, VP_XFB_SIZE + 4u * b));
      LLVMValueRef need = LLVMBuildAdd(t->b, LLVMBuildZExt(t->b, off[b], t->i64, ""),
         LLVMBuildMul(t->b, endv, LLVMConstInt(t->i64, xfb->buffers[b].stride, false), ""), "");
      LLVMValueRef fits = LLVMBuildICmp(t->b, LLVMIntULE, need,
                                        LLVMBuildZExt(t->b, size, t->i64, ""), "");
      fits_all = LLVMBuildAnd(t->b, fits_all,
                              LLVMBuildOr(t->b, LLVMBuildNot(t->b, live[b], ""), fits, ""), "");
   }
   for (unsigned b = 0; b < 4; b++) {
      if (!live[b])
         continue;
      LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_write");
      LLVMBasicBlockRef bb_n = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_next");
      LLVMBuildCondBr(t->b, LLVMBuildAnd(t->b, fits_all, live[b], ""), bb_w, bb_n);
      LLVMPositionBuilderAtEnd(t->b, bb_w);
      const unsigned stride = xfb->buffers[b].stride;
      LLVMValueRef dst0 = LLVMBuildAdd(t->b, desc_addr_field(t, d, VP_XFB_BASE + 8u * b),
         LLVMBuildAdd(t->b, vp_to_iptr(t, off[b]),
            LLVMBuildMul(t->b, vp_to_iptr(t, n), vp_iptr_const(t, per * stride), ""), ""), "");
      for (unsigned v = 0; v < per; v++) {
         LLVMValueRef rec = LLVMBuildAdd(t->b, rec_base,
            LLVMBuildMul(t->b, vp_to_iptr(t, recs[v]), vp_iptr_const(t, t->out_stride), ""), "");
         LLVMValueRef dst = addk(t, dst0, v * stride);
         for (unsigned i = 0; i < xfb->output_count; i++) {
            const nir_xfb_output_info *o = &xfb->outputs[i];
            if (o->buffer != b)
               continue;
            unsigned k = 0;
            for (unsigned c = 0; c < 4; c++) {
               if (!(o->component_mask & (1u << c)))
                  continue;
               const unsigned src = (unsigned)vs_out_comp_off(t, o->location, c);
               emit_store_i32(t, addk(t, dst, o->offset + 4u * k++),
                              emit_load_i32(t, addk(t, rec, src)));
            }
         }
      }
      LLVMBuildBr(t->b, bb_n);
      LLVMPositionBuilderAtEnd(t->b, bb_n);
   }
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* Static counts: thread 0 of the batch commits its capture -- each stream
 * writes the primitives its batch makes (VP_XFB_STREAM_PRIMS) that every one
 * of its buffers has room for -- and counts them written. */
static void
emit_gs_xfb_commit(struct vp_tr *t, LLVMValueRef fn, const nir_xfb_info *xfb)
{
   const struct vp_vs_layout *l = t->cap_layout;
   const unsigned per = t->cap_per;
   const LLVMValueRef d = t->xfb_desc;
   LLVMBasicBlockRef bb_c   = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_commit");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "gsxfb_done");
   LLVMBuildCondBr(t->b, LLVMBuildAnd(t->b,
         LLVMBuildICmp(t->b, LLVMIntNE, d, LLVMConstNull(t->iptr), ""),
         LLVMBuildICmp(t->b, LLVMIntEQ, t->gs_thread, LLVMConstInt(t->i32, 0, false), ""), ""),
      bb_c, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_c);
   LLVMValueRef mask = emit_load_i32(t, addk(t, d, VP_XFB_MASK));
   LLVMValueRef off_rd = desc_addr_field(t, d, VP_XFB_OFF_RD);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   LLVMValueRef live[4] = { NULL }, off[4] = { NULL }, w[4] = { NULL };
   for (unsigned b = 0; b < 4; b++) {
      if (!((l->xfb_mask >> b) & 1u))
         continue;
      live[b] = LLVMBuildICmp(t->b, LLVMIntNE,
                              LLVMBuildAnd(t->b, mask, LLVMConstInt(t->i32, 1u << b, false), ""),
                              zero, "");
      off[b] = emit_load_i32(t, addk(t, off_rd, 4u * b));
   }
   for (unsigned st = 0; st < 4; st++) {
      if (!((l->xfb_streams >> st) & 1u))
         continue;
      w[st] = emit_load_i32(t, addk(t, d, VP_XFB_STREAM_PRIMS + 4u * st));
      for (unsigned b = 0; b < 4; b++) {
         if (!live[b] || l->xfb_buffer_stream[b] != st)
            continue;
         LLVMValueRef size = emit_load_i32(t, addk(t, d, VP_XFB_SIZE + 4u * b));
         LLVMValueRef room = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULE, off[b], size, ""),
                                             LLVMBuildSub(t->b, size, off[b], ""), zero, "");
         LLVMValueRef fit = LLVMBuildUDiv(t->b, room,
            LLVMConstInt(t->i32, per * xfb->buffers[b].stride, false), "");
         w[st] = LLVMBuildSelect(t->b, LLVMBuildAnd(t->b, live[b],
                                    LLVMBuildICmp(t->b, LLVMIntULT, fit, w[st], ""), ""),
                                 fit, w[st], "");
      }
   }
   LLVMValueRef off_wr = desc_addr_field(t, d, VP_XFB_OFF_WR);
   for (unsigned b = 0; b < 4; b++) {
      LLVMValueRef v = live[b]
         ? LLVMBuildSelect(t->b, live[b],
              LLVMBuildAdd(t->b, off[b], LLVMBuildMul(t->b, w[l->xfb_buffer_stream[b]],
                 LLVMConstInt(t->i32, per * xfb->buffers[b].stride, false), ""), ""),
              off[b], "")
         : emit_load_i32(t, addk(t, off_rd, 4u * b));
      emit_store_i32(t, addk(t, off_wr, 4u * b), v);
   }
   for (unsigned st = 0; st < 4; st++) {
      if (w[st])
         emit_counter_add(t, fn, desc_addr_field(t, d, VP_XFB_QUERY), GFX_QC_WRITTEN(st), w[st]);
   }
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* The output region of vertex stream `stream`: its rank among the streams the
 * shader emits to. */
static unsigned
gs_region(const struct vp_gs_info *gi, unsigned stream)
{
   return util_bitcount(gi->stream_mask & ((1u << stream) - 1u));
}

/* EmitStreamVertex: the vertex being formed goes to the stream's next record,
 * and a vertex that completes a primitive appends it to the thread's list of
 * its stream: with static counts, the rasterized stream's, which setup reads;
 * otherwise the staged list of each stream gs_post reads -- the rasterized one
 * and every captured strip stream -- one region of max_prims entries per
 * stream. A strip's vertices take consecutive records -- an incomplete one is
 * overwritten by the next strip -- so the primitive's other vertices are the
 * records just before this one. */
static void
emit_gs_emit_vertex(struct vp_tr *t, nir_intrinsic_instr *in)
{
   const struct vp_gs_info *gi = t->gs_info;
   const unsigned stream = nir_intrinsic_stream_id(in);
   if (!(gi->stream_mask & (1u << stream))) {
      VP_FAIL(t);
      return;
   }
   const unsigned a = gs_region(gi, stream);
   LLVMValueRef count = ssa_get(t, in->src[0].ssa->index, 0);
   if (!count) { VP_FAIL(t); return; }
   LLVMValueRef local = LLVMBuildAdd(t->b, count,
      LLVMConstInt(t->i32, a * gi->max_vertices, false), "gsvtx");
   LLVMValueRef rec = LLVMBuildAdd(t->b, t->gs_out_base,
      LLVMBuildMul(t->b, vp_to_iptr(t, local), vp_iptr_const(t, t->out_stride), ""), "gsrec");
   for (unsigned w = 0; w < t->out_stride / 4u; w++)
      emit_store_i32(t, addk(t, rec, 4u * w), emit_load_i32(t, addk(t, t->gs_cur, 4u * w)));

   /* A static count captures the primitive as it completes; otherwise
    * gs_post does once the scan has placed it. */
   const bool captured = (gi->layout.xfb_streams >> stream) & 1u;
   const bool capture = t->xfb_desc && !gi->dynamic && captured;
   const bool listed = gi->dynamic ? gi->out_verts > 1 && (stream == 0 || captured)
                                   : stream == 0;
   if (!capture && !listed)
      return;
   /* The record's index in the batch, which setup and the fragment stage
    * address records by. */
   LLVMValueRef r = LLVMBuildAdd(t->b, t->gs_rec0, local, "gsr");
   LLVMValueRef k = ssa_get(t, in->src[3].ssa->index, 0);
   if (!k) { VP_FAIL(t); return; }
   /* Its place in the stream: thread g's k-th primitive of the stream's
    * static count. */
   LLVMValueRef n = capture
      ? LLVMBuildAdd(t->b, LLVMBuildMul(t->b, t->gs_thread,
           LLVMConstInt(t->i32, (unsigned)MAX2(gi->static_prims[stream], 0), false), ""), k, "")
      : NULL;
   LLVMValueRef entry = LLVMBuildAdd(t->b, t->gs_list,
      LLVMBuildMul(t->b, vp_to_iptr(t, LLVMBuildAdd(t->b, k,
         LLVMConstInt(t->i32, gi->dynamic ? a * gi->max_prims : 0u, false), "")),
         vp_iptr_const(t, sizeof(pipe_list_entry_t)), ""), "gsent");
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false), two = LLVMConstInt(t->i32, 2, false);
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   /* gl_PrimitiveID, which the primitive takes from its provoking vertex. */
   const int pid = gi->layout.primid_off;
   #define GS_PRIMID(rec) (pid < 0 ? zero : emit_load_i32(t, LLVMBuildAdd(t->b, t->gs_out_base, \
      LLVMBuildAdd(t->b, LLVMBuildMul(t->b, vp_to_iptr(t, LLVMBuildSub(t->b, (rec), t->gs_rec0, "")), \
         vp_iptr_const(t, t->out_stride), ""), vp_iptr_const(t, (unsigned)MAX2(pid, 0)), ""), "")))
   if (gi->out_verts == 1) {
      if (listed) {
         emit_store_i32(t, entry, r);
         emit_store_i32(t, addk(t, entry, offsetof(pipe_list_entry_t, aux)), GS_PRIMID(r));
      }
      if (capture)
         emit_gs_xfb_prim(t, t->gs_rec_base, stream, n, &r);
      return;
   }
   LLVMValueRef c = ssa_get(t, in->src[1].ssa->index, 0);
   if (!c) { VP_FAIL(t); return; }
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_put = LLVMAppendBasicBlockInContext(t->ctx, fn, "gs_prim");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "gs_prim_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntUGE, c,
                                       LLVMConstInt(t->i32, gi->out_verts - 1u, false), ""),
                   bb_put, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_put);
   LLVMValueRef r1 = LLVMBuildSub(t->b, r, one, "");
   if (gi->out_verts == 2) {
      if (capture) {
         const LLVMValueRef recs[2] = { r1, r };
         emit_gs_xfb_prim(t, t->gs_rec_base, stream, n, recs);
      }
      if (listed) {
         emit_store_i32(t, entry, r1);
         emit_store_i32(t, addk(t, entry, 4), r);
         emit_store_i32(t, addk(t, entry, 8), r);
         /* The first segment of each strip restarts a stipple counter. */
         LLVMValueRef id = GS_PRIMID(LLVMBuildSelect(t->b, t->gs_provoke_last, r, r1, ""));
         emit_store_i32(t, addk(t, entry, offsetof(pipe_list_entry_t, aux)),
                        LLVMBuildOr(t->b, LLVMBuildAnd(t->b, id,
                                       LLVMConstInt(t->i32, PIPE_LIST_AUX_MASK, false), ""),
                           LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, c, one, ""),
                                           LLVMConstInt(t->i32, PIPE_LIST_HEAD, false), zero, ""),
                           "gsaux"));
      }
   } else {
      /* Odd triangles of a strip are wound back the way the strip's first one
       * runs, the provoking vertex first or last. */
      LLVMValueRef r2 = LLVMBuildSub(t->b, r, two, "");
      LLVMValueRef odd = LLVMBuildTrunc(t->b, LLVMBuildSub(t->b, c, two, ""),
                                        LLVMInt1TypeInContext(t->ctx), "gsodd");
      LLVMValueRef last = t->gs_provoke_last;
      LLVMValueRef w0 = LLVMBuildSelect(t->b, odd, LLVMBuildSelect(t->b, last, r1, r2, ""), r2, "");
      LLVMValueRef w1 = LLVMBuildSelect(t->b, odd, LLVMBuildSelect(t->b, last, r2, r, ""), r1, "");
      LLVMValueRef w2 = LLVMBuildSelect(t->b, odd, LLVMBuildSelect(t->b, last, r, r1, ""), r, "");
      if (capture) {
         const LLVMValueRef recs[3] = { w0, w1, w2 };
         emit_gs_xfb_prim(t, t->gs_rec_base, stream, n, recs);
      }
      if (listed) {
         emit_store_i32(t, entry, w0);
         emit_store_i32(t, addk(t, entry, 4), w1);
         emit_store_i32(t, addk(t, entry, 8), w2);
         emit_store_i32(t, addk(t, entry, offsetof(pipe_list_entry_t, aux)),
                        LLVMBuildAnd(t->b, GS_PRIMID(LLVMBuildSelect(t->b, last, w2, w0, "")),
                                     LLVMConstInt(t->i32, PIPE_LIST_AUX_MASK, false), ""));
      }
   }
   #undef GS_PRIMID
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* The final counts: a stream whose count is not static records its decomposed
 * primitive count for the scan that orders the threads' lists. */
static void
emit_gs_set_counts(struct vp_tr *t, nir_intrinsic_instr *in)
{
   const struct vp_gs_info *gi = t->gs_info;
   const unsigned stream = nir_intrinsic_stream_id(in);
   if (!gi->dynamic || !(gi->stream_mask & (1u << stream)))
      return;
   LLVMValueRef n = ssa_get(t, in->src[2].ssa->index, 0);
   if (!n) { VP_FAIL(t); return; }
   emit_store_i32(t, addk(t, t->gs_counts, 4u * gs_region(gi, stream)), n);
}

/* gs_post: thread g's staged primitives on the rasterized stream go to the
 * dense list from the offset the scan gave the thread, so the list holds every
 * thread's primitives in thread order; and every captured stream's primitives
 * are captured at the same offsets of their stream. */
static LLVMValueRef
emit_gs_post(struct vp_tr *t)
{
   const struct vp_gs_info *gi = t->gs_info;
   LLVMTypeRef p1[1] = { t->ptr };
   LLVMValueRef fn = LLVMAddFunction(t->mod, "gs_post",
      LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), p1, 1, false));
   LLVMValueRef arg = LLVMGetParam(fn, 0);
   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");
   LLVMBasicBlockRef go    = LLVMAppendBasicBlockInContext(t->ctx, fn, "go");
   LLVMBasicBlockRef end   = LLVMAppendBasicBlockInContext(t->ctx, fn, "end");
   LLVMPositionBuilderAtEnd(t->b, entry);
   #define POST_ARG(slot) \
      LLVMBuildLoad2(t->b, t->i64, LLVMBuildGEP2(t->b, t->i64, arg, \
         (LLVMValueRef[]){ LLVMConstInt(t->i32, (slot), false) }, 1, ""), "")
   #define POST_ARGP(slot) \
      (t->iptr == t->i64 ? POST_ARG(slot) : LLVMBuildTrunc(t->b, POST_ARG(slot), t->i32, ""))
   LLVMValueRef g = LLVMBuildAdd(t->b,
      LLVMBuildMul(t->b, emit_csr_read(t, VX_CSR_CTA_BLOCK_ID_X, "bid"),
                   emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X, "bdim"), ""),
      emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "tid"), "g");
   LLVMValueRef nthreads = LLVMBuildTrunc(t->b, POST_ARG(VP_GS_ARG_THREADS), t->i32, "");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, g, nthreads, ""), go, end);

   LLVMPositionBuilderAtEnd(t->b, go);
   const unsigned entry_bytes = sizeof(pipe_list_entry_t);
   LLVMValueRef rec_base = POST_ARGP(VP_GS_ARG_OUT);
   LLVMValueRef cells = LLVMBuildMul(t->b, vp_to_iptr(t, g), vp_iptr_const(t, 4u * gi->nregions), "");
   LLVMValueRef counts = LLVMBuildAdd(t->b, POST_ARGP(VP_GS_ARG_COUNTS), cells, "");
   LLVMValueRef offsets = LLVMBuildAdd(t->b, POST_ARGP(VP_GS_ARG_OFFSETS), cells, "");
   LLVMValueRef dense_base = POST_ARGP(VP_GS_ARG_DENSE);
   LLVMValueRef staged0 = LLVMBuildAdd(t->b, POST_ARGP(VP_GS_ARG_LIST),
      LLVMBuildMul(t->b, vp_to_iptr(t, g),
                   vp_iptr_const(t, entry_bytes * vp_gs_staged_regions(gi) * gi->max_prims),
                   ""),
      "staged");
   LLVMValueRef rec0 = LLVMBuildMul(t->b, g,
      LLVMConstInt(t->i32, gi->nregions * gi->max_vertices, false), "rec0");
   if (t->xfb_info && gi->layout.xfb_mask)
      t->xfb_desc = POST_ARGP(VP_ARG_VS_XFB);

   for (unsigned st = 0; st < 4; st++) {
      if (!(gi->stream_mask & (1u << st)))
         continue;
      const bool listed = st == 0;
      const bool capture = t->xfb_desc && ((gi->layout.xfb_streams >> st) & 1u);
      if (!listed && !capture)
         continue;
      const unsigned a = gs_region(gi, st);
      LLVMValueRef staged = addk(t, staged0, entry_bytes * a * gi->max_prims);
      LLVMValueRef cnt = emit_load_i32(t, addk(t, counts, 4u * a));
      LLVMValueRef off = emit_load_i32(t, addk(t, offsets, 4u * a));
      LLVMBasicBlockRef pre  = LLVMGetInsertBlock(t->b);
      LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(t->ctx, fn, "head");
      LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(t->ctx, fn, "body");
      LLVMBasicBlockRef next = LLVMAppendBasicBlockInContext(t->ctx, fn, "next");
      LLVMBuildBr(t->b, head);
      LLVMPositionBuilderAtEnd(t->b, head);
      LLVMValueRef k = LLVMBuildPhi(t->b, t->i32, "k");
      LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, k, cnt, ""), body, next);

      LLVMPositionBuilderAtEnd(t->b, body);
      LLVMValueRef n = LLVMBuildAdd(t->b, off, k, "n");
      LLVMValueRef recs[3];
      if (gi->out_verts == 1) {
         recs[0] = LLVMBuildAdd(t->b, rec0,
            LLVMBuildAdd(t->b, k, LLVMConstInt(t->i32, a * gi->max_vertices, false), ""), "");
      } else {
         LLVMValueRef src = LLVMBuildAdd(t->b, staged,
            LLVMBuildMul(t->b, vp_to_iptr(t, k), vp_iptr_const(t, entry_bytes), ""), "");
         for (unsigned v = 0; v < gi->out_verts; v++)
            recs[v] = emit_load_i32(t, addk(t, src, 4u * v));
      }
      if (listed) {
         LLVMValueRef dst = LLVMBuildAdd(t->b, dense_base,
            LLVMBuildMul(t->b, vp_to_iptr(t, n), vp_iptr_const(t, entry_bytes), ""), "");
         if (gi->out_verts == 1) {
            for (unsigned w = 0; w < 3; w++)
               emit_store_i32(t, addk(t, dst, 4u * w), recs[0]);
            /* A point's gl_PrimitiveID is its one vertex's. */
            LLVMValueRef id = LLVMConstInt(t->i32, 0, false);
            if (gi->layout.primid_off >= 0)
               id = LLVMBuildAnd(t->b, emit_load_i32(t, LLVMBuildAdd(t->b, rec_base,
                       LLVMBuildAdd(t->b, LLVMBuildMul(t->b, vp_to_iptr(t, recs[0]),
                                                       vp_iptr_const(t, t->out_stride), ""),
                                    vp_iptr_const(t, (unsigned)gi->layout.primid_off), ""), "")),
                                 LLVMConstInt(t->i32, PIPE_LIST_AUX_MASK, false), "");
            emit_store_i32(t, addk(t, dst, offsetof(pipe_list_entry_t, aux)), id);
         } else {
            LLVMValueRef src = LLVMBuildAdd(t->b, staged,
               LLVMBuildMul(t->b, vp_to_iptr(t, k), vp_iptr_const(t, entry_bytes), ""), "");
            for (unsigned w = 0; w < entry_bytes / 4u; w++)
               emit_store_i32(t, addk(t, dst, 4u * w), emit_load_i32(t, addk(t, src, 4u * w)));
         }
      }
      if (capture)
         emit_gs_xfb_prim(t, rec_base, st, n, recs);
      LLVMValueRef k1 = LLVMBuildAdd(t->b, k, LLVMConstInt(t->i32, 1, false), "");
      LLVMBasicBlockRef latch = LLVMGetInsertBlock(t->b);
      LLVMBuildBr(t->b, head);
      LLVMValueRef kin[2] = { LLVMConstInt(t->i32, 0, false), k1 };
      LLVMBasicBlockRef kbb[2] = { pre, latch };
      LLVMAddIncoming(k, kin, kbb, 2);
      LLVMPositionBuilderAtEnd(t->b, next);
   }
   LLVMBuildBr(t->b, end);

   LLVMPositionBuilderAtEnd(t->b, end);
   LLVMBuildRetVoid(t->b);
   #undef POST_ARGP
   #undef POST_ARG
   return fn;
}

/* Place the control stage's per-patch outputs in its patch record
 * (vp_ts_patch_off) and size the record. */
static void
tcs_scan_patch_outputs(struct vp_tr *t, struct nir_shader *nir, struct vp_tcs_info *ti)
{
   unsigned end = VP_TS_PATCH_VARYINGS;
   nir_foreach_shader_out_variable(var, nir) {
      if (!vp_ts_patch_var(var))
         continue;
      const int off = vp_ts_patch_off(var);
      if (off < 0 || t->nvars >= VP_MAXV) {
         mesa_logw("vortexpipe: TCS patch output at location %u has no patch record place",
                   var->data.location);
         VP_FAIL(t);
         return;
      }
      if (var->data.location >= VARYING_SLOT_PATCH0) {
         const unsigned e = ((unsigned)off & ~15u) + 16u * vp_out_nslots(t, var);
         if (e > end)
            end = e;
      }
      t->vars[t->nvars].var     = var;
      t->vars[t->nvars].alloca  = NULL;
      t->vars[t->nvars].out_off = off;
      t->nvars++;
   }
   ti->patch_stride = end;
}

/* The control stage's epilogue: once every invocation of the CTA's patches
 * has written its outputs, invocation 0 of each patch processes the patch's
 * levels into its descriptor, with the patch's gl_PrimitiveID, and counts --
 * when the launch passes them; with levels known on the host it passes none. */
static void
emit_tcs_epilogue(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef desc_out, LLVMValueRef counts,
                  LLVMValueRef mode, unsigned written)
{
   LLVMBasicBlockRef bb_on  = LLVMAppendBasicBlockInContext(t->ctx, fn, "tcs_setup_on");
   LLVMBasicBlockRef bb_one = LLVMAppendBasicBlockInContext(t->ctx, fn, "tcs_setup");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "tcs_setup_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, desc_out, vp_iptr_const(t, 0), ""),
                   bb_on, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_on);
   emit_vx_barrier(t);
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, t->ts_inv,
                                       LLVMConstInt(t->i32, 0, false), ""), bb_one, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_one);
   /* A level no store writes is 0. */
   for (unsigned k = 0; k < 6; k++) {
      if (!(written & (1u << k)))
         emit_store_i32(t, addk(t, t->ts_patch_rec,
                                k < 4 ? VP_TS_PATCH_OUTER + 4u * k : VP_TS_PATCH_INNER + 4u * (k - 4)),
                        LLVMConstInt(t->i32, 0, false));
   }
   LLVMTypeRef pty[5] = { t->i32, t->ptr, t->i32, t->ptr, t->ptr };
   LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), pty, 5, false);
   LLVMValueRef sfn = LLVMGetNamedFunction(t->mod, "gfx_tess_patch_setup");
   if (!sfn)
      sfn = vp_lib_fn(t, "gfx_tess_patch_setup", fty);
   LLVMValueRef p = vp_to_iptr(t, t->ts_patch);
   LLVMValueRef a[5] = {
      mode,
      LLVMBuildIntToPtr(t->b, t->ts_patch_rec, t->ptr, ""),
      t->ts_prim_id,
      LLVMBuildIntToPtr(t->b, LLVMBuildAdd(t->b, desc_out,
         LLVMBuildMul(t->b, p, vp_iptr_const(t, sizeof(gfx_tess_patch_t)), ""), ""), t->ptr, ""),
      LLVMBuildIntToPtr(t->b, LLVMBuildAdd(t->b, counts,
         LLVMBuildMul(t->b, p, vp_iptr_const(t, 12), ""), ""), t->ptr, ""),
   };
   LLVMBuildCall2(t->b, fty, sfn, a, 5, "");
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* The evaluation kernel: thread g of the grid evaluates points g, g + the
 * grid's threads, ... of the batch -- VP_TES_ARG_THREADS of them, or the count
 * the device holds at VP_TES_ARG_COUNT_ADDR, which THREADS then bounds. */
static LLVMValueRef
emit_tes_wrapper(struct vp_tr *t, LLVMValueRef point_fn, LLVMTypeRef point_ty)
{
   LLVMTypeRef p1[1] = { t->ptr };
   LLVMValueRef fn = LLVMAddFunction(t->mod, "kernel_main",
      LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), p1, 1, false));
   LLVMValueRef arg = LLVMGetParam(fn, 0);
   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");
   LLVMBasicBlockRef dev   = LLVMAppendBasicBlockInContext(t->ctx, fn, "count_dev");
   LLVMBasicBlockRef head  = LLVMAppendBasicBlockInContext(t->ctx, fn, "points");
   LLVMBasicBlockRef body  = LLVMAppendBasicBlockInContext(t->ctx, fn, "point");
   LLVMBasicBlockRef done  = LLVMAppendBasicBlockInContext(t->ctx, fn, "done");
   LLVMPositionBuilderAtEnd(t->b, entry);
   #define TW_ARG(slot) \
      LLVMBuildLoad2(t->b, t->i64, LLVMBuildGEP2(t->b, t->i64, arg, \
         (LLVMValueRef[]){ LLVMConstInt(t->i32, (slot), false) }, 1, ""), "")
   LLVMValueRef bound = LLVMBuildTrunc(t->b, TW_ARG(VP_TES_ARG_THREADS), t->i32, "bound");
   LLVMValueRef caddr = TW_ARG(VP_TES_ARG_COUNT_ADDR);
   #undef TW_ARG
   LLVMValueRef bdim = emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X, "bdim");
   LLVMValueRef g0 = LLVMBuildAdd(t->b,
      LLVMBuildMul(t->b, emit_csr_read(t, VX_CSR_CTA_BLOCK_ID_X, "bid"), bdim, ""),
      emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "tid"), "g0");
   LLVMValueRef step = LLVMBuildMul(t->b, emit_csr_read(t, VX_CSR_CTA_GRID_DIM_X, "grid"),
                                    bdim, "step");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, caddr, LLVMConstInt(t->i64, 0, false),
                                       ""), dev, head);
   LLVMPositionBuilderAtEnd(t->b, dev);
   LLVMValueRef cptr = LLVMBuildIntToPtr(t->b,
      t->iptr == t->i64 ? caddr : LLVMBuildTrunc(t->b, caddr, t->i32, ""), t->ptr, "");
   LLVMValueRef cnt = LLVMBuildLoad2(t->b, t->i32, cptr, "count");
   LLVMValueRef dn = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, cnt, bound, ""),
                                     cnt, bound, "");
   LLVMBuildBr(t->b, head);
   LLVMPositionBuilderAtEnd(t->b, head);
   LLVMValueRef n = LLVMBuildPhi(t->b, t->i32, "n");
   LLVMValueRef nin[2] = { bound, dn };
   LLVMBasicBlockRef nbb[2] = { entry, dev };
   LLVMAddIncoming(n, nin, nbb, 2);
   LLVMBuildBr(t->b, body);
   /* body: the loop over this thread's points */
   LLVMBasicBlockRef test = LLVMAppendBasicBlockInContext(t->ctx, fn, "test");
   LLVMMoveBasicBlockAfter(test, head);
   LLVMPositionBuilderAtEnd(t->b, body);
   LLVMValueRef g = LLVMBuildPhi(t->b, t->i32, "g");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, g, n, ""), test, done);
   LLVMPositionBuilderAtEnd(t->b, test);
   LLVMValueRef cargs[2] = { arg, g };
   LLVMBuildCall2(t->b, point_ty, point_fn, cargs, 2, "");
   LLVMValueRef gn = LLVMBuildAdd(t->b, g, step, "gnext");
   LLVMBuildBr(t->b, body);
   LLVMValueRef gin[2] = { g0, gn };
   LLVMBasicBlockRef gbb[2] = { head, test };
   LLVMAddIncoming(g, gin, gbb, 2);
   LLVMPositionBuilderAtEnd(t->b, done);
   LLVMBuildRetVoid(t->b);
   return fn;
}

/* tes_xfb: the evaluation stage's capture. Thread n captures primitive n of
 * the batch's list -- primitive order, the scan having placed every patch's --
 * from the records the evaluation kernel wrote, and thread 0 commits the
 * filled sizes for the batch's primitives (VP_XFB_STREAM_PRIMS) and counts
 * them as needed. */
static LLVMValueRef
emit_tes_xfb(struct vp_tr *t)
{
   LLVMTypeRef p1[1] = { t->ptr };
   LLVMValueRef fn = LLVMAddFunction(t->mod, "tes_xfb",
      LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), p1, 1, false));
   LLVMValueRef arg = LLVMGetParam(fn, 0);
   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");
   LLVMBasicBlockRef go    = LLVMAppendBasicBlockInContext(t->ctx, fn, "go");
   LLVMBasicBlockRef commit = LLVMAppendBasicBlockInContext(t->ctx, fn, "commit");
   LLVMPositionBuilderAtEnd(t->b, entry);
   #define XF_ARG(slot) \
      LLVMBuildLoad2(t->b, t->i64, LLVMBuildGEP2(t->b, t->i64, arg, \
         (LLVMValueRef[]){ LLVMConstInt(t->i32, (slot), false) }, 1, ""), "")
   #define XF_ARGP(slot) \
      (t->iptr == t->i64 ? XF_ARG(slot) : LLVMBuildTrunc(t->b, XF_ARG(slot), t->i32, ""))
   LLVMValueRef g = LLVMBuildAdd(t->b,
      LLVMBuildMul(t->b, emit_csr_read(t, VX_CSR_CTA_BLOCK_ID_X, "bid"),
                   emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X, "bdim"), ""),
      emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "tid"), "g");
   LLVMValueRef nprims = LLVMBuildTrunc(t->b, XF_ARG(VP_TES_ARG_THREADS), t->i32, "");
   t->xfb_desc = XF_ARGP(VP_ARG_VS_XFB);
   t->gs_thread = g;
   LLVMValueRef list = XF_ARGP(VP_TES_ARG_LIST);
   LLVMValueRef rec_base = XF_ARGP(VP_TES_ARG_OUT);
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, g, nprims, ""), go, commit);

   LLVMPositionBuilderAtEnd(t->b, go);
   LLVMValueRef ent = LLVMBuildAdd(t->b, list,
      LLVMBuildMul(t->b, vp_to_iptr(t, g), vp_iptr_const(t, sizeof(pipe_list_entry_t)), ""), "");
   LLVMValueRef recs[3];
   for (unsigned k = 0; k < t->cap_per; k++)
      recs[k] = emit_load_i32(t, addk(t, ent, 4u * k));
   emit_gs_xfb_prim(t, rec_base, 0, g, recs);
   LLVMBuildBr(t->b, commit);

   LLVMPositionBuilderAtEnd(t->b, commit);
   emit_gs_xfb_commit(t, fn, t->xfb_info);
   /* The primitives the capture needed room for, whether or not it had it. */
   LLVMBasicBlockRef need = LLVMAppendBasicBlockInContext(t->ctx, fn, "need");
   LLVMBasicBlockRef end  = LLVMAppendBasicBlockInContext(t->ctx, fn, "end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, g, LLVMConstInt(t->i32, 0, false), ""),
                   need, end);
   LLVMPositionBuilderAtEnd(t->b, need);
   emit_counter_add(t, fn, desc_addr_field(t, t->xfb_desc, VP_XFB_QUERY), GFX_QC_XFB_NEEDED,
                    nprims);
   LLVMBuildBr(t->b, end);
   LLVMPositionBuilderAtEnd(t->b, end);
   LLVMBuildRetVoid(t->b);
   #undef XF_ARGP
   #undef XF_ARG
   return fn;
}

/* ---- task and mesh stages ------------------------------------------------ */

/* A field of the workgroup's gfx_mesh_wg_t. */
static LLVMValueRef
ms_wg_u32(struct vp_tr *t, unsigned off)
{
   return emit_load_i32(t, addk(t, t->ms_wg, off));
}

static LLVMValueRef
ms_wg_addr(struct vp_tr *t, unsigned off, const char *name)
{
   LLVMValueRef v = LLVMBuildLoad2(t->b, t->i64,
      LLVMBuildIntToPtr(t->b, addk(t, t->ms_wg, off), t->ptr, ""), name);
   return t->iptr == t->i64 ? v : LLVMBuildTrunc(t->b, v, t->i32, "");
}

/* Record slots an arrayed mesh output takes per element: a compact array (clip
 * and cull distances) packs four floats to a slot. */
static unsigned
ms_out_nslots(const nir_variable *var)
{
   const struct glsl_type *e = glsl_type_is_array(var->type) ? glsl_get_array_element(var->type)
                                                             : var->type;
   if (var->data.compact)
      return DIV_ROUND_UP(glsl_get_length(e) + var->data.location_frac, 4);
   return vp_vary_nslots(e);
}

/* Place a mesh shader's outputs. Per-vertex ones take the vertex record layout
 * vs_scan_outputs gives a vertex shader's, by location. Per-primitive ones take
 * the primitive record: gl_PrimitiveID, gl_Layer and gl_ViewportIndex in the
 * first slot, a generic output in its location's slot. The vertex indices and
 * the cull flag go to the primitive's list entry. */
static void
ms_scan_outputs(struct vp_tr *t, struct nir_shader *nir, struct vp_mesh_info *mi)
{
   struct vp_vs_layout *l = &mi->layout;
   unsigned end = 1, pend = 1;
   bool prim_rec = false;
   nir_foreach_shader_out_variable(var, nir) {
      const int slot = vp_vary_slot(var->data.location);
      if (slot <= 0)
         continue;
      const unsigned e = (unsigned)slot + ms_out_nslots(var);
      if (vp_ms_out_class(var) == VP_MS_PRIM)
         pend = MAX2(pend, e);
      else if (vp_ms_out_class(var) == VP_MS_VERTEX)
         end = MAX2(end, e);
   }
   for (unsigned k = 0; k < VP_VS_MAX_SLOTS; k++)
      l->slot_loc[k] = -1;
   int loc_slot[NUM_TOTAL_VARYING_SLOTS];
   for (unsigned k = 0; k < NUM_TOTAL_VARYING_SLOTS; k++)
      loc_slot[k] = -1;
   l->psize_off = l->vpi_off = l->layer_off = l->primid_off = -1;
   nir_foreach_shader_out_variable(var, nir) {
      if (t->nvars >= VP_MAXV) { VP_FAIL(t); return; }
      const unsigned loc = var->data.location;
      const unsigned frac = 4u * var->data.location_frac;
      int off = -1;
      switch (vp_ms_out_class(var)) {
      case VP_MS_INDICES:
         off = 0;
         break;
      case VP_MS_CULL:
         off = (int)offsetof(pipe_list_entry_t, aux);
         mi->writes_cull = true;
         break;
      case VP_MS_PRIM: {
         prim_rec = true;
         const int slot = vp_vary_slot(loc);
         if (slot > 0) {
            off = 16 * slot + (int)frac;
         } else if (loc == VARYING_SLOT_PRIMITIVE_ID) {
            off = l->primid_off = 0;
         } else if (loc == VARYING_SLOT_LAYER) {
            off = l->layer_off = 4;
         } else if (loc == VARYING_SLOT_VIEWPORT) {
            off = l->vpi_off = 8;
         } else {
            mesa_logw("vortexpipe: mesh per-primitive output at location %u has no "
                      "primitive record slot", loc);
            VP_FAIL(t);
            return;
         }
      } break;
      case VP_MS_VERTEX: {
         int slot = vp_vary_slot(loc);
         const unsigned n = ms_out_nslots(var);
         if (slot < 0) {
            if (loc + n > NUM_TOTAL_VARYING_SLOTS) { VP_FAIL(t); return; }
            slot = loc_slot[loc] >= 0 ? loc_slot[loc] : (int)end;
            for (unsigned k = 0; k < n; k++)
               loc_slot[loc + k] = slot + (int)k;
            end = MAX2(end, (unsigned)slot + n);
         }
         if (end > VP_VS_MAX_SLOTS) {
            mesa_logw("vortexpipe: mesh vertex record needs %u slots, more than %u", end,
                      VP_VS_MAX_SLOTS);
            VP_FAIL(t);
            return;
         }
         for (unsigned k = 0; k < n; k++)
            l->slot_loc[slot + k] = (int)(loc + k);
         off = 16 * slot + (int)frac;
         if (loc == VARYING_SLOT_PSIZ)
            l->psize_off = off;
      } break;
      }
      t->vars[t->nvars].var     = var;
      t->vars[t->nvars].alloca  = NULL;
      t->vars[t->nvars].out_off = off;
      t->nvars++;
   }
   if (pend > VP_VS_MAX_SLOTS) {
      mesa_logw("vortexpipe: mesh primitive record needs %u slots, more than %u", pend,
                VP_VS_MAX_SLOTS);
      VP_FAIL(t);
      return;
   }
   t->out_stride = 16u * end;
   l->stride = t->out_stride;
   l->nslots = end;
   mi->prim_stride = prim_rec ? 16u * pend : 0u;
   vs_scan_clip_cull(t, nir, l);
}

/* The address an access to element `idx` of mesh output `var` (at `base`, the
 * element-0 address) reaches: its record or list entry, or the sink when the
 * index is past the declared array, which the specification leaves undefined
 * and the slot of the next workgroup must not see. */
static LLVMValueRef
ms_out_element(struct vp_tr *t, const nir_variable *var, LLVMValueRef base, LLVMValueRef idx)
{
   const struct vp_mesh_info *mi = t->ms_info;
   unsigned stride, limit;
   switch (vp_ms_out_class(var)) {
   case VP_MS_VERTEX:
      stride = t->out_stride;
      limit = mi->max_vertices;
      break;
   case VP_MS_PRIM:
      stride = mi->prim_stride;
      limit = mi->max_prims;
      break;
   case VP_MS_INDICES:
      /* A static count's entries are the dense list, as many per workgroup. */
      stride = sizeof(pipe_list_entry_t);
      limit = mi->static_prims >= 0 ? (unsigned)mi->static_prims : mi->max_prims;
      break;
   default:
      stride = sizeof(pipe_list_entry_t);
      limit = mi->max_prims;
      break;
   }
   LLVMValueRef in = LLVMBuildICmp(t->b, LLVMIntULT, idx, LLVMConstInt(t->i32, limit, false),
                                   "msin");
   LLVMValueRef addr = LLVMBuildAdd(t->b, base,
      LLVMBuildMul(t->b, vp_to_iptr(t, idx), vp_iptr_const(t, stride), ""), "msout");
   return LLVMBuildSelect(t->b, in, addr, t->ms_sink, "msaddr");
}

/* The value a store to the vertex indices writes: with a static count, the
 * index of the record across the window, clamped into the workgroup's own, as
 * setup reads it from the dense list; otherwise the shader's own, which the
 * compaction checks against the vertex count. */
static LLVMValueRef
ms_index_value(struct vp_tr *t, LLVMValueRef v)
{
   const struct vp_mesh_info *mi = t->ms_info;
   if (mi->static_prims < 0)
      return v;
   LLVMValueRef top = LLVMConstInt(t->i32, mi->max_vertices - 1u, false);
   LLVMValueRef c = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, v, top, ""), v, top,
                                    "msidx");
   return LLVMBuildAdd(t->b, c, t->ms_vrec_index, "msrec");
}

/* gl_LocalInvocationID of a task or mesh invocation: the workgroup runs as a
 * one-dimensional CTA, its thread the linear index. With quad derivative
 * groups, lanes 4q..4q+3 take the 2x2 block quad q of the x-y plane names, row
 * pairs left to right, as llvmpipe numbers them:
 *    x = ((i & ~3) / 2 + i % 2) % bx,  y = ((i / bx) & ~1) + (i / 2) % 2. */
static LLVMValueRef
ms_local_id(struct vp_tr *t, unsigned c)
{
   const struct vp_mesh_info *mi = t->ms_info;
   LLVMValueRef i = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "msltid");
   const unsigned bx = MAX2(mi->block[0], 1u), by = MAX2(mi->block[1], 1u);
   if (t->ms_quads && c < 2) {
      LLVMValueRef k = c == 0
         ? LLVMBuildOr(t->b,
                       LLVMBuildLShr(t->b, LLVMBuildAnd(t->b, i, LLVMConstInt(t->i32, ~3u, false), ""),
                                     LLVMConstInt(t->i32, 1, false), ""),
                       LLVMBuildAnd(t->b, i, LLVMConstInt(t->i32, 1, false), ""), "")
         : LLVMBuildOr(t->b,
                       LLVMBuildAnd(t->b, LLVMBuildUDiv(t->b, i, LLVMConstInt(t->i32, bx, false), ""),
                                    LLVMConstInt(t->i32, ~1u, false), ""),
                       LLVMBuildAnd(t->b, LLVMBuildLShr(t->b, i, LLVMConstInt(t->i32, 1, false), ""),
                                    LLVMConstInt(t->i32, 1, false), ""), "");
      return LLVMBuildURem(t->b, k, LLVMConstInt(t->i32, c == 0 ? bx : by, false),
                           c == 0 ? "qlidx" : "qlidy");
   }
   if (c == 0)
      return bx == 1 ? LLVMConstInt(t->i32, 0, false)
                     : LLVMBuildURem(t->b, i, LLVMConstInt(t->i32, bx, false), "lidx");
   if (c == 1)
      return LLVMBuildURem(t->b, LLVMBuildUDiv(t->b, i, LLVMConstInt(t->i32, bx, false), ""),
                           LLVMConstInt(t->i32, by, false), "lidy");
   return LLVMBuildUDiv(t->b, i, LLVMConstInt(t->i32, bx * by, false), "lidz");
}

/* Opens a block only the workgroup's first invocation runs; the block returned
 * is where the others continue, and the caller closes it there. */
static LLVMBasicBlockRef
ms_first_invocation_begin(struct vp_tr *t, const char *name)
{
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_w = LLVMAppendBasicBlockInContext(t->ctx, fn, name);
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "");
   LLVMValueRef first = LLVMBuildICmp(t->b, LLVMIntEQ,
                                      emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, ""),
                                      LLVMConstInt(t->i32, 0, false), "");
   LLVMBuildCondBr(t->b, first, bb_w, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_w);
   return bb_end;
}

static void
ms_first_invocation_end(struct vp_tr *t, LLVMBasicBlockRef bb_end)
{
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* EmitMeshTasksEXT: the task's mesh grid and the workgroups it makes, as the
 * workgroup's first invocation gives them. Their count is taken in 64 bits and
 * held to the limit, which bounds every sum of counts the chunk scan forms. */
static void
emit_ts_launch(struct vp_tr *t, nir_intrinsic_instr *in)
{
   LLVMValueRef v[3];
   for (unsigned c = 0; c < 3; c++) {
      v[c] = ssa_get(t, in->src[0].ssa->index, c);
      if (!v[c]) { VP_FAIL(t); return; }
   }
   LLVMBasicBlockRef bb_end = ms_first_invocation_begin(t, "ts_launch");
   LLVMValueRef grid = ms_wg_addr(t, offsetof(gfx_mesh_wg_t, grid), "msgrid");
   LLVMValueRef n = LLVMConstInt(t->i64, 1, false);
   for (unsigned c = 0; c < 3; c++) {
      emit_store_i32(t, addk(t, grid, 4u * c), v[c]);
      n = LLVMBuildMul(t->b, n, LLVMBuildZExt(t->b, v[c], t->i64, ""), "");
   }
   LLVMValueRef top = LLVMConstInt(t->i64, GFX_MESH_MAX_WORKGROUPS, false);
   n = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntULT, n, top, ""), n, top, "");
   emit_store_i32(t, ms_wg_addr(t, offsetof(gfx_mesh_wg_t, count), "mscount"),
                  LLVMBuildTrunc(t->b, n, t->i32, ""));
   ms_first_invocation_end(t, bb_end);
}

/* SetMeshOutputsEXT: pad the records the workgroup emits, then store its
 * counts, as its first invocation gives them, for the compaction after the
 * body. A static count needs no stored counts. */
static void
emit_ms_set_counts(struct vp_tr *t, nir_intrinsic_instr *in)
{
   LLVMValueRef v[2];
   for (unsigned k = 0; k < 2; k++) {
      v[k] = ssa_get(t, in->src[k].ssa->index, 0);
      if (!v[k]) { VP_FAIL(t); return; }
   }
   vp_emit_ms_rec_pad(t, v[0], v[1]);
   if (t->ms_info->static_prims >= 0)
      return;
   LLVMBasicBlockRef bb_end = ms_first_invocation_begin(t, "ms_counts");
   LLVMValueRef counts = ms_wg_addr(t, offsetof(gfx_mesh_wg_t, counts), "mscounts");
   for (unsigned k = 0; k < 2; k++)
      emit_store_i32(t, addk(t, counts, 4u * k), v[k]);
   ms_first_invocation_end(t, bb_end);
}

/* The task payload address of a payload access: the workgroup's payload, the
 * access's base and its offset source. */
static LLVMValueRef
ms_payload_addr(struct vp_tr *t, nir_intrinsic_instr *in, unsigned src)
{
   return LLVMBuildAdd(t->b, LLVMBuildAdd(t->b, t->ms_payload,
                          vp_iptr_const(t, nir_intrinsic_base(in)), ""),
                       vp_to_iptr(t, intr_src(t, in, src)), "payload");
}

/* Whether the shader calls interpolateAtOffset/AtSample/AtCentroid. */
static bool
vp_nir_uses_interp_at(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_interp_deref_at_offset ||
                op == nir_intrinsic_interp_deref_at_sample ||
                op == nir_intrinsic_interp_deref_at_centroid)
               return true;
         }
      }
   }
   return false;
}

/* Perspective-correct barycentrics beta_k = F_k / sum(F) of a primitive's edge
 * planes (rast_vary_t at `vary`) at window position (xf, yf) in the plane
 * space (the pixel centre at integer coordinates), and, with `rec` given, the
 * screen-linear weights lambda_k = beta_k*w_k / sum(beta_j*w_j); *wsum_out is
 * that sum. */
static void
emit_fs_bary_at(struct vp_tr *t, LLVMValueRef vary, const LLVMValueRef rec[3],
                LLVMValueRef xf, LLVMValueRef yf, LLVMValueRef beta[3],
                LLVMValueRef lambda[3], LLVMValueRef *wsum_out)
{
   LLVMValueRef f[3];
   for (unsigned k = 0; k < 3; k++) {
      const unsigned o = (unsigned)offsetof(rast_vary_t, bary) + k * 12u;
      f[k] = LLVMBuildFAdd(t->b,
         LLVMBuildFAdd(t->b,
            LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, vary, o)), xf, ""),
            LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, vary, o + 4)), yf, ""), ""),
         emit_load_f32(t, addk(t, vary, o + 8)), "F");
   }
   LLVMValueRef sum = LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b, f[0], f[1], ""), f[2], "Fsum");
   LLVMValueRef nz = LLVMBuildFCmp(t->b, LLVMRealONE, sum, LLVMConstReal(t->f32, 0.0), "");
   LLVMValueRef inv = LLVMBuildSelect(t->b, nz,
      LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 1.0), sum, ""),
      LLVMConstReal(t->f32, 0.0), "Finv");
   for (unsigned k = 0; k < 3; k++)
      beta[k] = LLVMBuildFMul(t->b, f[k], inv, "beta");
   if (!lambda)
      return;
   LLVMValueRef bw[3];
   for (unsigned k = 0; k < 3; k++)
      bw[k] = LLVMBuildFMul(t->b, beta[k], emit_load_f32(t, addk(t, rec[k], 12)), "");
   LLVMValueRef wsum = LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b, bw[0], bw[1], ""), bw[2], "wsum");
   LLVMValueRef wnz = LLVMBuildFCmp(t->b, LLVMRealONE, wsum, LLVMConstReal(t->f32, 0.0), "");
   LLVMValueRef winv = LLVMBuildSelect(t->b, wnz,
      LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 1.0), wsum, ""),
      LLVMConstReal(t->f32, 0.0), "winv");
   for (unsigned k = 0; k < 3; k++)
      lambda[k] = LLVMBuildFMul(t->b, bw[k], winv, "lambda");
   if (wsum_out)
      *wsum_out = wsum;
}

/* Assign each fragment-shader input varying and output a 16-byte slot,
 * in declaration order. Inputs index the interpolated-varyings area
 * the kernel wrapper fills; outputs index the colour-output area. */
static void
fs_scan_io(struct vp_tr *t, struct nir_shader *nir)
{
   unsigned off = 0;
   t->fs_pos_off = -1;
   t->fs_pntc_off = -1;
   t->fs_vpi_off = t->fs_layer_off = t->fs_primid_off = -1;
   nir_foreach_shader_in_variable(var, nir) {
      if (t->nvars >= VP_MAXV) { VP_FAIL(t); return; }
      /* gl_FragCoord is a system value wearing an input's clothes. It takes a
       * slot in the record like any other input, but the wrapper writes it from
       * the pixel address and the primitive rather than interpolating it. */
      int src_off = -1, clip_elem = -1;
      if (var->data.location == VARYING_SLOT_POS) {
         t->fs_pos_off = (int)off;
      } else if (var->data.location == VARYING_SLOT_PNTC) {
         t->fs_pntc_off = (int)off;
      } else if (var->data.location == VARYING_SLOT_VIEWPORT) {
         t->fs_vpi_off = (int)off;
      } else if (var->data.location == VARYING_SLOT_LAYER) {
         t->fs_layer_off = (int)off;
      } else if (var->data.location == VARYING_SLOT_PRIMITIVE_ID) {
         t->fs_primid_off = (int)off;
      } else if (var->data.location == VARYING_SLOT_CLIP_DIST0 ||
                 var->data.location == VARYING_SLOT_CLIP_DIST1) {
         clip_elem = 4 * (int)(var->data.location - VARYING_SLOT_CLIP_DIST0) +
                     (int)var->data.location_frac;
         src_off = 0;
      } else {
         const int slot = vp_vary_slot(var->data.location);
         if (slot <= 0) {
            mesa_logw("vortexpipe: FS input at location %u is not a generic "
                      "varying, which the device varying path does not carry; "
                      "this draw runs on llvmpipe", var->data.location);
            VP_FAIL(t); return;
         }
         /* A 64-bit input is flat by Vulkan rule, and a flat input is copied
          * word for word from the provoking record, which carries a double as
          * its two halves where the vertex shader stored it. */
         if (glsl_type_contains_64bit(var->type) && !var->data.per_primitive &&
             var->data.interpolation != INTERP_MODE_FLAT) {
            mesa_logw("vortexpipe: FS input at location %u is 64-bit and not flat; "
                      "this draw runs on llvmpipe", var->data.location);
            VP_FAIL(t); return;
         }
         src_off = 16 * slot + 4 * (int)var->data.location_frac;
      }
      t->vars[t->nvars].var     = var;
      t->vars[t->nvars].alloca  = NULL;
      t->vars[t->nvars].out_off = (int)off;
      t->vars[t->nvars].src_off = src_off;
      t->vars[t->nvars].clip_elem = clip_elem;
      t->nvars++;
      off += 16u * vp_vary_nslots(var->type);
   }
   /* One slot past the declared inputs for the system values with no variable
    * of their own (gl_FrontFacing, gl_ViewIndex). */
   t->fs_sysval_off = off;
   t->fs_in_words = off / 4u + 4u;
   t->fs_interp_off = -1;
   if (vp_nir_uses_interp_at(nir)) {
      t->fs_interp_off = (int)(off + 16u);
      t->fs_in_words += VP_INTERP_REC_BYTES / 4u;
   }
   /* Output slots are keyed by render-target index: a colour output at
    * FRAG_RESULT_DATA0+k lands at out slot k*16, so the wrapper can pack colours
    * 0..num_color-1 deterministically regardless of declaration order. Non-colour
    * outputs get a slot past the colour area, where a store cannot corrupt a
    * colour; gl_FragDepth's is read back for the fragment's depth and
    * gl_FragStencilRefARB's for its stencil reference. */
   unsigned num_color = 0, scratch = 0;
   t->fs_depth_off = -1;
   t->fs_stencil_off = -1;
   t->fs_smask_off = -1;
   t->fs_src1_off = -1;
   nir_foreach_shader_out_variable(var, nir) {
      if (t->nvars >= VP_MAXV) { VP_FAIL(t); return; }
      unsigned loc = var->data.location;
      int rt;
      if (loc == FRAG_RESULT_COLOR) {
         rt = 0;                              /* broadcast colour -> RT0 */
      } else if (loc >= FRAG_RESULT_DATA0 && var->data.index == 1) {
         rt = -1;                             /* second source: scratch slot */
      } else if (loc >= FRAG_RESULT_DATA0) {
         rt = (int)(loc - FRAG_RESULT_DATA0); /* explicit MRT index */
      } else {
         rt = -1;                             /* depth/stencil: scratch slot */
      }
      unsigned slot;
      if (rt < 0) {
         slot = GFX_OM_MAX_RT + scratch;      /* scratch area past the colours */
         scratch++;
      } else {
         /* An output array takes a render target per element. */
         const unsigned nrt = MAX2(glsl_count_attribute_slots(var->type, false), 1u);
         if ((unsigned)rt >= t->fs_color_limit || (unsigned)rt + nrt > GFX_OM_MAX_RT) {
            /* No colour attachment behind it (at or past the draw's attachment
             * slots), or past what the merger can address: Vulkan discards such
             * an output, so it takes scratch slots -- the shader still stores to
             * it -- and exports nothing, and the outputs that have attachments
             * keep the draw on the device. (Failing the shader instead sent
             * every draw with it to llvmpipe, a no-op under STRICT.) */
            slot = GFX_OM_MAX_RT + scratch;
            scratch += nrt;
         } else {
            /* Elements of an array that run past the draw's attachments still
             * land in the colour area, which is not exported beyond num_color. */
            slot = (unsigned)rt;
            const unsigned end = MIN2((unsigned)rt + nrt, t->fs_color_limit);
            if (end > num_color) num_color = end;
         }
      }
      t->vars[t->nvars].var     = var;
      t->vars[t->nvars].alloca  = NULL;
      t->vars[t->nvars].out_off = (int)(slot * 16);
      if (loc == FRAG_RESULT_DEPTH)
         t->fs_depth_off = (int)(slot * 16);
      if (loc == FRAG_RESULT_STENCIL)
         t->fs_stencil_off = (int)(slot * 16);
      if (loc == FRAG_RESULT_SAMPLE_MASK)
         t->fs_smask_off = (int)(slot * 16);
      if (loc >= FRAG_RESULT_DATA0 && var->data.index == 1) {
         if (loc != FRAG_RESULT_DATA0) {
            mesa_loge("vortexpipe: a second colour source past RT0 has no merge path");
            VP_FAIL(t); return;
         }
         t->fs_src1_off = (int)(slot * 16);
      }
      t->nvars++;
   }
   t->fs_num_color = num_color ? num_color : 1;
   t->fs_out_words = (GFX_OM_MAX_RT + scratch) * 4;
}

/* ---- fragment-kernel wrapper ----------------------- *
 * A fragment shader runs on Vortex as a rasterizer-driven kernel: every
 * thread polls vx_rast() for quads, the wrapper interpolates the
 * varyings from the bcoord CSRs + the primitive buffer, calls the
 * translated fragment-shader body (fs_main), and writes the framebuffer.
 * The wrapper is hand-emitted -- it is the driver's fixed-function glue
 * around the programmable stage, and the translator's first emission of
 * control flow (a loop + per-pixel branches).                          */

/* address + constant byte offset. `v` is an iptr (i32 on rv32, i64 on
 * rv64); the constant matches so LLVM's Add doesn't see a width mismatch. */
static LLVMValueRef
addk(struct vp_tr *t, LLVMValueRef v, unsigned k)
{
   return LLVMBuildAdd(t->b, v, vp_iptr_const(t, k), "");
}

/* load an i32 from an i32 byte address */
static LLVMValueRef
emit_load_i32(struct vp_tr *t, LLVMValueRef addr)
{
   return LLVMBuildLoad2(t->b, t->i32,
      LLVMBuildIntToPtr(t->b, addr, t->ptr, ""), "");
}

static void
emit_store_i32(struct vp_tr *t, LLVMValueRef addr, LLVMValueRef val)
{
   LLVMBuildStore(t->b, val,
      LLVMBuildIntToPtr(t->b, addr, t->ptr, ""));
}

/* This lane's fragment payload. The raster engine packs it into the launch message
 * and the core lands it in the warp's launch registers before the warp is
 * activated, so reading it is a CSR read -- no window op, no memory traffic.
 *   word 0 = pos (x[15:0] | y[30:16] | covered[31])
 *   word 1 = pid
 */
static LLVMValueRef
emit_vx_frag_payload(struct vp_tr *t, unsigned word)
{
   return emit_csr_read(t, word ? VX_CSR_FRAG_PID : VX_CSR_FRAG_POS,
                        word ? "frag_pid" : "frag_pos");
}

/* vx_shfl_bfly scoped to a quad: lane l exchanges with lane l^dir (dir 1 =
 * horizontal neighbour, 2 = vertical). custom-0 funct3=6 funct2=1; rs2 packs the
 * segment operands that confine the permute to four adjacent lanes.
 *
 * A shuffle whose source lane is INACTIVE returns the reader's own value, so the
 * difference collapses to zero rather than faulting -- which is why the four lanes
 * of a quad must all run the shader, helper lanes included. */
static LLVMValueRef
emit_vx_quad_swap(struct vp_tr *t, LLVMValueRef value, unsigned dir)
{
   const uint32_t bc = (VP_QUAD_SHFL_MASK << 12) | (VP_QUAD_SHFL_CVAL << 6) | dir;
   const char *s = ".insn r 11, 6, 1, $0, $1, $2";
   const char *c = "=r,r,r";
   LLVMTypeRef args[2] = { t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(t->i32, args, 2, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, (char *)s, strlen(s), (char *)c,
                                      strlen(c), /*HasSideEffects*/ false, false,
                                      LLVMInlineAsmDialectATT, false);
   LLVMValueRef a[2] = { value, LLVMConstInt(t->i32, bc, false) };
   return LLVMBuildCall2(t->b, fnty, ia, a, 2, "quad_swap");
}

/* Screen-space derivative of a float: the difference against this lane's quad
 * neighbour. Vortex has one derivative precision, so fine/coarse both land here.
 *
 * The exchange is a SYMMETRIC xor-swap, so a bare (neighbour - self) would hand the
 * two lanes of a pair opposite signs. The derivative must point the same way for the
 * whole quad -- increasing x for ddx, increasing y for ddy -- so the lane that holds
 * the FAR pixel of the pair (sub & dir) subtracts the other way.
 * (|d| is unaffected, which is why an fwidth()-only shader would never notice.)
 *
 * The pixel's place in its quad is the SIMD lane (VX_CSR_THREAD_ID), the same
 * lane the shuffle permutes by -- never the CTA thread index. A fragment warp
 * the RASTER unit pushes is not a CTA: the RTL keeps its quad stamp in the
 * per-lane launch record the CTA thread index otherwise occupies, so
 * CTA_THREAD_ID_X reads stamp bits there and the far/near choice, hence the
 * derivative's sign, followed the pixel position. (SimX gives such a warp a
 * thread index equal to the lane modulo its whole-quad block, which hid this on
 * every SimX run.) */
static LLVMValueRef
emit_quad_deriv(struct vp_tr *t, LLVMValueRef value, unsigned dir)
{
   LLVMValueRef self = LLVMBuildBitCast(t->b, value, t->i32, "");
   LLVMValueRef nb   = emit_vx_quad_swap(t, self, dir);
   LLVMValueRef fs   = LLVMBuildBitCast(t->b, self, t->f32, "");
   LLVMValueRef fn_  = LLVMBuildBitCast(t->b, nb,   t->f32, "");

   LLVMValueRef lane = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
   LLVMValueRef far  = LLVMBuildICmp(t->b, LLVMIntNE,
      LLVMBuildAnd(t->b, lane, LLVMConstInt(t->i32, dir, false), ""),
      LLVMConstInt(t->i32, 0, false), "far");

   LLVMValueRef fwd = LLVMBuildFSub(t->b, fn_, fs, "");   /* near lane: nb - self */
   LLVMValueRef rev = LLVMBuildFSub(t->b, fs, fn_, "");   /* far lane:  self - nb */
   return LLVMBuildBitCast(t->b,
      LLVMBuildSelect(t->b, far, rev, fwd, "deriv"), t->i32, "");
}

/* vx_om_export: emit one fragment as a STORE into the OM aperture (custom-1
 * funct3=3, R4-type, rd=x0). rs1=aperture address, rs2=colour, rs3=depth;
 * funct2 = {has_depth, has_colour}: 3 (both), or 2 for a depth-only record.
 * The cluster's OM steer peels the store off the L1->L2 trunk and the OM
 * ingress turns it back into a fragment, so the LSU never learns that OM
 * exists. */
static void
emit_vx_om_export(struct vp_tr *t, LLVMValueRef addr, LLVMValueRef colour,
                  LLVMValueRef depth, bool depth_only)
{
   const char *s = depth_only ? ".insn r4 43, 3, 2, x0, $0, $1, $2"
                              : ".insn r4 43, 3, 3, x0, $0, $1, $2";
   /* The address is pointer-wide: the LSU decodes the aperture by comparing the
    * whole address against the aperture range, and rv64 holds a 32-bit value in
    * a register SIGN-extended -- so an i32 base of 0xE0000000 would arrive as
    * 0xffffffff_e0000000 and match nothing. Colour and depth are payload and
    * stay 32-bit. */
   LLVMTypeRef args[3] = { t->iptr, t->i32, t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx),
                                       args, 3, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "r,r,r", 6,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef a[3] = { addr, colour, depth };
   LLVMBuildCall2(t->b, fnty, ia, a, 3, "");
}

/* Primitive-order merge (vx_frag_order_wait / vx_frag_order_release): the wait
 * parks the warp until every fragment warp launched before it on this core has
 * released, and the release admits the next. The release retires only once this
 * merge's stores and exports have reached the L1, so the next warp's merge
 * observes them. */
static void
emit_vx_frag_order(struct vp_tr *t, bool release)
{
   const char *s = release ? ".insn r4 43, 4, 1, x0, x0, x0, x0"
                           : ".insn r4 43, 4, 0, x0, x0, x0, x0";
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), NULL, 0, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, strlen(s), "~{memory}", 9,
                                      /*HasSideEffects*/ true,
                                      /*IsAlignStack*/ false,
                                      LLVMInlineAsmDialectATT,
                                      /*CanThrow*/ false);
   LLVMValueRef call = LLVMBuildCall2(t->b, fnty, ia, NULL, 0, "");
   /* Both act once per warp, at its end of packet, whatever its mask: a copy
    * duplicated into the coverage-divergent merge would release twice. */
   unsigned conv = LLVMGetEnumAttributeKindForName("convergent", 10);
   LLVMAddCallSiteAttribute(call, LLVMAttributeFunctionIndex,
                            LLVMCreateEnumAttribute(t->ctx, conv, 0));
}

/* Aperture address of one pixel: base + ((y << xbits) | x) << record_shift,
 * with xbits and record_shift unpacked from the FS arg block (per-draw). A
 * colour+depth pair carries the attachment and face in its depth word
 * (emit_om_depth_word); a one-word depth record takes the face in y, above
 * the row bits. */
static LLVMValueRef
emit_om_aperture_addr(struct vp_tr *t, LLVMValueRef xbits, LLVMValueRef shift,
                      LLVMValueRef x, LLVMValueRef y)
{
   LLVMValueRef idx = LLVMBuildOr(t->b, LLVMBuildShl(t->b, y, xbits, ""), x, "");
   return LLVMBuildAdd(t->b,
      LLVMConstInt(t->iptr, (uint32_t)VX_MEM_OM_BASE_ADDR, false),
      vp_to_iptr(t, LLVMBuildShl(t->b, idx, shift, "")), "");
}

/* The depth word of a pair: VX_OM_DEPTH_BITS of depth, the attachment index,
 * the face and, under 4x multisampling, the sample the export merges
 * (VX_OM_DEPTH_WORD_*). `depth` is already within its bits; `sample` is -1 at one
 * sample. */
static LLVMValueRef
emit_om_depth_word(struct vp_tr *t, LLVMValueRef depth, LLVMValueRef face, unsigned rt,
                   int sample)
{
   LLVMValueRef w = LLVMBuildOr(t->b, depth,
      LLVMBuildShl(t->b, face, LLVMConstInt(t->i32, VX_OM_DEPTH_WORD_FACE_SHIFT, false), ""), "");
   if (rt)
      w = LLVMBuildOr(t->b, w,
         LLVMConstInt(t->i32, (uint64_t)rt << VX_OM_DEPTH_WORD_RT_SHIFT, false), "");
   if (sample >= 0)
      w = LLVMBuildOr(t->b, w,
         LLVMConstInt(t->i32, (uint64_t)sample << VX_OM_DEPTH_WORD_SAMPLE_SHIFT, false), "");
   return w;
}

/* The y field of an export whose meta fields ride the address: `meta` (the face,
 * and the attachment above it) above y, and under 4x the sample between them
 * (VX_DCR_OM_APERTURE_*). `sample` is -1 at one sample. */
static LLVMValueRef
emit_om_meta_y(struct vp_tr *t, LLVMValueRef meta, int sample, LLVMValueRef y)
{
   if (sample >= 0)
      meta = LLVMBuildOr(t->b, LLVMBuildShl(t->b, meta, LLVMConstInt(t->i32, 2, false), ""),
                         LLVMConstInt(t->i32, (uint64_t)sample, false), "meta_s");
   return LLVMBuildOr(t->b, LLVMBuildShl(t->b, meta, t->om_ap_ybits, ""), y, "meta_y");
}

/* The fixed-function merger's exports of one fragment -- or, under 4x, of one of
 * its samples (`sample` >= 0) -- once per colour attachment, at `depth`, into
 * merge row `py`. Ends with a branch to `bb_done`.
 *
 * Each export re-runs the depth/stencil stage, so several of them are only
 * self-consistent while that stage cannot change state between them -- the draw
 * path keeps a depth- or stencil-WRITING multi-attachment draw on the software
 * merger, and both the RTL and the SimX model assert it rather than trusting
 * that. num_color == 1 unrolls to exactly the single-attachment export. */
static void
emit_ff_om_exports(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef pxc, LLVMValueRef py,
                   LLVMValueRef face, const LLVMValueRef *rgba_rt, unsigned num_color,
                   LLVMValueRef depth, int sample, LLVMBasicBlockRef bb_done)
{
   LLVMValueRef om_addr = emit_om_aperture_addr(t, t->om_ap_xbits, t->om_ap_shift, pxc, py);
   if (num_color == 1) {
      /* A draw with its colour masked off takes one-word depth records
       * (record shift 2): the face moves into the address, above y, and the word
       * is the depth alone. The choice is the draw's, so the branch is uniform. */
      LLVMBasicBlockRef bb_z  = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_z");
      LLVMBasicBlockRef bb_cz = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_cz");
      /* A D32F pair carries the face above y the same way, since its depth fills
       * the word. */
      LLVMValueRef fy = emit_om_meta_y(t, face, sample, py);
      LLVMBuildCondBr(t->b,
         LLVMBuildICmp(t->b, LLVMIntEQ, t->om_ap_shift,
                       LLVMConstInt(t->i32, 2, false), "depth_only"),
         bb_z, bb_cz);
      LLVMPositionBuilderAtEnd(t->b, bb_z);
      emit_vx_om_export(t, emit_om_aperture_addr(t, t->om_ap_xbits, t->om_ap_shift, pxc, fy),
                        rgba_rt[0], depth, true);
      LLVMBuildBr(t->b, bb_done);
      LLVMPositionBuilderAtEnd(t->b, bb_cz);
      if (t->fs_zfmt == VP_FS_Z_FLOAT32)
         emit_vx_om_export(t, emit_om_aperture_addr(t, t->om_ap_xbits, t->om_ap_shift, pxc, fy),
                           rgba_rt[0], depth, false);
      else
         emit_vx_om_export(t, om_addr, rgba_rt[0],
                           emit_om_depth_word(t, depth, face, 0, sample), false);
   } else {
      for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++) {
         if (t->fs_zfmt == VP_FS_Z_FLOAT32) {
            /* The attachment sits above the face, as the face above y. */
            LLVMValueRef meta = LLVMBuildOr(t->b, face,
               LLVMConstInt(t->i32, rt << 1, false), "");
            emit_vx_om_export(t, emit_om_aperture_addr(t, t->om_ap_xbits, t->om_ap_shift,
                                                       pxc, emit_om_meta_y(t, meta, sample, py)),
                              rgba_rt[rt], depth, false);
         } else {
            emit_vx_om_export(t, om_addr, rgba_rt[rt],
                              emit_om_depth_word(t, depth, face, rt, sample), false);
         }
      }
   }
   LLVMBuildBr(t->b, bb_done);
}

/* vx_tmc (custom-0, funct3=0): the warp's thread mask becomes `mask`. */
static void
emit_vx_tmc(struct vp_tr *t, LLVMValueRef mask)
{
   char s[40];
   int n = snprintf(s, sizeof s, ".insn r %u, 0, 0, x0, $0, x0", VP_RISCV_CUSTOM0);
   LLVMTypeRef args[1] = { t->i32 };
   LLVMTypeRef fnty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx), args, 1, false);
   LLVMValueRef ia = LLVMGetInlineAsm(fnty, s, (size_t)n, "r,~{memory}", 11,
                                      /*HasSideEffects*/ true, false,
                                      LLVMInlineAsmDialectATT, false);
   vp_convergent(t, LLVMBuildCall2(t->b, fnty, ia, &mask, 1, ""));
}

/* A fragment export made by the lanes where `cond` (i1) holds. An `if (cond)`
 * would diverge: a warp whose lanes disagree splits, and its second half runs
 * the branch and the join again, so a warp's instruction count would depend on
 * which quads the rasterizer packed into it -- a timing decision, which the RTL
 * and SimX make differently. Here the branch is warp-uniform (any lane holds
 * `cond`) and the thread mask selects the lanes, so every warp with such a lane
 * retires the same instructions. Positions the builder inside the masked block
 * and returns the mask emit_export_lanes_end restores.
 * VORTEXPIPE_DBG_DIVERGENT_EXPORT is a known-bad control that keeps the
 * divergent branch (returns NULL); model parity must fail under it. */
static LLVMValueRef
emit_export_lanes_begin(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef cond,
                        LLVMBasicBlockRef bb_skip)
{
   LLVMBasicBlockRef bb_do = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_lanes");
   if (getenv("VORTEXPIPE_DBG_DIVERGENT_EXPORT")) {
      LLVMBuildCondBr(t->b, cond, bb_do, bb_skip);
      LLVMPositionBuilderAtEnd(t->b, bb_do);
      return NULL;
   }
   LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
   LLVMValueRef lanes = emit_vx_uniform(t,
      emit_ballot(t, LLVMBuildZExt(t->b, cond, t->i32, "")));
   LLVMBuildCondBr(t->b,
      LLVMBuildICmp(t->b, LLVMIntNE, lanes, LLVMConstInt(t->i32, 0, false), "any_lane"),
      bb_do, bb_skip);
   LLVMPositionBuilderAtEnd(t->b, bb_do);
   emit_vx_tmc(t, lanes);
   return active;
}

/* Closes emit_export_lanes_begin's block at `bb_end`: restores the thread mask
 * and continues at `bb_skip`. */
static void
emit_export_lanes_end(struct vp_tr *t, LLVMValueRef active, LLVMBasicBlockRef bb_end,
                      LLVMBasicBlockRef bb_skip)
{
   LLVMPositionBuilderAtEnd(t->b, bb_end);
   if (active)
      emit_vx_tmc(t, active);
   LLVMBuildBr(t->b, bb_skip);
}

/* reinterpret a raw fixed-point i32 as float: (float)raw / 2^frac */
static LLVMValueRef
emit_fixed_to_float(struct vp_tr *t, LLVMValueRef raw, unsigned frac)
{
   LLVMValueRef f = LLVMBuildSIToFP(t->b, raw, t->f32, "");
   return LLVMBuildFMul(t->b, f,
      LLVMConstReal(t->f32, 1.0 / (double)(1u << frac)), "");
}

/* fixed24 product, (i64(a)*i64(b)) >> 24 truncated to i32 -- the exact
 * fixed_t<24> operator* of the native FS (vx_gfx_abi.h). */
static LLVMValueRef
emit_fx24_mul(struct vp_tr *t, LLVMValueRef a, LLVMValueRef b)
{
   LLVMValueRef p = LLVMBuildMul(t->b,
      LLVMBuildSExt(t->b, a, t->i64, ""),
      LLVMBuildSExt(t->b, b, t->i64, ""), "");
   return LLVMBuildTrunc(t->b,
      LLVMBuildAShr(t->b, p, LLVMConstInt(t->i64, 24, false), ""), t->i32, "");
}

/* interpolate one rast_attrib_t {x,y,z} plane in Q7.24 integer arithmetic,
 * bit-identical to the native FS: x*dxq + z + y*dyq with fixed24 products and
 * wrapping i32 sums. dxq/dyq are the Q7.24-quantized gradients; returns the
 * raw Q7.24 result bits. */
static LLVMValueRef
emit_interp(struct vp_tr *t, LLVMValueRef attr,
            LLVMValueRef dxq, LLVMValueRef dyq)
{
   LLVMValueRef ax = emit_load_i32(t, attr);
   LLVMValueRef ay = emit_load_i32(t, addk(t, attr, 4));
   LLVMValueRef az = emit_load_i32(t, addk(t, attr, 8));
   LLVMValueRef r  = LLVMBuildAdd(t->b, emit_fx24_mul(t, ax, dxq), az, "");
   return LLVMBuildAdd(t->b, emit_fx24_mul(t, ay, dyq), r, "");
}

/* float colour component -> 8-bit unorm: clamp to [0,1], scale by 255 and round
 * to nearest, the conversion Vulkan asks of a normalized attachment. NaN clamps
 * to 0 (the ordered compare selects the bound). */
static LLVMValueRef
emit_to_byte(struct vp_tr *t, LLVMValueRef f)
{
   LLVMValueRef zero = LLVMConstReal(t->f32, 0.0);
   LLVMValueRef one  = LLVMConstReal(t->f32, 1.0);
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, f, zero, ""),
                       f, zero, "");
   f = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, f, one, ""),
                       f, one, "");
   LLVMValueRef v = LLVMBuildFAdd(t->b,
      LLVMBuildFMul(t->b, f, LLVMConstReal(t->f32, 255.0), ""),
      LLVMConstReal(t->f32, 0.5), "");
   return LLVMBuildFPToUI(t->b, v, t->i32, "");
}

/* A linear channel's 8-bit sRGB code, exactly rounded: the number of the 255
 * code boundaries -- the linear values whose encode lands halfway between two
 * codes, computed in double here -- that lie at or below it. Eight steps of a
 * binary search over that table; quantizing to 8-bit linear first would lose
 * the dark end, where one linear code spans thirteen sRGB ones, and the encode
 * in float would need a powf per channel. NaN and negatives read 0. */
static LLVMValueRef
emit_linear_to_srgb8(struct vp_tr *t, LLVMValueRef c)
{
   LLVMTypeRef ty = LLVMArrayType(t->f32, 255);
   LLVMValueRef g = LLVMGetNamedGlobal(t->mod, "vp_srgb8_bounds");
   if (!g) {
      LLVMValueRef v[255];
      for (unsigned k = 0; k < 255; k++) {
         const double e = (k + 0.5) / 255.0;
         const double l = e <= 0.04045 ? e / 12.92 : pow((e + 0.055) / 1.055, 2.4);
         v[k] = LLVMConstReal(t->f32, (double)(float)l);
      }
      g = LLVMAddGlobal(t->mod, ty, "vp_srgb8_bounds");
      LLVMSetInitializer(g, LLVMConstArray2(t->f32, v, 255));
      LLVMSetGlobalConstant(g, true);
      LLVMSetLinkage(g, LLVMPrivateLinkage);
   }
   LLVMValueRef idx = LLVMConstInt(t->i32, 0, false);
   for (unsigned step = 128; step; step >>= 1) {
      LLVMValueRef cand = LLVMBuildAdd(t->b, idx, LLVMConstInt(t->i32, step, false), "");
      LLVMValueRef gi[2] = { LLVMConstInt(t->i32, 0, false),
                             LLVMBuildSub(t->b, cand, LLVMConstInt(t->i32, 1, false), "") };
      LLVMValueRef bound = LLVMBuildLoad2(t->b, t->f32,
         LLVMBuildGEP2(t->b, ty, g, gi, 2, ""), "srgb_bound");
      idx = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGE, c, bound, ""),
                            cand, idx, "srgb_code");
   }
   return idx;
}

/* One render target's four output floats at out_addr + off, packed into the
 * 8-bit pixel word in that target's channel order, its colour channels
 * sRGB-encoded when `srgb`. */
static LLVMValueRef
emit_pack_rgba8(struct vp_tr *t, LLVMValueRef out_addr, unsigned off, bool bgra,
                bool srgb)
{
   LLVMValueRef rgba = LLVMConstInt(t->i32, 0, false);
   for (unsigned c = 0; c < 4; c++) {
      const unsigned byte = (bgra && c < 3) ? (2u - c) : c;
      LLVMValueRef fc = LLVMBuildBitCast(t->b,
         emit_load_i32(t, addk(t, out_addr, off + c * 4)), t->f32, "");
      LLVMValueRef bc8 = LLVMBuildShl(t->b,
         (srgb && c < 3) ? emit_linear_to_srgb8(t, fc) : emit_to_byte(t, fc),
         LLVMConstInt(t->i32, byte * 8, false), "");
      rgba = LLVMBuildOr(t->b, rgba, bc8, "");
   }
   return rgba;
}

/* One integer render target's raw output lanes at out_addr + off, saturated to
 * its channels as the software merger does and packed into the word the
 * fixed-function merger stores as bytes: the texel itself for a 4-byte format,
 * or its bytes where R8 and RG8 keep red and green (bytes 2 and 1). */
static LLVMValueRef
emit_pack_int(struct vp_tr *t, LLVMValueRef out_addr, unsigned off, unsigned fmt)
{
   unsigned nch, bits;
   bool sint;
   switch (fmt) {
   case VX_OM_COLOR_FORMAT_R8UI:    nch = 1; bits = 8;  sint = false; break;
   case VX_OM_COLOR_FORMAT_R8I:     nch = 1; bits = 8;  sint = true;  break;
   case VX_OM_COLOR_FORMAT_RG8UI:   nch = 2; bits = 8;  sint = false; break;
   case VX_OM_COLOR_FORMAT_RG8I:    nch = 2; bits = 8;  sint = true;  break;
   case VX_OM_COLOR_FORMAT_RGBA8UI: nch = 4; bits = 8;  sint = false; break;
   case VX_OM_COLOR_FORMAT_RGBA8I:  nch = 4; bits = 8;  sint = true;  break;
   case VX_OM_COLOR_FORMAT_R16UI:   nch = 1; bits = 16; sint = false; break;
   case VX_OM_COLOR_FORMAT_R16I:    nch = 1; bits = 16; sint = true;  break;
   case VX_OM_COLOR_FORMAT_RG16UI:  nch = 2; bits = 16; sint = false; break;
   case VX_OM_COLOR_FORMAT_RG16I:   nch = 2; bits = 16; sint = true;  break;
   case VX_OM_COLOR_FORMAT_R32UI:   nch = 1; bits = 32; sint = false; break;
   case VX_OM_COLOR_FORMAT_R32I:    nch = 1; bits = 32; sint = true;  break;
   default:                         nch = 4; bits = 10; sint = false; break; /* RGB10A2UI */
   }
   LLVMValueRef texel = LLVMConstInt(t->i32, 0, false);
   unsigned shift = 0;
   for (unsigned c = 0; c < nch; c++) {
      const unsigned w = (fmt == VX_OM_COLOR_FORMAT_RGB10A2UI && c == 3) ? 2u : bits;
      LLVMValueRef v = emit_load_i32(t, addk(t, out_addr, off + c * 4));
      if (w < 32) {
         if (sint) {
            LLVMValueRef hi = LLVMConstInt(t->i32, (1u << (w - 1)) - 1u, false);
            LLVMValueRef lo = LLVMConstInt(t->i32, (uint64_t)(int64_t)-(1 << (w - 1)), true);
            v = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, v, hi, ""), hi, v, "");
            v = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, v, lo, ""), lo, v, "");
         } else {
            LLVMValueRef hi = LLVMConstInt(t->i32, (1u << w) - 1u, false);
            v = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntUGT, v, hi, ""), hi, v, "");
         }
         v = LLVMBuildAnd(t->b, v, LLVMConstInt(t->i32, (1u << w) - 1u, false), "");
      }
      if (shift)
         v = LLVMBuildShl(t->b, v, LLVMConstInt(t->i32, shift, false), "");
      texel = LLVMBuildOr(t->b, texel, v, "");
      shift += w;
   }
   const unsigned bytes = (nch * bits + 7) / 8;
   if (bytes >= 4)
      return texel;
   LLVMValueRef b0 = LLVMBuildShl(t->b,
      LLVMBuildAnd(t->b, texel, LLVMConstInt(t->i32, 0xff, false), ""),
      LLVMConstInt(t->i32, 16, false), "");
   if (bytes == 1)
      return b0;
   return LLVMBuildOr(t->b, b0,
      LLVMBuildAnd(t->b, texel, LLVMConstInt(t->i32, 0xff00, false), ""), "int_rg8");
}

/* read arg-block slot k (an i64 device address) widened/narrowed to iptr */
static LLVMValueRef
emit_arg_i32(struct vp_tr *t, LLVMValueRef arg, unsigned k)
{
   LLVMValueRef idx = LLVMConstInt(t->i32, k, false);
   LLVMValueRef gep = LLVMBuildGEP2(t->b, t->i64, arg, &idx, 1, "");
   LLVMValueRef v64 = LLVMBuildLoad2(t->b, t->i64, gep, "");
   if (t->iptr == t->i64)
      return v64;
   return LLVMBuildTrunc(t->b, v64,
                         t->i32, "");
}

/* read arg-block slot k as its two 32-bit halves */
static void
emit_arg_pair(struct vp_tr *t, LLVMValueRef arg, unsigned k,
              LLVMValueRef *lo, LLVMValueRef *hi)
{
   LLVMValueRef idx = LLVMConstInt(t->i32, k, false);
   LLVMValueRef v64 = LLVMBuildLoad2(t->b, t->i64,
      LLVMBuildGEP2(t->b, t->i64, arg, &idx, 1, ""), "");
   *lo = LLVMBuildTrunc(t->b, v64, t->i32, "");
   *hi = LLVMBuildTrunc(t->b,
      LLVMBuildLShr(t->b, v64, LLVMConstInt(t->i64, 32, false), ""), t->i32, "");
}

static void
emit_fs_draw_args(struct vp_tr *t, LLVMValueRef arg)
{
   emit_arg_pair(t, arg, GFX_FS_ARG_ZKILL, &t->fs_zkill_lo, &t->fs_zkill_hi);
   emit_arg_pair(t, arg, GFX_FS_ARG_ZCLAMP, &t->fs_zclamp_lo, &t->fs_zclamp_hi);
   t->fs_clip    = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_CLIP));
   t->fs_provoke = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_PROVOKE));
   t->fs_rast    = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_RAST));
   t->fs_smask   = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_SMASK));
   t->fs_query   = emit_arg_i32(t, arg, GFX_FS_ARG_QUERY);
   t->fs_ztab    = emit_arg_i32(t, arg, GFX_FS_ARG_ZTABLE);
   if (t->fs_early_tests)
      t->fs_early_ds = LLVMBuildIntToPtr(t->b, emit_arg_i32(t, arg, GFX_FS_ARG_EARLY_DS),
                                         t->ptr, "early_ds");
   if (t->fs_zfmt == VP_FS_Z_FLOAT32) {
      LLVMValueRef lo, hi;
      emit_arg_pair(t, arg, GFX_FS_ARG_ZCLAMPF, &lo, &hi);
      t->fs_zclampf_lo = LLVMBuildBitCast(t->b, lo, t->f32, "zclampf_lo");
      t->fs_zclampf_hi = LLVMBuildBitCast(t->b, hi, t->f32, "zclampf_hi");
   }
}

static LLVMValueRef emit_load_f32(struct vp_tr *t, LLVMValueRef addr);

/* The float depth plane at pixel (px, py). */
static LLVMValueRef
emit_depth_float_plane(struct vp_tr *t, LLVMValueRef prim, LLVMValueRef px, LLVMValueRef py,
                       LLVMValueRef ox, LLVMValueRef oy)
{
   LLVMValueRef dx = LLVMBuildFSub(t->b,
      LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, px, t->f32, ""), ox, ""),
      emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_ZORIGIN)), "");
   LLVMValueRef dy = LLVMBuildFSub(t->b,
      LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, py, t->f32, ""), oy, ""),
      emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_ZORIGIN + 4)), "");
   return LLVMBuildFAdd(t->b,
      LLVMBuildFAdd(t->b,
         LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_ZFLOAT)), dx, ""),
         LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_ZFLOAT + 4)), dy, ""), ""),
      emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_ZFLOAT + 8)), "zplanef");
}

/* A D32F fragment depth: clamped into the depth clamp (a range of +-inf when it
 * is off), NaN taken as 0, as the ordered key the merger compares unsigned:
 * the bits with the sign set flipped, else with the sign bit set, -0 first
 * folded onto +0. */
static LLVMValueRef
emit_depth_float_key(struct vp_tr *t, LLVMValueRef zf)
{
   LLVMValueRef zero = LLVMConstReal(t->f32, 0.0);
   zf = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, zf, t->fs_zclampf_lo, ""),
                        t->fs_zclampf_lo, zf, "");
   zf = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, zf, t->fs_zclampf_hi, ""),
                        t->fs_zclampf_hi, zf, "");
   /* Ordered: false for NaN and for either zero, which both become +0. */
   zf = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealONE, zf, zero, ""), zf, zero, "");
   LLVMValueRef bits = LLVMBuildBitCast(t->b, zf, t->i32, "");
   LLVMValueRef neg = LLVMBuildICmp(t->b, LLVMIntSLT, bits, LLVMConstInt(t->i32, 0, false), "");
   return LLVMBuildXor(t->b, bits,
      LLVMBuildSelect(t->b, neg, LLVMConstInt(t->i32, 0xffffffffu, false),
                      LLVMConstInt(t->i32, 0x80000000u, false), ""), "zkey");
}

static LLVMValueRef
emit_load_f32(struct vp_tr *t, LLVMValueRef addr)
{
   return LLVMBuildBitCast(t->b, emit_load_i32(t, addr), t->f32, "");
}

/* Where an input is interpolated: the pixel centre, its centroid, or the
 * sample being shaded. */
enum vp_interp_at { VP_AT_CENTRE, VP_AT_CENTROID, VP_AT_SAMPLE, VP_AT_COUNT };

static enum vp_interp_at
vp_input_interp_at(const struct vp_tr *t, const nir_variable *var)
{
   if (t->fs_samples <= 1)
      return VP_AT_CENTRE;
   if (t->fs_sample_id || var->data.sample)
      return VP_AT_SAMPLE;
   return var->data.centroid ? VP_AT_CENTROID : VP_AT_CENTRE;
}

/* The offset from the pixel centre, in pixels, of standard sample `id` (a run-
 * time value). */
static void
emit_sample_offset(struct vp_tr *t, LLVMValueRef id, LLVMValueRef *dx, LLVMValueRef *dy)
{
   static const int dx16[4] = GFX_MSAA4_SAMPLE_DX16;
   static const int dy16[4] = GFX_MSAA4_SAMPLE_DY16;
   *dx = LLVMConstReal(t->f32, dx16[0] / 16.0);
   *dy = LLVMConstReal(t->f32, dy16[0] / 16.0);
   for (unsigned k = 1; k < 4; k++) {
      LLVMValueRef is_k = LLVMBuildICmp(t->b, LLVMIntEQ, id, LLVMConstInt(t->i32, k, false), "");
      *dx = LLVMBuildSelect(t->b, is_k, LLVMConstReal(t->f32, dx16[k] / 16.0), *dx, "");
      *dy = LLVMBuildSelect(t->b, is_k, LLVMConstReal(t->f32, dy16[k] / 16.0), *dy, "");
   }
}

/* Fill the fragment shader's input record for this lane's pixel, interpolating
 * each input straight out of the three source VS records (rast_vary_t). The
 * source triangle's 2DH edge planes evaluated at the input's position give its
 * perspective-correct barycentrics beta_i = F_i / sum(F); a smooth input is
 * sum(beta_i*a_i). noperspective weights are screen-linear,
 * lambda_i = beta_i*w_i / sum(beta_j*w_j), and a flat input is the provoking
 * record's word (GFX_FS_ARG_PROVOKE), copied without arithmetic because its bits
 * need not be a number. Under multisampling an input is evaluated at the pixel
 * centre, at its centroid (the centre when every sample is covered, else the
 * first covered sample), or at the sample a sample-rate invocation shades;
 * `smask` is the pixel's sample coverage, NULL at one sample. */
static void
emit_fs_fill_varyings(struct vp_tr *t, LLVMValueRef prim, LLVMValueRef vary,
                      LLVMValueRef in_addr, LLVMValueRef px, LLVMValueRef py,
                      LLVMValueRef smask)
{
   bool any_input = false, any_noperspective = false;
   bool at_used[VP_AT_COUNT] = { false };
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      if (!var || var->data.mode != nir_var_shader_in || t->vars[i].src_off < 0)
         continue;
      any_input = true;
      any_noperspective |= var->data.interpolation == INTERP_MODE_NOPERSPECTIVE;
      if (var->data.interpolation != INTERP_MODE_FLAT)
         at_used[vp_input_interp_at(t, var)] = true;
   }
   const bool need_w = any_noperspective || t->fs_pos_off >= 0;
   /* gl_FragCoord's w comes from where the invocation shades. */
   const enum vp_interp_at pos_at = t->fs_sample_id ? VP_AT_SAMPLE : VP_AT_CENTRE;
   if (t->fs_pos_off >= 0)
      at_used[pos_at] = true;

   LLVMValueRef beta_at[VP_AT_COUNT][3] = { { NULL } }, lambda_at[VP_AT_COUNT][3] = { { NULL } };
   LLVMValueRef wsum_at[VP_AT_COUNT] = { NULL };
   LLVMValueRef rec[3] = { NULL, NULL, NULL };
   if (any_input || need_w) {
      for (unsigned k = 0; k < 3; k++) {
         LLVMValueRef idx = emit_load_i32(t,
            addk(t, vary, (unsigned)offsetof(rast_vary_t, vrec) + 4u * k));
         rec[k] = LLVMBuildAdd(t->b, t->fs_vsrec_base,
            vp_to_iptr(t, LLVMBuildMul(t->b, idx, t->fs_vstride, "")), "vrec");
      }
      for (unsigned at = 0; at < VP_AT_COUNT; at++) {
         if (!at_used[at])
            continue;
         LLVMValueRef ox = LLVMConstReal(t->f32, 0.0), oy = LLVMConstReal(t->f32, 0.0);
         if (at == VP_AT_SAMPLE) {
            emit_sample_offset(t, t->fs_sample_id ? t->fs_sample_id
                                                  : LLVMConstInt(t->i32, 0, false), &ox, &oy);
         } else if (at == VP_AT_CENTROID && smask) {
            LLVMValueRef first = vp_int_cast(t, emit_int_intrin(t, "cttz", smask), t->i32);
            LLVMValueRef sx, sy;
            emit_sample_offset(t, first, &sx, &sy);
            LLVMValueRef full = LLVMBuildICmp(t->b, LLVMIntEQ, smask,
               LLVMConstInt(t->i32, (1u << t->fs_samples) - 1u, false), "full");
            ox = LLVMBuildSelect(t->b, full, ox, sx, "");
            oy = LLVMBuildSelect(t->b, full, oy, sy, "");
         }
         LLVMValueRef xf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, px, t->f32, ""), ox, "vx");
         LLVMValueRef yf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, py, t->f32, ""), oy, "vy");
         emit_fs_bary_at(t, vary, rec, xf, yf, beta_at[at], need_w ? lambda_at[at] : NULL,
                         &wsum_at[at]);
      }
   }
   if (t->fs_interp_off >= 0 && rec[0]) {
      LLVMValueRef r = addk(t, in_addr, (unsigned)t->fs_interp_off);
      emit_store_i32(t, addk(t, r, VP_INTERP_REC_PX), px);
      emit_store_i32(t, addk(t, r, VP_INTERP_REC_PY), py);
      emit_store_i32(t, addk(t, r, VP_INTERP_REC_SMASK),
                     smask ? smask
                           : LLVMConstInt(t->i32, (1u << t->fs_samples) - 1u, false));
      LLVMBuildStore(t->b, vary, LLVMBuildIntToPtr(t->b, addk(t, r, VP_INTERP_REC_VARY), t->ptr, ""));
      for (unsigned k = 0; k < 3; k++)
         LLVMBuildStore(t->b, rec[k],
            LLVMBuildIntToPtr(t->b, addk(t, r, VP_INTERP_REC_VREC + 8u * k), t->ptr, ""));
   }
   LLVMValueRef wsum = wsum_at[pos_at];

   LLVMValueRef rec_pv = rec[0];
   if (rec[0]) {
      rec_pv = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntEQ, t->fs_provoke, LLVMConstInt(t->i32, 2, false), ""),
         rec[2], rec[0], "vrec_pv");
   }
   /* A mesh primitive's own record, which its per-primitive inputs and its
    * gl_PrimitiveID are read from, flat. */
   bool any_perprim = false;
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      any_perprim |= var && var->data.mode == nir_var_shader_in && var->data.per_primitive &&
                     t->vars[i].src_off >= 0;
   }
   LLVMValueRef prec = NULL;
   if (any_perprim || t->fs_primid_off >= 0) {
      LLVMValueRef pid = emit_load_i32(t, addk(t, vary, (unsigned)offsetof(rast_vary_t, prim_id)));
      prec = LLVMBuildAdd(t->b, t->fs_primrec_base,
         vp_to_iptr(t, LLVMBuildMul(t->b, pid, t->fs_primrec_stride, "")), "primrec");
   }
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      if (!var || var->data.mode != nir_var_shader_in || t->vars[i].src_off < 0)
         continue;
      /* The input record mirrors the vertex record's layout, so each vector
       * keeps its offset from the variable's start on both sides. */
      unsigned leaf_off[VP_VS_MAX_SLOTS], leaf_words[VP_VS_MAX_SLOTS], nleaf = 0;
      if (t->vars[i].clip_elem >= 0) {
         leaf_off[0] = 0;
         leaf_words[0] = glsl_bytes(var->type) / 4u;
         nleaf = 1;
      } else if (!vp_io_leaves(var->type, 0, leaf_off, leaf_words, &nleaf, VP_VS_MAX_SLOTS)) {
         VP_FAIL(t);
         return;
      }
      LLVMValueRef dst = addk(t, in_addr, (unsigned)t->vars[i].out_off);
      unsigned src = (unsigned)t->vars[i].src_off;
      LLVMValueRef base[3] = { rec[0], rec[1], rec[2] }, base_pv = rec_pv;
      if (var->data.per_primitive) {
         for (unsigned l = 0; l < nleaf; l++) {
            for (unsigned w = 0; w < leaf_words[l]; w++) {
               const unsigned c = leaf_off[l] + 4u * w;
               emit_store_i32(t, addk(t, dst, c), emit_load_i32(t, addk(t, prec, src + c)));
            }
         }
         continue;
      }
      if (t->vars[i].clip_elem >= 0) {
         LLVMValueRef clip_off = vp_to_iptr(t, LLVMBuildAnd(t->b, t->fs_clip,
            LLVMConstInt(t->i32, 0xffff, false), ""));
         for (unsigned k = 0; k < 3; k++)
            base[k] = LLVMBuildAdd(t->b, rec[k], clip_off, "");
         base_pv = LLVMBuildAdd(t->b, rec_pv, clip_off, "");
         src = 4u * (unsigned)t->vars[i].clip_elem;
      }
      for (unsigned l = 0; l < nleaf; l++) {
         for (unsigned w = 0; w < leaf_words[l]; w++) {
            const unsigned c = leaf_off[l] + 4u * w;
            if (var->data.interpolation == INTERP_MODE_FLAT) {
               emit_store_i32(t, addk(t, dst, c),
                              emit_load_i32(t, addk(t, base_pv, src + c)));
               continue;
            }
            const enum vp_interp_at at = vp_input_interp_at(t, var);
            LLVMValueRef *wt = var->data.interpolation == INTERP_MODE_NOPERSPECTIVE
                             ? lambda_at[at] : beta_at[at];
            LLVMValueRef a[3];
            for (unsigned k = 0; k < 3; k++)
               a[k] = emit_load_f32(t, addk(t, base[k], src + c));
            emit_store_i32(t, addk(t, dst, c),
                           LLVMBuildBitCast(t->b, emit_bary_combine(t, wt, a), t->i32, ""));
         }
      }
   }

   /* gl_FragCoord. x,y are the pixel CENTRE, which is the sample position the
    * whole pipeline shades at. z is the same fixed-function depth plane the
    * merger and the early-Z read, so a shader comparing gl_FragCoord.z against
    * what it wrote sees one value, not two. w is 1/w_clip, w_clip being
    * interpolated like any perspective-correct attribute. */
   /* gl_PointCoord: the pixel centre's position inside the point's square,
    * from its upper-left corner in window coordinates. */
   if (t->fs_pntc_off >= 0) {
      LLVMValueRef slot = addk(t, in_addr, (unsigned)t->fs_pntc_off);
      LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
      LLVMValueRef cx = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_POINT));
      LLVMValueRef cy = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_POINT + 4));
      LLVMValueRef size = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_POINT + 8));
      LLVMValueRef rsize = LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 1.0), size, "");
      LLVMValueRef pc[2] = { px, py };
      LLVMValueRef ctr[2] = { cx, cy };
      for (unsigned c = 0; c < 2; c++) {
         LLVMValueRef p = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, pc[c], t->f32, ""), half, "");
         LLVMValueRef v = LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b,
            LLVMBuildFSub(t->b, p, ctr[c], ""), rsize, ""), half, "pntc");
         emit_store_i32(t, addk(t, slot, 4u * c), LLVMBuildBitCast(t->b, v, t->i32, ""));
      }
   }

   /* gl_ViewportIndex and gl_Layer: the primitive's, as setup resolved them. */
   if (t->fs_vpi_off >= 0 || t->fs_layer_off >= 0) {
      LLVMValueRef vl = emit_load_i32(t, addk(t, vary, (unsigned)offsetof(rast_vary_t, vp_layer)));
      if (t->fs_vpi_off >= 0)
         emit_store_i32(t, addk(t, in_addr, (unsigned)t->fs_vpi_off),
                        LLVMBuildAnd(t->b, vl, LLVMConstInt(t->i32, 0xffff, false), "vpindex"));
      if (t->fs_layer_off >= 0)
         emit_store_i32(t, addk(t, in_addr, (unsigned)t->fs_layer_off),
                        LLVMBuildLShr(t->b, vl, LLVMConstInt(t->i32, 16, false), "layer"));
   }

   /* gl_PrimitiveID: the primitive's, as setup numbered it or the geometry
    * stage wrote it, or the first word of a mesh primitive's record. */
   if (t->fs_primid_off >= 0) {
      LLVMValueRef mesh = LLVMBuildICmp(t->b, LLVMIntNE, t->fs_primrec_base,
                                        LLVMConstNull(LLVMTypeOf(t->fs_primrec_base)), "");
      emit_store_i32(t, addk(t, in_addr, (unsigned)t->fs_primid_off),
                     emit_load_i32(t, LLVMBuildSelect(t->b, mesh, prec,
                        addk(t, vary, (unsigned)offsetof(rast_vary_t, prim_id)), "primidaddr")));
   }

   if (t->fs_pos_off >= 0) {
      LLVMValueRef slot = addk(t, in_addr, (unsigned)t->fs_pos_off);
      LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
      LLVMValueRef xf = LLVMBuildFAdd(t->b,
         LLVMBuildSIToFP(t->b, px, t->f32, ""), half, "fcx");
      LLVMValueRef yf = LLVMBuildFAdd(t->b,
         LLVMBuildSIToFP(t->b, py, t->f32, ""), half, "fcy");
      /* A sample-rate invocation's gl_FragCoord is at its sample. */
      if (t->fs_sample_id) {
         LLVMValueRef ox, oy;
         emit_sample_offset(t, t->fs_sample_id, &ox, &oy);
         xf = LLVMBuildFAdd(t->b, xf, ox, "fcxs");
         yf = LLVMBuildFAdd(t->b, yf, oy, "fcys");
      }

      LLVMValueRef zpx = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z));
      LLVMValueRef zpy = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z + 4));
      LLVMValueRef zpz = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z + 8));
      LLVMValueRef zacc = LLVMBuildAdd(t->b,
         LLVMBuildAdd(t->b,
            LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpx, t->i64, ""),
                               LLVMBuildSExt(t->b, px, t->i64, ""), ""),
            LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpy, t->i64, ""),
                               LLVMBuildSExt(t->b, py, t->i64, ""), ""), ""),
         LLVMBuildSExt(t->b, zpz, t->i64, ""), "");
      /* A sample-rate invocation's depth is the plane at its sample. */
      LLVMValueRef zox = LLVMConstReal(t->f32, 0.0), zoy = LLVMConstReal(t->f32, 0.0);
      if (t->fs_sample_id) {
         static const int dx16[4] = GFX_MSAA4_SAMPLE_DX16;
         static const int dy16[4] = GFX_MSAA4_SAMPLE_DY16;
         LLVMValueRef sx = LLVMConstInt(t->i64, (uint64_t)(int64_t)dx16[0], true);
         LLVMValueRef sy = LLVMConstInt(t->i64, (uint64_t)(int64_t)dy16[0], true);
         for (unsigned k = 1; k < 4; k++) {
            LLVMValueRef is_k = LLVMBuildICmp(t->b, LLVMIntEQ, t->fs_sample_id,
                                              LLVMConstInt(t->i32, k, false), "");
            sx = LLVMBuildSelect(t->b, is_k, LLVMConstInt(t->i64, (uint64_t)(int64_t)dx16[k], true), sx, "");
            sy = LLVMBuildSelect(t->b, is_k, LLVMConstInt(t->i64, (uint64_t)(int64_t)dy16[k], true), sy, "");
         }
         zacc = LLVMBuildAdd(t->b, zacc, LLVMBuildAShr(t->b,
            LLVMBuildAdd(t->b,
               LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpx, t->i64, ""), sx, ""),
               LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpy, t->i64, ""), sy, ""), ""),
            LLVMConstInt(t->i64, 4, false), ""), "fczs");
         emit_sample_offset(t, t->fs_sample_id, &zox, &zoy);
      }
      LLVMValueRef z32 = LLVMBuildTrunc(t->b, zacc, t->i32, "");
      LLVMValueRef zmask = LLVMConstInt(t->i32, 0xffffff, false);
      LLVMValueRef zsat = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, z32, LLVMConstInt(t->i32, 0, false), ""),
         LLVMConstInt(t->i32, 0, false),
         LLVMBuildSelect(t->b,
            LLVMBuildICmp(t->b, LLVMIntSGT, z32, zmask, ""), zmask, z32, ""), "");
      LLVMValueRef zf = LLVMBuildFDiv(t->b,
         LLVMBuildUIToFP(t->b, zsat, t->f32, ""),
         LLVMConstReal(t->f32, (double)0xffffff), "fcz");
      /* A float target keeps the depth the float plane gives, in or out of
       * [0, 1]. */
      if (t->fs_zfmt == VP_FS_Z_FLOAT32)
         zf = emit_depth_float_plane(t, prim, px, py, zox, zoy);

      LLVMValueRef wnz = LLVMBuildFCmp(t->b, LLVMRealONE, wsum,
                                       LLVMConstReal(t->f32, 0.0), "");
      LLVMValueRef wf = LLVMBuildSelect(t->b, wnz,
         LLVMBuildFDiv(t->b, LLVMConstReal(t->f32, 1.0), wsum, ""),
         LLVMConstReal(t->f32, 0.0), "fcw");

      emit_store_i32(t, addk(t, slot, 0),
                     LLVMBuildBitCast(t->b, xf, t->i32, ""));
      emit_store_i32(t, addk(t, slot, 4),
                     LLVMBuildBitCast(t->b, yf, t->i32, ""));
      emit_store_i32(t, addk(t, slot, 8),
                     LLVMBuildBitCast(t->b, zf, t->i32, ""));
      emit_store_i32(t, addk(t, slot, 12),
                     LLVMBuildBitCast(t->b, wf, t->i32, ""));
   }

   /* gl_FrontFacing. EdgeEquation flips a backward-wound triangle's edges so the
    * interior is positive either way, which erases the winding; setup records it
    * beforehand, and this is the only place it can still be read. */
   emit_store_i32(t, addk(t, in_addr, t->fs_sysval_off),
      LLVMBuildZExt(t->b,
         LLVMBuildICmp(t->b, LLVMIntEQ,
            emit_load_i32(t, addk(t, prim, VP_RAST_PRIM_FACING)),
            LLVMConstInt(t->i32, 0, false), ""),
         t->i32, "frontfacing"));
   emit_store_i32(t, addk(t, in_addr, t->fs_sysval_off + 4u),
                  t->view_index ? t->view_index : LLVMConstInt(t->i32, 0, false));
   emit_store_i32(t, addk(t, in_addr, t->fs_sysval_off + 12u),
                  t->fs_sample_id ? t->fs_sample_id : LLVMConstInt(t->i32, 0, false));
}

/* A 16-bit depth as the 24-bit word the D16 plane holds: the high byte
 * replicated below, the order-preserving map the upload applies. */
static LLVMValueRef
emit_depth_widen16(struct vp_tr *t, LLVMValueRef q)
{
   return LLVMBuildOr(t->b, LLVMBuildShl(t->b, q, LLVMConstInt(t->i32, 8, false), ""),
                      LLVMBuildLShr(t->b, q, LLVMConstInt(t->i32, 8, false), ""), "depth16");
}

/* Unpack the OM aperture geometry from the FS arg block (GFX_FS_ARG_APERTURE):
 * bits [7:0]=xbits, [15:8]=ybits, [23:16]=record_shift. A pair's address needs
 * no ybits: nothing sits above y. Only the FF OM path uses
 * it; the SW OM path merges through gfx_om_fragment_sw and never forms an
 * aperture address. */
static void
emit_om_aperture_load(struct vp_tr *t, LLVMValueRef arg)
{
   if (t->sw_om) {
      t->om_ap_xbits = t->om_ap_shift = t->om_ap_ybits = NULL;
      return;
   }
   /* The aperture word is a packed 32-bit geometry field, not a pointer, so
    * force it to i32: emit_arg_i32 returns pointer-width (i64 at XLEN=64) and the
    * unpack below is all i32 arithmetic. Without this the ap_xbits/ybits/shift
    * ands and the shl shift-amounts mix i64 with i32 and the FS module fails LLVM
    * verification, silently dropping the fragment stage onto llvmpipe. */
   LLVMValueRef w = emit_arg_i32(t, arg, GFX_FS_ARG_APERTURE);
   if (LLVMTypeOf(w) != t->i32)
      w = LLVMBuildTrunc(t->b, w, t->i32, "ap_word");
   LLVMValueRef m8 = LLVMConstInt(t->i32, 0xffu, false);
   t->om_ap_xbits = LLVMBuildAnd(t->b, w, m8, "ap_xbits");
   t->om_ap_ybits = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, w, LLVMConstInt(t->i32, 8, false), ""), m8, "ap_ybits");
   t->om_ap_shift = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, w, LLVMConstInt(t->i32, 16, false), ""), m8, "ap_shift");
}

/* This primitive's rast_vary_t, indexed by the same id as its primitive record. */
static LLVMValueRef
emit_vary_rec(struct vp_tr *t, LLVMValueRef pid)
{
   return LLVMBuildAdd(t->b, t->fs_vary_base,
      vp_to_iptr(t, LLVMBuildMul(t->b, pid,
         LLVMConstInt(t->i32, sizeof(rast_vary_t), false), "")), "vary");
}

/* 1 when the line stipple pattern (GFX_FS_ARG_RAST) keeps the pixel: the bit
 * picked by its counter (the primitive's SETUP_PRIM_STIPPLE_PLANE at the pixel
 * centre) divided by the repeat factor. A draw without stipple (factor 0) takes
 * the uniform branch around the work. */
static LLVMValueRef
emit_stipple_live(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef prim,
                  LLVMValueRef px, LLVMValueRef py)
{
   LLVMBasicBlockRef bb_pre  = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_on   = LLVMAppendBasicBlockInContext(t->ctx, fn, "stipple");
   LLVMBasicBlockRef bb_join = LLVMAppendBasicBlockInContext(t->ctx, fn, "stipple_join");
   LLVMValueRef factor_bits = LLVMBuildAnd(t->b, t->fs_rast,
      LLVMConstInt(t->i32, GFX_FS_RAST_FACTOR_MASK, false), "");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, factor_bits,
                                       LLVMConstInt(t->i32, 0, false), ""),
                   bb_on, bb_join);

   LLVMPositionBuilderAtEnd(t->b, bb_on);
   LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
   LLVMValueRef xf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, px, t->f32, ""), half, "");
   LLVMValueRef yf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, py, t->f32, ""), half, "");
   LLVMValueRef c = LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b,
      LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_STIPPLE)), xf, ""),
      LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_STIPPLE + 4)), yf, ""), ""),
      emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_STIPPLE + 8)), "stipple_c");
   /* The count is never negative; a centre a hair before the start counts 0. */
   c = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, c, LLVMConstReal(t->f32, 0.0), ""),
                       LLVMConstReal(t->f32, 0.0), c, "");
   LLVMValueRef count = LLVMBuildFPToUI(t->b, c, t->i32, "");
   LLVMValueRef factor = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, t->fs_rast, LLVMConstInt(t->i32, 16, false), ""),
      LLVMConstInt(t->i32, 0x1ff, false), "");
   LLVMValueRef bit = LLVMBuildAnd(t->b, LLVMBuildUDiv(t->b, count, factor, ""),
                                   LLVMConstInt(t->i32, 15, false), "");
   LLVMValueRef on = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, t->fs_rast, bit, ""), LLVMConstInt(t->i32, 1, false), "");
   LLVMBuildBr(t->b, bb_join);
   LLVMBasicBlockRef bb_on_end = LLVMGetInsertBlock(t->b);

   LLVMPositionBuilderAtEnd(t->b, bb_join);
   LLVMValueRef phi = LLVMBuildPhi(t->b, t->i32, "stipple_live");
   LLVMValueRef vals[2] = { LLVMConstInt(t->i32, 1, false), on };
   LLVMBasicBlockRef bbs[2] = { bb_pre, bb_on_end };
   LLVMAddIncoming(phi, vals, bbs, 2);
   return phi;
}

static LLVMValueRef
emit_fsat(struct vp_tr *t, LLVMValueRef v)
{
   LLVMValueRef zero = LLVMConstReal(t->f32, 0.0), one = LLVMConstReal(t->f32, 1.0);
   v = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, v, zero, ""), v, zero, "");
   return LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, v, one, ""), v, one, "");
}

static LLVMValueRef
emit_fabs(struct vp_tr *t, LLVMValueRef v)
{
   return LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, v, LLVMConstReal(t->f32, 0.0), ""),
                          LLVMBuildFNeg(t->b, v, ""), v, "");
}

/* A smooth line (GFX_FS_RAST_SMOOTH) scales the alpha of each of the `num_color`
 * colour outputs at out_addr by the pixel's coverage (SETUP_PRIM_SMOOTH_*),
 * the falloff gallium's antialiased-line stage applies. Other draws take the
 * uniform branch around it. */
static void
emit_smooth_line_alpha(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef prim,
                       LLVMValueRef px, LLVMValueRef py, LLVMValueRef out_addr,
                       unsigned num_color)
{
   LLVMBasicBlockRef bb_on   = LLVMAppendBasicBlockInContext(t->ctx, fn, "smooth");
   LLVMBasicBlockRef bb_join = LLVMAppendBasicBlockInContext(t->ctx, fn, "smooth_join");
   LLVMValueRef smooth = LLVMBuildAnd(t->b, t->fs_rast,
      LLVMConstInt(t->i32, GFX_FS_RAST_SMOOTH, false), "");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, smooth,
                                       LLVMConstInt(t->i32, 0, false), ""),
                   bb_on, bb_join);

   LLVMPositionBuilderAtEnd(t->b, bb_on);
   LLVMValueRef half = LLVMConstReal(t->f32, 0.5);
   LLVMValueRef xf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, px, t->f32, ""), half, "");
   LLVMValueRef yf = LLVMBuildFAdd(t->b, LLVMBuildSIToFP(t->b, py, t->f32, ""), half, "");
   LLVMValueRef plane[2];
   for (unsigned i = 0; i < 2; i++) {
      const unsigned o = i ? VP_RAST_ATTR_ALONG : VP_RAST_ATTR_ACROSS;
      plane[i] = LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b,
         LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, o)), xf, ""),
         LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, prim, o + 4)), yf, ""), ""),
         emit_load_f32(t, addk(t, prim, o + 8)), "");
   }
   LLVMValueRef hw  = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_SMOOTH));
   LLVMValueRef hl  = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_SMOOTH + 4));
   LLVMValueRef len = emit_load_f32(t, addk(t, prim, VP_RAST_ATTR_SMOOTH + 8));
   LLVMValueRef across = emit_fsat(t, LLVMBuildFSub(t->b, hw, emit_fabs(t, plane[0]), ""));
   LLVMValueRef along  = emit_fsat(t, LLVMBuildFSub(t->b, hl, emit_fabs(t, plane[1]), ""));
   along = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, along, len, ""), along, len, "");
   LLVMValueRef cov = LLVMBuildFMul(t->b, across, along, "smooth_cov");
   for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++) {
      LLVMValueRef a_addr = addk(t, out_addr, rt * 16 + 12);
      LLVMValueRef a = LLVMBuildBitCast(t->b, emit_load_i32(t, a_addr), t->f32, "");
      emit_store_i32(t, a_addr, LLVMBuildBitCast(t->b, LLVMBuildFMul(t->b, a, cov, ""), t->i32, ""));
   }
   LLVMBuildBr(t->b, bb_join);
   LLVMPositionBuilderAtEnd(t->b, bb_join);
}

/* 1 when every user clip distance interpolated at the pixel is non-negative
 * (GFX_FS_ARG_CLIP), else 0. The distances are perspective-correct varyings of
 * the source triangle, evaluated with the same barycentrics as the inputs; a
 * draw without them takes the uniform branch around the work. */
static LLVMValueRef
emit_clip_distance_live(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef vary,
                        LLVMValueRef px, LLVMValueRef py)
{
   LLVMValueRef count = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, t->fs_clip, LLVMConstInt(t->i32, 16, false), ""),
      LLVMConstInt(t->i32, 0xff, false), "nclip");
   LLVMValueRef off = LLVMBuildAnd(t->b, t->fs_clip, LLVMConstInt(t->i32, 0xffff, false), "");
   LLVMBasicBlockRef bb_pre  = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_clip = LLVMAppendBasicBlockInContext(t->ctx, fn, "clip");
   LLVMBasicBlockRef bb_join = LLVMAppendBasicBlockInContext(t->ctx, fn, "clip_join");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, count,
                                       LLVMConstInt(t->i32, 0, false), ""),
                   bb_clip, bb_join);

   LLVMPositionBuilderAtEnd(t->b, bb_clip);
   LLVMValueRef xf = LLVMBuildSIToFP(t->b, px, t->f32, "");
   LLVMValueRef yf = LLVMBuildSIToFP(t->b, py, t->f32, "");
   LLVMValueRef f[3], rec[3];

   for (unsigned k = 0; k < 3; k++) {
      const unsigned o = (unsigned)offsetof(rast_vary_t, bary) + k * 12u;
      f[k] = LLVMBuildFAdd(t->b,
         LLVMBuildFAdd(t->b,
            LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, vary, o)), xf, ""),
            LLVMBuildFMul(t->b, emit_load_f32(t, addk(t, vary, o + 4)), yf, ""), ""),
         emit_load_f32(t, addk(t, vary, o + 8)), "");
      LLVMValueRef idx = emit_load_i32(t,
         addk(t, vary, (unsigned)offsetof(rast_vary_t, vrec) + 4u * k));
      rec[k] = LLVMBuildAdd(t->b, LLVMBuildAdd(t->b, t->fs_vsrec_base,
         vp_to_iptr(t, LLVMBuildMul(t->b, idx, t->fs_vstride, "")), ""),
         vp_to_iptr(t, off), "");
   }
   /* The barycentrics' common denominator is positive or negative for the whole
    * primitive, so the distance's sign is that of sum(F_k*d_k) times its sign. */
   LLVMValueRef fsum = LLVMBuildFAdd(t->b, LLVMBuildFAdd(t->b, f[0], f[1], ""), f[2], "");
   LLVMValueRef neg = LLVMBuildFCmp(t->b, LLVMRealOLT, fsum, LLVMConstReal(t->f32, 0.0), "");
   LLVMValueRef live = LLVMConstInt(LLVMInt1TypeInContext(t->ctx), 1, false);
   LLVMValueRef last = LLVMBuildSub(t->b, count, LLVMConstInt(t->i32, 1, false), "");
   for (unsigned i = 0; i < 8; i++) {
      /* Elements past the count re-read the last one, which stays in the record. */
      LLVMValueRef ci = LLVMConstInt(t->i32, i, false);
      LLVMValueRef ei = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntULT, ci, count, ""), ci, last, "");
      LLVMValueRef eoff = vp_to_iptr(t, LLVMBuildShl(t->b, ei, LLVMConstInt(t->i32, 2, false), ""));
      LLVMValueRef d = NULL;
      for (unsigned k = 0; k < 3; k++) {
         LLVMValueRef term = LLVMBuildFMul(t->b, f[k],
            emit_load_f32(t, LLVMBuildAdd(t->b, rec[k], eoff, "")), "");
         d = d ? LLVMBuildFAdd(t->b, d, term, "") : term;
      }
      d = LLVMBuildSelect(t->b, neg, LLVMBuildFNeg(t->b, d, ""), d, "");
      LLVMValueRef ok = LLVMBuildOr(t->b,
         LLVMBuildICmp(t->b, LLVMIntUGE, LLVMConstInt(t->i32, i, false), count, ""),
         LLVMBuildFCmp(t->b, LLVMRealOGE, d, LLVMConstReal(t->f32, 0.0), ""), "");
      live = LLVMBuildAnd(t->b, live, ok, "");
   }
   LLVMValueRef live_i = LLVMBuildZExt(t->b, live, t->i32, "");
   LLVMBuildBr(t->b, bb_join);
   LLVMBasicBlockRef bb_clip_end = LLVMGetInsertBlock(t->b);

   LLVMPositionBuilderAtEnd(t->b, bb_join);
   LLVMValueRef phi = LLVMBuildPhi(t->b, t->i32, "clip_live");
   LLVMValueRef vals[2] = { LLVMConstInt(t->i32, 1, false), live_i };
   LLVMBasicBlockRef bbs[2] = { bb_pre, bb_clip_end };
   LLVMAddIncoming(phi, vals, bbs, 2);
   return phi;
}

/* Add each active lane's `count` -- below 2^bits -- to 64-bit counter `slot` of
 * the query block at `block` (0: no counting query is open, and nothing is
 * added). `block` is a draw argument, so outside a query the warp takes one
 * uniform branch. The warp's sum is a popcount of one ballot per count bit, and
 * its lowest active lane adds it with 32-bit atomics: the low word, then the
 * high word when that carried -- one pair of AMOs per warp rather than one per
 * lane. */
static void
emit_query_add(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef block, unsigned slot,
               LLVMValueRef count, unsigned bits)
{
   LLVMBasicBlockRef bb_sum = LLVMAppendBasicBlockInContext(t->ctx, fn, "q_sum");
   LLVMBasicBlockRef bb_add = LLVMAppendBasicBlockInContext(t->ctx, fn, "q_add");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "q_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, block,
                                       LLVMConstNull(LLVMTypeOf(block)), "q_on"),
                   bb_sum, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_sum);
   LLVMValueRef sum = LLVMConstInt(t->i32, 0, false);
   for (unsigned b = 0; b < bits; b++) {
      LLVMValueRef bit = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, count, LLVMConstInt(t->i32, b, false), ""),
         LLVMConstInt(t->i32, 1, false), "");
      LLVMValueRef n = emit_int_intrin(t, "ctpop", emit_ballot(t, bit));
      sum = LLVMBuildAdd(t->b, sum,
                         LLVMBuildShl(t->b, n, LLVMConstInt(t->i32, b, false), ""), "q_n");
   }
   LLVMValueRef active = emit_ballot(t, LLVMConstInt(t->i32, 1, false));
   LLVMValueRef lo_lane = emit_int_intrin(t, "cttz", active);
   LLVMValueRef lane = emit_csr_read(t, VX_CSR_THREAD_ID, "lane");
   LLVMValueRef go = LLVMBuildAnd(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, lane, lo_lane, ""),
      LLVMBuildICmp(t->b, LLVMIntNE, sum, LLVMConstInt(t->i32, 0, false), ""), "q_go");
   LLVMBuildCondBr(t->b, go, bb_add, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_add);
   emit_counter_amo(t, fn, block, slot, sum);
   LLVMBuildBr(t->b, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
}

/* The depth word of the primitive's depth plane at (px, py) plus an offset of
 * (ox16, oy16)/16 px -- the pixel centre at 0, 0, a sample at its offset -- and in
 * *zin whether depth clipping keeps it there. */
static LLVMValueRef
emit_fs_plane_depth(struct vp_tr *t, LLVMValueRef prim, LLVMValueRef pxc, LLVMValueRef pyc,
                    int ox16, int oy16, LLVMValueRef *zin_out)
{
   /* fragment depth: the fixed-function screen-space plane MAC over
    * rast_attribs.z {A',B',C'} (Q7.24), bit-identical to the raster
    * early-Z: zbits = A'*px + B'*py + C', saturated to int32 so a plane far
    * outside the window range cannot wrap. */
   LLVMValueRef zpx = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z));
   LLVMValueRef zpy = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z + 4));
   LLVMValueRef zpz = emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_Z + 8));
   LLVMValueRef acc = LLVMBuildAdd(t->b,
      LLVMBuildAdd(t->b,
         LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpx, t->i64, ""),
                            LLVMBuildSExt(t->b, pxc, t->i64, ""), ""),
         LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpy, t->i64, ""),
                            LLVMBuildSExt(t->b, pyc, t->i64, ""), ""), ""),
      LLVMBuildSExt(t->b, zpz, t->i64, ""), "");
   if (ox16 || oy16) {
      /* At a sample: the plane moved by its gradients over the offset, which
       * is in 1/16 px. */
      acc = LLVMBuildAdd(t->b, acc, LLVMBuildAShr(t->b,
         LLVMBuildAdd(t->b,
            LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpx, t->i64, ""),
                         LLVMConstInt(t->i64, (uint64_t)(int64_t)ox16, true), ""),
            LLVMBuildMul(t->b, LLVMBuildSExt(t->b, zpy, t->i64, ""),
                         LLVMConstInt(t->i64, (uint64_t)(int64_t)oy16, true), ""), ""),
         LLVMConstInt(t->i64, 4, false), ""), "zsample");
   }
   LLVMValueRef i32_min = LLVMConstInt(t->i64, (uint64_t)(int64_t)INT32_MIN, true);
   LLVMValueRef i32_max = LLVMConstInt(t->i64, INT32_MAX, false);
   acc = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSLT, acc, i32_min, ""),
                         i32_min, acc, "");
   acc = LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, acc, i32_max, ""),
                         i32_max, acc, "");
   LLVMValueRef z32 = LLVMBuildTrunc(t->b, acc, t->i32, "zbits");
   /* Depth clipping tests the depth the primitive was clipped at, before its
    * bias (SETUP_PRIM_DEPTH_BIAS); depth clamp moves the biased depth into
    * the range (GFX_FS_ARG_ZKILL/ZCLAMP). */
   LLVMValueRef zunb = LLVMBuildSub(t->b, acc,
      LLVMBuildSExt(t->b, emit_load_i32(t, addk(t, prim, VP_RAST_ATTR_BIAS)), t->i64, ""),
      "zunbiased");
   LLVMValueRef zin = LLVMBuildAnd(t->b,
      LLVMBuildICmp(t->b, LLVMIntSGE, zunb, LLVMBuildSExt(t->b, t->fs_zkill_lo, t->i64, ""), ""),
      LLVMBuildICmp(t->b, LLVMIntSLE, zunb, LLVMBuildSExt(t->b, t->fs_zkill_hi, t->i64, ""), ""),
      "");
   z32 = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntSLT, z32, t->fs_zclamp_lo, ""), t->fs_zclamp_lo, z32, "");
   z32 = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntSGT, z32, t->fs_zclamp_hi, ""), t->fs_zclamp_hi, z32, "");
   LLVMValueRef zmask = LLVMConstInt(t->i32, 0xffffff, false);
   LLVMValueRef depth_i = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntSLT, z32, LLVMConstInt(t->i32, 0, false), ""),
      LLVMConstInt(t->i32, 0, false),
      LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSGT, z32, zmask, ""), zmask, z32, ""),
      "depth");
   if (t->fs_zfmt == VP_FS_Z_FLOAT32) {
      depth_i = emit_depth_float_key(t, emit_depth_float_plane(t, prim, pxc, pyc, LLVMConstReal(t->f32, ox16 / 16.0),
                                                         LLVMConstReal(t->f32, oy16 / 16.0)));
   }
   if (t->fs_zfmt == VP_FS_Z_UNORM16) {
      /* round(z * 65535) from the Q.24 depth, clamped to [0, 1] first. */
      LLVMValueRef one24 = LLVMConstInt(t->i32, 1u << 24, false);
      LLVMValueRef zc = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntSLT, z32, LLVMConstInt(t->i32, 0, false), ""),
         LLVMConstInt(t->i32, 0, false),
         LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntSGT, z32, one24, ""),
                         one24, z32, ""), "");
      LLVMValueRef q = LLVMBuildLShr(t->b,
         LLVMBuildAdd(t->b,
            LLVMBuildMul(t->b, LLVMBuildZExt(t->b, zc, t->i64, ""),
                         LLVMConstInt(t->i64, 65535, false), ""),
            LLVMConstInt(t->i64, 1u << 23, false), ""),
         LLVMConstInt(t->i64, 24, false), "");
      depth_i = emit_depth_widen16(t, LLVMBuildTrunc(t->b, q, t->i32, ""));
   }
   *zin_out = zin;
   return depth_i;
}

/* The depth bounds of the primitive's viewport (GFX_FS_ARG_ZTABLE, entries of six
 * words: ZKILL lo/hi, ZCLAMP lo/hi, ZCLAMPF lo/hi) in place of the draw's, when
 * the draw has a table. The branch is uniform: the table is a draw argument. */
static void
emit_fs_viewport_zbounds(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef vary)
{
   const bool zf = t->fs_zfmt == VP_FS_Z_FLOAT32;
   LLVMValueRef *field[6] = { &t->fs_zkill_lo, &t->fs_zkill_hi,
                              &t->fs_zclamp_lo, &t->fs_zclamp_hi,
                              &t->fs_zclampf_lo, &t->fs_zclampf_hi };
   const unsigned n = zf ? 6u : 4u;
   LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(t->b);
   LLVMBasicBlockRef bb_tab = LLVMAppendBasicBlockInContext(t->ctx, fn, "ztab");
   LLVMBasicBlockRef bb_end = LLVMAppendBasicBlockInContext(t->ctx, fn, "ztab_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntNE, t->fs_ztab,
                                       LLVMConstNull(LLVMTypeOf(t->fs_ztab)), ""),
                   bb_tab, bb_end);
   LLVMPositionBuilderAtEnd(t->b, bb_tab);
   LLVMValueRef vpi = LLVMBuildAnd(t->b,
      emit_load_i32(t, addk(t, vary, (unsigned)offsetof(rast_vary_t, vp_layer))),
      LLVMConstInt(t->i32, 0xffff, false), "zvp");
   if (t->iptr != t->i32)
      vpi = LLVMBuildZExt(t->b, vpi, t->iptr, "");
   LLVMValueRef ent = LLVMBuildAdd(t->b, t->fs_ztab,
      LLVMBuildMul(t->b, vpi, vp_iptr_const(t, 24u), ""), "zent");
   LLVMValueRef got[6];
   for (unsigned k = 0; k < n; k++) {
      got[k] = emit_load_i32(t, addk(t, ent, 4u * k));
      if (k >= 4)
         got[k] = LLVMBuildBitCast(t->b, got[k], t->f32, "");
   }
   LLVMBuildBr(t->b, bb_end);
   LLVMBasicBlockRef bb_tab_end = LLVMGetInsertBlock(t->b);
   LLVMPositionBuilderAtEnd(t->b, bb_end);
   for (unsigned k = 0; k < n; k++) {
      LLVMValueRef phi = LLVMBuildPhi(t->b, LLVMTypeOf(*field[k]), "zbound");
      LLVMValueRef vals[2] = { *field[k], got[k] };
      LLVMBasicBlockRef bbs[2] = { bb_pre, bb_tab_end };
      LLVMAddIncoming(phi, vals, bbs, 2);
      *field[k] = phi;
   }
}

/* A sample-rate invocation's merge inputs (vp_tr.sr_scr), in words: the samples
 * it merges, its stencil reference, the face, the software and fixed-function
 * merge rows, every sample's depth, then its colour lanes as the merger takes
 * them. */
enum {
   VP_SR_REC_MASK  = 0,
   VP_SR_REC_SREF  = 1,
   VP_SR_REC_FACE  = 2,
   VP_SR_REC_PY_SW = 3,
   VP_SR_REC_PY_FF = 4,
   VP_SR_REC_DEPTH = 8,
   VP_SR_REC_LANES = 12,
};

/* The address of sample `k`'s record. */
static LLVMValueRef
emit_sr_rec(struct vp_tr *t, LLVMValueRef k)
{
   return LLVMBuildAdd(t->b, LLVMBuildPtrToInt(t->b, t->sr_scr, t->iptr, ""),
      vp_to_iptr(t, LLVMBuildMul(t->b, k,
         LLVMConstInt(t->i32, t->sr_rec_words * 4u, false), "")), "sr_rec");
}

/* The colour lanes the software multisample merger takes, at `lanes`: every
 * attachment -- four raw lanes for a wide target, the packed word in lane 0 of
 * any other -- with a dual-source second source at lanes 4-7. */
static void
emit_ms_lanes(struct vp_tr *t, LLVMValueRef lanes, LLVMValueRef out_addr,
              const LLVMValueRef *rgba_rt, unsigned num_color, bool dual)
{
   const unsigned nsrc = dual ? 2u : num_color;
   for (unsigned j = 0; j < nsrc && j < GFX_OM_MAX_RT; j++) {
      const unsigned off = (dual && j) ? (unsigned)t->fs_src1_off : j * 16u;
      const unsigned rt = dual ? 0u : j;
      if ((t->fs_wide_mask >> rt) & 1u) {
         for (unsigned c = 0; c < 4; c++) {
            emit_store_i32(t, addk(t, lanes, j * 16 + c * 4),
                           emit_load_i32(t, addk(t, out_addr, off + c * 4)));
         }
      } else {
         emit_store_i32(t, addk(t, lanes, j * 16),
            (dual && j) ? emit_pack_rgba8(t, out_addr, off, t->fs_bgra_mask & 1u, false)
                        : rgba_rt[rt]);
      }
   }
}

/* gfx_om_fragment_ms_sw(omstate, rt, num_color, samples, mask, px, py, face,
 * lanes, depth[], sref, dual): the software merge of a fragment's samples in
 * `mask`, each at its own depth; returns the samples that pass. An all-zero
 * mask is dropped by the callee. */
static LLVMValueRef
emit_om_fragment_ms_sw(struct vp_tr *t, LLVMValueRef omstate_ptr, LLVMValueRef mrt_ptr,
                       unsigned num_color, LLVMValueRef mask, LLVMValueRef pxc,
                       LLVMValueRef py, LLVMValueRef face, LLVMValueRef lanes,
                       LLVMValueRef depths, LLVMValueRef sref, bool dual)
{
   LLVMTypeRef params[12] = { t->ptr, t->ptr, t->i32, t->i32, t->i32, t->i32,
                              t->i32, t->i32, t->ptr, t->ptr, t->i32, t->i32 };
   LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 12, false);
   LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_ms_sw");
   if (!ofn)
      ofn = vp_lib_fn(t, "gfx_om_fragment_ms_sw", fty);
   LLVMValueRef a[12] = { omstate_ptr, num_color > 1 ? mrt_ptr : LLVMConstNull(t->ptr),
                          LLVMConstInt(t->i32, num_color, false),
                          LLVMConstInt(t->i32, t->fs_samples, false),
                          mask, pxc, py, face, lanes, depths, sref,
                          LLVMConstInt(t->i32, dual, false) };
   return LLVMBuildCall2(t->b, fty, ofn, a, 12, "passed");
}

/* Shade ONE pixel — this lane's. STRAIGHT-LINE by design, like the native FS: a
 * lane the primitive misses is a helper invocation, so it runs the shader anyway
 * (its covered neighbours in the quad may shuffle a value out of it for a
 * derivative) and `cov` is what withholds its export (the thread mask narrows to
 * the covered lanes for the export alone, emit_export_lanes_begin).
 * Shared by both raster wrappers. `sample_mask` is the pixel's per-sample
 * coverage under multisampling, NULL at one sample. */
static void
emit_shade_pixel(struct vp_tr *t, LLVMValueRef fn,
                 LLVMValueRef fs_main, LLVMTypeRef fs_main_ty,
                 LLVMValueRef prim, LLVMValueRef vary,
                 LLVMValueRef in_scr, LLVMValueRef out_scr,
                 LLVMValueRef in_addr, LLVMValueRef out_addr,
                 LLVMValueRef texstate_ptr, LLVMValueRef omstate_ptr,
                 LLVMValueRef desc_ptr, LLVMValueRef mrt_ptr,
                 LLVMValueRef mrt_colors_addr, LLVMValueRef live,
                 LLVMValueRef pxc, LLVMValueRef pyc, LLVMValueRef cov,
                 LLVMValueRef sample_mask)
{
   /* The bounds selected here are this pixel's; the next pixel selects again
    * from the draw's, restored on the way out. */
   LLVMValueRef zdraw[6] = { t->fs_zkill_lo, t->fs_zkill_hi, t->fs_zclamp_lo,
                             t->fs_zclamp_hi, t->fs_zclampf_lo, t->fs_zclampf_hi };
   emit_fs_viewport_zbounds(t, fn, vary);

   /* The primitive's facing (0 = front, 1 = back): selects the two-sided
    * stencil state the merger applies. */
   LLVMValueRef face = LLVMBuildZExt(t->b,
      LLVMBuildICmp(t->b, LLVMIntNE,
         emit_load_i32(t, addk(t, prim, VP_RAST_PRIM_FACING)),
         LLVMConstInt(t->i32, 0, false), ""),
      t->i32, "face");

   /* The row this fragment merges into. A layered draw sends it to its
    * primitive's layer: the software merger takes the layer above the row
    * (om_row_offset), the fixed-function one the layer's rows stacked below the
    * earlier layers'. Everything else about the fragment -- gl_FragCoord, its
    * varyings, its depth -- stays in the layer's own coordinates. */
   LLVMValueRef py_sw = pyc, py_ff = pyc;
   if (t->fs_layer_rows) {
      LLVMValueRef layer = LLVMBuildLShr(t->b,
         emit_load_i32(t, addk(t, vary, (unsigned)offsetof(rast_vary_t, vp_layer))),
         LLVMConstInt(t->i32, 16, false), "draw_layer");
      py_sw = LLVMBuildOr(t->b, pyc,
         LLVMBuildShl(t->b, layer, LLVMConstInt(t->i32, 16, false), ""), "py_layer");
      py_ff = LLVMBuildAdd(t->b, pyc,
         LLVMBuildMul(t->b, layer, t->fs_layer_rows, ""), "py_stacked");
   }

   {
      emit_fs_fill_varyings(t, prim, vary, in_addr, pxc, pyc, sample_mask);

      /* fragment depth, at the pixel centre -- or under multisampling at each
       * sample, which then tests and stores its own; a sample that depth
       * clipping drops leaves the coverage. */
      LLVMValueRef zin;
      LLVMValueRef depth_i;
      LLVMValueRef depth_s[4];
      const LLVMValueRef zmask = LLVMConstInt(t->i32, 0xffffff, false);
      if (sample_mask) {
         static const int dx16[4] = GFX_MSAA4_SAMPLE_DX16;
         static const int dy16[4] = GFX_MSAA4_SAMPLE_DY16;
         LLVMValueRef zin_mask = LLVMConstInt(t->i32, 0, false);
         for (unsigned k = 0; k < t->fs_samples; k++) {
            LLVMValueRef zk;
            depth_s[k] = emit_fs_plane_depth(t, prim, pxc, pyc, dx16[k], dy16[k], &zk);
            zin_mask = LLVMBuildOr(t->b, zin_mask,
               LLVMBuildShl(t->b, LLVMBuildZExt(t->b, zk, t->i32, ""),
                            LLVMConstInt(t->i32, k, false), ""), "");
         }
         sample_mask = LLVMBuildAnd(t->b, sample_mask,
            LLVMBuildAnd(t->b, zin_mask, t->fs_smask, ""), "smask_zclip");
         zin = LLVMBuildICmp(t->b, LLVMIntNE, sample_mask, LLVMConstInt(t->i32, 0, false), "");
         depth_i = depth_s[0];
      } else {
         depth_i = emit_fs_plane_depth(t, prim, pxc, pyc, 0, 0, &zin);
         depth_s[0] = depth_i;
         /* The pipeline's sample mask at one sample is bit 0 of it. */
         zin = LLVMBuildAnd(t->b, zin,
            LLVMBuildTrunc(t->b, t->fs_smask, LLVMInt1TypeInContext(t->ctx), ""), "");
      }
      /* gl_SampleMaskIn: the samples of the pixel this invocation covers --
       * as rasterized, or as left by the early tests under post-depth
       * coverage, so it is stored once those have run. */
      LLVMValueRef mask_in = sample_mask ? sample_mask : LLVMConstInt(t->i32, 1, false);

      /* run the programmable fragment shader (3rd arg = SW texstate table,
       * 4th = resident FS descriptor table, 5th = the live flag). A lane the
       * primitive misses, or that depth or user clipping drops, starts dead: it
       * still runs, so its quad neighbours keep a value to shuffle, but its
       * stores land in the sink, and a discard clears the flag the same way.
       * Folding the flag into coverage is what drops the export. The slot lives
       * in the entry block (the SW-raster wrapper shades inside a loop nest, and
       * a non-static alloca would grow the stack per quad). */
      LLVMValueRef live0 = LLVMBuildAnd(t->b, cov, LLVMBuildZExt(t->b, zin, t->i32, ""), "");
      live0 = LLVMBuildAnd(t->b, live0, emit_clip_distance_live(t, fn, vary, pxc, pyc),
                           "live0");
      live0 = LLVMBuildAnd(t->b, live0, emit_stipple_live(t, fn, prim, pxc, pyc), "live0s");
      /* The hardware rasterizer's fragment warps run in any order, so two
       * fragments of one pixel can reach the merge out of primitive order; the
       * merge is bracketed so they enter it in launch order. The software
       * rasterizer needs no bracket: one warp walks a tile's primitives in draw
       * order. Both calls sit at warp-uniform points. Early fragment tests open
       * it ahead of the depth/stencil test, so the test, the shader and the merge
       * all see the pixel in primitive order. */
      const bool ordered_merge = !t->sw_raster && !t->fs_order_outer;
      if (t->fs_early_tests) {
         /* gfx_ds_early_sw(state, samples, mask, px, py, face, depth): the
          * depth/stencil test and write of the samples in `mask`, ahead of the
          * shader; the samples that pass are the ones it runs for. */
         if (ordered_merge)
            emit_vx_frag_order(t, false);
         LLVMValueRef mask = sample_mask
            ? LLVMBuildSelect(t->b, LLVMBuildICmp(t->b, LLVMIntNE, live0,
                                                  LLVMConstInt(t->i32, 0, false), ""),
                              sample_mask, LLVMConstInt(t->i32, 0, false), "")
            : live0;
         LLVMTypeRef params[7] = { t->ptr, t->i32, t->i32, t->i32, t->i32, t->i32, t->ptr };
         LLVMTypeRef fty = LLVMFunctionType(t->i32, params, 7, false);
         LLVMValueRef efn = LLVMGetNamedFunction(t->mod, "gfx_ds_early_sw");
         if (!efn)
            efn = vp_lib_fn(t, "gfx_ds_early_sw", fty);
         for (unsigned k = 0; k < (sample_mask ? t->fs_samples : 1u); k++)
            emit_store_i32(t, addk(t, LLVMBuildPtrToInt(t->b, t->depth_scr, t->iptr, ""), k * 4),
                           depth_s[k]);
         LLVMValueRef a[7] = { t->fs_early_ds, LLVMConstInt(t->i32, t->fs_samples, false),
                               mask, pxc, py_sw, face, t->depth_scr };
         LLVMValueRef passed = LLVMBuildCall2(t->b, fty, efn, a, 7, "early_pass");
         if (sample_mask)
            sample_mask = passed;
         if (t->fs_post_depth_coverage)
            mask_in = sample_mask ? sample_mask : passed;
         live0 = LLVMBuildZExt(t->b, LLVMBuildICmp(t->b, LLVMIntNE, passed,
                                                   LLVMConstInt(t->i32, 0, false), ""),
                               t->i32, "live0e");
      }
      emit_store_i32(t, addk(t, in_addr, t->fs_sysval_off + 8u), mask_in);
      LLVMBuildStore(t->b, live0, live);
      emit_query_add(t, fn, t->fs_query, GFX_QC_FS_INVOCATIONS, live0, 1);
      LLVMValueRef cargs[5] = { in_scr, out_scr, texstate_ptr, desc_ptr, live };
      LLVMBuildCall2(t->b, fs_main_ty, fs_main, cargs, 5, "");
      cov = LLVMBuildLoad2(t->b, t->i32, live, "cov_live");
      unsigned num_color = t->fs_num_color ? t->fs_num_color : 1;
      /* Coverage the shader modifies: its gl_SampleMask, then alpha-to-coverage
       * -- output 0's alpha, clamped, keeps round(alpha * S) samples -- and
       * alpha-to-one after it has been read. At one sample both act on the
       * fragment's single bit. */
      {
         LLVMValueRef keep = LLVMConstInt(t->i32, ~0u, false);
         if (t->fs_smask_off >= 0)
            keep = emit_load_i32(t, addk(t, out_addr, (unsigned)t->fs_smask_off));
         if (t->fs_ms_flags & VP_FS_MS_A2C) {
            LLVMValueRef a = emit_load_f32(t, addk(t, out_addr, 12));
            a = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, a,
                                   LLVMConstReal(t->f32, 0.0), ""), a,
                                LLVMConstReal(t->f32, 0.0), "");
            a = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, a,
                                   LLVMConstReal(t->f32, 1.0), ""), a,
                                LLVMConstReal(t->f32, 1.0), "");
            LLVMValueRef n = LLVMBuildFPToUI(t->b,
               LLVMBuildFAdd(t->b, LLVMBuildFMul(t->b, a,
                  LLVMConstReal(t->f32, (double)t->fs_samples), ""),
                  LLVMConstReal(t->f32, 0.5), ""), t->i32, "a2c_n");
            keep = LLVMBuildAnd(t->b, keep,
               LLVMBuildSub(t->b, LLVMBuildShl(t->b, LLVMConstInt(t->i32, 1, false), n, ""),
                            LLVMConstInt(t->i32, 1, false), ""), "a2c");
         }
         if (t->fs_ms_flags & VP_FS_MS_A2ONE)
            emit_store_i32(t, addk(t, out_addr, 12), LLVMConstInt(t->i32, 0x3f800000u, false));
         if (sample_mask) {
            sample_mask = LLVMBuildAnd(t->b, sample_mask, keep, "smask_out");
         } else if (t->fs_smask_off >= 0 || (t->fs_ms_flags & VP_FS_MS_A2C)) {
            cov = LLVMBuildAnd(t->b, cov,
                               LLVMBuildAnd(t->b, keep, LLVMConstInt(t->i32, 1, false), ""),
                               "cov_out");
         }
      }
      emit_smooth_line_alpha(t, fn, prim, pxc, pyc, out_addr, num_color);

      /* pack a render target's FS output (4 floats at out_addr + rt*16) into a
       * single pixel word, in that attachment's own channel order: red in the
       * low byte, or blue there when it is blue-first. The order is per target,
       * so a draw writing two attachments may pack them differently. The merger
       * stores the word unmodified and the host reads the buffer back byte for
       * byte, so this is the only place the order is decided. Alpha stays in
       * the high byte either way, which is what keeps every alpha blend factor
       * order-independent. */
      LLVMValueRef rgba_rt[GFX_OM_MAX_RT];
      for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++)
         rgba_rt[rt] = t->fs_int_fmt[rt]
            ? emit_pack_int(t, out_addr, rt * 16, t->fs_int_fmt[rt])
            : emit_pack_rgba8(t, out_addr, rt * 16, (t->fs_bgra_mask >> rt) & 1u,
                              (t->fs_srgb_mask >> rt) & 1u);
      LLVMValueRef rgba = rgba_rt[0];   /* RT0 (single-RT / FF paths) */

      /* gl_FragDepth replaces the interpolated plane: the shader's [0,1] value
       * scales to the same 24-bit range the plane path saturates to, so the
       * merger tests and stores it without knowing which produced it. Under
       * early fragment tests the depth was tested before the shader ran, and
       * its output is ignored. */
      if (t->fs_depth_off >= 0 && !t->fs_early_tests) {
         LLVMValueRef zf = LLVMBuildBitCast(t->b,
            emit_load_i32(t, addk(t, out_addr, (unsigned)t->fs_depth_off)),
            t->f32, "fragdepth");
         if (t->fs_zfmt == VP_FS_Z_FLOAT32) {
            /* As written: only the depth clamp bounds a float target. */
            depth_i = emit_depth_float_key(t, zf);
         } else {
            LLVMValueRef zero_f = LLVMConstReal(t->f32, 0.0);
            LLVMValueRef one_f  = LLVMConstReal(t->f32, 1.0);
            LLVMValueRef q24 = LLVMConstReal(t->f32, 1.0 / 16777216.0);
            LLVMValueRef clo = LLVMBuildFMul(t->b,
               LLVMBuildSIToFP(t->b, t->fs_zclamp_lo, t->f32, ""), q24, "");
            LLVMValueRef chi = LLVMBuildFMul(t->b,
               LLVMBuildSIToFP(t->b, t->fs_zclamp_hi, t->f32, ""), q24, "");
            zf = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOLT, zf, clo, ""), clo, zf, "");
            zf = LLVMBuildSelect(t->b, LLVMBuildFCmp(t->b, LLVMRealOGT, zf, chi, ""), chi, zf, "");
            /* Ordered compares select the bound on an unordered result, so a NaN
             * depth resolves to a defined value instead of poisoning fptoui. */
            zf = LLVMBuildSelect(t->b,
               LLVMBuildFCmp(t->b, LLVMRealOLT, zf, one_f, ""), zf, one_f, "");
            zf = LLVMBuildSelect(t->b,
               LLVMBuildFCmp(t->b, LLVMRealOGT, zf, zero_f, ""), zf, zero_f, "");
            LLVMValueRef zi = LLVMBuildFPToUI(t->b,
               LLVMBuildFAdd(t->b,
                  LLVMBuildFMul(t->b, zf,
                     LLVMConstReal(t->f32, (double)0xffffff), ""),
                  LLVMConstReal(t->f32, 0.5), ""), t->i32, "fragdepth_i");
            /* 0xffffff+0.5 is not representable in f32 and rounds up, so z == 1.0
             * lands one past the field; saturate as the plane path does. */
            depth_i = LLVMBuildSelect(t->b,
               LLVMBuildICmp(t->b, LLVMIntUGT, zi, zmask, ""), zmask, zi, "depth");
            if (t->fs_zfmt == VP_FS_Z_UNORM16) {
               depth_i = emit_depth_widen16(t, LLVMBuildFPToUI(t->b,
                  LLVMBuildFAdd(t->b,
                     LLVMBuildFMul(t->b, zf, LLVMConstReal(t->f32, 65535.0), ""),
                     LLVMConstReal(t->f32, 0.5), ""), t->i32, "fragdepth16"));
            }
         }
      }

      /* An exported depth is the fragment's, so every sample tests and stores it. */
      if (t->fs_depth_off >= 0 && !t->fs_early_tests) {
         for (unsigned k = 0; k < t->fs_samples; k++)
            depth_s[k] = depth_i;
      }

      /* The exported stencil reference, which the software merger takes in place
       * of the state's when it is told to (stencil export routes there). */
      LLVMValueRef sref = (t->fs_stencil_off >= 0 && !t->fs_early_tests)
         ? emit_load_i32(t, addk(t, out_addr, (unsigned)t->fs_stencil_off))
         : LLVMConstInt(t->i32, 0, false);

      /* A kernel translated for multisampling merges per sample, so every call
       * site must carry the pixel's sample coverage -- both raster wrappers
       * supply it. One that cannot is a translator bug, not a runtime case:
       * bail rather than silently emit the single-sample arm and render subtly
       * wrong coverage. */
      if (t->fs_samples > 1 && !sample_mask) {
         mesa_logw("vortexpipe: multisample FS variant lacks a per-sample "
                   "coverage source; runs on llvmpipe");
         VP_FAIL(t);
      }
      /* Under multisampling the software merger takes the fragment and its mask;
       * the fixed-function one takes an export per covered sample. */
      const bool msaa    = t->fs_samples > 1 && t->sw_om;
      const bool msaa_ff = t->fs_samples > 1 && !t->sw_om;
      /* Only the single-target software mergers blend with a second source. */
      const bool dual = t->sw_om && t->fs_src1_off >= 0;
      if (dual && num_color > 1) {
         mesa_logw("vortexpipe: dual-source blending has no multi-target merge path; "
                   "this shader runs on llvmpipe");
         VP_FAIL(t);
      }

      /* A sample-rate invocation that merges later leaves its inputs in its
       * sample's record (emit_sr_merge). */
      const bool defer = t->sr_scr && t->fs_sample_id;
      if (defer) {
         LLVMValueRef rec = emit_sr_rec(t, t->fs_sample_id);
         emit_store_i32(t, addk(t, rec, VP_SR_REC_MASK * 4),
            LLVMBuildSelect(t->b,
               LLVMBuildICmp(t->b, LLVMIntNE, cov, LLVMConstInt(t->i32, 0, false), ""),
               sample_mask, LLVMConstInt(t->i32, 0, false), "smask_live"));
         emit_store_i32(t, addk(t, rec, VP_SR_REC_SREF * 4), sref);
         emit_store_i32(t, addk(t, rec, VP_SR_REC_FACE * 4), face);
         emit_store_i32(t, addk(t, rec, VP_SR_REC_PY_SW * 4), py_sw);
         emit_store_i32(t, addk(t, rec, VP_SR_REC_PY_FF * 4), py_ff);
         for (unsigned k = 0; k < t->fs_samples; k++)
            emit_store_i32(t, addk(t, rec, (VP_SR_REC_DEPTH + k) * 4), depth_s[k]);
         LLVMValueRef lanes = addk(t, rec, VP_SR_REC_LANES * 4);
         if (msaa) {
            emit_ms_lanes(t, lanes, out_addr, rgba_rt, num_color, dual);
         } else {
            for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++)
               emit_store_i32(t, addk(t, lanes, rt * 4), rgba_rt[rt]);
         }
      }

      if (ordered_merge && !t->fs_early_tests && !defer)
         emit_vx_frag_order(t, false);

      /* The samples the software merger let through, for an occlusion query. */
      LLVMValueRef passed = NULL;
      if (defer) {
         /* merged by emit_sr_merge */
      } else if (msaa) {
         /* Every attachment in the lane layout (emit_ms_lanes), and each
          * sample's own depth. `cov` already carries the shader's discard, so
          * gating the whole mask on it applies discard once: the per-fragment
          * flag has no per-sample form. */
         emit_ms_lanes(t, mrt_colors_addr, out_addr, rgba_rt, num_color, dual);
         LLVMValueRef depth_addr = LLVMBuildPtrToInt(t->b, t->depth_scr, t->iptr, "");
         for (unsigned k = 0; k < t->fs_samples; k++)
            emit_store_i32(t, addk(t, depth_addr, k * 4), depth_s[k]);
         LLVMValueRef mask_live = LLVMBuildSelect(t->b,
            LLVMBuildICmp(t->b, LLVMIntNE, cov,
                          LLVMConstInt(t->i32, 0, false), ""),
            sample_mask, LLVMConstInt(t->i32, 0, false), "smask_live");
         passed = emit_om_fragment_ms_sw(t, omstate_ptr, mrt_ptr, num_color, mask_live, pxc,
                                         py_sw, face,
                                         LLVMBuildIntToPtr(t->b, mrt_colors_addr, t->ptr, "lanes"),
                                         t->depth_scr, sref, dual);
      } else if (dual) {
         /* The two sources in the single-target lane layout, one after the
          * other: four raw lanes each for a wide target, else the packed word
          * in each one's lane 0. */
         const bool wide = t->fs_wide_mask & 1u;
         const bool bgra = t->fs_bgra_mask & 1u;
         for (unsigned src = 0; src < 2; src++) {
            const unsigned off = src ? (unsigned)t->fs_src1_off : 0u;
            if (wide) {
               for (unsigned c = 0; c < 4; c++) {
                  emit_store_i32(t, addk(t, mrt_colors_addr, src * 16 + c * 4),
                                 emit_load_i32(t, addk(t, out_addr, off + c * 4)));
               }
            } else {
               emit_store_i32(t, addk(t, mrt_colors_addr, src * 16),
                              src ? emit_pack_rgba8(t, out_addr, off, bgra, false) : rgba);
            }
         }
         LLVMValueRef lanes_ptr = LLVMBuildIntToPtr(t->b, mrt_colors_addr,
                                                    t->ptr, "lanes");
         LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32,
                                   t->ptr, t->i32, t->i32 };
         LLVMTypeRef fty = LLVMFunctionType(t->i32,
                                            params, 8, false);
         LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_dual_sw");
         if (!ofn)
            ofn = vp_lib_fn(t, "gfx_om_fragment_dual_sw", fty);
         LLVMValueRef a[8] = { omstate_ptr, cov, pxc, py_sw, face, lanes_ptr,
                               depth_i, sref };
         passed = LLVMBuildCall2(t->b, fty, ofn, a, 8, "passed");
      } else if (t->fs_wide_mask) {
         /* A pass with a wide attachment merges through the lane ABI: a wide
          * target hands over its four raw output lanes (float bits, or the
          * integers of an integer target), any other target its packed word in
          * lane 0, so the 8-bit merge it gets is the one it would get anyway. */
         for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++) {
            if ((t->fs_wide_mask >> rt) & 1u) {
               for (unsigned c = 0; c < 4; c++) {
                  emit_store_i32(t, addk(t, mrt_colors_addr, rt * 16 + c * 4),
                                 emit_load_i32(t, addk(t, out_addr, rt * 16 + c * 4)));
               }
            } else {
               emit_store_i32(t, addk(t, mrt_colors_addr, rt * 16), rgba_rt[rt]);
            }
         }
         LLVMValueRef lanes_ptr = LLVMBuildIntToPtr(t->b, mrt_colors_addr,
                                                    t->ptr, "lanes");
         if (num_color > 1) {
            LLVMTypeRef params[10] = { t->ptr, t->ptr, t->i32, t->i32, t->i32,
                                       t->i32, t->i32, t->ptr, t->i32, t->i32 };
            LLVMTypeRef fty = LLVMFunctionType(t->i32,
                                               params, 10, false);
            LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_mrt_wide_sw");
            if (!ofn)
               ofn = vp_lib_fn(t, "gfx_om_fragment_mrt_wide_sw", fty);
            LLVMValueRef a[10] = { omstate_ptr, mrt_ptr,
                                   LLVMConstInt(t->i32, num_color, false),
                                   cov, pxc, py_sw, face, lanes_ptr, depth_i, sref };
            passed = LLVMBuildCall2(t->b, fty, ofn, a, 10, "passed");
         } else {
            LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32,
                                      t->ptr, t->i32, t->i32 };
            LLVMTypeRef fty = LLVMFunctionType(t->i32,
                                               params, 8, false);
            LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_wide_sw");
            if (!ofn)
               ofn = vp_lib_fn(t, "gfx_om_fragment_wide_sw", fty);
            LLVMValueRef a[8] = { omstate_ptr, cov, pxc, py_sw, face, lanes_ptr,
                                  depth_i, sref };
            passed = LLVMBuildCall2(t->b, fty, ofn, a, 8, "passed");
         }
      } else if (t->sw_om && num_color > 1) {
         /* >1 colour attachment merges via gfx_om_fragment_mrt_sw(
          * omstate, rt[], num_color, covered, px, py, face, colours[], depth, sref) —
          * one shared depth op then a per-attachment blend + colour write. Pack
          * this pixel's per-RT colours into the reused src_colors[] slot and
          * submit. MRT is only valid on the SW-OM path. */
         for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++)
            emit_store_i32(t, addk(t, mrt_colors_addr, rt * 4), rgba_rt[rt]);
         LLVMTypeRef params[10] = { t->ptr, t->ptr, t->i32, t->i32, t->i32,
                                    t->i32, t->i32, t->ptr, t->i32, t->i32 };
         LLVMTypeRef fty = LLVMFunctionType(t->i32,
                                            params, 10, false);
         LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_mrt_sw");
         if (!ofn)
            ofn = vp_lib_fn(t, "gfx_om_fragment_mrt_sw", fty);
         LLVMValueRef colors_ptr = LLVMBuildIntToPtr(t->b, mrt_colors_addr,
                                                     t->ptr, "colors");
         LLVMValueRef a[10] = { omstate_ptr, mrt_ptr,
                                LLVMConstInt(t->i32, num_color, false),
                                cov, pxc, py_sw, face, colors_ptr, depth_i, sref };
         passed = LLVMBuildCall2(t->b, fty, ofn, a, 10, "passed");
      } else if (t->sw_om) {
         /* SW output-merger: merge this pixel via gfx_om_fragment_sw(
          * omstate, covered, px, py, face, colour, depth, sref) over the LSU (no
          * window staging, no vx_om4). The callee applies the coverage bit —
          * keeping this wrapper straight-line. */
         LLVMTypeRef params[8] = { t->ptr, t->i32, t->i32, t->i32, t->i32,
                                   t->i32, t->i32, t->i32 };
         LLVMTypeRef fty = LLVMFunctionType(t->i32,
                                            params, 8, false);
         LLVMValueRef ofn = LLVMGetNamedFunction(t->mod, "gfx_om_fragment_sw");
         if (!ofn)
            ofn = vp_lib_fn(t, "gfx_om_fragment_sw", fty);
         LLVMValueRef a[8] = { omstate_ptr, cov, pxc, py_sw, face, rgba, depth_i, sref };
         passed = LLVMBuildCall2(t->b, fty, ofn, a, 8, "passed");
      } else if (msaa_ff) {
         /* FF output-merger under 4x: one export per covered sample, at that
          * sample's depth; the merger addresses the sample's own slot. Each
          * sample's export is made by its covered lanes alone, after the shader
          * body, as the single-sample one is. `cov` carries the discard, which
          * has no per-sample form, so it gates the whole mask. */
         LLVMValueRef mask_live = LLVMBuildSelect(t->b,
            LLVMBuildICmp(t->b, LLVMIntNE, cov, LLVMConstInt(t->i32, 0, false), ""),
            sample_mask, LLVMConstInt(t->i32, 0, false), "smask_live");
         for (unsigned k = 0; k < t->fs_samples; k++) {
            LLVMBasicBlockRef bb_end  = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_sample_end");
            LLVMBasicBlockRef bb_next = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_sample_next");
            LLVMValueRef active = emit_export_lanes_begin(t, fn,
               LLVMBuildICmp(t->b, LLVMIntNE,
                  LLVMBuildAnd(t->b, mask_live, LLVMConstInt(t->i32, 1u << k, false), ""),
                  LLVMConstInt(t->i32, 0, false), ""),
               bb_next);
            emit_ff_om_exports(t, fn, pxc, py_ff, face, rgba_rt, num_color, depth_s[k], (int)k,
                               bb_end);
            emit_export_lanes_end(t, active, bb_end, bb_next);
            LLVMPositionBuilderAtEnd(t->b, bb_next);
         }
      } else {
         /* FF output-merger: export this pixel as a store into the OM aperture,
          * once per colour attachment. An uncovered lane must not store -- there
          * is no coverage mask downstream, and the ingress turns every aperture
          * store into a fragment -- so the covered lanes export alone, AFTER the
          * shader body, which a helper lane still runs. */
         LLVMBasicBlockRef bb_end  = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_end");
         LLVMBasicBlockRef bb_skip = LLVMAppendBasicBlockInContext(t->ctx, fn, "om_skip");
         LLVMValueRef active = emit_export_lanes_begin(t, fn,
            LLVMBuildICmp(t->b, LLVMIntNE, cov, LLVMConstInt(t->i32, 0, false), ""),
            bb_skip);
         emit_ff_om_exports(t, fn, pxc, py_ff, face, rgba_rt, num_color, depth_i, -1, bb_end);
         emit_export_lanes_end(t, active, bb_end, bb_skip);

         LLVMPositionBuilderAtEnd(t->b, bb_skip);
      }
      /* A merge passes at most the fragment's samples. */
      if (passed)
         emit_query_add(t, fn, t->fs_query, GFX_QC_OCCLUSION, passed,
                        util_last_bit(MAX2(t->fs_samples, 1u)));

      if (ordered_merge && !defer)
         emit_vx_frag_order(t, true);
   }
   t->fs_zkill_lo = zdraw[0];  t->fs_zkill_hi = zdraw[1];
   t->fs_zclamp_lo = zdraw[2]; t->fs_zclamp_hi = zdraw[3];
   t->fs_zclampf_lo = zdraw[4]; t->fs_zclampf_hi = zdraw[5];
}

/* The merges of a sample-rate pixel whose invocations left their inputs in the
 * sample records (vp_tr.sr_scr), in sample order, inside one primitive-order
 * bracket. The invocations shaded outside it, so only the merges wait on the
 * earlier warps. */
static void
emit_sr_merge(struct vp_tr *t, LLVMValueRef fn, LLVMValueRef omstate_ptr,
              LLVMValueRef mrt_ptr, LLVMValueRef pxc)
{
   const unsigned num_color = t->fs_num_color ? t->fs_num_color : 1;
   const bool dual = t->sw_om && t->fs_src1_off >= 0;
   emit_vx_frag_order(t, false);
   for (unsigned k = 0; k < t->fs_samples; k++) {
      LLVMValueRef rec   = emit_sr_rec(t, LLVMConstInt(t->i32, k, false));
      LLVMValueRef mask  = emit_load_i32(t, addk(t, rec, VP_SR_REC_MASK * 4));
      LLVMValueRef face  = emit_load_i32(t, addk(t, rec, VP_SR_REC_FACE * 4));
      LLVMValueRef lanes = addk(t, rec, VP_SR_REC_LANES * 4);
      if (t->sw_om) {
         LLVMValueRef passed = emit_om_fragment_ms_sw(t, omstate_ptr, mrt_ptr, num_color, mask,
            pxc, emit_load_i32(t, addk(t, rec, VP_SR_REC_PY_SW * 4)), face,
            LLVMBuildIntToPtr(t->b, lanes, t->ptr, "lanes"),
            LLVMBuildIntToPtr(t->b, addk(t, rec, VP_SR_REC_DEPTH * 4), t->ptr, "depths"),
            emit_load_i32(t, addk(t, rec, VP_SR_REC_SREF * 4)), dual);
         emit_query_add(t, fn, t->fs_query, GFX_QC_OCCLUSION, passed,
                        util_last_bit(MAX2(t->fs_samples, 1u)));
      } else {
         LLVMValueRef rgba_rt[GFX_OM_MAX_RT];
         for (unsigned rt = 0; rt < num_color && rt < GFX_OM_MAX_RT; rt++)
            rgba_rt[rt] = emit_load_i32(t, addk(t, lanes, rt * 4));
         LLVMBasicBlockRef bb_end  = LLVMAppendBasicBlockInContext(t->ctx, fn, "sr_om_end");
         LLVMBasicBlockRef bb_next = LLVMAppendBasicBlockInContext(t->ctx, fn, "sr_om_next");
         LLVMValueRef active = emit_export_lanes_begin(t, fn,
            LLVMBuildICmp(t->b, LLVMIntNE,
               LLVMBuildAnd(t->b, mask, LLVMConstInt(t->i32, 1u << k, false), ""),
               LLVMConstInt(t->i32, 0, false), ""),
            bb_next);
         emit_ff_om_exports(t, fn, pxc, emit_load_i32(t, addk(t, rec, VP_SR_REC_PY_FF * 4)),
                            face, rgba_rt, num_color,
                            emit_load_i32(t, addk(t, rec, (VP_SR_REC_DEPTH + k) * 4)), (int)k,
                            bb_end);
         emit_export_lanes_end(t, active, bb_end, bb_next);
         LLVMPositionBuilderAtEnd(t->b, bb_next);
      }
   }
   emit_vx_frag_order(t, true);
}

/* Shade this lane's pixel: once, or under sample-rate shading once per sample,
 * each invocation with that sample's coverage bit, position and gl_SampleID.
 * `smask` is the pixel's sample coverage (NULL at one sample) and `sample_slot`
 * an entry-block i32 slot the sample loop counts in. The trip count is the
 * sample count for every lane, so the four lanes of a quad stay in lockstep and
 * a derivative still reads its neighbour at the same sample. */
static void
emit_shade_lane(struct vp_tr *t, LLVMValueRef fn,
                LLVMValueRef fs_main, LLVMTypeRef fs_main_ty,
                LLVMValueRef prim, LLVMValueRef vary,
                LLVMValueRef in_scr, LLVMValueRef out_scr,
                LLVMValueRef in_addr, LLVMValueRef out_addr,
                LLVMValueRef texstate_ptr, LLVMValueRef omstate_ptr,
                LLVMValueRef desc_ptr, LLVMValueRef mrt_ptr,
                LLVMValueRef mrt_colors_addr, LLVMValueRef live,
                LLVMValueRef px, LLVMValueRef py, LLVMValueRef cov,
                LLVMValueRef smask, LLVMValueRef sample_slot)
{
   if (!smask || !(t->fs_ms_flags & VP_FS_MS_SAMPLE_RATE)) {
      emit_shade_pixel(t, fn, fs_main, fs_main_ty, prim, vary, in_scr, out_scr,
                       in_addr, out_addr, texstate_ptr, omstate_ptr, desc_ptr,
                       mrt_ptr, mrt_colors_addr, live, px, py, cov, smask);
      return;
   }
   /* The hardware rasterizer's fragment warps bracket their merge for primitive
    * order (emit_shade_pixel), and the bracket admits one wait and one release
    * per warp -- so the loop's invocations share one. Without early tests they
    * shade outside it and merge after the last one (emit_sr_merge); early tests
    * run ahead of the shader, so there the bracket opens ahead of the first
    * sample and closes after the last. The loop is warp-uniform. */
   const bool deferred = t->sr_scr != NULL;
   const bool ordered = !t->sw_raster && !deferred;
   if (ordered)
      emit_vx_frag_order(t, false);
   t->fs_order_outer = ordered;
   LLVMBasicBlockRef sr_head = LLVMAppendBasicBlockInContext(t->ctx, fn, "srloop");
   LLVMBasicBlockRef sr_body = LLVMAppendBasicBlockInContext(t->ctx, fn, "srbody");
   LLVMBasicBlockRef sr_done = LLVMAppendBasicBlockInContext(t->ctx, fn, "srdone");
   LLVMBuildStore(t->b, LLVMConstInt(t->i32, 0, false), sample_slot);
   LLVMBuildBr(t->b, sr_head);
   LLVMPositionBuilderAtEnd(t->b, sr_head);
   LLVMValueRef k = LLVMBuildLoad2(t->b, t->i32, sample_slot, "sample");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, k,
                      LLVMConstInt(t->i32, t->fs_samples, false), ""), sr_body, sr_done);
   LLVMPositionBuilderAtEnd(t->b, sr_body);
   LLVMValueRef smask_k = LLVMBuildAnd(t->b, smask,
      LLVMBuildShl(t->b, LLVMConstInt(t->i32, 1, false), k, ""), "smask_k");
   LLVMValueRef cov_k = LLVMBuildZExt(t->b,
      LLVMBuildICmp(t->b, LLVMIntNE, smask_k, LLVMConstInt(t->i32, 0, false), ""),
      t->i32, "cov_k");
   t->fs_sample_id = k;
   emit_shade_pixel(t, fn, fs_main, fs_main_ty, prim, vary, in_scr, out_scr,
                    in_addr, out_addr, texstate_ptr, omstate_ptr, desc_ptr,
                    mrt_ptr, mrt_colors_addr, live, px, py, cov_k, smask_k);
   t->fs_sample_id = NULL;
   LLVMBuildStore(t->b, LLVMBuildAdd(t->b, k, LLVMConstInt(t->i32, 1, false), ""),
                  sample_slot);
   LLVMBuildBr(t->b, sr_head);
   LLVMPositionBuilderAtEnd(t->b, sr_done);
   t->fs_order_outer = false;
   if (ordered)
      emit_vx_frag_order(t, true);
   if (deferred)
      emit_sr_merge(t, fn, omstate_ptr, mrt_ptr, px);
}

/* Build kernel_main: the straight-line run-once wrapper that drives the
 * translated fragment body `fs_main`. RASTER dispatch v2 is PUSH: the raster work
 * distributor launches one 1-warp fragment CTA per covered-quad wave and seeds
 * that wave's per-lane frag_payload_t into the warp's gfx register window at
 * launch. The FS therefore runs once, reads its pre-seeded payload back
 * with GETW, shades that one pixel, and returns — no poll loop, no fetch
 * op, no begin op. arg block: [0]=primitive buffer, [1]=texstate, [2]=omstate. */
static LLVMValueRef
emit_fs_wrapper(struct vp_tr *t, LLVMValueRef fs_main, LLVMTypeRef fs_main_ty)
{
   LLVMTypeRef  p1[1] = { t->ptr };
   LLVMTypeRef  kty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx),
                                       p1, 1, false);
   LLVMValueRef fn  = LLVMAddFunction(t->mod, "kernel_main", kty);
   LLVMValueRef arg = LLVMGetParam(fn, 0);

   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");

   /* entry: read the arg block, allocate per-pixel scratch. The
    * colour/depth buffers are reached by the OM unit through its
    * DCRs, so the kernel only needs the primitive buffer (arg[0]). */
   LLVMPositionBuilderAtEnd(t->b, entry);
   LLVMValueRef prim_base = emit_arg_i32(t, arg, 0);
   t->fs_vary_base  = emit_arg_i32(t, arg, GFX_FS_ARG_VARY);
   t->fs_vsrec_base = emit_arg_i32(t, arg, GFX_FS_ARG_VSREC);
   t->fs_vstride    = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_VSTRIDE));
   t->fs_primrec_base   = emit_arg_i32(t, arg, GFX_FS_ARG_PRIMREC);
   t->fs_primrec_stride = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_PRIMSTRIDE));
   t->view_index = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_VIEW));
   t->fs_layer_rows = (t->fs_ms_flags & VP_FS_LAYERED)
      ? emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_LAYER_ROWS)) : NULL;
   /* arg[1] is the resident gfx_sw_texstate_t[] device address (host-filled for
    * any textured draw). The SW sampler reads the whole descriptor; the HW-tex FS
    * reads only logdim from it to compute the mip LOD. Untextured draws leave
    * arg[1] zero and never dereference it. Passed to fs_main as its 3rd param. */
   LLVMValueRef texstate_ptr = LLVMBuildIntToPtr(t->b,
      emit_arg_i32(t, arg, 1), t->ptr, "texstate");
   /* SW output-merger: arg[2] is the resident gfx_sw_omstate_t device address
    * (host-filled when OM is routed to software). The wrapper merges each covered
    * sub-pixel via gfx_om_fragment_sw over the LSU instead of staging + vx_om4. */
   LLVMValueRef omstate_ptr = LLVMConstNull(t->ptr);
   if (t->sw_om) {
      LLVMValueRef os_addr = emit_arg_i32(t, arg, 2);
      omstate_ptr = LLVMBuildIntToPtr(t->b, os_addr, t->ptr, "omstate");
   }
   emit_om_aperture_load(t, arg);
   emit_fs_draw_args(t, arg);
   /* arg[GFX_FS_ARG_DESC] is the resident FS descriptor-table device address
    * (always supplied by vp_raster; zero-filled when the FS is descriptor-free). */
   LLVMValueRef desc_ptr = LLVMBuildIntToPtr(t->b,
      emit_arg_i32(t, arg, GFX_FS_ARG_DESC), t->ptr, "desc");
   /* arg[GFX_FS_ARG_MRT] is the resident gfx_sw_omcolor_t[] device
    * address (per-attachment blend/write-mask). Read only for a >1-RT FS on the
    * SW-OM path; a single-RT draw leaves it null. */
   LLVMValueRef mrt_ptr = LLVMConstNull(t->ptr);
   LLVMValueRef mrt_colors_addr = LLVMConstNull(t->iptr);
   unsigned nrt = t->fs_num_color ? t->fs_num_color : 1;
   LLVMValueRef in_scr  = LLVMBuildAlloca(t->b, LLVMArrayType(t->i32, t->fs_in_words),
                                          "fs_in");
   LLVMValueRef out_scr = LLVMBuildAlloca(t->b,
      LLVMArrayType(t->i32, t->fs_out_words ? t->fs_out_words : 4), "fs_out");
   LLVMValueRef in_addr  = LLVMBuildPtrToInt(t->b, in_scr,  t->iptr, "");
   LLVMValueRef out_addr = LLVMBuildPtrToInt(t->b, out_scr, t->iptr, "");
   LLVMValueRef live     = LLVMBuildAlloca(t->b, t->i32, "fs_live");
   t->depth_scr = LLVMBuildAlloca(t->b, LLVMArrayType(t->i32, 4), "fs_depth");
   const bool dual_src = t->fs_src1_off >= 0;
   const bool ms_merge = t->fs_samples > 1;
   if (t->sw_om && (nrt > 1 || t->fs_wide_mask || dual_src || ms_merge)) {
      if (nrt > 1) {
         mrt_ptr = LLVMBuildIntToPtr(t->b, emit_arg_i32(t, arg, GFX_FS_ARG_MRT),
                                     t->ptr, "mrt");
      }
      /* A wide or multisample pass hands the merger four lanes per attachment,
       * a dual-source one four per source. */
      const unsigned col_words = dual_src ? 8u
                               : ((t->fs_wide_mask || ms_merge) ? nrt * 4u : nrt);
      LLVMValueRef col_scr = LLVMBuildAlloca(t->b,
         LLVMArrayType(t->i32, col_words), "fs_colors");
      mrt_colors_addr = LLVMBuildPtrToInt(t->b, col_scr, t->iptr, "");
   }

   /* Read this lane's pre-seeded PIXEL payload from the window (GETW): one lane is
    * one pixel, and the quad it belongs to is the four adjacent lanes. `covered`
    * says whether this lane may export; an uncovered lane is a helper and still
    * runs the shader. */
   LLVMValueRef pos = emit_vx_frag_payload(t, 0);
   LLVMValueRef pid = emit_vx_frag_payload(t, 1);
   LLVMValueRef px  = LLVMBuildAnd(t->b, pos,
      LLVMConstInt(t->i32, 0xffff, false), "px");
   LLVMValueRef py  = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, pos, LLVMConstInt(t->i32, 16, false), ""),
      LLVMConstInt(t->i32, 0x7fff, false), "py");
   LLVMValueRef cov = LLVMBuildLShr(t->b, pos,
      LLVMConstInt(t->i32, 31, false), "cov");
   /* Under multisampling the rasterizer delivers the pixel's sample coverage
    * (VX_CSR_FRAG_MASK). A draw rasterized at the pixel centre on a multisample
    * target (Bresenham and smooth lines) runs the rasterizer at one sample: a
    * covered pixel then takes every sample. The flag is per draw, so the choice
    * is uniform across the warp. */
   LLVMValueRef smask = NULL;
   LLVMValueRef sample_slot = NULL;
   if (t->fs_samples > 1) {
      LLVMValueRef centre = LLVMBuildICmp(t->b, LLVMIntNE,
         LLVMBuildAnd(t->b, t->fs_rast,
                      LLVMConstInt(t->i32, GFX_FS_RAST_CENTRE, false), ""),
         LLVMConstInt(t->i32, 0, false), "centre");
      LLVMValueRef smask_ms = emit_csr_read(t, VX_CSR_FRAG_MASK, "frag_mask");
      LLVMValueRef smask_one = LLVMBuildMul(t->b, cov,
         LLVMConstInt(t->i32, (1u << t->fs_samples) - 1u, false), "");
      smask = LLVMBuildSelect(t->b, centre, smask_one, smask_ms, "smask");
      sample_slot = LLVMBuildAlloca(t->b, t->i32, "sample_k");
      if ((t->fs_ms_flags & VP_FS_MS_SAMPLE_RATE) && !t->fs_early_tests) {
         const unsigned lane_words = !t->sw_om ? nrt
                                   : dual_src ? 8u : nrt * 4u;
         t->sr_rec_words = VP_SR_REC_LANES + lane_words;
         t->sr_scr = LLVMBuildAlloca(t->b,
            LLVMArrayType(t->i32, t->sr_rec_words * t->fs_samples), "sr_records");
      }
   }
   LLVMValueRef poff = LLVMBuildMul(t->b, pid,
      LLVMConstInt(t->i32, VP_RAST_PRIM_STRIDE, false), "");
   LLVMValueRef prim = LLVMBuildAdd(t->b, prim_base,
                                    vp_to_iptr(t, poff), "prim");
   LLVMValueRef vary = emit_vary_rec(t, pid);
   emit_shade_lane(t, fn, fs_main, fs_main_ty, prim, vary, in_scr, out_scr,
                   in_addr, out_addr, texstate_ptr, omstate_ptr, desc_ptr,
                   mrt_ptr, mrt_colors_addr, live, px, py, cov, smask, sample_slot);
   t->sr_scr = NULL;

   LLVMBuildRetVoid(t->b);
   return fn;
}

/* SW-raster FS wrapper (one WARP per screen tile; lanes cooperate).
 * When RASTER is routed to software the FS is NOT the frag-window poll loop. Each
 * WARP owns one 8x8 screen tile; its lanes share the tile and split the covered
 * quads. One lane is one pixel and a quad is four adjacent lanes, so lane L takes
 * corner L&3 of quad L>>2 and the warp advances NT/4 quads at a time. All lanes walk
 * every primitive over the SAME tile in draw order (gfx_rast_walk_tile_sw, redundant
 * but identical across the warp — uniform control flow), then split the quad list.
 * This is the CudaRaster fine-rasterizer mapping and, critically, it is SIMT-safe:
 * the loops are uniform-trip (same for every lane) and the only divergence is
 * per-quad coverage, which is uniform across a quad's four lanes — so a derivative
 * SHFL always reads a live neighbour. (The earlier one-thread-per-tile shape gave
 * each lane its own tile, so the per-lane covered-quad counts diverged and the SIMT
 * reconvergence dropped fragments at full-warp occupancy.) The per-pixel OM ordering
 * (one tile owned by
 * one warp, prims in draw order) holds because each pixel belongs to exactly one
 * tile = one warp, and a warp serializes its prims. arg block: [0]=prim base,
 * [1]=texstate, [2]=omstate, [3]=num_prims, [4]=nx (tiles/row), [5]=num_tiles,
 * [6]=tile_logsize (reserved; matches the constant below), [7]=scissor left
 * (low 32) and right (high 32), [8]=scissor top and bottom. */
#define VP_SW_RAST_TILE_LOG  3u                                  /* 8x8 px tile  */
#define VP_SW_RAST_MAX_QUADS (1u << (2 * (VP_SW_RAST_TILE_LOG - 1)))/* (tile/2)^2 */
/* Quad-record widths, derived from the device ABI rather than copied from it:
 * both structs come from gfx_sw_abi.h, so a change there cannot silently
 * desynchronise the stride the emitter walks with. */
#define VP_RAST_QUAD_WORDS      ((unsigned)(sizeof(gfx_rast_quad_t) / 4))
#define VP_RAST_MSAA_QUAD_WORDS ((unsigned)(sizeof(gfx_rast_msaa_quad_t) / 4))
static_assert(VP_RAST_QUAD_WORDS == 13,
              "gfx_rast_quad_t width moved; the FF frag payload layout changed");
static_assert(VP_RAST_MSAA_QUAD_WORDS == 17,
              "gfx_rast_msaa_quad_t width moved; check the bcoord base word");

/* The emitter builds the call to the walk by hand -- it writes the LLVM
 * function type rather than calling the C declaration -- so nothing in the
 * compiler checks it against gfx_sw_abi.h, and a parameter list that grows on
 * the device side leaves the arguments shifted. The failure is silent: the walk
 * reads a scissor bound out of a pointer, rejects every sample, and the draw
 * renders black. Bind each declaration to the shape the emitter assumes, so the
 * next change over there is a build error here instead. */
typedef uint32_t (*vp_walk_fn)(const void *, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                               gfx_rast_quad_t *, uint32_t);
typedef uint32_t (*vp_walk_msaa_fn)(const void *, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t, gfx_rast_msaa_quad_t *, uint32_t);
static const vp_walk_fn      vp_walk_sig      = gfx_rast_walk_tile_sw;
static const vp_walk_msaa_fn vp_walk_msaa_sig = gfx_rast_walk_tile_msaa_sw;

static LLVMValueRef
emit_fs_wrapper_sw_raster(struct vp_tr *t, LLVMValueRef fs_main,
                          LLVMTypeRef fs_main_ty)
{
   LLVMTypeRef  p1[1] = { t->ptr };
   LLVMTypeRef  kty = LLVMFunctionType(LLVMVoidTypeInContext(t->ctx),
                                       p1, 1, false);
   LLVMValueRef fn  = LLVMAddFunction(t->mod, "kernel_main", kty);
   LLVMValueRef arg = LLVMGetParam(fn, 0);

   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t->ctx, fn, "entry");
   LLVMBasicBlockRef setup = LLVMAppendBasicBlockInContext(t->ctx, fn, "setup");
   LLVMBasicBlockRef ploop = LLVMAppendBasicBlockInContext(t->ctx, fn, "ploop");
   LLVMBasicBlockRef pbody = LLVMAppendBasicBlockInContext(t->ctx, fn, "pbody");
   LLVMBasicBlockRef qloop = LLVMAppendBasicBlockInContext(t->ctx, fn, "qloop");
   LLVMBasicBlockRef qchk  = LLVMAppendBasicBlockInContext(t->ctx, fn, "qchk");
   LLVMBasicBlockRef qbody = LLVMAppendBasicBlockInContext(t->ctx, fn, "qbody");
   LLVMBasicBlockRef qinc  = LLVMAppendBasicBlockInContext(t->ctx, fn, "qinc");
   LLVMBasicBlockRef pnext = LLVMAppendBasicBlockInContext(t->ctx, fn, "pnext");
   LLVMBasicBlockRef exit  = LLVMAppendBasicBlockInContext(t->ctx, fn, "exit");

   /* entry: read the arg block + per-lane scratch (counters/quads in allocas so
    * mem2reg promotes the loop induction; no hand-built phi). */
   LLVMPositionBuilderAtEnd(t->b, entry);
   LLVMValueRef prim_base = emit_arg_i32(t, arg, 0);
   t->fs_vary_base  = emit_arg_i32(t, arg, GFX_FS_ARG_VARY);
   t->fs_vsrec_base = emit_arg_i32(t, arg, GFX_FS_ARG_VSREC);
   t->fs_vstride    = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_VSTRIDE));
   t->fs_primrec_base   = emit_arg_i32(t, arg, GFX_FS_ARG_PRIMREC);
   t->fs_primrec_stride = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_PRIMSTRIDE));
   t->view_index = emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_VIEW));
   t->fs_layer_rows = (t->fs_ms_flags & VP_FS_LAYERED)
      ? emit_to_i32(t, emit_arg_i32(t, arg, GFX_FS_ARG_LAYER_ROWS)) : NULL;
   /* arg[1] = resident texstate for any textured draw (HW-tex reads logdim from
    * it for the mip LOD, SW sampler reads all of it); zero + unused if untextured. */
   LLVMValueRef texstate_ptr = LLVMBuildIntToPtr(t->b,
      emit_arg_i32(t, arg, 1), t->ptr, "texstate");
   LLVMValueRef omstate_ptr = LLVMConstNull(t->ptr);
   if (t->sw_om)
      omstate_ptr = LLVMBuildIntToPtr(t->b, emit_arg_i32(t, arg, 2), t->ptr, "omstate");
   emit_om_aperture_load(t, arg);
   emit_fs_draw_args(t, arg);
   /* Resident FS descriptor table (arg[GFX_FS_ARG_DESC]). */
   LLVMValueRef desc_ptr = LLVMBuildIntToPtr(t->b,
      emit_arg_i32(t, arg, GFX_FS_ARG_DESC), t->ptr, "desc");
   /* arg-block counts are i64 device words; narrow to i32 for the loop math. */
   /* arg[3] is the front-end meta buffer address; meta[0] is the kept-prim count
    * P (after clip + face cull), known only on-device. Load it so the walk covers
    * exactly the dense primbuf — a fully-culled draw yields P==0 (no stale walk). */
   LLVMValueRef meta_ptr  = LLVMBuildIntToPtr(t->b, emit_arg_i32(t, arg, 3),
                                              t->ptr, "meta");
   LLVMValueRef num_prims = LLVMBuildLoad2(t->b, t->i32, meta_ptr, "num_prims");
   LLVMValueRef nx        = emit_to_i32(t, emit_arg_i32(t, arg, 4));
   LLVMValueRef num_tiles = emit_to_i32(t, emit_arg_i32(t, arg, 5));
   LLVMValueRef scis_l, scis_r, scis_t, scis_b;
   emit_arg_pair(t, arg, 7, &scis_l, &scis_r);
   emit_arg_pair(t, arg, 8, &scis_t, &scis_b);

   /* Per-attachment colour state (arg[GFX_FS_ARG_MRT]) + a src_colors[]
    * scratch, read only for a >1-RT FS on the SW-OM path. */
   LLVMValueRef mrt_ptr = LLVMConstNull(t->ptr);
   LLVMValueRef mrt_colors_addr = LLVMConstNull(t->iptr);
   unsigned nrt = t->fs_num_color ? t->fs_num_color : 1;
   LLVMValueRef in_scr  = LLVMBuildAlloca(t->b, LLVMArrayType(t->i32, t->fs_in_words), "fs_in");
   LLVMValueRef out_scr = LLVMBuildAlloca(t->b,
      LLVMArrayType(t->i32, t->fs_out_words ? t->fs_out_words : 4), "fs_out");
   const bool dual_src = t->fs_src1_off >= 0;
   const bool ms_merge = t->fs_samples > 1;
   if (t->sw_om && (nrt > 1 || t->fs_wide_mask || dual_src || ms_merge)) {
      if (nrt > 1) {
         mrt_ptr = LLVMBuildIntToPtr(t->b, emit_arg_i32(t, arg, GFX_FS_ARG_MRT),
                                     t->ptr, "mrt");
      }
      /* A wide or multisample pass hands the merger four lanes per attachment,
       * a dual-source one four per source. */
      const unsigned col_words = dual_src ? 8u
                               : ((t->fs_wide_mask || ms_merge) ? nrt * 4u : nrt);
      LLVMValueRef col_scr = LLVMBuildAlloca(t->b,
         LLVMArrayType(t->i32, col_words), "fs_colors");
      mrt_colors_addr = LLVMBuildPtrToInt(t->b, col_scr, t->iptr, "");
   }
   /* Multisample quads carry per-sample coverage, so their record is wider and
    * the walk that fills it is a different entry point. Both are selected here,
    * once, from the variant's sample count -- a single-sample kernel keeps the
    * narrower per-lane quad buffer rather than paying for a field it cannot use. */
   const bool ms = t->fs_samples > 1;
   const unsigned quad_words = ms ? VP_RAST_MSAA_QUAD_WORDS : VP_RAST_QUAD_WORDS;
   LLVMValueRef quadbuf = LLVMBuildAlloca(t->b,
      LLVMArrayType(t->i32, VP_SW_RAST_MAX_QUADS * quad_words), "quads");
   /* A draw rasterized single-sampled on a multisample target (Bresenham and
    * smooth lines) takes the single-sample walk: a pixel is covered when its
    * centre is, and then on every sample. The flag is per draw, so the choice
    * is uniform across the warp. */
   LLVMValueRef centre = NULL;
   if (ms) {
      centre = LLVMBuildICmp(t->b, LLVMIntNE,
         LLVMBuildAnd(t->b, t->fs_rast,
                      LLVMConstInt(t->i32, GFX_FS_RAST_CENTRE, false), ""),
         LLVMConstInt(t->i32, 0, false), "centre");
   }
   /* Entry-block slot: this wrapper shades inside a loop nest, and an alloca built
    * at the shade site would grow the stack once per quad. */
   LLVMValueRef live      = LLVMBuildAlloca(t->b, t->i32, "fs_live");
   t->depth_scr = LLVMBuildAlloca(t->b, LLVMArrayType(t->i32, 4), "fs_depth");
   LLVMValueRef pid_slot  = LLVMBuildAlloca(t->b, t->i32, "pid");
   LLVMValueRef base_slot = LLVMBuildAlloca(t->b, t->i32, "base");
   LLVMValueRef cnt_slot  = LLVMBuildAlloca(t->b, t->i32, "cnt");
   LLVMValueRef sample_slot = LLVMBuildAlloca(t->b, t->i32, "sample_k");
   LLVMValueRef in_addr   = LLVMBuildPtrToInt(t->b, in_scr,  t->iptr, "");
   LLVMValueRef out_addr  = LLVMBuildPtrToInt(t->b, out_scr, t->iptr, "");
   LLVMValueRef quad_base = LLVMBuildPtrToInt(t->b, quadbuf, t->iptr, "");

   /* tile id = blockIdx.x (one warp == one CTA == one tile, set by the launch
    * geometry); lane = threadIdx.x (0..NT-1); NT = blockDim.x. tile_idx is
    * UNIFORM across the warp, so the bounds branch is uniform — no divergence. */
   LLVMValueRef tile_idx = emit_csr_read(t, VX_CSR_CTA_BLOCK_ID_X, "tile_idx");
   LLVMValueRef lane     = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "lane");
   LLVMValueRef ntv      = emit_csr_read(t, VX_CSR_CTA_BLOCK_DIM_X, "nt");
   LLVMBuildCondBr(t->b,
      LLVMBuildICmp(t->b, LLVMIntULT, tile_idx, num_tiles, ""), setup, exit);

   /* setup: tile origin in pixels, then start the prim walk at pid 0. */
   LLVMPositionBuilderAtEnd(t->b, setup);
   LLVMValueRef logc = LLVMConstInt(t->i32, VP_SW_RAST_TILE_LOG, false);
   LLVMValueRef tx = LLVMBuildShl(t->b,
      LLVMBuildURem(t->b, tile_idx, nx, ""), logc, "tx");
   LLVMValueRef ty = LLVMBuildShl(t->b,
      LLVMBuildUDiv(t->b, tile_idx, nx, ""), logc, "ty");
   LLVMBuildStore(t->b, LLVMConstInt(t->i32, 0, false), pid_slot);
   LLVMBuildBr(t->b, ploop);

   /* ploop: for each primitive in draw order (uniform: num_prims is warp-wide). */
   LLVMPositionBuilderAtEnd(t->b, ploop);
   LLVMValueRef pid = LLVMBuildLoad2(t->b, t->i32, pid_slot, "pid.v");
   LLVMBuildCondBr(t->b,
      LLVMBuildICmp(t->b, LLVMIntULT, pid, num_prims, ""), pbody, exit);

   /* pbody: every lane walks this prim over the SAME tile — identical args →
    * identical control flow, so the call is uniform across the warp (no divergent
    * recursion/loops). Each lane fills its own quad buffer; the lanes then split
    * the quad list below. (Redundant walk; a shared-memory single walk is the perf
    * follow-up.) */
   LLVMPositionBuilderAtEnd(t->b, pbody);
   LLVMValueRef poff = LLVMBuildMul(t->b, pid,
      LLVMConstInt(t->i32, VP_RAST_PRIM_STRIDE, false), "");
   LLVMValueRef prim = LLVMBuildAdd(t->b, prim_base, vp_to_iptr(t, poff), "prim");
   LLVMValueRef vary = emit_vary_rec(t, pid);
   /* The walk confines coverage to the draw's scissor rect, which has a
    * non-zero origin whenever the app scissors a sub-rectangle. */
   LLVMTypeRef wparams[11] = { t->ptr, t->i32, t->i32, t->i32, t->i32,
                               t->i32, t->i32, t->i32, t->i32, t->ptr, t->i32 };
   LLVMTypeRef wty = LLVMFunctionType(t->i32, wparams, 11, false);
   LLVMValueRef wargs[11] = {
      LLVMBuildIntToPtr(t->b, prim, t->ptr, "primp"), pid, tx, ty, logc,
      scis_l, scis_t, scis_r, scis_b,
      quadbuf, LLVMConstInt(t->i32, VP_SW_RAST_MAX_QUADS, false) };
   LLVMValueRef wfn = LLVMGetNamedFunction(t->mod, "gfx_rast_walk_tile_sw");
   if (!wfn)
      wfn = vp_lib_fn(t, "gfx_rast_walk_tile_sw", wty);
   if (ms) {
      LLVMBasicBlockRef bb_one = LLVMAppendBasicBlockInContext(t->ctx, fn, "walk1");
      LLVMBasicBlockRef bb_ms  = LLVMAppendBasicBlockInContext(t->ctx, fn, "walkms");
      LLVMBasicBlockRef bb_wj  = LLVMAppendBasicBlockInContext(t->ctx, fn, "walkj");
      LLVMBuildCondBr(t->b, centre, bb_one, bb_ms);
      LLVMPositionBuilderAtEnd(t->b, bb_one);
      LLVMBuildStore(t->b, LLVMBuildCall2(t->b, wty, wfn, wargs, 11, ""), cnt_slot);
      LLVMBuildBr(t->b, bb_wj);
      LLVMPositionBuilderAtEnd(t->b, bb_ms);
      LLVMValueRef mfn = LLVMGetNamedFunction(t->mod, "gfx_rast_walk_tile_msaa_sw");
      if (!mfn)
         mfn = vp_lib_fn(t, "gfx_rast_walk_tile_msaa_sw", wty);
      LLVMBuildStore(t->b, LLVMBuildCall2(t->b, wty, mfn, wargs, 11, ""), cnt_slot);
      LLVMBuildBr(t->b, bb_wj);
      LLVMPositionBuilderAtEnd(t->b, bb_wj);
   } else {
      LLVMBuildStore(t->b, LLVMBuildCall2(t->b, wty, wfn, wargs, 11, "cnt"),
                     cnt_slot);
   }
   /* One lane is one pixel, so a quad is four ADJACENT lanes: lane L takes corner
    * L&3 of quad L>>2, and the warp holds NT/4 quads at a time. */
   LLVMBuildStore(t->b,
      LLVMBuildLShr(t->b, lane, LLVMConstInt(t->i32, 2, false), ""), base_slot);
   LLVMValueRef sub = LLVMBuildAnd(t->b, lane,
      LLVMConstInt(t->i32, VX_FRAG_QUAD_LANES - 1, false), "sub");
   /* NT/4 quads per warp. Clamp to >=1: a warp narrower than a quad group cannot
    * honour the lane law anyway, and a zero stride would spin qloop forever. */
   LLVMValueRef qstride_raw = LLVMBuildLShr(t->b, ntv,
      LLVMConstInt(t->i32, 2, false), "");
   LLVMValueRef qstride = LLVMBuildSelect(t->b,
      LLVMBuildICmp(t->b, LLVMIntEQ, qstride_raw,
         LLVMConstInt(t->i32, 0, false), ""),
      LLVMConstInt(t->i32, 1, false), qstride_raw, "qstride");
   LLVMBuildBr(t->b, qloop);

   /* qloop: split the tile's covered quads across the warp's quad groups. The loop
    * is UNIFORM — every lane steps base by NT/4 until base >= MAX, the same trip
    * count for all lanes (MAX is a constant) — so reconvergence is trivial. Quad
    * group G handles quads G, G+NT/4, G+2*NT/4, … */
   LLVMPositionBuilderAtEnd(t->b, qloop);
   LLVMValueRef base = LLVMBuildLoad2(t->b, t->i32, base_slot, "base.v");
   LLVMBuildCondBr(t->b,
      LLVMBuildICmp(t->b, LLVMIntULT, base,
         LLVMConstInt(t->i32, VP_SW_RAST_MAX_QUADS, false), ""), qchk, pnext);

   /* qchk: shade this group's slot only if it holds a real quad (base < cnt). A
    * divergent *if* (not a loop), uniform within a quad group — so the four lanes
    * of a quad stay in lockstep and a cross-lane derivative still reads its true
    * neighbour. */
   LLVMPositionBuilderAtEnd(t->b, qchk);
   LLVMValueRef cntv = LLVMBuildLoad2(t->b, t->i32, cnt_slot, "cnt.v");
   LLVMBuildCondBr(t->b,
      LLVMBuildICmp(t->b, LLVMIntULT, base, cntv, ""), qbody, qinc);

   /* qbody: shade this lane's corner of quad #base. Every lane walked the same
    * prim over the same tile, so the four lanes of a group read identical quad
    * buffers — the split is over corners, not over data. */
   LLVMPositionBuilderAtEnd(t->b, qbody);
   LLVMValueRef qbytes = LLVMConstInt(t->i32, quad_words * 4, false);
   if (ms) {
      qbytes = LLVMBuildSelect(t->b, centre,
         LLVMConstInt(t->i32, VP_RAST_QUAD_WORDS * 4, false), qbytes, "qbytes");
   }
   LLVMValueRef qoff = LLVMBuildMul(t->b, base, qbytes, "");
   LLVMValueRef quad_addr = LLVMBuildAdd(t->b, quad_base, vp_to_iptr(t, qoff), "quad");
   LLVMValueRef pos_mask = emit_load_i32(t, quad_addr);

   /* pos_mask: mask@[3:0], qx@[4+:DIM-1], qy@[4+DIM-1+:DIM-1]. This lane's pixel is
    * px=(qx<<1)|(sub&1), py=(qy<<1)|(sub>>1), covered = mask[sub].
    *
    * The position fields decode identically in both records, but the coverage
    * nibble does NOT: rast_emit_quad_msaa builds pos_mask from the quad position
    * alone and leaves [3:0] zero, because multisample coverage is "any sample
    * inside" and cannot be expressed as one bit per pixel. Reading it there would
    * mask every fragment off and render an empty image with no diagnostic, so the
    * multisample coverage comes from sample_masks[sub] instead. */
   const uint32_t dim_mask = (1u << (VX_RASTER_DIM_BITS - 1)) - 1;
   LLVMValueRef one = LLVMConstInt(t->i32, 1, false);
   LLVMValueRef qx = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, pos_mask, LLVMConstInt(t->i32, 4, false), ""),
      LLVMConstInt(t->i32, dim_mask, false), "qx");
   LLVMValueRef qy = LLVMBuildAnd(t->b,
      LLVMBuildLShr(t->b, pos_mask,
         LLVMConstInt(t->i32, 4 + VX_RASTER_DIM_BITS - 1, false), ""),
      LLVMConstInt(t->i32, dim_mask, false), "qy");
   LLVMValueRef px = LLVMBuildOr(t->b, LLVMBuildShl(t->b, qx, one, ""),
      LLVMBuildAnd(t->b, sub, one, ""), "px");
   LLVMValueRef py = LLVMBuildOr(t->b, LLVMBuildShl(t->b, qy, one, ""),
      LLVMBuildLShr(t->b, sub, one, ""), "py");
   LLVMValueRef smask = NULL;
   LLVMValueRef cov;
   if (ms) {
      /* sample_masks[sub] at word 1+sub; covered = any sample of this corner.
       * A single-sample record has bcoords there instead, so its mask comes
       * from the centre bit. Both loads are in bounds of the quad buffer. */
      LLVMValueRef soff = LLVMBuildShl(t->b,
         LLVMBuildAdd(t->b, sub, one, ""),
         LLVMConstInt(t->i32, 2, false), "smoff");
      LLVMValueRef smask_ms = emit_load_i32(t,
         LLVMBuildAdd(t->b, quad_addr, vp_to_iptr(t, soff), ""));
      LLVMValueRef cbit = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, pos_mask, sub, ""), one, "");
      LLVMValueRef smask_one = LLVMBuildMul(t->b, cbit,
         LLVMConstInt(t->i32, (1u << t->fs_samples) - 1u, false), "");
      smask = LLVMBuildSelect(t->b, centre, smask_one, smask_ms, "smask");
      cov = LLVMBuildZExt(t->b,
         LLVMBuildICmp(t->b, LLVMIntNE, smask,
                       LLVMConstInt(t->i32, 0, false), ""), t->i32, "cov");
   } else {
      cov = LLVMBuildAnd(t->b,
         LLVMBuildLShr(t->b, pos_mask, sub, ""), one, "cov");
   }

   emit_shade_lane(t, fn, fs_main, fs_main_ty, prim, vary, in_scr, out_scr,
                   in_addr, out_addr, texstate_ptr, omstate_ptr, desc_ptr,
                   mrt_ptr, mrt_colors_addr, live, px, py, cov, smask, sample_slot);
   /* builder is now at emit_shade_pixel's trailing fall-through block. */
   LLVMBuildBr(t->b, qinc);

   /* qinc: advance by NT/4 (uniform stride) to this group's next quad. */
   LLVMPositionBuilderAtEnd(t->b, qinc);
   LLVMBuildStore(t->b, LLVMBuildAdd(t->b, base, qstride, ""), base_slot);
   LLVMBuildBr(t->b, qloop);

   /* pnext: advance to the next primitive. */
   LLVMPositionBuilderAtEnd(t->b, pnext);
   LLVMBuildStore(t->b,
      LLVMBuildAdd(t->b, pid, LLVMConstInt(t->i32, 1, false), ""), pid_slot);
   LLVMBuildBr(t->b, ploop);

   LLVMPositionBuilderAtEnd(t->b, exit);
   LLVMBuildRetVoid(t->b);
   return fn;
}

/* Record padding: each record's writer stores 0 to the words no output covers,
 * so a 16-byte slot an output fills only in part leaves no hole in an L2 sector:
 * an L2 that allocates on a write miss refetches a partial sector from DRAM when
 * the record is read (by GEOM, or by the evaluation stage).
 * A vertex, evaluation or control-point record is padded before any store to it.
 * Mesh records and a control stage's patch record are padded by one invocation
 * while others store to them, unordered, so for those the cover must be exact:
 * a word marked uncovered that an output does write would read 0. */

/* The record vp_rec_cover describes: a vertex or evaluation record, or a
 * control stage's per-vertex one; a control stage's patch record; a mesh
 * vertex or primitive record. */
enum vp_pad_rec { VP_PAD_VERTEX, VP_PAD_PATCH, VP_PAD_MS_VERTEX, VP_PAD_MS_PRIM };

/* Mark, per slot, the 32-bit words the outputs of record `rec` cover.
 * A type other than 32-bit scalars, vectors and matrices covers its whole slots. */
static void
vp_rec_cover(const struct vp_tr *t, uint8_t *cover, unsigned nslots, enum vp_pad_rec rec)
{
   memset(cover, 0, nslots);
   for (unsigned i = 0; i < t->nvars; i++) {
      const nir_variable *var = t->vars[i].var;
      const int off = t->vars[i].out_off;
      if (var->data.mode != nir_var_shader_out || off < 0)
         continue;
      if (t->is_tcs && vp_ts_patch_var(var) != (rec == VP_PAD_PATCH))
         continue;
      const struct glsl_type *e = var->type;
      unsigned n;
      if (t->is_ms) {
         if (vp_ms_out_class(var) != (rec == VP_PAD_MS_PRIM ? VP_MS_PRIM : VP_MS_VERTEX))
            continue;
         if (glsl_type_is_array(e))
            e = glsl_get_array_element(e);
         n = ms_out_nslots(var);
      } else {
         if (vp_ts_arrayed(t, var))
            e = glsl_get_array_element(e);
         n = vp_out_nslots(t, var);
      }
      const unsigned s0 = (unsigned)off / 16u, c0 = ((unsigned)off % 16u) / 4u;
      if (var->data.compact) {
         const unsigned len = glsl_get_length(e);
         for (unsigned k = 0; k < len; k++) {
            const unsigned s = s0 + (c0 + k) / 4u;
            if (s < nslots)
               cover[s] |= 1u << ((c0 + k) % 4u);
         }
         continue;
      }
      const struct glsl_type *b = glsl_without_array(e);
      uint8_t m = 0xf;
      if ((glsl_type_is_vector_or_scalar(b) || glsl_type_is_matrix(b)) &&
          glsl_get_bit_size(b) == 32) {
         const unsigned w = MIN2(glsl_get_vector_elements(b), 4u - c0);
         m = (uint8_t)(((1u << w) - 1u) << c0);
      }
      for (unsigned k = 0; k < n; k++)
         if (s0 + k < nslots)
            cover[s0 + k] |= m;
   }
}

/* Store 0 to the words of the record at `rec` that `cover` leaves out. */
static void
vp_rec_pad(struct vp_tr *t, LLVMValueRef rec, const uint8_t *cover, unsigned nslots)
{
   LLVMValueRef zero = LLVMConstInt(t->i32, 0, false);
   for (unsigned s = 0; s < nslots; s++)
      for (unsigned c = 0; c < 4; c++)
         if (!(cover[s] & (1u << c)))
            emit_store_i32(t, addk(t, rec, 16u * s + 4u * c), zero);
}

/* At the head of the body, past the prologue's early exits: a vertex or
 * evaluation invocation pads its record, a control invocation its control-point
 * record, and a control stage's invocation 0 also its patch's record. */
static void
vp_emit_rec_pad(struct vp_tr *t)
{
   uint8_t cover[VP_VS_MAX_SLOTS];
   if (!t->ok || !(t->is_vs || t->is_tes || t->is_tcs) || !t->out_stride)
      return;
   const unsigned nslots = MIN2(t->out_stride / 16u, VP_VS_MAX_SLOTS);
   LLVMValueRef rec;
   if (t->is_tcs) {
      assert(t->ts_cp_base && t->ts_inv && t->ts_patch_rec);
      rec = LLVMBuildAdd(t->b, t->ts_cp_base,
         LLVMBuildMul(t->b, vp_to_iptr(t, t->ts_inv), vp_iptr_const(t, t->out_stride), ""),
         "tcspad");
   } else {
      assert(t->out_base && t->vraw);
      rec = LLVMBuildAdd(t->b, t->out_base,
         LLVMBuildMul(t->b, vp_to_iptr(t, t->vraw), vp_iptr_const(t, t->out_stride), ""),
         "vspad");
   }
   vp_rec_cover(t, cover, nslots, VP_PAD_VERTEX);
   vp_rec_pad(t, rec, cover, nslots);
   if (!t->is_tcs || !t->tcs_info)
      return;
   const unsigned pslots = MIN2(t->tcs_info->patch_stride / 16u, VP_VS_MAX_SLOTS);
   vp_rec_cover(t, cover, pslots, VP_PAD_PATCH);
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef pad_bb = LLVMAppendBasicBlockInContext(t->ctx, fn, "tcs_patch_pad");
   LLVMBasicBlockRef end_bb = LLVMAppendBasicBlockInContext(t->ctx, fn, "tcs_patch_pad_end");
   LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntEQ, t->ts_inv,
                                       LLVMConstInt(t->i32, 0, false), ""), pad_bb, end_bb);
   LLVMPositionBuilderAtEnd(t->b, pad_bb);
   vp_rec_pad(t, t->ts_patch_rec, cover, pslots);
   LLVMBuildBr(t->b, end_bb);
   LLVMPositionBuilderAtEnd(t->b, end_bb);
}

/* SetMeshOutputsEXT: the workgroup's invocations pad the `vcount` vertex and
 * `pcount` primitive records it emits (each clamped to its declared maximum),
 * invocation i taking records i, i + the workgroup size, ... The workgroup's
 * counts are its first invocation's; each invocation pads with its own, so
 * counts that differ only pad fewer or more records, inside the slot. */
static void
vp_emit_ms_rec_pad(struct vp_tr *t, LLVMValueRef vcount, LLVMValueRef pcount)
{
   uint8_t cover[VP_VS_MAX_SLOTS];
   const struct vp_mesh_info *mi = t->ms_info;
   if (!t->ok || !mi || !t->ms_vrec)
      return;
   const unsigned nthreads =
      MAX2(mi->block[0], 1u) * MAX2(mi->block[1], 1u) * MAX2(mi->block[2], 1u);
   const struct { enum vp_pad_rec rec; unsigned stride, max; LLVMValueRef base, count; } recs[2] = {
      { VP_PAD_MS_VERTEX, t->out_stride, mi->max_vertices, t->ms_vrec, vcount },
      { VP_PAD_MS_PRIM, mi->prim_stride, mi->max_prims, t->ms_prec, pcount },
   };
   LLVMValueRef tid = emit_csr_read(t, VX_CSR_CTA_THREAD_ID_X, "padtid");
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   for (unsigned r = 0; r < 2; r++) {
      if (!recs[r].stride || !recs[r].max || !recs[r].base)
         continue;
      const unsigned nslots = MIN2(recs[r].stride / 16u, VP_VS_MAX_SLOTS);
      vp_rec_cover(t, cover, nslots, recs[r].rec);
      bool any = false;
      for (unsigned s = 0; s < nslots; s++)
         any |= cover[s] != 0xf;
      if (!any)
         continue;
      LLVMValueRef maxv = LLVMConstInt(t->i32, recs[r].max, false);
      LLVMValueRef n = LLVMBuildSelect(t->b,
         LLVMBuildICmp(t->b, LLVMIntULT, recs[r].count, maxv, ""), recs[r].count, maxv, "padn");
      LLVMBasicBlockRef pre = LLVMGetInsertBlock(t->b);
      LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(t->ctx, fn, "ms_pad");
      LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(t->ctx, fn, "ms_pad_rec");
      LLVMBasicBlockRef done = LLVMAppendBasicBlockInContext(t->ctx, fn, "ms_pad_end");
      LLVMBuildBr(t->b, head);
      LLVMPositionBuilderAtEnd(t->b, head);
      LLVMValueRef i = LLVMBuildPhi(t->b, t->i32, "padi");
      LLVMBuildCondBr(t->b, LLVMBuildICmp(t->b, LLVMIntULT, i, n, ""), body, done);
      LLVMPositionBuilderAtEnd(t->b, body);
      vp_rec_pad(t, LLVMBuildAdd(t->b, recs[r].base,
         LLVMBuildMul(t->b, vp_to_iptr(t, i), vp_iptr_const(t, recs[r].stride), ""), "mspad"),
         cover, nslots);
      LLVMValueRef inext = LLVMBuildAdd(t->b, i, LLVMConstInt(t->i32, nthreads, false), "");
      LLVMBasicBlockRef body_end = LLVMGetInsertBlock(t->b);
      LLVMBuildBr(t->b, head);
      LLVMValueRef inc_v[2] = { tid, inext };
      LLVMBasicBlockRef inc_b[2] = { pre, body_end };
      LLVMAddIncoming(i, inc_v, inc_b, 2);
      LLVMPositionBuilderAtEnd(t->b, done);
   }
}

static bool
vp_nir_has_intrinsic(nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               return true;
         }
      }
   }
   return false;
}

/* The texture classes vp_nir_to_llvm_keyed compiles for, handed to the
 * translation of the calling thread (its many entry points share one impl). */
static thread_local const struct vp_tex_keys *vp_tr_tex_keys;
static thread_local bool vp_tr_tex_key_check;
static thread_local bool vp_tr_plain;

static bool
vp_nir_to_llvm_impl(struct nir_shader *nir, char **out_ir,
                    struct vp_vs_layout *out_vs,
                    const struct vp_sw_routing *routing,
                    unsigned samples, uint8_t bgra_mask, uint8_t wide_mask,
                    uint8_t srgb_mask, const uint8_t *int_fmt, unsigned zfmt,
                    unsigned ms_flags, const struct vp_vs_fetch_key *vs_fetch,
                    bool device_scratch, struct vp_gs_info *gs_info,
                    struct vp_tcs_info *tcs_info, struct vp_tes_info *tes_info,
                    struct vp_mesh_info *ms_info, unsigned color_limit)
{
   if (out_ir)
      *out_ir = NULL;
   if (out_vs)
      memset(out_vs, 0, sizeof *out_vs);
   if (!nir)
      return false;

   if (getenv("VORTEXPIPE_DEBUG_NIR")) {
      fprintf(stderr, "=== vortexpipe: lavapipe-lowered NIR ===\n");
      nir_print_shader(nir, stderr);
      fprintf(stderr, "=== end NIR ===\n");
   }

   /* A descriptor the scan could not record is a descriptor the relocation
    * never rewrites, leaving the device to dereference a host address. That is
    * a host-side array bound, invisible to everything else here, so it is
    * turned into an ordinary translation failure: the shader falls back to
    * llvmpipe, which has no such limit. Refused before the module is built,
    * since nothing downstream can change the answer -- but after the NIR dump
    * above, so the shader that tripped it can still be looked at. */
   if (vp_descriptors_overflow(nir)) {
      mesa_logw("vortexpipe: shader touches more than %u distinct descriptors, "
                "which is more than the relocation can carry", VP_MAX_DESCS);
      return false;
   }

   /* lavapipe numbers a descriptor set's constant buffer set+1, without
    * compacting, so the highest index a shader reaches says which set it needs
    * and the bound to compare it against is whatever that stage can address. */
   const unsigned max_cbuf = vp_descriptors_max_cbuf(nir);

   if (max_cbuf >= GFX_FS_DESC_SLOTS) {
      /* Every stage reads its blob bases from a resident table of
       * GFX_FS_DESC_SLOTS entries, indexed by the shader with no bound
       * check of its own -- an index past the end is loaded as readily as one
       * inside, and whatever follows the table is dereferenced as a
       * constant-buffer base. The host side is sized to match and simply never
       * records that buffer, so nothing downstream notices either. */
      mesa_logw("vortexpipe: shader reaches constant buffer %u, past the "
                "%u-entry descriptor table", max_cbuf,
                (unsigned)GFX_FS_DESC_SLOTS);
      return false;
   }

   struct vp_tr t = {0};
   t.tex_keys = vp_tr_tex_keys;
   t.tex_key_check = vp_tr_tex_key_check;
   /* A non-fragment graphics stage samples in descriptor mode, where a
    * software route is a branch in the shader (a fragment shader's route is
    * chosen per draw): plain, as a compute kernel that may take one. */
   t.plain = vp_tr_plain ||
             (nir->info.stage != MESA_SHADER_FRAGMENT &&
              !gl_shader_stage_is_compute(nir->info.stage) && vp_nir_uses_tex(nir));
   t.tfu = vp_compile_tfu() &&
           !(nir->info.float_controls_execution_mode & FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   t.tfu_div = t.tfu && vp_compile_tfu_div();
   t.tfu_rsq = t.tfu && vp_compile_tfu_rsq();
   t.fs_color_limit = (color_limit == 0 || color_limit > GFX_OM_MAX_RT) ? GFX_OM_MAX_RT
                                                                        : color_limit;
   t.ok    = true;
   t.is_vs = (nir->info.stage == MESA_SHADER_VERTEX);
   t.is_fs = (nir->info.stage == MESA_SHADER_FRAGMENT);
   t.is_gs = (nir->info.stage == MESA_SHADER_GEOMETRY);
   t.is_tcs = (nir->info.stage == MESA_SHADER_TESS_CTRL);
   t.is_tes = (nir->info.stage == MESA_SHADER_TESS_EVAL);
   t.xfb_info = nir->xfb_info;
   if ((t.is_gs && !gs_info) || (t.is_tcs && !tcs_info) || (t.is_tes && !tes_info))
      return false;
   t.gs_info = t.is_gs ? gs_info : NULL;
   t.tcs_info = t.is_tcs ? tcs_info : NULL;
   t.tes_info = t.is_tes ? tes_info : NULL;
   t.in_flags = t.is_gs ? &gs_info->inputs : t.is_tcs ? &tcs_info->inputs
              : t.is_tes ? &tes_info->inputs : NULL;
   t.is_ts = (nir->info.stage == MESA_SHADER_TASK);
   t.is_ms = (nir->info.stage == MESA_SHADER_MESH);
   if ((t.is_ts || t.is_ms) && !ms_info)
      return false;
   t.ms_info = (t.is_ts || t.is_ms) ? ms_info : NULL;
   t.ms_quads = (t.is_ts || t.is_ms) && nir->info.derivative_group == DERIVATIVE_GROUP_QUADS;
   t.derivs = t.is_fs ||
              ((t.is_ts || t.is_ms) && nir->info.derivative_group != DERIVATIVE_GROUP_NONE);
   t.wg_pack = !device_scratch && vp_nir_wg_packable(nir);
   t.vs_fetch = t.is_vs ? vs_fetch : NULL;
   /* Per-unit SW routing (FS only). */
   t.sw_tex    = (t.is_fs && routing && routing->sw_tex);
   t.sw_om     = (t.is_fs && routing && routing->sw_om);
   t.sw_raster = (t.is_fs && routing && routing->sw_raster);
   t.tex_wide  = (t.is_fs && routing && routing->tex_wide);
   t.tex_read_mask = 0xfu;
   if (t.is_fs) {
      const int stages = vp_nir_fs_tex_stages(nir, t.tex_stage_cbuf, t.tex_stage_off,
                                              t.tex_stage_smp_cbuf, t.tex_stage_smp_off);
      t.fs_bindless_tex = stages < 0;
      t.num_tex_stages = stages > 0 ? (unsigned)stages : 0u;
   }
   t.num_tex_pairs = vp_nir_tex_pairs(nir, &t.tex_pairs);
   if (t.num_tex_pairs < 0) {
      mesa_logw("vortexpipe: out of memory for the (texture, sampler) pairs");
      VP_FAIL(&t);
   }
   t.num_tex_partners = vp_nir_tex_partners(nir, t.tex_partners, VP_MAX_TEX_PARTNERS);
   if (t.num_tex_partners < 0) {
      mesa_logw("vortexpipe: a texture and a separate sampler both indexed at run "
                "time, or more than %u fixed partners", VP_MAX_TEX_PARTNERS);
      VP_FAIL(&t);
   }
   /* Samples per pixel this kernel is built for. Above 1 the merge is per-sample
    * and the coverage the rasterizer hands over is a sample mask rather than a
    * single bit, so it changes what is emitted, not just what is passed in. */
   t.fs_samples = (t.is_fs && samples > 1) ? samples : 1u;
   t.fs_ms_flags = t.is_fs ? ms_flags : 0u;
   /* Colour attachment channel order, one bit per render target. The wrapper
    * stores each merged pixel as a word and nothing downstream reinterprets it,
    * so the order the shader packs is the order that reaches memory -- and the
    * targets of one draw need not agree, so this is a mask. */
   t.fs_bgra_mask = t.is_fs ? bgra_mask : 0u;
   t.fs_wide_mask = (t.is_fs && routing && routing->sw_om) ? wide_mask : 0u;
   /* The software merger encodes an sRGB target itself, from the packed word. */
   t.fs_srgb_mask = (t.is_fs && !(routing && routing->sw_om)) ? srgb_mask : 0u;
   for (unsigned i = 0; i < GFX_OM_MAX_RT; i++)
      t.fs_int_fmt[i] = (t.is_fs && int_fmt && !(routing && routing->sw_om)) ? int_fmt[i] : 0u;
   t.fs_zfmt = t.is_fs ? zfmt : VP_FS_Z_UNORM24;
   t.fs_early_tests = t.is_fs && nir->info.fs.early_fragment_tests;
   t.fs_post_depth_coverage = t.fs_early_tests && nir->info.fs.post_depth_coverage;
   t.ctx   = LLVMContextCreate();
   t.mod   = LLVMModuleCreateWithNameInContext("vortex_shader", t.ctx);
   LLVMSetTarget(t.mod, vp_target_triple());
   LLVMSetDataLayout(t.mod, vp_target_datalayout());
   t.b   = LLVMCreateBuilderInContext(t.ctx);
   t.i8  = LLVMInt8TypeInContext(t.ctx);
   t.i32 = LLVMInt32TypeInContext(t.ctx);
   t.i64 = LLVMInt64TypeInContext(t.ctx);
   /* Pointer-sized int -- matches the module's target datalayout above. */
   t.iptr = vp_xlen_is_64() ? t.i64 : t.i32;
   t.f32 = LLVMFloatTypeInContext(t.ctx);
   t.f64 = LLVMDoubleTypeInContext(t.ctx);
   t.ptr = LLVMPointerTypeInContext(t.ctx, 0);

   /* The function the NIR body is walked into. Compute and vertex
    * shaders ARE kernel_main; a fragment shader is fs_main(in,out) --
    * emit_fs_wrapper then builds the kernel_main that drives it -- and an
    * evaluation shader is tes_point(arg, point), which emit_tes_wrapper's
    * kernel_main strides over the batch's points. The KMU startup
    * (vx_start.S in libvortex2.a) calls `kernel_main`. */
   LLVMValueRef fn;
   LLVMTypeRef  tes_point_ty = NULL;
   LLVMTypeRef  fs_main_ty = NULL;
   if (t.is_fs) {
      /* fs_main(varyings_in, colour_out, texstate_table, desc_table, live). The 3rd
       * param carries the resident gfx_sw_texstate_t[] for the SW sampler
       * (null on the all-HW path); the 4th is the resident FS descriptor
       * table (i64[] of constant-buffer base addresses) that load_ubo /
       * load_push_constant / load_ssbo read (null when the FS is descriptor-free,
       * in which case those intrinsics are never emitted); the 5th is the
       * discard/demote flag the wrapper folds into coverage. */
      LLVMTypeRef p5[5] = { t.ptr, t.ptr, t.ptr, t.ptr, t.ptr };
      fs_main_ty = LLVMFunctionType(LLVMVoidTypeInContext(t.ctx),
                                    p5, 5, false);
      fn = LLVMAddFunction(t.mod, "fs_main", fs_main_ty);
      LLVMSetLinkage(fn, LLVMInternalLinkage);
      t.fs_live = LLVMGetParam(fn, 4);
   } else if (t.is_tes) {
      LLVMTypeRef p2[2] = { t.ptr, t.i32 };
      tes_point_ty = LLVMFunctionType(LLVMVoidTypeInContext(t.ctx), p2, 2, false);
      fn = LLVMAddFunction(t.mod, "tes_point", tes_point_ty);
      LLVMSetLinkage(fn, LLVMInternalLinkage);
      t.arg = LLVMGetParam(fn, 0);
      LLVMSetValueName2(t.arg, "arg", 3);
   } else {
      LLVMTypeRef p1[1] = { t.ptr };
      LLVMTypeRef kty = LLVMFunctionType(LLVMVoidTypeInContext(t.ctx),
                                         p1, 1, false);
      /* A task or mesh shader is the body its stage kernel calls per
       * workgroup, its parameter that workgroup's gfx_mesh_wg_t. */
      fn = LLVMAddFunction(t.mod, t.is_ts ? GFX_TASK_ENTRY : t.is_ms ? GFX_MESH_ENTRY
                                                                     : "kernel_main", kty);
      t.arg = LLVMGetParam(fn, 0);
      LLVMSetValueName2(t.arg, "arg", 3);
   }

   LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(t.ctx, fn, "entry");
   LLVMPositionBuilderAtEnd(t.b, entry);
   t.entry = entry;
   if (t.is_fs)
      t.fs_live0 = LLVMBuildLoad2(t.b, t.i32, t.fs_live, "live0");
   t.scratch_size = nir->scratch_size;
   t.scratch_device = device_scratch && t.arg;

   /* Where a discarded fragment's stores go to die. Sized for the widest store the
    * translator emits (4 components x 8 bytes), so a retargeted vec4 stays inside
    * it. Never read back. */
   if (t.is_fs) {
      LLVMValueRef sink = LLVMBuildAlloca(t.b, LLVMArrayType(t.i32, 8),
                                          "discard_sink");
      /* Blinded: the sink is never read, so an optimizer that can still see the
       * alloca proves a store to it dead and rewrites the branchless address
       * select into a conditional store. That branch tests a per-lane predicate,
       * and the warp takes or skips it as one -- so a single suppressed lane
       * suppresses its neighbours' stores too. The address has to stay an
       * address for the store to remain unconditional. */
      t.fs_sink = emit_opaque(&t, LLVMBuildPtrToInt(t.b, sink, t.iptr, ""));
   }

   /* Vertex-shader prologue: assign output slots, then read the
    * vertex id and the output-buffer base from %arg[0]. */
   if (t.is_vs) {
      vs_scan_outputs(&t, nir, out_vs);
      if (out_vs)
         out_vs->needs_vertex_input = (nir->info.inputs_read != 0);
      /* Global vertex id = blockIdx.x × blockDim.x + threadIdx.x.
       * Pre-fix this read only THREAD_ID_X, which made sense when
       * vp_launch_vs ran a single CTA whose block_dim covered every
       * vertex. The driver now uses grid_x × block_x to fill warps
       * AND spread CTAs across cores; the kernel must compute the
       * global id to match. Out-of-bounds vids (trailing CTA's
       * unused threads, when vertex_count isn't a multiple of
       * block_dim) write into the padded device output buffer; the
       * host read-back stops at the real vertex_count so the slack
       * never leaves the device. */
      LLVMValueRef vid_block_id  = emit_csr_read(&t, VX_CSR_CTA_BLOCK_ID_X, "bid");
      LLVMValueRef vid_block_dim = emit_csr_read(&t, VX_CSR_CTA_BLOCK_DIM_X, "bdim");
      LLVMValueRef vid_thread_id = emit_csr_read(&t, VX_CSR_CTA_THREAD_ID_X, "tid");
      t.vid = LLVMBuildAdd(t.b,
                LLVMBuildMul(t.b, vid_block_id, vid_block_dim, "blkofs"),
                vid_thread_id, "vid");
      /* Stop the threads the padding created, before anything they would touch.
       * The padded output slots are harmless -- the buffer is sized for them and
       * the host stops reading at the real count -- but the index-buffer load
       * below and any store the shader itself performs are addressed by the
       * vertex id, and for a thread past the end both land outside the draw. */
      LLVMValueRef vcnt_idx = LLVMConstInt(t.i32, VP_ARG_VS_COUNT, false);
      LLVMValueRef vcnt_p   = LLVMBuildGEP2(t.b, t.i64, t.arg, &vcnt_idx, 1, "");
      LLVMValueRef vcnt64   = LLVMBuildLoad2(t.b, t.i64, vcnt_p, "vcount64");
      LLVMValueRef vcnt     = LLVMBuildTrunc(t.b, vcnt64, t.i32, "vcount");
      if (t.vs_fetch && t.vs_fetch->count_addr) {
         /* The count the device worked out before this launch. */
         LLVMValueRef ca = (t.iptr == t.i64) ? vcnt64 : LLVMBuildTrunc(t.b, vcnt64, t.iptr, "");
         LLVMValueRef cp = LLVMBuildIntToPtr(t.b, ca, t.ptr, "vcount_addr");
         LLVMValueRef ld = LLVMBuildLoad2(t.b, t.i32, cp, "vcount_dev");
         LLVMSetVolatile(ld, true);
         vcnt = ld;
      }
      LLVMValueRef in_draw  = LLVMBuildICmp(t.b, LLVMIntULT, t.vid, vcnt,
                                            "vs_in_draw");
      LLVMBasicBlockRef vs_go_bb  =
         LLVMAppendBasicBlockInContext(t.ctx, fn, "vs_go");
      LLVMBasicBlockRef vs_end_bb =
         LLVMAppendBasicBlockInContext(t.ctx, fn, "vs_end");
      LLVMBuildCondBr(t.b, in_draw, vs_go_bb, vs_end_bb);
      LLVMPositionBuilderAtEnd(t.b, vs_end_bb);
      LLVMBuildRetVoid(t.b);
      LLVMPositionBuilderAtEnd(t.b, vs_go_bb);
      /* %arg[0] / %arg[1] are i64 device addresses from the host runtime.
       * On rv64 the device stack base is 0x1FFFF0000 (33-bit), so we keep
       * iptr width: cast the i64 down only on rv32. */
      LLVMValueRef ob64 = LLVMBuildLoad2(t.b, t.i64, t.arg, "outbase64");
      t.out_base = (t.iptr == t.i64) ? ob64
                                     : LLVMBuildTrunc(t.b, ob64, t.i32, "outbase");
      /* arg slot 1: the vertex-attribute table (vp_launch_vs) -- 0 for
       * a self-contained VS that fetches no vertex-buffer inputs. */
      LLVMValueRef one = LLVMConstInt(t.i32, 1, false);
      LLVMValueRef atp = LLVMBuildGEP2(t.b, t.i64, t.arg, &one, 1, "");
      LLVMValueRef at64 = LLVMBuildLoad2(t.b, t.i64, atp, "attrtab64");
      t.attr_table = (t.iptr == t.i64) ? at64
                                       : LLVMBuildTrunc(t.b, at64, t.i32, "attrtab");
      /* arg slot 2: the draw's input assembly (gfx_ia_t), or 0 for a list
       * draw without an index buffer. The vertex that drives gl_VertexIndex AND
       * vertex-attribute fetch is the one it places at the thread's corner of
       * its primitive, read from the application's index buffer; without one
       * it is the sequential global id, byte-identical to the prior ABI. */
      LLVMValueRef two   = LLVMConstInt(t.i32, 2, false);
      LLVMValueRef iap   = LLVMBuildGEP2(t.b, t.i64, t.arg, &two, 1, "");
      LLVMValueRef ia64  = LLVMBuildLoad2(t.b, t.i64, iap, "ia64");
      t.ia_desc = (t.iptr == t.i64) ? ia64 : LLVMBuildTrunc(t.b, ia64, t.i32, "ia");
      /* Instancing: arg slot 3 = verts-per-instance (0 => non-instanced fast
       * path, byte-identical to the pre-instancing ABI), slot 4 = base instance
       * (gl_BaseInstance). Thread gid maps to instance = gid / vpi and the
       * in-instance vertex vert = gid % vpi. The VS output slot stays the
       * sequential gid so setup_k reads the records densely; only the vid that
       * drives gl_VertexIndex / attribute fetch and the per-instance index-buffer
       * lookup use vert. */
      LLVMValueRef gid   = t.vid;                       /* sequential global id */
      LLVMValueRef three = LLVMConstInt(t.i32, 3, false);
      LLVMValueRef four  = LLVMConstInt(t.i32, 4, false);
      LLVMValueRef vpip  = LLVMBuildGEP2(t.b, t.i64, t.arg, &three, 1, "");
      LLVMValueRef vpi64 = LLVMBuildLoad2(t.b, t.i64, vpip, "vpi64");
      LLVMValueRef vpi   = LLVMBuildTrunc(t.b, vpi64, t.i32, "vpi");
      LLVMValueRef fip   = LLVMBuildGEP2(t.b, t.i64, t.arg, &four, 1, "");
      LLVMValueRef fi64  = LLVMBuildLoad2(t.b, t.i64, fip, "firstinst64");
      t.first_instance   = LLVMBuildTrunc(t.b, fi64, t.i32, "firstinst");
      /* arg slot 5: base vertex (gl_BaseVertex / the firstVertex half of
       * gl_VertexIndex); 0 on an indexed draw and on a draw that starts at
       * vertex 0, which keeps the emitted code identical to the prior ABI. */
      LLVMValueRef five  = LLVMConstInt(t.i32, 5, false);
      LLVMValueRef bvp   = LLVMBuildGEP2(t.b, t.i64, t.arg, &five, 1, "");
      LLVMValueRef bv64  = LLVMBuildLoad2(t.b, t.i64, bvp, "basevert64");
      t.base_vertex      = LLVMBuildTrunc(t.b, bv64, t.i32, "basevert");
      LLVMValueRef vwi   = LLVMConstInt(t.i32, VP_ARG_VS_VIEW, false);
      t.view_index = LLVMBuildTrunc(t.b,
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, &vwi, 1, ""),
                        "view64"), t.i32, "view");
      LLVMValueRef dri   = LLVMConstInt(t.i32, VP_ARG_VS_DRAWID, false);
      t.draw_id = LLVMBuildTrunc(t.b,
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, &dri, 1, ""),
                        "drawid64"), t.i32, "drawid");
      LLVMValueRef fvi   = LLVMConstInt(t.i32, VP_ARG_VS_FIRSTVTX, false);
      t.first_vertex = LLVMBuildTrunc(t.b,
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, &fvi, 1, ""),
                        "firstvtx64"), t.i32, "firstvtx");
      if (vs_scan_xfb(&t, nir, out_vs)) {
         LLVMValueRef xi = LLVMConstInt(t.i32, VP_ARG_VS_XFB, false);
         LLVMValueRef x64 = LLVMBuildLoad2(t.b, t.i64,
            LLVMBuildGEP2(t.b, t.i64, t.arg, &xi, 1, ""), "xfb64");
         t.xfb_desc = (t.iptr == t.i64) ? x64 : LLVMBuildTrunc(t.b, x64, t.i32, "xfb");
         t.vs_exit = LLVMAppendBasicBlockInContext(t.ctx, fn, "vs_exit");
      }
      t.vpi_arg = vpi;
      t.vraw = gid;                        /* sequential global id -> VS output slot */
      /* A variant for a list draw without an index buffer takes the vertex its
       * sequential id gives. One for a draw with an input assembly shades the
       * vertices of the primitives it made -- under a restart index only the
       * device knows how many: a thread past them shades none and ends here,
       * through the capture when the shader captures, whose commit thread 0
       * runs. Its instances are as many vertices apart as its primitives take. */
      if (!vs_ia_spec(&t).on) {
         LLVMValueRef vert;
         emit_vs_instance(&t, gid, vpi, &t.instance, &vert);
         t.vid = vert;
      } else {
         LLVMBasicBlockRef ia_go_bb   = LLVMAppendBasicBlockInContext(t.ctx, fn, "ia_go");
         LLVMBasicBlockRef ia_past_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "ia_past");
         const struct vp_ia_counts iac = emit_vs_ia_counts(&t);
         t.first_instance = iac.first_instance;
         LLVMBuildCondBr(t.b, emit_vs_ia_in_draw(&t, &iac), ia_go_bb, ia_past_bb);
         LLVMPositionBuilderAtEnd(t.b, ia_past_bb);
         if (t.vs_exit)
            LLVMBuildBr(t.b, t.vs_exit);
         else
            LLVMBuildRetVoid(t.b);
         LLVMPositionBuilderAtEnd(t.b, ia_go_bb);
         LLVMValueRef vpi_ia = LLVMBuildSelect(t.b,
            LLVMBuildICmp(t.b, LLVMIntNE, vpi, LLVMConstInt(t.i32, 0, false), ""),
            LLVMBuildMul(t.b, iac.prims, iac.per, ""), LLVMConstInt(t.i32, 0, false), "vpi_ia");
         LLVMValueRef vert;
         emit_vs_instance(&t, gid, vpi_ia, &t.instance, &vert);
         t.vid = emit_vs_ia_vertex(&t, fn, vert);
      }

      /* Every arg-block slot this stage reads is resolved above, so t.arg can
       * now be repointed at the VS constant-buffer table (VP_ARG_DESC). The
       * shared load_ubo / load_ssbo / load_push_constant lowering indexes t.arg
       * by constant-buffer index, exactly as the fragment stage does; slots 0-4
       * carry vertex meanings, so reading the arg block directly would return
       * the attribute table's address for a UBO and the output buffer's for a
       * push constant. vp_raster_draw always supplies the table (zero-filled
       * when the VS binds nothing), so this never yields a null t.arg. */
      LLVMValueRef dsc   = LLVMConstInt(t.i32, VP_ARG_DESC, false);
      LLVMValueRef dscp  = LLVMBuildGEP2(t.b, t.i64, t.arg, &dsc, 1, "");
      LLVMValueRef dsc64 = LLVMBuildLoad2(t.b, t.i64, dscp, "vsdesc64");
      t.arg = LLVMBuildIntToPtr(t.b, dsc64, t.ptr, "vsdesc");
      t.cbuf = t.arg;
      emit_stage_bda_table(&t, nir);
   }

   /* Geometry-shader prologue: the output record layout, the thread's input
    * primitive and invocation, and where its records and list entries go. */
   if (t.is_gs) {
      struct vp_gs_info *gi = gs_info;
      vs_scan_outputs(&t, nir, &gi->layout);
      LLVMValueRef bid  = emit_csr_read(&t, VX_CSR_CTA_BLOCK_ID_X, "bid");
      LLVMValueRef bdim = emit_csr_read(&t, VX_CSR_CTA_BLOCK_DIM_X, "bdim");
      LLVMValueRef tid  = emit_csr_read(&t, VX_CSR_CTA_THREAD_ID_X, "tid");
      LLVMValueRef g = LLVMBuildAdd(t.b, LLVMBuildMul(t.b, bid, bdim, ""), tid, "gsthread");
      #define GS_ARG(slot, name) \
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, \
            (LLVMValueRef[]){ LLVMConstInt(t.i32, (slot), false) }, 1, ""), name)
      #define GS_ARG32(slot, name) LLVMBuildTrunc(t.b, GS_ARG(slot, name "64"), t.i32, name)
      #define GS_ARGP(slot, name) \
         (t.iptr == t.i64 ? GS_ARG(slot, name) : GS_ARG32(slot, name))
      LLVMValueRef nthreads = GS_ARG32(VP_GS_ARG_THREADS, "gsthreads");
      LLVMBasicBlockRef go_bb  = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_go");
      LLVMBasicBlockRef end_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_end");
      LLVMBuildCondBr(t.b, LLVMBuildICmp(t.b, LLVMIntULT, g, nthreads, ""), go_bb, end_bb);
      LLVMPositionBuilderAtEnd(t.b, end_bb);
      LLVMBuildRetVoid(t.b);
      LLVMPositionBuilderAtEnd(t.b, go_bb);
      t.gs_thread = g;
      LLVMValueRef ninv = LLVMConstInt(t.i32, gi->invocations, false);
      t.gs_inv = gi->invocations > 1 ? LLVMBuildURem(t.b, g, ninv, "gsinv")
                                     : LLVMConstInt(t.i32, 0, false);
      LLVMValueRef p = gi->invocations > 1 ? LLVMBuildUDiv(t.b, g, ninv, "") : g;
      p = LLVMBuildAdd(t.b, p, GS_ARG32(VP_GS_ARG_PRIM_BASE, "gsprimbase"), "gsprim");
      /* gl_PrimitiveIDIn counts the input primitives of one instance. */
      LLVMValueRef ip = GS_ARG32(VP_GS_ARG_INST_PRIMS, "gsinstprims");
      if (gi->dynamic) {
         /* Under a restart index only the device knows how many primitives the
          * vertex stage assembled (gfx_ia_t, every instance as many): a thread
          * past them makes none, and an instance's primitives are that many. */
         LLVMValueRef iad = GS_ARGP(VP_GS_ARG_IA, "gsia");
         LLVMValueRef ia_on = LLVMBuildICmp(t.b, LLVMIntNE, iad, LLVMConstNull(t.iptr), "gsiaon");
         LLVMBasicBlockRef from = LLVMGetInsertBlock(t.b);
         LLVMBasicBlockRef ia_bb  = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_ia");
         LLVMBasicBlockRef got_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_ia_got");
         LLVMBuildCondBr(t.b, ia_on, ia_bb, got_bb);
         LLVMPositionBuilderAtEnd(t.b, ia_bb);
         LLVMValueRef ia_prims = emit_load_i32(&t, addk(&t, iad, offsetof(gfx_ia_t, prims)));
         LLVMValueRef ia_inst = emit_load_i32(&t, addk(&t, iad, offsetof(gfx_ia_t, instances)));
         LLVMValueRef inst_on = LLVMBuildICmp(t.b, LLVMIntNE, ip, LLVMConstInt(t.i32, 0, false), "");
         LLVMValueRef ia_live = LLVMBuildSelect(t.b, inst_on,
            LLVMBuildMul(t.b, ia_prims, ia_inst, ""), ia_prims, "gsialive");
         LLVMValueRef ia_ip = LLVMBuildSelect(t.b, inst_on, ia_prims, ip, "");
         LLVMBuildBr(t.b, got_bb);
         LLVMPositionBuilderAtEnd(t.b, got_bb);
         LLVMValueRef live = LLVMBuildPhi(t.b, t.i32, "gslive");
         LLVMValueRef lv[2] = { LLVMConstInt(t.i32, UINT32_MAX, false), ia_live };
         LLVMBasicBlockRef lb[2] = { from, ia_bb };
         LLVMAddIncoming(live, lv, lb, 2);
         LLVMValueRef ipp = LLVMBuildPhi(t.b, t.i32, "gsip");
         LLVMValueRef iv[2] = { ip, ia_ip };
         LLVMAddIncoming(ipp, iv, lb, 2);
         ip = ipp;
         LLVMBasicBlockRef dead_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_dead");
         LLVMBasicBlockRef live_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_live");
         LLVMBuildCondBr(t.b, LLVMBuildICmp(t.b, LLVMIntUGE, p, live, ""), dead_bb, live_bb);
         LLVMPositionBuilderAtEnd(t.b, dead_bb);
         LLVMValueRef dcounts = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_COUNTS, "gsdcounts"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, g), vp_iptr_const(&t, 4u * gi->nregions), ""), "");
         for (unsigned a = 0; a < gi->nregions; a++)
            emit_store_i32(&t, addk(&t, dcounts, 4u * a), LLVMConstInt(t.i32, 0, false));
         LLVMBuildRetVoid(t.b);
         LLVMPositionBuilderAtEnd(t.b, live_bb);
      }
      LLVMValueRef ip0 = LLVMBuildICmp(t.b, LLVMIntEQ, ip, LLVMConstInt(t.i32, 0, false), "");
      t.gs_prim_in = LLVMBuildSelect(t.b, ip0, p,
         LLVMBuildURem(t.b, p, LLVMBuildSelect(t.b, ip0, LLVMConstInt(t.i32, 1, false), ip, ""),
                       ""), "gsprimin");
      t.gs_in_stride = GS_ARGP(VP_GS_ARG_VSTRIDE, "gsvstride");
      if (gi->list_input) {
         /* Input primitive p is list entry p, naming its records, and carrying
          * its gl_PrimitiveID: the patch the tessellator made it from. */
         t.gs_in_base = GS_ARGP(VP_GS_ARG_VSREC, "gsvsrec");
         t.gs_in_entry = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_IN_LIST, "gsinlist"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, p), vp_iptr_const(&t, sizeof(pipe_list_entry_t)),
                         ""), "gsinentry");
         t.gs_prim_in = LLVMBuildAnd(t.b,
            emit_load_i32(&t, addk(&t, t.gs_in_entry, offsetof(pipe_list_entry_t, aux))),
            LLVMConstInt(t.i32, PIPE_LIST_AUX_MASK, false), "gsprimin");
      } else {
         t.gs_in_base = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_VSREC, "gsvsrec"),
            LLVMBuildMul(t.b, LLVMBuildMul(t.b, vp_to_iptr(&t, p),
                                           vp_iptr_const(&t, gi->in_verts), ""),
                         t.gs_in_stride, ""), "gsinbase");
      }
      LLVMValueRef inputs = GS_ARG(VP_GS_ARG_INPUTS, "gsinputs");
      LLVMValueRef m16 = LLVMConstInt(t.i64, 0xffff, false);
      LLVMValueRef in_off[3];
      for (unsigned k = 0; k < 3; k++) {
         LLVMValueRef f = LLVMBuildAnd(t.b, LLVMBuildLShr(t.b, inputs,
                                       LLVMConstInt(t.i64, 16u * k, false), ""), m16, "");
         in_off[k] = t.iptr == t.i64 ? f : LLVMBuildTrunc(t.b, f, t.i32, "");
      }
      t.gs_in_psize = in_off[0];
      t.gs_in_clip  = in_off[1];
      t.gs_in_cull  = in_off[2];
      t.gs_rec0 = LLVMBuildMul(t.b, g,
         LLVMConstInt(t.i32, gi->nregions * gi->max_vertices, false), "gsrec0");
      t.gs_out_base = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_OUT, "gsout"),
         LLVMBuildMul(t.b, vp_to_iptr(&t, t.gs_rec0), vp_iptr_const(&t, t.out_stride), ""),
         "gsoutbase");
      const unsigned entries = gi->dynamic ? vp_gs_staged_regions(gi) * gi->max_prims
                             : (gi->static_prims[0] > 0 ? (unsigned)gi->static_prims[0] : 0u);
      t.gs_list = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_LIST, "gslist"),
         LLVMBuildMul(t.b, vp_to_iptr(&t, g),
                      vp_iptr_const(&t, sizeof(pipe_list_entry_t) * entries), ""),
         "gslistbase");
      t.gs_counts = LLVMBuildAdd(t.b, GS_ARGP(VP_GS_ARG_COUNTS, "gscounts"),
         LLVMBuildMul(t.b, vp_to_iptr(&t, g), vp_iptr_const(&t, 4u * gi->nregions), ""),
         "gscountbase");
      t.view_index = GS_ARG32(VP_GS_ARG_VIEW, "view");
      t.gs_provoke_last = LLVMBuildICmp(t.b, LLVMIntNE, GS_ARG(VP_GS_ARG_PROVOKE, "provoke64"),
                                        LLVMConstInt(t.i64, 0, false), "gsprovokelast");
      {
         /* The vertex being formed, in the entry block so every path sees one. */
         LLVMBasicBlockRef cur = LLVMGetInsertBlock(t.b);
         LLVMValueRef first = LLVMGetFirstInstruction(t.entry);
         if (first)
            LLVMPositionBuilderBefore(t.b, first);
         else
            LLVMPositionBuilderAtEnd(t.b, t.entry);
         LLVMValueRef rec = LLVMBuildAlloca(t.b,
            LLVMArrayType(t.i32, MAX2(t.out_stride / 4u, 1u)), "gsvertex");
         LLVMSetAlignment(rec, 16);
         LLVMPositionBuilderAtEnd(t.b, cur);
         t.gs_cur = LLVMBuildPtrToInt(t.b, rec, t.iptr, "gscur");
      }
      t.gs_rec_base = GS_ARGP(VP_GS_ARG_OUT, "gsrecbase");
      t.cap_layout = &gi->layout;
      t.cap_per = gi->out_verts;
      if (vs_scan_xfb(&t, nir, &gi->layout)) {
         t.xfb_desc = GS_ARGP(VP_ARG_VS_XFB, "xfb");
         /* With static counts the kernel commits the capture as it ends. */
         if (!gi->dynamic)
            t.vs_exit = LLVMAppendBasicBlockInContext(t.ctx, fn, "gs_exit");
      }
      LLVMValueRef d64 = GS_ARG(VP_ARG_DESC, "gsdesc64");
      #undef GS_ARGP
      #undef GS_ARG32
      #undef GS_ARG
      t.arg = LLVMBuildIntToPtr(t.b, d64, t.ptr, "gsdesc");
      t.cbuf = t.arg;
      emit_stage_bda_table(&t, nir);
   }

   /* Tessellation prologues: the thread's patch and control point or domain
    * point, where its inputs and outputs live, and its system values. */
   LLVMValueRef tcs_desc_out = NULL, tcs_counts = NULL, tcs_mode = NULL;
   if (t.is_tcs || t.is_tes) {
      #define TS_ARG(slot, name) \
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, \
            (LLVMValueRef[]){ LLVMConstInt(t.i32, (slot), false) }, 1, ""), name)
      #define TS_ARG32(slot, name) LLVMBuildTrunc(t.b, TS_ARG(slot, name "64"), t.i32, name)
      #define TS_ARGP(slot, name) \
         (t.iptr == t.i64 ? TS_ARG(slot, name) : TS_ARG32(slot, name))
      if (t.is_tcs) {
         vs_scan_outputs(&t, nir, &tcs_info->layout);
         tcs_scan_patch_outputs(&t, nir, tcs_info);
      } else {
         vs_scan_outputs(&t, nir, &tes_info->layout);
      }
      LLVMValueRef g;
      if (t.is_tes) {
         g = LLVMGetParam(fn, 1);
      } else {
         LLVMValueRef bid  = emit_csr_read(&t, VX_CSR_CTA_BLOCK_ID_X, "bid");
         LLVMValueRef bdim = emit_csr_read(&t, VX_CSR_CTA_BLOCK_DIM_X, "bdim");
         LLVMValueRef tid  = emit_csr_read(&t, VX_CSR_CTA_THREAD_ID_X, "tid");
         g = LLVMBuildAdd(t.b, LLVMBuildMul(t.b, bid, bdim, ""), tid, "tsthread");
      }
      LLVMValueRef inputs = TS_ARG(t.is_tcs ? VP_TCS_ARG_INPUTS : VP_TES_ARG_INPUTS, "tsinputs");
      LLVMValueRef m16 = LLVMConstInt(t.i64, 0xffff, false);
      LLVMValueRef in_off[3];
      for (unsigned k = 0; k < 3; k++) {
         LLVMValueRef f = LLVMBuildAnd(t.b, LLVMBuildLShr(t.b, inputs,
                                       LLVMConstInt(t.i64, 16u * k, false), ""), m16, "");
         in_off[k] = t.iptr == t.i64 ? f : LLVMBuildTrunc(t.b, f, t.i32, "");
      }
      t.gs_in_psize = in_off[0];
      t.gs_in_clip  = in_off[1];
      t.gs_in_cull  = in_off[2];
      LLVMValueRef zero = LLVMConstInt(t.i32, 0, false);
      if (t.is_tcs) {
         /* Every launch is whole CTAs of whole patches, so no thread is past
          * the end. */
         LLVMValueRef M = LLVMConstInt(t.i32, tcs_info->out_verts, false);
         LLVMValueRef p = LLVMBuildAdd(t.b, TS_ARG32(VP_TCS_ARG_PATCH_BASE, "tcspbase"),
                                       LLVMBuildUDiv(t.b, g, M, ""), "tcspatch");
         t.ts_patch = p;
         t.ts_inv = LLVMBuildURem(t.b, g, M, "tcsinv");
         LLVMValueRef q = LLVMBuildAdd(t.b, TS_ARG32(VP_TCS_ARG_DRAW_PATCH, "tcsdraw"), p, "");
         LLVMValueRef ip = TS_ARG32(VP_TCS_ARG_INST_PATCHES, "tcsinst");
         {
            /* Under a restart index only the device knows how many patches
             * the vertex stage assembled (gfx_ia_t, every instance as many):
             * a patch past them makes nothing, and an instance's patches are
             * that many. Patches share a CTA only within one warp, so the
             * threads of one that makes nothing leave without its barriers. */
            LLVMValueRef iad = TS_ARGP(VP_TCS_ARG_IA, "tcsia");
            LLVMValueRef ia_on = LLVMBuildICmp(t.b, LLVMIntNE, iad, LLVMConstNull(t.iptr), "");
            LLVMBasicBlockRef from = LLVMGetInsertBlock(t.b);
            LLVMBasicBlockRef ia_bb  = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_ia");
            LLVMBasicBlockRef got_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_ia_got");
            LLVMBuildCondBr(t.b, ia_on, ia_bb, got_bb);
            LLVMPositionBuilderAtEnd(t.b, ia_bb);
            LLVMValueRef ia_prims = emit_load_i32(&t, addk(&t, iad, offsetof(gfx_ia_t, prims)));
            LLVMValueRef ia_inst = emit_load_i32(&t, addk(&t, iad, offsetof(gfx_ia_t, instances)));
            LLVMValueRef inst_on = LLVMBuildICmp(t.b, LLVMIntNE, ip, zero, "");
            LLVMValueRef ia_live = LLVMBuildSelect(t.b, inst_on,
               LLVMBuildMul(t.b, ia_prims, ia_inst, ""), ia_prims, "tcsialive");
            LLVMValueRef ia_ip = LLVMBuildSelect(t.b, inst_on, ia_prims, ip, "");
            LLVMBuildBr(t.b, got_bb);
            LLVMPositionBuilderAtEnd(t.b, got_bb);
            LLVMValueRef live = LLVMBuildPhi(t.b, t.i32, "tcslive");
            LLVMValueRef lv[2] = { LLVMConstInt(t.i32, UINT32_MAX, false), ia_live };
            LLVMBasicBlockRef lb[2] = { from, ia_bb };
            LLVMAddIncoming(live, lv, lb, 2);
            LLVMValueRef ipp = LLVMBuildPhi(t.b, t.i32, "tcsip");
            LLVMValueRef iv[2] = { ip, ia_ip };
            LLVMAddIncoming(ipp, iv, lb, 2);
            ip = ipp;
            LLVMBasicBlockRef dead_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_dead");
            LLVMBasicBlockRef zero_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_dead_counts");
            LLVMBasicBlockRef ret_bb  = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_dead_end");
            LLVMBasicBlockRef live_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_live");
            LLVMBuildCondBr(t.b, LLVMBuildICmp(t.b, LLVMIntUGE, q, live, ""), dead_bb, live_bb);
            LLVMPositionBuilderAtEnd(t.b, dead_bb);
            LLVMBuildCondBr(t.b, LLVMBuildICmp(t.b, LLVMIntEQ, t.ts_inv, zero, ""), zero_bb,
                            ret_bb);
            LLVMPositionBuilderAtEnd(t.b, zero_bb);
            LLVMValueRef dcounts = LLVMBuildAdd(t.b, TS_ARGP(VP_TCS_ARG_COUNTS, "tcsdcounts"),
               LLVMBuildMul(t.b, vp_to_iptr(&t, p), vp_iptr_const(&t, 12), ""), "");
            for (unsigned a = 0; a < 3; a++)
               emit_store_i32(&t, addk(&t, dcounts, 4u * a), zero);
            LLVMBuildBr(t.b, ret_bb);
            LLVMPositionBuilderAtEnd(t.b, ret_bb);
            LLVMBuildRetVoid(t.b);
            LLVMPositionBuilderAtEnd(t.b, live_bb);
         }
         LLVMValueRef ip0 = LLVMBuildICmp(t.b, LLVMIntEQ, ip, zero, "");
         t.ts_prim_id = LLVMBuildSelect(t.b, ip0, q,
            LLVMBuildURem(t.b, q, LLVMBuildSelect(t.b, ip0, LLVMConstInt(t.i32, 1, false), ip, ""),
                          ""), "tcsprimid");
         t.ts_in_verts = TS_ARG32(VP_TCS_ARG_IN_VERTS, "tcsinverts");
         t.gs_in_stride = TS_ARGP(VP_TCS_ARG_VSTRIDE, "tcsvstride");
         t.gs_in_base = LLVMBuildAdd(t.b, TS_ARGP(VP_TCS_ARG_VSREC, "tcsvsrec"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, LLVMBuildMul(t.b, q, t.ts_in_verts, "")),
                         t.gs_in_stride, ""), "tcsinbase");
         t.ts_cp_base = LLVMBuildAdd(t.b, TS_ARGP(VP_TCS_ARG_OUT, "tcsout"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, LLVMBuildMul(t.b, p, M, "")),
                         vp_iptr_const(&t, t.out_stride), ""), "tcscpbase");
         t.ts_patch_rec = LLVMBuildAdd(t.b, TS_ARGP(VP_TCS_ARG_PATCH, "tcspatchrec"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, p), vp_iptr_const(&t, tcs_info->patch_stride), ""),
            "tcspatchbase");
         t.view_index = TS_ARG32(VP_TCS_ARG_VIEW, "view");
         tcs_desc_out = TS_ARGP(VP_TCS_ARG_DESC_OUT, "tcsdescout");
         tcs_counts = TS_ARGP(VP_TCS_ARG_COUNTS, "tcscounts");
         tcs_mode = TS_ARG32(VP_TCS_ARG_MODE, "tcsmode");
         t.vs_exit = LLVMAppendBasicBlockInContext(t.ctx, fn, "tcs_exit");
      } else {
         /* The domain point: its patch, the patch's gl_PrimitiveID and
          * gl_TessCoord, placed by the tessellator's own code. */
         LLVMValueRef pt;
         {
            LLVMBasicBlockRef cur = LLVMGetInsertBlock(t.b);
            LLVMValueRef first = LLVMGetFirstInstruction(t.entry);
            if (first)
               LLVMPositionBuilderBefore(t.b, first);
            else
               LLVMPositionBuilderAtEnd(t.b, t.entry);
            pt = LLVMBuildAlloca(t.b, LLVMArrayType(t.i32, 4), "tespoint");
            LLVMSetAlignment(pt, 16);
            LLVMPositionBuilderAtEnd(t.b, cur);
         }
         LLVMTypeRef pty[3] = { t.ptr, t.i32, t.ptr };
         LLVMTypeRef fty = LLVMFunctionType(LLVMVoidTypeInContext(t.ctx), pty, 3, false);
         LLVMValueRef efn = LLVMGetNamedFunction(t.mod, "gfx_tess_eval_point");
         if (!efn)
            efn = vp_lib_fn(&t, "gfx_tess_eval_point", fty);
         LLVMValueRef draw = LLVMBuildIntToPtr(t.b, TS_ARGP(VP_TES_ARG_DRAW, "tesdraw"),
                                               t.ptr, "");
         LLVMValueRef eargs[3] = { draw, g, pt };
         LLVMBuildCall2(t.b, fty, efn, eargs, 3, "");
         LLVMValueRef ptw = LLVMBuildPtrToInt(t.b, pt, t.iptr, "");
         LLVMValueRef p = emit_load_i32(&t, ptw);
         t.ts_patch = p;
         t.ts_prim_id = emit_load_i32(&t, addk(&t, ptw, 4));
         t.ts_coord[0] = emit_load_i32(&t, addk(&t, ptw, 8));
         t.ts_coord[1] = emit_load_i32(&t, addk(&t, ptw, 12));
         t.gs_in_stride = TS_ARGP(VP_TES_ARG_CPSTRIDE, "tescpstride");
         /* The patch's control points: the control stage's output count, which
          * a separately compiled evaluation shader need not know. */
         t.ts_in_verts = tes_info->in_verts ? LLVMConstInt(t.i32, tes_info->in_verts, false)
                                            : TS_ARG32(VP_TES_ARG_CP_PER, "tescpper");
         t.gs_in_base = LLVMBuildAdd(t.b, TS_ARGP(VP_TES_ARG_CPREC, "tescprec"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, LLVMBuildMul(t.b, p, t.ts_in_verts, "")),
                         t.gs_in_stride, ""), "tesinbase");
         t.ts_patch_rec = LLVMBuildAdd(t.b, TS_ARGP(VP_TES_ARG_PATCH, "tespatchrec"),
            LLVMBuildMul(t.b, vp_to_iptr(&t, p), TS_ARGP(VP_TES_ARG_PATCH_STRIDE, "tespstride"),
                         ""), "tespatchbase");
         t.out_base = TS_ARGP(VP_TES_ARG_OUT, "tesout");
         t.vraw = g;
         t.cap_layout = &tes_info->layout;
         t.cap_per = tes_info->prim == MESA_PRIM_POINTS ? 1u
                   : tes_info->prim == MESA_PRIM_LINES ? 2u : 3u;
         vs_scan_xfb(&t, nir, &tes_info->layout);
         t.view_index = TS_ARG32(VP_TES_ARG_VIEW, "view");
         /* Point mode: point g is primitive g of the batch's list. */
         if (tes_info->prim == MESA_PRIM_POINTS) {
            LLVMValueRef list = TS_ARGP(VP_TES_ARG_LIST, "teslist");
            LLVMBasicBlockRef w_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tes_point");
            LLVMBasicBlockRef c_bb = LLVMAppendBasicBlockInContext(t.ctx, fn, "tes_body");
            LLVMBuildCondBr(t.b, LLVMBuildICmp(t.b, LLVMIntNE, list, vp_iptr_const(&t, 0), ""),
                            w_bb, c_bb);
            LLVMPositionBuilderAtEnd(t.b, w_bb);
            LLVMValueRef ent = LLVMBuildAdd(t.b, list,
               LLVMBuildMul(t.b, vp_to_iptr(&t, g), vp_iptr_const(&t, sizeof(pipe_list_entry_t)),
                            ""), "tesent");
            for (unsigned k = 0; k < 3; k++)
               emit_store_i32(&t, addk(&t, ent, 4u * k), g);
            emit_store_i32(&t, addk(&t, ent, offsetof(pipe_list_entry_t, aux)),
                           LLVMBuildAnd(t.b, t.ts_prim_id,
                                        LLVMConstInt(t.i32, PIPE_LIST_AUX_MASK, false), ""));
            LLVMBuildBr(t.b, c_bb);
            LLVMPositionBuilderAtEnd(t.b, c_bb);
         }
      }
      LLVMValueRef d64 = TS_ARG(VP_ARG_DESC, "tsdesc64");
      #undef TS_ARGP
      #undef TS_ARG32
      #undef TS_ARG
      t.arg = LLVMBuildIntToPtr(t.b, d64, t.ptr, "tsdesc");
      t.cbuf = t.arg;
      emit_stage_bda_table(&t, nir);
   }

   /* Task- and mesh-shader prologue: the output layout, then the workgroup's
    * memory from its gfx_mesh_wg_t, and its descriptor table as the stage's
    * constant-buffer table. */
   if (t.is_ts || t.is_ms) {
      if (t.is_ms)
         ms_scan_outputs(&t, nir, ms_info);
      t.ms_wg = LLVMBuildPtrToInt(t.b, t.arg, t.iptr, "mswg");
      t.lmem_base = emit_csr_read_iptr(&t, VX_CSR_CTA_LMEM_ADDR, "lmem");
      t.ms_payload = ms_wg_addr(&t, offsetof(gfx_mesh_wg_t, payload), "payload");
      t.draw_id = ms_wg_u32(&t, offsetof(gfx_mesh_wg_t, draw_id));
      t.view_index = ms_wg_u32(&t, offsetof(gfx_mesh_wg_t, view));
      if (t.is_ms) {
         t.ms_vrec  = ms_wg_addr(&t, offsetof(gfx_mesh_wg_t, vrec), "msvrec");
         t.ms_prec  = ms_wg_addr(&t, offsetof(gfx_mesh_wg_t, prec), "msprec");
         t.ms_prims = ms_wg_addr(&t, offsetof(gfx_mesh_wg_t, prims), "msprims");
         t.ms_vrec_index = ms_wg_u32(&t, offsetof(gfx_mesh_wg_t, vrec_index));
         const unsigned sink = MAX3(t.out_stride, ms_info->prim_stride,
                                    (unsigned)sizeof(pipe_list_entry_t));
         LLVMValueRef a = LLVMBuildAlloca(t.b, LLVMArrayType(t.i32, sink / 4u), "mssink");
         LLVMSetAlignment(a, 16);
         t.ms_sink = emit_opaque(&t, LLVMBuildPtrToInt(t.b, a, t.iptr, ""));
      }
      t.arg = LLVMBuildIntToPtr(t.b, ms_wg_addr(&t, offsetof(gfx_mesh_wg_t, desc), "msdesc"),
                                t.ptr, "msdesct");
      t.cbuf = t.arg;
      emit_stage_bda_table(&t, nir);
   }

   /* Fragment-shader prologue: assign varying/output slots. fs_main's
    * two ptr params are the per-pixel interpolated-varyings input and
    * the colour-output area; the wrapper (emit_fs_wrapper) fills them. */
   if (t.is_fs) {
      fs_scan_io(&t, nir);
      t.fs_in_base  = LLVMBuildPtrToInt(t.b, LLVMGetParam(fn, 0),
                                        t.iptr, "fsin");
      t.fs_out_base = LLVMBuildPtrToInt(t.b, LLVMGetParam(fn, 1),
                                        t.iptr, "fsout");
      t.fs_texstate = LLVMGetParam(fn, 2);   /* gfx_sw_texstate_t* (SW tex) */
      /* The resident FS descriptor table (i64[] of constant-buffer base
       * addresses) is fs_main's 4th param. Route it through t.arg so the shared
       * load_ubo / load_ssbo / load_const_buf_base_addr_lvp / load_push_constant
       * lowering reads table[index] exactly as the compute path reads its arg
       * block. Null-safe: a descriptor-free FS never emits those intrinsics. */
      t.arg = LLVMGetParam(fn, 3);
      LLVMSetValueName2(t.arg, "desc", 4);
      t.cbuf = t.arg;
      emit_stage_bda_table(&t, nir);
   }

   /* Compute-shader prologue: the workgroup's shared-memory base, read
    * once, at XLEN width, so load/store_shared can address it. */
   if (!t.is_vs && !t.is_fs && !t.is_gs && !t.is_tcs && !t.is_tes && !t.is_ts && !t.is_ms) {
      t.lmem_base = emit_csr_read_iptr(&t, VX_CSR_CTA_LMEM_ADDR, "lmem");
      /* Its constant buffers -- push constants and every descriptor set's blob
       * -- arrive as a table at arg[VP_ARG_DESC], as the vertex stage's do. */
      LLVMValueRef dsi = LLVMConstInt(t.i32, VP_ARG_DESC, false);
      t.cbuf = LLVMBuildIntToPtr(t.b,
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, &dsi, 1, ""),
                        "cbuftab64"), t.ptr, "cbuftab");
      LLVMValueRef bdi = LLVMConstInt(t.i32, VP_ARG_BDA, false);
      t.bda_table = LLVMBuildIntToPtr(t.b,
         LLVMBuildLoad2(t.b, t.i64, LLVMBuildGEP2(t.b, t.i64, t.arg, &bdi, 1, ""),
                        "bdatab64"), t.ptr, "bdatab");
   }

   /* A ray trace picks its form by whether its config is uniform across the
    * warp (see nir_intrinsic_vortex_rt_wtrace), and a compute sample whose
    * texture handle is uniform skips the descriptor-mode handle loop. */
   const bool is_compute = nir->info.stage == MESA_SHADER_COMPUTE;
   if (vp_nir_has_intrinsic(nir, nir_intrinsic_vortex_rt_wtrace) || is_compute) {
      nir_divergence_analysis(nir);
      t.divergence_valid = true;
   }

   /* Write every word of the output records, so the stage that reads them
    * back finds whole L2 sectors (vp_emit_rec_pad). */
   vp_emit_rec_pad(&t);

   nir_foreach_function_impl(impl, nir) {
      t.nval = impl->ssa_alloc;
      t.val  = calloc((size_t)t.nval * VP_MAXC, sizeof(LLVMValueRef));
      if (!t.val) { VP_FAIL(&t); break; }

      /* walk the control-flow graph (emits each block's terminator,
       * including the function return). NIR block 0 reuses the prologue's
       * current tail block so they stay contiguous — for the VS this is the
       * block its vertex resolution ends in, not the original entry, which the
       * prologue's branches already terminated. */
      emit_cfg(&t, impl, fn, LLVMGetInsertBlock(t.b));
      if (t.ok && is_compute)
         mark_texstate_invariant(&t, fn);
      if (t.ok && t.vs_exit) {
         LLVMPositionBuilderAtEnd(t.b, t.vs_exit);
         if (t.is_tcs)
            emit_tcs_epilogue(&t, fn, tcs_desc_out, tcs_counts, tcs_mode,
                              tcs_info->levels_written);
         else if (t.is_gs)
            emit_gs_xfb_commit(&t, fn, nir->xfb_info);
         else
            emit_vs_xfb(&t, fn, nir->xfb_info);
         LLVMBuildRetVoid(t.b);
      }

      free(t.val);
      t.val = NULL;
      break;   /* one entrypoint impl per shader */
   }

   /* Fragment shaders: wrap fs_main in the rasterizer poll-loop
    * kernel_main. Compute/vertex shaders are already kernel_main. */
   LLVMValueRef kfn = fn;
   if (t.is_fs && t.ok)
      kfn = t.sw_raster ? emit_fs_wrapper_sw_raster(&t, fn, fs_main_ty)
                        : emit_fs_wrapper(&t, fn, fs_main_ty);
   if (t.is_tes && t.ok)
      kfn = emit_tes_wrapper(&t, fn, tes_point_ty);

   if (t.ok) {
      /* Annotate the kernel "vortex.kernel" + retain it. The llvm-vortex
       * backend emits the __vx_kentry_<name> alias of the kernel body;
       * vxbin.py records it in the VXSYMTAB footer and the runtime resolves
       * it by name (kernel_main -> "main"). The KMU launches __vx_cta_entry,
       * which brings up the C environment and dispatches to the kernel
       * address it reads from VX_CSR_CTA_ENTRY. */
      LLVMValueRef fns[2] = { kfn, NULL };
      unsigned nfns = 1;
      if (t.is_gs && t.gs_info->dynamic)
         fns[nfns++] = emit_gs_post(&t);
      if (t.is_tes && t.xfb_info && tes_info->layout.xfb_mask && !tes_info->layout.xfb_unsupported)
         fns[nfns++] = emit_tes_xfb(&t);
      if (!t.is_ts && !t.is_ms)
         emit_kernel_annotation(&t, fns, nfns);
   }

   char *err = NULL;
   bool ok = t.ok &&
             LLVMVerifyModule(t.mod, LLVMReturnStatusAction, &err) == 0;
   if (ok) {
      vp_dbg("vortexpipe: vp_nir_to_llvm: translated %s shader to a "
             "Vortex kernel module",
             t.is_vs ? "vertex" : t.is_fs ? "fragment" : t.is_gs ? "geometry"
             : t.is_tcs ? "tessellation control" : t.is_tes ? "tessellation evaluation"
             : t.is_ts ? "task" : t.is_ms ? "mesh" : "compute");
      char *ir = LLVMPrintModuleToString(t.mod);
      if (getenv("VORTEXPIPE_DEBUG_IR"))
         fprintf(stderr, "=== vortexpipe: generated LLVM IR ===\n%s"
                         "=== end IR ===\n", ir);
      if (out_ir)
         *out_ir = ir;
      else
         LLVMDisposeMessage(ir);
   } else if (!t.ok) {
      mesa_logw("vortexpipe: vp_nir_to_llvm: shader not translatable yet");
   } else {
      mesa_logw("vortexpipe: vp_nir_to_llvm: module verify failed: %s",
                err ? err : "(no message)");
      if (getenv("VORTEXPIPE_DEBUG_IR")) {
         char *ir = LLVMPrintModuleToString(t.mod);
         fprintf(stderr, "=== vortexpipe: rejected LLVM IR ===\n%s"
                         "=== end IR ===\n", ir);
         LLVMDisposeMessage(ir);
      }
   }
   LLVMDisposeMessage(err);

   LLVMDisposeBuilder(t.b);
   LLVMDisposeModule(t.mod);
   LLVMContextDispose(t.ctx);
   free(t.tex_pairs);
   return ok;
}

bool
vp_nir_to_llvm(struct nir_shader *nir, char **out_ir,
               struct vp_vs_layout *out_vs,
               const struct vp_sw_routing *routing,
               unsigned samples, uint8_t bgra_mask, uint8_t wide_mask,
               uint8_t srgb_mask, const uint8_t *int_fmt, unsigned zfmt,
               unsigned ms_flags, bool device_scratch, unsigned color_limit)
{
   return vp_nir_to_llvm_impl(nir, out_ir, out_vs, routing, samples, bgra_mask,
                              wide_mask, srgb_mask, int_fmt, zfmt, ms_flags, NULL,
                              device_scratch, NULL, NULL, NULL, NULL, color_limit);
}

bool
vp_nir_to_llvm_keyed(struct nir_shader *nir, char **out_ir, bool device_scratch,
                     const struct vp_tex_keys *keys, bool check, bool plain)
{
   vp_tr_tex_keys = keys;
   vp_tr_tex_key_check = keys && check;
   vp_tr_plain = plain;
   const bool ok = vp_nir_to_llvm(nir, out_ir, NULL, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                                  0, device_scratch, 0);
   vp_tr_tex_keys = NULL;
   vp_tr_tex_key_check = false;
   vp_tr_plain = false;
   return ok;
}

bool
vp_nir_to_llvm_vs(struct nir_shader *nir, char **out_ir,
                  struct vp_vs_layout *out_vs,
                  const struct vp_vs_fetch_key *fetch)
{
   return vp_nir_to_llvm_impl(nir, out_ir, out_vs, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                              0, fetch, false, NULL, NULL, NULL, NULL, 0);
}

/* The one call of `op` in the shader, when there is exactly one and it sits
 * in the entry function's top-level control flow, so every invocation makes it. */
static nir_intrinsic_instr *
vp_nir_single_top_call(struct nir_shader *nir, nir_intrinsic_op op)
{
   nir_intrinsic_instr *found = NULL;
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_function_impl(fi, nir) {
      nir_foreach_block(blk, fi) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != op)
               continue;
            n++;
            if (fi == impl && blk->cf_node.parent == &impl->cf_node)
               found = in;
         }
      }
   }
   return n == 1 ? found : NULL;
}

/* The most mesh workgroups one task workgroup launches: the product of the
 * upper bounds of the grid of every EmitMeshTasksEXT, clamped to the limit. */
static uint32_t
vp_nir_task_fanout_max(struct nir_shader *nir)
{
   nir_unsigned_upper_bound_config cfg;
   memset(&cfg, 0, sizeof cfg);
   cfg.min_subgroup_size = 1;
   cfg.max_subgroup_size = 128;
   cfg.max_workgroup_invocations = 1024;
   for (unsigned c = 0; c < 3; c++) {
      cfg.max_workgroup_count[c] = UINT32_MAX;
      cfg.max_workgroup_size[c] = 1024;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(cfg.vertex_attrib_max); i++)
      cfg.vertex_attrib_max[i] = UINT32_MAX;
   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);
   uint64_t most = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_launch_mesh_workgroups)
               continue;
            uint64_t n = 1;
            for (unsigned c = 0; c < 3; c++) {
               /* The grid is a vector built from its three counts. */
               n *= nir_unsigned_upper_bound(
                  nir, ht, nir_scalar_chase_movs(nir_get_scalar(in->src[0].ssa, c)), &cfg);
               n = MIN2(n, (uint64_t)GFX_MESH_MAX_WORKGROUPS);
            }
            most = MAX2(most, n);
         }
      }
   }
   _mesa_hash_table_destroy(ht, NULL);
   return (uint32_t)most;
}

bool
vp_nir_to_llvm_mesh(struct nir_shader *nir, char **out_ir, struct vp_mesh_info *info)
{
   memset(info, 0, sizeof *info);
   if (!nir || (nir->info.stage != MESA_SHADER_TASK && nir->info.stage != MESA_SHADER_MESH))
      return false;
   for (unsigned c = 0; c < 3; c++)
      info->block[c] = MAX2(nir->info.workgroup_size[c], 1u);
   info->invocations = info->block[0] * info->block[1] * info->block[2];
   info->shared_size = nir->info.shared_size;
   info->payload_size = nir->info.task_payload_size;
   info->static_prims = -1;
   if (nir->info.workgroup_size_variable)
      return false;
   if (nir->info.stage == MESA_SHADER_TASK) {
      /* A grid every workgroup launches places each mesh workgroup's task
       * without a scan. */
      nir_intrinsic_instr *in = vp_nir_single_top_call(nir, nir_intrinsic_launch_mesh_workgroups);
      if (in && nir_src_is_const(in->src[0])) {
         info->fanout_fixed = true;
         for (unsigned c = 0; c < 3; c++)
            info->fanout[c] = nir_src_comp_as_uint(in->src[0], c);
      }
      info->fanout_max = vp_nir_task_fanout_max(nir);
   } else {
      info->prim_type = nir->info.mesh.primitive_type;
      info->prim_verts = info->prim_type == MESA_PRIM_POINTS ? 1u
                       : info->prim_type == MESA_PRIM_LINES ? 2u : 3u;
      info->max_vertices = nir->info.mesh.max_vertices_out;
      info->max_prims = nir->info.mesh.max_primitives_out;
      if (!info->max_vertices || !info->max_prims) {
         mesa_logw("vortexpipe: mesh shader with no output vertices or primitives");
         return false;
      }
      /* A primitive count every workgroup sets, with no primitive culled,
       * places each primitive in the draw's list in closed form. */
      nir_intrinsic_instr *in =
         vp_nir_single_top_call(nir, nir_intrinsic_set_vertex_and_primitive_count);
      if (in && nir_src_is_const(in->src[1]) &&
          !(nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_CULL_PRIMITIVE)))
         info->static_prims = (int)MIN2(nir_src_as_uint(in->src[1]), info->max_prims);
   }
   return vp_nir_to_llvm_impl(nir, out_ir, NULL, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                              0, NULL, false, NULL, NULL, NULL, info, 0);
}

static unsigned
vp_gs_prim_verts(unsigned prim)
{
   return prim == MESA_PRIM_POINTS ? 1u
        : (prim == MESA_PRIM_LINES || prim == MESA_PRIM_LINE_STRIP) ? 2u : 3u;
}

static bool
vp_nir_to_llvm_gs_impl(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info,
                       bool counts_on_device, bool list_input);

bool
vp_nir_to_llvm_gs(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info,
                  bool counts_on_device)
{
   return vp_nir_to_llvm_gs_impl(nir, out_ir, info, counts_on_device, false);
}

bool
vp_nir_to_llvm_gs_listed(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info)
{
   return vp_nir_to_llvm_gs_impl(nir, out_ir, info, false, true);
}

static bool
vp_nir_to_llvm_gs_impl(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info,
                       bool counts_on_device, bool list_input)
{
   memset(info, 0, sizeof *info);
   info->list_input = list_input;
   if (!nir || nir->info.stage != MESA_SHADER_GEOMETRY)
      return false;
   info->in_prim      = nir->info.gs.input_primitive;
   info->in_verts     = nir->info.gs.vertices_in;
   info->out_prim     = nir->info.gs.output_primitive;
   info->out_verts    = vp_gs_prim_verts(info->out_prim);
   info->max_vertices = nir->info.gs.vertices_out;
   info->invocations  = MAX2(nir->info.gs.invocations, 1u);
   info->stream_mask  = nir->info.gs.active_stream_mask;
   info->nregions     = MAX2(util_bitcount(info->stream_mask), 1u);
   info->max_prims    = info->max_vertices >= info->out_verts
                      ? info->max_vertices - (info->out_verts - 1u) : 0u;
   int vtx[4], prm[4], dec[4];
   nir_gs_count_vertices_and_primitives(nir, vtx, prm, dec, 4);
   for (unsigned s = 0; s < 4; s++) {
      info->static_prims[s] = (info->stream_mask & (1u << s)) ? dec[s] : 0;
      if (info->static_prims[s] < 0)
         info->dynamic = true;
   }
   info->dynamic = info->dynamic || counts_on_device;
   if (!info->in_verts || !info->max_vertices) {
      mesa_logw("vortexpipe: geometry shader with no input or output vertices");
      return false;
   }
   return vp_nir_to_llvm_impl(nir, out_ir, NULL, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                              0, NULL, false, info, NULL, NULL, NULL, 0);
}

void
vp_free_ir(char *ir)
{
   if (ir)
      LLVMDisposeMessage(ir);
}

/* ---- descriptor scan ----------------------------------- *
 *
 * A compute kernel reaches its set-0 resources through the descriptor
 * buffer bound at constant-buffer index 1. vp_launch_grid must copy
 * that buffer (and the resources it points at) into Vortex device
 * memory, which means it needs to know each descriptor's byte offset
 * and kind. lavapipe's lowered NIR encodes exactly that:
 *
 *   load_ssbo  (desc_addr, off)         -- SSBO   at desc_addr
 *   store_ssbo (val, desc_addr, off)    -- SSBO   at desc_addr
 *   load_ubo   (cbuf_index, off)        -- AS     at cbuf[index]+off
 *
 * where desc_addr is load_const_buf_base_addr_lvp(1) optionally plus a
 * constant byte offset. */

/* Resolve an SSBO/UBO descriptor-address SSA value to its byte offset within its
 * descriptor buffer: load_const_buf_base_addr_lvp(idx) is offset 0, that plus a
 * constant is the constant. Also returns (via *cbuf_index) the constant-buffer
 * index the base came from — index N+1 is descriptor set N's blob, so a
 * descriptor in set >= 1 is relocated inside the right blob, not always set 0.
 * -1 if unrecognized. */
static int
vp_desc_addr_offset(nir_def *def, unsigned *cbuf_index)
{
   nir_instr *p = def->parent_instr;
   if (p->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *i = nir_instr_as_intrinsic(p);
      if (i->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp) {
         if (cbuf_index && nir_src_is_const(i->src[0]))
            *cbuf_index = (unsigned)nir_src_as_uint(i->src[0]);
         return 0;
      }
   } else if (p->type == nir_instr_type_alu) {
      nir_alu_instr *a = nir_instr_as_alu(p);
      if (a->op == nir_op_iadd) {
         for (int s = 0; s < 2; s++) {
            nir_instr *o = a->src[s].src.ssa->parent_instr;
            if (o->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(o)->intrinsic ==
                   nir_intrinsic_load_const_buf_base_addr_lvp &&
                nir_src_is_const(a->src[!s].src)) {
               nir_intrinsic_instr *b = nir_instr_as_intrinsic(o);
               if (cbuf_index && nir_src_is_const(b->src[0]))
                  *cbuf_index = (unsigned)nir_src_as_uint(b->src[0]);
               return (int)nir_src_as_uint(a->src[!s].src);
            }
         }
      }
   }
   return -1;
}

/* The constant buffer a descriptor address is computed from: the index of the
 * one load_const_buf_base_addr_lvp among the terms of its sum, however the
 * array index and binding offset were folded around it; -1 if there is no such
 * base, or more than one. */
static int
vp_desc_addr_cbuf(nir_def *def, unsigned depth)
{
   if (!def || depth > 16)
      return -1;
   nir_instr *p = def->parent_instr;
   if (p->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *i = nir_instr_as_intrinsic(p);
      if (i->intrinsic == nir_intrinsic_load_const_buf_base_addr_lvp &&
          nir_src_is_const(i->src[0]))
         return (int)nir_src_as_uint(i->src[0]);
      return -1;
   }
   if (p->type != nir_instr_type_alu)
      return -1;
   nir_alu_instr *a = nir_instr_as_alu(p);
   if (a->op != nir_op_iadd)
      return -1;
   const int c0 = vp_desc_addr_cbuf(a->src[0].src.ssa, depth + 1);
   const int c1 = vp_desc_addr_cbuf(a->src[1].src.ssa, depth + 1);
   if ((c0 < 0) == (c1 < 0))
      return -1;
   return c0 >= 0 ? c0 : c1;
}

/* For a buffer or image access whose descriptor address is computed at run
 * time -- an element of a descriptor array indexed by a non-constant -- the
 * source holding that address; -1 for every other instruction. Such a
 * descriptor is never relocated, so it still holds the host pointer llvmpipe
 * wrote and the device translates it (emit_desc_base). */
static int
vp_desc_indexed(const nir_intrinsic_instr *in)
{
   int src;
   switch (in->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap:
      src = 0;
      break;
   case nir_intrinsic_store_ssbo:
      src = 1;
      break;
   case nir_intrinsic_load_ubo:
      /* A constant index is a push-constant or bound-buffer read, and an
       * unbounded range an acceleration structure: neither is a descriptor's
       * data pointer. */
      if (nir_src_is_const(in->src[0]) || nir_intrinsic_range(in) == -1)
         return -1;
      src = 0;
      break;
   default:
      return -1;
   }
   if (nir_src_is_const(in->src[src]))
      return -1;   /* a raw shader-buffer slot */
   return vp_desc_addr_offset(in->src[src].ssa, NULL) < 0 ? src : -1;
}

/* The distinct (texture, sampler) pairs a fragment shader samples, in first-use
 * order: pair k is TEX stage k, programmed with its texture's image and its
 * sampler's state. When an op's descriptors cannot be resolved to fixed ones,
 * or there are more pairs than the unit's stages, the shader samples
 * bindlessly instead and the result is -1. */
int
vp_nir_fs_tex_stages(struct nir_shader *nir, unsigned *cbufs, unsigned *offs,
                     unsigned *smp_cbufs, unsigned *smp_offs)
{
   int n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0)
               continue;
            struct vp_tex_pair p;
            if (!vp_tex_instr_pair(tex, &p))
               return -1;
            int k = 0;
            while (k < n && (offs[k] != p.tex_off || cbufs[k] != p.tex_cbuf ||
                             smp_offs[k] != p.smp_off || smp_cbufs[k] != p.smp_cbuf))
               k++;
            if (k == n) {
               if (n == VX_TEX_STAGE_COUNT)
                  return -1;
               cbufs[n] = p.tex_cbuf;
               offs[n] = p.tex_off;
               smp_cbufs[n] = p.smp_cbuf;
               smp_offs[n] = p.smp_off;
               n++;
            }
         }
      }
   }
   return n;
}

uint32_t
vp_nir_tex_handle_blobs(struct nir_shader *nir)
{
   uint32_t mask = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            const int si = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            if (si < 0)
               continue;
            const int ci = vp_desc_addr_cbuf(tex->src[si].src.ssa, 0);
            if (ci >= 0 && ci < 32)
               mask |= 1u << ci;
         }
      }
   }
   return mask;
}

int
vp_nir_tex_pairs(struct nir_shader *nir, struct vp_tex_pair **out)
{
   struct vp_tex_pair *pairs = NULL;
   unsigned n = 0, cap = 0;
   *out = NULL;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            struct vp_tex_pair p;
            if (!vp_tex_instr_pair(nir_instr_as_tex(instr), &p) ||
                (p.smp_cbuf == p.tex_cbuf && p.smp_off == p.tex_off))
               continue;
            unsigned k = 0;
            while (k < n && memcmp(&pairs[k], &p, sizeof p))
               k++;
            if (k < n)
               continue;
            if (n == cap) {
               cap = cap ? cap * 2 : 8;
               struct vp_tex_pair *grown = realloc(pairs, cap * sizeof *pairs);
               if (!grown) {
                  free(pairs);
                  return -1;
               }
               pairs = grown;
            }
            pairs[n++] = p;
         }
      }
   }
   *out = pairs;
   return (int)n;
}

bool
vp_nir_tex_keyed(struct nir_shader *nir, struct vp_tex_keys *out)
{
   memset(out, 0, sizeof *out);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            struct vp_tex_pair p;
            if (!vp_tex_instr_pair(nir_instr_as_tex(instr), &p))
               return false;
            unsigned k = 0;
            while (k < out->n && memcmp(&out->pair[k], &p, sizeof p))
               k++;
            if (k < out->n)
               continue;
            if (out->n == VP_TEX_KEYS_MAX)
               return false;
            out->pair[out->n++] = p;
         }
      }
   }
   return out->n > 0;
}

int
vp_nir_tex_partners(struct nir_shader *nir, struct vp_tex_partner *out, unsigned cap)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            struct vp_tex_partner p;
            const int r = vp_tex_instr_partner(nir_instr_as_tex(instr), &p);
            if (r < 0)
               return -1;
            if (!r)
               continue;
            unsigned k = 0;
            while (k < n && memcmp(&out[k], &p, sizeof p))
               k++;
            if (k == n) {
               if (n == cap)
                  return -1;
               out[n++] = p;
            }
         }
      }
   }
   return (int)n;
}

/* Record the distinct descriptors a shader touches, up to `cap`, and return how
 * many were found -- a count that stops rising at `cap`, so a caller wanting to
 * know whether the shader exceeds a smaller limit has to pass room above it. */
static unsigned
vp_scan_descs_into(struct nir_shader *nir, struct vp_desc *out, unsigned cap)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            int off = -1;
            enum vp_desc_kind kind = VP_DESC_BUFFER;
            unsigned elem_bytes = 1;            /* SSBO: num_elements is bytes */
            unsigned cbuf_index = VP_CBUF_SET0;  /* until the address says otherwise */
            bool writable = false;
            switch (in->intrinsic) {
            case nir_intrinsic_load_ssbo:
               off = vp_desc_addr_offset(in->src[0].ssa, &cbuf_index);
               break;
            case nir_intrinsic_store_ssbo:
               off = vp_desc_addr_offset(in->src[1].ssa, &cbuf_index);
               writable = true;
               break;
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
               /* atomic RMW targets the same SSBO descriptor (src[0]); its
                * data pointer must be relocated like a load/store_ssbo. */
               off = vp_desc_addr_offset(in->src[0].ssa, &cbuf_index);
               writable = true;
               break;
            case nir_intrinsic_image_store:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_image_atomic_swap:
            case nir_intrinsic_bindless_image_atomic_swap:
               writable = true;
               FALLTHROUGH;
            case nir_intrinsic_image_sparse_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_image_load:
            case nir_intrinsic_bindless_image_load:
               /* storage image: src[0] is the bindless descriptor address, in
                * the same const_buf_base+binding form as an SSBO. lp_jit_image
                * sizing (height*row_stride) is done in the launch relocation.
                * The atomics take the descriptor in src[0] as well, and a shader
                * whose only access to an image is an atomic still needs the
                * descriptor relocated for that atomic to land on the device
                * copy rather than the host one. */
               off = vp_desc_addr_offset(in->src[0].ssa, &cbuf_index);
               kind = VP_DESC_IMAGE;
               elem_bytes = 0;
               break;
            case nir_intrinsic_load_ubo:
               if (nir_intrinsic_range(in) == -1) {
                  /* lavapipe reads the acceleration-structure handle as an
                   * UNBOUNDED ubo, and gives every other ubo read a real byte
                   * range — including the push constants it rewrites into one.
                   * The unbounded range is therefore the marker, and it marks an
                   * AS in every stage: a fragment shader's ray query reaches its
                   * structure through exactly this read, and a stage test ahead
                   * of this one would classify that as an ordinary buffer and
                   * relocate it as one. src[0] is the constant cbuf index. */
                  if (nir_src_is_const(in->src[1]))
                     off = (int)nir_src_as_uint(in->src[1]);
                  if (nir_src_is_const(in->src[0]))
                     cbuf_index = (unsigned)nir_src_as_uint(in->src[0]);
                  kind = VP_DESC_AS;
                  elem_bytes = 0;
               } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
                  /* A fragment UBO is a buffer descriptor reached via
                   * load_ubo(load_const_buf_base_addr_lvp(set+1)+binding, off) —
                   * relocate its lp_jit_buffer.ptr like an SSBO. A constant src[0]
                   * is a push-constant read (bound directly, no descriptor). A UBO
                   * descriptor stores num_elements in dwords (sizeof(float)). */
                  if (nir_src_is_const(in->src[0]))
                     continue;
                  off = vp_desc_addr_offset(in->src[0].ssa, &cbuf_index);
                  elem_bytes = 4;
               } else {
                  /* compute: a finite-range load_ubo is a data UBO (camera /
                   * scene uniforms) reached through load_ubo(const_buf_base(set)
                   * +binding, off) — the same descriptor-dereference form as the
                   * FS UBO. Relocate its lp_jit_buffer.ptr like an SSBO so the
                   * shader dereferences on-device. A constant src[0] is a push
                   * constant (bound inline, no descriptor): vp_desc_addr_offset
                   * returns -1 and it is skipped below. num_elements is dwords. */
                  off = vp_desc_addr_offset(in->src[0].ssa, &cbuf_index);
                  elem_bytes = 4;
               }
               break;
            default:
               continue;
            }
            if (off < 0)
               continue;
            /* Distinct by (cbuf_index, offset): the same byte offset in two sets
             * is two different descriptors. A descriptor that is both loaded
             * and stored appears once per access, so writability accumulates
             * onto the entry already recorded -- dropping the duplicate
             * outright would lose the store when the load was seen first. */
            bool dup = false;
            for (unsigned k = 0; k < n; k++)
               if (out[k].offset == (unsigned)off &&
                   out[k].cbuf_index == cbuf_index) {
                  out[k].writable |= writable;
                  dup = true;
                  break;
               }
            if (dup || n >= cap)
               continue;
            out[n].offset     = (unsigned)off;
            out[n].cbuf_index = cbuf_index;
            out[n].kind       = kind;
            out[n].elem_bytes = elem_bytes;
            out[n].writable   = writable;
            n++;
         }
      }
   }
   return n;
}

/* One past VP_MAX_DESCS: enough to tell "exactly at the limit" from "past it".
 * Saturating there loses nothing, since anything beyond is past the limit. */
#define VP_DESC_SCAN_MAX (VP_MAX_DESCS + 1)

void
vp_scan_descriptors(struct nir_shader *nir,
                    struct vp_desc *out, unsigned *num_out)
{
   *num_out = vp_scan_descs_into(nir, out, VP_MAX_DESCS);
}

bool
vp_descriptors_overflow(struct nir_shader *nir)
{
   struct vp_desc scratch[VP_DESC_SCAN_MAX];
   return vp_scan_descs_into(nir, scratch, VP_DESC_SCAN_MAX) > VP_MAX_DESCS;
}

unsigned
vp_descriptors_max_cbuf(struct nir_shader *nir)
{
   struct vp_desc scratch[VP_DESC_SCAN_MAX];
   unsigned n = vp_scan_descs_into(nir, scratch, VP_DESC_SCAN_MAX);
   unsigned max = 0;
   for (unsigned i = 0; i < n; i++)
      if (scratch[i].cbuf_index > max)
         max = scratch[i].cbuf_index;
   return max;
}

bool
vp_nir_wg_packable(const struct nir_shader *nir)
{
   const struct shader_info *si = &nir->info;
   if (si->stage != MESA_SHADER_COMPUTE || si->workgroup_size_variable ||
       si->workgroup_size[0] != 1 || si->workgroup_size[1] != 1 ||
       si->workgroup_size[2] != 1 || si->shared_size ||
       si->derivative_group != DERIVATIVE_GROUP_NONE)
      return false;
   /* Anything that names another invocation, or the workgroup's shape. */
   static const char *const cross[] = {
      "subgroup", "ballot", "vote", "shuffle", "quad", "reduce", "scan", "elect",
      "read_invocation", "read_first", "write_invocation", "first_invocation",
      "last_invocation", "rotate", "swizzle", "cluster", "shared", "workgroup_size",
      "ddx", "ddy", "deriv", "rq_", "ray", "accel",
   };
   nir_foreach_function_impl(impl, (nir_shader *)nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_barrier) {
               if (nir_intrinsic_execution_scope(in) != SCOPE_NONE)
                  return false;
               continue;
            }
            const char *n = nir_intrinsic_infos[in->intrinsic].name;
            for (unsigned i = 0; i < ARRAY_SIZE(cross); i++)
               if (strstr(n, cross[i]))
                  return false;
         }
      }
   }
   return true;
}

static bool
vp_lower_fdiv_to_tfu_instr(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_fdiv || alu->exact || alu->def.bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_fast_math = alu->fp_fast_math;
   nir_def *r = nir_fmul(b, nir_ssa_for_alu_src(b, alu, 0),
                         nir_frcp(b, nir_ssa_for_alu_src(b, alu, 1)));
   nir_def_replace(&alu->def, r);
   return true;
}

bool
vp_nir_lower_fdiv_to_tfu(struct nir_shader *nir)
{
   if (!vp_compile_tfu_div() ||
       (nir->info.float_controls_execution_mode & FLOAT_CONTROLS_DENORM_PRESERVE_FP32))
      return false;
   bool progress = false;
   NIR_PASS(progress, nir, nir_shader_alu_pass, vp_lower_fdiv_to_tfu_instr,
            nir_metadata_control_flow, NULL);
   if (progress) {
      /* frcp of a constant folds to the rounded reciprocal (x / c is then
       * within 1.5 ULP), and one frcp serves every divide by the same value. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   return progress;
}

bool
vp_nir_uses_tex(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex)
               return true;
         }
      }
   }
   return false;
}

bool
vp_nir_uses_addr_table(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_store_global:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
               return true;
            default:
               if (vp_desc_indexed(in) >= 0)
                  return true;
               break;
            }
         }
      }
   }
   return false;
}

bool
vp_nir_typeless_indexed(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_image_load:
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_image_sparse_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_image_store:
            case nir_intrinsic_bindless_image_store:
               if (nir_intrinsic_format(in) == PIPE_FORMAT_NONE && vp_desc_indexed(in) >= 0)
                  return true;
               break;
            default:
               break;
            }
         }
      }
   }
   return false;
}

uint32_t
vp_nir_indexed_image_cbufs(struct nir_shader *nir)
{
   uint32_t mask = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_has_image_dim(in) || vp_desc_indexed(in) < 0)
               continue;
            const int ci = vp_desc_addr_cbuf(in->src[0].ssa, 0);
            if (ci < 0 || ci >= 32)
               return UINT32_MAX;
            mask |= 1u << ci;
         }
      }
   }
   return mask;
}

/* Does the shader call into the gfx_sw ABI: a texture sample, a load from or
 * store to an image whose format it does not know, or whose view may have
 * another format than it declares (gfx_image_load_sw, gfx_image_store_sw), or
 * early fragment tests (gfx_ds_early_sw)? */
bool
vp_nir_uses_sw_abi(struct nir_shader *nir)
{
   if (vp_nir_uses_tex(nir))
      return true;
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.early_fragment_tests)
      return true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const bool store = in->intrinsic == nir_intrinsic_image_store ||
                               in->intrinsic == nir_intrinsic_bindless_image_store;
            if (!(in->intrinsic == nir_intrinsic_image_load ||
                  in->intrinsic == nir_intrinsic_bindless_image_load ||
                  img_is_sparse_load(in) || store))
               continue;
            const enum pipe_format fmt = nir_intrinsic_format(in);
            if (fmt == PIPE_FORMAT_NONE ||
                img_may_take_view_format(in, store, img_is_sparse_load(in), fmt))
               return true;
         }
      }
   }
   return false;
}

/* Locate the FS's TEX-stage-0 texture descriptor: the sampled image's lp_descriptor
 * within its descriptor-set blob, from the first tex instruction's
 * nir_tex_src_texture_handle (the bindless descriptor address, in the same
 * const_buf_base+binding form as a storage image). Returns true + (cbuf_index,
 * offset) so the draw can read lp_jit_texture.base and select the sampled texture.
 * gfx-v1 drives a single TEX stage, so the first textured sample suffices. */
bool
vp_scan_tex_descriptor(struct nir_shader *nir, unsigned *cbuf_index, unsigned *offset)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < tex->num_srcs; i++) {
               if (tex->src[i].src_type != nir_tex_src_texture_handle)
                  continue;
               unsigned cb = 1;
               int off = vp_desc_addr_offset(tex->src[i].src.ssa, &cb);
               if (off < 0)
                  return false;
               *cbuf_index = cb;
               *offset     = (unsigned)off;
               return true;
            }
         }
      }
   }
   return false;
}

/* Bitmask of set_shader_buffers slots the shader reads as a CONSTANT-index
 * load_ssbo(imm slot, off). That form is unique to a raw shader buffer bound
 * outside set-0 (the RT trace-ray command buffer via lvp_push_internal_buffer);
 * ordinary SSBOs reach the data through a descriptor address (non-const src0).
 * vp_launch uses this to relocate the SBT shader-record device pointers that
 * live inside that command buffer. */
unsigned
vp_scan_trace_cmd_slots(struct nir_shader *nir)
{
   unsigned slots = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if ((in->intrinsic == nir_intrinsic_load_ssbo ||
                 in->intrinsic == nir_intrinsic_store_ssbo) &&
                nir_src_is_const(in->src[in->intrinsic == nir_intrinsic_store_ssbo ? 1 : 0])) {
               unsigned slot = (unsigned)nir_src_as_uint(
                  in->src[in->intrinsic == nir_intrinsic_store_ssbo ? 1 : 0]);
               if (slot < 32)
                  slots |= (1u << slot);
            }
         }
      }
   }
   return slots;
}

/* A barrier inside control flow, which only the invocations reaching it
 * execute: a CTA can then hold one patch alone. */
static bool
vp_tcs_barrier_nested(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(in) != SCOPE_NONE &&
                blk->cf_node.parent->type != nir_cf_node_function)
               return true;
         }
      }
   }
   return false;
}

/* Whether every write of a level stores one constant, the same for every
 * invocation: then every patch has the same levels, which the host can process
 * ahead of the draw. Records the levels and which elements are written. */
static void
vp_tcs_scan_levels(struct nir_shader *nir, struct vp_tcs_info *ti)
{
   bool ok = true;
   unsigned written = 0;
   uint32_t bits[6] = { 0 };
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_store_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(in->src[0]);
            nir_variable *v = nir_deref_instr_get_variable(d);
            if (!v || v->data.mode != nir_var_shader_out ||
                (v->data.location != VARYING_SLOT_TESS_LEVEL_OUTER &&
                 v->data.location != VARYING_SLOT_TESS_LEVEL_INNER))
               continue;
            const unsigned base = v->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ? 0u : 4u;
            const unsigned n = v->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ? 4u : 2u;
            unsigned first = v->data.location_frac;
            if (d->deref_type == nir_deref_type_array) {
               if (!nir_src_is_const(d->arr.index)) {
                  /* Any level of the array may be the one written. */
                  ok = false;
                  written |= ((1u << n) - 1u) << base;
                  continue;
               }
               first += (unsigned)nir_src_as_uint(d->arr.index);
            } else if (d->deref_type != nir_deref_type_var) {
               ok = false;
               written |= ((1u << n) - 1u) << base;
               continue;
            }
            const unsigned mask = nir_intrinsic_write_mask(in);
            for (unsigned c = 0; c < nir_src_num_components(in->src[1]); c++) {
               if (!(mask & (1u << c)))
                  continue;
               const unsigned e = first + c;
               if (e >= n)
                  continue;
               const unsigned k = base + e;
               if (nir_src_bit_size(in->src[1]) != 32 || !nir_src_is_const(in->src[1])) {
                  ok = false;
               } else {
                  const uint32_t val = nir_src_comp_as_uint(in->src[1], c);
                  if ((written & (1u << k)) && bits[k] != val)
                     ok = false;
                  bits[k] = val;
               }
               written |= 1u << k;
            }
         }
      }
   }
   ti->static_levels = ok && written;
   ti->levels_written = written;
   memcpy(ti->levels, bits, sizeof ti->levels);
}

bool
vp_nir_to_llvm_tcs(struct nir_shader *nir, char **out_ir, struct vp_tcs_info *info)
{
   memset(info, 0, sizeof *info);
   if (out_ir)
      *out_ir = NULL;
   if (!nir || nir->info.stage != MESA_SHADER_TESS_CTRL)
      return false;
   info->out_verts = nir->info.tess.tcs_vertices_out;
   if (!info->out_verts) {
      mesa_logw("vortexpipe: tessellation control shader with no output vertices");
      return false;
   }
   info->barrier_nested = vp_tcs_barrier_nested(nir);
   vp_tcs_scan_levels(nir, info);
   return vp_nir_to_llvm_impl(nir, out_ir, NULL, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                              0, NULL, false, NULL, info, NULL, NULL, 0);
}

bool
vp_nir_to_llvm_tes(struct nir_shader *nir, char **out_ir, struct vp_tes_info *info)
{
   memset(info, 0, sizeof *info);
   if (out_ir)
      *out_ir = NULL;
   if (!nir || nir->info.stage != MESA_SHADER_TESS_EVAL)
      return false;
   unsigned domain;
   switch (nir->info.tess._primitive_mode) {
   case TESS_PRIMITIVE_TRIANGLES: domain = GFX_TESS_DOMAIN_TRI; break;
   case TESS_PRIMITIVE_QUADS:     domain = GFX_TESS_DOMAIN_QUAD; break;
   case TESS_PRIMITIVE_ISOLINES:  domain = GFX_TESS_DOMAIN_ISOLINE; break;
   default:
      mesa_logw("vortexpipe: tessellation evaluation shader with no primitive mode");
      return false;
   }
   const unsigned spacing = nir->info.tess.spacing == TESS_SPACING_FRACTIONAL_ODD
                          ? GFX_TESS_SPACING_ODD
                          : nir->info.tess.spacing == TESS_SPACING_FRACTIONAL_EVEN
                          ? GFX_TESS_SPACING_EVEN : GFX_TESS_SPACING_EQUAL;
   /* llvmpipe hands the reference tessellator "clockwise" output for a
    * counter-clockwise vertex order, and the indices follow it. */
   const unsigned out = nir->info.tess.point_mode ? GFX_TESS_OUT_POINT
                      : domain == GFX_TESS_DOMAIN_ISOLINE ? GFX_TESS_OUT_LINE
                      : nir->info.tess.ccw ? GFX_TESS_OUT_TRI_CW : GFX_TESS_OUT_TRI_CCW;
   info->mode = GFX_TESS_MODE(domain, spacing, out);
   info->prim = out == GFX_TESS_OUT_POINT ? MESA_PRIM_POINTS
              : out == GFX_TESS_OUT_LINE ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   info->in_verts = nir->info.tess.tcs_vertices_out;
   return vp_nir_to_llvm_impl(nir, out_ir, NULL, NULL, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24,
                              0, NULL, false, NULL, NULL, info, NULL, 0);
}


/* A storage-image load or store through a format the shader declares: texels
 * addressed and encoded at that format's size and layout. emit_image_access
 * calls it when the view has the same format. */
static void
emit_image_typed(struct vp_tr *t, nir_intrinsic_instr *in, bool store, bool sparse,
                 enum pipe_format fmt)
{
   /* Storage layouts by class: verbatim 32-bit lanes (RAW32: R/RG/RGBA x
    * FLOAT/UINT/SINT, raw bits copied), one 16-bit half (F16), single 32-bit
    * packed words (UNORM8; R10G10B10A2 UNORM/UINT; R11G11B10 float), and one
    * 8- or 16-bit element per channel (ELEM). Only the format's own channels
    * are touched. */
   unsigned bpp, nchan;
   enum { IMG_RAW32, IMG_UNORM8, IMG_F16, IMG_RGB10A2_UNORM,
          IMG_RGB10A2_UINT, IMG_RG11B10F, IMG_ELEM } cls;
   /* IMG_ELEM: one element per channel, `esz` bytes each, of kind `ek`. */
   enum { EK_F16, EK_UNORM, EK_SNORM, EK_UINT, EK_SINT } ek = EK_UINT;
   unsigned esz = 0;
   bool is_float;
#define IMG_ELEM_FMT(pf, n, sz, kind, flt) \
   case pf: nchan = n; esz = sz; ek = kind; bpp = (n) * (sz); cls = IMG_ELEM; \
            is_float = flt; break;
   switch (fmt) {
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16_FLOAT,       2, 2, EK_F16,   true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16B16A16_FLOAT, 4, 2, EK_F16,   true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16_UNORM,          1, 2, EK_UNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16_UNORM,       2, 2, EK_UNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16B16A16_UNORM, 4, 2, EK_UNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16_SNORM,          1, 2, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16_SNORM,       2, 2, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16B16A16_SNORM, 4, 2, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R16_UINT,           1, 2, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16_UINT,        2, 2, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16B16A16_UINT,  4, 2, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R16_SINT,           1, 2, EK_SINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16_SINT,        2, 2, EK_SINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R16G16B16A16_SINT,  4, 2, EK_SINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8_UNORM,           1, 1, EK_UNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8_UNORM,         2, 1, EK_UNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R8_SNORM,           1, 1, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8_SNORM,         2, 1, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8B8A8_SNORM,     4, 1, EK_SNORM, true)
   IMG_ELEM_FMT(PIPE_FORMAT_R8_UINT,            1, 1, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8_UINT,          2, 1, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8B8A8_UINT,      4, 1, EK_UINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8_SINT,            1, 1, EK_SINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8_SINT,          2, 1, EK_SINT,  false)
   IMG_ELEM_FMT(PIPE_FORMAT_R8G8B8A8_SINT,      4, 1, EK_SINT,  false)
#undef IMG_ELEM_FMT
   case PIPE_FORMAT_R32G32B32A32_FLOAT: bpp=16; nchan=4; cls=IMG_RAW32; is_float=true;  break;
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:  bpp=16; nchan=4; cls=IMG_RAW32; is_float=false; break;
   case PIPE_FORMAT_R32G32_FLOAT:       bpp=8;  nchan=2; cls=IMG_RAW32; is_float=true;  break;
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:        bpp=8;  nchan=2; cls=IMG_RAW32; is_float=false; break;
   case PIPE_FORMAT_R32_FLOAT:          bpp=4;  nchan=1; cls=IMG_RAW32; is_float=true;  break;
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:           bpp=4;  nchan=1; cls=IMG_RAW32; is_float=false; break;
   case PIPE_FORMAT_R8G8B8A8_UNORM:     bpp=4;  nchan=4; cls=IMG_UNORM8;        is_float=true;  break;
   case PIPE_FORMAT_R16_FLOAT:          bpp=2;  nchan=1; cls=IMG_F16;           is_float=true;  break;
   case PIPE_FORMAT_R10G10B10A2_UNORM:  bpp=4;  nchan=4; cls=IMG_RGB10A2_UNORM; is_float=true;  break;
   case PIPE_FORMAT_R10G10B10A2_UINT:   bpp=4;  nchan=4; cls=IMG_RGB10A2_UINT;  is_float=false; break;
   case PIPE_FORMAT_R11G11B10_FLOAT:    bpp=4;  nchan=3; cls=IMG_RG11B10F;      is_float=true;  break;
   default:
      mesa_logw("vortexpipe: image %s: unsupported format %d",
                store ? "store" : "load", fmt);
      VP_FAIL(t);
      break;
   }
   if (!t->ok) return;
   /* Field bit-offset and (for the two non-RAW packed classes) the per-channel
    * width, indexed by component. RGB10A2: R,G,B are 10-bit, A is 2-bit at
    * bit 30. R11G11B10: R,G are 11-bit at 0/11, B is 10-bit at 22. */
   const unsigned f_off[4]   = { 0, 10, 20, 30 };  /* RGB10A2 field offsets */
   const unsigned f_ubits[4] = { 10, 10, 10, 2 };  /* RGB10A2 field widths  */
   const unsigned uf_off[3]  = { 0, 11, 22 };      /* R11G11B10 field offsets */
   const unsigned uf_mant[3] = { 6, 6, 5 };        /* R11G11B10 mantissa bits */
   LLVMValueRef desc = intr_src(t, in, 0);
   LLVMValueRef base = emit_desc_base(t, in, desc, store, "imgbase");
   LLVMValueRef null = emit_image_null(t, in, base);
   LLVMValueRef skip = emit_image_skip(t, in, desc, null);
   LLVMValueRef resident = NULL;
   LLVMValueRef addr = LLVMBuildAdd(t->b, base,
      emit_image_texel_off(t, in, desc, bpp, NULL, sparse ? &resident : NULL, skip), "");
   addr = emit_image_skip_addr(t, skip, addr, store);
   if (sparse)
      addr = emit_image_load_addr(t, addr, resident);
   LLVMTypeRef i16 = LLVMInt16TypeInContext(t->ctx);
   LLVMTypeRef half = LLVMHalfTypeInContext(t->ctx);
   const bool sint = store &&
      nir_alu_type_get_base_type(nir_intrinsic_src_type(in)) == nir_type_int;
   if (store) {
      addr = emit_store_addr(t, addr);
      const unsigned sbits = nir_src_bit_size(in->src[3]);
#define IMG_SRC(c) img_lane_in(t, ssa_get(t, in->src[3].ssa->index, c), sbits, is_float, sint)
      if (cls == IMG_RAW32) {
         for (unsigned c = 0; c < nchan; c++) {
            if (!ssa_get(t, in->src[3].ssa->index, c)) continue;
            LLVMValueRef v = IMG_SRC(c);
            LLVMValueRef a = LLVMBuildAdd(t->b, addr,
               LLVMConstInt(t->i64, c * 4u, false), "");
            LLVMBuildStore(t->b, v, LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
         }
      } else if (cls == IMG_ELEM) {
         LLVMTypeRef et = LLVMIntTypeInContext(t->ctx, esz * 8u);
         for (unsigned c = 0; c < nchan; c++) {
            if (!ssa_get(t, in->src[3].ssa->index, c)) continue;
            LLVMValueRef v = IMG_SRC(c);
            LLVMValueRef e;
            switch (ek) {
            case EK_F16:
               e = LLVMBuildBitCast(t->b,
                  LLVMBuildFPTrunc(t->b, LLVMBuildBitCast(t->b, v, t->f32, ""), half, ""),
                  i16, "");
               break;
            case EK_UNORM:
               e = LLVMBuildTrunc(t->b, f32bits_to_unorm(t, v, esz * 8u), et, "");
               break;
            case EK_SNORM:
               e = LLVMBuildTrunc(t->b, f32bits_to_snorm(t, v, esz * 8u), et, "");
               break;
            default:
               /* an integer out of the field's range saturates */
               e = LLVMBuildTrunc(t->b, img_int_sat(t, v, esz * 8u, ek == EK_SINT), et, "");
               break;
            }
            LLVMValueRef a = LLVMBuildAdd(t->b, addr,
               LLVMConstInt(t->i64, c * esz, false), "");
            LLVMBuildStore(t->b, e, LLVMBuildIntToPtr(t->b, a, t->ptr, ""));
         }
      } else if (cls == IMG_F16) {
         /* one 16-bit half (relay through the same fptrunc as from_float) */
         LLVMValueRef v = IMG_SRC(0);
         LLVMValueRef h = LLVMBuildBitCast(t->b,
            LLVMBuildFPTrunc(t->b, LLVMBuildBitCast(t->b, v, t->f32, ""), half, ""),
            i16, "");
         LLVMBuildStore(t->b, h, LLVMBuildIntToPtr(t->b, addr, t->ptr, ""));
      } else {
         /* single 32-bit packed word: UNORM8, R10G10B10A2 (UNORM/UINT), R11G11B10F */
         LLVMValueRef packed = LLVMConstInt(t->i32, 0, false);
         for (unsigned c = 0; c < nchan; c++) {
            if (!ssa_get(t, in->src[3].ssa->index, c)) continue;
            LLVMValueRef v = IMG_SRC(c);
            LLVMValueRef fld;
            unsigned off;
            switch (cls) {
            case IMG_UNORM8:
               fld = f32bits_to_unorm(t, v, 8);  off = c * 8u; break;
            case IMG_RGB10A2_UNORM:
               fld = f32bits_to_unorm(t, v, f_ubits[c]); off = f_off[c]; break;
            case IMG_RGB10A2_UINT:
               fld = img_int_sat(t, v, f_ubits[c], false);
               off = f_off[c]; break;
            default: /* IMG_RG11B10F */
               fld = f32bits_to_ufloat(t, v, uf_mant[c]); off = uf_off[c]; break;
            }
            packed = LLVMBuildOr(t->b, packed,
               LLVMBuildShl(t->b, fld, LLVMConstInt(t->i32, off, false), ""), "");
         }
         LLVMBuildStore(t->b, packed, LLVMBuildIntToPtr(t->b, addr, t->ptr, ""));
      }
#undef IMG_SRC
   } else {
      /* Image loads always yield a vec4; channels the format lacks read back
       * as 0 (G,B) and 1 (A) per Vulkan storage-image semantics. */
      const unsigned ncomp = in->def.num_components - (sparse ? 1u : 0u);
      LLVMValueRef word = NULL;
      if (cls == IMG_UNORM8 || cls == IMG_RGB10A2_UNORM ||
          cls == IMG_RGB10A2_UINT || cls == IMG_RG11B10F)
         word = LLVMBuildLoad2(t->b, t->i32,
            LLVMBuildIntToPtr(t->b, addr, t->ptr, ""), "img");
      LLVMTypeRef lt = t->i32;
      unsigned one = is_float ? 0x3f800000u : 1u;
      for (unsigned c = 0; c < ncomp; c++) {
         LLVMValueRef val;
         if (c >= nchan) {
            val = LLVMConstInt(lt, (c == 3) ? one : 0u, false);
            /* A null descriptor reads 0 in every channel, alpha included. */
            if (c == 3 && null)
               val = LLVMBuildSelect(t->b, null, LLVMConstInt(lt, 0, false), val, "");
         } else switch (cls) {
         case IMG_RAW32: {
            LLVMValueRef a = LLVMBuildAdd(t->b, addr,
               LLVMConstInt(t->i64, c * 4u, false), "");
            val = LLVMBuildLoad2(t->b, lt,
               LLVMBuildIntToPtr(t->b, a, t->ptr, ""), "img");
            break;
         }
         case IMG_ELEM: {
            LLVMTypeRef et = LLVMIntTypeInContext(t->ctx, esz * 8u);
            LLVMValueRef a = LLVMBuildAdd(t->b, addr,
               LLVMConstInt(t->i64, c * esz, false), "");
            LLVMValueRef e = LLVMBuildLoad2(t->b, et,
               LLVMBuildIntToPtr(t->b, a, t->ptr, ""), "img");
            switch (ek) {
            case EK_F16:
               val = LLVMBuildBitCast(t->b,
                  LLVMBuildFPExt(t->b, LLVMBuildBitCast(t->b, e, half, ""), t->f32, ""),
                  t->i32, "");
               break;
            case EK_UNORM:
               val = unorm_to_f32bits(t, LLVMBuildZExt(t->b, e, t->i32, ""), esz * 8u);
               break;
            case EK_SNORM:
               val = snorm_to_f32bits(t, LLVMBuildZExt(t->b, e, t->i32, ""), esz * 8u);
               break;
            case EK_SINT:
               val = LLVMBuildSExt(t->b, e, t->i32, "");
               break;
            default:
               val = LLVMBuildZExt(t->b, e, t->i32, "");
               break;
            }
            break;
         }
         case IMG_F16: {
            LLVMValueRef h = LLVMBuildLoad2(t->b, i16,
               LLVMBuildIntToPtr(t->b, addr, t->ptr, ""), "img");
            val = LLVMBuildBitCast(t->b,
               LLVMBuildFPExt(t->b, LLVMBuildBitCast(t->b, h, half, ""), t->f32, ""),
               t->i32, "");
            break;
         }
         case IMG_UNORM8:
            val = unorm_to_f32bits(t,
               LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, c * 8u, false), ""), 8);
            break;
         case IMG_RGB10A2_UNORM:
            val = unorm_to_f32bits(t,
               LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, f_off[c], false), ""),
               f_ubits[c]);
            break;
         case IMG_RGB10A2_UINT:
            val = LLVMBuildAnd(t->b,
               LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, f_off[c], false), ""),
               LLVMConstInt(t->i32, (1u << f_ubits[c]) - 1u, false), "");
            break;
         default: /* IMG_RG11B10F */
            val = ufloat_to_f32bits(t,
               LLVMBuildLShr(t->b, word, LLVMConstInt(t->i32, uf_off[c], false), ""),
               uf_mant[c]);
            break;
         }
         ssa_set(t, in->def.index, c, img_lane_out(t, val, in->def.bit_size, is_float));
      }
      if (sparse)
         emit_image_residency(t, in, resident);
   }
}

/* A storage-image load or store whose shader declares a format. Vulkan
 * requires only the numeric type to match the view, so the view may have
 * another format (Quake II RTX writes its R16_SFLOAT view depth through an
 * r32f declaration). The texel is the view's: addressing it at the declared
 * size would write outside the image. When the view's VX format (stamped in
 * the descriptor) is not the declared one, the access takes the typeless path,
 * which encodes or decodes by the view's format, as llvmpipe does. A null view
 * (format 0) stays on the typed path, which drops it. Sparse loads, texel
 * buffers, subpass inputs and 16-bit lanes keep the typed path. */
static void
emit_image_access(struct vp_tr *t, nir_intrinsic_instr *in, bool store, bool sparse,
                  enum pipe_format fmt)
{
   const uint32_t want = vp_vx_image_format(fmt);
   if (!img_may_take_view_format(in, store, sparse, fmt)) {
      emit_image_typed(t, in, store, sparse, fmt);
      return;
   }
   LLVMValueRef have = emit_image_typeless_format(t, in, intr_src(t, in, 0));
   if (!have) {
      emit_image_typed(t, in, store, sparse, fmt);
      return;
   }
   LLVMValueRef other = LLVMBuildAnd(t->b,
      LLVMBuildICmp(t->b, LLVMIntNE, have, LLVMConstInt(t->i32, want, false), ""),
      LLVMBuildICmp(t->b, LLVMIntNE, have, LLVMConstInt(t->i32, 0, false), ""), "imgview_other");
   LLVMValueRef fn = LLVMGetBasicBlockParent(LLVMGetInsertBlock(t->b));
   LLVMBasicBlockRef bb_view = LLVMAppendBasicBlockInContext(t->ctx, fn, "img_viewfmt");
   LLVMBasicBlockRef bb_decl = LLVMAppendBasicBlockInContext(t->ctx, fn, "img_declfmt");
   LLVMBasicBlockRef bb_join = LLVMAppendBasicBlockInContext(t->ctx, fn, "img_fmt_join");
   LLVMBuildCondBr(t->b, other, bb_view, bb_decl);
   const unsigned nc = store ? 0 : in->def.num_components;
   LLVMValueRef v_view[VP_MAXC] = { 0 }, v_decl[VP_MAXC] = { 0 };
   LLVMPositionBuilderAtEnd(t->b, bb_view);
   if (store)
      emit_image_store_typeless(t, in);
   else
      emit_image_load_typeless(t, in);
   if (!t->ok)
      return;
   for (unsigned c = 0; c < nc; c++)
      v_view[c] = ssa_get(t, in->def.index, c);
   LLVMBasicBlockRef end_view = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_join);
   LLVMPositionBuilderAtEnd(t->b, bb_decl);
   emit_image_typed(t, in, store, sparse, fmt);
   if (!t->ok)
      return;
   for (unsigned c = 0; c < nc; c++)
      v_decl[c] = ssa_get(t, in->def.index, c);
   LLVMBasicBlockRef end_decl = LLVMGetInsertBlock(t->b);
   LLVMBuildBr(t->b, bb_join);
   LLVMPositionBuilderAtEnd(t->b, bb_join);
   for (unsigned c = 0; c < nc; c++) {
      if (!v_view[c] || !v_decl[c] || LLVMTypeOf(v_view[c]) != LLVMTypeOf(v_decl[c])) {
         mesa_logw("vortexpipe: image load by the view's format: lane %u types differ", c);
         VP_FAIL(t);
         return;
      }
      LLVMValueRef phi = LLVMBuildPhi(t->b, LLVMTypeOf(v_view[c]), "img_lane");
      LLVMValueRef iv[2] = { v_view[c], v_decl[c] };
      LLVMBasicBlockRef ib[2] = { end_view, end_decl };
      LLVMAddIncoming(phi, iv, ib, 2);
      ssa_set(t, in->def.index, c, phi);
   }
}

/* Whether emit_image_access may route a declared-format access through the
 * view's format (and so call gfx_image_load_sw / gfx_image_store_sw). */
static bool
img_may_take_view_format(nir_intrinsic_instr *in, bool store, bool sparse,
                         enum pipe_format fmt)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   const unsigned lane_bits = store ? nir_src_bit_size(in->src[3]) : in->def.bit_size;
   return !sparse && lane_bits == 32 && vp_vx_image_format(fmt) &&
          dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_SUBPASS &&
          dim != GLSL_SAMPLER_DIM_SUBPASS_MS;
}

