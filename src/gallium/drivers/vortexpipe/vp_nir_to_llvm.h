/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_nir_to_llvm -- the scalar NIR -> LLVM-IR translator (Shape C).
 */

#ifndef VP_NIR_TO_LLVM_H
#define VP_NIR_TO_LLVM_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;

/* Vertex-shader output layout. vortexpipe's VS kernel writes one record per
 * vertex into a device buffer, in padded vec4 (16-byte) slots keyed by location:
 * slot 0 is gl_Position, slot 1+k is VARYING_SLOT_VAR0+k, and outputs no
 * fragment input reads follow the generics. All sizes in bytes. */
#define VP_VS_MAX_SLOTS 48

struct vp_vs_layout {
   unsigned stride;                     /* bytes per output vertex */
   unsigned nslots;                     /* record slots in use */
   int      slot_loc[VP_VS_MAX_SLOTS];  /* VARYING_SLOT_* per slot, -1 if unused */
   bool     needs_vertex_input;         /* VS fetches vertex attributes */
   /* gl_ClipDistance / gl_CullDistance: byte offset of element 0 in the record
    * (elements 4 bytes apart) and the element count, 0 when not written. A
    * cull array the compiler merged after the clip array shares its location,
    * so clip_present says the array exists even when clip_count is 0 -- a
    * fragment shader reads the merged array from clip_off. */
   bool     clip_present;
   unsigned clip_off, clip_count;
   unsigned cull_off, cull_count;
   int      psize_off;                  /* gl_PointSize's byte offset, -1 if unwritten */
   int      vpi_off;                    /* gl_ViewportIndex's byte offset, -1 if unwritten */
   int      layer_off;                  /* gl_Layer's byte offset, -1 if unwritten */
   int      primid_off;                 /* gl_PrimitiveID's byte offset, -1 if unwritten */
   /* Transform feedback: the buffers the shader captures into on vertex stream
    * 0 (bit b = XfbBuffer b) and each one's XfbStride in bytes. */
   unsigned xfb_mask;
   unsigned xfb_stride[4];
   unsigned xfb_buffer_stream[4];       /* the vertex stream each buffer captures */
   unsigned xfb_streams;                /* the streams captured */
   /* The shader has a transform-feedback output the kernel cannot capture. */
   bool     xfb_unsupported;
};

/* Per-unit software-fallback routing (compile-time). When a unit is
 * routed to software the FS calls the gfx_sw_abi entry points instead of the FF
 * intrinsic; the host feeds resident descriptors via the kernel arg block. A
 * NULL routing (or all-false) is the all-hardware path. */
struct vp_sw_routing {
   bool sw_tex;      /* sample via gfx_tex_sample_sw instead of vx_tex4 */
   bool sw_om;       /* merge via gfx_om_fragment_sw instead of vx_om4 */
   bool sw_raster;   /* (vp_raster_draw selects the iterate-bin-buffer kernel) */
   /* TEX format extension: a texture the draw binds may sample on the unit in
    * a half-float (wide) format, so each HW sample carries the wide arm and
    * tests the descriptor at run time. Clear, a HW sample takes the A8R8G8B8
    * arm alone, as on a unit without the extension. */
   bool tex_wide;
};

/* Translate a NIR shader (compute or vertex) to LLVM IR. On success
 * returns true and, if out_ir is non-NULL, stores a freshly
 * allocated LLVM-IR text string in *out_ir (release with
 * vp_free_ir). For a vertex shader, *out_vs (when non-NULL) is
 * filled with the output-record layout. `routing` (may be NULL) selects the
 * per-unit HW/SW path for a fragment shader, `samples` its sample count
 * (0 or 1 = single-sample), and `bgra_mask` the channel order of each colour
 * attachment, one bit per render target (clear = red in the low byte, set =
 * blue), `wide_mask` the attachments merged from raw output lanes (wide
 * formats), `srgb_mask` the attachments the shader sRGB-encodes for the
 * fixed-function merger, `int_fmt` (GFX_OM_MAX_RT entries, or NULL) the
 * integer format each attachment packs for that merger (0: none), `zfmt` the
 * depth attachment's VP_FS_Z_*, and `ms_flags` the VP_FS_MS_* coverage
 * modifiers; all are ignored for VS/compute. Two fragment shaders differing
 * only in these are different kernels, which is why they are translation inputs
 * rather than draw-time arguments. */
/* How a fragment's depth is formed for the depth attachment: the 24-bit unorm
 * plane, the same quantized to 16 bits (D16), or the float plane as an ordered
 * key (D32F). */
enum vp_fs_zfmt {
   VP_FS_Z_UNORM24 = 0,
   VP_FS_Z_UNORM16,
   VP_FS_Z_FLOAT32,
};

/* Multisample coverage a fragment variant computes itself: alpha-to-coverage
 * (output 0's alpha picks how many samples stay covered) and alpha-to-one (that
 * alpha then becomes 1). */
enum vp_fs_ms_flags {
   VP_FS_MS_A2C   = 1u << 0,
   VP_FS_MS_A2ONE = 1u << 1,
   /* One invocation per covered sample (sample shading), each shading its own
    * sample's position and coverage bit. */
   VP_FS_MS_SAMPLE_RATE = 1u << 2,
   /* Not a coverage modifier: a layered draw, each fragment merged into the
    * framebuffer layer its primitive selects (GFX_FS_ARG_LAYER_ROWS). */
   VP_FS_LAYERED = 1u << 3,
};

/* device_scratch: the shader is a ray-tracing launch whose scratch lives in
 * device memory, one slice per hardware thread (VP_ARG_SCRATCH); every other
 * shader's scratch is a stack allocation.
 * color_limit: a fragment shader's colour outputs at or beyond this render
 * target are discarded, as Vulkan discards an output with no colour attachment
 * (the draw's colour attachment slots); 0 = every one the merger can hold. */
bool vp_nir_to_llvm(struct nir_shader *nir, char **out_ir,
                    struct vp_vs_layout *out_vs,
                    const struct vp_sw_routing *routing,
                    unsigned samples, uint8_t bgra_mask, uint8_t wide_mask,
                    uint8_t srgb_mask, const uint8_t *int_fmt, unsigned zfmt,
                    unsigned ms_flags, bool device_scratch, unsigned color_limit);

/* Release a string returned via vp_nir_to_llvm()'s out_ir. */
void vp_free_ir(char *ir);

/* Kernel argument-block ABI (kernel_main(ptr arg) reads arg[i] as an i64
 * device address). Shared contract between vp_nir_to_llvm (emits arg[i]
 * reads) and vp_launch (fills argblk[i]):
 *   arg[0]                       -- push constants
 *   arg[1]                       -- set-0 descriptor blob (constant-buffer 1)
 *   arg[2]                       -- compute dispatch base: base_group_x in the
 *                                   low 32 bits, base_group_y in the high 32
 *                                   (vkCmdDispatchBase). 0 for a plain dispatch.
 *   arg[3]                       -- compute dispatch base: base_group_z (low 32).
 *   arg[VP_ARG_SSBO_BASE + slot] -- data address of a raw compute shader
 *                                   buffer bound at set_shader_buffers slot
 *                                   `slot`. Distinct from the descriptor-set
 *                                   SSBO path (those live in the set-0 blob):
 *                                   this is for internal buffers lavapipe binds
 *                                   directly, e.g. the RT trace-ray command
 *                                   buffer read as load_ssbo(imm slot, off). */
#define VP_ARG_GRID_BASE_XY 2   /* base_group_x | (base_group_y << 32) */
#define VP_ARG_GRID_BASE_Z  3   /* base_group_z                        */
#define VP_ARG_SSBO_BASE 4
#define VP_MAX_SSBO      4

/* The VERTEX stage overlays its own meanings on slots 0-5 (output record
 * buffer, attribute table, input assembly, verts-per-instance, base instance,
 * base vertex -- see vp_raster_draw's vs_argblk), so the slots above describe
 * COMPUTE only.
 * A vertex shader therefore cannot reach its constant buffers through slot 0/1
 * the way compute does; it gets its own descriptor table here, at a slot no
 * other stage assigns a meaning to. Its contents are the same
 * i64[VP_DESC_TABLE_SLOTS] table the fragment stage receives, and the VS
 * prologue routes it through t->arg so the shared load_ubo / load_ssbo /
 * load_push_constant lowering indexes the table rather than the arg block. 0 for
 * a VS that binds no constant buffers. */
#define VP_ARG_DESC   (VP_ARG_SSBO_BASE + VP_MAX_SSBO)
/* Vertex stage: gl_DrawID -- the index of this draw within a multi-draw or
 * indirect command, 0 for a single draw. */
#define VP_ARG_VS_DRAWID (VP_ARG_DESC + 1)
/* Vertex stage: gl_BaseVertex as the API defines it -- the draw's firstVertex,
 * or its vertexOffset for an indexed draw. Slot 5 cannot serve: an indexed draw
 * folds the offset into the vertex index already and carries 0 there. */
#define VP_ARG_VS_FIRSTVTX (VP_ARG_VS_DRAWID + 1)
/* Compute stage: the buffer-device-address translation table (struct
 * vp_bda_table). A global memory access carries a host address -- lavapipe's
 * buffer device address is the buffer's host mapping -- and the kernel maps it
 * onto that memory's resident device copy through this table. */
#define VP_ARG_BDA       (VP_ARG_VS_FIRSTVTX + 1)
/* Vertex and geometry stages: the device address of the draw's gfx_xfb_desc_t, 0
 * when the draw captures nothing. Read only by a shader with transform-feedback
 * outputs. */
#define VP_ARG_VS_XFB    (VP_ARG_BDA + 1)
/* Compute stage, ray-tracing launch: the device address of the launch's scratch
 * and the bytes of it each hardware thread owns. A ray-tracing pipeline keeps
 * its stack there, sized per launch from the pipeline stack size; every other
 * shader's scratch is a stack allocation. */
#define VP_ARG_SCRATCH        (VP_ARG_VS_XFB + 1)
#define VP_ARG_SCRATCH_STRIDE (VP_ARG_SCRATCH + 1)
#define VP_ARG_SLOTS          (VP_ARG_SCRATCH_STRIDE + 1)

/* A capturing draw's transform-feedback state (gfx_xfb_desc_t), as the
 * capturing kernel reads it.
 *
 * Thread gid of the vertex kernel shades vertex gid % per of primitive gid / per
 * in API primitive order, so its vertex goes to byte off + gid * stride of each
 * buffer, a closed form needing no scan. A geometry kernel captures each
 * primitive as it completes, primitive k of thread g being g * stream_prims + k
 * of its stream when the counts are static; otherwise gs_post captures them at
 * the offsets the scan gave the thread. Thread 0 of the vertex kernel, of a
 * geometry kernel with static counts, or the scan, commits the sizes. A draw
 * with an input assembly takes its primitive count from there, where a
 * restart index's count is found on the device, and `prims` is then a bound. */
#define VP_XFB_BASE     0u
#define VP_XFB_SIZE     32u
#define VP_XFB_OFF_RD   48u
#define VP_XFB_OFF_WR   56u
#define VP_XFB_QUERY    64u
#define VP_XFB_PRIMS    72u
#define VP_XFB_PER      76u
#define VP_XFB_MASK     80u
#define VP_XFB_STREAM_PRIMS 104u
#define VP_XFB_GROUP    124u

/* Vertex and fragment stages: the same translation table, in the slot after the
 * constant-buffer bases of the stage's descriptor table (GFX_FS_DESC_SLOTS of
 * them), so a draw's table is i64[VP_DESC_TABLE_SLOTS]. 0 for a stage that
 * neither dereferences a buffer device address nor indexes a descriptor at run
 * time. */
#define VP_DESC_SLOT_BDA     9u
/* Every stage: the device address of the draw's (texture, sampler) pair
 * entries, gfx_sw_texstate_t[num_pairs] in vp_nir_tex_pairs order -- the
 * sampled state of each texture a shader samples through a separate sampler
 * descriptor (VK_DESCRIPTOR_TYPE_SAMPLER), which the texture's own descriptor
 * cannot carry. 0 for a shader with none. */
#define VP_DESC_SLOT_TEXPAIR 10u
/* Every stage: the device address of the partner directory, u64
 * [num_partners][GFX_FS_DESC_SLOTS] -- for partner j (vp_nir_tex_partners) and
 * blob n, the device address of u64[blob bytes / VP_DESC_STRIDE] whose entry k
 * is the gfx_sw_texstate_t of slot k sampled with partner j: a texture indexed
 * at run time with a fixed sampler, or a fixed texture with a sampler indexed at
 * run time. 0 for a shader with no partner. */
#define VP_DESC_SLOT_PARTNER 11u
/* Every stage, one per constant buffer: the device address of that blob's slot
 * sideband, struct vp_desc_sideband[blob bytes / VP_DESC_STRIDE] -- what the
 * device needs about descriptor slot k that the descriptor holds only as host
 * pointers. A bindless texture op, and a typeless image access through a
 * run-time index, read their slot's entry, so no descriptor is rewritten in
 * place and every one keeps the pointer it was written with. 0 for a blob that
 * needs none. */
#define VP_DESC_SLOT_SIDEBAND 12u
/* Compute, a kernel compiled for its textures' classes (struct vp_tex_keys)
 * under VORTEXPIPE_TEX_KEY_CHECK=1: the device address of a 32-bit word the
 * kernel ORs 1 into when a texture it samples is not of the class it was
 * compiled for. 0 otherwise. */
#define VP_DESC_SLOT_TEXKEY  (VP_DESC_SLOT_SIDEBAND + 9u)   /* after GFX_FS_DESC_SLOTS sidebands */
#define VP_DESC_TABLE_SLOTS  (VP_DESC_SLOT_TEXKEY + 1u)

struct vp_desc_sideband {
   uint64_t texstate;       /* the slot's gfx_sw_texstate_t; 0 unless a sampled image */
   uint32_t image_format;   /* the VX texel format of the slot's view; 0 unless an image */
   uint32_t reserved;
};

/* Device layout of the translation table: the header, then `count` ranges
 * sorted by host address (disjoint), then one empty sentinel range, then --
 * when nblk != 0 -- the block index: uint16_t index[nblk + 1], where index[i]
 * is the range that can hold an address in [base + (i << shift),
 * base + ((i + 1) << shift)) and index[nblk] the sentinel (vp_bda_begin). A
 * store through a range sets its `dirty` word, and the host writes those
 * ranges back after the dispatch. */
struct vp_bda_range {
   uint64_t host_lo;
   uint32_t wlo;            /* host_lo - the index's window base (nblk != 0) */
   uint32_t pad;
   uint64_t dev_lo;
   uint32_t dirty;
   uint32_t size;           /* the range's size; a range is under 4 GiB */
};
struct vp_bda_table {
   uint32_t count;
   uint32_t nblk;           /* blocks in the index; 0: none, search the ranges */
   uint64_t base;           /* the index's window start */
   uint32_t shift;          /* log2 of the block size */
   uint32_t wsize;          /* the window's size, nblk << shift (under 4 GiB) */
   /* struct vp_bda_range range[count + 1] follows; range[count] is the sentinel */
};

/* The most blocks the translation table's index may have. */
#define VP_BDA_MAX_BLOCKS 8192u

/* Vertex-attribute table (VS arg slot 1): one entry per VS input
 * driver_location, holding { device base, stride, divisor, limit }. The
 * attribute for a draw lives at base + index*stride, where a zero divisor
 * indexes by vertex and a non-zero one by instance/divisor -- an instance-rate
 * attribute advances once every `divisor` instances, not once per instance.
 * `limit` is the number of indices whose attribute lies wholly inside its
 * buffer; a fetch at or past it reads zeros (robust buffer access). Both table
 * builders (vp_raster_draw, vp_launch_vs) and the fetch lowering
 * (emit_vs_attr_addr) share this layout. */
#define VP_ATTR_ENTRY_WORDS 4
#define VP_ATTR_ENTRY_BYTES (VP_ATTR_ENTRY_WORDS * 4)
#define VP_MAX_VERTEX_ATTRIBS 32

/* The attribute index past which a fetch reads zeros: attributes of
 * `fmt_bytes` at byte `offset` of a `buf_size`-byte buffer, `stride` apart. */
static inline uint32_t
vp_attr_limit(uint64_t buf_size, uint64_t offset, uint32_t stride, uint32_t fmt_bytes)
{
   if (offset + fmt_bytes > buf_size)
      return 0;
   if (stride == 0)
      return UINT32_MAX;
   const uint64_t n = (buf_size - offset - fmt_bytes) / stride + 1;
   return n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
}

/* How a vertex shader fetches each input location: the vertex-buffer format,
 * or PIPE_FORMAT_NONE for raw 32-bit components, which is what a 32-bit
 * attribute holding every component the shader reads needs. The fetch is
 * compiled for the formats rather than decoded at run time: a shader meets
 * few format sets, and the draw selects the variant for the bound one. */
struct vp_vs_fetch_key {
   uint16_t format[VP_MAX_VERTEX_ATTRIBS];
   /* Bit `loc`: the attribute's offset or stride is not a multiple of the
    * size of the components it is fetched in (VK_EXT_legacy_vertex_attributes),
    * so its loads are compiled byte-aligned; the device traps a misaligned load. */
   uint32_t unaligned;
   /* The draw's input assembly, which the vertex fetch is compiled for too:
    * its primitive mode (enum mesa_prim + 1; 0 for a point, line, triangle or
    * patch list draw without an index buffer, which takes no assembly), index
    * size (0 without an index buffer), restart, the provoking-vertex mode of a
    * triangle strip or fan, whether a geometry
    * shader takes the primitives, which reads a triangle strip with adjacency
    * in one order whatever the provoking vertex, and a patch's control points.
    * The counts, first index and vertex offset stay run-time values in the
    * draw's gfx_ia_t. */
   uint8_t  ia_mode;
   uint8_t  ia_index_size;
   uint8_t  ia_restart;
   uint8_t  ia_provoke_last;
   uint8_t  ia_gs_input;
   uint8_t  ia_patch_vertices;
   /* A draw whose vertex count only the device knows (a byte-count draw): arg
    * slot VP_ARG_VS_COUNT holds the address of that uint32 count rather than
    * the count. */
   uint8_t  count_addr;
};

/* The GFX_IA_* topology that assembles primitive mode `mode` (enum
 * mesa_prim), and in *per the vertices of each of its primitives, adjacent ones
 * included: `patch_vertices` for a patch. */
uint32_t vp_ia_topology(unsigned mode, unsigned patch_vertices, uint32_t *per);

/* vp_nir_to_llvm for a vertex shader whose inputs are fetched as `fetch`
 * describes (NULL: raw 32-bit components). */
bool vp_nir_to_llvm_vs(struct nir_shader *nir, char **out_ir,
                       struct vp_vs_layout *out_vs,
                       const struct vp_vs_fetch_key *fetch);

/* Geometry stage. One kernel thread runs one invocation of one input
 * primitive: thread g of a batch is invocation g % invocations of input
 * primitive prim_base + g / invocations, so threads run in the order the
 * specification gives the primitives they emit. A thread reads its input
 * vertices from the vertex records of its primitive -- the draw's vertices are
 * shaded once per expanded list position, so input primitive p is records
 * p * in_verts .. p * in_verts + in_verts - 1 -- and writes the vertices it
 * emits on stream s to records (g * nregions + region(s)) * max_vertices + j of
 * its own output, in the vertex record layout (struct vp_gs_info::layout).
 *
 * Each vertex that completes a primitive on the rasterized stream (0) appends
 * that primitive to the thread's list (pipe_list_entry_t), a triangle strip
 * split into triangles that keep their winding and put the provoking vertex
 * where flat inputs read it. With static_prims >= 0 every invocation emits
 * exactly that many, so thread g's k-th primitive is entry g * static_prims + k
 * of the draw's list and nothing has to be ordered after the shader; otherwise
 * the thread writes its entries at g * max_prims + k of a staging list and its
 * primitive count per region at counts[g * nregions + region]. */
struct vp_gs_info {
   struct vp_vs_layout layout;   /* the output record layout */
   unsigned in_prim;             /* MESA_PRIM_* the shader takes */
   unsigned in_verts;            /* vertices per input primitive */
   unsigned out_prim;            /* MESA_PRIM_* the shader emits */
   unsigned out_verts;           /* vertices per emitted primitive: 1, 2 or 3 */
   unsigned max_vertices;        /* OutputVertices */
   unsigned invocations;         /* Invocations */
   unsigned stream_mask;         /* streams the shader emits to */
   unsigned nregions;            /* output regions per thread: one per stream */
   unsigned max_prims;           /* most primitives one invocation emits */
   int      static_prims[4];     /* per stream: primitives every invocation emits, or -1 */
   bool     dynamic;             /* some stream's count is not static */
   /* The input primitives are entries of a primitive list (pipe_list_entry_t,
    * VP_GS_ARG_IN_LIST) naming their vertex records, as tessellation makes
    * them, rather than consecutive records; gl_PrimitiveIDIn is the entry's. */
   bool     list_input;
   /* The non-generic vertex outputs the shader reads (VP_GS_IN_*). */
   unsigned inputs;
};

/* The staged lists of a geometry thread whose counts are not static: one
 * region of max_prims entries per emitted stream of lines or triangles, which
 * gs_post copies to the dense list or captures; points need none. */
static inline unsigned
vp_gs_staged_regions(const struct vp_gs_info *gi)
{
   return gi->out_verts > 1 ? gi->nregions : 1u;
}

#define VP_GS_IN_PSIZE (1u << 0)
#define VP_GS_IN_CLIP  (1u << 1)
#define VP_GS_IN_CULL  (1u << 2)

/* Translate a geometry shader (nir_lower_gs_intrinsics already applied with
 * per-stream decomposed-primitive counts) and describe it in *info. A shader
 * whose counts are not static gets a second entry, "gs_post": thread g copies
 * its staged primitives to the dense list at the offset the device-wide scan of
 * the counts gave it (points, which need no staging, are made from their
 * records). With `counts_on_device` a shader whose counts are static is
 * translated that way too, for a draw whose input primitives only the device
 * counts (VP_GS_ARG_IA). */
bool vp_nir_to_llvm_gs(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info,
                       bool counts_on_device);
/* The same, for input primitives from a primitive list (vp_gs_info::list_input). */
bool vp_nir_to_llvm_gs_listed(struct nir_shader *nir, char **out_ir, struct vp_gs_info *info);

/* The geometry kernel's arg block (i64 slots). The descriptor table and the
 * transform-feedback descriptor ride the slots the vertex stage gives them. */
#define VP_GS_ARG_VSREC      0   /* the draw's vertex records */
#define VP_GS_ARG_VSTRIDE    1   /* their stride, bytes */
#define VP_GS_ARG_OUT        2   /* the batch's output records */
#define VP_GS_ARG_LIST       3   /* the primitive list (static) or staging list */
#define VP_GS_ARG_COUNTS     4   /* per-thread primitive counts (not static) */
#define VP_GS_ARG_THREADS    5   /* threads in the batch */
#define VP_GS_ARG_PRIM_BASE  6   /* the batch's first input primitive */
#define VP_GS_ARG_INST_PRIMS 7   /* input primitives per instance, 0 = one instance */
#define VP_GS_ARG_INPUTS     9   /* VP_GS_INPUTS_PACK of the vertex records */
#define VP_GS_ARG_VIEW       10  /* gl_ViewIndex */
#define VP_GS_ARG_PROVOKE    11  /* flat inputs take a primitive's last vertex */
#define VP_GS_ARG_OFFSETS    13  /* not static: the scanned counts (gs_post) */
#define VP_GS_ARG_DENSE      14  /* not static: the dense primitive list (gs_post) */
#define VP_GS_ARG_IA         15  /* not static: the vertex stage's gfx_ia_t when a
                                     * restart index leaves its count on the device */
#define VP_GS_ARG_IN_LIST    16  /* list_input: the input primitive list */
#define VP_GS_ARG_SLOTS      17

/* Tessellation control stage. One kernel thread runs one output control point:
 * thread g of a launch is invocation g % out_verts of batch patch
 * patch_base + g / out_verts, and a CTA holds whole patches, so barrier() is the
 * CTA's. Input control point k of draw patch q is vertex record q * in_verts + k,
 * in_verts being the draw's patch size. The thread writes its per-vertex outputs
 * to the batch's control-point records -- patch p's point j is record
 * p * out_verts + j, in the vertex record layout (layout) -- and per-patch
 * outputs to the patch's patch record: the levels at VP_TS_PATCH_OUTER and
 * VP_TS_PATCH_INNER, then the patch varyings by location from
 * VP_TS_PATCH_VARYINGS, 16 bytes apiece. Its epilogue, after a barrier, has
 * invocation 0 process the patch's levels (gfx_tess_patch_setup) into the
 * batch's descriptors and counts when the launch passes them. */
struct vp_tcs_info {
   struct vp_vs_layout layout;   /* the per-vertex output record layout */
   unsigned out_verts;           /* OutputVertices */
   unsigned patch_stride;        /* bytes of a patch record */
   unsigned inputs;              /* VP_GS_IN_* built-ins read from vertex records */
   bool     barrier_nested;      /* a barrier inside control flow: one patch per CTA */
   /* The levels every patch gets, when each element is written with one
    * constant: outer[4] then inner[2]. levels_written holds the elements a
    * store writes or, through a dynamic index, may write; every other element
    * is 0. */
   bool     static_levels;
   unsigned levels_written;
   float    levels[6];
};

#define VP_TS_PATCH_OUTER    0u
#define VP_TS_PATCH_INNER    16u
#define VP_TS_PATCH_VARYINGS 32u

/* The control kernel's arg block (i64 slots). The descriptor table rides
 * VP_ARG_DESC, as for the vertex stage. */
#define VP_TCS_ARG_VSREC        0   /* the draw's vertex records */
#define VP_TCS_ARG_VSTRIDE      1   /* their stride, bytes */
#define VP_TCS_ARG_OUT          2   /* the batch's control-point records */
#define VP_TCS_ARG_PATCH        3   /* the batch's patch records */
#define VP_TCS_ARG_DESC_OUT     4   /* gfx_tess_patch_t per patch, 0 = no epilogue */
#define VP_TCS_ARG_COUNTS       5   /* uint32[3] per patch: points, primitives, units */
#define VP_TCS_ARG_PATCH_BASE   6   /* the launch's first patch in the batch */
#define VP_TCS_ARG_DRAW_PATCH   7   /* the batch's first patch in the draw */
#define VP_TCS_ARG_INST_PATCHES 9   /* patches per instance, 0 = one instance */
#define VP_TCS_ARG_INPUTS       10  /* VP_GS_INPUTS_PACK of the vertex records */
#define VP_TCS_ARG_VIEW         11  /* gl_ViewIndex */
#define VP_TCS_ARG_IN_VERTS     13  /* gl_PatchVerticesIn */
#define VP_TCS_ARG_MODE         14  /* GFX_TESS_MODE the evaluation stage sets */
#define VP_TCS_ARG_IA           15  /* the vertex stage's gfx_ia_t when a restart index
                                     * leaves the draw's patches on the device; 0 = none */
#define VP_TCS_ARG_SLOTS        16

/* Tessellation evaluation stage. One kernel thread runs one domain point of a
 * batch (gfx_tess_draw_t): it places the point itself (gfx_tess_eval_point),
 * reads its patch's control-point and patch records, and writes record g of
 * the batch's evaluation records in the vertex record layout (layout). In point
 * mode it also writes entry g of the primitive list. */
struct vp_tes_info {
   struct vp_vs_layout layout;   /* the output record layout */
   unsigned mode;                /* GFX_TESS_MODE */
   unsigned prim;                /* MESA_PRIM_POINTS, _LINES or _TRIANGLES rasterized */
   unsigned in_verts;            /* control points per patch, 0 = the control stage's */
   unsigned inputs;              /* VP_GS_IN_* built-ins read from control-point records */
};

#define VP_TES_ARG_CPREC        0   /* the batch's control-point records */
#define VP_TES_ARG_CPSTRIDE     1   /* their stride, bytes */
#define VP_TES_ARG_PATCH        2   /* the batch's patch records */
#define VP_TES_ARG_PATCH_STRIDE 3
#define VP_TES_ARG_DRAW         4   /* the batch's gfx_tess_draw_t */
#define VP_TES_ARG_OUT          5   /* the batch's evaluation records */
#define VP_TES_ARG_THREADS      6   /* domain points in the batch */
#define VP_TES_ARG_LIST         7   /* point mode: the primitive list */
#define VP_TES_ARG_INPUTS       10  /* VP_GS_INPUTS_PACK of the control-point records */
#define VP_TES_ARG_VIEW         11  /* gl_ViewIndex */
#define VP_TES_ARG_CP_PER       13  /* control points per patch (the control stage's) */
#define VP_TES_ARG_COUNT_ADDR   14  /* the batch's domain points on the device (uint32),
                                     * THREADS then a bound; 0 = THREADS */
#define VP_TES_ARG_SLOTS        16

/* Translate a tessellation control or evaluation shader and describe it. */
bool vp_nir_to_llvm_tcs(struct nir_shader *nir, char **out_ir, struct vp_tcs_info *info);
bool vp_nir_to_llvm_tes(struct nir_shader *nir, char **out_ir, struct vp_tes_info *info);

/* Where gl_PointSize, gl_ClipDistance and gl_CullDistance sit in the vertex
 * records a geometry shader reads, as bytes from a record's start. */
#define VP_GS_INPUTS_PACK(psize, clip, cull) \
   ((uint64_t)((psize) & 0xffffu) | ((uint64_t)((clip) & 0xffffu) << 16) | \
    ((uint64_t)((cull) & 0xffffu) << 32))

/* Task and mesh stages. The shader's body becomes an ordinary function --
 * vp_task_main or vp_mesh_main (GFX_TASK_ENTRY, GFX_MESH_ENTRY) -- that the
 * persistent stage kernel linked beside it (task_k, mesh_k: gfx_mesh_k.h) calls
 * once per workgroup with the workgroup's gfx_mesh_wg_t. The workgroup runs as
 * one CTA of `invocations` threads, linear in gl_LocalInvocationIndex.
 *
 * A task workgroup writes its payload at gfx_mesh_wg_t::payload in device
 * memory, which the mesh workgroups it launches read, and EmitMeshTasksEXT
 * writes its mesh grid and their count.
 *
 * A mesh workgroup writes vertex v's outputs into record v of its vertex
 * records, laid out as a vertex shader's (`layout`); primitive p's
 * per-primitive outputs into its primitive record p: gl_PrimitiveID, gl_Layer
 * and gl_ViewportIndex in the first slot's words 0-2, a generic output in its
 * location's slot as the fragment stage reads it; and its vertex indices into
 * list entry p. With a static primitive count (static_prims >= 0) the entries
 * are the draw's dense list, the indices already naming records across the
 * window; otherwise they hold the raw indices and, in aux, the cull flag, and
 * the stage kernel compacts the live primitives after the body. */
struct vp_mesh_info {
   /* Mesh: the vertex record layout. Its vpi_off, layer_off and primid_off
    * are the offsets in the primitive record, where setup and the fragment
    * stage read them for a mesh draw. */
   struct vp_vs_layout layout;
   unsigned block[3];            /* workgroup size */
   unsigned invocations;         /* its product */
   unsigned shared_size;         /* bytes of workgroup memory */
   unsigned payload_size;        /* bytes of task payload */
   /* mesh */
   unsigned prim_type;           /* MESA_PRIM_POINTS, _LINES or _TRIANGLES */
   unsigned prim_verts;          /* vertex indices per primitive: 1, 2 or 3 */
   unsigned max_vertices, max_prims;
   unsigned prim_stride;         /* bytes per primitive record, 0 = none written */
   int      static_prims;        /* primitives every workgroup emits, or -1 */
   bool     writes_cull;         /* the shader writes CullPrimitiveEXT */
   /* task: with fanout_fixed, the grid every workgroup launches (possibly
    * empty); otherwise the grid is decided at run time */
   bool     fanout_fixed;
   unsigned fanout[3];
   unsigned fanout_max;          /* task: the most mesh workgroups one workgroup launches */
};

/* Translate a task or mesh shader into its body function and describe it in
 * *info. */
bool vp_nir_to_llvm_mesh(struct nir_shader *nir, char **out_ir, struct vp_mesh_info *info);

/* Vertex stage: how many vertex invocations the draw actually has. Warps and
 * CTAs are filled, so more threads launch than that, and a thread past the end
 * has no vertex to shade. It sits in the first slot the vertex meanings above
 * leave free; the compute SSBO slots it overlaps are never read by a VS. */
#define VP_ARG_VS_COUNT  6

/* Vertex stage: the view index (gl_ViewIndex) of the draw -- the view a
 * multiview pass is replaying, 0 otherwise. The next slot the vertex meanings
 * leave free. */
#define VP_ARG_VS_VIEW   7

/* Byte pitch of one vortex::graphics::rast_prim_t record in the front end's
 * primitive buffer: the scissor rectangle (8B) + vec3e_t edges[3] (36B) +
 * rast_attribs_t {z,r,g,b,a,u,v,rhw,w0..w5} (14 planes x 12B = 168B) + facing
 * (4B) + rhw_scale (4B).
 *
 * Three consumers index primitive N by it -- the RASTER unit through the
 * PBUF_STRIDE DCR, and the fragment kernel's hardware- and software-raster
 * paths -- so it must be the record's whole size, trailing scalars included,
 * not just the part RASTER reads. A stride short of sizeof() leaves primitive 0
 * correct and makes every later primitive's edges alias the previous record's
 * tail, which drops it from the render with no diagnostic. vp_raster.cpp
 * static_asserts this against the ABI struct. */
#define VP_RAST_PRIM_STRIDE 220

/* A descriptor a compute kernel reaches through set-0's descriptor
 * buffer (constant-buffer index 1):
 *  - VP_DESC_BUFFER: an SSBO -- lp_jit_buffer{ptr,size} at `offset`.
 *  - VP_DESC_AS: an acceleration structure -- accel_struct device
 *    address at `offset`.
 *  - VP_DESC_IMAGE: a storage image -- lp_jit_image at `offset`; base at +0
 *    (aliases lp_jit_buffer.ptr), size derived from height*row_stride. */
enum vp_desc_kind { VP_DESC_BUFFER, VP_DESC_AS, VP_DESC_IMAGE };
struct vp_desc {
   unsigned          offset;   /* byte offset in the descriptor buffer */
   /* The constant-buffer index holding this descriptor = descriptor set + 1
    * (lavapipe binds set N's descriptor blob at constant-buffer index N+1). The
    * FS reaches it via load_const_buf_base_addr_lvp(cbuf_index); the relocation
    * must rewrite the lp_jit_buffer.ptr inside that set's blob, not always set 0. */
   unsigned          cbuf_index;
   enum vp_desc_kind kind;
   /* Byte multiplier for the descriptor's lp_jit_buffer.num_elements field (at
    * +8): an SSBO stores num_elements in bytes (1), a UBO in dwords (4, from
    * lp_jit_buffer_from_pipe_const's DIV_ROUND_UP(size, sizeof(float))). Used
    * by the descriptor relocation to size the device upload; 0 for AS/image. */
   unsigned          elem_bytes;
   /* True when this shader writes the descriptor: store_ssbo, an SSBO atomic,
    * an image store, or an image atomic. Only then does the device copy need
    * reading back into the host backing after the launch — a descriptor that is
    * only ever loaded holds the bytes it was uploaded with, and copying those
    * back is pure work. */
   bool              writable;
};
#define VP_MAX_DESCS 256

/* The constant-buffer index of descriptor set 0's blob, per the +1 offset
 * described above. */
#define VP_CBUF_SET0 1

/* Scan a NIR shader of any stage for the descriptors it accesses (load_ssbo /
 * store_ssbo / load_ubo / image access). Fills out[0..*num_out) with the
 * distinct ones found, capped at VP_MAX_DESCS. Each carries the constant-buffer
 * index it lives in, which the draw path uses to relocate blob by blob -- a
 * descriptor's offset means nothing without it, since two sets number their
 * bindings from zero independently. */
void vp_scan_descriptors(struct nir_shader *nir,
                         struct vp_desc *out, unsigned *num_out);

/* True when the shader touches more distinct descriptors than vp_scan_descriptors
 * can record. The ones past the limit are simply absent from its output, so the
 * relocation never sees them and the device is left holding host addresses --
 * translation refuses such a shader rather than running it on those. */
bool vp_descriptors_overflow(struct nir_shader *nir);

/* The highest constant-buffer index the shader reaches a descriptor through, or
 * 0 if it reaches none. Reaching past set 0 is ordinary for a vertex or fragment
 * shader, which receives a table of per-blob base addresses, and impossible for
 * compute, which does not -- so this reports the fact and the caller applies the
 * bound its stage actually has. */
unsigned vp_descriptors_max_cbuf(struct nir_shader *nir);

/* With divides on the TFU (vp_compile_tfu_div), computes the shader's fdiv as
 * x * frcp(y), for the translator to take frcp from the TFU and for frcp of a
 * constant to fold. Only 32-bit divides the shader leaves inexact are
 * rewritten, and none in a shader that preserves 32-bit denormals, which the
 * TFU reads as zero. Runs after the last algebraic pass. Returns progress. */
bool vp_nir_lower_fdiv_to_tfu(struct nir_shader *nir);

/* True when the shader has any texture instruction. */
bool vp_nir_uses_tex(struct nir_shader *nir);
/* True for a compute shader whose workgroups are single invocations that never
 * reach one another: no shared memory, no barrier that waits on other
 * invocations, no subgroup, derivative or ray-query operation. A dispatch of it
 * may run several workgroups as the lanes of one CTA (vp_nir_to_llvm then reads
 * gl_WorkGroupID.x as block id x * block dim x + thread id x). */
bool vp_nir_wg_packable(const struct nir_shader *nir);
/* True when the shader calls the gfx_sw ABI: a texture instruction, or a load
 * from an image of unknown format. */
bool vp_nir_uses_sw_abi(struct nir_shader *nir);
/* The fragment shader's texture descriptors as TEX stages (cbufs/offs hold
 * VX_TEX_STAGE_COUNT entries), or -1 when it samples bindlessly through its own
 * SW-sampler descriptors (the draw builds a heap). */
int vp_nir_fs_tex_stages(struct nir_shader *nir, unsigned *cbufs, unsigned *offs,
                         unsigned *smp_cbufs, unsigned *smp_offs);

/* A texture op's texture and sampler descriptors, each as (constant-buffer
 * index, byte offset) in its set's blob. A combined image sampler names the same
 * descriptor twice; a separate sampler (VK_DESCRIPTOR_TYPE_SAMPLER) another. */
struct vp_tex_pair {
   unsigned tex_cbuf, tex_off;
   unsigned smp_cbuf, smp_off;
};

/* The distinct pairs the shader samples through a separate sampler, in
 * first-use order, in *out (malloc'd, NULL for none; the caller frees it);
 * returns how many, or -1 when out of memory. An op with a descriptor indexed
 * at run time has no pair: it samples through a partner (vp_nir_tex_partners)
 * or, for a combined descriptor, through that descriptor's own sampler state. */
int vp_nir_tex_pairs(struct nir_shader *nir, struct vp_tex_pair **out);

/* Texture-class kernel variants. A compute kernel whose every texture op
 * names its descriptors at fixed places (vp_tex_instr_pair) can be compiled
 * for the classes of the textures a dispatch binds there: the descriptor tests
 * of its descriptor-mode TEX path become constants, so each class gets a
 * sample loop -- and a register allocation -- of its own, with no arm of
 * another class in it. The class of one texture, a key byte, from its
 * gfx_sw_texstate_t (vp_tex_key_of): */
#define VP_TEXKEY_VALID      0x80u   /* the byte names a class (0: no key) */
#define VP_TEXKEY_ROUTE      0x03u   /* how the unit returns it: */
#define VP_TEXKEY_ROUTE_N    0u      /*   one packed A8R8G8B8 word */
#define VP_TEXKEY_ROUTE_W2   1u      /*   wide: R,G halves (HW_WIDE) */
#define VP_TEXKEY_ROUTE_W4   2u      /*   wide, a second op for B,A (HW_WIDE4) */
#define VP_TEXKEY_ROUTE_SW   3u      /*   not on the unit: no HW_DESC */
#define VP_TEXKEY_SWZ_ID     0x04u   /* identity swizzle */
#define VP_TEXKEY_UNNORM     0x08u   /* unnormalized coordinates */
#define VP_TEXKEY_ANISO      0x10u   /* maxAnisotropy above 1 */
#define VP_TEXKEY_NPOT       0x20u   /* mip-0 width or height not its logdim's power of two */
#define VP_TEXKEY_SEAM_LINEAR 0x40u  /* seamless with a bilinear mag or min filter: a cube
                                      * sample may need its neighbour faces (the vote and edge
                                      * arm of emit_tex_cube_arms); without it a nearest
                                      * variant compiles neither */
#define VP_TEX_KEYS_MAX      4u

/* The identity view's swizzle word (gfx_sw_texstate_t.swizzle: r | g<<3 |
 * b<<6 | a<<9, each a PIPE_SWIZZLE_*). The host's key (VP_TEXKEY_SWZ_ID) and
 * the translator's fast arm and key check must agree on it. */
#define VP_TEX_SWIZZLE_IDENTITY (0u | 1u << 3 | 2u << 6 | 3u << 9)

/* The fixed descriptor pairs a kernel samples, and per pair the class it is
 * compiled for. */
struct vp_tex_keys {
   unsigned n;
   struct vp_tex_pair pair[VP_TEX_KEYS_MAX];
   uint8_t key[VP_TEX_KEYS_MAX];
};

/* Fill out->pair with the distinct pairs of the kernel's texture ops (keys 0)
 * and return true when every op has one and there are 1..VP_TEX_KEYS_MAX. */
bool vp_nir_tex_keyed(struct nir_shader *nir, struct vp_tex_keys *out);

/* vp_nir_to_llvm for a compute kernel compiled for `keys` (NULL: the generic
 * kernel, as vp_nir_to_llvm). With `check`, each keyed sample also compares the
 * class of the texture it reads with its key and flags a mismatch at
 * VP_DESC_SLOT_TEXKEY. `plain`: unweighted software-sampler branches and no
 * invariant marks on launch data beyond the translation table and texstate
 * loads (for a kernel that may take a software route: the generic kernel of a
 * texture-class shader, or a texture-sampling kernel without variants). */
bool vp_nir_to_llvm_keyed(struct nir_shader *nir, char **out_ir, bool device_scratch,
                          const struct vp_tex_keys *keys, bool check, bool plain);

/* The constant-buffer indices (descriptor blobs) the shader's texture handles
 * come from, as a mask: the blobs whose slot sideband its ops read. */
uint32_t vp_nir_tex_handle_blobs(struct nir_shader *nir);

/* The fixed half of an op that samples one descriptor indexed at run time with
 * one at a fixed place: the sampler, for an indexed texture, or the texture,
 * for an indexed sampler. */
enum vp_tex_partner_kind { VP_TEX_PARTNER_SAMPLER, VP_TEX_PARTNER_TEXTURE };
struct vp_tex_partner {
   unsigned kind;          /* enum vp_tex_partner_kind */
   unsigned cbuf, off;     /* the fixed descriptor */
};
#define VP_MAX_TEX_PARTNERS 8

/* The distinct partners the shader's texture ops take, in first-use order, up
 * to `cap`; returns how many, or -1 past `cap` or for an op whose texture and
 * separate sampler are both indexed at run time. */
int vp_nir_tex_partners(struct nir_shader *nir, struct vp_tex_partner *out, unsigned cap);
/* True when the shader reaches memory through a host address it must translate
 * on the device: a buffer device address, or a buffer or image descriptor whose
 * place in its set is computed at run time (an indexed descriptor array), which
 * the relocation, working from constant offsets, never rewrites. */
bool vp_nir_uses_addr_table(struct nir_shader *nir);

/* Does the shader load or store an image whose format it does not know through
 * a descriptor indexed at run time? That access reads the view's format from
 * the slot sideband (VP_DESC_SLOT_SIDEBAND). */
bool vp_nir_typeless_indexed(struct nir_shader *nir);

/* The constant buffers -- descriptor blobs -- from which the shader reaches a
 * storage image through a descriptor indexed at run time, one bit per buffer
 * index; UINT32_MAX when an address comes from no known blob. The device
 * translates such an image's host address itself, so the launch cannot see
 * which view it reads. */
uint32_t vp_nir_indexed_image_cbufs(struct nir_shader *nir);

/* Locate the FS's TEX-stage-0 sampled-image descriptor (cbuf_index, byte offset)
 * from its nir_tex_src_texture_handle, so a draw can read lp_jit_texture.base and
 * select the actually-sampled texture. Returns false if the FS has no bindless
 * texture handle (single-texture / non-bindless path uses the captured cur_tex). */
bool vp_scan_tex_descriptor(struct nir_shader *nir,
                            unsigned *cbuf_index, unsigned *offset);

/* Bitmask of set_shader_buffers slots read via constant-index load_ssbo/
 * store_ssbo (the RT trace-ray command buffer). See the definition. */
unsigned vp_scan_trace_cmd_slots(struct nir_shader *nir);

/* Lower Vulkan ray-query NIR (rq_*, left intact by lavapipe in the stages of
 * pipe_caps::driver_ray_query_stages) into
 * the Vortex RTU vendor intrinsics (vortex_rt_wtrace/wait/get/cb_ret),
 * which vp_nir_to_llvm emits as CUSTOM1 .insn ops. Returns true if it
 * changed the shader. No-op (returns false) when the shader has no ray
 * queries. A query traces where it is initialized, or with lazy, at its first
 * rayQueryProceedEXT. See vp_nir_lower_ray_tracing_to_rtu.c. */
bool vp_nir_lower_ray_tracing_to_rtu(struct nir_shader *nir, bool lazy);

/* Whether a ray query runs inside the loop where a ray-tracing launch services
 * its own trace's candidates (the loop holding that trace's CONTINUE), i.e. in
 * an inlined any-hit or intersection stage, where the launch's own trace is
 * still open. Call before vp_nir_lower_ray_tracing_to_rtu. */
bool vp_nir_ray_query_in_candidate_loop(struct nir_shader *nir);

/* The most RTU traces one warp running the shader can hold open at once, plus
 * the launch's own trace when a query runs inside its candidate loop;
 * VP_RTU_TRACES_UNBOUNDED when a part of the warp may issue a trace again while
 * the one it issued before is open. A warp may hold at most
 * VX_CAPS_RTU_TRACE_DEPTH; a shader that could hold more would wait at its
 * next TRACE for a trace only it can close. lazy counts the traces the
 * lowering's lazy mode issues. Call before vp_nir_lower_ray_tracing_to_rtu. */
#define VP_RTU_TRACES_UNBOUNDED 0xffu
unsigned vp_nir_rtu_traces_open(struct nir_shader *nir, bool lazy);

/* Whether 2D anisotropic samples take the shader sampler loop
 * (VORTEXPIPE_TEX_ANISO=sw); otherwise the TEX unit composes them. */
bool vp_tex_aniso_sw(void);

#ifdef __cplusplus
}
#endif

#endif /* VP_NIR_TO_LLVM_H */
