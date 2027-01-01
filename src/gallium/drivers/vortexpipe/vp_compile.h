/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_compile -- Phase 2 #4b: drive LLVM IR -> Vortex .vxbin.
 */

#ifndef VP_COMPILE_H
#define VP_COMPILE_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile LLVM-IR text (a Vortex KMU kernel module, as produced by
 * vp_nir_to_llvm) into a Vortex .vxbin image linked at `startup_addr`.
 * On success returns true and stores a malloc'd blob + size in
 * *out_blob / *out_size; release it with vp_free_blob().
 *
 * `startup_addr` is the device VMA the kernel image is linked at. Stages
 * that co-reside in one device-orchestrated draw must use distinct bases so
 * their images don't overlap: VP_STARTUP_FS (0x80000000) for the fragment
 * shader / compute, VP_STARTUP_VS (0x80400000) for the vertex shader (the
 * embedded front end already occupies 0x80200000). */
#define VP_STARTUP_FS  0x80000000ull
#define VP_STARTUP_VS  0x80400000ull
/* The geometry shader's kernel, which runs between the vertex kernel and the
 * front end in the same draw. */
#define VP_STARTUP_GS  0x80600000ull
/* The tessellation control and evaluation kernels, which run between the vertex
 * kernel and the geometry kernel or the front end in the same draw. */
#define VP_STARTUP_TCS 0x80800000ull
#define VP_STARTUP_TES 0x80a00000ull
/* link_gfx_sw: co-compile the gfx_v2 §5 software-fallback C ABI
 * ($VORTEX_HOME/sw/gfx/gfx_sw_abi.cpp) into the kernel so the FS's
 * gfx_tex_sample_sw / gfx_om_fragment_sw calls resolve and inline (the divergent
 * OM merge needs the Vortex divergence pass over the whole kernel). Set when any
 * unit is routed to software; ignored otherwise (--gc-sections drops it).
 * full_budget: as for vp_compile_vxbin_defs below. */
bool vp_compile_vxbin(const char *llvm_ir, unsigned long long startup_addr,
                      bool link_gfx_sw, bool full_budget, void **out_blob,
                      size_t *out_size);

/* What vp_compile_vxbin_linked co-compiles into the kernel: the software
 * fallback ABI (as link_gfx_sw above), and the tessellator's C ABI
 * ($VORTEX_HOME/sw/gfx/gfx_tess_abi.cpp), which the tessellation stages call;
 * and `stage_src` -- a compile unit of $VORTEX_HOME/sw/gfx, or NULL -- compiled
 * and linked beside the IR. A task or mesh shader's IR is the body that unit's
 * stage kernel calls (gfx_task_k.cpp, gfx_mesh_k.cpp). */
#define VP_LINK_GFX_SW   (1u << 0)
#define VP_LINK_GFX_TESS (1u << 1)
bool vp_compile_vxbin_linked(const char *llvm_ir, unsigned long long startup_addr,
                             unsigned link, const char *stage_src, void **out_blob,
                             size_t *out_size);

/* vp_compile_vxbin_linked with `defs` -- preprocessor definitions, or NULL --
 * added to the co-compiled software units' command line and to the cache key:
 * GFX_OM_RT_FMT<k> builds the software merger for attachment k's format. A draw
 * stage's register budget is chosen as for one-warp CTAs (the model the fit
 * check uses; vp_compile_vxbin_block), unless `full_budget`: a kernel whose
 * linked helpers run in its hot path (tessellation, a textured vertex or
 * geometry kernel, a fragment variant routed to software) keeps the device's
 * budget. */
bool vp_compile_vxbin_defs(const char *llvm_ir, unsigned long long startup_addr,
                           unsigned link, const char *stage_src, const char *defs,
                           bool full_budget, void **out_blob, size_t *out_size);

/* vp_compile_vxbin_linked for a kernel launched as CTAs of `block_threads`
 * threads -- a compute or ray-tracing workgroup, a task or mesh workgroup --
 * that each take `lmem_bytes` of local memory: compiled for at most
 * vp_compile_regs_for_block of them, so the launch fits the register file, and
 * for fewer where that lets a core hold more of its CTAs at little spill cost
 * (occupancy first). */
bool vp_compile_vxbin_block(const char *llvm_ir, unsigned long long startup_addr,
                            unsigned link, const char *stage_src, unsigned block_threads,
                            unsigned lmem_bytes, void **out_blob, size_t *out_size);

/* The x registers per thread a .vxbin's code names (its VXREGS trailer), which
 * the loader runs it with; 32 for an image without the trailer. */
unsigned vp_vxbin_regs_named(const void *blob, size_t size);

void vp_free_blob(void *blob);

/* True when $MESA_VORTEX_XLEN selects rv64 (otherwise rv32). Single
 * source of truth for the target XLEN -- both vp_compile_vxbin and
 * the LLVM codegen in vp_nir_to_llvm consult this. Mesa-namespaced
 * env var so it doesn't collide with the linked Vortex runtime. */
bool vp_xlen_is_64(void);

/* The device implements Zacas (amocas): kernels then compile with it, so a
 * compare-and-swap is one atomic rather than an LR/SC retry loop -- a loop the
 * toolchain expands after its divergence passes, which breaks it whenever more
 * than one lane runs it. Set once, when the screen opens the device. */
void vp_compile_set_zacas(bool zacas);
/* The device implements Zfhmin (VX_ISA_EXT_ZFHMIN): kernels then compile with
 * it, so a half converts to and from f32 in one fcvt rather than an integer
 * sequence or a library call. Set once, when the screen opens the device. */
void vp_compile_set_zfhmin(bool on);
bool vp_compile_zfhmin(void);
/* The device's x registers per thread (VX_CAPS_NUM_RV_REGS): the most a shader
 * is compiled for (-riscv-vortex-max-regs); fewer where a core then holds more
 * of its warps at little spill cost. 32 leaves the flag off. */
void vp_compile_set_rv_regs(unsigned regs);
/* The register file a core places a kernel's warps in: threads per warp
 * (VX_CAPS_NUM_THREADS), warp slots (VX_CAPS_NUM_WARPS), and
 * VX_CAPS_REG_FILE_ROWS / _PARTS / _ALIGN; 0 where the device does not report it. */
void vp_compile_set_reg_file(unsigned threads, unsigned warps, unsigned rows,
                             unsigned parts, unsigned align);
/* A core's local memory (VX_CAPS_LOCAL_MEM_SIZE), which bounds the CTAs it
 * holds by their workgroup memory, 0 where the device does not report it; and
 * the alignment of a CTA's slot in it (VX_CAPS_CACHE_LINE_SIZE). */
void vp_compile_set_lmem(uint64_t bytes, unsigned slot_align);
/* Launch bounds: the registers to compile a kernel of `block_threads`-thread
 * workgroups for. A launch whose workgroup's warps do not all fit the register
 * file is refused (VX_ERR_OUT_OF_RESOURCES), so the count is:
 *  - the device's, when they fit at it;
 *  - else the largest count -riscv-vortex-max-regs takes at which they fit;
 *  - else the device's (no count fits), as also for 0 threads (the size is not
 *    known at compile time). */
unsigned vp_compile_regs_for_block(unsigned block_threads);
/* The TEX unit decodes the extended formats (VX_ISA_EXT_TEX_FMT); without it no
 * shader emits the wide-format sampling arm. */
void vp_compile_set_tex_fmt(bool on);
bool vp_compile_tex_fmt(void);
/* Descriptor-mode TEX (VX_ISA_EXT_TEX_DESC): compute and ray-tracing samples of a
 * unit-readable descriptor go to the TEX unit by descriptor address. */
void vp_compile_set_tex_desc(bool on);
bool vp_compile_tex_desc(void);
/* Descriptor-mode depth compare (VX_ISA_EXT_TEX_DESC_CMP): 2D shadow textureLod
 * samples of such a descriptor take the unit's compare by descriptor too. */
void vp_compile_set_tex_desc_cmp(bool on);
bool vp_compile_tex_desc_cmp(void);

/* The device has a TFU (`math`; vp_screen.c): shaders compile with xvortextfu
 * and take exp2, log2, pow, sin and cos from it. With `div`, its rcp keeps up
 * with the divider, so reciprocals and divides run on it too; with `rsq`, its
 * rsqrt keeps up with the square-root unit, so reciprocal square roots do.
 * Set once, when the screen opens the device. */
void vp_compile_set_tfu(bool math, bool div, bool rsq);
bool vp_compile_tfu(void);
bool vp_compile_tfu_div(void);
bool vp_compile_tfu_rsq(void);

/* The device runs every 64-bit integer atomic as one AMO: native .D on a
 * 64-bit device, register-pair .D (AMO64) on a 32-bit one. The int64-atomic
 * lowering in vp_nir_to_llvm checks this; when it is false the shader has no
 * 64-bit-atomic path and the translation fails visibly rather than emitting a
 * form the device would trap. Set once, when the screen opens the device. */
void vp_compile_set_int64_atomics(bool enable);
bool vp_has_int64_atomics(void);

#ifdef __cplusplus
}
#endif

#endif /* VP_COMPILE_H */
