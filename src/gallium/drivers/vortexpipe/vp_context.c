/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vortexpipe context interception.
 *
 * vp_context_create() wraps llvmpipe's context: it records the
 * llvmpipe originals and installs vortexpipe overrides for the
 * compute hooks:
 *   - create_compute_state : NIR -> SPIR-V -> .vxbin
 *   - launch_grid          : vx_enqueue_launch
 */

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vp_private.h"
#include "vortex.h"          /* vx_dcr_read: a DCR read that carries its cluster tag */
#include "llvmpipe/lp_flush.h"
#include "llvmpipe/lp_fence.h"   /* lp_fence_wait: a query's counts are final */
#include "llvmpipe/lp_query.h"   /* llvmpipe_query, llvmpipe_check_render_cond */
#include "llvmpipe/lp_context.h" /* llvmpipe_context */
#include "llvmpipe/lp_texture.h"   /* llvmpipe_resource_is_texture */
#include "llvmpipe/lp_jit.h"       /* lp_jit_texture_from_pipe */
#include "draw/draw_context.h"      /* draw_so_target: llvmpipe's stream-output target */
#include "gallivm/lp_bld_jit_types.h" /* lp_descriptor, lp_texture_handle */
#include "gallivm/lp_bld_type.h"      /* lp_native_vector_width: llvmpipe's subgroup */
#include "vp_nir_to_llvm.h"
#include "vp_compile.h"
#include "vp_launch.h"
#include "vp_raster.h"
#include "gfx_frontend_abi.h" /* SETUP_CULL_* device face-cull modes */
#include "gfx_tess.h"         /* GFX_TESS_MODE_* */
#include "gfx_tex_desc.h"     /* descriptor-mode TEX: HW_LAYOUT index, canonical layouts */

#include "pipe/p_state.h"     /* full struct pipe_compute_state */
#include "util/u_dual_blend.h"
#include "util/bitset.h"
#include "util/format/u_formats.h"  /* PIPE_FORMAT_* */
#include "util/format/u_format.h"   /* util_format_read_4ub (source-format decode) */
#include "util/blend.h"             /* PIPE_BLENDFACTOR_*, PIPE_BLEND_* */
#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_memory.h"
#include "util/u_inlines.h"   /* pipe_buffer_map / unmap */
#include "util/u_prim.h"      /* u_trim_pipe_prim */
#include "util/box.h"
#include "util/u_framebuffer.h"
#include "util/u_pack_color.h"
#include "util/log.h"

#include "nir.h"
#include "nir_builder.h"
#include "compiler/glsl_types.h"

/* ---- verbose tracing ------------------------------------------------ */

void
vp_dbg(const char *fmt, ...)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = getenv("VORTEXPIPE_DEBUG") != NULL;
   if (!enabled)
      return;

   va_list ap;
   va_start(ap, fmt);
   mesa_log_v(MESA_LOG_INFO, "MESA", fmt, ap);
   va_end(ap);
}

/* ---- pointer-keyed side registry ------------------------------------ */

static simple_mtx_t vp_reg_mtx = SIMPLE_MTX_INITIALIZER;
static struct hash_table *vp_reg;          /* void* key -> vp_screen|vp_context */

void
vp_reg_put(const void *key, void *data)
{
   simple_mtx_lock(&vp_reg_mtx);
   if (!vp_reg)
      vp_reg = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(vp_reg, key, data);
   simple_mtx_unlock(&vp_reg_mtx);
}

void *
vp_reg_get(const void *key)
{
   void *data = NULL;
   simple_mtx_lock(&vp_reg_mtx);
   if (vp_reg) {
      struct hash_entry *e = _mesa_hash_table_search(vp_reg, key);
      if (e)
         data = e->data;
   }
   simple_mtx_unlock(&vp_reg_mtx);
   return data;
}

void
vp_reg_del(const void *key)
{
   simple_mtx_lock(&vp_reg_mtx);
   if (vp_reg) {
      struct hash_entry *e = _mesa_hash_table_search(vp_reg, key);
      if (e)
         _mesa_hash_table_remove(vp_reg, e);
   }
   simple_mtx_unlock(&vp_reg_mtx);
}

/* ---- compute-hook overrides ----------------------------------------- */

/* Module residency, defined with the graphics hooks below. Compute needs both
 * because a compute kernel and a fragment shader are loaded at the same fixed
 * device address, so whichever is resident must give it up before the other
 * can load. */
static void vp_cso_evict_module(struct vp_cso *cso);
static void vp_gs_evict_other(struct vp_cso *cso, const struct vp_gs_variant *keep);
static void vp_fs_variant_make_resident(struct vp_cso *cso, int want);
static void vp_release_startup_fs(struct vp_context *vp);
static void vp_forget_startup_fs(struct vp_context *vp, const struct vp_cso *cso);

static const char *const vp_cpu_reason_name[VP_CPU_REASON_COUNT];

/* ---- texture-class kernel variants ------------------------------------ *
 * A compute kernel whose texture ops all name fixed descriptor pairs is
 * compiled per class of the textures a dispatch binds there (struct
 * vp_tex_keys): the descriptor tests of its TEX path fold to constants, so
 * each class has a sample loop and a register allocation of its own. The
 * generic kernel runs what no variant covers. VORTEXPIPE_TEX_VARIANTS=0 turns
 * the variants off; VORTEXPIPE_TEX_KEY_CHECK=1 makes every keyed op check the
 * class of the descriptor it reads and the dispatch abort on a mismatch
 * (VORTEXPIPE_TEX_KEY_BAD=1 or =seam is its known-bad control, see
 * vp_cs_compile). */

static bool
vp_cs_variants_on(const struct vp_screen *vps)
{
   static int env = -1;
   if (env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_VARIANTS");
      env = !(e && e[0] == '0');
   }
   return env && vps && vps->has_tex_desc && vp_compile_tex_desc();
}

static bool
vp_tex_key_check(void)
{
   static int env = -1;
   if (env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_KEY_CHECK");
      env = e && e[0] == '1';
   }
   return env;
}

/* The class of a texture as its descriptor-mode TEX path tests it
 * (VP_TEXKEY_*): the translator folds exactly these tests on a key, and its
 * VORTEXPIPE_TEX_KEY_CHECK code classifies the same words the same way. */
static uint8_t
vp_tex_key_of(const gfx_sw_texstate_t *ts)
{
   const uint32_t f = ts->filter;
   const unsigned route = !(f & GFX_SW_TEX_FILTER_HW_DESC)  ? VP_TEXKEY_ROUTE_SW
                        : !(f & GFX_SW_TEX_FILTER_HW_WIDE)  ? VP_TEXKEY_ROUTE_N
                        : !(f & GFX_SW_TEX_FILTER_HW_WIDE4) ? VP_TEXKEY_ROUTE_W2
                                                            : VP_TEXKEY_ROUTE_W4;
   uint8_t k = VP_TEXKEY_VALID | route;
   if (ts->swizzle == VP_TEX_SWIZZLE_IDENTITY)
      k |= VP_TEXKEY_SWZ_ID;
   if (f & GFX_SW_TEX_FILTER_UNNORM)
      k |= VP_TEXKEY_UNNORM;
   if (ts->aniso > 1)
      k |= VP_TEXKEY_ANISO;
   const uint32_t p2w = 1u << (ts->logdim & 31u), p2h = 1u << ((ts->logdim >> 16) & 31u);
   if ((ts->width && ts->width != p2w) || (ts->height && ts->height != p2h))
      k |= VP_TEXKEY_NPOT;
   if ((f & GFX_SW_TEX_FILTER_SEAMLESS) &&
       (f & (VX_TEX_FILTER_BILINEAR | GFX_SW_TEX_FILTER_MIN_BILINEAR)))
      k |= VP_TEXKEY_SEAM_LINEAR;
   return k;
}

/* Compile the kernel for `key` (in cs_keys pair order), or the generic kernel
 * for NULL, into *out; `built` (with a key) receives the key compiled, which
 * VORTEXPIPE_TEX_KEY_BAD corrupts. */
static bool
vp_cs_compile(const struct vp_cso *cso, const uint8_t *key, uint8_t *built,
              void **out, size_t *out_size)
{
   *out = NULL;
   *out_size = 0;
   struct vp_tex_keys keys = cso->cs_keys;
   if (key) {
      memcpy(keys.key, key, sizeof keys.key);
      /* VORTEXPIPE_TEX_KEY_BAD: the known-bad control of the check -- every
       * variant is compiled for the wrong class, so a run with
       * VORTEXPIPE_TEX_KEY_CHECK=1 must abort. 1: the swizzle class; seam:
       * the seamless-linear class (a linear cube variant then drops its edge
       * arm). */
      const char *bad = getenv("VORTEXPIPE_TEX_KEY_BAD");
      const uint8_t bad_bit = !bad ? 0 : bad[0] == '1' ? VP_TEXKEY_SWZ_ID :
                              !strcmp(bad, "seam") ? VP_TEXKEY_SEAM_LINEAR : 0;
      if (bad_bit) {
         if (vp_tex_key_check()) {
            for (unsigned i = 0; i < keys.n; i++)
               keys.key[i] ^= bad_bit;
         } else {
            mesa_logw("vortexpipe: VORTEXPIPE_TEX_KEY_BAD ignored without "
                      "VORTEXPIPE_TEX_KEY_CHECK=1");
         }
      }
   }
   if (key && built)
      memcpy(built, keys.key, VP_TEX_KEYS_MAX);
   struct nir_shader *nir = nir_shader_clone(NULL, cso->cs_nir);
   if (!nir)
      return false;
   char *ir = NULL;
   bool ok = false;
   /* the generic kernel runs the software routes: plain */
   if (vp_nir_to_llvm_keyed(nir, &ir, cso->rt_launch, key ? &keys : NULL,
                            key && vp_tex_key_check(), !key)) {
      ok = vp_compile_vxbin_block(ir, VP_STARTUP_FS,
                                  vp_nir_uses_sw_abi(nir) ? VP_LINK_GFX_SW : 0u, NULL,
                                  cso->cs_wg_threads, cso->lmem_size, out, out_size);
      if (!ok)
         mesa_loge("vortexpipe: .vxbin compile failed (%s kernel)",
                   key ? "texture-class" : "generic");
   } else {
      mesa_logw("vortexpipe: NIR->LLVM unavailable (%s kernel)",
                key ? "texture-class" : "generic");
   }
   vp_free_ir(ir);
   ralloc_free(nir);
   return ok;
}

/* The kernel a dispatch of `cso` runs, made its image (cso->vxbin): the
 * variant for the classes of the textures bound at its pairs -- compiled on
 * first need while the table has room -- else the generic kernel, compiled on
 * first need. True when it is a variant. vxbin stays NULL when neither
 * compiles. */
static bool
vp_cs_select(struct vp_cso *cso, const struct vp_cbufs *cb)
{
   uint8_t key[VP_TEX_KEYS_MAX] = { 0 };
   bool keyed = true;
   for (unsigned i = 0; keyed && i < cso->cs_keys.n; i++) {
      const struct vp_tex_pair *p = &cso->cs_keys.pair[i];
      /* Classify the entry the launch uploads and the kernel reads: a separate
       * pair's (vp_build_tex_pairs, in cso->tex_pairs order), or a combined
       * slot's heap entry (vp_build_tex_heap). None: the generic kernel. */
      const gfx_sw_texstate_t *ts = NULL;
      if (p->tex_cbuf != p->smp_cbuf || p->tex_off != p->smp_off) {
         for (unsigned k = 0; !ts && cb->pairs && k < cso->num_tex_pairs; k++)
            if (!memcmp(&cso->tex_pairs[k], p, sizeof *p))
               ts = &cb->pairs[k];
      } else if (p->tex_cbuf < GFX_FS_DESC_SLOTS) {
         const struct vp_tex_heap *h = &cb->heap[p->tex_cbuf];
         for (uint32_t k = 0; !ts && k < h->count; k++)
            if (h->slot[k] == p->tex_off)
               ts = &h->entries[k];
      }
      /* an all-zero pair entry is the null view: no HW_DESC, a software route */
      key[i] = ts ? vp_tex_key_of(ts) : 0;
      /* A software-route texture keeps the shared sampler path of the generic
       * kernel: specializing its loop removes no descriptor work worth having
       * (the sampler call dominates) and costs throughput. Only hardware
       * routes take a variant. */
      if (!ts || (key[i] & VP_TEXKEY_ROUTE) == VP_TEXKEY_ROUTE_SW)
         keyed = false;
   }

   void *img = NULL;
   size_t img_size = 0;
   bool variant = false;
   if (keyed) {
      int found = -1;
      for (unsigned i = 0; i < cso->num_cs_variants; i++) {
         if (!memcmp(cso->cs_variants[i].key, key, sizeof key)) {
            found = (int)i;
            break;
         }
      }
      if (found < 0 && cso->num_cs_variants < VP_MAX_CS_VARIANTS) {
         struct vp_cs_variant *v = &cso->cs_variants[cso->num_cs_variants];
         memset(v, 0, sizeof *v);
         memcpy(v->key, key, sizeof key);
         found = (int)cso->num_cs_variants++;
         uint8_t built[VP_TEX_KEYS_MAX] = { 0 };
         if (vp_cs_compile(cso, key, built, &v->vxbin, &v->vxbin_size))
            vp_dbg("vortexpipe: compiled texture-class variant %d (key %02x %02x %02x %02x) "
                   "-> %zu-byte .vxbin, %u registers", found, built[0], built[1], built[2],
                   built[3], v->vxbin_size, vp_vxbin_regs_named(v->vxbin, v->vxbin_size));
      } else if (found < 0) {
         vp_dbg("vortexpipe: texture-class variant table full; the generic kernel runs");
      }
      if (found >= 0 && cso->cs_variants[found].vxbin) {
         img = cso->cs_variants[found].vxbin;
         img_size = cso->cs_variants[found].vxbin_size;
         variant = true;
      }
   }
   if (!img) {
      if (!cso->cs_generic_tried) {
         cso->cs_generic_tried = true;
         if (vp_cs_compile(cso, NULL, NULL, &cso->cs_generic, &cso->cs_generic_size))
            vp_dbg("vortexpipe: compiled the generic kernel -> %zu-byte .vxbin, %u registers",
                   cso->cs_generic_size,
                   vp_vxbin_regs_named(cso->cs_generic, cso->cs_generic_size));
      }
      img = cso->cs_generic;
      img_size = cso->cs_generic_size;
   }
   if (img != cso->vxbin) {
      /* one image at the compute address at a time */
      vp_cso_evict_module(cso);
      cso->vxbin = img;
      cso->vxbin_size = img_size;
   }
   return variant;
}

/* create_compute_state returns a struct vp_cso* (llvmpipe's cso +
 * the compiled Vortex .vxbin); bind/delete unwrap it. */
static void *
vp_create_compute_state(struct pipe_context *pipe,
                        const struct pipe_compute_state *state)
{
   struct vp_context *vp = vp_reg_get(pipe);

   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;   /* OOM -- vkCreateComputePipelines fails cleanly */
   /* The device's own copy of the shader, lowered for a warp rather than for
    * llvmpipe's vector width (vp_finalize_nir). Taken before llvmpipe is handed
    * the original, because Gallium transfers NIR ownership here and the passes
    * below rewrite what they are given. A miss falls back to the shader
    * llvmpipe finalized. */
   struct nir_shader *cs_nir = NULL;
   if (state->ir_type == PIPE_SHADER_IR_NIR) {
      cs_nir = vp_screen_take_dev_nir(pipe->screen,
                                      (struct nir_shader *)state->prog);
      if (!cs_nir)
         cs_nir = nir_shader_clone(NULL, (struct nir_shader *)state->prog);
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen,
                                                    (struct nir_shader *)state->prog,
                                                    &cso->rtu_refusal);
   }

   /* llvmpipe runs the software fallback where there is one; the driver form
    * is then vortexpipe's alone, and freed once the device copy is taken. */
   struct pipe_compute_state lp_state = *state;
   if (state->fallback_nir) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.prog = state->fallback_nir;
      lp_state.static_shared_mem = state->fallback_nir->info.shared_size;
      lp_state.fallback_nir = NULL;
   }
   /* llvmpipe runs a dispatch at its vector width; a shader that requires
    * another subgroup size (lavapipe's acceleration-structure builds,
    * specialized for the warp) has no software fallback. */
   const unsigned lp_sg = lp_native_vector_width / 32;
   const unsigned req = lp_state.ir_type == PIPE_SHADER_IR_NIR
      ? ((const struct nir_shader *)lp_state.prog)->info.subgroup_size : 0u;
   cso->lp_subgroup_ok = req < SUBGROUP_SIZE_REQUIRE_4 || req == lp_sg;

   cso->lp_cso = vp->lp_create_compute_state(pipe, &lp_state);
   if (state->fallback_nir)
      ralloc_free((void *)state->prog);

   if (cs_nir && cso->rtu_refused) {
      mesa_logw("vortexpipe: compute shader holds RTU traces the device cannot run (%s); "
                "it runs on llvmpipe", vp_cpu_reason_name[cso->rtu_refusal]);
      ralloc_free(cs_nir);
      cs_nir = NULL;
   }

   /* A shader built for a subgroup size the warp does not have reasons about
    * the wrong lanes on the device. The API offers only the warp width, so
    * this is a driver-internal kernel specialized for llvmpipe, which runs it. */
   const struct vp_screen *vps = vp_reg_get(pipe->screen);
   const unsigned req_sg = cs_nir ? cs_nir->info.subgroup_size : 0u;
   if (cs_nir && vps && vps->hw_num_threads && req_sg >= SUBGROUP_SIZE_REQUIRE_4 &&
       req_sg != vps->hw_num_threads) {
      mesa_logw("vortexpipe: compute shader requires %u-lane subgroups, the warp is %u; "
                "shader runs on llvmpipe", req_sg, vps->hw_num_threads);
      ralloc_free(cs_nir);
      cs_nir = NULL;
   }

   /* Translate NIR -> LLVM IR -> Vortex .vxbin and retain it. */
   if (cs_nir) {
      char *ir = NULL;
      /* VK_KHR_zero_initialize_workgroup_memory: a `shared` var with a null
       * initializer must read back as zero. Vortex LMEM is not cleared between
       * dispatches, so emit the standard cooperative zeroing pass (store_shared
       * of zeros strided by local_invocation_index + a workgroup barrier). Align
       * the region up to the 16B store granularity; the LMEM allocation below
       * picks up the aligned size so the zeroing never runs past it. */
      if (cs_nir->info.zero_initialize_shared_memory && cs_nir->info.shared_size > 0) {
         cs_nir->info.shared_size = (cs_nir->info.shared_size + 15u) & ~15u;
         NIR_PASS(_, cs_nir, nir_zero_initialize_shared_memory,
                  cs_nir->info.shared_size, /*chunk_size=*/16);
      }
      /* shared-memory size -> the launch's local-memory allocation. */
      const struct shader_info *si = &cs_nir->info;
      cso->lmem_size = si->shared_size;
      /* the descriptors the kernel reaches -> launch relocation. */
      vp_scan_descriptors(cs_nir, cso->descs, &cso->num_descs);
      /* raw const-index shader-buffer slots (RT trace-ray command buffer) ->
       * SBT shader-record pointer relocation at launch. */
      cso->trace_cmd_slots = vp_scan_trace_cmd_slots(cs_nir);
      /* A ray-tracing launch keeps its scratch: it is the pipeline's stack,
       * addressed by a run-time stack pointer and sized per launch in device
       * memory. Every other shader's is promoted to variables. */
      cso->rt_launch = state->ray_tracing_launch;
      if (!cso->rt_launch)
         NIR_PASS(_, cs_nir, nir_lower_scratch_to_var);
      cso->bindless_tex = vp_nir_uses_tex(cs_nir);
      const int cs_partners = vp_nir_tex_partners(cs_nir, cso->tex_partners,
                                                  VP_MAX_TEX_PARTNERS);
      cso->num_tex_partners = cs_partners > 0 ? (unsigned)cs_partners : 0u;
      const int cs_pairs = vp_nir_tex_pairs(cs_nir, &cso->tex_pairs);
      cso->num_tex_pairs = cs_pairs > 0 ? (unsigned)cs_pairs : 0u;
      cso->tex_handle_blobs = vp_nir_tex_handle_blobs(cs_nir);
      cso->uses_addr_table  = vp_nir_uses_addr_table(cs_nir);
      cso->typeless_indexed = vp_nir_typeless_indexed(cs_nir);
      cso->indexed_cbufs    = vp_nir_indexed_image_cbufs(cs_nir);
      cso->wg_pack          = !cso->rt_launch && vp_nir_wg_packable(cs_nir);
      cso->cs_wg_threads = si->workgroup_size_variable ? 0u :
         (unsigned)si->workgroup_size[0] * si->workgroup_size[1] * si->workgroup_size[2];
      if (vp_cs_variants_on(vps) && !cso->rt_launch &&
          vp_nir_tex_keyed(cs_nir, &cso->cs_keys)) {
         /* Texture-class variants: every texture op names fixed descriptor
          * pairs, so the kernel is compiled at the dispatch that first binds
          * a class of textures there (vp_cs_select); nothing is compiled yet. */
         cso->cs_nir = cs_nir;
         cs_nir = NULL;
         vp_dbg("vortexpipe: compute shader %s: %u fixed texture pairs, "
                "compiled per texture class at dispatch",
                si->name ? si->name : "(unnamed)", cso->cs_keys.n);
      } else if (vp_nir_to_llvm_keyed(cs_nir, &ir, cso->rt_launch, NULL, false,
                                      /* a texture-sampling kernel without
                                       * variants (VORTEXPIPE_TEX_VARIANTS=0, or
                                       * not keyable: dynamic or heap textures)
                                       * may take a software route: plain, as
                                       * the generic kernel */
                                      cso->bindless_tex)) {
         /* Launch bounds: a workgroup's warps must fit the register file
          * together, so a large one compiles for fewer registers. A packed
          * dispatch (wg_pack) runs single-invocation workgroups, one warp a
          * CTA; a variable size is not known here. */
         const unsigned wg_threads = cso->cs_wg_threads;
         if (vp_compile_vxbin_block(ir, VP_STARTUP_FS,
                                    vp_nir_uses_sw_abi(cs_nir) ? VP_LINK_GFX_SW : 0u, NULL,
                                    wg_threads, si->shared_size,
                                    &cso->vxbin, &cso->vxbin_size))
            vp_dbg("vortexpipe: compiled shader %s (%u threads) -> %zu-byte .vxbin, "
                   "%u registers", si->name ? si->name : "(unnamed)", wg_threads,
                   cso->vxbin_size, vp_vxbin_regs_named(cso->vxbin, cso->vxbin_size));
         else
            /* The toolchain ran but failed — hard error (broken install,
             * clang/link error, vxbin.py error). Programs run on llvmpipe
             * but the test harness needs to see this; logw masked it. */
            mesa_loge("vortexpipe: .vxbin compile failed; "
                      "shader runs on llvmpipe");
         vp_free_ir(ir);
      } else {
         /* NIR->LLVM returned "not translatable yet" — this is a
          * feature-coverage gap, not a runtime failure. Stay as logw. */
         mesa_logw("vortexpipe: NIR->LLVM unavailable; "
                   "shader runs on llvmpipe");
      }
      ralloc_free(cs_nir);
   }
   return cso;
}

static void
vp_bind_compute_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   /* The compute device address is fixed (VP_STARTUP_FS); evict the previously
    * resident compute kernel so the newly-bound one can load there. */
   if (vp->cur_cso && vp->cur_cso != cso)
      vp_cso_evict_module(vp->cur_cso);
   vp->cur_cso = cso;
   vp->lp_bind_compute_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_compute_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_cso == cso)
      vp->cur_cso = NULL;
   vp_forget_startup_fs(vp, cso);
   vp_cso_evict_module(cso);
   vp->lp_delete_compute_state(pipe, cso->lp_cso);
   if (cso->cs_nir) {
      /* vxbin aliases a variant's image or the generic one */
      for (unsigned i = 0; i < cso->num_cs_variants; i++)
         vp_free_blob(cso->cs_variants[i].vxbin);
      vp_free_blob(cso->cs_generic);
      ralloc_free(cso->cs_nir);
   } else {
      vp_free_blob(cso->vxbin);
   }
   free(cso->tex_pairs);
   FREE(cso);
}

/* True when MESA_VORTEX_STRICT=1: any fallback from Vortex to llvmpipe
 * is an error and the fallback is refused. The test harness sets this
 * so silent CPU execution of a Vortex test fails the test instead of
 * green-lighting it. Cached because getenv is process-stable. */
static bool
vp_strict_mode(void)
{
   static bool init   = false;
   static bool strict = false;
   if (!init) {
      const char *s = getenv("MESA_VORTEX_STRICT");
      strict = (s && s[0] != '0' && s[0] != '\0');
      init   = true;
   }
   return strict;
}

/* $VORTEXPIPE_FORCE_LLVMPIPE names the work ("launch", "draw" or "all") the
 * driver hands to llvmpipe though the device could run it: the fallback path
 * exercised on purpose. */
static bool
vp_force_llvmpipe(const char *work)
{
   static const char *force;
   static bool init;
   if (!init) {
      force = getenv("VORTEXPIPE_FORCE_LLVMPIPE");
      init  = true;
   }
   return force && (strstr(force, work) || strstr(force, "all"));
}

static const char *const vp_cpu_reason_name[VP_CPU_REASON_COUNT] = {
   [VP_CPU_NO_DEVICE]     = "no-device",
   [VP_CPU_NO_KERNEL]     = "no-kernel",
   [VP_CPU_TOPOLOGY]      = "topology",
   [VP_CPU_INDIRECT]      = "indirect",
   [VP_CPU_SAMPLES]       = "sample-count",
   [VP_CPU_QUERY]         = "open-query",
   [VP_CPU_VERTEX_INPUT]  = "vertex-input",
   [VP_CPU_INDEX_UPLOAD]  = "index-upload",
   [VP_CPU_FRAMEBUFFER]   = "framebuffer",
   [VP_CPU_NO_FS]         = "no-fragment-shader",
   [VP_CPU_RASTER_UNIT]   = "raster-unit",
   [VP_CPU_TEXTURE]       = "texture-format",
   [VP_CPU_DEVICE_ERROR]  = "device-error",
   [VP_CPU_WORKGROUP]     = "workgroup-size",
   [VP_CPU_COPY]          = "copy",
   [VP_CPU_CLEAR]         = "clear",
   [VP_CPU_BLIT]          = "blit",
   [VP_CPU_QUERY_RESULT]  = "query-result",
   [VP_CPU_MESH]          = "mesh-draw",
   [VP_CPU_XFB]           = "transform-feedback",
   [VP_CPU_SPARSE]        = "sparse-image",
   [VP_CPU_NESTED_TRACE]  = "nested-trace",
   [VP_CPU_FORCED]        = "forced",
   [VP_CPU_GS]            = "geometry-shader",
   [VP_CPU_TESS]          = "tessellation",
   [VP_CPU_RECURSION]     = "recursive-call",
};

/* Counts one llvmpipe execution of `op` under `why`. Under STRICT each reason
 * is also logged once per context: a refusable op is an error and the caller
 * must drop the work (returns true); a non-refusable one (a query result,
 * which only llvmpipe holds, or work that has already run) is a warning. */
static bool
vp_cpu_work(struct vp_context *vp, const char *op, enum vp_cpu_reason why,
            bool refusable)
{
   vp->cpu_work[why]++;
   if (!vp_strict_mode()) {
      vp->lp_pending = true;
      return false;
   }
   const bool first = !(vp->cpu_reported & (1u << why));
   vp->cpu_reported |= 1u << why;
   if (refusable) {
      if (first)
         mesa_loge("vortexpipe: %s: Vortex path unavailable (%s), "
                   "STRICT mode refuses llvmpipe fallback",
                   op, vp_cpu_reason_name[why]);
      return true;
   }
   if (first)
      mesa_logw("vortexpipe: %s: runs on llvmpipe (%s)",
                op, vp_cpu_reason_name[why]);
   vp->lp_pending = true;
   return false;
}

/* llvmpipe defers the work handed to it -- a draw lands when its scene is
 * rasterized -- and writes host memory directly, which the device reads in
 * place. Before the device touches memory, that work has to have landed. */
static void
vp_cpu_sync(struct pipe_context *pipe, struct vp_context *vp)
{
   if (vp->lp_pending) {
      llvmpipe_finish(pipe, "vortexpipe");
      vp->lp_pending = false;
   }
}
static_assert(VP_CPU_REASON_COUNT <= 32, "cpu_reported is a 32-bit mask");

static bool vp_build_tex_heap(struct pipe_context *pipe, struct vp_context *vp,
                              const struct vp_desc *descs, uint32_t num_descs,
                              int cbuf, const uint8_t *blob, uint32_t bytes,
                              bool want_tex, bool want_fmt, bool sampled,
                              struct vp_tex_heap *heap);
static bool vp_desc_is_view(const struct vp_context *vp, const struct lp_descriptor *d);
static bool vp_storage_images_addressable(struct pipe_screen *screen,
                                          const struct vp_context *vp,
                                          const struct vp_desc *descs, uint32_t num_descs,
                                          uint32_t indexed_cbufs,
                                          const void *const data[GFX_FS_DESC_SLOTS],
                                          const uint32_t size[GFX_FS_DESC_SLOTS]);
static bool vp_build_tex_partners(struct pipe_context *pipe, struct vp_context *vp,
                                  const struct vp_tex_partner *pt, unsigned num,
                                  const void *const data[GFX_FS_DESC_SLOTS],
                                  const uint32_t size[GFX_FS_DESC_SLOTS],
                                  struct vp_tex_partners *out);
static bool vp_build_tex_pairs(struct pipe_context *pipe, struct vp_context *vp,
                               const struct vp_tex_pair *pairs, unsigned num_pairs,
                               const void *const data[GFX_FS_DESC_SLOTS],
                               const uint32_t size[GFX_FS_DESC_SLOTS],
                               const gfx_sw_texstate_t **out);

static bool vp_render_cond_skips(struct pipe_context *pipe, struct vp_context *vp);

/* How an operation that honours the render condition proceeds. */
enum vp_cond {
   VP_COND_RUN,
   VP_COND_SKIP,
   VP_COND_DEVICE,   /* run under the predicate the device evaluates */
};
static enum vp_cond vp_render_cond_resolve(struct pipe_context *pipe, struct vp_context *vp,
                                           struct vp_dev_args *pred);
static bool vp_dev_args_usable(struct pipe_context *pipe, struct vp_context *vp);

/* An indirect launch counting invocations, resolved on the host: the record is
 * read, the grid sized from it, and its arguments copied into the launch
 * command (shader buffer 0). */
enum vp_resolve {
   VP_RESOLVE_OK,
   VP_RESOLVE_EMPTY,   /* a zero count: the launch runs nothing */
   VP_RESOLVE_ERROR,
};
static enum vp_resolve
vp_resolve_invocations(struct pipe_context *pipe, struct vp_context *vp,
                       const struct pipe_grid_info *info, struct pipe_grid_info *out)
{
   *out = *info;
   out->indirect = NULL;
   out->indirect_offset = 0;
   out->indirect_invocations = false;
   out->indirect_copy_size = 0;
   vp->host_dispatch_reads++;

   struct pipe_transfer *ixfer = NULL;
   const uint32_t *counts = (const uint32_t *)pipe_buffer_map_range(
      pipe, info->indirect, info->indirect_offset, 3 * sizeof(uint32_t), PIPE_MAP_READ, &ixfer);
   if (!counts)
      return VP_RESOLVE_ERROR;
   for (unsigned d = 0; d < 3; d++)
      out->grid[d] = DIV_ROUND_UP(counts[d], info->block[d]);
   pipe_buffer_unmap(pipe, ixfer);
   if (!out->grid[0] || !out->grid[1] || !out->grid[2])
      return VP_RESOLVE_EMPTY;

   if (info->indirect_copy_size) {
      if (!vp->sbuf[0] || info->indirect_copy_dst + info->indirect_copy_size > vp->sbuf_sz[0])
         return VP_RESOLVE_ERROR;
      struct pipe_transfer *sxfer = NULL, *cxfer = NULL;
      const uint8_t *src = pipe_buffer_map_range(pipe, info->indirect, info->indirect_copy_src,
                                                 info->indirect_copy_size, PIPE_MAP_READ, &cxfer);
      uint8_t *dst = pipe_buffer_map_range(pipe, vp->sbuf[0],
                                           vp->sbuf_off[0] + info->indirect_copy_dst,
                                           info->indirect_copy_size, PIPE_MAP_WRITE, &sxfer);
      if (src && dst)
         memcpy(dst, src, info->indirect_copy_size);
      if (cxfer)
         pipe_buffer_unmap(pipe, cxfer);
      if (sxfer)
         pipe_buffer_unmap(pipe, sxfer);
      if (!src || !dst)
         return VP_RESOLVE_ERROR;
   }
   return VP_RESOLVE_OK;
}

static void
vp_launch_grid(struct pipe_context *pipe, const struct pipe_grid_info *info)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = vp->cur_cso;
   bool ran_on_vortex = false;
   enum vp_cpu_reason why = VP_CPU_DEVICE_ERROR;

   /* Conditional rendering gates a dispatch as it does a draw. */
   struct vp_dev_args dargs = { 0 };
   if (vp_render_cond_resolve(pipe, vp, &dargs) == VP_COND_SKIP)
      return;

   /* Vortex's CTA dispatcher executes one workgroup as ONE CTA — the
    * KMU's block_size DCR is sized to address one CTA's threads
    * (CTA_TID_WIDTH+1 bits, max = num_threads × num_warps). A shader
    * whose local_size exceeds that cap truncates in the DCR write and
    * the CTA dispatcher fires warps with tmask=0, which the LSU then
    * asserts on (`invalid request mask`). Reject up-front. */
   struct vp_screen *vps = vp_reg_get(pipe->screen);
   uint32_t block_size = info->block[0] * info->block[1] * info->block[2];

   /* A query only llvmpipe counts is counted as llvmpipe executes, which a
    * device dispatch never reaches; the dispatch stands aside while one is
    * open, as a draw does. */
   if (vp->n_open_cpu_queries) {
      why = VP_CPU_QUERY;
      goto fallback;
   }
   if (cso && cso->lp_subgroup_ok && vp_force_llvmpipe("launch")) {
      why = VP_CPU_FORCED;
      goto fallback;
   }

   /* Empty dispatch: any zero grid or block dimension means zero workgroups /
    * zero invocations, which is defined to do nothing. Return before touching
    * the device — dispatching a zero-extent grid would otherwise fire warps
    * that write garbage. (Indirect dispatch reads its extent from a buffer at
    * device time, so it is not shape-checked here.) */
   if (!info->indirect) {
      uint32_t grid_size = info->grid[0] * info->grid[1] * info->grid[2];
      if (grid_size == 0 || block_size == 0) {
         vp_dbg("vortexpipe: launch_grid: empty dispatch grid=[%u,%u,%u] "
                "block=[%u,%u,%u] — no-op",
                info->grid[0], info->grid[1], info->grid[2],
                info->block[0], info->block[1], info->block[2]);
         return;
      }
   }

   /* The grid/block actually dispatched -- always the app's own shape.
    *
    * Splitting an oversized workgroup into several device CTAs cannot be done
    * behind the shader's back: nir_lower_system_values derives the global
    * invocation id as workgroup_id * nir_load_workgroup_size() + local id, and
    * that size constant-folds to the shader's compile-time workgroup size. A
    * kernel launched with a smaller block keeps multiplying by the larger one,
    * so most of its invocations address memory outside their dispatch while
    * the rest of the range is never written -- silently, since the launch
    * itself succeeds. Running such a dispatch on the CPU is slow; running it
    * with the wrong indices is wrong. */
   const uint32_t *eff_grid  = info->grid;
   const uint32_t *eff_block = info->block;

   if (vps && vps->hw_max_block_size != 0 &&
       block_size > vps->hw_max_block_size) {
      mesa_logw("vortexpipe: launch_grid: workgroup size %u (%ux%ux%u) "
                "exceeds device cap %u (%u threads × %u warps); "
                "fallback to llvmpipe",
                block_size,
                info->block[0], info->block[1], info->block[2],
                vps->hw_max_block_size,
                vps->hw_num_threads, vps->hw_num_warps);
      why = VP_CPU_WORKGROUP;
      goto fallback;
   }

   /* Indirect dispatch: the workgroup counts are not in info->grid but in a
    * buffer at indirect_offset (three uint32 x/y/z). The command processor
    * reads them from the buffer's device copy when the launch runs, and skips
    * a zero count there. Only where the device cannot, or the host must count
    * the invocations for an open query, are they read here instead. */
   uint32_t ind_grid[3];
   static const uint32_t dev_grid[3] = { 1, 1, 1 };
   struct pipe_grid_info resolved;
   if (info->indirect && vp_dev_args_usable(pipe, vp)) {
      const uint8_t *base = NULL;
      uint32_t size = 0;
      /* An invocation count rounds up to the block on the device, which takes
       * a power-of-two block; the arguments it also carries are copied there. */
      bool usable = vp_resource_host_range(info->indirect, &base, &size) &&
                    (uint64_t)info->indirect_offset + 3 * sizeof(uint32_t) <= size;
      if (usable && info->indirect_invocations) {
         for (unsigned d = 0; d < 3; d++) {
            usable = usable && util_is_power_of_two_nonzero(info->block[d]);
            dargs.grid_shift[d] = (uint8_t)util_logbase2(MAX2(info->block[d], 1u));
         }
      }
      /* One staged span holds the record and, after it, the arguments the
       * launch copies into its command. */
      uint32_t lo = info->indirect_offset, hi = info->indirect_offset + 3 * sizeof(uint32_t);
      const bool copy = usable && info->indirect_invocations && info->indirect_copy_size;
      if (copy) {
         usable = (uint64_t)info->indirect_copy_src + info->indirect_copy_size <= size;
         lo = MIN2(lo, info->indirect_copy_src);
         hi = MAX2(hi, info->indirect_copy_src + info->indirect_copy_size);
      }
      lo &= ~3u;
      uint64_t span_addr = 0;
      if (usable &&
          vp_dev_args_stage_buf(pipe->screen, vp->dev, base + lo, hi - lo, &span_addr,
                                &dargs.copy_buf, &dargs.copy_off)) {
         dargs.grid_addr = span_addr + (info->indirect_offset - lo);
         if (copy) {
            dargs.copy_off += info->indirect_copy_src - lo;
            dargs.copy_size = info->indirect_copy_size;
            dargs.copy_dst  = info->indirect_copy_dst;
         }
         eff_grid = dev_grid;
      }
   }
   if (info->indirect && info->indirect_invocations && !dargs.grid_addr) {
      const enum vp_resolve r = vp_resolve_invocations(pipe, vp, info, &resolved);
      if (r == VP_RESOLVE_ERROR) {
         mesa_loge("vortexpipe: launch_grid: cannot read the indirect record or its arguments");
         return;
      }
      if (r == VP_RESOLVE_EMPTY) {
         vp_dbg("vortexpipe: launch_grid: empty indirect launch — no-op");
         return;
      }
      info = &resolved;
      eff_grid = info->grid;
   }
   if (info->indirect && !dargs.grid_addr) {
      vp->host_dispatch_reads++;
      struct pipe_transfer *ixfer = NULL;
      const uint32_t *counts = (const uint32_t *)pipe_buffer_map_range(
         pipe, info->indirect, info->indirect_offset,
         3 * sizeof(uint32_t), PIPE_MAP_READ, &ixfer);
      if (!counts)
         goto fallback;
      ind_grid[0] = counts[0];
      ind_grid[1] = counts[1];
      ind_grid[2] = counts[2];
      pipe_buffer_unmap(pipe, ixfer);
      if (ind_grid[0] == 0 || ind_grid[1] == 0 || ind_grid[2] == 0) {
         vp_dbg("vortexpipe: launch_grid: empty indirect dispatch — no-op");
         return;
      }
      eff_grid = ind_grid;
   }

   /* A shader of single independent invocations (vp_nir_wg_packable) runs its
    * workgroups along x as the lanes of a CTA -- P of them, the largest power
    * of two up to the warp that divides the count, so no CTA runs past the
    * grid. One workgroup a warp would leave every lane but one idle, and its
    * stack, interleaved for a full warp, a cache line a word. The kernel reads
    * gl_WorkGroupID.x back as block id x * P + lane, gl_NumWorkGroups.x as
    * grid x * P. A device-sourced grid is not known here and stays unpacked. */
   uint32_t pack_grid[3], pack_block[3];
   if (cso && cso->wg_pack && !dargs.grid_addr && vps && vps->hw_num_threads) {
      uint32_t p = 1;
      while (p * 2 <= vps->hw_num_threads && eff_grid[0] % (p * 2) == 0)
         p *= 2;
      if (p > 1) {
         pack_grid[0] = eff_grid[0] / p;
         pack_grid[1] = eff_grid[1];
         pack_grid[2] = eff_grid[2];
         pack_block[0] = p;
         pack_block[1] = pack_block[2] = 1;
         eff_grid = pack_grid;
         eff_block = pack_block;
      }
   }

   /* Run on Vortex when the kernel compiled. Its constant buffers -- push
    * constants and every bound descriptor set's blob -- travel as a table;
    * vp_scan_descriptors named the descriptors inside them. */
   if (!vp->dev)
      why = VP_CPU_NO_DEVICE;
   else if (cso && cso->rtu_refused)
      why = (enum vp_cpu_reason)cso->rtu_refusal;
   else if (!cso || (!cso->vxbin && !cso->cs_nir))
      why = VP_CPU_NO_KERNEL;
   if (vp->dev && cso && (cso->vxbin || cso->cs_nir)) {
      struct vp_cbufs cb;
      memset(&cb, 0, sizeof cb);
      struct pipe_transfer *cxfer[GFX_FS_DESC_SLOTS] = { NULL };
      bool cb_ok = true;
      for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
         if (!vp->cbuf[i] || !vp->cbuf_sz[i])
            continue;
         void *m = pipe_buffer_map(pipe, vp->cbuf[i], PIPE_MAP_READ, &cxfer[i]);
         if (!m) { cxfer[i] = NULL; cb_ok = false; break; }
         cb.data[i] = (const uint8_t *)m + vp->cbuf_off[i];
         cb.size[i] = vp->cbuf_sz[i];
      }
      if (cb_ok && !vp_storage_images_addressable(pipe->screen, vp, cso->descs, cso->num_descs,
                                                  cso->indexed_cbufs, cb.data, cb.size)) {
         why = VP_CPU_SPARSE;
         cb_ok = false;
      }
      for (unsigned i = 0; cb_ok && i < GFX_FS_DESC_SLOTS; i++) {
         if (cb.data[i] && (cso->bindless_tex || cso->typeless_indexed) &&
             !vp_build_tex_heap(pipe, vp, cso->descs, cso->num_descs, (int)i,
                                cb.data[i], cb.size[i], cso->bindless_tex,
                                cso->typeless_indexed,
                                cso->bindless_tex && ((cso->tex_handle_blobs >> i) & 1u),
                                &cb.heap[i]))
            cb_ok = false;
      }
      if (cb_ok && !vp_build_tex_pairs(pipe, vp, cso->tex_pairs, cso->num_tex_pairs,
                                       cb.data, cb.size, &cb.pairs))
         cb_ok = false;
      if (cb_ok && !vp_build_tex_partners(pipe, vp, cso->tex_partners, cso->num_tex_partners,
                                          cb.data, cb.size, &cb.partners))
         cb_ok = false;
      cb.num_pairs = cso->num_tex_pairs;
      /* A kernel compiled per texture class: the one for the textures bound
       * at its pairs now, or the generic one. */
      bool keyed = false;
      uint32_t texkey_bad = 0;
      if (cb_ok && cso->cs_nir) {
         keyed = vp_cs_select(cso, &cb);
         if (!cso->vxbin) {
            why = VP_CPU_NO_KERNEL;
            cb_ok = false;
         }
         if (keyed && vp_tex_key_check())
            cb.texkey_result = &texkey_bad;
      }
      if (cb_ok) {
         /* Map any raw shader-buffer slots (e.g. the RT trace-ray command
          * buffer at slot 0) so vp_launch can relocate them into the arg block.
          * The maps stay valid across vp_launch (it vx_queue_finish()es before
          * returning, so the async uploads complete before we unmap). */
         struct vp_ssbo ssbos[VP_MAX_SSBO];
         struct pipe_transfer *sxfer[VP_MAX_SSBO] = { 0 };
         uint32_t num_ssbos = 0;
         for (unsigned s = 0; s < VP_MAX_SSBO; s++) {
            if (!vp->sbuf[s] || !vp->sbuf_sz[s])
               continue;
            void *h = pipe_buffer_map(pipe, vp->sbuf[s], PIPE_MAP_READ, &sxfer[s]);
            if (!h)
               continue;
            ssbos[num_ssbos].host = (uint8_t *)h + vp->sbuf_off[s];
            ssbos[num_ssbos].size = vp->sbuf_sz[s];
            ssbos[num_ssbos].slot = s;
            /* Only the frontend's ray-tracing launch reads a trace-rays
             * command, whose SBT record pointers are relocated. */
            ssbos[num_ssbos].trace_cmd = cso->rt_launch && ((cso->trace_cmd_slots >> s) & 1u);
            num_ssbos++;
         }

         vp_dbg("vortexpipe: launch_grid -> Vortex grid=[%u,%u,%u] "
                "block=[%u,%u,%u] descs=%u ssbos=%u",
                eff_grid[0], eff_grid[1], eff_grid[2],
                eff_block[0], eff_block[1], eff_block[2],
                cso->num_descs, num_ssbos);
         /* Compute and fragment shaders both start at VP_STARTUP_FS, so
          * whatever holds the address has to give it up before this kernel
          * loads there -- unless this very kernel is already the holder, which
          * is the repeated-dispatch case the residency slot exists to serve. */
         if (vp->startup_fs_owner != cso || !vp->startup_fs_is_compute) {
            vp_release_startup_fs(vp);
         }
         vp->startup_fs_owner = cso;
         vp->startup_fs_is_compute = true;
         vp_cpu_sync(pipe, vp);
         ran_on_vortex = vp_launch(pipe->screen, vp->dev, cso->vxbin, cso->vxbin_size,
                                   &cso->vx_module, &cso->vx_kernel,
                                   &cb, cso->descs, cso->num_descs, cso->uses_addr_table,
                                   ssbos, num_ssbos,
                                   eff_grid, eff_block, info->grid_base,
                                   cso->lmem_size,
                                   vps && vps->has_rtu, &dargs, cso->rt_launch);
         if (ran_on_vortex && texkey_bad) {
            /* VORTEXPIPE_TEX_KEY_CHECK: the kernel sampled a texture of
             * another class than it was compiled for -- the key misses a
             * descriptor property a test folds. Results are not trustworthy. */
            mesa_loge("vortexpipe: launch_grid: texture-class check failed: a texture "
                      "differs from the class its kernel variant was compiled for");
            abort();
         }
         for (unsigned s = 0; s < VP_MAX_SSBO; s++)
            if (sxfer[s])
               pipe_buffer_unmap(pipe, sxfer[s]);
      }
      for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
         free((void *)cb.heap[i].slot);
         free((void *)cb.heap[i].entries);
         free((void *)cb.heap[i].formats);
         if (cxfer[i])
            pipe_buffer_unmap(pipe, cxfer[i]);
      }
      free((void *)cb.pairs);
      vp_tex_partners_free(&cb.partners);
   }

   if (ran_on_vortex) {
      vp->launches_device++;
      /* A device-evaluated launch runs only while no query counts it. */
      if (!vp->queries_disabled && !dargs.grid_addr && !dargs.pred_addr)
         vp->host_qc[GFX_QC_CS_INVOCATIONS] += (uint64_t)block_size *
            eff_grid[0] * eff_grid[1] * eff_grid[2];
      vp_dbg("vortexpipe: launch_grid ran on Vortex");
      return;
   }

fallback:
   vp->launches_cpu++;
   /* llvmpipe is about to execute this dispatch on the CPU, writing the host
    * allocations directly. Nothing reports which ones, so every device copy
    * must be treated as out of date from here on -- a resident buffer that
    * skipped its upload afterwards would serve pre-dispatch bytes. */
   vp_screen_resident_dirty_all(pipe->screen);
   /* Under STRICT the launch becomes a no-op, so the application's validation
    * sees missing data and fails instead of green-lighting CPU execution. */
   if (vp_cpu_work(vp, "launch_grid", why, true))
      return;
   if (cso && !cso->lp_subgroup_ok) {
      mesa_loge("vortexpipe: launch_grid: Vortex path unavailable (%s) and the "
                "shader requires a subgroup size llvmpipe does not run; "
                "dispatch dropped", vp_cpu_reason_name[why]);
      return;
   }
   mesa_logw("vortexpipe: launch_grid: falling back to llvmpipe (%s) "
             "(set MESA_VORTEX_STRICT=1 to fail instead)",
             vp_cpu_reason_name[why]);
   /* llvmpipe reads an indirect record as block counts. */
   if (info->indirect && info->indirect_invocations) {
      const enum vp_resolve r = vp_resolve_invocations(pipe, vp, info, &resolved);
      if (r == VP_RESOLVE_ERROR)
         mesa_loge("vortexpipe: launch_grid: cannot read the indirect record or its arguments");
      if (r != VP_RESOLVE_OK)
         return;
      info = &resolved;
   }
   vp->lp_launch_grid(pipe, info);
}

/* A constant buffer's bytes. lavapipe binds a VK_EXT_descriptor_buffer
 * buffer as a constant buffer wrapping its address with no size of its own
 * (width0 UINT32_MAX); its bytes end with the allocation or sparse
 * reservation that holds the address. */
static uint32_t
vp_cbuf_bytes(struct pipe_context *pipe, const struct pipe_constant_buffer *cb)
{
   if (!cb)
      return 0u;
   if (!cb->buffer || cb->buffer->width0 != UINT32_MAX)
      return cb->buffer_size;
   const struct llvmpipe_resource *lpr = llvmpipe_resource_const(cb->buffer);
   const uint8_t *host = (const uint8_t *)lpr->data + cb->buffer_offset;
   return (uint32_t)MIN2(vp_screen_host_extent(pipe->screen, host), (uint64_t)cb->buffer_size);
}

/* Buffer-binding interception -- launch_grid needs lavapipe's
 * descriptor buffer (bound as a compute constant buffer) to find
 * the SSBO data. Capture the compute constant buffers; forward. */
static void
vp_set_constant_buffer(struct pipe_context *pipe, enum pipe_shader_type shader,
                       unsigned index, bool take_ownership,
                       const struct pipe_constant_buffer *cb)
{
   struct vp_context *vp = vp_reg_get(pipe);
   const uint32_t cb_bytes = vp_cbuf_bytes(pipe, cb);
   if (shader == PIPE_SHADER_COMPUTE && index < GFX_FS_DESC_SLOTS) {
      vp->cbuf[index]     = cb ? cb->buffer : NULL;
      vp->cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->cbuf_sz[index]  = cb_bytes;
   }
   /* Capture the fragment stage's constant buffers so the draw path can
    * upload them + build the resident FS descriptor table (push constants at
    * index 0, descriptor set-0 blob at index 1, UBOs at their bound index). */
   if (shader == PIPE_SHADER_FRAGMENT && index < GFX_FS_DESC_SLOTS) {
      vp->fs_cbuf[index]     = cb ? cb->buffer : NULL;
      vp->fs_cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->fs_cbuf_sz[index]  = cb_bytes;
   }
   /* Same for the vertex stage. Without this the driver has no record of a
    * vertex shader's UBOs or push constants at all, and its load_ubo reads
    * resolve against arg-block slots that carry vertex meanings instead. */
   if (shader == PIPE_SHADER_VERTEX && index < GFX_FS_DESC_SLOTS) {
      vp->vs_cbuf[index]     = cb ? cb->buffer : NULL;
      vp->vs_cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->vs_cbuf_sz[index]  = cb_bytes;
   }
   if (shader == PIPE_SHADER_GEOMETRY && index < GFX_FS_DESC_SLOTS) {
      vp->gs_cbuf[index]     = cb ? cb->buffer : NULL;
      vp->gs_cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->gs_cbuf_sz[index]  = cb_bytes;
   }
   if ((shader == PIPE_SHADER_TESS_CTRL || shader == PIPE_SHADER_TESS_EVAL) &&
       index < GFX_FS_DESC_SLOTS) {
      const bool ctrl = shader == PIPE_SHADER_TESS_CTRL;
      (ctrl ? vp->tcs_cbuf : vp->tes_cbuf)[index]         = cb ? cb->buffer : NULL;
      (ctrl ? vp->tcs_cbuf_off : vp->tes_cbuf_off)[index] = cb ? cb->buffer_offset : 0u;
      (ctrl ? vp->tcs_cbuf_sz : vp->tes_cbuf_sz)[index]   = cb_bytes;
   }
   if (shader == PIPE_SHADER_TASK && index < GFX_FS_DESC_SLOTS) {
      vp->ts_cbuf[index]     = cb ? cb->buffer : NULL;
      vp->ts_cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->ts_cbuf_sz[index]  = cb ? cb->buffer_size : 0u;
   }
   if (shader == PIPE_SHADER_MESH && index < GFX_FS_DESC_SLOTS) {
      vp->ms_cbuf[index]     = cb ? cb->buffer : NULL;
      vp->ms_cbuf_off[index] = cb ? cb->buffer_offset : 0u;
      vp->ms_cbuf_sz[index]  = cb ? cb->buffer_size : 0u;
   }
   vp->lp_set_constant_buffer(pipe, shader, index, take_ownership, cb);
}

static void
vp_set_shader_buffers(struct pipe_context *pipe, enum pipe_shader_type shader,
                      unsigned start, unsigned count,
                      const struct pipe_shader_buffer *bufs,
                      unsigned writable_mask)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* Capture raw compute shader buffers so launch_grid can relocate them into
    * the kernel arg block (arg[VP_ARG_SSBO_BASE + slot]). lavapipe binds the RT
    * trace-ray command buffer here at slot 0; the megashader reads it as
    * load_ssbo(imm 0, off), so the device address must be supplied here. */
   if (shader == PIPE_SHADER_COMPUTE) {
      for (unsigned i = 0; i < count; i++) {
         unsigned slot = start + i;
         if (slot >= VP_MAX_SSBO)
            continue;
         const struct pipe_shader_buffer *b = bufs ? &bufs[i] : NULL;
         vp->sbuf[slot]     = b ? b->buffer : NULL;
         vp->sbuf_off[slot] = b ? b->buffer_offset : 0u;
         vp->sbuf_sz[slot]  = b ? b->buffer_size : 0u;
      }
   }
   vp->lp_set_shader_buffers(pipe, shader, start, count, bufs, writable_mask);
}

/* Whether a width x height render target fits the fixed-function merger's
 * export window (VX_types.toml, VX_DCR_OM_APERTURE_*): x and y padded to powers
 * of two, times the record. A colour+depth pair is 8 bytes and carries its face,
 * attachment and sample in the depth word -- unless the depth is a float, which
 * fills the word, and then the address carries the face, past one attachment
 * the attachment index, and under 4x the sample. A one-word depth record (colour
 * masked off) is 4 bytes with the face and sample in the address. */
static bool
vp_om_aperture_fits(unsigned width, unsigned height, bool float_depth, unsigned num_color,
                    unsigned samples, bool depth_only)
{
   const uint64_t span = (uint64_t)VX_MEM_OM_END_ADDR - (uint64_t)VX_MEM_OM_BASE_ADDR;
   const unsigned xb = util_logbase2_ceil(MAX2(width, 1u));
   const unsigned yb = util_logbase2_ceil(MAX2(height, 1u));
   const unsigned sb = samples > 1 ? 2u : 0u;
   const unsigned bits = depth_only ? 1u + sb + 2u
                       : float_depth ? 1u + util_logbase2_ceil(MAX2(num_color, 1u)) + sb + 3u
                       : 3u;
   return (UINT64_C(1) << (xb + yb + bits)) <= span;
}

/* Whether a multisample target fits the fixed-function merger, which carries
 * sample k of pixel x through its pipeline as column x*S + k: every column must
 * fit the position field. */
static bool
vp_om_ff_samples_fit(const struct vp_context *vp)
{
   return vp->fb_samples <= 1 ||
          (uint64_t)vp->fb_width * vp->fb_samples <= (UINT64_C(1) << VX_OM_DIM_BITS);
}

/* ---- graphics: vertex-shader hooks ------------------------ */

/* The components each input location of `nir` reads, in its own units (a
 * 64-bit input counts 64-bit components): from the input variables, whose
 * array elements and matrix columns take a location each, and from any
 * lowered load_input. */
static void
vp_vs_scan_inputs(struct nir_shader *nir, uint8_t comps[VP_MAX_VERTEX_ATTRIBS])
{
   memset(comps, 0, VP_MAX_VERTEX_ATTRIBS);
   nir_foreach_shader_in_variable(var, nir) {
      const struct glsl_type *t = glsl_without_array(var->type);
      if (glsl_type_is_matrix(t))
         t = glsl_get_column_type(t);
      const unsigned slots = glsl_count_attribute_slots(var->type, true);
      const unsigned frac = glsl_type_is_64bit(t) ? var->data.location_frac / 2
                                                  : var->data.location_frac;
      const unsigned n = frac + glsl_get_vector_elements(t);
      for (unsigned i = 0; i < slots; i++) {
         const unsigned loc = var->data.driver_location + i;
         if (loc < VP_MAX_VERTEX_ATTRIBS)
            comps[loc] = MAX2(comps[loc], n);
      }
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_input)
               continue;
            const unsigned loc = nir_intrinsic_base(in);
            if (loc >= VP_MAX_VERTEX_ATTRIBS)
               continue;
            unsigned c = nir_intrinsic_component(in);
            if (in->def.bit_size == 64)
               c /= 2;
            comps[loc] = MAX2(comps[loc], c + in->def.num_components);
         }
      }
   }
}

/* How input `loc` must be fetched from `fmt`: PIPE_FORMAT_NONE when the raw
 * 32-bit (or 64-bit) components already are what the shader reads. */
static enum pipe_format
vp_vs_fetch_format(enum pipe_format fmt, unsigned comps_read)
{
   if (comps_read == 0)
      return PIPE_FORMAT_NONE;
   const struct util_format_description *desc = util_format_description(fmt);
   if (!desc || !desc->is_array || desc->nr_channels < comps_read)
      return fmt;
   for (unsigned c = 0; c < desc->nr_channels; c++) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if ((ch->size != 32 && ch->size != 64) || ch->normalized ||
          desc->swizzle[c] != c ||
          !(ch->type == UTIL_FORMAT_TYPE_FLOAT || ch->pure_integer))
         return fmt;
   }
   return PIPE_FORMAT_NONE;
}

static bool
vp_vs_variant_compile(struct vp_cso *cso, struct vp_vs_variant *v)
{
   /* The layout does not depend on the formats; a failed compile must not
    * clear the one the cached variants share. */
   struct vp_vs_layout layout;
   char *ir = NULL;
   if (!vp_nir_to_llvm_vs(cso->vs_nir, &ir, &layout, &v->key)) {
      mesa_logw("vortexpipe: VS NIR->LLVM unavailable; vertex stage runs on llvmpipe");
      return false;
   }
   /* VS links at a distinct base so it co-resides with the FS (0x80000000) and
    * the front end (0x80200000) in one OP_DRAW. */
   /* a texture sample runs the software sampler per vertex: full budget */
   const bool ok = vp_compile_vxbin(ir, VP_STARTUP_VS, vp_nir_uses_sw_abi(cso->vs_nir),
                                    cso->vs_uses_tex, &v->vxbin, &v->vxbin_size);
   vp_free_ir(ir);
   if (!ok) {
      mesa_loge("vortexpipe: VS .vxbin compile failed; vertex stage runs on llvmpipe");
      return false;
   }
   cso->vs_layout = layout;
   return true;
}

/* Make the variant for `key` the shader's active image, compiling it on first
 * use. The VS loads at a fixed device address, so switching images releases
 * the resident one first. Leaves vxbin NULL when there is no device path. */
static void
vp_vs_variant_select(struct vp_cso *cso, const struct vp_vs_fetch_key *key)
{
   int found = -1;
   for (unsigned i = 0; i < cso->num_vs_variants; i++) {
      if (!memcmp(&cso->vs_variants[i].key, key, sizeof *key)) {
         found = (int)i;
         break;
      }
   }
   if (found < 0 && cso->vs_nir) {
      /* A full table recycles a slot other than the active one: with dynamic
       * vertex-input state one shader can meet any number of format sets. */
      if (cso->num_vs_variants < VP_MAX_VS_VARIANTS) {
         found = (int)cso->num_vs_variants++;
      } else {
         found = (int)(cso->vs_next_victim++ % VP_MAX_VS_VARIANTS);
         if (found == cso->vs_active)
            found = (found + 1) % VP_MAX_VS_VARIANTS;
         vp_free_blob(cso->vs_variants[found].vxbin);
      }
      struct vp_vs_variant *v = &cso->vs_variants[found];
      memset(v, 0, sizeof *v);
      v->key = *key;
      if (vp_vs_variant_compile(cso, v))
         vp_dbg("vortexpipe: compiled VS variant %d -> %zu bytes", found, v->vxbin_size);
   }
   if (found == cso->vs_active)
      return;
   vp_cso_evict_module(cso);
   cso->vs_active = found;
   cso->vxbin = found >= 0 ? cso->vs_variants[found].vxbin : NULL;
   cso->vxbin_size = found >= 0 ? cso->vs_variants[found].vxbin_size : 0;
}

/* The fetch the bound vertex elements and the draw's input assembly need from
 * the current vertex shader. A point, line, triangle or patch list draw without
 * an index buffer takes none. */
static void
vp_vs_fetch_key_make(const struct vp_context *vp, const struct vp_cso *vs,
                     const struct pipe_draw_info *info, struct vp_vs_fetch_key *key)
{
   memset(key, 0, sizeof *key);
   const bool indexed = info->index_size == 1 || info->index_size == 2 ||
                        info->index_size == 4;
   const bool shared = info->mode != MESA_PRIM_POINTS && info->mode != MESA_PRIM_LINES &&
                       info->mode != MESA_PRIM_TRIANGLES && info->mode != MESA_PRIM_PATCHES;
   if (indexed || shared) {
      key->ia_mode         = (uint8_t)(info->mode + 1u);
      key->ia_index_size   = indexed ? (uint8_t)info->index_size : 0u;
      key->ia_restart      = indexed && info->primitive_restart;
      key->ia_gs_input     = vp->cur_gs && info->mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
      key->ia_patch_vertices = info->mode == MESA_PRIM_PATCHES ? vp->patch_vertices : 0u;
      /* Only triangle strips and fans order their vertices by the provoking vertex. */
      key->ia_provoke_last = (info->mode == MESA_PRIM_TRIANGLE_STRIP ||
                              info->mode == MESA_PRIM_TRIANGLE_FAN ||
                              (info->mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY &&
                               !key->ia_gs_input)) &&
                             vp->cur_rast && !vp->cur_rast->flatshade_first;
   }
   const struct vp_velems_cso *ve = vp->cur_velems;
   for (unsigned i = 0; ve && i < ve->num && i < VP_MAX_VERTEX_ATTRIBS; i++) {
      key->format[i] = (uint16_t)vp_vs_fetch_format((enum pipe_format)ve->src_format[i],
                                                    vs->vs_input_comps[i]);
      /* The fetch loads an array format a channel at a time and any other
       * format as one word. The draw's first vertex adds a multiple of the
       * stride, and a buffer starts suitably aligned, so the binding's offset,
       * the attribute's and the stride decide every load's alignment. */
      const struct util_format_description *desc =
         util_format_description((enum pipe_format)ve->src_format[i]);
      if (!vs->vs_input_comps[i] || !desc || ve->buffer_index[i] >= vp->num_vbufs)
         continue;
      const unsigned bytes = desc->is_array ? desc->channel[0].size / 8u
                                            : desc->block.bits / 8u;
      const uint64_t at = (uint64_t)vp->vbufs[ve->buffer_index[i]].buffer_offset +
                          ve->src_offset[i];
      if (bytes > 1 && ((at | ve->src_stride[i]) & (bytes - 1u)))
         key->unaligned |= 1u << i;
   }
   key->count_addr = vp->byte_count != NULL;
}

/* Whether the shader writes memory a later command can read: a buffer, image
 * or global store, or an atomic. */
static bool
vp_nir_stores_memory(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_writes_external_memory(nir_instr_as_intrinsic(instr)))
               return true;
         }
      }
   }
   return false;
}

/* create_vs_state returns a struct vp_cso* (llvmpipe's cso + the
 * compiled Vortex vertex-shader kernel); bind/delete unwrap it. */
static void *
vp_create_vs_state(struct pipe_context *pipe,
                   const struct pipe_shader_state *state)
{
   struct vp_context *vp = vp_reg_get(pipe);

   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;   /* OOM -- vkCreateGraphicsPipelines fails cleanly */

   /* The device's own copy of the shader, lowered for a warp rather than for
    * llvmpipe's vector width (vp_finalize_nir). Taken before llvmpipe is handed
    * the original, because Gallium transfers NIR ownership here and the passes
    * below rewrite what they are given. A miss falls back to the shader
    * llvmpipe finalized. */
   struct nir_shader *vs_nir = NULL;
   if (state->type == PIPE_SHADER_IR_NIR) {
      vs_nir = vp_screen_take_dev_nir(pipe->screen,
                                      (struct nir_shader *)state->ir.nir);
      if (!vs_nir)
         vs_nir = nir_shader_clone(NULL, (struct nir_shader *)state->ir.nir);
   }

   /* The descriptors the VS reaches, recorded before Gallium takes the
    * NIR. The draw rewrites each one's pointer to the device copy of the
    * resource; a descriptor missing from this list is left holding the host
    * pointer llvmpipe put there, which the device cannot follow. */
   if (state->type == PIPE_SHADER_IR_NIR) {
      vp_scan_descriptors((struct nir_shader *)state->ir.nir,
                          cso->descs, &cso->num_descs);
      cso->typeless_indexed = vp_nir_typeless_indexed((struct nir_shader *)state->ir.nir);
      cso->indexed_cbufs = vp_nir_indexed_image_cbufs((struct nir_shader *)state->ir.nir);
   }

   if (state->type == PIPE_SHADER_IR_NIR) {
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen, state->ir.nir,
                                                    &cso->rtu_refusal);
      if (cso->rtu_refused) {
         mesa_logw("vortexpipe: vertex shader holds RTU traces the device cannot run (%s); "
                   "it runs on llvmpipe", vp_cpu_reason_name[cso->rtu_refusal]);
         ralloc_free(vs_nir);
         vs_nir = NULL;
      }
   }

   struct pipe_shader_state lp_state = *state;
   if (state->fallback_nir) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.ir.nir = state->fallback_nir;
      lp_state.fallback_nir = NULL;
   }
   cso->lp_cso = vp->lp_create_vs_state(pipe, &lp_state);
   if (state->fallback_nir)
      ralloc_free(state->ir.nir);

   /* Translate the raw-fetch variant now, so a pipeline whose formats need no
    * conversion pays its compile at creation rather than in its first draw. */
   cso->vs_active = -1;
   if (vs_nir) {
      cso->vs_nir = vs_nir;
      cso->vs_uses_tex = vp_nir_uses_tex(vs_nir);
      cso->vs_stores = vp_nir_stores_memory(vs_nir);
      /* On the copy the kernel is translated from, which is what reads the table. */
      cso->uses_addr_table = vp_nir_uses_addr_table(vs_nir);
      const int vs_partners = vp_nir_tex_partners(vs_nir, cso->tex_partners,
                                                  VP_MAX_TEX_PARTNERS);
      cso->num_tex_partners = vs_partners > 0 ? (unsigned)vs_partners : 0u;
      const int vs_pairs = vp_nir_tex_pairs(vs_nir, &cso->tex_pairs);
      cso->num_tex_pairs = vs_pairs > 0 ? (unsigned)vs_pairs : 0u;
      cso->tex_handle_blobs = vp_nir_tex_handle_blobs(vs_nir);
      vp_vs_scan_inputs(vs_nir, cso->vs_input_comps);
      const struct vp_vs_fetch_key raw = { { 0 } };
      vp_vs_variant_select(cso, &raw);
      /* What fails the raw variant fails every other, so stop retrying. */
      if (!cso->vxbin) {
         ralloc_free(cso->vs_nir);
         cso->vs_nir = NULL;
      }
   }
   return cso;
}

/* Residency: release a CSO's device-resident module (its vxbin loaded
 * onto the device). Frees the stage's fixed device address so a different
 * same-stage shader can take it. Safe to call when nothing is resident. */
static void
vp_cso_evict_module(struct vp_cso *cso)
{
   if (!cso)
      return;
   if (cso->vx_kernel) { vx_kernel_release(cso->vx_kernel); cso->vx_kernel = NULL; }
   if (cso->vx_kernel_post) { vx_kernel_release(cso->vx_kernel_post); cso->vx_kernel_post = NULL; }
   if (cso->vx_module) { vx_module_release(cso->vx_module); cso->vx_module = NULL; }
   vp_gs_evict_other(cso, NULL);
}

/* Release the resident kernels of a geometry shader but those of `keep`, one
 * of its variants or NULL for its own, so that one can take the stage's device
 * address. */
static void
vp_gs_evict_other(struct vp_cso *cso, const struct vp_gs_variant *keep)
{
   if (keep) {
      if (cso->vx_kernel) { vx_kernel_release(cso->vx_kernel); cso->vx_kernel = NULL; }
      if (cso->vx_kernel_post) { vx_kernel_release(cso->vx_kernel_post); cso->vx_kernel_post = NULL; }
      if (cso->vx_module) { vx_module_release(cso->vx_module); cso->vx_module = NULL; }
   }
   struct vp_gs_variant *gv[2] = { cso->gs_dev, cso->gs_list };
   for (unsigned i = 0; i < 2; i++) {
      struct vp_gs_variant *v = gv[i];
      if (!v || v == keep)
         continue;
      if (v->kernel) { vx_kernel_release(v->kernel); v->kernel = NULL; }
      if (v->post) { vx_kernel_release(v->post); v->post = NULL; }
      if (v->module) { vx_module_release(v->module); v->module = NULL; }
   }
}

/* Release whichever image holds the VP_STARTUP_FS device address so the caller
 * can load its own there. The owner is cleared first: releasing runs arbitrary
 * teardown, and the address is free from this point on either way. */
static void
vp_release_startup_fs(struct vp_context *vp)
{
   struct vp_cso *owner = vp->startup_fs_owner;
   if (!owner) {
      return;
   }
   const bool was_compute = vp->startup_fs_is_compute;
   vp->startup_fs_owner = NULL;
   if (was_compute) {
      vp_cso_evict_module(owner);
   } else {
      vp_fs_variant_make_resident(owner, -1);
   }
}

/* A CSO being destroyed must not stay named as the address holder: the next
 * claimant would evict through a freed pointer. */
static void
vp_forget_startup_fs(struct vp_context *vp, const struct vp_cso *cso)
{
   if (vp->startup_fs_owner == cso) {
      vp->startup_fs_owner = NULL;
   }
}

static void
vp_bind_vs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   /* The VS device address is fixed (VP_STARTUP_VS); evict the previously
    * resident VS so the newly-bound one can load there on the next draw. */
   if (vp->cur_vs && vp->cur_vs != cso)
      vp_cso_evict_module(vp->cur_vs);
   vp->cur_vs = cso;
   vp->lp_bind_vs_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_vs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_vs == cso)
      vp->cur_vs = NULL;
   vp_cso_evict_module(cso);
   vp->lp_delete_vs_state(pipe, cso->lp_cso);
   for (unsigned i = 0; i < cso->num_vs_variants; i++)
      vp_free_blob(cso->vs_variants[i].vxbin);
   ralloc_free(cso->vs_nir);
   free(cso->tex_pairs);
   FREE(cso);
}

/* ---- graphics: geometry-shader hooks --------------------- */

/* The device copy of a geometry shader, with its emits counted: each vertex
 * carries its stream's vertex count, the vertices in its current strip and the
 * strip's decomposed primitives so far, which is where the kernel writes the
 * vertex and the primitive it completes. An incomplete strip's vertices are
 * written over by the next one, as the specification lets them be. */
static void
vp_gs_lower(struct nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_gs_intrinsics,
            nir_lower_gs_intrinsics_per_stream |
            nir_lower_gs_intrinsics_count_primitives |
            nir_lower_gs_intrinsics_count_vertices_per_primitive |
            nir_lower_gs_intrinsics_count_decomposed_primitives |
            nir_lower_gs_intrinsics_overwrite_incomplete);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_cse);
   } while (progress);
   vp_nir_lower_fdiv_to_tfu(nir);
}

static void *
vp_create_gs_state(struct pipe_context *pipe, const struct pipe_shader_state *state)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;

   struct nir_shader *gs_nir = NULL;
   if (state->type == PIPE_SHADER_IR_NIR) {
      struct nir_shader *nir = (struct nir_shader *)state->ir.nir;
      gs_nir = vp_screen_take_dev_nir(pipe->screen, nir);
      if (!gs_nir)
         gs_nir = nir_shader_clone(NULL, nir);
      vp_scan_descriptors(nir, cso->descs, &cso->num_descs);
      cso->typeless_indexed = vp_nir_typeless_indexed(nir);
      cso->indexed_cbufs = vp_nir_indexed_image_cbufs(nir);
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen, nir, &cso->rtu_refusal);
      if (cso->rtu_refused) {
         mesa_logw("vortexpipe: geometry shader holds RTU traces the device cannot run "
                   "(%s); its draws run on llvmpipe", vp_cpu_reason_name[cso->rtu_refusal]);
         ralloc_free(gs_nir);
         gs_nir = NULL;
      }
   }

   struct pipe_shader_state lp_state = *state;
   if (state->fallback_nir) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.ir.nir = state->fallback_nir;
      lp_state.fallback_nir = NULL;
   }
   cso->lp_cso = vp->lp_create_gs_state(pipe, &lp_state);
   if (state->fallback_nir)
      ralloc_free(state->ir.nir);

   if (gs_nir) {
      vp_gs_lower(gs_nir);
      cso->gs_uses_tex = vp_nir_uses_tex(gs_nir);
      cso->gs_stores = vp_nir_stores_memory(gs_nir);
      cso->uses_addr_table = vp_nir_uses_addr_table(gs_nir);
      const int partners = vp_nir_tex_partners(gs_nir, cso->tex_partners, VP_MAX_TEX_PARTNERS);
      cso->num_tex_partners = partners > 0 ? (unsigned)partners : 0u;
      const int pairs = vp_nir_tex_pairs(gs_nir, &cso->tex_pairs);
      cso->num_tex_pairs = pairs > 0 ? (unsigned)pairs : 0u;
      cso->tex_handle_blobs = vp_nir_tex_handle_blobs(gs_nir);
      /* The kernel's variants are translated again from it (vp_gs_variant). */
      cso->gs_nir = nir_shader_clone(NULL, gs_nir);
      char *ir = NULL;
      if (vp_nir_to_llvm_gs(gs_nir, &ir, &cso->gs_info, false)) {
         /* a texture sample runs the software sampler per primitive: full budget */
         cso->gs_ok = vp_compile_vxbin(ir, VP_STARTUP_GS, vp_nir_uses_sw_abi(gs_nir),
                                       cso->gs_uses_tex, &cso->vxbin, &cso->vxbin_size);
         if (!cso->gs_ok)
            mesa_loge("vortexpipe: GS .vxbin compile failed; its draws run on llvmpipe");
         else
            vp_dbg("vortexpipe: compiled GS -> %zu bytes (%s counts, %u invocations, "
                   "%u vertices out)", cso->vxbin_size,
                   cso->gs_info.dynamic ? "dynamic" : "static",
                   cso->gs_info.invocations, cso->gs_info.max_vertices);
      } else {
         mesa_logw("vortexpipe: GS NIR->LLVM unavailable; its draws run on llvmpipe");
      }
      vp_free_ir(ir);
      ralloc_free(gs_nir);
   }
   return cso;
}

static void
vp_bind_gs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   /* The geometry kernel's device address is fixed (VP_STARTUP_GS). */
   if (vp->cur_gs && vp->cur_gs != cso)
      vp_cso_evict_module(vp->cur_gs);
   vp->cur_gs = cso;
   vp->lp_bind_gs_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_gs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_gs == cso)
      vp->cur_gs = NULL;
   vp_cso_evict_module(cso);
   vp->lp_delete_gs_state(pipe, cso->lp_cso);
   vp_free_blob(cso->vxbin);
   struct vp_gs_variant *gv[2] = { cso->gs_dev, cso->gs_list };
   for (unsigned i = 0; i < 2; i++) {
      if (gv[i]) {
         vp_free_blob(gv[i]->vxbin);
         FREE(gv[i]);
      }
   }
   ralloc_free(cso->gs_nir);
   free(cso->tex_pairs);
   FREE(cso);
}

/* ---- graphics: tessellation-shader hooks ------------------ */

static void
vp_ts_opt(struct nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_cse);
   } while (progress);
   vp_nir_lower_fdiv_to_tfu(nir);
}

/* A tessellation control or evaluation shader: llvmpipe's CSO, and the
 * device's kernel, translated from the device copy of the shader. */
static void *
vp_create_tess_state(struct pipe_context *pipe, const struct pipe_shader_state *state,
                     bool ctrl)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;

   struct nir_shader *ts_nir = NULL;
   if (state->type == PIPE_SHADER_IR_NIR) {
      struct nir_shader *nir = (struct nir_shader *)state->ir.nir;
      ts_nir = vp_screen_take_dev_nir(pipe->screen, nir);
      if (!ts_nir)
         ts_nir = nir_shader_clone(NULL, nir);
      vp_scan_descriptors(nir, cso->descs, &cso->num_descs);
      cso->typeless_indexed = vp_nir_typeless_indexed(nir);
      cso->indexed_cbufs = vp_nir_indexed_image_cbufs(nir);
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen, nir, &cso->rtu_refusal);
      if (cso->rtu_refused) {
         mesa_logw("vortexpipe: %s holds RTU traces the device cannot run (%s); its draws "
                   "run on llvmpipe", ctrl ? "TCS" : "TES",
                   vp_cpu_reason_name[cso->rtu_refusal]);
         ralloc_free(ts_nir);
         ts_nir = NULL;
      }
   }

   struct pipe_shader_state lp_state = *state;
   if (state->fallback_nir) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.ir.nir = state->fallback_nir;
      lp_state.fallback_nir = NULL;
   }
   cso->lp_cso = ctrl ? vp->lp_create_tcs_state(pipe, &lp_state)
                      : vp->lp_create_tes_state(pipe, &lp_state);
   if (state->fallback_nir)
      ralloc_free(state->ir.nir);

   if (ts_nir) {
      vp_ts_opt(ts_nir);
      if (getenv("VORTEXPIPE_DEBUG_NIR"))
         nir_print_shader(ts_nir, stderr);
      cso->ts_uses_tex = vp_nir_uses_tex(ts_nir);
      cso->ts_stores = vp_nir_stores_memory(ts_nir);
      cso->uses_addr_table = vp_nir_uses_addr_table(ts_nir);
      const int partners = vp_nir_tex_partners(ts_nir, cso->tex_partners, VP_MAX_TEX_PARTNERS);
      cso->num_tex_partners = partners > 0 ? (unsigned)partners : 0u;
      const int pairs = vp_nir_tex_pairs(ts_nir, &cso->tex_pairs);
      cso->num_tex_pairs = pairs > 0 ? (unsigned)pairs : 0u;
      cso->tex_handle_blobs = vp_nir_tex_handle_blobs(ts_nir);
      char *ir = NULL;
      const bool translated = ctrl ? vp_nir_to_llvm_tcs(ts_nir, &ir, &cso->tcs_info)
                                   : vp_nir_to_llvm_tes(ts_nir, &ir, &cso->tes_info);
      if (translated) {
         const unsigned link = VP_LINK_GFX_TESS |
                               (vp_nir_uses_sw_abi(ts_nir) ? VP_LINK_GFX_SW : 0u);
         cso->ts_ok = vp_compile_vxbin_linked(ir, ctrl ? VP_STARTUP_TCS : VP_STARTUP_TES, link,
                                              NULL, &cso->vxbin, &cso->vxbin_size);
         if (!cso->ts_ok)
            mesa_loge("vortexpipe: %s .vxbin compile failed; its draws run on llvmpipe",
                      ctrl ? "TCS" : "TES");
         else
            vp_dbg("vortexpipe: compiled %s -> %zu bytes", ctrl ? "TCS" : "TES",
                   cso->vxbin_size);
      } else {
         mesa_logw("vortexpipe: %s NIR->LLVM unavailable; its draws run on llvmpipe",
                   ctrl ? "TCS" : "TES");
      }
      vp_free_ir(ir);
      ralloc_free(ts_nir);
   }
   return cso;
}

static void *
vp_create_tcs_state(struct pipe_context *pipe, const struct pipe_shader_state *state)
{
   return vp_create_tess_state(pipe, state, true);
}

static void *
vp_create_tes_state(struct pipe_context *pipe, const struct pipe_shader_state *state)
{
   return vp_create_tess_state(pipe, state, false);
}

/* Each tessellation kernel loads at its stage's fixed device address. */
static void
vp_bind_tcs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_tcs && vp->cur_tcs != cso)
      vp_cso_evict_module(vp->cur_tcs);
   vp->cur_tcs = cso;
   vp->lp_bind_tcs_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_bind_tes_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_tes && vp->cur_tes != cso)
      vp_cso_evict_module(vp->cur_tes);
   vp->cur_tes = cso;
   vp->lp_bind_tes_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_tcs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_tcs == cso)
      vp->cur_tcs = NULL;
   vp_cso_evict_module(cso);
   vp->lp_delete_tcs_state(pipe, cso->lp_cso);
   vp_free_blob(cso->vxbin);
   free(cso->tex_pairs);
   FREE(cso);
}

static void
vp_delete_tes_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_tes == cso)
      vp->cur_tes = NULL;
   vp_cso_evict_module(cso);
   vp->lp_delete_tes_state(pipe, cso->lp_cso);
   vp_free_blob(cso->vxbin);
   free(cso->tex_pairs);
   FREE(cso);
}

/* The patch size is dynamic state: the control kernel reads it per draw. */
static void
vp_set_patch_vertices(struct pipe_context *pipe, uint8_t patch_vertices)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->patch_vertices = patch_vertices;
   vp->lp_set_patch_vertices(pipe, patch_vertices);
}

/* ---- graphics: task- and mesh-shader hooks ---------------- */

/* A task or mesh shader: its device copy translated into the body of its stage
 * kernel (task_k, mesh_k), linked at the slot a vertex or geometry kernel would
 * take, which a mesh pipeline has none of -- the mesh kernel at the vertex
 * kernel's, the task kernel at the geometry kernel's. */
static void *
vp_create_mesh_stage(struct pipe_context *pipe, const struct pipe_shader_state *state, bool task)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;

   struct nir_shader *dev_nir = NULL;
   if (state->type == PIPE_SHADER_IR_NIR) {
      struct nir_shader *nir = (struct nir_shader *)state->ir.nir;
      dev_nir = vp_screen_take_dev_nir(pipe->screen, nir);
      if (!dev_nir)
         dev_nir = nir_shader_clone(NULL, nir);
      vp_scan_descriptors(nir, cso->descs, &cso->num_descs);
      cso->typeless_indexed = vp_nir_typeless_indexed(nir);
      cso->indexed_cbufs = vp_nir_indexed_image_cbufs(nir);
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen, nir, &cso->rtu_refusal);
      if (cso->rtu_refused) {
         mesa_logw("vortexpipe: %s shader holds RTU traces the device cannot run (%s); its "
                   "draws run on llvmpipe", task ? "task" : "mesh",
                   vp_cpu_reason_name[cso->rtu_refusal]);
         ralloc_free(dev_nir);
         dev_nir = NULL;
      }
   }

   struct pipe_shader_state lp_state = *state;
   if (state->fallback_nir) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.ir.nir = state->fallback_nir;
      lp_state.fallback_nir = NULL;
   }
   cso->lp_cso = task ? vp->lp_create_ts_state(pipe, &lp_state)
                      : vp->lp_create_ms_state(pipe, &lp_state);
   if (state->fallback_nir)
      ralloc_free(state->ir.nir);

   if (dev_nir) {
      /* Workgroup memory a shader asks to start zeroed, as compute does. */
      if (dev_nir->info.zero_initialize_shared_memory && dev_nir->info.shared_size > 0) {
         dev_nir->info.shared_size = (dev_nir->info.shared_size + 15u) & ~15u;
         NIR_PASS(_, dev_nir, nir_zero_initialize_shared_memory,
                  dev_nir->info.shared_size, 16);
      }
      cso->ms_uses_tex = vp_nir_uses_tex(dev_nir);
      cso->ms_stores = vp_nir_stores_memory(dev_nir);
      cso->uses_addr_table = vp_nir_uses_addr_table(dev_nir);
      const int partners = vp_nir_tex_partners(dev_nir, cso->tex_partners, VP_MAX_TEX_PARTNERS);
      cso->num_tex_partners = partners > 0 ? (unsigned)partners : 0u;
      const int pairs = vp_nir_tex_pairs(dev_nir, &cso->tex_pairs);
      cso->num_tex_pairs = pairs > 0 ? (unsigned)pairs : 0u;
      cso->tex_handle_blobs = vp_nir_tex_handle_blobs(dev_nir);
      char *ir = NULL;
      if (vp_nir_to_llvm_mesh(dev_nir, &ir, &cso->ms_info)) {
         /* A workgroup runs as one CTA of its invocations (vp_raster's
          * ms_arg / ts_arg block): launch bounds as for compute. */
         cso->ms_ok = vp_compile_vxbin_block(ir, task ? VP_STARTUP_GS : VP_STARTUP_VS,
                                             vp_nir_uses_sw_abi(dev_nir) ? VP_LINK_GFX_SW : 0u,
                                             task ? "gfx_task_k.cpp" : "gfx_mesh_k.cpp",
                                             cso->ms_info.invocations,
                                             task ? cso->ms_info.shared_size
                                                  : vp_mesh_lmem_bytes(&cso->ms_info),
                                             &cso->vxbin, &cso->vxbin_size);
         if (!cso->ms_ok)
            mesa_loge("vortexpipe: %s shader .vxbin compile failed; its draws run on llvmpipe",
                      task ? "task" : "mesh");
         else
            vp_dbg("vortexpipe: compiled %s shader -> %zu bytes (%u invocations, %u registers, %s)",
                   task ? "task" : "mesh", cso->vxbin_size, cso->ms_info.invocations,
                   vp_vxbin_regs_named(cso->vxbin, cso->vxbin_size),
                   task ? (cso->ms_info.fanout_fixed ? "static grid" : "dynamic grid")
                        : (cso->ms_info.static_prims >= 0 ? "static count" : "dynamic count"));
      } else {
         mesa_logw("vortexpipe: %s shader NIR->LLVM unavailable; its draws run on llvmpipe",
                   task ? "task" : "mesh");
      }
      vp_free_ir(ir);
      ralloc_free(dev_nir);
   }
   return cso;
}

static void
vp_bind_mesh_stage(struct pipe_context *pipe, void *p, bool task)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   struct vp_cso    **cur = task ? &vp->cur_ts : &vp->cur_ms;
   if (*cur && *cur != cso)
      vp_cso_evict_module(*cur);
   *cur = cso;
   if (task)
      vp->lp_bind_ts_state(pipe, cso ? cso->lp_cso : NULL);
   else
      vp->lp_bind_ms_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_mesh_stage(struct pipe_context *pipe, void *p, bool task)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_ts == cso)
      vp->cur_ts = NULL;
   if (vp->cur_ms == cso)
      vp->cur_ms = NULL;
   vp_cso_evict_module(cso);
   if (task)
      vp->lp_delete_ts_state(pipe, cso->lp_cso);
   else
      vp->lp_delete_ms_state(pipe, cso->lp_cso);
   vp_free_blob(cso->vxbin);
   free(cso->tex_pairs);
   FREE(cso);
}

static void *
vp_create_ts_state(struct pipe_context *pipe, const struct pipe_shader_state *state)
{
   return vp_create_mesh_stage(pipe, state, true);
}

static void
vp_bind_ts_state(struct pipe_context *pipe, void *p)
{
   vp_bind_mesh_stage(pipe, p, true);
}

static void
vp_delete_ts_state(struct pipe_context *pipe, void *p)
{
   vp_delete_mesh_stage(pipe, p, true);
}

static void *
vp_create_ms_state(struct pipe_context *pipe, const struct pipe_shader_state *state)
{
   return vp_create_mesh_stage(pipe, state, false);
}

static void
vp_bind_ms_state(struct pipe_context *pipe, void *p)
{
   vp_bind_mesh_stage(pipe, p, false);
}

static void
vp_delete_ms_state(struct pipe_context *pipe, void *p)
{
   vp_delete_mesh_stage(pipe, p, false);
}

/* ---- graphics: fragment-shader hooks --------------------- */

/* Per-unit HW-vs-SW routing for a fragment shader, from device caps +
 * the VORTEXPIPE_FORCE_SW knob. A unit absent from the device routes to its
 * SIMT software path (never llvmpipe). All three units
 * (TEX/OM/RASTER) are wired here. SW raster implies SW OM (the one-thread-per-
 * tile kernel merges over the LSU; it has no FF frag window to feed vx_om4). */
static struct vp_sw_routing
vp_fs_routing(struct pipe_context *pipe)
{
   struct vp_screen *vps = vp_reg_get(pipe->screen);
   struct vp_sw_routing r = { false, false, false };
   const char *force = getenv("VORTEXPIPE_FORCE_SW");
   bool force_all    = force && strstr(force, "all");
   bool force_tex    = force && (strstr(force, "tex")    || force_all);
   bool force_om     = force && (strstr(force, "om")     || force_all);
   bool force_raster = force && (strstr(force, "raster") || force_all);
   r.sw_tex    = (vps && !vps->has_tex)    || force_tex;
   r.sw_om     = (vps && !vps->has_om)     || force_om;
   r.sw_raster = (vps && !vps->has_raster) || force_raster;
   if (r.sw_raster)
      r.sw_om = true;   /* SW raster has no FF window → must merge in software */
   return r;
}

/* True when the fragment shader writes the output at `location`. */
static bool
vp_fs_writes_output(struct nir_shader *nir, unsigned location)
{
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == location) {
         return true;
      }
   }
   return false;
}

/* True when the fragment shader writes a second colour source, which the
 * translator merges through the dual-source merger. */
static bool
vp_fs_writes_src1(struct nir_shader *nir)
{
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location >= FRAG_RESULT_DATA0 && var->data.index == 1)
         return true;
   }
   return false;
}

/* Count the fragment shader's colour outputs (max render-target index
 * + 1). >1 means the draw targets multiple render targets, which the SW OM MRT
 * fallback handles (the FF vx_om4 unit is single-RT). */
static unsigned
vp_fs_num_color_outputs(struct nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_shader_out_variable(var, nir) {
      unsigned loc = var->data.location;
      if (loc == FRAG_RESULT_COLOR) {
         if (n < 1) n = 1;                    /* broadcast colour -> RT0 */
      } else if (loc >= FRAG_RESULT_DATA0) {
         /* An output array takes a render target per element. */
         const unsigned end = loc - FRAG_RESULT_DATA0 +
                              MAX2(glsl_count_attribute_slots(var->type, false), 1u);
         if (end > n) n = end;
      }
   }
   return n ? n : 1;
}

/* Bit k set when the fragment shader writes colour output k; a broadcast
 * colour writes every attachment. */
static uint32_t
vp_fs_color_written(struct nir_shader *nir)
{
   uint32_t mask = 0;
   nir_foreach_shader_out_variable(var, nir) {
      const unsigned loc = var->data.location;
      if (loc == FRAG_RESULT_COLOR) {
         mask = ~0u;
      } else if (loc >= FRAG_RESULT_DATA0) {
         const unsigned slots = MAX2(glsl_count_attribute_slots(var->type, false), 1u);
         for (unsigned i = 0; i < slots && loc - FRAG_RESULT_DATA0 + i < 32; i++)
            mask |= 1u << (loc - FRAG_RESULT_DATA0 + i);
      }
   }
   return mask;
}

/* True if the fragment shader uses a texture op that always samples in software
 * (texelFetch, gathers that compare or cross cube faces). Such an FS is flagged sw_tex, so
 * the draw path skips programming the TEX unit for it. */
static bool
vp_fs_uses_sw_texop(struct nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* 1D, 2D and cube colour samples, arrays included, pick the TEX
             * unit or software per descriptor at run time. */
            const bool unit_array = tex->is_array &&
                                    (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                                     tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                                     tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE);
            /* A colour gather picks the unit or software per descriptor too;
             * a cube gather crosses faces and stays in software. */
            const bool sw_gather = tex->op == nir_texop_tg4 &&
                                   tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
            /* A depth compare picks the unit's compare stage or software per
             * descriptor; a compare gather has no unit form. */
            const bool sw_shadow = tex->is_shadow && tex->op == nir_texop_tg4;
            if (sw_shadow || (tex->is_array && !unit_array) || sw_gather ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms)
               return true;
         }
      }
   }
   return false;
}

/* The driver JIT-compiles the fragment shader at pipeline creation,
 * the same NIR -> LLVM -> .vxbin path the vertex/compute stages use
 * (a real GPU driver compiles every stage; nothing is prebuilt). */

/* Canonicalise a variant key. Built in one place so the key primed at creation
 * and the key resolved per draw cannot disagree -- if they did, every pipeline
 * would compile a second, identical variant on its first draw. sw_raster has no
 * meaning without sw_om, so the implied bit is forced here rather than at each
 * call site. */
static struct vp_fs_variant_key
vp_fs_key_make(const struct vp_sw_routing *routing, unsigned samples,
               uint8_t bgra_mask, uint8_t wide_mask, uint8_t srgb_mask,
               const uint8_t *int_fmt, unsigned zfmt, unsigned ms_flags,
               const uint8_t *om_fmt, bool dual_src, unsigned color_limit)
{
   struct vp_fs_variant_key k;
   memset(&k, 0, sizeof(k));
   k.routing = *routing;
   k.color_limit = (uint8_t)MAX2(MIN2(color_limit, GFX_OM_MAX_RT), 1u);
   k.samples = samples ? samples : 1u;
   k.bgra_mask = bgra_mask;
   k.wide_mask = wide_mask;
   k.zfmt = (uint8_t)zfmt;
   k.ms_flags = (uint8_t)ms_flags;
   if (k.wide_mask) {
      k.routing.sw_om = true;
   }
   if (k.routing.sw_raster) {
      k.routing.sw_om = true;
   }
   /* The software merger encodes sRGB itself, and takes integer attachments
    * from raw lanes like any other wide format. */
   k.srgb_mask = k.routing.sw_om ? 0u : srgb_mask;
   for (unsigned i = 0; int_fmt && i < GFX_OM_MAX_RT; i++) {
      if (!int_fmt[i])
         continue;
      if (k.routing.sw_om)
         k.wide_mask |= (uint8_t)(1u << i);
      else
         k.int_fmt[i] = int_fmt[i];
   }
   /* The single-sample software merges of a wide attachment and of dual-source
    * blending are built for the attachments' formats (om_fmt: 1 + the format,
    * 0 for none), which turns the merger's per-channel format dispatch into
    * constants. They are what makes such a merge expensive; the others keep
    * one variant for every format. */
   if (om_fmt && k.routing.sw_om && k.samples == 1 && (k.wide_mask || dual_src))
      memcpy(k.om_fmt, om_fmt, sizeof k.om_fmt);
   return k;
}

/* The depth a fragment carries to the merger, from the depth attachment. */
static unsigned
vp_fs_zfmt(const struct pipe_resource *zres)
{
   if (!zres)
      return VP_FS_Z_UNORM24;
   switch (zres->format) {
   case PIPE_FORMAT_Z16_UNORM:  return VP_FS_Z_UNORM16;
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return VP_FS_Z_FLOAT32;
   default:                     return VP_FS_Z_UNORM24;
   }
}

/* Compared field by field rather than by memcmp, so that adding a key dimension
 * forces this to be updated instead of silently comparing padding. */
static bool
vp_fs_key_equal(const struct vp_fs_variant_key *a,
                const struct vp_fs_variant_key *b)
{
   return a->samples == b->samples
       && a->bgra_mask == b->bgra_mask
       && a->wide_mask == b->wide_mask
       && a->srgb_mask == b->srgb_mask
       && !memcmp(a->int_fmt, b->int_fmt, sizeof a->int_fmt)
       && a->zfmt == b->zfmt
       && a->ms_flags == b->ms_flags
       && a->color_limit == b->color_limit
       && !memcmp(a->om_fmt, b->om_fmt, sizeof a->om_fmt)
       && a->routing.sw_tex == b->routing.sw_tex
       && a->routing.sw_om == b->routing.sw_om
       && a->routing.sw_raster == b->routing.sw_raster
       && a->routing.tex_wide == b->routing.tex_wide;
}

/* Translate + compile one fragment-shader variant from the cloned NIR. Returns
 * false and leaves the slot empty when the shader cannot be built for this key;
 * the caller then falls through to llvmpipe. */
static bool
vp_fs_variant_compile(struct vp_cso *cso, struct vp_fs_variant *v,
                      bool *out_toolchain_failed)
{
   char *ir = NULL;
   *out_toolchain_failed = false;
   /* No translation means the shader uses something the device path does not
    * implement -- a feature-coverage gap, which the compute and vertex paths
    * also report as a warning. Only the toolchain failing afterwards is an
    * error, and the caller needs the two apart to say which happened. */
   if (!vp_nir_to_llvm(cso->fs_nir, &ir, NULL, &v->key.routing, v->key.samples,
                       v->key.bgra_mask, v->key.wide_mask, v->key.srgb_mask,
                       v->key.int_fmt, v->key.zfmt, v->key.ms_flags, false,
                       v->key.color_limit))
      return false;
   /* Co-compile the gfx_sw ABI whenever this variant could call it -- a
    * routed-to-SW unit, or any shader that samples a texture (a mipmapped
    * sampler routes to the SW sampler at draw time, whether or not the texture
    * descriptor sits at a static offset). Per variant, because it is derived
    * from the routing the variant was built with. */
   const bool uses_sw = v->key.routing.sw_tex || v->key.routing.sw_om ||
                        cso->has_tex_desc || vp_nir_uses_sw_abi(cso->fs_nir);
   /* The attachment formats the software merger is built for
    * (GFX_OM_RT_FMT<k> in gfx_sw_abi.cpp). */
   char defs[160] = "";
   size_t dl = 0;
   for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
      if (v->key.om_fmt[i])
         dl += snprintf(defs + dl, sizeof defs - dl, "%s-DGFX_OM_RT_FMT%u=%u",
                        dl ? " " : "", i, v->key.om_fmt[i] - 1u);
   }
   /* a unit routed to software runs its helper per pixel (texturing only if
    * the shader samples): full budget */
   const bool ok = vp_compile_vxbin_defs(ir, VP_STARTUP_FS,
                                         uses_sw ? VP_LINK_GFX_SW : 0u, NULL,
                                         dl ? defs : NULL,
                                         (v->key.routing.sw_tex && cso->fs_uses_tex) ||
                                            v->key.routing.sw_om,
                                         &v->vxbin, &v->vxbin_size);
   vp_free_ir(ir);
   *out_toolchain_failed = !ok;
   return ok;
}

/* The variant for `key` if it has been made, compiled or not. */
static const struct vp_fs_variant *
vp_fs_variant_find(const struct vp_cso *cso, const struct vp_fs_variant_key *key)
{
   for (unsigned i = 0; i < cso->num_fs_variants; i++) {
      if (vp_fs_key_equal(&cso->fs_variants[i].key, key))
         return &cso->fs_variants[i];
   }
   return NULL;
}

/* How many variants a shader may hold: 4, or with the TEX format extension 8
 * (the routing.tex_wide dimension doubles a shader drawn with both kinds). */
static unsigned
vp_fs_variant_cap(void)
{
   return vp_compile_tex_fmt() ? VP_MAX_FS_VARIANTS : 4u;
}

/* Resolve the variant for `key`, compiling it on first use. Returns NULL when
 * the shader has no device path for this key. */
static struct vp_fs_variant *
vp_fs_variant_get(struct vp_cso *cso, const struct vp_fs_variant_key *key)
{
   for (unsigned i = 0; i < cso->num_fs_variants; i++) {
      if (vp_fs_key_equal(&cso->fs_variants[i].key, key))
         return cso->fs_variants[i].vxbin ? &cso->fs_variants[i] : NULL;
   }
   /* No NIR means no device path for this shader at all (a TGSI stage), so it
    * has no variants and must not consume a slot. */
   if (!cso->fs_nir)
      return NULL;
   if (cso->num_fs_variants >= vp_fs_variant_cap()) {
      mesa_logw("vortexpipe: fragment-shader variant table full; "
                "this draw runs on llvmpipe");
      return NULL;
   }
   struct vp_fs_variant *v = &cso->fs_variants[cso->num_fs_variants];
   memset(v, 0, sizeof(*v));
   v->key = *key;
   cso->num_fs_variants++;
   bool toolchain_failed = false;
   if (!vp_fs_variant_compile(cso, v, &toolchain_failed)) {
      if (toolchain_failed) {
         mesa_loge("vortexpipe: FS variant .vxbin compile failed");
      } else {
         mesa_logw("vortexpipe: fragment shader has no device path; "
                   "this draw runs on llvmpipe");
      }
      return NULL;
   }
   vp_dbg("vortexpipe: compiled FS variant %u -> %zu bytes "
          "(sw_tex=%d sw_om=%d sw_raster=%d samples=%u bgra_mask=0x%x "
          "wide_mask=0x%x srgb_mask=0x%x int_fmt0=%u zfmt=%u)",
          cso->num_fs_variants - 1, v->vxbin_size,
          v->key.routing.sw_tex, v->key.routing.sw_om,
          v->key.routing.sw_raster, v->key.samples, v->key.bgra_mask,
          v->key.wide_mask, v->key.srgb_mask, v->key.int_fmt[0], v->key.zfmt);
   return v;
}

/* Make `want` the resident variant. Only one fragment image can live at the
 * fixed FS device address, and the allocator rejects an overlapping reservation
 * outright, so the previous one has to be released before the next is loaded --
 * a switch that skipped this would fail the load rather than run stale code. */
static void
vp_fs_variant_make_resident(struct vp_cso *cso, int want)
{
   if (cso->fs_resident == want)
      return;
   if (cso->fs_resident >= 0) {
      struct vp_fs_variant *r = &cso->fs_variants[cso->fs_resident];
      if (r->vx_kernel) { vx_kernel_release(r->vx_kernel); r->vx_kernel = NULL; }
      if (r->vx_module) { vx_module_release(r->vx_module); r->vx_module = NULL; }
   }
   cso->fs_resident = want;
}

static void *
vp_create_fs_state(struct pipe_context *pipe,
                   const struct pipe_shader_state *state)
{
   struct vp_context *vp = vp_reg_get(pipe);

   struct vp_cso *cso = CALLOC_STRUCT(vp_cso);
   if (!cso)
      return NULL;
   /* llvmpipe runs the software fallback where there is one. The driver form
    * then gets the one pass llvmpipe applies to the shader it is given, which
    * everything below reads, and is vortexpipe's to free. */
   struct pipe_shader_state lp_state = *state;
   struct nir_shader *own_nir = NULL;
   if (state->fallback_nir && state->type == PIPE_SHADER_IR_NIR) {
      vp_screen_finalize_fallback(pipe->screen, state->fallback_nir);
      lp_state.ir.nir = state->fallback_nir;
      lp_state.fallback_nir = NULL;
      own_nir = state->ir.nir;
      NIR_PASS_V(own_nir, nir_lower_fragcolor,
                 own_nir->info.fs.color_is_dual_source ? 1 : 8);
      nir_shader_gather_info(own_nir, nir_shader_get_entrypoint(own_nir));
   }
   if (state->type == PIPE_SHADER_IR_NIR) {
      cso->rtu_refused = vp_screen_take_rtu_refusal(pipe->screen, state->ir.nir,
                                                    &cso->rtu_refusal);
      if (cso->rtu_refused)
         mesa_logw("vortexpipe: fragment shader holds RTU traces the device cannot run "
                   "(%s); it runs on llvmpipe", vp_cpu_reason_name[cso->rtu_refusal]);
   }
   cso->lp_cso = vp->lp_create_fs_state(pipe, &lp_state);
   cso->fs_routing = vp_fs_routing(pipe);
   cso->fs_num_color = 1;
   cso->fs_color_written = ~0u;
   cso->fs_resident = -1;   /* no variant holds the FS device address yet */

   if (state->type == PIPE_SHADER_IR_NIR && !cso->rtu_refused) {
      /* A >1-RT fragment shader can use the fixed-function merger -- it exports
       * once per attachment -- but only when the depth/stencil stage cannot
       * change state between those exports, and that is draw state. So the
       * decision is left to the draw path, which folds it into the variant key
       * the kernel is translated under. */
      cso->fs_num_color =
         vp_fs_num_color_outputs((struct nir_shader *)state->ir.nir);
      /* A texelFetch/shadow FS samples in software; flag it sw_tex. */
      if (vp_fs_uses_sw_texop((struct nir_shader *)state->ir.nir))
         cso->fs_routing.sw_tex = true;
      cso->fs_writes_depth =
         vp_fs_writes_output((struct nir_shader *)state->ir.nir, FRAG_RESULT_DEPTH);
      /* The fixed-function merger takes the stencil reference from its
       * register alone, so a shader exporting one merges in software. */
      cso->fs_writes_stencil =
         vp_fs_writes_output((struct nir_shader *)state->ir.nir, FRAG_RESULT_STENCIL);
      if (cso->fs_writes_stencil)
         cso->fs_routing.sw_om = true;
      cso->fs_dual_src = vp_fs_writes_src1((struct nir_shader *)state->ir.nir);
      cso->fs_color_written =
         vp_fs_color_written((struct nir_shader *)state->ir.nir);
      cso->fs_writes_memory = ((struct nir_shader *)state->ir.nir)->info.writes_memory;
      cso->fs_early_tests =
         ((struct nir_shader *)state->ir.nir)->info.fs.early_fragment_tests;
      cso->fs_sample_shading =
         ((struct nir_shader *)state->ir.nir)->info.fs.uses_sample_shading;
      /* The descriptors the FS reaches (SSBO/UBO/AS) — recorded for
       * the descriptor-blob relocation the SSBO path needs (follow-up). */
      vp_scan_descriptors((struct nir_shader *)state->ir.nir,
                          cso->descs, &cso->num_descs);
      cso->typeless_indexed = vp_nir_typeless_indexed((struct nir_shader *)state->ir.nir);
      cso->indexed_cbufs = vp_nir_indexed_image_cbufs((struct nir_shader *)state->ir.nir);
      cso->fs_uses_tex = vp_nir_uses_tex((struct nir_shader *)state->ir.nir);
      /* The device's own copy of the shader, lowered for a warp rather than for
       * llvmpipe's vector width. Subgroup lowering constant-folds
       * gl_SubgroupSize and sizes ballot/shuffle, so a shader llvmpipe finalized
       * reports llvmpipe's width from the fragment stage -- and this driver
       * advertises subgroup operations there.
       *
       * The device copy is taken before llvmpipe finalizes, which is the only
       * point the width is still open, so it has not been through
       * nir_lower_fragcolor. Apply that one pass here with the argument
       * llvmpipe uses, so the clone matches what the first translation would
       * otherwise have seen. A miss falls back to cloning llvmpipe's shader,
       * which is correct in everything but the subgroup width. */
      cso->fs_nir = vp_screen_take_dev_nir(pipe->screen,
                                           (struct nir_shader *)state->ir.nir);
      if (cso->fs_nir) {
         NIR_PASS_V(cso->fs_nir, nir_lower_fragcolor,
                    cso->fs_nir->info.fs.color_is_dual_source ? 1 : 8);
      } else {
         cso->fs_nir = nir_shader_clone(NULL, (struct nir_shader *)state->ir.nir);
      }
      /* On the copy the kernel is translated from, which is what reads the table. */
      cso->uses_addr_table = vp_nir_uses_addr_table(cso->fs_nir);
      /* Locate the sampled textures' descriptors, one per TEX stage, so the
       * draw can pick the right texture per stage; false ⇒ fall back to
       * cur_tex. Scanned on the copy the kernel is translated from, which numbers
       * the stages the same way. */
      const int stages = vp_nir_fs_tex_stages(cso->fs_nir,
                                              cso->tex_desc_cbuf, cso->tex_desc_offset,
                                              cso->tex_smp_cbuf, cso->tex_smp_offset);
      cso->fs_bindless_tex = stages < 0;
      cso->num_tex_stages = stages > 0 ? (unsigned)stages : 0u;
      cso->has_tex_desc = stages > 0;
      if (!cso->has_tex_desc &&
          vp_scan_tex_descriptor(cso->fs_nir, &cso->tex_desc_cbuf[0], &cso->tex_desc_offset[0])) {
         cso->has_tex_desc = true;
         cso->tex_smp_cbuf[0] = cso->tex_desc_cbuf[0];
         cso->tex_smp_offset[0] = cso->tex_desc_offset[0];
      }
      /* Only a bindless FS reads pair entries; a staged one takes its sampler
       * state from the stage's own sampler descriptor. */
      const int fs_pairs = cso->fs_bindless_tex
         ? vp_nir_tex_pairs(cso->fs_nir, &cso->tex_pairs) : 0;
      const int fs_partners = cso->fs_bindless_tex
         ? vp_nir_tex_partners(cso->fs_nir, cso->tex_partners, VP_MAX_TEX_PARTNERS) : 0;
      cso->num_tex_partners = fs_partners > 0 ? (unsigned)fs_partners : 0u;
      cso->num_tex_pairs = fs_pairs > 0 ? (unsigned)fs_pairs : 0u;
      cso->tex_handle_blobs = cso->fs_bindless_tex ? vp_nir_tex_handle_blobs(cso->fs_nir) : 0u;
      /* Prime the single-sample red-first variant here, through the same path a
       * draw resolves, so a pipeline that only ever needs one pays its compile
       * at creation rather than inside its first draw. No framebuffer is bound
       * yet, so a pipeline that turns out to render blue-first compiles its
       * variant on its first draw instead. */
      const struct vp_fs_variant_key k0 =
         vp_fs_key_make(&cso->fs_routing, 1, 0, 0, 0, NULL, VP_FS_Z_UNORM24, 0, NULL, false,
                        cso->fs_num_color);
      if (!vp_fs_variant_get(cso, &k0)) {
         mesa_logw("vortexpipe: FS NIR->LLVM unavailable; "
                   "fragment stage runs on llvmpipe");
      }
   }
   ralloc_free(own_nir);
   return cso;
}

static void
vp_bind_fs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   /* FS device address is fixed (VP_STARTUP_FS); evict the previously resident
    * FS -- whichever of its variants held the address -- so the newly-bound one
    * can load there on the next draw. */
   if (vp->cur_fs && vp->cur_fs != cso)
      vp_fs_variant_make_resident(vp->cur_fs, -1);
   /* A resident compute kernel occupies the same address. */
   if (vp->cur_cso)
      vp_cso_evict_module(vp->cur_cso);
   vp->cur_fs = cso;
   vp->lp_bind_fs_state(pipe, cso ? cso->lp_cso : NULL);
}

static void
vp_delete_fs_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_cso     *cso = p;
   if (vp->cur_fs == cso)
      vp->cur_fs = NULL;
   vp_forget_startup_fs(vp, cso);
   vp_fs_variant_make_resident(cso, -1);   /* release whatever is resident */
   for (unsigned i = 0; i < cso->num_fs_variants; i++)
      vp_free_blob(cso->fs_variants[i].vxbin);
   vp->lp_delete_fs_state(pipe, cso->lp_cso);
   if (cso->fs_nir)
      ralloc_free(cso->fs_nir);
   free(cso->tex_pairs);
   FREE(cso);
}

/* ---- graphics: texture-sampler state --------------------- */


static uint32_t
vp_vx_filter(unsigned f)
{
   return (f == PIPE_TEX_FILTER_LINEAR) ? VX_TEX_FILTER_BILINEAR
                                        : VX_TEX_FILTER_POINT;
}

static uint32_t
vp_vx_wrap(unsigned w)
{
   switch (w) {
   case PIPE_TEX_WRAP_REPEAT:          return VX_TEX_WRAP_REPEAT;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:   return VX_TEX_WRAP_MIRROR;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER: return VX_TEX_WRAP_BORDER;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE: return VX_TEX_WRAP_MIRROR_CLAMP;
   default:                            return VX_TEX_WRAP_CLAMP;
   }
}

/* The sampler's border colour as the ARGB8888 word substituted for an
 * out-of-range tap. The same word serves both samplers: the texture unit
 * substitutes after its format decode, where a texel is already ARGB8888. Only
 * the standard transparent/opaque black and opaque white are expressible
 * exactly; a custom colour quantizes to eight bits per channel. */
static uint32_t
vp_vx_border_rgba(const float rgba[4])
{
   float c[4];
   for (unsigned i = 0; i < 4; i++) {
      float f = rgba[i];
      c[i] = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
   }
   /* The order of a decoded texel, which the border tap replaces: alpha in the
    * high byte, then red, green and blue. */
   return ((uint32_t)(c[3] * 255.0f + 0.5f) << 24)
        | ((uint32_t)(c[0] * 255.0f + 0.5f) << 16)
        | ((uint32_t)(c[1] * 255.0f + 0.5f) << 8)
        |  (uint32_t)(c[2] * 255.0f + 0.5f);
}

static uint32_t
vp_vx_border(const struct pipe_sampler_state *s)
{
   return vp_vx_border_rgba(s->border_color.f);
}

/* LOD clamp/bias in Q(VX_TEX_LOD_FRAC_BITS). The shader applies
 * λ = clamp(λ + bias, min_lod, max_lod) before level selection. The bounds are
 * clamped to the addressable LOD range (Vulkan's default maxLod is ~1000), and a
 * pathologically large bias is bounded too so the fixed-point conversion cannot
 * overflow (the in-shader clamp caps it anyway). */
static void
vp_sampler_set_lod(struct vp_sampler_cso *s, float min_lod, float max_lod,
                   float lod_bias)
{
   const float lod_q = (float)(1 << VX_TEX_LOD_FRAC_BITS);
   const float lod_max = (float)VX_TEX_LOD_MAX;
   float lmax = max_lod < 0.0f ? 0.0f : max_lod;
   float lmin = min_lod < 0.0f ? 0.0f : min_lod;
   if (lmax > lod_max)
      lmax = lod_max;
   if (lmin > lod_max)
      lmin = lod_max;
   float lbias = lod_bias;
   if (lbias >  lod_max) lbias =  lod_max;
   if (lbias < -lod_max) lbias = -lod_max;
   s->max_lod  = (uint32_t)(lmax * lod_q + 0.5f);
   s->min_lod  = (uint32_t)(lmin * lod_q + 0.5f);
   s->lod_bias = (int32_t)(lbias * lod_q);
}

/* Translate a Gallium sampler state to the VX TEX encoding. */
static void
vp_sampler_from_pipe(const struct pipe_sampler_state *state, struct vp_sampler_cso *s)
{
   s->filter     = vp_vx_filter(state->mag_img_filter);
   s->min_filter = vp_vx_filter(state->min_img_filter);
   s->wrap_u = vp_vx_wrap(state->wrap_s);
   s->wrap_v = vp_vx_wrap(state->wrap_t);
   s->wrap_w = vp_vx_wrap(state->wrap_r);
   s->border = vp_vx_border(state);
   /* Vulkan has no "disable mipmapping" flag; a non-mipmapped NEAREST/LINEAR
    * sampler is expressed as max_lod == 0.25, which clamps the LOD so only the
    * base level is ever read. A level >= 1 is reachable only when max_lod > 0.5
    * (nearest-mip selects ceil(lod + 0.5) - 1), so that is the mipmap-enable
    * test — min_mip_filter is always NEAREST here and cannot distinguish them. */
   s->mip_enable = (state->max_lod > 0.5f);
   s->mip_linear = (state->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR);
   /* sampler2DShadow: capture the depth-compare mode + op (mapped to the VX
    * compare enum at draw time, where vp_vx_depth_func is in scope). */
   s->compare_enable = (state->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE);
   s->compare_func = state->compare_func;
   s->unnormalized = state->unnormalized_coords;
   s->seamless = state->seamless_cube_map;
   s->aniso = state->max_anisotropy > 16 ? 16u : state->max_anisotropy;
   memcpy(s->border_t, state->border_color.ui, sizeof s->border_t);
   s->reduction = (state->reduction_mode == PIPE_TEX_REDUCTION_MIN) ? VX_TEX_REDUCTION_MIN
                : (state->reduction_mode == PIPE_TEX_REDUCTION_MAX) ? VX_TEX_REDUCTION_MAX
                : VX_TEX_REDUCTION_AVG;
   vp_sampler_set_lod(s, state->min_lod, state->max_lod, state->lod_bias);
}

/* Capture every sampled view and sampler for the Vortex TEX paths.
 *
 * lavapipe does not bind app textures through set_sampler_views (it
 * keeps descriptors in a buffer the shader dereferences); the one
 * place the underlying pipe_sampler_view / pipe_sampler_state surface
 * is create_texture_handle. lavapipe calls it twice per resource: an
 * image view passes the view (sampler state NULL), a sampler passes
 * the state (view NULL). Views are recorded by the host base their
 * descriptors carry, samplers by the sampler_index llvmpipe hands back,
 * so any descriptor can be resolved to both. cur_tex / cur_sampler keep
 * the latest of each for a fragment shader with no bindless handle. */
static bool vp_view_matches(const struct vp_tex_view *v, const void *functions,
                            const struct lp_jit_texture *jit);

/* A deleted handle's view goes with it: a descriptor still naming it -- an unused
 * one the application filled before destroying its view -- must not be taken
 * for a texture whose storage is gone. */
static void
vp_delete_texture_handle(struct pipe_context *pipe, uint64_t handle)
{
   struct vp_context *vp = vp_reg_get(pipe);
   for (unsigned i = 0; i < vp->n_views; ) {
      if (vp->views[i].handle == handle) {
         pipe_resource_reference(&vp->views[i].res, NULL);
         vp->views[i] = vp->views[--vp->n_views];
      } else {
         i++;
      }
   }
   vp->lp_delete_texture_handle(pipe, handle);
}

static uint64_t
vp_create_image_handle(struct pipe_context *pipe, const struct pipe_image_view *view)
{
   struct vp_context *vp = vp_reg_get(pipe);
   const uint64_t handle = vp->lp_create_image_handle(pipe, view);
   const void *f = handle ? ((const struct lp_texture_handle *)(uintptr_t)handle)->functions
                          : NULL;
   if (!f)
      return handle;
   for (unsigned i = 0; i < vp->n_image_functions; i++)
      if (vp->image_functions[i] == f)
         return handle;
   if (vp->n_image_functions == vp->image_functions_cap) {
      const unsigned cap = vp->image_functions_cap ? vp->image_functions_cap * 2 : 32;
      const void **t = realloc(vp->image_functions, cap * sizeof *t);
      if (!t)
         return handle;
      vp->image_functions = t;
      vp->image_functions_cap = cap;
   }
   vp->image_functions[vp->n_image_functions++] = f;
   return handle;
}

static uint64_t
vp_create_texture_handle(struct pipe_context *pipe,
                         struct pipe_sampler_view *view,
                         const struct pipe_sampler_state *state)
{
   struct vp_context *vp = vp_reg_get(pipe);
   uint64_t handle = vp->lp_create_texture_handle(pipe, view, state);
   if (view && view->texture) {
      vp->cur_tex = view->texture;
      vp->cur_tex_first_level = view->u.tex.first_level;
      vp->cur_tex_last_level  = view->u.tex.last_level;
      /* The cube-ness of a cube/cube-array sampler lives on the view, not the
       * resource (lavapipe backs a cube with a 2D-array resource). Capture the
       * view target + layer count so the SW cube-array layer clamp knows the
       * cube count (last-first+1)/6. */
      vp->cur_tex_target = view->target;
      const bool is_buf = view->target == PIPE_BUFFER;
      vp->cur_tex_layers = is_buf ? 1u : view->u.tex.last_layer - view->u.tex.first_layer + 1u;
      vp->cur_tex_first_layer = is_buf ? 0u : view->u.tex.first_layer;
      vp->cur_tex_buf_offset = is_buf ? view->u.buf.offset : 0u;
      vp->cur_tex_buf_size = is_buf ? view->u.buf.size : 0u;
      vp->cur_tex_format = view->format;
      /* Pack the view's component swizzle (PIPE_SWIZZLE_* 0..5) so the SW gather
       * can remap the requested component to the mapped source channel. */
      vp->cur_tex_swizzle = (view->swizzle_r & 0x7u)
                          | ((view->swizzle_g & 0x7u) << 3)
                          | ((view->swizzle_b & 0x7u) << 6)
                          | ((view->swizzle_a & 0x7u) << 9);
      vp_dbg("vortexpipe: TEX texture captured (%ux%u) base_level=%u swizzle=0x%x",
             vp->cur_tex->width0, vp->cur_tex->height0, vp->cur_tex_first_level,
             vp->cur_tex_swizzle);
      struct pipe_resource *res = view->texture;
      /* A map of a sparse texture is a staging copy llvmpipe detiles into, at
       * a new address every time; its reservation is the storage. */
      const uint8_t *sparse_base = NULL;
      uint32_t sparse_size = 0;
      const bool sparse = (res->flags & PIPE_RESOURCE_FLAG_SPARSE) &&
                          vp_resource_host_range(res, &sparse_base, &sparse_size);
      struct pipe_transfer *xfer = NULL;
      const void *base = sparse ? sparse_base
                                : pipe_texture_map(pipe, res, 0, 0, PIPE_MAP_READ,
                                                   0, 0, res->width0, res->height0, &xfer);
      if (base) {
         if (xfer)
            pipe_texture_unmap(pipe, xfer);
         struct vp_tex_view nv = {
            .base = base, .res = res, .target = view->target,
            .layers = vp->cur_tex_layers,
            .swizzle = vp->cur_tex_swizzle,
            .first_level = is_buf ? 0u : view->u.tex.first_level,
            .last_level = is_buf ? 0u : view->u.tex.last_level,
            .format = view->format,
            .first_layer = vp->cur_tex_first_layer,
            .buf_offset = vp->cur_tex_buf_offset,
            .buf_size = vp->cur_tex_buf_size,
            .functions = handle ? ((const struct lp_texture_handle *)(uintptr_t)handle)->functions
                                : NULL,
            .handle = handle,
            .backed = vp_screen_host_mapped(pipe->screen, base),
         };
         lp_jit_texture_from_pipe(&nv.jit, view);
         /* Several views of one resource coexist, one entry per live handle, so
          * deleting one handle leaves an identical view's entry in place. Each
          * entry holds a reference on its resource, so a pointer it carries
          * cannot come to name another one; an entry whose resource now has
          * other storage (rebound memory) is dropped as stale. */
         for (unsigned i = 0; i < vp->n_views; ) {
            struct vp_tex_view *e = &vp->views[i];
            if (e->res == res && e->base != base) {
               pipe_resource_reference(&e->res, NULL);
               vp->views[i] = vp->views[--vp->n_views];
            } else {
               i++;
            }
         }
         if (vp->n_views == vp->views_cap) {
            unsigned cap = vp->views_cap ? vp->views_cap * 2 : 32;
            struct vp_tex_view *t = realloc(vp->views, cap * sizeof *t);
            if (t) {
               vp->views = t;
               vp->views_cap = cap;
            }
         }
         if (vp->n_views < vp->views_cap) {
            nv.res = NULL;
            pipe_resource_reference(&nv.res, res);
            vp->views[vp->n_views++] = nv;
         }
      }
   }
   if (state) {
      vp_sampler_from_pipe(state, &vp->cur_sampler_store);
      vp->cur_sampler = &vp->cur_sampler_store;
      const struct lp_texture_handle *h =
         (const struct lp_texture_handle *)(uintptr_t)handle;
      if (h) {
         unsigned idx = h->sampler_index;
         if (idx >= vp->samplers_cap) {
            unsigned cap = vp->samplers_cap ? vp->samplers_cap : 16;
            while (cap <= idx)
               cap *= 2;
            struct vp_sampler_cso *ns = realloc(vp->samplers, cap * sizeof *ns);
            bool *nv = ns ? realloc(vp->sampler_valid, cap * sizeof *nv) : NULL;
            if (ns)
               vp->samplers = ns;
            if (nv) {
               memset(nv + vp->samplers_cap, 0,
                      (cap - vp->samplers_cap) * sizeof *nv);
               vp->sampler_valid = nv;
               vp->samplers_cap = cap;
            }
         }
         if (idx < vp->samplers_cap) {
            vp->samplers[idx] = vp->cur_sampler_store;
            vp->sampler_valid[idx] = true;
         }
      }
      vp_dbg("vortexpipe: TEX sampler captured mag=%u min=%u wrap=%u,%u mip_enable=%u mip_linear=%u",
             vp->cur_sampler->filter, vp->cur_sampler->min_filter,
             vp->cur_sampler->wrap_u, vp->cur_sampler->wrap_v,
             vp->cur_sampler->mip_enable, vp->cur_sampler->mip_linear);
   }
   return handle;
}

/* Whether view `v` is the one a descriptor holding `functions` and `jit` was
 * written from. */
static bool
vp_view_matches(const struct vp_tex_view *v, const void *functions,
                const struct lp_jit_texture *jit)
{
   const unsigned l = jit->first_level < PIPE_MAX_TEXTURE_LEVELS ? jit->first_level : 0u;
   return v->functions == functions && v->jit.base == jit->base &&
          v->jit.width == jit->width && v->jit.height == jit->height &&
          v->jit.depth == jit->depth && v->jit.first_level == jit->first_level &&
          v->jit.last_level == jit->last_level &&
          v->jit.mip_offsets[l] == jit->mip_offsets[l];
}

static const struct vp_tex_view *vp_find_view(const struct vp_context *vp, const void *base);

/* The bound view's format, which may reinterpret its resource's. */
static enum pipe_format
vp_cur_tex_format(const struct vp_context *vp)
{
   return vp->cur_tex_format != PIPE_FORMAT_NONE ? vp->cur_tex_format : vp->cur_tex->format;
}

/* The view a sampled-image descriptor was written from: an exact match on what
 * the descriptor holds, else the last view of the same storage. The fallback
 * needs the descriptor's sample functions to be some captured view's, which
 * keeps buffer descriptors -- they carry none -- from being taken for a view
 * their pointer happens to share. A storage image's descriptor carries its
 * view's functions and may still match; its texture header then goes unused. */
static const struct vp_tex_view *
vp_find_view_desc(const struct vp_context *vp, const struct lp_descriptor *d)
{
   bool sampled = false;
   for (unsigned i = 0; i < vp->n_views; i++) {
      if (vp_view_matches(&vp->views[i], d->functions, &d->texture))
         return &vp->views[i];
      sampled |= d->functions && vp->views[i].functions == d->functions;
   }
   return sampled && d->texture.base ? vp_find_view(vp, d->texture.base) : NULL;
}

static const struct vp_tex_view *
vp_find_view(const struct vp_context *vp, const void *base)
{
   for (unsigned i = 0; i < vp->n_views; i++)
      if (vp->views[i].base == base)
         return &vp->views[i];
   return NULL;
}

/* What vp_resolve_tex_from_desc found in a TEX stage's descriptor. */
enum vp_tex_resolve {
   VP_TEX_MISS = 0, /* nothing it could read: cur_tex is left as it was */
   VP_TEX_VIEW,     /* a recorded view, now in the cur_tex state */
   VP_TEX_NULL,     /* a null descriptor (robustness2 nullDescriptor): no view */
};

/* Pick the texture the FS actually samples this draw. lavapipe keeps sampled
 * images in per-set descriptor blobs the shader dereferences (not through
 * set_sampler_views), so a shader with >1 bound texture would otherwise all
 * resolve to the last handle create_texture_handle captured. Read
 * lp_jit_texture.base (offset 0 of the sampled image's lp_descriptor) from the
 * bound blob at the (cbuf_index, offset) of the FS's TEX stage `stage` and
 * match it to a recorded view, overriding cur_tex. A whole descriptor with no
 * base is a null one -- lavapipe clears a null view's lp_jit_texture -- and is
 * VP_TEX_NULL: the stage has no texture, and must not take the captured one,
 * which is some other image. On any other miss (no bindless handle, unmapped
 * blob, unrecorded base) cur_tex is left as it was and the result is
 * VP_TEX_MISS: the single-texture path falls back to the captured texture, a
 * multi-stage draw cannot. */
static enum vp_tex_resolve
vp_resolve_tex_from_desc(struct pipe_context *pipe, struct vp_context *vp,
                         const struct vp_cso *fs, unsigned stage)
{
   if (!fs || !fs->has_tex_desc)
      return VP_TEX_MISS;
   unsigned ci = fs->tex_desc_cbuf[stage];
   const unsigned doff = fs->tex_desc_offset[stage];
   if (ci >= GFX_FS_DESC_SLOTS || !vp->fs_cbuf[ci])
      return VP_TEX_MISS;
   if (doff + sizeof(const void *) > vp->fs_cbuf_sz[ci])
      return VP_TEX_MISS;
   struct pipe_transfer *xfer = NULL;
   const uint8_t *blob = pipe_buffer_map(pipe, vp->fs_cbuf[ci], PIPE_MAP_READ, &xfer);
   if (!blob)
      return VP_TEX_MISS;
   struct lp_descriptor d;
   const bool whole = doff + sizeof d <= vp->fs_cbuf_sz[ci];
   memset(&d, 0, sizeof d);
   memcpy(&d, blob + vp->fs_cbuf_off[ci] + doff,
          whole ? sizeof d : sizeof(const void *));
   pipe_buffer_unmap(pipe, xfer);
   if (whole && !d.texture.base)
      return VP_TEX_NULL;
   const struct vp_tex_view *v = whole ? vp_find_view_desc(vp, &d)
                                       : vp_find_view(vp, d.texture.base);
   if (!v)
      return VP_TEX_MISS;
   /* The sampler state comes from the op's sampler descriptor: the texture's
    * own for a combined image sampler, another for a separate sampler. */
   struct lp_descriptor sd = d;
   bool sd_whole = whole;
   const unsigned sci = fs->tex_smp_cbuf[stage], soff = fs->tex_smp_offset[stage];
   if (sci != ci || soff != doff) {
      sd_whole = false;
      if (sci < GFX_FS_DESC_SLOTS && vp->fs_cbuf[sci] &&
          soff + sizeof sd <= vp->fs_cbuf_sz[sci]) {
         struct pipe_transfer *sx = NULL;
         const uint8_t *sb = pipe_buffer_map(pipe, vp->fs_cbuf[sci], PIPE_MAP_READ, &sx);
         if (sb) {
            memcpy(&sd, sb + vp->fs_cbuf_off[sci] + soff, sizeof sd);
            pipe_buffer_unmap(pipe, sx);
            sd_whole = true;
         }
      }
   }
   vp->cur_tex        = v->res;
   vp->cur_tex_target = v->target;
   vp->cur_tex_layers = v->layers;
   vp->cur_tex_first_layer = v->first_layer;
   vp->cur_tex_buf_offset = v->buf_offset;
   vp->cur_tex_buf_size = v->buf_size;
   vp->cur_tex_format = v->format;
   vp->cur_tex_first_level = v->first_level;
   vp->cur_tex_last_level  = v->last_level;
   /* The view's component mapping and the descriptor's own sampler, not
    * whichever were created last. */
   vp->cur_tex_swizzle = v->swizzle;
   if (sd_whole && sd.texture.sampler_index < vp->samplers_cap &&
       vp->sampler_valid[sd.texture.sampler_index]) {
      vp->cur_sampler_desc = vp->samplers[sd.texture.sampler_index];
      vp_sampler_set_lod(&vp->cur_sampler_desc, sd.sampler.min_lod,
                         sd.sampler.max_lod, sd.sampler.lod_bias);
      vp->cur_sampler_desc.mip_enable = (sd.sampler.max_lod > 0.5f);
      vp->cur_sampler_desc.border = vp_vx_border_rgba(sd.sampler.border_color);
      memcpy(vp->cur_sampler_desc.border_t, sd.sampler.border_color,
             sizeof vp->cur_sampler_desc.border_t);
      vp->cur_sampler = &vp->cur_sampler_desc;
   } else if (vp->cur_sampler == &vp->cur_sampler_desc) {
      /* The descriptor's own sampler is unknown; the one left from another
       * stage's resolve is not this view's, the captured one is the fallback. */
      vp->cur_sampler = &vp->cur_sampler_store;
   }
   return VP_TEX_VIEW;
}

/* ---- graphics: vertex input ---------------------------------------- *
 * The VS runs as a Vortex compute kernel that fetches each thread's
 * vertex attributes from device memory, so vortexpipe captures the
 * vertex-elements layout + the bound vertex buffers and hands them to
 * vp_launch_vs. The velems cso is registered in the pointer registry
 * (keyed by the llvmpipe cso) like the depth/blend csos -- csos made
 * by util_blitter before the hooks armed pass straight through. */
static void *
vp_create_vertex_elements_state(struct pipe_context *pipe, unsigned num,
                                const struct pipe_vertex_element *elements)
{
   struct vp_context *vp = vp_reg_get(pipe);
   void *lp_cso = vp->lp_create_vertex_elements_state(pipe, num, elements);

   struct vp_velems_cso *cso = CALLOC_STRUCT(vp_velems_cso);
   if (cso && num <= VP_MAX_VERTEX_ATTRIBS) {
      cso->num = num;
      for (unsigned i = 0; i < num; i++) {
         cso->src_offset[i]      = elements[i].src_offset;
         cso->src_stride[i]      = elements[i].src_stride;
         cso->buffer_index[i]    = elements[i].vertex_buffer_index;
         cso->src_format[i]      = (uint16_t)elements[i].src_format;
         cso->instance_divisor[i] = elements[i].instance_divisor;
      }
      vp_reg_put(lp_cso, cso);
   } else {
      /* >VP_MAX_VERTEX_ATTRIBS attributes: leave unregistered -> the draw sees
       * cur_velems == NULL and falls back to llvmpipe. */
      FREE(cso);
   }
   return lp_cso;
}

static void
vp_bind_vertex_elements_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->cur_velems = p ? vp_reg_get(p) : NULL;
   vp->lp_bind_vertex_elements_state(pipe, p);
}

static void
vp_delete_vertex_elements_state(struct pipe_context *pipe, void *p)
{
   struct vp_context    *vp  = vp_reg_get(pipe);
   struct vp_velems_cso *cso = p ? vp_reg_get(p) : NULL;
   if (cso) {
      if (vp->cur_velems == cso)
         vp->cur_velems = NULL;
      vp_reg_del(p);
      FREE(cso);
   }
   vp->lp_delete_vertex_elements_state(pipe, p);
}

static void
vp_set_vertex_buffers(struct pipe_context *pipe, unsigned count,
                      const struct pipe_vertex_buffer *buffers)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->num_vbufs = 0;
   if (buffers && count <= VP_MAX_VERTEX_ATTRIBS) {
      for (unsigned i = 0; i < count; i++)
         vp->vbufs[i] = buffers[i];
      vp->num_vbufs = count;
   }
   vp->lp_set_vertex_buffers(pipe, count, buffers);
}

/* ---- graphics: framebuffer interception ------------------ */

/* Residency: defined below, used by set_framebuffer_state to flush the
 * outgoing render pass's resident colour back before the framebuffer changes. */
static void vp_fb_invalidate(struct pipe_context *pipe, struct vp_context *vp);

/* Map a colour attachment format to what the output merger stores, how wide a
 * texel is, and which lane the fragment wrapper must put red in. Returns false
 * for a format the merger has no encoding for.
 *
 * The lane order is not a free choice for the narrow formats. The merger's
 * working colour is ARGB8888 -- om_encode_color reads red at bit 16 -- so R8
 * and RG8, which take their channels from there, need a blue-first pack whatever
 * the attachment looks like in memory. The 32-bit formats keep the memory order
 * they name, and sRGB follows its own: the transfer function is applied per
 * channel to the low three bytes, which is the same set under either order. */
static bool
vp_om_color_format(enum pipe_format format, uint32_t *out_fmt, uint32_t *out_bpp,
                   bool *out_bgra)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_A8R8G8B8; *out_bpp = 4; *out_bgra = false;
      return true;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_A8R8G8B8; *out_bpp = 4; *out_bgra = true;
      return true;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
      *out_fmt = VX_OM_COLOR_FORMAT_SRGB8A8;  *out_bpp = 4; *out_bgra = false;
      return true;
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      *out_fmt = VX_OM_COLOR_FORMAT_SRGB8A8;  *out_bpp = 4; *out_bgra = true;
      return true;
   case PIPE_FORMAT_R8_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_R8;       *out_bpp = 1; *out_bgra = true;
      return true;
   case PIPE_FORMAT_R8G8_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_RG8;      *out_bpp = 2; *out_bgra = true;
      return true;
   case PIPE_FORMAT_B5G6R5_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_R5G6B5;   *out_bpp = 2; *out_bgra = true;
      return true;
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      *out_fmt = VX_OM_COLOR_FORMAT_A1R5G5B5; *out_bpp = 2; *out_bgra = true;
      return true;
   default:
      break;
   }
   /* Wide formats: the merger stores them from the shader's raw output lanes in
    * RGBA order, so none is blue-first. */
   static const struct { enum pipe_format pf; uint32_t vx; uint32_t bpp; } wide[] = {
      { PIPE_FORMAT_R16_FLOAT,          VX_OM_COLOR_FORMAT_R16F,       2 },
      { PIPE_FORMAT_R16G16_FLOAT,       VX_OM_COLOR_FORMAT_RG16F,      4 },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, VX_OM_COLOR_FORMAT_RGBA16F,    8 },
      { PIPE_FORMAT_R32_FLOAT,          VX_OM_COLOR_FORMAT_R32F,       4 },
      { PIPE_FORMAT_R32G32_FLOAT,       VX_OM_COLOR_FORMAT_RG32F,      8 },
      { PIPE_FORMAT_R32G32B32A32_FLOAT, VX_OM_COLOR_FORMAT_RGBA32F,   16 },
      { PIPE_FORMAT_R11G11B10_FLOAT,    VX_OM_COLOR_FORMAT_R11G11B10F, 4 },
      { PIPE_FORMAT_R10G10B10A2_UNORM,  VX_OM_COLOR_FORMAT_RGB10A2,    4 },
      { PIPE_FORMAT_R8_UINT,            VX_OM_COLOR_FORMAT_R8UI,       1 },
      { PIPE_FORMAT_R8_SINT,            VX_OM_COLOR_FORMAT_R8I,        1 },
      { PIPE_FORMAT_R8G8_UINT,          VX_OM_COLOR_FORMAT_RG8UI,      2 },
      { PIPE_FORMAT_R8G8_SINT,          VX_OM_COLOR_FORMAT_RG8I,       2 },
      { PIPE_FORMAT_R8G8B8A8_UINT,      VX_OM_COLOR_FORMAT_RGBA8UI,    4 },
      { PIPE_FORMAT_R8G8B8A8_SINT,      VX_OM_COLOR_FORMAT_RGBA8I,     4 },
      { PIPE_FORMAT_R16_UINT,           VX_OM_COLOR_FORMAT_R16UI,      2 },
      { PIPE_FORMAT_R16_SINT,           VX_OM_COLOR_FORMAT_R16I,       2 },
      { PIPE_FORMAT_R16G16_UINT,        VX_OM_COLOR_FORMAT_RG16UI,     4 },
      { PIPE_FORMAT_R16G16_SINT,        VX_OM_COLOR_FORMAT_RG16I,      4 },
      { PIPE_FORMAT_R16G16B16A16_UINT,  VX_OM_COLOR_FORMAT_RGBA16UI,   8 },
      { PIPE_FORMAT_R16G16B16A16_SINT,  VX_OM_COLOR_FORMAT_RGBA16I,    8 },
      { PIPE_FORMAT_R32_UINT,           VX_OM_COLOR_FORMAT_R32UI,      4 },
      { PIPE_FORMAT_R32_SINT,           VX_OM_COLOR_FORMAT_R32I,       4 },
      { PIPE_FORMAT_R32G32_UINT,        VX_OM_COLOR_FORMAT_RG32UI,     8 },
      { PIPE_FORMAT_R32G32_SINT,        VX_OM_COLOR_FORMAT_RG32I,      8 },
      { PIPE_FORMAT_R32G32B32A32_UINT,  VX_OM_COLOR_FORMAT_RGBA32UI,  16 },
      { PIPE_FORMAT_R32G32B32A32_SINT,  VX_OM_COLOR_FORMAT_RGBA32I,   16 },
      { PIPE_FORMAT_R10G10B10A2_UINT,   VX_OM_COLOR_FORMAT_RGB10A2UI,  4 },
      /* Gallium names the packed ones least significant field first, Vulkan
       * (and the VX format) most significant first. */
      { PIPE_FORMAT_R8_SNORM,           VX_OM_COLOR_FORMAT_R8SN,             1 },
      { PIPE_FORMAT_R8G8_SNORM,         VX_OM_COLOR_FORMAT_RG8SN,            2 },
      { PIPE_FORMAT_R8G8B8A8_SNORM,     VX_OM_COLOR_FORMAT_RGBA8SN,          4 },
      { PIPE_FORMAT_B8G8R8A8_SNORM,     VX_OM_COLOR_FORMAT_BGRA8SN,          4 },
      { PIPE_FORMAT_B8G8R8A8_UINT,      VX_OM_COLOR_FORMAT_BGRA8UI,          4 },
      { PIPE_FORMAT_B8G8R8A8_SINT,      VX_OM_COLOR_FORMAT_BGRA8I,           4 },
      { PIPE_FORMAT_B10G10R10A2_UNORM,  VX_OM_COLOR_FORMAT_A2R10G10B10,      4 },
      { PIPE_FORMAT_B10G10R10A2_SNORM,  VX_OM_COLOR_FORMAT_A2R10G10B10SN,    4 },
      { PIPE_FORMAT_B10G10R10A2_UINT,   VX_OM_COLOR_FORMAT_A2R10G10B10UI,    4 },
      { PIPE_FORMAT_R10G10B10A2_SNORM,  VX_OM_COLOR_FORMAT_A2B10G10R10SN,    4 },
      { PIPE_FORMAT_R16_UNORM,          VX_OM_COLOR_FORMAT_R16,              2 },
      { PIPE_FORMAT_R16_SNORM,          VX_OM_COLOR_FORMAT_R16SN,            2 },
      { PIPE_FORMAT_R16G16_UNORM,       VX_OM_COLOR_FORMAT_RG16,             4 },
      { PIPE_FORMAT_R16G16_SNORM,       VX_OM_COLOR_FORMAT_RG16SN,           4 },
      { PIPE_FORMAT_R16G16B16A16_UNORM, VX_OM_COLOR_FORMAT_RGBA16,           8 },
      { PIPE_FORMAT_R16G16B16A16_SNORM, VX_OM_COLOR_FORMAT_RGBA16SN,         8 },
      { PIPE_FORMAT_R32G32B32_FLOAT,    VX_OM_COLOR_FORMAT_RGB32F,          12 },
      { PIPE_FORMAT_R32G32B32_UINT,     VX_OM_COLOR_FORMAT_RGB32UI,         12 },
      { PIPE_FORMAT_R32G32B32_SINT,     VX_OM_COLOR_FORMAT_RGB32I,          12 },
      { PIPE_FORMAT_A4R4G4B4_UNORM,     VX_OM_COLOR_FORMAT_B4G4R4A4_PACK16,  2 },
      { PIPE_FORMAT_R5G6B5_UNORM,       VX_OM_COLOR_FORMAT_B5G6R5_PACK16,    2 },
      { PIPE_FORMAT_A1B5G5R5_UNORM,     VX_OM_COLOR_FORMAT_R5G5B5A1_PACK16,  2 },
      { PIPE_FORMAT_A1R5G5B5_UNORM,     VX_OM_COLOR_FORMAT_B5G5R5A1_PACK16,  2 },
      { PIPE_FORMAT_B4G4R4A4_UNORM,     VX_OM_COLOR_FORMAT_A4R4G4B4_PACK16,  2 },
      { PIPE_FORMAT_R4G4B4A4_UNORM,     VX_OM_COLOR_FORMAT_A4B4G4R4_PACK16,  2 },
      { PIPE_FORMAT_R5G5B5A1_UNORM,     VX_OM_COLOR_FORMAT_A1B5G5R5_PACK16,  2 },
      { PIPE_FORMAT_A8_UNORM,           VX_OM_COLOR_FORMAT_A8,               1 },
      { PIPE_FORMAT_X6R10_UNORM,        VX_OM_COLOR_FORMAT_R10X6,            2 },
      { PIPE_FORMAT_X6R10X6G10_UNORM,   VX_OM_COLOR_FORMAT_R10X6G10X6,       4 },
      { PIPE_FORMAT_X4R12_UNORM,        VX_OM_COLOR_FORMAT_R12X4,            2 },
      { PIPE_FORMAT_X4R12X4G12_UNORM,   VX_OM_COLOR_FORMAT_R12X4G12X4,       4 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(wide); i++) {
      if (wide[i].pf == format) {
         *out_fmt = wide[i].vx; *out_bpp = wide[i].bpp; *out_bgra = false;
         return true;
      }
   }
   return false;
}

/* The colour formats the fixed-function merger stores: it blends in ARGB8888
 * and packs R8, RG8, R5G6B5 and A1R5G5B5 on the write. */
static bool
vp_om_ff_color_format(uint32_t vxfmt)
{
   return vxfmt == VX_OM_COLOR_FORMAT_A8R8G8B8 || vxfmt == VX_OM_COLOR_FORMAT_R8 ||
          vxfmt == VX_OM_COLOR_FORMAT_RG8 || vxfmt == VX_OM_COLOR_FORMAT_R5G6B5 ||
          vxfmt == VX_OM_COLOR_FORMAT_A1R5G5B5;
}

/* Whether attachment i merges on the fixed-function merger: a format it stores,
 * or an integer one of at most 32 bits it stores as bytes, and for the packed
 * ones (R5G6B5, A1R5G5B5, RGB10A2UI) a writemask that writes all of the texel's
 * channels or none (a channel straddles their bytes, so a partial mask merges
 * in software). An sRGB attachment that does not blend merges there too: the
 * shader encodes it at float precision and the merger stores the bytes. A
 * blended one needs its destination decoded to linear before the blend and the
 * result encoded after it: a merger that converts sRGB itself (has_om_srgb)
 * does both at its colour port, otherwise the attachment merges in software. */
static bool
vp_om_srgb_blends(const struct vp_context *vp, unsigned i)
{
   return vp->fb_color_format[i] == VX_OM_COLOR_FORMAT_SRGB8A8 &&
          vp->cur_blend && ((vp->cur_blend->rt_blend_mask >> i) & 1u);
}

static bool
vp_om_ff_routes(const struct vp_context *vp, const struct vp_screen *vps, unsigned i)
{
   const uint32_t f = vp->fb_color_format[i];
   /* A blended sRGB attachment merges in software even on a merger that
    * converts sRGB (has_om_srgb): that one blends in A8R8G8B8, i.e. through
    * 8-bit linear, which Vulkan does not allow -- blending must be no less
    * precise than the attachment, and sRGB8 resolves 1/(255*12.92) near black
    * where 8-bit linear resolves 1/255 (73 of the 256 sRGB codes cannot come
    * out of it). The software merger takes it as VX_OM_COLOR_FORMAT_SRGB8A8F. */
   (void)vps;
   if (f == VX_OM_COLOR_FORMAT_SRGB8A8)
      return !vp_om_srgb_blends(vp, i);
   const bool packed = f == VX_OM_COLOR_FORMAT_R5G6B5 || f == VX_OM_COLOR_FORMAT_A1R5G5B5 ||
                       f == VX_OM_COLOR_FORMAT_RGB10A2UI;
   if (!vp_om_ff_color_format(f) && !vp_om_ff_int_format(f))
      return false;
   if (!packed)
      return true;
   const uint32_t ch = (f == VX_OM_COLOR_FORMAT_R5G6B5) ? 0x7u : 0xfu;
   const uint32_t m = (vp->cur_blend ? vp->cur_blend->rt_colormask[i] : 0xfu) & ch;
   return m == 0 || m == ch;
}

/* Capture colour attachment 0 and the depth/stencil attachment so the
 * Vortex raster path can round-trip them; everything else stays with
 * llvmpipe. */
/* True for a query whose result counts the draws and dispatches inside it. A
 * timestamp is deliberately absent -- it does not depend on the draw, and
 * counting it here would push every instrumented frame off the device without a
 * single test noticing. */
static bool
vp_query_is_counting(unsigned query_type)
{
   switch (query_type) {
   case PIPE_QUERY_OCCLUSION_COUNTER:
   case PIPE_QUERY_OCCLUSION_PREDICATE:
   case PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE:
   case PIPE_QUERY_PIPELINE_STATISTICS:
   case PIPE_QUERY_PIPELINE_STATISTICS_SINGLE:
   case PIPE_QUERY_PRIMITIVES_GENERATED:
   case PIPE_QUERY_PRIMITIVES_EMITTED:
   case PIPE_QUERY_SO_STATISTICS:
      return true;
   default:
      return false;
   }
}

/* A query whose counts the device path produces itself: occlusion in the
 * software merger kernels and the OM's passing-fragment counter, fragment
 * invocations in the fragment wrapper, and the statistics a draw or dispatch
 * defines by its parameters as it is issued. */
static bool
vp_query_device_counted(unsigned query_type)
{
   return query_type == PIPE_QUERY_OCCLUSION_COUNTER ||
          query_type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          query_type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE ||
          query_type == PIPE_QUERY_PIPELINE_STATISTICS ||
          query_type == PIPE_QUERY_PIPELINE_STATISTICS_SINGLE ||
          query_type == PIPE_QUERY_PRIMITIVES_GENERATED ||
          query_type == PIPE_QUERY_SO_STATISTICS;
}

static struct vp_counting_query *
vp_query_find(const struct vp_context *vp, const struct pipe_query *q)
{
   for (unsigned i = 0; i < vp->n_counting_queries; i++) {
      if (vp->counting_queries[i].q == q) {
         return &vp->counting_queries[i];
      }
   }
   return NULL;
}

static bool vp_dev_upload(vx_device_h dev, const void *src, size_t bytes, uint32_t access,
                          vx_buffer_h *out_buf, uint64_t *out_addr);

static bool
vp_query_is_occlusion(unsigned query_type)
{
   return query_type == PIPE_QUERY_OCCLUSION_COUNTER ||
          query_type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          query_type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
}

/* The context's query counters as they stand, after everything queued. Only an
 * occlusion query reads the OM's counters, which count only while one is open. */
static bool
vp_query_counters(struct pipe_context *pipe, struct vp_context *vp, bool occlusion,
                  uint64_t c[GFX_QC_COUNT])
{
   const struct vp_screen *vps = vp_reg_get(pipe->screen);
   if (!vp->dev)
      return false;
   if (!vp->query_block) {
      const uint64_t zero[GFX_QC_COUNT] = { 0 };
      if (!vp_dev_upload(vp->dev, zero, sizeof zero, VX_MEM_READ_WRITE, &vp->query_block,
                         &vp->query_block_dev))
         return false;
   }
   if (!vp_buffer_readback(vp->dev, vp->query_block, c, GFX_QC_COUNT * sizeof(uint64_t)))
      return false;
   for (unsigned k = 0; k < GFX_QC_COUNT; k++)
      c[k] += vp->host_qc[k];
   if (occlusion && vps->has_om) {
      /* Each cluster answers with the sum of its OM cores' counters. */
      uint32_t occ = 0;
      for (uint32_t i = 0; i < vps->hw_num_clusters; i++) {
         uint32_t v = 0;
         if (vx_dcr_read(vp->dev, VX_DCR_OM_OCC_COUNT, i, &v) != 0)
            return false;
         occ += v;
      }
      vp->occ_om_total += (uint32_t)(occ - vp->occ_om_last);
      vp->occ_om_last = occ;
   }
   c[GFX_QC_OCCLUSION] += vp->occ_om_total;
   return true;
}

/* Add a finished query's device counts into llvmpipe's own, once llvmpipe's
 * counts are final, so every result path -- the CPU read, the copy into a
 * buffer, the render condition -- sees the sum. */
static void
vp_query_fold(struct pipe_context *pipe, struct vp_counting_query *cq)
{
   if (!cq || !cq->pending)
      return;
   struct llvmpipe_query *pq = (struct llvmpipe_query *)cq->q;
   if (pq->fence) {
      /* A fence llvmpipe has not issued yet would never signal. */
      if (!lp_fence_issued(pq->fence))
         llvmpipe_flush(pipe, NULL, __func__);
      lp_fence_wait(pq->fence);
   }
   switch (cq->type) {
   case PIPE_QUERY_OCCLUSION_COUNTER:
   case PIPE_QUERY_OCCLUSION_PREDICATE:
   case PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE:
      pq->end[0] += cq->delta[GFX_QC_OCCLUSION];
      break;
   case PIPE_QUERY_PIPELINE_STATISTICS:
   case PIPE_QUERY_PIPELINE_STATISTICS_SINGLE:
      pq->stats.ia_vertices    += cq->delta[GFX_QC_IA_VERTICES];
      pq->stats.ia_primitives  += cq->delta[GFX_QC_IA_PRIMITIVES];
      pq->stats.vs_invocations += cq->delta[GFX_QC_VS_INVOCATIONS];
      pq->stats.c_invocations  += cq->delta[GFX_QC_CLIP_INVOCATIONS];
      pq->stats.c_primitives   += cq->delta[GFX_QC_CLIP_PRIMITIVES];
      pq->stats.cs_invocations += cq->delta[GFX_QC_CS_INVOCATIONS];
      pq->stats.gs_invocations += cq->delta[GFX_QC_GS_INVOCATIONS];
      pq->stats.gs_primitives  += cq->delta[GFX_QC_GS_PRIMITIVES];
      pq->stats.hs_invocations += cq->delta[GFX_QC_TCS_PATCHES];
      pq->stats.ds_invocations += cq->delta[GFX_QC_TES_INVOCATIONS];
      pq->stats.ts_invocations += cq->delta[GFX_QC_TASK_INVOCATIONS];
      pq->stats.ms_invocations += cq->delta[GFX_QC_MESH_INVOCATIONS];
      /* llvmpipe sums fragment invocations from its per-thread counts. */
      pq->end[0] += cq->delta[GFX_QC_FS_INVOCATIONS];
      break;
   /* llvmpipe keeps a stream query's counts in its first slot, whichever
    * stream it watches. */
   case PIPE_QUERY_PRIMITIVES_GENERATED:
      if (cq->index < 4)
         pq->num_primitives_generated[0] += (unsigned)cq->delta[GFX_QC_GENERATED(cq->index)];
      break;
   case PIPE_QUERY_SO_STATISTICS:
      if (cq->index < 4) {
         pq->num_primitives_written[0]   += (unsigned)cq->delta[GFX_QC_WRITTEN(cq->index)];
         pq->num_primitives_generated[0] += (unsigned)cq->delta[GFX_QC_NEEDED(cq->index)];
      }
      break;
   default:
      break;
   }
   cq->pending = false;
}

static struct pipe_query *
vp_create_query(struct pipe_context *pipe, unsigned query_type, unsigned index)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct pipe_query *q = vp->lp_create_query(pipe, query_type, index);
   if (!q || !vp_query_is_counting(query_type)) {
      return q;
   }
   if (vp->n_counting_queries == vp->counting_queries_cap) {
      const unsigned cap = vp->counting_queries_cap ? vp->counting_queries_cap * 2u : 16u;
      struct vp_counting_query *grown =
         realloc(vp->counting_queries, cap * sizeof *grown);
      if (!grown) {
         /* An unrecorded query would let a draw run uncounted: fail its
          * creation instead, which the application sees as out of memory. */
         vp->lp_destroy_query(pipe, q);
         return NULL;
      }
      vp->counting_queries = grown;
      vp->counting_queries_cap = cap;
   }
   struct vp_counting_query *cq = &vp->counting_queries[vp->n_counting_queries++];
   memset(cq, 0, sizeof *cq);
   cq->q = q;
   cq->type = query_type;
   cq->index = index;
   return q;
}

static void
vp_destroy_query(struct pipe_context *pipe, struct pipe_query *q)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_counting_query *cq = vp_query_find(vp, q);
   if (cq) {
      *cq = vp->counting_queries[--vp->n_counting_queries];
   }
   vp->lp_destroy_query(pipe, q);
}

static bool
vp_begin_query(struct pipe_context *pipe, struct pipe_query *q)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_counting_query *cq = vp_query_find(vp, q);
   if (cq) {
      vp->n_open_counting_queries++;
      cq->pending = false;
      if (!vp_query_device_counted(cq->type)) {
         vp->n_open_cpu_queries++;
      } else {
         const bool occlusion = vp_query_is_occlusion(cq->type);
         cq->dev_ok = vp_query_counters(pipe, vp, occlusion, cq->start);
         if (!cq->dev_ok && vp->dev)
            mesa_loge("vortexpipe: query counters unreadable at begin; the query "
                      "reports llvmpipe's counts only");
         if (occlusion)
            vp->n_open_occlusion++;
      }
   }
   return vp->lp_begin_query(pipe, q);
}

static bool
vp_end_query(struct pipe_context *pipe, struct pipe_query *q)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_counting_query *cq = vp_query_find(vp, q);
   /* A timestamp query ends without ever beginning, so only a tracked one is
    * counted down, and never below zero. */
   if (cq && vp->n_open_counting_queries > 0) {
      vp->n_open_counting_queries--;
      if (!vp_query_device_counted(cq->type)) {
         if (vp->n_open_cpu_queries > 0)
            vp->n_open_cpu_queries--;
      } else {
         const bool occlusion = vp_query_is_occlusion(cq->type);
         if (occlusion && vp->n_open_occlusion > 0)
            vp->n_open_occlusion--;
         uint64_t now[GFX_QC_COUNT];
         if (cq->dev_ok) {
            if (vp_query_counters(pipe, vp, occlusion, now)) {
               for (unsigned k = 0; k < GFX_QC_COUNT; k++)
                  cq->delta[k] = now[k] - cq->start[k];
               cq->pending = true;
            } else {
               mesa_loge("vortexpipe: query counters unreadable at end; the query "
                         "reports llvmpipe's counts only");
            }
         }
      }
   }
   return vp->lp_end_query(pipe, q);
}

static bool
vp_get_query_result(struct pipe_context *pipe, struct pipe_query *q, bool wait,
                    union pipe_query_result *result)
{
   struct vp_context *vp = vp_reg_get(pipe);
   struct vp_counting_query *cq = vp_query_find(vp, q);
   if (cq && cq->pending) {
      struct llvmpipe_query *pq = (struct llvmpipe_query *)q;
      if (!wait && pq->fence && !lp_fence_signalled(pq->fence)) {
         /* A fence llvmpipe has not issued yet would never signal. */
         if (!lp_fence_issued(pq->fence))
            llvmpipe_flush(pipe, NULL, __func__);
         return false;
      }
      vp_query_fold(pipe, cq);
   }
   return vp->lp_get_query_result(pipe, q, wait, result);
}

static void
vp_set_active_query_state(struct pipe_context *pipe, bool enable)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->queries_disabled = !enable;
   vp->lp_set_active_query_state(pipe, enable);
}

static void
vp_set_framebuffer_state(struct pipe_context *pipe,
                         const struct pipe_framebuffer_state *fb)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* end of the old render pass: flush its resident colour back + drop the
    * resident buffers (the new framebuffer re-initialises on its first draw). */
   vp_fb_invalidate(pipe, vp);
   vp->fb_color  = (fb && fb->nr_cbufs > 0 && fb->cbufs[0])
                      ? fb->cbufs[0]->texture : NULL;
   vp->fb_depth  = (fb && fb->zsbuf) ? fb->zsbuf->texture : NULL;
   vp->fb_width  = fb ? fb->width  : 0;
   vp->fb_height = fb ? fb->height : 0;
   /* One bit per view of a multiview pass. Kept because the draw needs it and
    * only the framebuffer carries it: nothing about a view mask reaches the
    * shader translator, so the usual refuse-what-we-cannot-translate route
    * cannot see it. */
   vp->fb_viewmask = fb ? fb->viewmask : 0u;
   util_copy_framebuffer_state(&vp->fb_state, fb);
   /* Sample count of the pass, from the first colour attachment -- or from the
    * framebuffer itself, which is the only place a no-attachment pass carries
    * it. Everything downstream is keyed on this: which fragment variant is
    * compiled, how the resident planes are sized, and what the merger is told
    * to store per pixel. Reading 1 for a multisample pass does not degrade to a
    * fallback, it merges one sample per pixel and leaves the application's
    * resolve target holding its clear, so the count has to be the real one. */
   vp->fb_samples = 1;
   if (fb) {
      if (fb->nr_cbufs > 0 && fb->cbufs[0] && fb->cbufs[0]->texture &&
          fb->cbufs[0]->texture->nr_samples > 1) {
         vp->fb_samples = fb->cbufs[0]->texture->nr_samples;
      } else if (fb->samples > 1) {
         vp->fb_samples = fb->samples;
      }
   }
   /* Capture every bound colour attachment (fb_cbufs[0] == fb_color). */
   vp->fb_nr_cbufs = 0;
   for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
      vp->fb_cbufs[i] = NULL;
      vp->fb_cbuf_level[i] = vp->fb_cbuf_layer[i] = 0;
   }
   if (fb) {
      unsigned n = fb->nr_cbufs < GFX_OM_MAX_RT ? fb->nr_cbufs : GFX_OM_MAX_RT;
      for (unsigned i = 0; i < n; i++) {
         const struct pipe_surface *cs = fb->cbufs[i];
         vp->fb_cbufs[i] = cs ? cs->texture : NULL;
         if (cs && cs->texture && cs->texture->target != PIPE_BUFFER) {
            vp->fb_cbuf_level[i] = cs->u.tex.level;
            vp->fb_cbuf_layer[i] = cs->u.tex.first_layer;
         }
      }
      vp->fb_nr_cbufs = n;
   }
   vp->fb_zs_level = (fb && fb->zsbuf) ? fb->zsbuf->u.tex.level : 0;
   vp->fb_zs_layer = (fb && fb->zsbuf) ? fb->zsbuf->u.tex.first_layer : 0;
   /* How the fragment variant is compiled to pack each pixel and how the merger
    * is told to store it. Every render target carries its own merger state and
    * the wrapper packs each one separately, so the format, the texel width and
    * the channel order are all recorded per attachment and may differ across
    * the set. Decided here rather than per draw because a framebuffer is bound
    * far less often than it is drawn to, and a per-draw warning about a whole
    * render pass is unreadable. */
   vp->fb_color_ok        = true;
   vp->fb_color_bgra_mask = 0;
   vp->fb_color_wide_mask = 0;
   vp->fb_color_int_mask  = 0;
   for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
      vp->fb_color_format[i] = VX_OM_COLOR_FORMAT_A8R8G8B8;
      vp->fb_color_bpp[i]    = 4;
   }
   for (unsigned i = 0; fb && i < vp->fb_nr_cbufs; i++) {
      if (!fb->cbufs[i]) {
         continue;
      }
      /* The surface's format, not the resource's: a view may reinterpret the
       * texels, and it is the view the draw renders through. */
      const enum pipe_format cf = fb->cbufs[i]->format;
      uint32_t vxfmt, bpp;
      bool bgra;
      if (!vp_om_color_format(cf, &vxfmt, &bpp, &bgra)) {
         mesa_logw("vortexpipe: colour attachment %u is format %d, which the "
                   "device output merger cannot store; this render pass runs "
                   "on llvmpipe", i, (int)cf);
         vp->fb_color_ok = false;
         break;
      }
      vp->fb_color_format[i] = vxfmt;
      vp->fb_color_bpp[i]    = bpp;
      if (bgra) {
         vp->fb_color_bgra_mask |= (uint8_t)(1u << i);
      }
      if (vp_om_ff_int_format(vxfmt)) {
         vp->fb_color_int_mask |= (uint8_t)(1u << i);
      } else if (vxfmt >= (uint32_t)VX_OM_COLOR_FORMAT_R16F && !vp_om_ff_color_format(vxfmt)) {
         vp->fb_color_wide_mask |= (uint8_t)(1u << i);
      }
   }
   /* A refused framebuffer leaves the pass-through description behind, so a
    * variant keyed on it while the draw is on its way to llvmpipe is at least
    * the one the rest of the suite already compiles. */
   if (!vp->fb_color_ok) {
      for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
         vp->fb_color_format[i] = VX_OM_COLOR_FORMAT_A8R8G8B8;
         vp->fb_color_bpp[i]    = 4;
      }
      vp->fb_color_bgra_mask = 0;
      vp->fb_color_wide_mask = 0;
   }
   vp->lp_set_framebuffer_state(pipe, fb);
}

/* Where the merger finds one attachment: its first layer's sample 0 image, the
 * bytes per row, between sample images and between layers, and for a sparse
 * attachment stored in tiles their shape and its width in blocks. */
struct vp_fb_target {
   uint64_t dev;
   uint32_t pitch;
   uint32_t sample_stride;
   uint32_t layer_stride;
   uint32_t tiles, tiles_w;
};

static void vp_dirty_resource(struct pipe_context *pipe, struct pipe_resource *res);
static void vp_device_wrote(struct pipe_context *pipe, struct pipe_resource *res);

/* The host bytes of sample plane `sample` of one level and layer of a
 * multisample resource, which llvmpipe stores one whole image per sample,
 * `sample_stride` apart. NULL when its storage is not directly addressable. */
static uint8_t *
vp_sample_plane(struct pipe_resource *res, unsigned level, unsigned layer,
                unsigned sample, unsigned *row_stride)
{
   struct llvmpipe_resource *lpr = llvmpipe_resource(res);
   if (!llvmpipe_resource_is_texture(res) || !lpr->tex_data || !lpr->sample_stride)
      return NULL;
   *row_stride = lpr->row_stride[level];
   return (uint8_t *)lpr->tex_data + lpr->mip_offsets[level]
        + (size_t)layer * lpr->img_stride[level] + (size_t)sample * lpr->sample_stride;
}

/* Copy `layers` consecutive layers of one level of an attachment, from `layer`,
 * between its resource and `host`, texel for texel: one w x h image per sample
 * and layer, `pitch` bytes per row and `pitch * h` bytes per image, sample k's
 * layers together after sample k-1's -- as the merger addresses a plane. A
 * single-sample resource read for S > 1 samples fills every sample's images with
 * it. */
static bool
vp_plane_rw(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
            unsigned layer, unsigned layers, unsigned w, unsigned h, unsigned bpp,
            unsigned pitch, unsigned S, uint8_t *host, bool write)
{
   if (!res)
      return false;
   const size_t image = (size_t)pitch * h;
   const size_t sample_bytes = image * layers;
   if (S <= 1 || res->nr_samples <= 1) {
      if (S > 1 && write)
         return false;
      for (unsigned L = 0; L < layers; L++) {
         struct pipe_transfer *xfer = NULL;
         uint8_t *map = pipe_texture_map(pipe, res, level, layer + L,
                                         write ? PIPE_MAP_WRITE : PIPE_MAP_READ,
                                         0, 0, w, h, &xfer);
         if (!map)
            return false;
         for (unsigned y = 0; y < h; y++) {
            uint8_t *m = map + (size_t)y * xfer->stride;
            uint8_t *t = host + L * image + (size_t)y * pitch;
            if (write)
               memcpy(m, t, (size_t)w * bpp);
            else
               memcpy(t, m, (size_t)w * bpp);
         }
         pipe_texture_unmap(pipe, xfer);
      }
      for (unsigned k = 1; k < S; k++)
         memcpy(host + k * sample_bytes, host, sample_bytes);
      if (S > 1)
         VP_XFER_ADD(conv_bytes, (uint64_t)(S - 1) * sample_bytes);
      return true;
   }
   llvmpipe_flush_resource(pipe, res, level, !write, true, false, "vortexpipe attachment");
   for (unsigned k = 0; k < S; k++) {
      for (unsigned L = 0; L < layers; L++) {
         unsigned stride = 0;
         uint8_t *plane = vp_sample_plane(res, level, layer + L, k, &stride);
         if (!plane)
            return false;
         for (unsigned y = 0; y < h; y++) {
            uint8_t *m = plane + (size_t)y * stride;
            uint8_t *t = host + k * sample_bytes + L * image + (size_t)y * pitch;
            if (write)
               memcpy(m, t, (size_t)w * bpp);
            else
               memcpy(t, m, (size_t)w * bpp);
         }
      }
   }
   if (write)
      vp_dirty_resource(pipe, res);
   return true;
}

/* The merger's depth/stencil mode for an attachment: every format it stores is
 * kept as the API defines it. */
static uint32_t
vp_om_depth_format(const struct pipe_resource *zres)
{
   switch (zres ? zres->format : PIPE_FORMAT_NONE) {
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: return VX_OM_DEPTH_FORMAT_D32FS8;
   case PIPE_FORMAT_Z32_FLOAT:            return VX_OM_DEPTH_FORMAT_D32F;
   case PIPE_FORMAT_Z16_UNORM:            return VX_OM_DEPTH_FORMAT_D16;
   case PIPE_FORMAT_S8_UINT:              return VX_OM_DEPTH_FORMAT_S8;
   default:                               return VX_OM_DEPTH_FORMAT_D24S8;
   }
}

/* The row stride of a resident plane holding `layers` layers. The merger
 * addresses depth and stencil a word at a time, so rows start on one. With more
 * than one layer, a multiview pass moves the fixed-function merger's base --
 * taken in 64-byte units -- to a view's layer, whole rows into the plane, so
 * every row, and with it every layer and sample image, starts on a 64-byte
 * boundary. Planes are keyed on their layer count (vp_fb_ensure), so every
 * user of a plane computes the same stride. */
static uint32_t
vp_plane_pitch(uint32_t w, uint32_t bpp, uint32_t layers)
{
   return align(w * bpp, layers > 1u ? 64u : 4u);
}

/* The tile shape of level `level` of a sparse attachment the merger has to
 * address through its tiles; 0 for an attachment whose rows are linear and
 * that the fixed-function merger can reach, which a reservation mapped by the
 * MMU it cannot. */
static uint32_t
vp_fb_tiles(const struct pipe_resource *res, unsigned level)
{
   if (!res || !(res->flags & PIPE_RESOURCE_FLAG_SPARSE))
      return 0;
   const uint32_t shape = vp_sparse_tile_shape(res->format, res->target, res->nr_samples);
   if (shape == VP_SPARSE_UNADDRESSABLE)
      return shape;
   if (vp_screen_sparse_vm(res->screen))
      return shape;
   const struct llvmpipe_resource *lpr = llvmpipe_resource_const(res);
   return vp_sparse_level_linear(shape,
                                 util_format_get_nblocksx(res->format, u_minify(res->width0, level)),
                                 util_format_get_nblocksy(res->format, u_minify(res->height0, level)),
                                 lpr->row_stride[level]) ? 0 : shape;
}

/* Whether a bound attachment is a sparse one stored in tiles. */
static bool
vp_fb_tiled(const struct vp_context *vp)
{
   for (unsigned k = 0; k < (unsigned)vp->fb_nr_cbufs && k < GFX_OM_MAX_RT; k++) {
      if (vp->fb_cbufs[k] && vp_fb_tiles(vp->fb_cbufs[k], vp->fb_cbuf_level[k]))
         return true;
   }
   return vp->fb_depth && vp_fb_tiles(vp->fb_depth, vp->fb_zs_level);
}

/* The attachment itself as the merger's target, when its storage is an
 * allocation or sparse reservation imported into the device address space and
 * the merger can address it: 64-byte aligned images, layer after layer -- a
 * multiview pass moves the base a layer at a time -- with word-aligned rows. A
 * sparse attachment's layers are whole tiles; one stored in tiles is addressed
 * through them, which a 3D one's slices are not. */
static bool
vp_fb_inplace(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
              unsigned layer, struct vp_fb_target *t)
{
   const uint8_t *base = NULL;
   uint32_t size = 0;
   if (!res || !llvmpipe_resource_is_texture(res) || !vp_screen_imports(pipe->screen) ||
       !vp_resource_host_range(res, &base, &size) ||
       (!vp_screen_range_mapped(pipe->screen, base, size) &&
        !vp_screen_range_sparse(pipe->screen, base, size)))
      return false;
   t->tiles = vp_fb_tiles(res, level);
   t->tiles_w = util_format_get_nblocksx(res->format, u_minify(res->width0, level));
   if (t->tiles == VP_SPARSE_UNADDRESSABLE || GFX_SPARSE_LD(t->tiles))
      return false;
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   const uint64_t dev = vp_screen_resident_addr(pipe->screen, base, size, &buf, &off);
   if (!dev || !vp_screen_resident_shared(pipe->screen, base, size))
      return false;
   const struct llvmpipe_resource *lpr = llvmpipe_resource_const(res);
   t->dev = dev + lpr->mip_offsets[level] + (uint64_t)layer * lpr->img_stride[level];
   t->pitch = lpr->row_stride[level];
   t->sample_stride = res->nr_samples > 1 ? (uint32_t)lpr->sample_stride : 0u;
   t->layer_stride = lpr->img_stride[level];
   return (t->dev % 64u) == 0 && (t->layer_stride % 64u) == 0 && (t->pitch % 4u) == 0;
}

/* ---- framebuffer + texture residency ------------------------------ *
 * An attachment in device memory is rendered in place. Otherwise the merger
 * renders into a device plane holding the attachment's texels: loaded once per
 * pass, kept across its draws, and copied back to the resource at present /
 * framebuffer change / llvmpipe fallback. Textures upload once and stay
 * resident, keyed by the bound resource. */

/* Allocate a device buffer that kernels `access` (VX_MEM_READ, VX_MEM_READ_WRITE)
 * and (optionally) upload `bytes` from host `src`. */
static bool
vp_dev_upload(vx_device_h dev, const void *src, size_t bytes, uint32_t access,
              vx_buffer_h *out_buf, uint64_t *out_addr)
{
   vx_buffer_h b = NULL;
   if (vx_buffer_create(dev, bytes ? bytes : 1, access, &b) != VX_SUCCESS)
      return false;
   if (vx_buffer_address(b, out_addr) != VX_SUCCESS) {
      vx_buffer_release(b);
      return false;
   }
   bool ok = true;
   if (src && bytes) {
      vx_queue_h q = NULL;
      vx_queue_info_t qi = { sizeof(qi), NULL, VX_QUEUE_PRIORITY_NORMAL, 0 };
      if (vx_queue_create(dev, &qi, &q) != VX_SUCCESS) {
         vx_buffer_release(b);
         return false;
      }
      ok = vx_enqueue_write(q, b, 0, src, bytes, 0, NULL, NULL) == VX_SUCCESS
        && vp_queue_finish(q) == VX_SUCCESS;
      VP_XFER_ADD(up_bytes, bytes);
      vx_queue_release(q);
   }
   if (!ok) { vx_buffer_release(b); return false; }
   *out_buf = b;
   return true;
}

/* Copy the planes the pass rendered back to their attachments, so the host, a
 * present or an llvmpipe read observes the result. */
static void
vp_fb_sync_out(struct pipe_context *pipe, struct vp_context *vp)
{
   const uint32_t S = vp->rfb_s > 1 ? vp->rfb_s : 1u;
   const uint32_t NL = vp->rfb_layers ? vp->rfb_layers : 1u;
   if ((vp->rfb_zdirty || vp->rfb_sdirty) && vp->rzb && vp->rfb_zres) {
      const uint32_t zbpp = util_format_get_blocksize(vp->rfb_zres->format);
      const uint32_t zpitch = vp_plane_pitch(vp->rfb_w, zbpp, NL);
      const uint32_t zbytes = zpitch * vp->rfb_h * S * NL;
      uint8_t *z = malloc(zbytes);
      VP_XFER_ADD(plane_syncs, 1);
      if (!z || !vp_buffer_readback(vp->dev, vp->rzb, z, zbytes) ||
          !vp_plane_rw(pipe, vp->rfb_zres, vp->rfb_zlevel, vp->rfb_zlayer, NL, vp->rfb_w,
                       vp->rfb_h, zbpp, zpitch, S, z, true)) {
         mesa_loge("vortexpipe: depth/stencil could not be written back; the "
                   "attachment keeps its clear");
      }
      free(z);
   }
   vp->rfb_zdirty = vp->rfb_sdirty = false;
   /* Attachment 0 may be unbound while others are bound: its plane is then
    * device-only, and only the extra attachments go back. */
   if (!vp->rfb_dirty || !vp->rcb)
      return;
   /* A multisample pass writes every sample back, so the multisample resource
    * holds what was rendered whether or not a resolve also read it. */
   const uint32_t cpitch = vp_plane_pitch(vp->rfb_w, vp->rfb_bpp, NL);
   const uint32_t bytes = cpitch * vp->rfb_h * S * NL;
   /* One staging buffer serves every attachment, so it has to be as wide as the
    * widest of them. The widths come from rmrt_bpp, not from the framebuffer
    * state: this flush runs while the *next* framebuffer is being bound, and
    * fb_color_bpp already describes that one. */
   uint32_t stage = bytes;
   for (unsigned k = 1; k < vp->rmrt_nr; k++) {
      const uint32_t kb = vp_plane_pitch(vp->rfb_w, vp->rmrt_bpp[k], NL) * vp->rfb_h * S * NL;
      if (kb > stage) {
         stage = kb;
      }
   }
   uint8_t *host = malloc(stage);
   VP_XFER_ADD(plane_syncs, vp->rfb_res ? 1 : 0);
   if (host && (!vp->rfb_res ||
                vp_buffer_readback(vp->dev, vp->rcb, host, bytes))) {
      if (vp->rfb_res &&
          !vp_plane_rw(pipe, vp->rfb_res, vp->rfb_level, vp->rfb_layer, NL, vp->rfb_w,
                       vp->rfb_h, vp->rfb_bpp, cpitch, S, host, true))
         mesa_loge("vortexpipe: colour attachment 0 could not be written back; it "
                   "keeps what it held");
      /* Write each extra colour attachment (1..) back to its resource. */
      for (unsigned k = 1; k < vp->rmrt_nr; k++) {
         if (!vp->rcb_extra[k] || !vp->rmrt_res[k] || !vp->rmrt_bpp[k]) {
            continue;
         }
         const uint32_t kpitch = vp_plane_pitch(vp->rfb_w, vp->rmrt_bpp[k], NL);
         const uint32_t kb = kpitch * vp->rfb_h * S * NL;
         VP_XFER_ADD(plane_syncs, 1);
         if (!vp_buffer_readback(vp->dev, vp->rcb_extra[k], host, kb) ||
             !vp_plane_rw(pipe, vp->rmrt_res[k], vp->rmrt_level[k], vp->rmrt_layer[k], NL,
                          vp->rfb_w, vp->rfb_h, vp->rmrt_bpp[k], kpitch,
                          S, host, true))
            mesa_loge("vortexpipe: colour attachment %u could not be written back; it "
                      "keeps what it held", k);
      }
   }
   free(host);
   vp->rfb_dirty = false;
}

/* Flush + drop the resident colour/depth buffers (framebuffer change, fallback,
 * teardown): the colour resource becomes authoritative again. */
static void
vp_fb_invalidate(struct pipe_context *pipe, struct vp_context *vp)
{
   vp_fb_sync_out(pipe, vp);
   if (vp->rcb) { vx_buffer_release(vp->rcb); vp->rcb = NULL; }
   if (vp->rzb) { vx_buffer_release(vp->rzb); vp->rzb = NULL; }
   /* Drop the extra colour attachments. */
   for (unsigned k = 0; k < GFX_OM_MAX_RT; k++) {
      if (vp->rcb_extra[k]) { vx_buffer_release(vp->rcb_extra[k]); vp->rcb_extra[k] = NULL; }
      vp->rmrt_res[k] = NULL;
      vp->rmrt_bpp[k] = 0;
   }
   vp->rmrt_nr = 0;
   vp->rfb_res = NULL;
   vp->rfb_zres = NULL;
   vp->rfb_w = vp->rfb_h = 0;
   vp->rfb_s = 0;
   vp->rfb_bpp = 0;
}

/* Whether colour attachment k is bound to a resource. */
static bool
vp_mrt_bound(const struct vp_context *vp, unsigned k)
{
   return k < (unsigned)vp->fb_nr_cbufs && vp->fb_cbufs[k];
}

/* The colour outputs a draw merges: the shader's, up to the last attachment the
 * framebuffer binds. Vulkan discards an output with no attachment behind it, so
 * the variant built for this count (vp_fs_variant_key::color_limit) stores the
 * rest to scratch and exports nothing for them, and a draw whose shader declares
 * more outputs than the pass binds stays a single-attachment draw -- on the
 * fixed-function merger even while it writes depth or stencil. At least 1, so a
 * pass without colour attachments keeps the single-attachment layout. */
static unsigned
vp_fs_draw_colors(const struct vp_context *vp, const struct vp_cso *fs)
{
   unsigned bound = 0;
   for (unsigned k = 0; k < (unsigned)vp->fb_nr_cbufs && k < GFX_OM_MAX_RT; k++) {
      if (vp_mrt_bound(vp, k))
         bound = k + 1;
   }
   unsigned n = fs ? MIN2(fs->fs_num_color, bound) : 1u;
   return n ? n : 1u;
}

/* Every bound attachment of the view as the merger's target in place, or false
 * when one of them is not in device memory. */
static bool
vp_fb_inplace_all(struct pipe_context *pipe, struct vp_context *vp,
                  struct vp_fb_target color[GFX_OM_MAX_RT], struct vp_fb_target *depth)
{
   memset(color, 0, GFX_OM_MAX_RT * sizeof *color);
   memset(depth, 0, sizeof *depth);
   for (unsigned k = 0; k < GFX_OM_MAX_RT; k++) {
      if (vp_mrt_bound(vp, k) &&
          !vp_fb_inplace(pipe, vp->fb_cbufs[k], vp->fb_cbuf_level[k],
                         vp->fb_cbuf_layer[k], &color[k]))
         return false;
   }
   return !vp->fb_depth ||
          vp_fb_inplace(pipe, vp->fb_depth, vp->fb_zs_level, vp->fb_zs_layer, depth);
}

/* The merger's targets for `layers` layers of the bound framebuffer at (w,h),
 * from each attachment's first: the attachments in place when all of them are in
 * device memory, otherwise the pass' resident planes, (re)loaded from the
 * attachments once per pass. A plane holds every layer, sample k's after sample
 * k-1's. `color` receives one target per attachment slot, unbound slots left
 * zero. Returns false on a device failure. */
static bool
vp_fb_ensure(struct pipe_context *pipe, struct vp_context *vp,
             uint32_t w, uint32_t h, uint32_t layers, unsigned num_color,
             struct vp_fb_target color[GFX_OM_MAX_RT], struct vp_fb_target *depth)
{
   if (vp_fb_inplace_all(pipe, vp, color, depth)) {
      vp_fb_invalidate(pipe, vp);
      return true;
   }
   memset(color, 0, GFX_OM_MAX_RT * sizeof *color);
   memset(depth, 0, sizeof *depth);

   /* The sample count, the texel width and the layer count are part of the
    * key: the planes are sized from them, so a pass that changes one must not
    * reuse planes sized for another. The level and first layer say which
    * images they mirror. */
   const uint32_t S = vp->fb_samples ? vp->fb_samples : 1u;
   const uint32_t NL = layers ? layers : 1u;
   const unsigned layer  = vp->fb_cbuf_layer[0];
   const unsigned zlayer = vp->fb_zs_layer;
   const uint32_t cbpp = vp->fb_color_bpp[0] ? vp->fb_color_bpp[0] : 4u;
   const uint32_t zbpp = vp->fb_depth ? util_format_get_blocksize(vp->fb_depth->format) : 0u;
   const uint32_t zpitch = vp_plane_pitch(w, zbpp, NL);
   if (!(vp->rcb && vp->rfb_res == vp->fb_color && vp->rfb_zres == vp->fb_depth &&
         vp->rfb_w == w && vp->rfb_h == h && vp->rfb_s == vp->fb_samples &&
         vp->rfb_layers == NL &&
         vp->rfb_level == vp->fb_cbuf_level[0] && vp->rfb_layer == layer &&
         vp->rfb_zlevel == vp->fb_zs_level && vp->rfb_zlayer == zlayer &&
         vp->rfb_bpp == cbpp)) {
      vp_fb_invalidate(pipe, vp);

      /* colour init: the attachment's current contents, every sample of it (the
       * render pass's loadOp already ran on the resource). A pass without
       * attachment 0 gets a device-only plane its writes are discarded into. */
      const uint32_t cdev_bytes = vp_plane_pitch(w, cbpp, NL) * h * S * NL;
      uint8_t *cinit = malloc(cdev_bytes);
      bool cok = cinit != NULL;
      if (cok && vp->fb_color)
         cok = vp_plane_rw(pipe, vp->fb_color, vp->fb_cbuf_level[0], layer, NL, w, h, cbpp,
                           vp_plane_pitch(w, cbpp, NL), S, cinit, false);
      else if (cok)
         memset(cinit, 0, cdev_bytes);
      uint64_t addr = 0;
      if (cok)
         cok = vp_dev_upload(vp->dev, cinit, cdev_bytes, VX_MEM_READ_WRITE, &vp->rcb, &addr);
      VP_XFER_ADD(plane_syncs, 1);
      free(cinit);
      if (!cok)
         return false;

      /* depth/stencil init: the attachment's texels, so the pass' clear values
       * reach the device. A pass without one tests nothing. */
      if (vp->fb_depth) {
         const uint32_t zdev_bytes = zpitch * h * S * NL;
         uint8_t *zinit = malloc(zdev_bytes);
         bool zok = zinit && vp_plane_rw(pipe, vp->fb_depth, vp->fb_zs_level, zlayer, NL, w, h,
                                         zbpp, zpitch, S, zinit, false) &&
                    vp_dev_upload(vp->dev, zinit, zdev_bytes, VX_MEM_READ_WRITE, &vp->rzb,
                                  &addr);
         VP_XFER_ADD(plane_syncs, 1);
         free(zinit);
         if (!zok) {
            vx_buffer_release(vp->rcb);
            vp->rcb = NULL;
            return false;
         }
      }

      vp->rfb_res = vp->fb_color;
      vp->rfb_w = w; vp->rfb_h = h; vp->rfb_s = vp->fb_samples;
      vp->rfb_layers = NL;
      vp->rfb_level = vp->fb_cbuf_level[0];
      vp->rfb_layer = layer;
      vp->rfb_zlevel = vp->fb_zs_level;
      vp->rfb_zlayer = zlayer;
      vp->rfb_bpp = cbpp;
      vp->rfb_dirty = false;
      vp->rfb_zres = vp->fb_depth;
      vp->rfb_zdirty = vp->rfb_sdirty = false;
   }

   if (vx_buffer_address(vp->rcb, &color[0].dev) != VX_SUCCESS)
      return false;
   color[0].pitch = vp_plane_pitch(w, cbpp, NL);
   color[0].layer_stride = color[0].pitch * h;
   color[0].sample_stride = S > 1 ? color[0].layer_stride * NL : 0u;
   if (vp->rzb) {
      if (vx_buffer_address(vp->rzb, &depth->dev) != VX_SUCCESS)
         return false;
      depth->pitch = zpitch;
      depth->layer_stride = zpitch * h;
      depth->sample_stride = S > 1 ? depth->layer_stride * NL : 0u;
   }
   if (num_color <= 1)
      return true;

   /* Attachments 1..: a plane each, kept while it is still the same resource
    * at the same texel width. An unbound attachment has none; its outputs are
    * discarded. */
   if (num_color > GFX_OM_MAX_RT)
      num_color = GFX_OM_MAX_RT;
   bool have = (vp->rmrt_nr == num_color);
   for (unsigned k = 1; k < num_color && have; k++) {
      const uint32_t bpp = vp->fb_color_bpp[k] ? vp->fb_color_bpp[k] : 4u;
      if (!vp_mrt_bound(vp, k)) {
         have = !vp->rcb_extra[k];
         continue;
      }
      if (!vp->rcb_extra[k] || vp->rmrt_res[k] != vp->fb_cbufs[k] ||
          vp->rmrt_bpp[k] != bpp || vp->rmrt_level[k] != vp->fb_cbuf_level[k] ||
          vp->rmrt_layer[k] != vp->fb_cbuf_layer[k]) {
         have = false;
      }
   }
   if (!have) {
      for (unsigned k = 1; k < GFX_OM_MAX_RT; k++) {
         if (vp->rcb_extra[k]) { vx_buffer_release(vp->rcb_extra[k]); vp->rcb_extra[k] = NULL; }
         vp->rmrt_res[k] = NULL;
         vp->rmrt_bpp[k] = 0;
      }
      for (unsigned k = 1; k < num_color; k++) {
         if (!vp_mrt_bound(vp, k))
            continue;
         const uint32_t bpp = vp->fb_color_bpp[k] ? vp->fb_color_bpp[k] : 4u;
         const uint32_t bytes = vp_plane_pitch(w, bpp, NL) * h * S * NL;
         uint64_t dev = 0;
         uint8_t *cinit = malloc(bytes);
         const unsigned level = vp->fb_cbuf_level[k];
         const unsigned klayer = vp->fb_cbuf_layer[k];
         bool ok = cinit && vp_plane_rw(pipe, vp->fb_cbufs[k], level, klayer, NL, w, h, bpp,
                                        vp_plane_pitch(w, bpp, NL), S, cinit, false);
         if (ok)
            ok = vp_dev_upload(vp->dev, cinit, bytes, VX_MEM_READ_WRITE, &vp->rcb_extra[k], &dev);
         VP_XFER_ADD(plane_syncs, 1);
         free(cinit);
         if (!ok) { vp->rmrt_nr = 0; return false; }
         vp->rmrt_res[k] = vp->fb_cbufs[k];
         vp->rmrt_bpp[k] = bpp;
         vp->rmrt_level[k] = level;
         vp->rmrt_layer[k] = klayer;
      }
      vp->rmrt_nr = num_color;
   }
   for (unsigned k = 1; k < num_color; k++) {
      if (!vp->rcb_extra[k])
         continue;
      const uint32_t bpp = vp->rmrt_bpp[k];
      if (vx_buffer_address(vp->rcb_extra[k], &color[k].dev) != VX_SUCCESS)
         return false;
      color[k].pitch = vp_plane_pitch(w, bpp, NL);
      color[k].layer_stride = color[k].pitch * h;
      color[k].sample_stride = S > 1 ? color[k].layer_stride * NL : 0u;
   }
   return true;
}

/* The rows one layer of the bound framebuffer spans on the fixed-function
 * merger, which sees a layered draw's layers stacked as one tall target: every
 * attachment's layer stride over its pitch, when that is a whole number and the
 * same for all of them, else 0 -- and `h` for the resident planes, which hold
 * each layer's h rows back to back. */
static uint32_t
vp_fb_layer_rows(struct pipe_context *pipe, struct vp_context *vp, uint32_t h)
{
   struct vp_fb_target c[GFX_OM_MAX_RT], z;
   if (!vp_fb_inplace_all(pipe, vp, c, &z))
      return h;
   uint32_t rows = 0;
   for (unsigned k = 0; k <= GFX_OM_MAX_RT; k++) {
      const struct vp_fb_target *t = k < GFX_OM_MAX_RT ? &c[k] : &z;
      if (!t->dev)
         continue;
      if (!t->pitch || t->layer_stride % t->pitch)
         return 0;
      const uint32_t r = t->layer_stride / t->pitch;
      if (rows && r != rows)
         return 0;
      rows = r;
   }
   return rows ? rows : h;
}

/* Point the merger state at the targets vp_fb_ensure returned. */
static void
vp_om_bind_targets(struct vp_om_params *om, const struct vp_fb_target color[GFX_OM_MAX_RT],
                   const struct vp_fb_target *depth)
{
   om->color_pitch         = color[0].pitch;
   om->color_sample_stride = color[0].sample_stride;
   om->color_layer_stride  = color[0].layer_stride;
   om->depth_pitch         = depth->pitch;
   om->depth_sample_stride = depth->sample_stride;
   om->depth_layer_stride  = depth->layer_stride;
   om->color_tiles         = color[0].tiles;
   om->color_tiles_w       = color[0].tiles_w;
   om->depth_tiles         = depth->tiles;
   om->depth_tiles_w       = depth->tiles_w;
}

/* The same for every attachment of a software-merged set. An unbound attachment
 * takes attachment 0's target as a placeholder; its writes are masked off. */
static void
vp_mrt_bind_targets(struct vp_mrt_params *mrt, const struct vp_fb_target color[GFX_OM_MAX_RT])
{
   for (unsigned k = 0; k < mrt->num_color && k < GFX_OM_MAX_RT; k++) {
      const struct vp_fb_target *t = color[k].dev ? &color[k] : &color[0];
      mrt->color_dev[k]     = t->dev;
      mrt->pitch[k]         = t->pitch;
      mrt->sample_stride[k] = t->sample_stride;
      mrt->layer_stride[k]  = t->layer_stride;
      mrt->tiles[k]         = t->tiles;
      mrt->tiles_w[k]       = t->tiles_w;
   }
}

/* A logic op applies to integer and unorm attachments only; Vulkan passes the
 * colour of a float or sRGB one through unmodified, with blending disabled. */
static bool
vp_om_logic_op_applies(uint32_t color_format, uint32_t blend_mode)
{
   if ((blend_mode & 0xffffu) != VX_OM_BLEND_MODE_LOGICOP)
      return true;
   return color_format != VX_OM_COLOR_FORMAT_SRGB8A8 &&
          color_format != VX_OM_COLOR_FORMAT_SRGB8A8F &&
          color_format != VX_OM_COLOR_FORMAT_SBGR8A8F &&
          (color_format < VX_OM_COLOR_FORMAT_R16F ||
           color_format > VX_OM_COLOR_FORMAT_R11G11B10F);
}

static void
vp_om_blend_passthrough(uint32_t *blend_mode, uint32_t *blend_func)
{
   *blend_mode = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
   *blend_func = (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16) |
                 (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
}

/* Map a sampled resource's pipe_format to the VX TEX format the SW sampler
 * decodes, plus its bytes-per-texel. Depth resources (sampler2DShadow) upload
 * their real depth values; everything else is read back as A8R8G8B8 (4 B).
 * *bpp is the source per-texel size to copy from the mapped level.
 *
 * Float formats carry their own VX format so their texels upload verbatim: their
 * value range is not [0,1] (a half channel spans +/-1e3), so decoding them to
 * 8-bit unorm would clamp every texel to 0.0 or 1.0 and destroy the range. Only
 * the formats whose byte layout matches the sampler's decode are listed; any
 * other float format (3-channel) keeps the A8R8G8B8 decode. */
static uint32_t
vp_vx_tex_format(enum pipe_format pf, uint32_t *bpp)
{
   switch (pf) {
   case PIPE_FORMAT_Z32_FLOAT:   /* tightly-packed float depth */
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_D32F;
   case PIPE_FORMAT_Z16_UNORM:   /* 16-bit unorm depth */
      if (bpp) *bpp = 2;
      return VX_TEX_FORMAT_D16;
   case PIPE_FORMAT_R16_FLOAT:
      if (bpp) *bpp = 2;
      return VX_TEX_FORMAT_R16F;
   case PIPE_FORMAT_R16G16_FLOAT:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_RG16F;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      if (bpp) *bpp = 8;
      return VX_TEX_FORMAT_RGBA16F;
   case PIPE_FORMAT_R32_FLOAT:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_R32F;
   case PIPE_FORMAT_R32G32_FLOAT:
      if (bpp) *bpp = 8;
      return VX_TEX_FORMAT_RG32F;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      if (bpp) *bpp = 16;
      return VX_TEX_FORMAT_RGBA32F;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_R11G11B10F;
   case PIPE_FORMAT_R9G9B9E5_FLOAT:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_RGB9E5;
   /* sRGB keeps its codes: the SW sampler linearises them in float ahead of
    * filtering. The texels upload in the A8R8G8B8 byte order (vp_decode_slice). */
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_SRGB8A8;
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_SRGB8;
   /* Combined depth/stencil: the depth aspect converts to D32F on upload
    * (vp_decode_slice). A 24-bit unorm is exact in an f32 significand, so the
    * compare keeps full precision, and the SW sampler already decodes D32F.
    * Sampling these is not optional -- lavapipe derives a format's sampled bit
    * from its depth-stencil bit, so advertising the driver's primary depth
    * format advertises sampling it too. */
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      if (bpp) *bpp = 4;
      return VX_TEX_FORMAT_D32F;
   default:
      break;
   }
   /* Integer and wider-than-8-bit normalized formats upload verbatim and are
    * decoded field by field by the SW sampler: integers keep their value and the
    * normalized formats reach float before filtering. */
   static const struct { enum pipe_format pf; uint32_t vx; uint32_t bpp; } field[] = {
      { PIPE_FORMAT_R8_UINT,            VX_TEX_FORMAT_R8UI,       1 },
      { PIPE_FORMAT_S8_UINT,            VX_TEX_FORMAT_R8UI,       1 },
      { PIPE_FORMAT_R8_SINT,            VX_TEX_FORMAT_R8I,        1 },
      { PIPE_FORMAT_R8G8_UINT,          VX_TEX_FORMAT_RG8UI,      2 },
      { PIPE_FORMAT_R8G8_SINT,          VX_TEX_FORMAT_RG8I,       2 },
      { PIPE_FORMAT_R8G8B8A8_UINT,      VX_TEX_FORMAT_RGBA8UI,    4 },
      { PIPE_FORMAT_R8G8B8A8_SINT,      VX_TEX_FORMAT_RGBA8I,     4 },
      { PIPE_FORMAT_R16_UINT,           VX_TEX_FORMAT_R16UI,      2 },
      { PIPE_FORMAT_R16_SINT,           VX_TEX_FORMAT_R16I,       2 },
      { PIPE_FORMAT_R16G16_UINT,        VX_TEX_FORMAT_RG16UI,     4 },
      { PIPE_FORMAT_R16G16_SINT,        VX_TEX_FORMAT_RG16I,      4 },
      { PIPE_FORMAT_R16G16B16A16_UINT,  VX_TEX_FORMAT_RGBA16UI,   8 },
      { PIPE_FORMAT_R16G16B16A16_SINT,  VX_TEX_FORMAT_RGBA16I,    8 },
      { PIPE_FORMAT_R32_UINT,           VX_TEX_FORMAT_R32UI,      4 },
      { PIPE_FORMAT_R32_SINT,           VX_TEX_FORMAT_R32I,       4 },
      { PIPE_FORMAT_R32G32_UINT,        VX_TEX_FORMAT_RG32UI,     8 },
      { PIPE_FORMAT_R32G32_SINT,        VX_TEX_FORMAT_RG32I,      8 },
      { PIPE_FORMAT_R32G32B32A32_UINT,  VX_TEX_FORMAT_RGBA32UI,  16 },
      { PIPE_FORMAT_R32G32B32A32_SINT,  VX_TEX_FORMAT_RGBA32I,   16 },
      { PIPE_FORMAT_R10G10B10A2_UINT,   VX_TEX_FORMAT_RGB10A2UI,  4 },
      { PIPE_FORMAT_R8_SNORM,           VX_TEX_FORMAT_R8SN,       1 },
      { PIPE_FORMAT_R8G8_SNORM,         VX_TEX_FORMAT_RG8SN,      2 },
      { PIPE_FORMAT_R8G8B8A8_SNORM,     VX_TEX_FORMAT_RGBA8SN,    4 },
      { PIPE_FORMAT_R10G10B10A2_UNORM,  VX_TEX_FORMAT_RGB10A2,    4 },
      { PIPE_FORMAT_R16_UNORM,          VX_TEX_FORMAT_R16,        2 },
      { PIPE_FORMAT_R16G16_UNORM,       VX_TEX_FORMAT_RG16,       4 },
      { PIPE_FORMAT_R16G16B16A16_UNORM, VX_TEX_FORMAT_RGBA16,     8 },
      { PIPE_FORMAT_R16_SNORM,          VX_TEX_FORMAT_R16SN,      2 },
      { PIPE_FORMAT_R16G16_SNORM,       VX_TEX_FORMAT_RG16SN,     4 },
      { PIPE_FORMAT_R16G16B16A16_SNORM, VX_TEX_FORMAT_RGBA16SN,   8 },
      /* Gallium names these least significant field first, Vulkan (and the
       * VX format) most significant first. */
      { PIPE_FORMAT_R5G6B5_UNORM,       VX_TEX_FORMAT_B5G6R5_PACK16,   2 },
      { PIPE_FORMAT_A1B5G5R5_UNORM,     VX_TEX_FORMAT_R5G5B5A1_PACK16, 2 },
      { PIPE_FORMAT_A1R5G5B5_UNORM,     VX_TEX_FORMAT_B5G5R5A1_PACK16, 2 },
      { PIPE_FORMAT_R5G5B5A1_UNORM,     VX_TEX_FORMAT_A1B5G5R5_PACK16, 2 },
      { PIPE_FORMAT_B4G4R4A4_UNORM,     VX_TEX_FORMAT_A4R4G4B4_PACK16, 2 },
      { PIPE_FORMAT_R4G4B4A4_UNORM,     VX_TEX_FORMAT_A4B4G4R4_PACK16, 2 },
      { PIPE_FORMAT_A8_UNORM,           VX_TEX_FORMAT_A8_UNORM,        1 },
      { PIPE_FORMAT_B8G8R8A8_UINT,      VX_TEX_FORMAT_BGRA8UI,         4 },
      { PIPE_FORMAT_B8G8R8A8_SINT,      VX_TEX_FORMAT_BGRA8I,          4 },
      { PIPE_FORMAT_B8G8R8A8_SNORM,     VX_TEX_FORMAT_BGRA8SN,         4 },
      { PIPE_FORMAT_B10G10R10A2_UNORM,  VX_TEX_FORMAT_A2R10G10B10,     4 },
      { PIPE_FORMAT_B10G10R10A2_SNORM,  VX_TEX_FORMAT_A2R10G10B10SN,   4 },
      { PIPE_FORMAT_B10G10R10A2_UINT,   VX_TEX_FORMAT_A2R10G10B10UI,   4 },
      { PIPE_FORMAT_R10G10B10A2_SNORM,  VX_TEX_FORMAT_A2B10G10R10SN,   4 },
      { PIPE_FORMAT_R32G32B32_UINT,     VX_TEX_FORMAT_RGB32UI,        12 },
      { PIPE_FORMAT_R32G32B32_SINT,     VX_TEX_FORMAT_RGB32I,         12 },
      { PIPE_FORMAT_R32G32B32_FLOAT,    VX_TEX_FORMAT_RGB32F,         12 },
      /* 4:2:2: a texel pair shares a word; texels step two bytes. */
      { PIPE_FORMAT_G8B8_G8R8_UNORM,    VX_TEX_FORMAT_G8B8G8R8_422,   2 },
      { PIPE_FORMAT_B8G8_R8G8_UNORM,    VX_TEX_FORMAT_B8G8R8G8_422,   2 },
      /* The stencil aspect of a packed depth/stencil texture, read in place
       * from the packed texel. */
      { PIPE_FORMAT_X24S8_UINT,         VX_TEX_FORMAT_X24S8,      4 },
      { PIPE_FORMAT_S8X24_UINT,         VX_TEX_FORMAT_S8X24,      4 },
      { PIPE_FORMAT_X32_S8X24_UINT,     VX_TEX_FORMAT_X32S8,      8 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(field); i++) {
      if (field[i].pf == pf) {
         if (bpp) *bpp = field[i].bpp;
         return field[i].vx;
      }
   }
   /* Block-compressed formats upload their blocks verbatim and the SW sampler
    * decodes the texel a tap lands on; `bpp` is the bytes of a 4x4 block. */
   static const struct { enum pipe_format pf; uint32_t vx; uint32_t bpp; } block[] = {
      { PIPE_FORMAT_DXT1_RGB,         VX_TEX_FORMAT_BC1,        8 },
      { PIPE_FORMAT_DXT1_RGBA,        VX_TEX_FORMAT_BC1A,       8 },
      { PIPE_FORMAT_DXT3_RGBA,        VX_TEX_FORMAT_BC2,       16 },
      { PIPE_FORMAT_DXT5_RGBA,        VX_TEX_FORMAT_BC3,       16 },
      { PIPE_FORMAT_RGTC1_UNORM,      VX_TEX_FORMAT_BC4,        8 },
      { PIPE_FORMAT_RGTC1_SNORM,      VX_TEX_FORMAT_BC4SN,      8 },
      { PIPE_FORMAT_RGTC2_UNORM,      VX_TEX_FORMAT_BC5,       16 },
      { PIPE_FORMAT_RGTC2_SNORM,      VX_TEX_FORMAT_BC5SN,     16 },
      { PIPE_FORMAT_BPTC_RGB_UFLOAT,  VX_TEX_FORMAT_BC6UF,     16 },
      { PIPE_FORMAT_BPTC_RGB_FLOAT,   VX_TEX_FORMAT_BC6SF,     16 },
      { PIPE_FORMAT_BPTC_RGBA_UNORM,  VX_TEX_FORMAT_BC7,       16 },
      { PIPE_FORMAT_DXT1_SRGB,        VX_TEX_FORMAT_BC1_SRGB,   8 },
      { PIPE_FORMAT_DXT1_SRGBA,       VX_TEX_FORMAT_BC1A_SRGB,  8 },
      { PIPE_FORMAT_DXT3_SRGBA,       VX_TEX_FORMAT_BC2_SRGB,  16 },
      { PIPE_FORMAT_DXT5_SRGBA,       VX_TEX_FORMAT_BC3_SRGB,  16 },
      { PIPE_FORMAT_BPTC_SRGBA,       VX_TEX_FORMAT_BC7_SRGB,  16 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(block); i++) {
      if (block[i].pf == pf) {
         if (bpp) *bpp = block[i].bpp;
         return block[i].vx;
      }
   }
   if (bpp) *bpp = 4;
   return VX_TEX_FORMAT_A8R8G8B8;
}

/* The VX texel format that decodes an image's memory as it is stored -- what an
 * image or input-attachment descriptor points at, verbatim. That excludes every
 * format the sampled path converts on upload (vp_vx_tex_format falls back to
 * A8R8G8B8, re-orders sRGB, and turns packed depth/stencil into D32F); those get
 * a native layout here instead. 0 when no decode matches the storage. */
uint32_t
vp_vx_image_format(enum pipe_format pf)
{
   switch (pf) {
   case PIPE_FORMAT_R8_UNORM:            return VX_TEX_FORMAT_R8;
   case PIPE_FORMAT_R8G8_UNORM:          return VX_TEX_FORMAT_RG8;
   case PIPE_FORMAT_R8G8B8A8_UNORM:      return VX_TEX_FORMAT_RGBA8;
   case PIPE_FORMAT_B8G8R8A8_UNORM:      return VX_TEX_FORMAT_BGRA8;
   case PIPE_FORMAT_R8G8B8A8_SRGB:       return VX_TEX_FORMAT_SRGBA8;
   case PIPE_FORMAT_B8G8R8A8_SRGB:       return VX_TEX_FORMAT_SBGRA8;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:         return VX_TEX_FORMAT_D24;
   case PIPE_FORMAT_X24S8_UINT:          return VX_TEX_FORMAT_X24S8;
   case PIPE_FORMAT_S8X24_UINT:          return VX_TEX_FORMAT_S8X24;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: return VX_TEX_FORMAT_D32S8;
   case PIPE_FORMAT_X32_S8X24_UINT:      return VX_TEX_FORMAT_X32S8;
   case PIPE_FORMAT_S8_UINT:             return VX_TEX_FORMAT_R8UI;
   case PIPE_FORMAT_B5G6R5_UNORM:        return VX_TEX_FORMAT_R5G6B5_PACK16;
   case PIPE_FORMAT_B5G5R5A1_UNORM:      return VX_TEX_FORMAT_A1R5G5B5_PACK16;
   case PIPE_FORMAT_A4R4G4B4_UNORM:      return VX_TEX_FORMAT_B4G4R4A4_PACK16;
   case PIPE_FORMAT_R8G8B8X8_UNORM:      return VX_TEX_FORMAT_RGBX8;
   case PIPE_FORMAT_B8G8R8X8_UNORM:      return VX_TEX_FORMAT_BGRX8;
   case PIPE_FORMAT_R8G8B8X8_SRGB:       return VX_TEX_FORMAT_SRGBX8;
   case PIPE_FORMAT_B8G8R8X8_SRGB:       return VX_TEX_FORMAT_SBGRX8;
   default:
      break;
   }
   const uint32_t vx = vp_vx_tex_format(pf, NULL);
   if (vx == VX_TEX_FORMAT_A8R8G8B8 || vx == VX_TEX_FORMAT_SRGB8 ||
       vx == VX_TEX_FORMAT_SRGB8A8 || pf == PIPE_FORMAT_S8_UINT_Z24_UNORM)
      return 0;
   return vx;
}

/* The VX texel format of the image view behind an image descriptor, from the
 * function table lavapipe hangs off it (the view's format is its static state).
 * 0 for a null descriptor or a format with no native decode. */
uint32_t
vp_desc_image_vx_format(const void *desc)
{
   const struct lp_descriptor *d = desc;
   const struct lp_texture_functions *f = d->functions;
   if (!f || f->state.format == PIPE_FORMAT_NONE)
      return 0;
   return vp_vx_image_format(f->state.format);
}

/* Bytes of an image descriptor's backing from its base: every layer (or slice)
 * when it has more than one, else every row, and every sample plane of a
 * multisample image. A texel buffer has no rows: it is its elements, from the
 * view's offset that llvmpipe folded into the base. */
uint32_t
vp_desc_image_bytes(const void *desc)
{
   const struct lp_descriptor *d = desc;
   const struct lp_jit_image *img = &d->image;
   if (!img->row_stride) {
      const struct lp_texture_functions *f = d->functions;
      if (!f || f->state.format == PIPE_FORMAT_NONE)
         return 0;
      return img->width * util_format_get_blocksize(f->state.format);
   }
   uint32_t span = (uint32_t)img->height * img->row_stride;
   if (img->depth > 1 && img->img_stride)
      span = (uint32_t)img->depth * img->img_stride;
   if (img->num_samples > 1 && img->sample_stride)
      span += (uint32_t)(img->num_samples - 1) * img->sample_stride;
   return span;
}

/* Replace the host function-table pointer in a device copy of an image
 * descriptor with the view's VX texel format: the device cannot call host code,
 * and a typeless read needs the format the pointer stood for. */
void
vp_desc_image_stamp_format(void *desc)
{
   const uint64_t fmt = vp_desc_image_vx_format(desc);
   memcpy((uint8_t *)desc + offsetof(struct lp_descriptor, functions), &fmt, sizeof fmt);
}

/* True for the depth/stencil formats that pack both aspects into one word. Their
 * depth aspect needs extracting, so they can be neither copied verbatim (the
 * stencil byte would be read as part of the float) nor decoded by
 * util_format_read_4ub -- a ZS format has no 8-unorm unpack at all (the function
 * pointer is NULL, so calling it faults). */
static bool
vp_is_packed_zs(enum pipe_format pf)
{
   return pf == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
          pf == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
          pf == PIPE_FORMAT_Z24X8_UNORM;
}

/* Decode one mapped slice (wl x hl) into the tight device buffer at `dst`: a
 * packed depth/stencil row has its depth aspect converted to D32F, `raw` texels
 * (depth, float, integer and the field-decoded normalized formats) are copied
 * verbatim, and other colour rows -- sRGB included, as stored codes -- are decoded
 * from the resource format to the VX A8R8G8B8 texel order (rowbuf is wl*4
 * scratch). */
static void
vp_decode_slice(uint8_t *dst, const uint8_t *map, unsigned src_stride,
                uint32_t wl, uint32_t hl, uint32_t bpp, bool raw,
                uint8_t *rowbuf, enum pipe_format fmt)
{
   if (!raw || fmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT || vp_is_packed_zs(fmt))
      VP_XFER_ADD(conv_bytes, (uint64_t)wl * hl * 4u);
   for (uint32_t y = 0; y < hl; y++) {
      const uint8_t *m = map + (size_t)y * src_stride;
      if (fmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
         /* The depth aspect is the first word of each 8-byte texel. */
         float *df = (float *)(dst + (size_t)y * wl * 4);
         for (uint32_t x = 0; x < wl; x++)
            df[x] = ((const float *)m)[2 * x];
      } else if (vp_is_packed_zs(fmt)) {
         /* Z24_UNORM_S8 keeps depth in bits 23:0 and stencil in 31:24;
          * S8_UINT_Z24_UNORM the other way round. */
         const uint32_t shift = (fmt == PIPE_FORMAT_S8_UINT_Z24_UNORM) ? 8u : 0u;
         float *df = (float *)(dst + (size_t)y * wl * 4);
         for (uint32_t x = 0; x < wl; x++) {
            const uint32_t v = ((const uint32_t *)m)[x];
            /* Divided, as the device's TEX unit pack converts it
             * (tex_pack_k), so either copy holds the same floats. */
            df[x] = (float)((v >> shift) & 0xffffffu) * (1.0f / 16777215.0f);
         }
      } else if (raw) {
         memcpy(dst + (size_t)y * wl * bpp, m, (size_t)wl * bpp);
      } else {
         /* Read sRGB through its linear twin: the sampler wants the stored codes,
          * and an sRGB unpack would linearise them to 8 bits here. */
         util_format_read_4ub(util_format_linear(fmt), rowbuf, (unsigned)wl * 4, m,
                              src_stride, 0, 0, wl, 1);
         uint32_t *d32 = (uint32_t *)(dst + (size_t)y * wl * 4);
         for (uint32_t x = 0; x < wl; x++) {
            uint32_t r = rowbuf[x * 4 + 0], g = rowbuf[x * 4 + 1];
            uint32_t b = rowbuf[x * 4 + 2], a = rowbuf[x * 4 + 3];
            d32[x] = (a << 24) | (r << 16) | (g << 8) | b;
         }
      }
   }
}

static uint32_t vp_vx_depth_func(unsigned pf);

/* The sampling parameters of one texture view under one sampler: mip-0 dims, the
 * VX format and the sampler's filter/wrap/LOD state. No sampler => point sampling,
 * clamped, over the identity LOD range. */
static void
vp_tex_params_init(struct vp_tex_params *tex, struct pipe_resource *res,
                   enum pipe_format format, unsigned view_target, unsigned view_layers,
                   uint32_t swizzle, const struct vp_sampler_cso *smp)
{
   memset(tex, 0, sizeof *tex);
   tex->width  = res->width0;
   tex->height = res->height0;
   tex->filter = smp ? smp->filter : VX_TEX_FILTER_POINT;
   tex->min_filter = smp ? smp->min_filter : VX_TEX_FILTER_POINT;
   tex->wrap_u = smp ? smp->wrap_u : VX_TEX_WRAP_CLAMP;
   tex->wrap_v = smp ? smp->wrap_v : VX_TEX_WRAP_CLAMP;
   /* A cube face is addressed clamped to its edge whatever the sampler says:
    * Vulkan ignores the address modes of a cube sample. */
   if (view_target == PIPE_TEXTURE_CUBE || view_target == PIPE_TEXTURE_CUBE_ARRAY) {
      tex->wrap_u = VX_TEX_WRAP_CLAMP;
      tex->wrap_v = VX_TEX_WRAP_CLAMP;
   }
   tex->wrap_w = smp ? smp->wrap_w : VX_TEX_WRAP_CLAMP;
   tex->border = smp ? smp->border : 0u;
   tex->reduction = smp ? smp->reduction : VX_TEX_REDUCTION_AVG;
   tex->unnormalized = smp && smp->unnormalized;
   /* Only a cube sample reads the seamless bit. Lavapipe makes every sampler
    * seamless, so on any other view it would split the texture-class key
    * (VP_TEXKEY_SEAM_LINEAR) by filter alone, into variants with identical
    * code. */
   tex->seamless = smp && smp->seamless &&
                   (view_target == PIPE_TEXTURE_CUBE || view_target == PIPE_TEXTURE_CUBE_ARRAY);
   tex->aniso = smp ? smp->aniso : 0u;
   if (smp) {
      /* The border replaces a texel of the view's format, so it has that
       * format's components: one the format lacks reads as 0, or 1 for alpha,
       * exactly as a decoded texel's does, before the view's swizzle. */
      const struct util_format_description *fd = util_format_description(format);
      const bool int_fmt = util_format_is_pure_integer(format);
      /* A depth or stencil view samples its one aspect as red, whichever slot
       * the description gives it. */
      const bool zs = fd && fd->colorspace == UTIL_FORMAT_COLORSPACE_ZS;
      memcpy(tex->border_t, smp->border_t, sizeof tex->border_t);
      for (unsigned c = 0; fd && c < 4; c++) {
         const unsigned sw = zs ? (c == 0 ? PIPE_SWIZZLE_X : PIPE_SWIZZLE_NONE) : fd->swizzle[c];
         if (sw <= PIPE_SWIZZLE_W)
            continue;
         const bool one = sw == PIPE_SWIZZLE_1 || (sw != PIPE_SWIZZLE_0 && c == 3);
         const float f = one ? 1.0f : 0.0f;
         if (int_fmt)
            tex->border_t[c] = one ? 1u : 0u;
         else
            memcpy(&tex->border_t[c], &f, sizeof f);
      }
      /* The ARGB8888 word serves the 8-bit sampling path, where an integer
       * texel is its value in a byte. */
      float bf[4];
      if (int_fmt) {
         for (unsigned c = 0; c < 4; c++)
            bf[c] = (float)MIN2(tex->border_t[c], 255u) * (1.0f / 255.0f);
      } else {
         memcpy(bf, tex->border_t, sizeof bf);
      }
      tex->border = vp_vx_border_rgba(bf);
   }
   /* sampler3D: depth-slice count drives the third-coordinate slice selection.
    * samplerCubeArray: the cube count bounds the array-layer clamp. A 1D/2D array
    * carries its layer count, which bounds the layer clamp and answers
    * textureSize's third component. 0 for a plain 2D or cube texture. Cube-ness
    * rides on the view target, not the resource. */
   tex->depth = (res->target == PIPE_TEXTURE_3D)
                   ? res->depth0
              : (view_target == PIPE_TEXTURE_CUBE_ARRAY)
                   ? (view_layers / 6u)
              : (view_target == PIPE_TEXTURE_2D_ARRAY ||
                 view_target == PIPE_TEXTURE_1D_ARRAY)
                   ? view_layers
                   : 0u;
   tex->is_3d = res->target == PIPE_TEXTURE_3D;
   tex->mip_enable = smp ? smp->mip_enable : false;
   tex->mip_linear = smp ? smp->mip_linear : false;
   tex->min_lod  = smp ? smp->min_lod : 0u;
   tex->max_lod  = smp ? smp->max_lod
                       : ((uint32_t)VX_TEX_LOD_MAX << VX_TEX_LOD_FRAC_BITS);
   tex->lod_bias = smp ? smp->lod_bias : 0;
   /* sampler2DShadow: resolve the depth format + compare op so the SW sampler
    * reads real depth and compares against the shader's ref. */
   tex->format = vp_vx_tex_format(format, NULL);
   tex->compare_func = (smp && smp->compare_enable)
                          ? vp_vx_depth_func(smp->compare_func) : 0u;
   tex->swizzle = swizzle;
}

static bool vp_tex_ensure(struct pipe_context *pipe, struct vp_context *vp,
                          struct pipe_resource *res, enum pipe_format src_format,
                          bool ff, struct vp_tex_params *tp, uint64_t *tex_dev);

/* A texel-buffer view as a one-row texture: `size` bytes of the buffer from
 * `offset`, in texels of `format`, sampled where the buffer lives. */
static bool
vp_tex_buffer_view(struct pipe_context *pipe, struct vp_context *vp,
                   struct pipe_resource *res, enum pipe_format format,
                   uint32_t offset, uint32_t size, struct vp_tex_params *tp,
                   uint64_t *tex_dev)
{
   const uint32_t blk = util_format_get_blocksize(format);
   if (!blk || !vp_tex_ensure(pipe, vp, res, format, false, tp, tex_dev))
      return false;
   *tex_dev += (uint64_t)(offset / blk) * blk;
   tp->width = size / blk;
   tp->height = 1;
   tp->depth = 0;
   tp->levels = 1;
   tp->mip_enable = false;
   tp->min_lod = tp->max_lod = 0;
   return true;
}

static bool
vp_vx_tex_format_is_block(uint32_t vx_format)
{
   return vx_format >= (uint32_t)VX_TEX_FORMAT_BC1 &&
          vx_format <= (uint32_t)VX_TEX_FORMAT_BC7_SRGB;
}

/* The units a level is stored in along one axis of `n` texels: texels, or the
 * 4-texel blocks of a block-compressed format. */
static uint32_t
vp_tex_units(uint32_t n, bool blk)
{
   return blk ? (n + 3u) / 4u : n;
}

/* A view starting at array layer `first_layer` -- for a 2D view of a 3D
 * texture, at that slice: each level's texels start that many layers in. A
 * sparse 3D level's slices lie inside its tiles: the levels start at the
 * tile-aligned slice below, and the shape's Z0 carries the rest. */
static void
vp_tex_first_layer(struct vp_tex_params *tp, uint32_t first_layer)
{
   const uint32_t shape = tp->sparse.shape;
   const bool blk = vp_vx_tex_format_is_block(tp->format);
   const uint32_t z0 = GFX_SPARSE_LD(shape)
                     ? first_layer & ((1u << GFX_SPARSE_LD(shape)) - 1u) : 0u;
   for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++) {
      if (GFX_SPARSE_LD(shape))
         tp->mip_off[l] += gfx_sparse_off(shape, vp_tex_units(MAX2(tp->width >> l, 1u), blk),
                                          vp_tex_units(MAX2(tp->height >> l, 1u), blk),
                                          0, 0, first_layer - z0);
      else
         tp->mip_off[l] += first_layer * tp->slice_pitch[l];
   }
   tp->sparse.shape = GFX_SPARSE_WITH_Z0(shape, z0);
}

/* Sampler-view level range: re-base the (view-independent) resident chain so the
 * shader's level 0 is resource level N, and bound the LOD clamp by the view's
 * last level. Offset the base to level N, make mip_off relative to it (level i ->
 * resource level N+i), and report the base-level dims. Both the SW sampler and the
 * HW TEX DCRs read these, so the two stay consistent. */
static void
vp_tex_rebase_level(struct vp_tex_params *tex, uint64_t *tex_dev, uint32_t base_lvl,
                    uint32_t last_lvl)
{
   if (base_lvl > (uint32_t)VX_TEX_LOD_MAX)
      base_lvl = (uint32_t)VX_TEX_LOD_MAX;
   /* The level the sampler selects is clamped to the view's last level, not
    * just to the sampler's maxLod: past it the resident chain repeats the last
    * level's bytes, which the sampler would read with a smaller level's
    * dimensions. */
   uint32_t levels = (last_lvl > base_lvl) ? last_lvl - base_lvl : 0u;
   if (levels > (uint32_t)VX_TEX_LOD_MAX)
      levels = (uint32_t)VX_TEX_LOD_MAX;
   tex->levels = levels + 1u;
   const uint32_t max_q = levels << VX_TEX_LOD_FRAC_BITS;
   if (tex->max_lod > max_q)
      tex->max_lod = max_q;
   if (tex->min_lod > tex->max_lod)
      tex->min_lod = tex->max_lod;
   if (base_lvl == 0)
      return;
   uint32_t base_byte = tex->mip_off[base_lvl];
   *tex_dev += base_byte;
   for (uint32_t i = 0; i <= (uint32_t)VX_TEX_LOD_MAX; ++i) {
      uint32_t src = (base_lvl + i <= (uint32_t)VX_TEX_LOD_MAX)
                   ? base_lvl + i : (uint32_t)VX_TEX_LOD_MAX;
      tex->mip_off[i] = tex->mip_off[src] - base_byte;
      tex->row_pitch[i] = tex->row_pitch[src];
      tex->slice_pitch[i] = tex->slice_pitch[src];
   }
   tex->sparse.view_base += base_byte;
   tex->width  = (tex->width  >> base_lvl) ? (tex->width  >> base_lvl) : 1u;
   tex->height = (tex->height >> base_lvl) ? (tex->height >> base_lvl) : 1u;
   if (tex->is_3d)
      tex->depth = (tex->depth >> base_lvl) ? (tex->depth >> base_lvl) : 1u;
}

/* A view whose format has another block size than its resource's -- an
 * uncompressed view of a block-compressed image (VK_IMAGE_CREATE_BLOCK_TEXEL_
 * VIEW_COMPATIBLE_BIT), or the reverse -- addresses the level in its own
 * units: a 48-texel-wide BC4 level is 12 R32G32 texels wide. Scale the
 * re-based (base-level) dims the way gallivm does (lp_build_scale_view_dim:
 * blocks of the resource, times the view's block), so normalized coordinates
 * and size queries see the view's extent. */
static void
vp_tex_view_units(struct vp_tex_params *tex, enum pipe_format res_format,
                  enum pipe_format view_format)
{
   const struct util_format_description *rd = util_format_description(res_format);
   const struct util_format_description *vd = util_format_description(view_format);
   if (!rd || !vd)
      return;
   if (rd->block.width != vd->block.width)
      tex->width = DIV_ROUND_UP(tex->width, rd->block.width) * vd->block.width;
   if (rd->block.height != vd->block.height)
      tex->height = DIV_ROUND_UP(tex->height, rd->block.height) * vd->block.height;
}

/* The device copy of a texture that is not sampled where it lives: one stored
 * outside every device-visible allocation. Single-sample only. The mip chain is
 * read back into a tight host buffer -- decoded to A8R8G8B8 for an FF-format
 * colour resource, verbatim for whatever the SW sampler decodes itself -- and
 * uploaded once into a screen-owned mirror, which every write to the resource
 * invalidates and its destruction evicts. */
static bool
vp_tex_upload_host(struct pipe_context *pipe, struct vp_context *vp,
                   struct pipe_resource *res, enum pipe_format src_format,
                   uint32_t w, uint32_t h, uint32_t vx_format, uint32_t bpp,
                   uint64_t *tex_dev, uint32_t mip_off[VX_TEX_LOD_MAX + 1],
                   uint32_t *layer_stride_out)
{
   struct vp_tex_mirror m;
   if (vp_screen_tex_mirror_get(pipe->screen, res, vx_format, src_format, &m)) {
      memcpy(mip_off, m.mip_off, sizeof(m.mip_off));
      *layer_stride_out = m.layer_stride;
      *tex_dev = m.dev_addr;
      return true;
   }
   memset(&m, 0, sizeof m);
   m.res = res;
   m.vx_format = vx_format;
   m.src_format = src_format;
   /* No host range means no write can ever invalidate the mirror, so it is
    * recorded stale and re-uploaded on every use rather than trusted. */
   m.dirty = !vp_resource_host_range(res, &m.host_base, &m.size);

   /* Upload the whole mip chain contiguously so the TEX unit can address any
    * level the shader selects: level l lives at texel offset off_texels[l] and
    * has dims max(1, w>>l) x max(1, h>>l). mip_off carries the byte offsets;
    * levels past the resource's last are clamped to the smallest real level so
    * an over-large computed LOD still lands on valid texels. A single-level
    * texture yields off 0 for every LOD (byte-identical to the old upload).
    * A 2D-array texture stacks each layer's full mip chain (layer_stride bytes
    * apart) so the SW sampler reaches layer L at base + L*layer_stride. */
   const bool is_3d = (res->target == PIPE_TEXTURE_3D);
   const uint32_t last = (res->last_level < (uint32_t)VX_TEX_LOD_MAX)
                       ? res->last_level : (uint32_t)VX_TEX_LOD_MAX;
   /* Every format above the FF set is decoded by the SW sampler from the source
    * bytes, so it uploads verbatim: depth compares at full precision, and a float
    * texture keeps a range that would not survive an 8-bit unorm decode. This is
    * the same test that routes the texture to the SW sampler, so a texture can
    * never be uploaded as decoded ARGB while its descriptor claims another
    * format. */
   const bool is_raw = (vx_format > (uint32_t)VX_TEX_FORMAT_FF_MAX) &&
                       vx_format != (uint32_t)VX_TEX_FORMAT_SRGB8 &&
                       vx_format != (uint32_t)VX_TEX_FORMAT_SRGB8A8;
   /* Scratch row for decoding a source-format row to R8G8B8A8 (colour path). */
   uint8_t *rowbuf = is_raw ? NULL : malloc((size_t)w * 4);
   /* A block-compressed level is laid out in 4x4 blocks of `bpp` bytes: its
    * units are blocks, ceil(w/4) by ceil(h/4), copied a block row at a time. */
   const bool blk = vp_vx_tex_format_is_block(vx_format);

   if (is_3d) {
      /* Per-level, all-slices layout: level l holds max(depth>>l,1) slices of
       * (w>>l)x(h>>l), so mip_off[l] is the level's byte base and slice z of the
       * level lives at mip_off[l] + z*(w>>l)*(h>>l)*bpp. Halving the depth per
       * level is why a 3D chain cannot use the per-slice array layout; the SW
       * sampler derives the per-level slice size from the dims. */
      uint32_t level_off[VX_TEX_LOD_MAX + 1] = { 0 };
      uint32_t total = 0;
      for (uint32_t l = 0; l <= last; l++) {
         uint32_t wl = (w >> l) ? (w >> l) : 1u;
         uint32_t hl = (h >> l) ? (h >> l) : 1u;
         uint32_t dl = (res->depth0 >> l) ? (res->depth0 >> l) : 1u;
         level_off[l] = total;
         total += vp_tex_units(wl, blk) * vp_tex_units(hl, blk) * dl;
      }
      size_t bytes = (size_t)total * bpp;
      uint8_t *texbuf = malloc(bytes);
      bool ok = texbuf != NULL && (is_raw || rowbuf != NULL);
      for (uint32_t l = 0; ok && l <= last; l++) {
         uint32_t wl = (w >> l) ? (w >> l) : 1u;
         uint32_t hl = (h >> l) ? (h >> l) : 1u;
         uint32_t dl = (res->depth0 >> l) ? (res->depth0 >> l) : 1u;
         for (uint32_t z = 0; ok && z < dl; z++) {
            struct pipe_transfer *xfer = NULL;
            uint8_t *map = pipe_texture_map(pipe, res, l, z, PIPE_MAP_READ,
                                            0, 0, wl, hl, &xfer);
            if (!map) { ok = false; break; }
            const uint32_t uw = vp_tex_units(wl, blk), uh = vp_tex_units(hl, blk);
            uint8_t *dst = texbuf + ((size_t)level_off[l] + (size_t)z * uw * uh) * bpp;
            vp_decode_slice(dst, map, xfer->stride, uw, uh, bpp, is_raw,
                            rowbuf, src_format);
            pipe_texture_unmap(pipe, xfer);
         }
      }
      for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++)
         mip_off[l] = level_off[l <= last ? l : last] * bpp;
      if (ok)
         ok = vp_dev_upload(vp->dev, texbuf, bytes, VX_MEM_READ, &m.buf, &m.dev_addr);
      free(texbuf);
      free(rowbuf);
      if (!ok) return false;
      m.layer_stride = 0u;   /* 3D derives per-level slice sizes from dims */
      memcpy(m.mip_off, mip_off, sizeof(m.mip_off));
      if (!vp_screen_tex_mirror_put(pipe->screen, &m)) {
         vx_buffer_release(m.buf);
         return false;
      }
      *tex_dev = m.dev_addr;
      *layer_stride_out = 0u;
      return true;
   }

   const uint32_t layers = (res->array_size > 1) ? res->array_size : 1u;
   uint32_t off_texels[VX_TEX_LOD_MAX + 1] = { 0 };
   uint32_t total = 0;
   for (uint32_t l = 0; l <= last; l++) {
      uint32_t wl = (w >> l) ? (w >> l) : 1u;
      uint32_t hl = (h >> l) ? (h >> l) : 1u;
      off_texels[l] = total;
      total += vp_tex_units(wl, blk) * vp_tex_units(hl, blk);
   }
   const uint32_t layer_stride = total * bpp;   /* one layer's mip-chain bytes */

   uint8_t *texbuf = malloc((size_t)layer_stride * layers);
   bool ok = texbuf != NULL && (is_raw || rowbuf != NULL);
   for (uint32_t layer = 0; ok && layer < layers; layer++) {
      uint8_t *lbase = texbuf + (size_t)layer * layer_stride;
      for (uint32_t l = 0; ok && l <= last; l++) {
         uint32_t wl = (w >> l) ? (w >> l) : 1u;
         uint32_t hl = (h >> l) ? (h >> l) : 1u;
         struct pipe_transfer *xfer = NULL;
         uint8_t *map = pipe_texture_map(pipe, res, l, layer, PIPE_MAP_READ,
                                         0, 0, wl, hl, &xfer);
         if (!map) { ok = false; break; }
         uint8_t *dst = lbase + (size_t)off_texels[l] * bpp;
         vp_decode_slice(dst, map, xfer->stride, vp_tex_units(wl, blk),
                         vp_tex_units(hl, blk), bpp, is_raw, rowbuf, src_format);
         pipe_texture_unmap(pipe, xfer);
      }
   }

   for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++)
      mip_off[l] = off_texels[l <= last ? l : last] * bpp;

   size_t up_bytes = (size_t)layer_stride * layers;
   if (ok)
      ok = vp_dev_upload(vp->dev, texbuf, up_bytes, VX_MEM_READ, &m.buf, &m.dev_addr);
   free(texbuf);
   free(rowbuf);
   if (!ok) return false;
   m.layer_stride = (layers > 1) ? layer_stride : 0u;
   memcpy(m.mip_off, mip_off, sizeof(m.mip_off));
   if (!vp_screen_tex_mirror_put(pipe->screen, &m)) {
      vx_buffer_release(m.buf);
      return false;
   }
   *tex_dev = m.dev_addr;
   *layer_stride_out = m.layer_stride;
   return true;
}

/* The pitches of a packed chain: each level's rows of texels (or 4x4 blocks) of
 * `bpp` bytes back to back, `layer_stride` bytes between layers, or for a 3D
 * texture its level images back to back. A level past `last` repeats the last
 * level's, as its offset does. */
static void
vp_tex_packed_pitches(struct vp_tex_params *tp, uint32_t w, uint32_t h, uint32_t bpp,
                      bool blk, uint32_t layer_stride, bool is_3d, uint32_t last)
{
   for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++) {
      const uint32_t L = MIN2(l, last);
      const uint32_t uw = vp_tex_units(MAX2(w >> L, 1u), blk);
      const uint32_t uh = vp_tex_units(MAX2(h >> L, 1u), blk);
      tp->row_pitch[l] = uw * bpp;
      tp->slice_pitch[l] = is_3d ? uw * uh * bpp : layer_stride;
   }
}

/* The device address of a texture's storage, with the device copy brought up
 * to date when the allocation is mirrored rather than imported. False when the
 * storage lies outside every device-visible allocation and sparse reservation. */
static bool
vp_tex_storage(struct pipe_context *pipe, struct pipe_resource *res, uint64_t *dev)
{
   const uint8_t *base = NULL;
   uint32_t size = 0;
   if (!vp_resource_host_range(res, &base, &size) ||
       (!vp_screen_range_mapped(pipe->screen, base, size) &&
        !vp_screen_range_sparse(pipe->screen, base, size)))
      return false;
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   *dev = vp_screen_resident_addr(pipe->screen, base, size, &buf, &off);
   return *dev && vp_screen_resident_sync(pipe->screen, base, size);
}

/* Whether the TEX unit can sample a wide format with this border colour: its
 * wide filter substitutes the border too, each component as the half of its
 * byte / 255 (VX_tex_wide, SimX TexFmtBorderWide), so the unit keeps a wide
 * format with a border wrap when every component of the view's border colour is
 * an exact k/255 -- transparent and opaque black, opaque white and any 8-bit
 * custom colour. Any other colour stays in software. */
static bool
vp_tex_wide_border_ok(const struct vp_tex_params *tp)
{
   for (unsigned c = 0; c < 4; c++) {
      float f;
      memcpy(&f, &tp->border_t[c], sizeof f);
      if (!(f >= 0.0f && f <= 1.0f))
         return false;
      const float k = (float)(int)(f * 255.0f + 0.5f);
      if (k * (1.0f / 255.0f) != f && k / 255.0f != f)
         return false;
   }
   return true;
}

/* The TEX unit's copy of a texture: its texels as the unit reads them --
 * A8R8G8B8 colour or raw depth, `mode` (TEX_PACK_*) producing VX format
 * `vx_format` of `bpp` bytes -- in the packed chain the unit addresses, built on
 * the device from the texture where it lives (`src`, at `src_dev`). It is cached
 * in the texture mirror table under the resource, that format and the source
 * format, and rebuilt once a write to the resource -- by the host or by the
 * device -- marks it stale. */
static bool
vp_tex_pack(struct pipe_context *pipe, struct vp_context *vp, struct pipe_resource *res,
            enum pipe_format src_format, uint32_t vx_format, uint32_t mode, uint32_t bpp,
            uint64_t src_dev, const struct vp_tex_params *src,
            struct vp_tex_params *tp, uint64_t *tex_dev)
{
   const bool is_3d = res->target == PIPE_TEXTURE_3D;
   const uint32_t last = MIN2(res->last_level, (uint32_t)VX_TEX_LOD_MAX);
   const uint32_t layers = is_3d ? 1u : MAX2(res->array_size, 1u);
   struct vp_tex_mirror m;
   if (!vp_screen_tex_mirror_get(pipe->screen, res, vx_format, src_format, &m)) {
      if (!vp->raster_pool)
         return false;
      memset(&m, 0, sizeof m);
      m.res = res;
      m.vx_format = vx_format;
      m.src_format = src_format;
      m.dirty = !vp_resource_host_range(res, &m.host_base, &m.size);
      tex_pack_arg_t a;
      memset(&a, 0, sizeof a);
      a.mode = mode;
      uint32_t chain = 0;
      for (uint32_t l = 0; l <= last; l++) {
         a.dst_mip_off[l] = chain * bpp;
         chain += MAX2(res->width0 >> l, 1u) * MAX2(res->height0 >> l, 1u) *
                  (is_3d ? MAX2(res->depth0 >> l, 1u) : 1u);
      }
      a.levels = last + 1u;
      a.layers = layers;
      a.depth = is_3d ? res->depth0 : 0u;
      a.dst_layer_stride = chain * bpp;
      const uint64_t bytes = (uint64_t)a.dst_layer_stride * layers;
      gfx_sw_texstate_t ts;
      vp_texstate_fill(&ts, src_dev, src);
      if (bytes > UINT32_MAX ||
          vx_buffer_create(vp->dev, bytes, VX_MEM_READ_WRITE, &m.buf) != VX_SUCCESS)
         return false;
      if (vx_buffer_address(m.buf, &m.dev_addr) != VX_SUCCESS ||
          !(a.dst_addr = m.dev_addr) ||
          !vp_raster_tex_pack(vp->dev, vp->raster_pool, &ts, &a, chain * layers)) {
         vx_buffer_release(m.buf);
         return false;
      }
      for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++)
         m.mip_off[l] = a.dst_mip_off[MIN2(l, last)];
      m.layer_stride = layers > 1u ? a.dst_layer_stride : 0u;
      if (!vp_screen_tex_mirror_put(pipe->screen, &m)) {
         vx_buffer_release(m.buf);
         return false;
      }
      vp_dbg("vortexpipe: TEX pack built (%ux%u, %u levels x %u layers, mode %u)",
             res->width0, res->height0, last + 1u, layers, mode);
   }
   memcpy(tp->mip_off, m.mip_off, sizeof tp->mip_off);
   vp_tex_packed_pitches(tp, res->width0, res->height0, bpp, false, m.layer_stride, is_3d,
                         last);
   tp->format = vx_format;
   tp->samples = 0;
   tp->sample_stride = 0;
   *tex_dev = m.dev_addr;
   return true;
}

/* Make a sampled texture (or texel buffer) reachable by the device and describe
 * it in `tp`. The software sampler reads it where it lives -- in the allocation
 * the device imported, or in that allocation's device copy -- with its
 * level-major layout and its stored format. When the TEX unit may sample it
 * (`ff`) and its format is one the unit reads as A8R8G8B8, the device builds the
 * unit's packed copy instead. A sparse texture is sampled in its tiles in place
 * and never packed; one stored outside every device-visible allocation is
 * uploaded from the host (vp_tex_upload_host). */
static bool
vp_tex_ensure(struct pipe_context *pipe, struct vp_context *vp,
              struct pipe_resource *res, enum pipe_format src_format,
              bool ff, struct vp_tex_params *tp, uint64_t *tex_dev)
{
   const bool is_buf = res->target == PIPE_BUFFER;
   const uint32_t last = is_buf ? 0u : MIN2(res->last_level, (uint32_t)VX_TEX_LOD_MAX);
   /* The texels are read by the device from here on; whatever llvmpipe still
    * has queued against them lands first. */
   vp_cpu_sync(pipe, vp);
   uint64_t src_dev = 0;
   const bool sparse = !is_buf && (res->flags & PIPE_RESOURCE_FLAG_SPARSE);
   if (!is_buf && !vp_tex_storage(pipe, res, &src_dev)) {
      /* A host upload would be linear, and would hold no residency. */
      if (sparse) {
         mesa_loge("vortexpipe: a sparse texture's reservation is not on the device");
         return false;
      }
      /* The host upload reads one image per level and layer, which a
       * multisample texture outside device-visible memory does not fit. */
      if (res->nr_samples > 1) {
         mesa_loge("vortexpipe: a multisample texture outside device-visible memory "
                   "cannot be sampled on the device");
         return false;
      }
      uint32_t bpp = 4, layer_stride = 0;
      (void)vp_vx_tex_format(src_format, &bpp);
      if (!vp_tex_upload_host(pipe, vp, res, src_format, res->width0, res->height0,
                              tp->format, bpp, tex_dev, tp->mip_off, &layer_stride))
         return false;
      vp_tex_packed_pitches(tp, res->width0, res->height0, bpp,
                            vp_vx_tex_format_is_block(tp->format), layer_stride,
                            res->target == PIPE_TEXTURE_3D, last);
      return true;
   }
   /* A texel buffer is always sampled where it lives: one outside every
    * device-visible allocation has no host-upload path and fails visibly. */
   if (is_buf && !vp_tex_storage(pipe, res, &src_dev))
      return false;
   const uint32_t native = vp_vx_image_format(src_format);
   if (!native) {
      mesa_loge("vortexpipe: no device decode for sampled format %s",
                util_format_name(src_format));
      return false;
   }

   struct vp_tex_params src = *tp;
   src.format = native;
   if (is_buf) {
      memset(src.mip_off, 0, sizeof src.mip_off);
      for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++) {
         src.row_pitch[l] = res->width0;
         src.slice_pitch[l] = 0;
      }
   } else {
      const struct llvmpipe_resource *lpr = llvmpipe_resource_const(res);
      for (uint32_t l = 0; l <= (uint32_t)VX_TEX_LOD_MAX; l++) {
         const uint32_t L = MIN2(l, last);
         src.mip_off[l] = (uint32_t)lpr->mip_offsets[L];
         src.row_pitch[l] = lpr->row_stride[L];
         src.slice_pitch[l] = lpr->img_stride[L];
      }
      src.samples = res->nr_samples > 1 ? res->nr_samples : 0u;
      src.sample_stride = res->nr_samples > 1 ? (uint32_t)lpr->sample_stride : 0u;
   }
   memset(&src.sparse, 0, sizeof src.sparse);
   /* A sparse texture is sampled in its tiles by the software sampler, never
    * packed for the TEX unit: a pack would cover the whole virtual extent and
    * be rebuilt at every bind. */
   if (sparse) {
      src.sparse.bitmap = vp_screen_sparse_residency(pipe->screen, res, &src.sparse.shape);
      if (!src.sparse.bitmap)
         return false;
   }
   /* The TEX format extension reads the texture where it lives, in its own
    * format, when the unit decodes that format and its pitch rule reproduces
    * the texture's: no pack to build or rebuild, and no software sampler for
    * the block-compressed, half-float, sRGB and snorm formats. A half-float
    * (wide) format filters by the average only and has only 8-bit border
    * colours, so a reduction sampler of one stays in software, and a border
    * sampler unless its colour is 8-bit (vp_tex_wide_border_ok) (hw_class 0
    * keeps the extended-format bit). */
   const struct vp_screen *fvps = vp_reg_get(pipe->screen);
   if (ff && !sparse && !is_buf && res->nr_samples <= 1 && fvps && fvps->has_tex_fmt) {
      const uint32_t cls = vp_tex_fmt_class(native);
      const bool wide = cls >= 2u;
      uint32_t layout = 0;
      bool aligned = (src_dev & 15u) == 0;
      for (uint32_t l = 0; aligned && l <= last; l++)
         aligned = (src.mip_off[l] & 15u) == 0;
      /* A sampler whose samples take the software sampler always --
       * anisotropy under VORTEXPIPE_TEX_ANISO=sw -- or may for some warps --
       * a seamless linear cube: an edge warp takes it on a non-power-of-two
       * face, under a min/max reduction, or with a nearest lane -- reads an
       * 8-bit format faster from the A8R8G8B8 pack (the 8-bit software path)
       * than in place (the float path), and the TEX unit and the cube edge arm
       * read the pack as well, so a narrow format keeps the pack there. The
       * cube test reads the seamless bit and the filters only, so a
       * power-of-two averaging cube with both filters linear, whose warps never
       * take software, keeps the pack as well. In the composed anisotropic
       * modes (a, a_lazy, the default) the TEX unit samples the footprint, so
       * anisotropy alone keeps no pack. A border wrap stays on the unit (it
       * substitutes the border colour itself). A sample the shader sends to
       * software (a texel offset into a mipmapped texture) is not known here and
       * reads in place. */
      const bool cube_view = vp->cur_tex_target == PIPE_TEXTURE_CUBE ||
                             vp->cur_tex_target == PIPE_TEXTURE_CUBE_ARRAY;
      const bool sw_bound = (cube_view && src.seamless &&
                             (src.filter == VX_TEX_FILTER_BILINEAR ||
                              src.min_filter == VX_TEX_FILTER_BILINEAR)) ||
                            (src.aniso > 1u && vp_tex_aniso_sw());
      if (cls && aligned && !(sw_bound && cls == 1u) &&
          !(wide && (src.reduction != VX_TEX_REDUCTION_AVG ||
                     ((src.wrap_u == VX_TEX_WRAP_BORDER || src.wrap_v == VX_TEX_WRAP_BORDER) &&
                      !vp_tex_wide_border_ok(&src)))) &&
          vp_tex_fmt_layout(&src, last + 1u, util_format_get_blocksize(src_format),
                            util_format_is_compressed(src_format), &layout)) {
         *tp = src;
         tp->hw_class = cls;
         tp->hw_layout = layout;
         *tex_dev = src_dev;
         vp_dbg("vortexpipe: TEX samples %s in place (VX format %u, class %u, layout 0x%x)",
                util_format_name(src_format), native, cls, layout);
         return true;
      }
   }
   /* What the TEX unit reads: A8R8G8B8 colour, and for its compare stage D16 or
    * D32F depth -- a D24 texel converted, as the unit's D32F, and D32F_S8 its
    * depth word. */
   if (ff && !sparse && !is_buf && res->nr_samples <= 1) {
      if (tp->format == VX_TEX_FORMAT_A8R8G8B8)
         return vp_tex_pack(pipe, vp, res, src_format, VX_TEX_FORMAT_A8R8G8B8,
                            TEX_PACK_ARGB8, 4u, src_dev, &src, tp, tex_dev);
      if (tp->format == VX_TEX_FORMAT_D16)
         return vp_tex_pack(pipe, vp, res, src_format, VX_TEX_FORMAT_D16,
                            TEX_PACK_COPY16, 2u, src_dev, &src, tp, tex_dev);
      if (tp->format == VX_TEX_FORMAT_D32F)
         return vp_tex_pack(pipe, vp, res, src_format, VX_TEX_FORMAT_D32F,
                            native == VX_TEX_FORMAT_D24 ? TEX_PACK_D24_TO_F32
                                                        : TEX_PACK_COPY32,
                            4u, src_dev, &src, tp, tex_dev);
   }
   *tp = src;
   *tex_dev = src_dev;
   vp_dbg("vortexpipe: texture sampled in place (%s as VX format %u, row pitch %u)",
          util_format_name(src_format), tp->format, tp->row_pitch[0]);
   return true;
}

/* Descriptor-mode TEX: mark a bindless texture's resident descriptor as one the
 * TEX unit may read (GFX_SW_TEX_FILTER_HW_DESC, gfx_tex_desc.h), with its result
 * class (HW_WIDE/HW_WIDE4) and the canonical layout the unit addresses it with
 * (the HW_LAYOUT index), when the unit decodes its format and addresses it: a
 * 1D/2D/array/cube colour view, single-sample, not sparse, its base and level
 * offsets 16-byte aligned (whole blocks and wide texels), a half-float format
 * only with an averaging, borderless sampler (as for in-place sampling,
 * vp_tex_ensure), and one of the format extension's canonical layouts
 * reproducing every level's pitches (vp_tex_fmt_layout: the in-place layout,
 * or that of the A8R8G8B8 pack). The software sampler ignores the bits, so a
 * texture that does not qualify, or a device without the capability, keeps
 * it. VORTEXPIPE_TEX_DESC_EXPLICIT=1 also marks the textures no canonical
 * layout reproduces (layout index 0: the explicit-pitch form, a SimX
 * comparison model the RTL does not build), =2 marks every one so. */
static void
vp_texstate_desc_mark(struct pipe_context *pipe, gfx_sw_texstate_t *ts,
                      const struct vp_tex_params *tp, enum pipe_texture_target target,
                      enum pipe_format vfmt)
{
   const struct vp_screen *vps = vp_reg_get(pipe->screen);
   if (!vps || !vps->has_tex_desc || ts->levels == 0)
      return;
   /* A 3D view the unit samples slice by slice through its layer addressing
    * (emit_tex_3d_arms), when the canonical layout below reproduces its slice
    * pitches, its slices fit the layer field and wrap_w is one the shader's
    * slice taps handle. On by default; VORTEXPIPE_TEX_3D_HW=0 keeps 3D views on
    * the software sampler. */
   static int hw3d_env = -1;
   if (hw3d_env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_3D_HW");
      hw3d_env = !(e && e[0] == '0');
   }
   const bool is3d = target == PIPE_TEXTURE_3D || tp->is_3d;
   const bool hw3d = hw3d_env && is3d && tp->wrap_w != VX_TEX_WRAP_BORDER &&
                     tp->wrap_w != VX_TEX_WRAP_MIRROR_CLAMP &&
                     tp->depth <= (1u << VX_TEX_ARG_LAYER_BITS);
   if (target == PIPE_BUFFER || (is3d && !hw3d) ||
       tp->samples > 1 || tp->sparse.bitmap)
      return;
   const uint32_t fmt = ts->format;
   const uint32_t cls = vp_tex_fmt_class(fmt);
   bool ff = fmt <= (uint32_t)VX_TEX_FORMAT_FF_MAX;
   /* Descriptor-mode depth compare (has_tex_desc_cmp, VX_ISA_EXT_TEX_DESC_CMP):
    * a depth view the unit's compare stage reads (D16, D24, D32F) is marked
    * too, its sampler's compare function carried in the filter word's free bits
    * for the unit to load */
   const bool cmp_depth = vps->has_tex_desc_cmp &&
                          (fmt == VX_TEX_FORMAT_D16 || fmt == VX_TEX_FORMAT_D24 ||
                           fmt == VX_TEX_FORMAT_D32F);
   if (cmp_depth)
      ff = true;
   if (!cls && !ff)
      return;
   const bool wide = cls >= 2u;
   if (wide && (tp->reduction != VX_TEX_REDUCTION_AVG ||
                ((tp->wrap_u == VX_TEX_WRAP_BORDER || tp->wrap_v == VX_TEX_WRAP_BORDER) &&
                 !vp_tex_wide_border_ok(tp))))
      return;
   if ((ts->base & 15u) || (ts->base >> 6) > 0xffffffffull)
      return;
   const uint32_t levels = MIN2(ts->levels, (uint32_t)VX_TEX_LOD_MAX + 1u);
   for (uint32_t l = 0; l < levels; l++)
      if (ts->mip_off[l] & 15u)
         return;
   /* The canonical layout that reproduces every level's pitches: of the
    * texture's own storage (bytes per texel or block of the view's format), or
    * of the A8R8G8B8 pack's tight rows. */
   uint32_t layout = 0;
   if (tp->hw_class)
      layout = tp->hw_layout;
   else if (fmt == VX_TEX_FORMAT_A8R8G8B8 ? !vp_tex_fmt_layout(tp, levels, 4u, false, &layout)
            : !vp_tex_fmt_layout(tp, levels, util_format_get_blocksize(vfmt),
                                 util_format_is_compressed(vfmt), &layout))
      layout = 0;
   uint32_t index = 0;
   for (uint32_t i = 1; layout && i < GFX_TEX_DESC_NUM_LAYOUTS; i++)
      if (gfx_tex_desc_layout(i) == layout)
         index = i;
   static int explicit_env = -1;
   if (explicit_env < 0) {
      const char *e = getenv("VORTEXPIPE_TEX_DESC_EXPLICIT");
      explicit_env = e ? atoi(e) : 0;
   }
   if (explicit_env >= 2)
      index = 0;
   if (!index && !explicit_env)
      return;
#ifdef VX_ISA_EXT_TEX_DESC_CMP
   if (cmp_depth)
      ts->filter |= gfx_sw_tex_filter_hw_cmp_pack(ts->compare_func);
#endif
   ts->filter |= GFX_SW_TEX_FILTER_HW_DESC
              |  (index << GFX_SW_TEX_FILTER_HW_LAYOUT_SHIFT)
              |  (wide ? GFX_SW_TEX_FILTER_HW_WIDE : 0u)
              |  (cls == 3u ? GFX_SW_TEX_FILTER_HW_WIDE4 : 0u);
}

/* The SW-sampler descriptor of texture descriptor `d` sampled with sampler
 * descriptor `sd` (the same one for a combined image sampler): the texture made
 * resident from its recorded view, the sampler its descriptor names by
 * sampler_index with that descriptor's LOD clamp/bias and border. 1 when built,
 * 0 when `d` names no recorded view, -1 when the texture cannot be carried. */
static int
vp_texstate_from_descs(struct pipe_context *pipe, struct vp_context *vp,
                       const struct lp_descriptor *d, const struct lp_descriptor *sd,
                       gfx_sw_texstate_t *out)
{
   const struct vp_tex_view *v = d->texture.base ? vp_find_view_desc(vp, d) : NULL;
   if (!v || !v->res->width0 || !v->res->height0)
      return 0;
   /* A view whose memory is gone sits only in a descriptor no shader uses. */
   if (v->backed && !vp_screen_host_mapped(pipe->screen, v->base))
      return 0;
   struct pipe_resource *res = v->res;
   const enum pipe_format vfmt = v->format ? v->format : res->format;
   if (util_format_is_pure_integer(vfmt) &&
       vp_vx_tex_format(vfmt, NULL) == VX_TEX_FORMAT_A8R8G8B8) {
      mesa_logw("vortexpipe: bindless texture format %s has no device path",
                util_format_name(vfmt));
      return -1;
   }

   struct vp_sampler_cso smp;
   const bool has_smp = sd->texture.sampler_index < vp->samplers_cap &&
                        vp->sampler_valid[sd->texture.sampler_index];
   if (has_smp) {
      smp = vp->samplers[sd->texture.sampler_index];
      /* llvmpipe dedups samplers on their static state only; the LOD clamp,
       * bias and border live in the descriptor itself. */
      vp_sampler_set_lod(&smp, sd->sampler.min_lod, sd->sampler.max_lod,
                         sd->sampler.lod_bias);
      smp.mip_enable = (sd->sampler.max_lod > 0.5f);
      smp.border = vp_vx_border_rgba(sd->sampler.border_color);
      memcpy(smp.border_t, sd->sampler.border_color, sizeof smp.border_t);
   }
   struct vp_tex_params tp;
   vp_tex_params_init(&tp, res, vfmt, v->target, v->layers, v->swizzle,
                      has_smp ? &smp : NULL);
   uint32_t bpp = 4;
   (void)vp_vx_tex_format(vfmt, &bpp);
   uint64_t tex_dev = 0;
   if (v->target == PIPE_BUFFER) {
      const uint32_t blk = util_format_get_blocksize(vfmt);
      if (!vp_tex_buffer_view(pipe, vp, res, vfmt,
                              (uint32_t)((const uint8_t *)d->texture.base -
                                         (const uint8_t *)v->base),
                              d->texture.width * blk, &tp, &tex_dev)) {
         mesa_loge("vortexpipe: texel buffer upload failed");
         return -1;
      }
   } else {
      if (!vp_tex_ensure(pipe, vp, res, vfmt, false, &tp, &tex_dev)) {
         mesa_loge("vortexpipe: bindless texture upload failed");
         return -1;
      }
      vp_tex_rebase_level(&tp, &tex_dev, d->texture.first_level, d->texture.last_level);
      vp_tex_view_units(&tp, res->format, vfmt);
      vp_tex_first_layer(&tp, v->first_layer);
   }

   vp_texstate_fill(out, tex_dev, &tp);
   vp_texstate_desc_mark(pipe, out, &tp, v->target, vfmt);
   return 1;
}

/* The SW-sampler descriptors of a shader's (texture, separate sampler) pairs,
 * each built from its texture's descriptor and its sampler's, read from the
 * bound blobs `data`/`size` (by constant-buffer index). A pair whose descriptors
 * lie outside their blobs or name no recorded view gets an all-zero entry, which
 * the upload makes the null view (vp_tex_pairs_upload). False when a texture
 * cannot be carried. */
static bool
vp_build_tex_pairs(struct pipe_context *pipe, struct vp_context *vp,
                   const struct vp_tex_pair *pairs, unsigned num_pairs,
                   const void *const data[GFX_FS_DESC_SLOTS],
                   const uint32_t size[GFX_FS_DESC_SLOTS],
                   const gfx_sw_texstate_t **out)
{
   *out = NULL;
   if (!num_pairs)
      return true;
   gfx_sw_texstate_t *ent = calloc(num_pairs, sizeof *ent);
   if (!ent)
      return false;
   for (unsigned k = 0; k < num_pairs; k++) {
      const struct vp_tex_pair *p = &pairs[k];
      if (p->tex_cbuf >= GFX_FS_DESC_SLOTS || p->smp_cbuf >= GFX_FS_DESC_SLOTS ||
          !data[p->tex_cbuf] || !data[p->smp_cbuf] ||
          p->tex_off + sizeof(struct lp_descriptor) > size[p->tex_cbuf] ||
          p->smp_off + sizeof(struct lp_descriptor) > size[p->smp_cbuf])
         continue;
      struct lp_descriptor td, sd;
      memcpy(&td, (const uint8_t *)data[p->tex_cbuf] + p->tex_off, sizeof td);
      memcpy(&sd, (const uint8_t *)data[p->smp_cbuf] + p->smp_off, sizeof sd);
      if (vp_texstate_from_descs(pipe, vp, &td, &sd, &ent[k]) < 0) {
         free(ent);
         return false;
      }
   }
   *out = ent;
   return true;
}

/* The SW-sampler descriptors of a shader's partners (vp_nir_tex_partners): for
 * each, every slot of every bound blob the indexed half may name -- a sampled
 * view for a fixed sampler, a sampler for a fixed texture -- sampled with the
 * fixed half, by the same rules as a combined descriptor. False when a texture
 * cannot be carried. */
static bool
vp_build_tex_partners(struct pipe_context *pipe, struct vp_context *vp,
                      const struct vp_tex_partner *pt, unsigned num,
                      const void *const data[GFX_FS_DESC_SLOTS],
                      const uint32_t size[GFX_FS_DESC_SLOTS],
                      struct vp_tex_partners *out)
{
   memset(out, 0, sizeof *out);
   if (!num)
      return true;
   out->num = num;
   uint32_t cap = 0;
   for (unsigned n = 0; n < GFX_FS_DESC_SLOTS; n++)
      out->slots[n] = data[n] ? size[n] / VP_DESC_STRIDE : 0;
   for (unsigned j = 0; j < num; j++) {
      const struct vp_tex_partner *p = &pt[j];
      if (p->cbuf >= GFX_FS_DESC_SLOTS || !data[p->cbuf] ||
          p->off + sizeof(struct lp_descriptor) > size[p->cbuf])
         continue;
      struct lp_descriptor fd;
      memcpy(&fd, (const uint8_t *)data[p->cbuf] + p->off, sizeof fd);
      for (unsigned n = 0; n < GFX_FS_DESC_SLOTS; n++) {
         if (!out->slots[n])
            continue;
         int32_t *idx = malloc(out->slots[n] * sizeof *idx);
         if (!idx)
            goto fail;
         out->index[j * GFX_FS_DESC_SLOTS + n] = idx;
         for (uint32_t k = 0; k < out->slots[n]; k++) {
            idx[k] = -1;
            struct lp_descriptor d;
            memcpy(&d, (const uint8_t *)data[n] + k * VP_DESC_STRIDE, sizeof d);
            /* A separate sampler names a captured sampler. Writing one stores
             * only its sampler fields (lvp_UpdateDescriptorSets), so a slot
             * that held a view before -- a mutable descriptor rewritten as a
             * sampler -- keeps that view's function table: it still counts as
             * a sampler. A slot of another kind that passes gets an entry the
             * shader never indexes. */
            const bool view = vp_desc_is_view(vp, &d);
            const bool sampler = d.texture.sampler_index < vp->samplers_cap &&
                                 vp->sampler_valid[d.texture.sampler_index];
            if (p->kind == VP_TEX_PARTNER_SAMPLER ? !view : !sampler)
               continue;
            if (out->count == cap) {
               cap = cap ? cap * 2 : 16;
               gfx_sw_texstate_t *e = realloc(out->entries, cap * sizeof *e);
               if (!e)
                  goto fail;
               out->entries = e;
            }
            const int r = p->kind == VP_TEX_PARTNER_SAMPLER
               ? vp_texstate_from_descs(pipe, vp, &d, &fd, &out->entries[out->count])
               : vp_texstate_from_descs(pipe, vp, &fd, &d, &out->entries[out->count]);
            if (r < 0)
               goto fail;
            if (r > 0)
               idx[k] = (int32_t)out->count++;
         }
      }
   }
   return true;

fail:
   vp_tex_partners_free(out);
   return false;
}

/* Build one blob's slot sideband sources from the descriptor blob the launch
 * will upload. With `want_tex`, each slot the launch does not already relocate
 * that holds a captured view (vp_find_view_desc) gets a heap entry: its texels
 * made resident (once, then reused until the resource is written or destroyed),
 * the sampler its descriptor names by sampler_index, and the LOD clamp/bias and
 * border the descriptor carries. With `want_fmt`, each slot holding an image or
 * texture descriptor (vp_desc_is_view) records its view's VX format. `sampled`,
 * for a blob the shader's texture handles come from, has its sideband uploaded
 * even with no view in it. A texture the device cannot carry fails the whole
 * launch over to llvmpipe rather than sampling garbage. */
static bool
vp_build_tex_heap(struct pipe_context *pipe, struct vp_context *vp,
                  const struct vp_desc *descs, uint32_t num_descs, int cbuf,
                  const uint8_t *blob, uint32_t bytes, bool want_tex, bool want_fmt,
                  bool sampled, struct vp_tex_heap *heap)
{
   STATIC_ASSERT(sizeof(struct lp_descriptor) == VP_DESC_STRIDE);
   uint32_t *slot = NULL;
   gfx_sw_texstate_t *ent = NULL;
   uint32_t *fmts = NULL;
   uint32_t n = 0, cap = 0;
   if (want_fmt) {
      fmts = calloc(DIV_ROUND_UP(bytes, VP_DESC_STRIDE), sizeof *fmts);
      if (!fmts)
         goto fail;
   }

   for (uint32_t off = 0; off + sizeof(struct lp_descriptor) <= bytes;
        off += VP_DESC_STRIDE) {
      struct lp_descriptor d;
      memcpy(&d, blob + off, sizeof d);
      if (fmts && vp_desc_is_view(vp, &d))
         fmts[off / VP_DESC_STRIDE] = vp_desc_image_vx_format(&d);
      if (!want_tex)
         continue;
      bool relocated = false;
      for (uint32_t i = 0; i < num_descs && !relocated; i++)
         relocated = descs[i].offset == off &&
                     (cbuf < 0 || descs[i].cbuf_index == (unsigned)cbuf);
      if (relocated)
         continue;
      gfx_sw_texstate_t entry;
      const int r = vp_texstate_from_descs(pipe, vp, &d, &d, &entry);
      if (r < 0)
         goto fail;
      if (r == 0)
         continue;
      if (n == cap) {
         cap = cap ? cap * 2 : 16;
         uint32_t *ns = realloc(slot, cap * sizeof *ns);
         if (!ns)
            goto fail;
         slot = ns;
         gfx_sw_texstate_t *ne = realloc(ent, cap * sizeof *ne);
         if (!ne)
            goto fail;
         ent = ne;
      }
      ent[n] = entry;
      slot[n] = off;
      n++;
   }
   vp_dbg("vortexpipe: bindless texture heap: %u sampled image(s)", n);
   heap->count = n;
   heap->slot = slot;
   heap->entries = ent;
   heap->formats = fmts;
   heap->sampled = sampled;
   return true;

fail:
   free(slot);
   free(ent);
   free(fmts);
   return false;
}

/* Is `d` an image or texture descriptor -- does it hold the function table of a
 * handle llvmpipe made -- so its view's format may be read through it? */
static bool
vp_desc_is_view(const struct vp_context *vp, const struct lp_descriptor *d)
{
   if (!d->functions)
      return false;
   for (unsigned i = 0; i < vp->n_image_functions; i++)
      if (vp->image_functions[i] == d->functions)
         return true;
   for (unsigned i = 0; i < vp->n_views; i++)
      if (vp->views[i].functions == d->functions)
         return true;
   return false;
}

/* Can the device run a shader against the storage images it reaches through
 * `descs` in the bound blobs? A sparse texture's view must have a tile layout
 * the device addresses and residency it reaches (vp_screen_sparse_view_shape). An image reached through a
 * run-time index is not relocated: its descriptor reaches the device as
 * llvmpipe wrote it, without the residency and tile shape the launch completes
 * a relocated one with, so the blobs such accesses index (`indexed_cbufs`)
 * must hold no sparse storage view. A sampled view whose static state matches
 * a storage view's shares its function table (llvmpipe_register_texture), and
 * the blob does not record which a slot holds, so a sampled sparse texture in
 * an indexed blob is refused as well. */
static bool
vp_storage_images_addressable(struct pipe_screen *screen, const struct vp_context *vp,
                              const struct vp_desc *descs, uint32_t num_descs,
                              uint32_t indexed_cbufs,
                              const void *const data[GFX_FS_DESC_SLOTS],
                              const uint32_t size[GFX_FS_DESC_SLOTS])
{
   struct lp_descriptor d;
   for (uint32_t i = 0; i < num_descs; i++) {
      const unsigned ci = descs[i].cbuf_index;
      if (descs[i].kind != VP_DESC_IMAGE || ci >= GFX_FS_DESC_SLOTS || !data[ci] ||
          descs[i].offset + sizeof d > size[ci])
         continue;
      memcpy(&d, (const uint8_t *)data[ci] + descs[i].offset, sizeof d);
      if (vp_desc_sparse_texture(&d) &&
          vp_screen_sparse_view_shape(screen, &d) == VP_SPARSE_UNADDRESSABLE)
         return false;
   }
   for (unsigned ci = 0; ci < GFX_FS_DESC_SLOTS; ci++) {
      if (!(indexed_cbufs & (1u << ci)) || !data[ci])
         continue;
      for (uint32_t off = 0; off + sizeof d <= size[ci]; off += VP_DESC_STRIDE) {
         memcpy(&d, (const uint8_t *)data[ci] + off, sizeof d);
         bool storage = false;
         for (unsigned k = 0; k < vp->n_image_functions && !storage; k++)
            storage = vp->image_functions[k] == d.functions;
         if (storage && vp_desc_sparse_texture(&d)) {
            mesa_logw("vortexpipe: a sparse image in a run-time-indexed descriptor set has "
                      "no device path");
            return false;
         }
      }
   }
   return true;
}

/* ---- graphics: output-merger state ----------------------- */

static uint32_t
vp_vx_depth_func(unsigned pf)
{
   switch (pf) {
   case PIPE_FUNC_NEVER:    return VX_OM_DEPTH_FUNC_NEVER;
   case PIPE_FUNC_LESS:     return VX_OM_DEPTH_FUNC_LESS;
   case PIPE_FUNC_EQUAL:    return VX_OM_DEPTH_FUNC_EQUAL;
   case PIPE_FUNC_LEQUAL:   return VX_OM_DEPTH_FUNC_LEQUAL;
   case PIPE_FUNC_GREATER:  return VX_OM_DEPTH_FUNC_GREATER;
   case PIPE_FUNC_NOTEQUAL: return VX_OM_DEPTH_FUNC_NOTEQUAL;
   case PIPE_FUNC_GEQUAL:   return VX_OM_DEPTH_FUNC_GEQUAL;
   default:                 return VX_OM_DEPTH_FUNC_ALWAYS;
   }
}

static uint32_t
vp_vx_blend_factor(unsigned bf)
{
   switch (bf) {
   case PIPE_BLENDFACTOR_ZERO:            return VX_OM_BLEND_FUNC_ZERO;
   case PIPE_BLENDFACTOR_ONE:             return VX_OM_BLEND_FUNC_ONE;
   case PIPE_BLENDFACTOR_SRC_COLOR:       return VX_OM_BLEND_FUNC_SRC_RGB;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR:   return VX_OM_BLEND_FUNC_ONE_MINUS_SRC_RGB;
   case PIPE_BLENDFACTOR_DST_COLOR:       return VX_OM_BLEND_FUNC_DST_RGB;
   case PIPE_BLENDFACTOR_INV_DST_COLOR:   return VX_OM_BLEND_FUNC_ONE_MINUS_DST_RGB;
   case PIPE_BLENDFACTOR_SRC_ALPHA:       return VX_OM_BLEND_FUNC_SRC_A;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:   return VX_OM_BLEND_FUNC_ONE_MINUS_SRC_A;
   case PIPE_BLENDFACTOR_DST_ALPHA:       return VX_OM_BLEND_FUNC_DST_A;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:   return VX_OM_BLEND_FUNC_ONE_MINUS_DST_A;
   case PIPE_BLENDFACTOR_CONST_COLOR:     return VX_OM_BLEND_FUNC_CONST_RGB;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR: return VX_OM_BLEND_FUNC_ONE_MINUS_CONST_RGB;
   case PIPE_BLENDFACTOR_CONST_ALPHA:     return VX_OM_BLEND_FUNC_CONST_A;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA: return VX_OM_BLEND_FUNC_ONE_MINUS_CONST_A;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: return VX_OM_BLEND_FUNC_ALPHA_SAT;
   case PIPE_BLENDFACTOR_SRC1_COLOR:      return VX_OM_BLEND_FUNC_SRC1_RGB;
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:  return VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_RGB;
   case PIPE_BLENDFACTOR_SRC1_ALPHA:      return VX_OM_BLEND_FUNC_SRC1_A;
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:  return VX_OM_BLEND_FUNC_ONE_MINUS_SRC1_A;
   default:                               return VX_OM_BLEND_FUNC_ONE;
   }
}

static uint32_t
vp_vx_blend_mode(unsigned bm)
{
   switch (bm) {
   case PIPE_BLEND_SUBTRACT:         return VX_OM_BLEND_MODE_SUB;
   case PIPE_BLEND_REVERSE_SUBTRACT: return VX_OM_BLEND_MODE_REV_SUB;
   case PIPE_BLEND_MIN:              return VX_OM_BLEND_MODE_MIN;
   case PIPE_BLEND_MAX:              return VX_OM_BLEND_MODE_MAX;
   default:                          return VX_OM_BLEND_MODE_ADD;
   }
}

/* Gallium's stencil-op and logic-op enumerations are ordered differently from
 * the VX ones, so both need a real map rather than a cast. */
static uint32_t
vp_vx_stencil_op(unsigned op)
{
   switch (op) {
   case PIPE_STENCIL_OP_ZERO:      return VX_OM_STENCIL_OP_ZERO;
   case PIPE_STENCIL_OP_REPLACE:   return VX_OM_STENCIL_OP_REPLACE;
   case PIPE_STENCIL_OP_INCR:      return VX_OM_STENCIL_OP_INCR;
   case PIPE_STENCIL_OP_DECR:      return VX_OM_STENCIL_OP_DECR;
   case PIPE_STENCIL_OP_INCR_WRAP: return VX_OM_STENCIL_OP_INCR_WRAP;
   case PIPE_STENCIL_OP_DECR_WRAP: return VX_OM_STENCIL_OP_DECR_WRAP;
   case PIPE_STENCIL_OP_INVERT:    return VX_OM_STENCIL_OP_INVERT;
   default:                        return VX_OM_STENCIL_OP_KEEP;
   }
}

static uint32_t
vp_vx_logic_op(unsigned op)
{
   switch (op) {
   case PIPE_LOGICOP_CLEAR:         return VX_OM_LOGIC_OP_CLEAR;
   case PIPE_LOGICOP_NOR:           return VX_OM_LOGIC_OP_NOR;
   case PIPE_LOGICOP_AND_INVERTED:  return VX_OM_LOGIC_OP_AND_INVERTED;
   case PIPE_LOGICOP_COPY_INVERTED: return VX_OM_LOGIC_OP_COPY_INVERTED;
   case PIPE_LOGICOP_AND_REVERSE:   return VX_OM_LOGIC_OP_AND_REVERSE;
   case PIPE_LOGICOP_INVERT:        return VX_OM_LOGIC_OP_INVERT;
   case PIPE_LOGICOP_XOR:           return VX_OM_LOGIC_OP_XOR;
   case PIPE_LOGICOP_NAND:          return VX_OM_LOGIC_OP_NAND;
   case PIPE_LOGICOP_AND:           return VX_OM_LOGIC_OP_AND;
   case PIPE_LOGICOP_EQUIV:         return VX_OM_LOGIC_OP_EQUIV;
   case PIPE_LOGICOP_NOOP:          return VX_OM_LOGIC_OP_NOOP;
   case PIPE_LOGICOP_OR_INVERTED:   return VX_OM_LOGIC_OP_OR_INVERTED;
   case PIPE_LOGICOP_OR_REVERSE:    return VX_OM_LOGIC_OP_OR_REVERSE;
   case PIPE_LOGICOP_OR:            return VX_OM_LOGIC_OP_OR;
   case PIPE_LOGICOP_SET:           return VX_OM_LOGIC_OP_SET;
   default:                         return VX_OM_LOGIC_OP_COPY;
   }
}

/* depth-stencil-alpha state: capture the depth test / func / writemask and the
 * per-face stencil state into a vp_dsa_cso registered under the llvmpipe cso.
 * The alpha test is still deferred (left disabled). create returns llvmpipe's
 * cso so blitter csos made before our hooks pass through. */
static void *
vp_create_dsa_state(struct pipe_context *pipe,
                    const struct pipe_depth_stencil_alpha_state *s)
{
   struct vp_context *vp = vp_reg_get(pipe);
   void *lp_cso = vp->lp_create_dsa_state(pipe, s);

   struct vp_dsa_cso *cso = CALLOC_STRUCT(vp_dsa_cso);
   if (cso) {
      cso->depth_test  = s->depth_enabled;
      cso->depth_write = s->depth_writemask;
      cso->depth_func  = vp_vx_depth_func(s->depth_func);
      for (unsigned f = 0; f < 2; f++) {
         /* A single-sided pipeline leaves stencil[1] disabled, in which case
          * both faces take the front state -- the hardware always selects by
          * face, so the back half cannot be left at whatever a previous draw
          * programmed. */
         const struct pipe_stencil_state *st =
            (f == 1 && !s->stencil[1].enabled) ? &s->stencil[0] : &s->stencil[f];
         /* Both models derive "stencil is live" from func + the two depth-side
          * ops rather than from an enable bit, so a disabled face has to read
          * back as ALWAYS/KEEP or it would force a depth read per fragment. */
         cso->stencil_func[f]      = st->enabled ? vp_vx_depth_func(st->func)
                                                 : VX_OM_DEPTH_FUNC_ALWAYS;
         cso->stencil_fail[f]      = st->enabled ? vp_vx_stencil_op(st->fail_op)
                                                 : VX_OM_STENCIL_OP_KEEP;
         cso->stencil_zfail[f]     = st->enabled ? vp_vx_stencil_op(st->zfail_op)
                                                 : VX_OM_STENCIL_OP_KEEP;
         cso->stencil_zpass[f]     = st->enabled ? vp_vx_stencil_op(st->zpass_op)
                                                 : VX_OM_STENCIL_OP_KEEP;
         cso->stencil_mask[f]      = st->valuemask;
         cso->stencil_writemask[f] = st->enabled ? st->writemask : 0u;
      }
      vp_reg_put(lp_cso, cso);
   }
   return lp_cso;
}

static void
vp_bind_dsa_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->cur_dsa = p ? vp_reg_get(p) : NULL;   /* NULL for blitter csos */
   vp->lp_bind_dsa_state(pipe, p);
   if (vp->cur_dsa)
      vp_dbg("vortexpipe: OM depth test=%d func=%u write=%d",
             vp->cur_dsa->depth_test, vp->cur_dsa->depth_func,
             vp->cur_dsa->depth_write);
}

static void
vp_delete_dsa_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp  = vp_reg_get(pipe);
   struct vp_dsa_cso *cso = p ? vp_reg_get(p) : NULL;
   if (cso) {
      if (vp->cur_dsa == cso)
         vp->cur_dsa = NULL;
      vp_reg_del(p);
      FREE(cso);
   }
   vp->lp_delete_dsa_state(pipe, p);
}

/* blend state: capture render-target 0's blend equation / factors and
 * the colour write mask, translated to the packed OM DCR words. */
static void *
vp_create_blend_state(struct pipe_context *pipe,
                      const struct pipe_blend_state *s)
{
   struct vp_context *vp = vp_reg_get(pipe);
   void *lp_cso = vp->lp_create_blend_state(pipe, s);

   struct vp_blend_cso *cso = CALLOC_STRUCT(vp_blend_cso);
   if (cso) {
      const struct pipe_rt_blend_state *rt = &s->rt[0];
      cso->ms_flags = (s->alpha_to_coverage ? VP_FS_MS_A2C : 0u) |
                      (s->alpha_to_one ? VP_FS_MS_A2ONE : 0u);
      cso->blend_enable = rt->blend_enable;
      cso->colormask    = rt->colormask;
      cso->logic_op       = s->logicop_enable ? vp_vx_logic_op(s->logicop_func)
                                              : VX_OM_LOGIC_OP_COPY;
      if (s->logicop_enable) {
         /* A logic op is a blend *mode*, not a flag beside one: the merger
          * reaches its logic path only through this mode, and the factors are
          * unused there. It also supersedes blending, which Vulkan specifies
          * as disabled whenever a logic op is active. */
         cso->blend_mode = (VX_OM_BLEND_MODE_LOGICOP << 16)
                         | (VX_OM_BLEND_MODE_LOGICOP << 0);
         cso->blend_func =
            (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16) |
            (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
      } else if (rt->blend_enable) {
         /* Low half is the RGB equation, high half the alpha one; they are
          * independent state and the models read them separately. */
         cso->blend_mode = (vp_vx_blend_mode(rt->alpha_func) << 16)
                         | (vp_vx_blend_mode(rt->rgb_func)   << 0);
         cso->blend_func =
            (vp_vx_blend_factor(rt->alpha_dst_factor) << 24) |
            (vp_vx_blend_factor(rt->rgb_dst_factor)   << 16) |
            (vp_vx_blend_factor(rt->alpha_src_factor) << 8)  |
            (vp_vx_blend_factor(rt->rgb_src_factor)   << 0);
      } else {
         /* passthrough: dst = src*ONE + dst*ZERO */
         cso->blend_mode = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
         cso->blend_func =
            (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16) |
            (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
      }
      /* Per-attachment blend/write-mask. With independent blend off,
       * every attachment uses RT0's equation (Vulkan default); with it on, each
       * carries its own. Slot 0 always equals the scalar fields above. */
      for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
         const struct pipe_rt_blend_state *r =
            s->independent_blend_enable ? &s->rt[i] : &s->rt[0];
         cso->rt_colormask[i] = r->colormask;
         if (s->logicop_enable) {
            /* Vulkan applies a logic op to every attachment, and it supersedes
             * blending on each; the scalar fields above take the same path. */
            cso->rt_blend_mode[i] = (VX_OM_BLEND_MODE_LOGICOP << 16)
                                  | (VX_OM_BLEND_MODE_LOGICOP << 0);
            cso->rt_blend_func[i] =
               (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16) |
               (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
         } else if (r->blend_enable) {
            cso->rt_blend_mask |= (uint8_t)(1u << i);
            cso->uses_src1 |= util_blend_factor_is_dual_src(r->rgb_src_factor) ||
                              util_blend_factor_is_dual_src(r->alpha_src_factor) ||
                              util_blend_factor_is_dual_src(r->rgb_dst_factor) ||
                              util_blend_factor_is_dual_src(r->alpha_dst_factor);
            cso->rt_blend_mode[i] = (vp_vx_blend_mode(r->alpha_func) << 16)
                                  | (vp_vx_blend_mode(r->rgb_func)   << 0);
            cso->rt_blend_func[i] =
               (vp_vx_blend_factor(r->alpha_dst_factor) << 24) |
               (vp_vx_blend_factor(r->rgb_dst_factor)   << 16) |
               (vp_vx_blend_factor(r->alpha_src_factor) << 8)  |
               (vp_vx_blend_factor(r->rgb_src_factor)   << 0);
         } else {
            cso->rt_blend_mode[i] = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
            cso->rt_blend_func[i] =
               (VX_OM_BLEND_FUNC_ZERO << 24) | (VX_OM_BLEND_FUNC_ZERO << 16) |
               (VX_OM_BLEND_FUNC_ONE  << 8)  | (VX_OM_BLEND_FUNC_ONE  << 0);
         }
      }
      vp_reg_put(lp_cso, cso);
   }
   return lp_cso;
}

static void
vp_bind_blend_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->cur_blend = p ? vp_reg_get(p) : NULL;   /* NULL for blitter csos */
   vp->lp_bind_blend_state(pipe, p);
   if (vp->cur_blend)
      vp_dbg("vortexpipe: OM blend enable=%d mode=%#x func=%#x mask=%#x",
             vp->cur_blend->blend_enable, vp->cur_blend->blend_mode,
             vp->cur_blend->blend_func, vp->cur_blend->colormask);
}

static void
vp_delete_blend_state(struct pipe_context *pipe, void *p)
{
   struct vp_context   *vp  = vp_reg_get(pipe);
   struct vp_blend_cso *cso = p ? vp_reg_get(p) : NULL;
   if (cso) {
      if (vp->cur_blend == cso)
         vp->cur_blend = NULL;
      vp_reg_del(p);
      FREE(cso);
   }
   vp->lp_delete_blend_state(pipe, p);
}

/* Stencil reference and blend constant are dynamic state, delivered outside the
 * depth-stencil and blend CSOs, so they need their own hooks: without these the
 * stencil compare would always use ref 0 and a constant-colour blend factor
 * would always operate on black. */
static void
vp_set_stencil_ref(struct pipe_context *pipe, const struct pipe_stencil_ref ref)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->cur_stencil_ref[0] = ref.ref_value[0];
   vp->cur_stencil_ref[1] = ref.ref_value[1];
   vp->lp_set_stencil_ref(pipe, ref);
}

/* The pipeline's sample mask, which the fragment kernel folds into every
 * fragment's coverage (GFX_FS_ARG_SMASK). */
static void
vp_set_sample_mask(struct pipe_context *pipe, unsigned sample_mask)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->sample_mask = sample_mask;
   vp->lp_set_sample_mask(pipe, sample_mask);
}

/* Sample shading: more than one sample per pixel shaded makes the fragment
 * variant run once per sample (VP_FS_MS_SAMPLE_RATE). */
static void
vp_set_min_samples(struct pipe_context *pipe, unsigned min_samples)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->min_samples = min_samples;
   if (vp->lp_set_min_samples)
      vp->lp_set_min_samples(pipe, min_samples);
}

static void
vp_set_blend_color(struct pipe_context *pipe,
                   const struct pipe_blend_color *color)
{
   struct vp_context *vp = vp_reg_get(pipe);
   float c[4];
   memcpy(vp->cur_blend_colorf, color->color, sizeof vp->cur_blend_colorf);
   for (unsigned i = 0; i < 4; i++) {
      float f = color->color[i];
      c[i] = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
   }
   /* Same channel order as the fragment shader's packed colour: red in the
    * low byte, alpha in the high one. */
   vp->cur_blend_color = ((uint32_t)(c[3] * 255.0f + 0.5f) << 24)
                       | ((uint32_t)(c[2] * 255.0f + 0.5f) << 16)
                       | ((uint32_t)(c[1] * 255.0f + 0.5f) << 8)
                       |  (uint32_t)(c[0] * 255.0f + 0.5f);
   vp->lp_set_blend_color(pipe, color);
}

/* The output merger's write-mask and blend constant are expressed in the same
 * channel order the fragment shader packs, so both follow the attachment: for a
 * blue-first target red and blue exchange places and green and alpha stay put.
 * Applied here, at the point the OM state is built, so the byte-lane expansion
 * and the DCR writes downstream stay a plain mechanical widening of whatever
 * order they are handed. */
static uint32_t
vp_om_colormask_order(uint32_t mask, bool bgra)
{
   if (!bgra) {
      return mask;
   }
   return (mask & 0xau) | ((mask >> 2) & 0x1u) | ((mask & 0x1u) << 2);
}

static uint32_t
vp_om_color_order(uint32_t color, bool bgra)
{
   if (!bgra) {
      return color;
   }
   return (color & 0xff00ff00u) | ((color >> 16) & 0x000000ffu)
        | ((color & 0x000000ffu) << 16);
}

/* ---- graphics: rasterizer state (face cull) ------------------------ *
 * The device front end culls by the signed-area sign of each triangle
 * in screen space (gfx_setup.h EdgeEquation), so vortexpipe captures the
 * face-cull mode + front-face winding here and hands the pair to the
 * draw as a device SETUP_CULL_* mode. Registered under the llvmpipe cso
 * like the depth/blend csos, so blitter csos made before our hooks armed
 * pass straight through (cur_rast == NULL -> two-sided default). */
static void *
vp_create_rasterizer_state(struct pipe_context *pipe,
                           const struct pipe_rasterizer_state *s)
{
   struct vp_context *vp = vp_reg_get(pipe);
   void *lp_cso = vp->lp_create_rasterizer_state(pipe, s);

   struct vp_rast_cso *cso = CALLOC_STRUCT(vp_rast_cso);
   if (cso) {
      cso->cull_face = s->cull_face;
      cso->front_ccw = s->front_ccw;
      cso->scissor   = s->scissor;
      cso->clip_halfz         = s->clip_halfz;
      cso->depth_clamp        = s->depth_clamp;
      cso->depth_clip_near    = s->depth_clip_near;
      cso->depth_clip_far     = s->depth_clip_far;
      cso->flatshade_first    = s->flatshade_first;
      cso->rasterizer_discard = s->rasterizer_discard;
      cso->offset_tri         = s->offset_tri;
      cso->offset_units       = s->offset_units;
      cso->offset_scale       = s->offset_scale;
      cso->offset_clamp       = s->offset_clamp;
      cso->fill_front         = s->fill_front;
      cso->fill_back          = s->fill_back;
      cso->line_rectangular   = s->line_rectangular;
      cso->line_smooth        = s->line_smooth;
      cso->multisample        = s->multisample;
      cso->line_stipple_enable = s->line_stipple_enable;
      cso->line_stipple_factor = s->line_stipple_factor;
      cso->line_stipple_pattern = s->line_stipple_pattern;
      cso->line_width         = s->line_width;
      cso->point_size         = s->point_size;
      vp_reg_put(lp_cso, cso);
   }
   return lp_cso;
}

static void
vp_bind_rasterizer_state(struct pipe_context *pipe, void *p)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->cur_rast = p ? vp_reg_get(p) : NULL;   /* NULL for blitter csos */
   vp->lp_bind_rasterizer_state(pipe, p);
   if (vp->cur_rast)
      vp_dbg("vortexpipe: raster cull_face=%u front_ccw=%d",
             vp->cur_rast->cull_face, vp->cur_rast->front_ccw);
}

static void
vp_delete_rasterizer_state(struct pipe_context *pipe, void *p)
{
   struct vp_context  *vp  = vp_reg_get(pipe);
   struct vp_rast_cso *cso = p ? vp_reg_get(p) : NULL;
   if (cso) {
      /* cur_rast is a raw non-owning pointer. Gallium unbinds a state before
       * deleting it, so cur_rast should never still reference cso here; clear it
       * defensively (and log) so a stale binding can never dangle into a freed
       * cso on the draw path. */
      if (vp->cur_rast == cso) {
         vp_dbg("vortexpipe: deleting still-bound rasterizer cso %p", (void *)cso);
         vp->cur_rast = NULL;
      }
      vp_reg_del(p);
      FREE(cso);
   }
   vp->lp_delete_rasterizer_state(pipe, p);
}

/* ---- graphics: viewport state ------------------------------------- *
 * The device front end applies the viewport transform itself (perspective
 * divide + scale/bias in gfx_setup.h ClipToScreen/ClipToHDC), so vortexpipe
 * must carry the app's bound VkViewport through — otherwise the front end's
 * hardwired full-fb y-down transform ignores a negative-height (y-flip) or
 * offset/scaled viewport and mirrors / mis-places the triangle, which also
 * flips the signed-area sign the face cull reads. Gallium already reduces the
 * VkViewport to window-space scale/translate here; every slot is captured and
 * the draw's table built from them.
 *
 * A call from slot 0 binds the whole array (lavapipe rebinds a pipeline's
 * viewports so), so it also drops the slots past it: a later pipeline with fewer
 * viewports must not inherit an earlier one's, which an out-of-range
 * gl_ViewportIndex would otherwise select instead of slot 0. */
static void
vp_set_viewport_states(struct pipe_context *pipe, unsigned start_slot,
                       unsigned num_viewports,
                       const struct pipe_viewport_state *vps)
{
   struct vp_context *vp = vp_reg_get(pipe);
   if (start_slot == 0) {
      vp->vp_count = MIN2(num_viewports, PIPE_MAX_VIEWPORTS);
      vp->vp_valid &= BITFIELD_MASK(vp->vp_count);
   }
   for (unsigned i = 0; vps && i < num_viewports && start_slot + i < PIPE_MAX_VIEWPORTS; i++) {
      vp->vp_state[start_slot + i] = vps[i];
      vp->vp_valid |= 1u << (start_slot + i);
      vp->vp_count = MAX2(vp->vp_count, start_slot + i + 1);
      vp_dbg("vortexpipe: viewport %u scale=(%g,%g) translate=(%g,%g)", start_slot + i,
             vps[i].scale[0], vps[i].scale[1], vps[i].translate[0], vps[i].translate[1]);
   }
   vp->lp_set_viewport_states(pipe, start_slot, num_viewports, vps);
}

/* The app's scissor rect. The device already bounds its coverage walk by the
 * viewport's screen rect, but Vulkan lets a draw bind a scissor strictly
 * inside that viewport and every fragment outside it must be discarded, so the
 * two rectangles are intersected at draw time. Gallium hands the rect over
 * already in window space with a non-zero origin, which is the case an
 * extent-only encoding gets wrong. */
static void
vp_set_scissor_states(struct pipe_context *pipe, unsigned start_slot,
                      unsigned num_scissors,
                      const struct pipe_scissor_state *scs)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* As for the viewports, a call from slot 0 binds the whole array. */
   if (start_slot == 0)
      vp->sc_valid &= BITFIELD_MASK(MIN2(num_scissors, PIPE_MAX_VIEWPORTS));
   for (unsigned i = 0; scs && i < num_scissors && start_slot + i < PIPE_MAX_VIEWPORTS; i++) {
      vp->sc_state[start_slot + i] = scs[i];
      vp->sc_valid |= 1u << (start_slot + i);
      vp_dbg("vortexpipe: scissor %u [%u,%u)x[%u,%u)", start_slot + i,
             scs[i].minx, scs[i].maxx, scs[i].miny, scs[i].maxy);
   }
   vp->lp_set_scissor_states(pipe, start_slot, num_scissors, scs);
}

/* Translate the bound Gallium rasterizer state to the device SETUP_CULL_*
 * face-cull mode. The device culls by facing, which setup derives from the sign
 * of the triangle's area in screen space and the front-face winding
 * (vp_front_face). PIPE_FACE_FRONT_AND_BACK (cull everything) is handled by the
 * caller. */
static uint32_t
vp_cull_mode(const struct vp_rast_cso *r)
{
   if (!r || r->cull_face == PIPE_FACE_NONE)
      return SETUP_CULL_NONE;
   return (r->cull_face == PIPE_FACE_BACK) ? SETUP_CULL_BACK : SETUP_CULL_FRONT;
}

/* The device front-face winding. Setup takes the area in y-down screen space,
 * after the app's viewport transform (so a negative-height viewport already
 * flips it), and Vulkan's area is the negative of that, so a counter-clockwise
 * front face is the negative-area winding. A draw without a rasterizer state
 * (the blitter's) is two-sided and has no use for facing. */
static uint32_t
vp_front_face(const struct vp_rast_cso *r)
{
   return (!r || r->front_ccw) ? SETUP_FRONT_NEGATIVE : SETUP_FRONT_POSITIVE;
}

/* A window depth as a raw depth-plane value (Q7.24), saturated to int32. */
static int32_t
vp_zraw(double z)
{
   const double v = z * 16777216.0;
   if (v <= (double)INT32_MIN)
      return INT32_MIN;
   if (v >= (double)INT32_MAX)
      return INT32_MAX;
   return (int32_t)lround(v);
}

/* A polygon fill mode as setup takes it. */
static uint32_t
vp_poly_mode(unsigned fill)
{
   return fill == PIPE_POLYGON_MODE_LINE  ? SETUP_POLY_LINE
        : fill == PIPE_POLYGON_MODE_POINT ? SETUP_POLY_POINT
        : SETUP_POLY_FILL;
}

/* A topology whose primitives carry adjacent vertices. */
static bool
vp_prim_adjacency(enum mesa_prim mode)
{
   return mode == MESA_PRIM_LINES_ADJACENCY || mode == MESA_PRIM_LINE_STRIP_ADJACENCY ||
          mode == MESA_PRIM_TRIANGLES_ADJACENCY || mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
}

/* The primitive a draw's (list-expanded) vertices make: lines and points as
 * themselves, and triangles in a non-fill polygon mode as one primitive per edge
 * or vertex. */
static uint32_t
vp_prim_type(const struct vp_rast_cso *r, enum mesa_prim mode)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return SETUP_PRIM_POINT;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return SETUP_PRIM_LINE;
   default:
      if (r && (vp_poly_mode(r->fill_front) != SETUP_POLY_FILL ||
                vp_poly_mode(r->fill_back) != SETUP_POLY_FILL))
         return SETUP_PRIM_POLYGON;
      return SETUP_PRIM_TRIANGLE;
   }
}

/* The draw's rasterizer state as setup and the fragment wrapper take it. A draw
 * without a rasterizer state (the blitter's) clips like Vulkan's default. */
/* The fragment stage's depth bounds for a viewport mapping onto [zmin, zmax]; an
 * inverted range runs high to low. The kill bounds carry a few LSBs of slack, so
 * geometry on a clip plane is not lost to the rounding of the interpolated
 * plane. A range of one value maps every depth there, which no window-depth test
 * can clip: setup then interpolates the plane over [0, 1] instead, the clip tests
 * that, and the clamp moves every fragment to the one depth. */
static void
vp_zbounds_make(float zmin, float zmax, bool clip_near, bool clip_far, bool clamp,
                struct vp_zbounds *b)
{
   const int32_t slack = 16;
   if (zmin == zmax) {
      b->zkill_lo  = clip_near ? vp_zraw(0.0) - slack : INT32_MIN;
      b->zkill_hi  = clip_far  ? vp_zraw(1.0) + slack : INT32_MAX;
      b->zclamp_lo = b->zclamp_hi = vp_zraw(zmin);
      b->zclampf_lo = b->zclampf_hi = zmin;
   } else {
      const double zlo = MIN2(zmin, zmax), zhi = MAX2(zmin, zmax);
      b->zkill_lo  = clip_near ? vp_zraw(zlo) - slack : INT32_MIN;
      b->zkill_hi  = clip_far  ? vp_zraw(zhi) + slack : INT32_MAX;
      b->zclamp_lo = clamp ? vp_zraw(zlo) : INT32_MIN;
      b->zclamp_hi = clamp ? vp_zraw(zhi) : INT32_MAX;
      b->zclampf_lo = clamp ? (float)zlo : -INFINITY;
      b->zclampf_hi = clamp ? (float)zhi : INFINITY;
   }
}

/* The query counters a device draw counts into, 0 while none counts. */
static uint64_t
vp_draw_query_block(const struct vp_context *vp)
{
   return (!vp->queries_disabled && vp->n_open_counting_queries > vp->n_open_cpu_queries)
        ? vp->query_block_dev : 0u;
}

/* `zmin`/`zmax` are the depth ranges of the draw's `slots` viewports. */
static struct vp_rast_state
vp_rast_state_make(const struct vp_context *vp, uint32_t cull_mode,
                   const float *zmin, const float *zmax, unsigned slots,
                   enum mesa_prim mode, float point_size_max)
{
   const struct vp_rast_cso *r = vp->cur_rast;
   struct vp_rast_state rs = { 0 };
   rs.prim_type  = vp_prim_type(r, mode);
   rs.adjacency  = vp_prim_adjacency(mode);
   /* Smooth lines fade into alpha single-sampled only; with samples, sample
    * coverage antialiases them as rectangles, as llvmpipe draws them. */
   const bool smooth = r && r->line_smooth && !r->multisample;
   rs.line_mode  = (r && !r->line_rectangular) ? SETUP_LINE_BRESENHAM
                 : smooth ? SETUP_LINE_SMOOTH : SETUP_LINE_RECT;
   rs.poly_front = r ? vp_poly_mode(r->fill_front) : SETUP_POLY_FILL;
   rs.poly_back  = r ? vp_poly_mode(r->fill_back) : SETUP_POLY_FILL;
   rs.line_width = (r && r->line_width > 0.0f) ? r->line_width : 1.0f;
   rs.point_size = (r && r->point_size > 0.0f) ? r->point_size : 1.0f;
   rs.point_size_max = point_size_max;
   /* Line state applies where lines are drawn: a polygon drawn as points
    * ignores it. */
   const bool lines = rs.prim_type == SETUP_PRIM_LINE ||
                      (rs.prim_type == SETUP_PRIM_POLYGON &&
                       (rs.poly_front == SETUP_POLY_LINE || rs.poly_back == SETUP_POLY_LINE));
   rs.rast = GFX_FS_RAST_PACK(0, 0, lines && rs.line_mode == SETUP_LINE_SMOOTH);
   /* Rasterization without multisampling covers a pixel's samples together,
    * by its centre; the fragment stage applies it on a multisample target. */
   if (r && !r->multisample)
      rs.rast |= GFX_FS_RAST_CENTRE;
   rs.sample_mask = vp->sample_mask;
   rs.query_block = vp_draw_query_block(vp);
   rs.occ_count = !vp->queries_disabled && vp->n_open_occlusion > 0;
   if (r && r->line_stipple_enable && lines) {
      rs.rast |= GFX_FS_RAST_PACK(r->line_stipple_pattern, r->line_stipple_factor + 1, false);
      /* A strip's segments carry the counter on, restarting where primitive
       * restart begins a new run. */
      rs.stipple_strip = mode == MESA_PRIM_LINE_STRIP || mode == MESA_PRIM_LINE_STRIP_ADJACENCY;
   }
   rs.cull_mode  = cull_mode;
   rs.front_face = vp_front_face(r);
   rs.halfz      = !r || r->clip_halfz;
   const bool clip_near = !r || r->depth_clip_near;
   const bool clip_far  = !r || r->depth_clip_far;
   const bool clamp     = r && r->depth_clamp;
   /* Setup clips the near plane geometrically only when it clips at all; past
    * it only w > 0 is required. */
   rs.near_clip_off = !clip_near;
   rs.provoke     = (r && !r->flatshade_first) ? 2u : 0u;

   /* Each viewport clips and clamps against its own depth range. One table entry
    * per viewport is uploaded only when the ranges differ; otherwise viewport 0's
    * bounds are the draw's. */
   vp_zbounds_make(zmin[0], zmax[0], clip_near, clip_far, clamp, &rs.z);
   rs.zslots = 0;
   for (unsigned i = 1; i < slots; i++) {
      if (zmin[i] != zmin[0] || zmax[i] != zmax[0]) {
         rs.zslots = slots;
         break;
      }
   }
   for (unsigned i = 0; i < rs.zslots; i++)
      vp_zbounds_make(zmin[i], zmax[i], clip_near, clip_far, clamp, &rs.zslot[i]);

   /* Depth bias, scaled as llvmpipe scales it: a UNORM depth folds its minimum
    * resolvable difference in here, a float depth has setup derive it per
    * primitive. */
   if (r && r->offset_tri && (r->offset_units != 0.0f || r->offset_scale != 0.0f)) {
      const enum pipe_format zf = vp->fb_depth ? vp->fb_depth->format : PIPE_FORMAT_NONE;
      const struct util_format_description *zd = util_format_description(zf);
      rs.depth_bias.enable      = 1u;
      rs.depth_bias.float_depth = zd && util_format_has_depth(zd) &&
                                  zd->channel[zd->swizzle[0]].type == UTIL_FORMAT_TYPE_FLOAT;
      rs.depth_bias.constant = rs.depth_bias.float_depth
         ? r->offset_units
         : (float)(r->offset_units * (zd ? util_get_depth_format_mrd(zd) : 0.0) * 2.0);
      rs.depth_bias.slope = r->offset_scale;
      rs.depth_bias.clamp = r->offset_clamp;
   }
   return rs;
}

/* A passthrough vertex shader: copies N input attributes straight to
 * the matching output slots. vortexpipe runs the real VS on Vortex,
 * then draws the transformed vertices through this trivial VS so
 * llvmpipe's draw module still does clip / viewport / rasterization.
 * Built once and cached on the context. */
static void *
vp_get_passthrough_vs(struct vp_context *vp, struct pipe_context *pipe,
                      const struct vp_vs_layout *layout)
{
   if (vp->passthrough_vs)
      return vp->passthrough_vs;

   const struct nir_shader_compiler_options *opts =
      pipe->screen->get_compiler_options(pipe->screen, PIPE_SHADER_IR_NIR,
                                         PIPE_SHADER_VERTEX);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, opts,
                                                  "vp_passthrough_vs");

   /* One attribute per record slot, re-emitted at the location it holds. */
   unsigned n = layout->nslots;
   for (unsigned i = 0; i < n; i++) {
      if (i > 0 && layout->slot_loc[i] < 0)
         continue;
      nir_variable *iv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec4_type(), "vp_in");
      iv->data.location = VERT_ATTRIB_GENERIC0 + i;
      iv->data.driver_location = i;

      nir_variable *ov = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_vec4_type(), "vp_out");
      ov->data.location = (i == 0) ? VARYING_SLOT_POS : layout->slot_loc[i];
      ov->data.driver_location = i;

      nir_store_var(&b, ov, nir_load_var(&b, iv), 0xf);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state pss = { 0 };
   pss.type   = PIPE_SHADER_IR_NIR;
   pss.ir.nir = b.shader;
   vp->passthrough_vs = vp->lp_create_vs_state(pipe, &pss);
   return vp->passthrough_vs;
}

/* Vertex-elements describing the Vortex VS output record: one padded
 * vec4 per slot (gl_Position, then the varyings). Cached. */
static void *
vp_get_velems(struct vp_context *vp, struct pipe_context *pipe,
              const struct vp_vs_layout *layout)
{
   if (vp->velems)
      return vp->velems;

   unsigned n = layout->nslots;
   struct pipe_vertex_element ve[VP_VS_MAX_SLOTS];
   memset(ve, 0, sizeof ve);
   for (unsigned i = 0; i < n; i++) {
      ve[i].src_offset         = i * 16u;
      ve[i].vertex_buffer_index = 0;
      ve[i].src_format         = PIPE_FORMAT_R32G32B32A32_FLOAT;
      ve[i].src_stride         = layout->stride;
   }
   vp->velems = pipe->create_vertex_elements_state(pipe, n, ve);
   return vp->velems;
}

/* Fallback: draw the Vortex-transformed vertices through a
 * passthrough VS so llvmpipe does clip / raster / fragment / OM. */
static bool
vp_draw_passthrough(struct vp_context *vp, struct pipe_context *pipe,
                    const struct pipe_draw_info *info, unsigned drawid_offset,
                    void *xverts, uint32_t count)
{
   void *pvs    = vp_get_passthrough_vs(vp, pipe, &vp->cur_vs->vs_layout);
   void *velems = pvs ? vp_get_velems(vp, pipe, &vp->cur_vs->vs_layout) : NULL;
   if (!velems)
      return false;

   struct pipe_vertex_buffer vb = { 0 };
   vb.is_user_buffer = true;
   vb.buffer.user    = xverts;
   vp->lp_bind_vs_state(pipe, pvs);
   pipe->bind_vertex_elements_state(pipe, velems);
   pipe->set_vertex_buffers(pipe, 1, &vb);

   struct pipe_draw_start_count_bias d = {
      .start = 0, .count = count, .index_bias = 0,
   };
   vp->lp_pending = true;
   vp->lp_draw_vbo(pipe, info, drawid_offset, NULL, &d, 1);
   vp->lp_bind_vs_state(pipe, vp->cur_vs->lp_cso);   /* restore the app VS */
   return true;
}

/* Fill `vin` with the bound vertex-buffer geometry so the VS kernel can fetch
 * per-vertex attributes, across one or more distinct resource-backed vertex
 * buffers. Returns false (the draw then falls back to llvmpipe) for user buffers
 * or more distinct buffers than the table holds. On success `xfers[0..num_bufs)`
 * hold the buffer mappings the caller unmaps via vp_unmap_vertex_input. */
static bool
vp_gather_vertex_input(struct pipe_context *pipe, struct vp_context *vp,
                       const struct pipe_draw_start_count_bias *draws,
                       bool indexed,
                       struct vp_vertex_input *vin,
                       struct pipe_transfer *xfers[VP_MAX_VERTEX_ATTRIBS])
{
   struct vp_velems_cso *ve = vp->cur_velems;
   if (!ve || ve->num == 0 || ve->num > VP_MAX_VERTEX_ATTRIBS || vp->num_vbufs == 0)
      return false;

   /* Collect the distinct vertex-buffer resources the attributes reference. An
    * app may bind one buffer per attribute (e.g. deqp's separate position /
    * texcoord / ... bindings into distinct buffers) or share one buffer across
    * several bindings; each distinct resource is uploaded once and every
    * attribute records which one it fetches from. */
   struct pipe_resource *res_list[VP_MAX_VERTEX_ATTRIBS];
   unsigned nbufs = 0;
   for (unsigned i = 0; i < ve->num; i++) {
      unsigned bi = ve->buffer_index[i];
      if (bi >= vp->num_vbufs || vp->vbufs[bi].is_user_buffer ||
          !vp->vbufs[bi].buffer.resource)
         return false;
      struct pipe_resource *res = vp->vbufs[bi].buffer.resource;
      unsigned bufidx = nbufs;
      for (unsigned j = 0; j < nbufs; j++)
         if (res_list[j] == res) { bufidx = j; break; }
      if (bufidx == nbufs) {
         if (nbufs >= VP_MAX_VERTEX_ATTRIBS)
            return false;   /* more distinct buffers than the table holds */
         res_list[nbufs++] = res;
      }
      /* the velems index is the VS input driver_location. attr_offset is the
       * attribute's byte offset within its own buffer: this binding's
       * buffer_offset + the attribute's src_offset. Fold the draw's first-vertex
       * offset in ONLY for a non-indexed draw, where the device VS's vid is the
       * 0-based draw position; for an INDEXED draw the vid is the index value
       * (already the absolute vertex) and draws[0].start offsets the INDEX buffer
       * (the input assembly's first index), so folding it here too would
       * double-offset. */
      /* An instance-rate attribute ignores draws[0].start entirely -- it is
       * indexed by instance, not by draw position -- so the per-vertex start
       * fold must not apply to it. The fold is done in 64 bits: a large first
       * vertex must land past the buffer, where the limit makes every fetch
       * read zeros, not wrap back into it. */
      vin->attr_divisor[i] = ve->instance_divisor[i];
      const uint64_t offset = (uint64_t)vp->vbufs[bi].buffer_offset + ve->src_offset[i]
         + ((indexed || vin->attr_divisor[i]) ? 0u
                                              : (uint64_t)draws[0].start * ve->src_stride[i]);
      vin->attr_loc[i]    = i;
      vin->attr_buf[i]    = bufidx;
      vin->attr_offset[i] = (uint32_t)offset;
      vin->attr_stride[i] = ve->src_stride[i];
      vin->attr_limit[i]  = vp_attr_limit(res->width0, offset, vin->attr_stride[i],
         util_format_get_blocksize((enum pipe_format)ve->src_format[i]));
   }

   /* Map each distinct resource; unmap what we mapped if any map fails. */
   for (unsigned j = 0; j < nbufs; j++) {
      void *map = pipe_buffer_map(pipe, res_list[j], PIPE_MAP_READ, &xfers[j]);
      if (!map) {
         for (unsigned k = 0; k < j; k++)
            pipe_buffer_unmap(pipe, xfers[k]);
         return false;
      }
      vin->buf_data[j] = map;
      vin->buf_size[j] = res_list[j]->width0;
   }
   vin->num_bufs  = nbufs;
   vin->num_attrs = ve->num;
   vp_dbg("vortexpipe: vertex-input: %u attrs across %u buffer(s)",
          vin->num_attrs, vin->num_bufs);
   return true;
}

/* Unmap the transfers a successful vp_gather_vertex_input opened (one per
 * distinct bound buffer). A no-op when nothing was gathered (num_bufs == 0). */
static void
vp_unmap_vertex_input(struct pipe_context *pipe,
                      struct pipe_transfer *xfers[VP_MAX_VERTEX_ATTRIBS], unsigned num_bufs)
{
   for (unsigned j = 0; j < num_bufs; j++)
      if (xfers[j]) pipe_buffer_unmap(pipe, xfers[j]);
}

/* Vertices per primitive of a topology the device path draws. */
static unsigned
vp_prim_verts(enum mesa_prim mode)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return 1u;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
      return 2u;
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return 4u;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return 6u;
   default:
      return 3u;
   }
}

/* Vertices per primitive of a draw: a patch has the bound patch size. */
static unsigned
vp_draw_prim_verts(const struct vp_context *vp, enum mesa_prim mode)
{
   return mode == MESA_PRIM_PATCHES ? MAX2(vp->patch_vertices, 1u) : vp_prim_verts(mode);
}

/* Vertices of a primitive's own, without the adjacent ones it carries. */
static unsigned
vp_prim_own_verts(enum mesa_prim mode)
{
   const unsigned n = vp_prim_verts(mode);
   return vp_prim_adjacency(mode) ? n / 2u : n;
}


/* A draw's input assembly as the device takes it: the topology, and for an
 * indexed draw the application's index buffer, which the device reads where
 * it lives -- mapped here only for where that is, and kept mapped in *xfer for
 * the draw. `vertices` is the draw's count trimmed to whole primitives, which
 * a restart index does not apply to: its runs are what is trimmed. The
 * primitive count is the topology's closed form; a restart index can only
 * lower it, to a count the device finds. False when the index buffer cannot be
 * mapped. */
static bool
vp_ia_make(struct pipe_context *pipe, const struct vp_context *vp,
           const struct pipe_draw_info *info, const struct pipe_draw_start_count_bias *draw,
           unsigned vertices, struct vp_ia_params *ia, struct pipe_transfer **xfer)
{
   memset(ia, 0, sizeof *ia);
   *xfer = NULL;
   const unsigned isz = info->index_size;
   const bool indexed = isz == 1 || isz == 2 || isz == 4;
   ia->restart = indexed && info->primitive_restart;
   ia->count   = ia->restart ? draw->count : vertices;
   if (indexed) {
      if (info->has_user_indices) {
         /* No allocation holds it: the draw copies the indices it reads. */
         ia->index_user  = true;
         ia->index_host  = (const uint8_t *)info->index.user + (size_t)draw->start * isz;
         ia->index_bytes = ia->count * isz;
      } else if (info->index.resource) {
         ia->index_host  = pipe_buffer_map(pipe, info->index.resource, PIPE_MAP_READ, xfer);
         ia->index_bytes = info->index.resource->width0;
         ia->first       = draw->start;
         if (!ia->index_host)
            return false;
      } else {
         return false;
      }
      ia->index_size    = isz;
      ia->base_vertex   = draw->index_bias;
      ia->restart_index = isz == 4 ? info->restart_index
                                   : info->restart_index & (isz == 2 ? 0xffffu : 0xffu);
   }
   /* With adjacency a primitive's vertices are all its geometry-shader inputs. */
   ia->topology = vp_ia_topology(info->mode, vp->patch_vertices, &ia->per);
   if (ia->topology == GFX_IA_TRI_STRIP_ADJ)
      ia->prims = ia->count >= 6 ? (ia->count - 4) / 2 : 0;
   else if (ia->topology == GFX_IA_LIST)
      ia->prims = ia->count / ia->per;
   else
      ia->prims = ia->count >= ia->per ? ia->count - (ia->per - 1) : 0;
   return true;
}

static void
vp_render_condition(struct pipe_context *pipe, struct pipe_query *query,
                    bool condition, enum pipe_render_cond_flag mode)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->render_cond_query = (query != NULL);
   vp->render_cond_q     = query;
   vp->render_cond_buf   = NULL;
   vp->lp_render_condition(pipe, query, condition, mode);
}

static void
vp_render_condition_mem(struct pipe_context *pipe, struct pipe_resource *buffer,
                        uint32_t offset, bool condition)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->render_cond_buf    = buffer;
   vp->render_cond_offset = offset;
   vp->render_cond_cond   = condition;
   vp->render_cond_query  = false;
   vp->lp_render_condition_mem(pipe, buffer, offset, condition);
}

/* The statistics a device draw defines by its parameters, counted as it is
 * issued: what the input assembler and the vertex stage produce for `views`
 * replays of the draw. Under a restart index only the device knows how many
 * primitives it assembles (`device_prims`); it counts them itself. */
static void
vp_count_draw(struct vp_context *vp, const struct pipe_draw_info *info,
              unsigned vertices, unsigned views, bool xfb, bool device_prims,
              const struct vp_gs_info *gs, const struct vp_ts_params *ts)
{
   if (vp->queries_disabled)
      return;
   const uint64_t inst = (uint64_t)info->instance_count * views;
   const uint64_t prims = device_prims ? 0u
      : info->mode == MESA_PRIM_PATCHES
      ? (uint64_t)(vertices / vp_draw_prim_verts(vp, info->mode)) * inst
      : (uint64_t)u_decomposed_prims_for_vertices(info->mode, vertices) * inst;
   vp->host_qc[GFX_QC_IA_VERTICES]      += (uint64_t)vertices * inst;
   vp->host_qc[GFX_QC_VS_INVOCATIONS]   += (uint64_t)vertices * inst;
   vp->host_qc[GFX_QC_IA_PRIMITIVES]    += prims;
   /* Every patch is a control-stage patch; with levels the host knows, each
    * makes the same points and primitives, and otherwise the device counts
    * them as it orders them. */
   uint64_t gs_in = prims;
   if (ts) {
      vp->host_qc[GFX_QC_TCS_PATCHES] += prims;
      uint64_t out = 0;
      if (ts->static_levels) {
         uint32_t c[3];
         vp_ts_counts(ts->tes->mode, ts->tcs->levels, c);
         vp->host_qc[GFX_QC_TES_INVOCATIONS] += prims * c[0];
         out = prims * c[1];
      } else if (gs) {
         out = *ts->made;
      }
      if (!gs) {
         vp->host_qc[GFX_QC_PRIMS_GENERATED]  += out;
         vp->host_qc[GFX_QC_CLIP_INVOCATIONS] += out;
         vp->host_qc[GFX_QC_CLIP_PRIMITIVES]  += out;
         return;
      }
      /* The geometry shader's input primitives are the tessellator's. */
      gs_in = out;
   }
   /* A geometry shader with static counts emits a known number of primitives
    * per invocation; stream 0's reach the clipper. Otherwise the device counts
    * them as it orders them. */
   uint64_t out = prims;
   if (gs) {
      const uint64_t threads = gs_in * gs->invocations;
      vp->host_qc[GFX_QC_GS_INVOCATIONS] += threads;
      out = 0;
      if (!gs->dynamic) {
         for (unsigned st = 0; st < 4; st++) {
            const uint64_t made = threads * (uint64_t)gs->static_prims[st];
            vp->host_qc[GFX_QC_GS_PRIMITIVES] += made;
            if (st != 0)
               vp->host_qc[GFX_QC_GENERATED(st)] += made;
            if (st != 0 && xfb && ((gs->layout.xfb_streams >> st) & 1u))
               vp->host_qc[GFX_QC_NEEDED(st)] += made;
         }
         out = threads * (uint64_t)gs->static_prims[0];
         xfb = xfb && (gs->layout.xfb_streams & 1u);
      } else {
         xfb = false;
      }
   }
   if (xfb)
      vp->host_qc[GFX_QC_XFB_NEEDED] += out;
   vp->host_qc[GFX_QC_PRIMS_GENERATED]  += out;
   vp->host_qc[GFX_QC_CLIP_INVOCATIONS] += out;
   vp->host_qc[GFX_QC_CLIP_PRIMITIVES]  += out;
}

/* Gather a vertex, geometry, tessellation, task or mesh stage's bound constant buffers for
 * vp_raster_draw: its own table, since the stage overlays its meanings on the
 * arg-block slots the compute path uses for constant buffers. With `resident`
 * clear only the buffers are mapped. A storage image the device cannot address
 * fails the gather with *why set to VP_CPU_SPARSE. Released, mapped or not, by
 * vp_vs_consts_release. */
static bool
vp_vs_consts_gather(struct pipe_context *pipe, struct vp_context *vp, const struct vp_cso *vs,
                    enum pipe_shader_type stage, bool resident, struct vp_fs_consts *c,
                    struct pipe_transfer *xfer[GFX_FS_DESC_SLOTS], enum vp_cpu_reason *why)
{
   bool ok = true;
   memset(c, 0, sizeof(*c));
   c->descs     = vs->descs;
   c->num_descs = vs->num_descs;
   c->uses_addr_table = vs->uses_addr_table;
   struct pipe_resource *const *cbuf = vp->vs_cbuf;
   const unsigned *cbuf_off = vp->vs_cbuf_off;
   const unsigned *cbuf_sz = vp->vs_cbuf_sz;
   bool uses_tex = vs->vs_uses_tex;
   switch (stage) {
   case PIPE_SHADER_GEOMETRY:
      cbuf = vp->gs_cbuf; cbuf_off = vp->gs_cbuf_off; cbuf_sz = vp->gs_cbuf_sz;
      uses_tex = vs->gs_uses_tex;
      break;
   case PIPE_SHADER_TESS_CTRL:
      cbuf = vp->tcs_cbuf; cbuf_off = vp->tcs_cbuf_off; cbuf_sz = vp->tcs_cbuf_sz;
      uses_tex = vs->ts_uses_tex;
      break;
   case PIPE_SHADER_TESS_EVAL:
      cbuf = vp->tes_cbuf; cbuf_off = vp->tes_cbuf_off; cbuf_sz = vp->tes_cbuf_sz;
      uses_tex = vs->ts_uses_tex;
      break;
   case PIPE_SHADER_TASK:
      cbuf = vp->ts_cbuf; cbuf_off = vp->ts_cbuf_off; cbuf_sz = vp->ts_cbuf_sz;
      uses_tex = vs->ms_uses_tex;
      break;
   case PIPE_SHADER_MESH:
      cbuf = vp->ms_cbuf; cbuf_off = vp->ms_cbuf_off; cbuf_sz = vp->ms_cbuf_sz;
      uses_tex = vs->ms_uses_tex;
      break;
   default:
      break;
   }
   for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      xfer[i] = NULL;
      if (!cbuf[i] || !cbuf_sz[i])
         continue;
      void *m = pipe_buffer_map(pipe, cbuf[i], PIPE_MAP_READ, &xfer[i]);
      if (!m) { xfer[i] = NULL; continue; }
      c->data[i] = (const uint8_t *)m + cbuf_off[i];
      c->size[i] = cbuf_sz[i];
      if ((uses_tex || vs->typeless_indexed) && resident && ok &&
          !vp_build_tex_heap(pipe, vp, vs->descs, vs->num_descs, (int)i,
                             c->data[i], c->size[i], uses_tex,
                             vs->typeless_indexed,
                             uses_tex && ((vs->tex_handle_blobs >> i) & 1u), &c->heap[i])) {
         mesa_loge("vortexpipe: %s shader textures could not be made resident",
                   _mesa_shader_stage_to_string(stage));
         ok = false;
      }
   }
   if (resident && ok && !vp_build_tex_pairs(pipe, vp, vs->tex_pairs, vs->num_tex_pairs,
                                             c->data, c->size, &c->pairs)) {
      mesa_loge("vortexpipe: vertex shader texture/sampler pairs could not be made "
                "resident");
      ok = false;
   }
   c->num_pairs = vs->num_tex_pairs;
   if (resident && ok && !vp_build_tex_partners(pipe, vp, vs->tex_partners,
                                                vs->num_tex_partners, c->data, c->size,
                                                &c->partners)) {
      mesa_loge("vortexpipe: vertex shader texture partners could not be made resident");
      ok = false;
   }
   if (ok && !vp_storage_images_addressable(pipe->screen, vp, vs->descs, vs->num_descs,
                                            vs->indexed_cbufs,
                                            c->data, c->size)) {
      *why = VP_CPU_SPARSE;
      ok = false;
   }
   return ok;
}

static void
vp_vs_consts_release(struct pipe_context *pipe, struct vp_fs_consts *c,
                     struct pipe_transfer *xfer[GFX_FS_DESC_SLOTS])
{
   for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
      if (xfer[i])
         pipe_buffer_unmap(pipe, xfer[i]);
      free((void *)c->heap[i].slot);
      free((void *)c->heap[i].entries);
      free((void *)c->heap[i].formats);
   }
   free((void *)c->pairs);
   vp_tex_partners_free(&c->partners);
}

/* ---- transform feedback ------------------------------------------ */

/* Whether a stream-output target is bound: transform feedback is active. */
static bool
vp_xfb_active(const struct vp_context *vp)
{
   for (unsigned b = 0; b < vp->num_so_targets; b++)
      if (vp->so_targets[b])
         return true;
   return false;
}

/* The buffers a draw with vertex shader `vs` captures into: bound, and written
 * by the shader. */
static unsigned
vp_xfb_mask(const struct vp_context *vp, const struct vp_vs_layout *lay)
{
   unsigned bound = 0;
   for (unsigned b = 0; b < vp->num_so_targets; b++)
      if (vp->so_targets[b])
         bound |= 1u << b;
   return lay ? bound & lay->xfb_mask : 0u;
}

/* Bring the filled sizes the device holds into the targets' internal offsets,
 * where llvmpipe and the frontend read them. */
static bool
vp_xfb_sync_from_device(struct vp_context *vp)
{
   if (!vp->xfb_dev_ahead)
      return true;
   uint32_t words[8];
   if (!vp_buffer_readback(vp->dev, vp->xfb_state, words, sizeof words)) {
      mesa_loge("vortexpipe: transform-feedback filled sizes unreadable; the "
                "host keeps the sizes it relayed last");
      return false;
   }
   for (unsigned b = 0; b < vp->num_so_targets; b++) {
      if (vp->so_targets[b])
         ((struct draw_so_target *)vp->so_targets[b])->internal_offset =
            (int)words[4u * vp->xfb_parity + b];
   }
   vp->xfb_dev_ahead = false;
   return true;
}

static void
vp_set_stream_output_targets(struct pipe_context *pipe, unsigned num,
                             struct pipe_stream_output_target **targets,
                             const unsigned *offsets, enum mesa_prim output_prim)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* An append offset keeps the size the target reached, which a device draw
    * may have advanced. */
   vp_xfb_sync_from_device(vp);
   vp->lp_set_stream_output_targets(pipe, num, targets, offsets, output_prim);
   vp->num_so_targets = MIN2(num, PIPE_MAX_SO_BUFFERS);
   for (unsigned b = 0; b < PIPE_MAX_SO_BUFFERS; b++)
      vp->so_targets[b] = b < vp->num_so_targets ? targets[b] : NULL;
   vp->xfb_upload = vp->num_so_targets > 0;
}

static uint32_t
vp_stream_output_target_offset(struct pipe_stream_output_target *target)
{
   struct vp_context *vp = vp_reg_get(target->context);
   vp_xfb_sync_from_device(vp);
   return vp->lp_stream_output_target_offset(target);
}

/* A device draw's capture: the bound range of each buffer it captures into and
 * the filled sizes it starts from. False when the state cannot be made
 * resident. */
static bool
vp_xfb_params_make(struct vp_context *vp, const struct vp_vs_layout *lay, unsigned per,
                   unsigned group, uint64_t query_block, struct vp_xfb_params *x)
{
   memset(x, 0, sizeof *x);
   x->mask = vp_xfb_mask(vp, lay);
   if (!x->mask)
      return true;
   x->streams = lay->xfb_streams;
   for (unsigned b = 0; b < 4; b++) {
      x->stride[b] = lay->xfb_stride[b];
      x->buffer_stream[b] = lay->xfb_buffer_stream[b];
   }
   if (!vp->xfb_state) {
      const uint32_t zero[8] = { 0 };
      uint64_t addr = 0;
      if (!vp_dev_upload(vp->dev, zero, sizeof zero, VX_MEM_READ_WRITE, &vp->xfb_state, &addr))
         return false;
   }
   for (unsigned b = 0; b < PIPE_MAX_SO_BUFFERS; b++) {
      const struct pipe_stream_output_target *t = vp->so_targets[b];
      if (t)
         x->sizes[b] = (uint32_t)((const struct draw_so_target *)t)->internal_offset;
      if (!((x->mask >> b) & 1u))
         continue;
      const uint8_t *base = NULL;
      uint32_t total = 0;
      if (!vp_resource_host_range(t->buffer, &base, &total))
         return false;
      const uint32_t off = MIN2(t->buffer_offset, total);
      x->host[b] = base + off;
      x->size[b] = MIN2(t->buffer_size, total - off);
   }
   x->per = per;
   x->group = group;
   x->query_block = query_block;
   x->state = vp->xfb_state;
   x->parity = vp->xfb_parity;
   x->upload = vp->xfb_upload;
   return true;
}

/* A device draw captured, in `flips` steps that each moved the sizes to the
 * other half: they are now the device's. */
static void
vp_xfb_committed(struct vp_context *vp, const struct vp_xfb_params *x, unsigned flips)
{
   if (!x->mask)
      return;
   vp->xfb_parity ^= flips & 1u;
   vp->xfb_upload = false;
   vp->xfb_dev_ahead = true;
}

/* llvmpipe is about to draw with capture active: it captures through the
 * targets, from their internal offsets, and the next device draw starts from
 * where it leaves them. */
static void
vp_xfb_before_llvmpipe(struct vp_context *vp)
{
   if (!vp_xfb_active(vp))
      return;
   vp_xfb_sync_from_device(vp);
   vp->xfb_upload = true;
}

/* A draw no primitive of which reaches the rasterizer, run for its vertex
 * stage's side effects: the vertex launch alone, once per view of a multiview
 * pass. The front end, the fixed-function units and the fragment shader do no
 * work for it, so none is launched. On failure *drawn_views holds the views
 * that did run and *captured whether one of them captured. */
static bool
vp_draw_vs_batch(struct pipe_context *pipe, struct vp_context *vp, struct vp_cso *vs,
                 struct vp_cso *gs, struct vp_gs_params *gsp, struct vp_ts_params *tsp,
                 const struct pipe_draw_info *info, unsigned drawid_offset,
                 const struct pipe_draw_start_count_bias *draws, uint32_t count,
                 bool indexed, const struct vp_vertex_input *vin,
                 const struct vp_ia_params *ia,
                 const struct vp_rast_state *rs, const struct vp_viewports *vports,
                 unsigned vertices, bool xfb_counts,
                 const struct vp_dev_args *cond,
                 uint8_t *drawn_views, bool *captured, enum vp_cpu_reason *why)
{
   *drawn_views = 0;
   *captured = false;
   struct vp_fs_consts vs_consts, gs_consts;
   struct pipe_transfer *xfer[GFX_FS_DESC_SLOTS], *gxfer[GFX_FS_DESC_SLOTS] = { NULL };
   bool ok = vp_vs_consts_gather(pipe, vp, vs, PIPE_SHADER_VERTEX, true, &vs_consts, xfer, why);
   memset(&gs_consts, 0, sizeof gs_consts);
   if (gs) {
      ok = vp_vs_consts_gather(pipe, vp, gs, PIPE_SHADER_GEOMETRY, ok, &gs_consts, gxfer, why) &&
           ok;
      gsp->consts = &gs_consts;
   }
   struct vp_fs_consts tcs_consts, tes_consts;
   struct pipe_transfer *tcxfer[GFX_FS_DESC_SLOTS] = { NULL }, *texfer[GFX_FS_DESC_SLOTS] = { NULL };
   memset(&tcs_consts, 0, sizeof tcs_consts);
   memset(&tes_consts, 0, sizeof tes_consts);
   if (tsp) {
      ok = vp_vs_consts_gather(pipe, vp, vp->cur_tcs, PIPE_SHADER_TESS_CTRL, ok, &tcs_consts,
                               tcxfer, why) && ok;
      ok = vp_vs_consts_gather(pipe, vp, vp->cur_tes, PIPE_SHADER_TESS_EVAL, ok, &tes_consts,
                               texfer, why) && ok;
      tsp->tcs_consts = &tcs_consts;
      tsp->tes_consts = &tes_consts;
      tsp->query_block = rs->query_block;
   }
   const struct vp_vs_layout *lay = gs ? &gs->gs_info.layout
                                  : tsp ? &tsp->tes->layout : &vs->vs_layout;
   if (gs)
      gsp->query_block = rs->query_block;
   struct vp_xfb_params xfbp;
   const unsigned ts_per = tsp ? vp_prim_verts((enum mesa_prim)tsp->tes->prim) : 0u;
   if (ok && !vp_xfb_params_make(vp, lay,
                                 gs ? gs->gs_info.out_verts
                                    : tsp ? ts_per : vp_prim_own_verts(info->mode),
                                 gs ? gs->gs_info.out_verts
                                    : tsp ? ts_per : vp_prim_verts(info->mode),
                                 rs->query_block, &xfbp)) {
      mesa_loge("vortexpipe: transform-feedback buffers could not be made resident");
      ok = false;
   }
   uint32_t xfb_flips = 0;
   xfbp.commits = &xfb_flips;
   bool xfb_pending = ok && xfbp.mask != 0;
   const struct vp_om_params om = { .samples = 1u };
   const uint8_t vmask = vp->fb_viewmask;
   for (unsigned v = 0; ok && v < 8u; v++) {
      if (vmask && !(vmask & (1u << v)))
         continue;
      if (tsp)
         *tsp->made = 0;
      ok = vp_raster_draw(pipe->screen, vp->dev, vp->raster_pool,
                          vs->vxbin, vs->vxbin_size, &vs->vx_module, &vs->vx_kernel,
                          NULL, 0, NULL, NULL,
                          count, indexed ? 0u : draws[0].start,
                          info->instance_count, info->start_instance,
                          &vs->vs_layout, vin, ia, 0, 0, 0, 0, &om,
                          0, NULL, NULL, rs, vmask ? v : 0u, drawid_offset,
                          info->index_size ? draws[0].index_bias : (int32_t)draws[0].start,
                          false, false, false, vports, NULL, &vs_consts, NULL,
                          xfb_pending ? &xfbp : NULL, gs ? gsp : NULL, tsp, NULL, cond);
      if (ok && xfb_pending) {
         vp_xfb_committed(vp, &xfbp, xfb_flips);
         xfb_pending = false;
         *captured = true;
      }
      if (ok) {
         vp_count_draw(vp, info, vertices, 1u, xfb_counts, ia && ia->restart,
                       gsp ? gsp->info : NULL, tsp);
         *drawn_views |= vmask ? (uint8_t)(1u << v) : 0u;
      }
      if (!vmask)
         break;
   }
   vp_vs_consts_release(pipe, &vs_consts, xfer);
   vp_vs_consts_release(pipe, &gs_consts, gxfer);
   vp_vs_consts_release(pipe, &tcs_consts, tcxfer);
   vp_vs_consts_release(pipe, &tes_consts, texfer);
   if (ok) {
      vp->draws_device++;
      if (tsp) {
         (*(tsp->static_levels ? &vp->ts_draws_static : &vp->ts_draws_dynamic))++;
      }
      vp_dbg("vortexpipe: draw_vbo -> Vortex %s only (%u verts x %u instances, nothing "
             "rasterized)", gs ? "VS+GS" : tsp ? "VS+TCS+TES" : "VS", count,
             info->instance_count);
   }
   return ok;
}

/* Whether a draw's geometry stage needs its counts found on the device: a
 * restart index leaves the input primitives to the device to count, so a
 * kernel with static counts cannot place its output in closed form. After
 * tessellation they are the tessellator's, which the host reads back. */
static bool
vp_gs_counts_on_device(const struct vp_cso *gs, const struct pipe_draw_info *info)
{
   const bool indexed = info->index_size == 1 || info->index_size == 2 ||
                        info->index_size == 4;
   return indexed && info->primitive_restart && !gs->gs_info.dynamic &&
          info->mode != MESA_PRIM_PATCHES;
}

/* The variant of geometry shader `gs` a draw runs: the one reading its input
 * primitives from the tessellator's list after tessellation, the one finding
 * its static counts on the device under a restart index, or NULL for the
 * shader's own kernel. */
static struct vp_gs_variant *
vp_gs_draw_variant(const struct vp_cso *gs, const struct pipe_draw_info *info)
{
   return info->mode == MESA_PRIM_PATCHES ? gs->gs_list
        : vp_gs_counts_on_device(gs, info) ? gs->gs_dev : NULL;
}

/* Translate the variant a draw needs, on first need. False when it cannot be
 * built. */
static bool
vp_gs_variant_make(struct vp_cso *gs, const struct pipe_draw_info *info)
{
   const bool listed = info->mode == MESA_PRIM_PATCHES;
   if (!listed && !vp_gs_counts_on_device(gs, info))
      return true;
   struct vp_gs_variant **v = listed ? &gs->gs_list : &gs->gs_dev;
   if (*v)
      return (*v)->ok;
   *v = CALLOC_STRUCT(vp_gs_variant);
   if (!*v || !gs->gs_nir)
      return false;
   struct nir_shader *nir = nir_shader_clone(NULL, gs->gs_nir);
   char *ir = NULL;
   if (listed ? vp_nir_to_llvm_gs_listed(nir, &ir, &(*v)->info)
              : vp_nir_to_llvm_gs(nir, &ir, &(*v)->info, true))
      (*v)->ok = vp_compile_vxbin(ir, VP_STARTUP_GS, vp_nir_uses_sw_abi(nir),
                                  gs->gs_uses_tex, &(*v)->vxbin, &(*v)->vxbin_size);
   if (!(*v)->ok)
      mesa_loge("vortexpipe: GS .vxbin %s failed; its %s draws run on llvmpipe",
                listed ? "after tessellation" : "with device counts",
                listed ? "tessellated" : "restart");
   vp_free_ir(ir);
   ralloc_free(nir);
   return (*v)->ok;
}

/* The description of the geometry kernel a draw runs. */
static const struct vp_gs_info *
vp_gs_draw_info(const struct vp_cso *gs, const struct pipe_draw_info *info)
{
   const struct vp_gs_variant *v = vp_gs_draw_variant(gs, info);
   return v ? &v->info : &gs->gs_info;
}

/* Whether the bound geometry shader runs on the device for draw `info`, whose
 * input primitives are of `mode` in records of layout `vl`; *why says what
 * keeps it off. */
static bool
vp_gs_draw_ok(const struct vp_context *vp, const struct vp_vs_layout *vl, struct vp_cso *gs,
              const struct pipe_draw_info *info, enum mesa_prim mode, enum vp_cpu_reason *why)
{
   *why = gs->rtu_refused ? (enum vp_cpu_reason)gs->rtu_refusal : VP_CPU_GS;
   if (!gs->gs_ok || !gs->vxbin || !vp_gs_variant_make(gs, info))
      return false;
   const struct vp_gs_info *gi = vp_gs_draw_info(gs, info);
   if (!vp_gs_batch_fits(gi, gi->layout.stride))
      return false;
   if (vp_prim_verts(mode) != gi->in_verts) {
      *why = VP_CPU_TOPOLOGY;
      return false;
   }
   /* A built-in input the stage before does not write has no record slot to
    * read. */
   if (((gi->inputs & VP_GS_IN_PSIZE) && vl->psize_off < 0) ||
       ((gi->inputs & VP_GS_IN_CLIP) && !vl->clip_present) ||
       ((gi->inputs & VP_GS_IN_CULL) && !vl->cull_count))
      return false;
   return true;
}

/* The bound vertex shader's record offsets a geometry shader reads its
 * built-in inputs from. */
static uint64_t
vp_gs_inputs(const struct vp_vs_layout *vl)
{
   return VP_GS_INPUTS_PACK(vl->psize_off > 0 ? (unsigned)vl->psize_off : 0u,
                            vl->clip_present ? vl->clip_off : 0u,
                            vl->cull_count ? vl->cull_off : 0u);
}

/* Whether the control stage's levels are known on the host: every store one
 * constant, and every level the evaluation stage's domain reads stored. */
static bool
vp_ts_levels_static(const struct vp_cso *tcs, const struct vp_cso *tes)
{
   const unsigned d = GFX_TESS_MODE_DOMAIN(tes->tes_info.mode);
   const unsigned need = d == GFX_TESS_DOMAIN_QUAD ? 0x3fu
                       : d == GFX_TESS_DOMAIN_TRI ? 0x17u : 0x3u;
   return tcs->tcs_info.static_levels && (tcs->tcs_info.levels_written & need) == need;
}

/* Whether the bound tessellation stages run on the device for a patch draw
 * with vertex shader `vs`; *why says what keeps them off. */
static bool
vp_ts_draw_ok(struct pipe_screen *screen, const struct vp_context *vp, const struct vp_cso *vs,
              const struct vp_cso *tcs, const struct vp_cso *tes, enum vp_cpu_reason *why)
{
   const struct vp_screen *vps = vp_reg_get(screen);
   *why = tcs && tcs->rtu_refused ? (enum vp_cpu_reason)tcs->rtu_refusal
        : tes && tes->rtu_refused ? (enum vp_cpu_reason)tes->rtu_refusal
        : VP_CPU_TESS;
   if (!tcs || !tes || !tcs->ts_ok || !tes->ts_ok || !tcs->vxbin || !tes->vxbin)
      return false;
   const struct vp_tcs_info *ci = &tcs->tcs_info;
   const struct vp_tes_info *ei = &tes->tes_info;
   /* A patch's control points are one CTA. */
   if ((ei->in_verts && ci->out_verts != ei->in_verts) || !vps ||
       ci->out_verts > vps->hw_max_block_size)
      return false;
   if (!vp->patch_vertices || vp->patch_vertices > 32u)
      return false;
   /* A built-in input its source stage does not write has no record slot. */
   const struct vp_vs_layout *vl = &vs->vs_layout, *cl = &ci->layout;
   if (((ci->inputs & VP_GS_IN_PSIZE) && vl->psize_off < 0) ||
       ((ci->inputs & VP_GS_IN_CLIP) && !vl->clip_present) ||
       ((ci->inputs & VP_GS_IN_CULL) && !vl->cull_count) ||
       ((ei->inputs & VP_GS_IN_PSIZE) && cl->psize_off < 0) ||
       ((ei->inputs & VP_GS_IN_CLIP) && !cl->clip_present) ||
       ((ei->inputs & VP_GS_IN_CULL) && !cl->cull_count))
      return false;
   return true;
}

/* Whether the bound task and mesh shaders run on the device; *why says what
 * keeps them off. A workgroup runs as one CTA, with the stage kernel's scratch
 * past the shader's own workgroup memory. */
static bool
vp_mesh_draw_ok(struct pipe_context *pipe, const struct vp_cso *ts, const struct vp_cso *ms,
                enum vp_cpu_reason *why)
{
   const struct vp_screen *vps = vp_reg_get(pipe->screen);
   const uint64_t lmem_cap = vps ? vps->hw_lmem_size : 0u;
   *why = ms && ms->rtu_refused ? (enum vp_cpu_reason)ms->rtu_refusal
        : ts && ts->rtu_refused ? (enum vp_cpu_reason)ts->rtu_refusal
        : VP_CPU_MESH;
   if (!ms || !ms->ms_ok || !ms->vxbin || (ts && (!ts->ms_ok || !ts->vxbin)))
      return false;
   const struct vp_mesh_info *mi = &ms->ms_info;
   if (vps && vps->hw_max_block_size &&
       (mi->invocations > vps->hw_max_block_size ||
        (ts && ts->ms_info.invocations > vps->hw_max_block_size))) {
      *why = VP_CPU_WORKGROUP;
      return false;
   }
   if (vp_mesh_lmem_bytes(mi) > lmem_cap || (ts && ts->ms_info.shared_size > lmem_cap)) {
      *why = VP_CPU_WORKGROUP;
      return false;
   }
   return vp_mesh_workgroup_fits(mi);
}

static void
vp_mesh_params_make(struct vp_cso *ts, struct vp_cso *ms, const uint32_t grid[3],
                    struct vp_mesh_params *p)
{
   memset(p, 0, sizeof *p);
   p->ms           = &ms->ms_info;
   p->ms_vxbin     = ms->vxbin;
   p->ms_vxbin_size = ms->vxbin_size;
   p->ms_module_io = &ms->vx_module;
   p->ms_kernel_io = &ms->vx_kernel;
   if (ts) {
      p->ts           = &ts->ms_info;
      p->ts_vxbin     = ts->vxbin;
      p->ts_vxbin_size = ts->vxbin_size;
      p->ts_module_io = &ts->vx_module;
      p->ts_kernel_io = &ts->vx_kernel;
   }
   for (unsigned c = 0; c < 3; c++)
      p->grid[c] = grid[c];
}

/* The fixed kernel addresses a draw's stages load at: a mesh draw's task and
 * mesh kernels take the geometry and vertex kernels', so whichever pipeline
 * last used them gives them up. */
static void
vp_claim_stage_slots(struct vp_context *vp, bool mesh)
{
   if (mesh) {
      vp_cso_evict_module(vp->cur_vs);
      vp_cso_evict_module(vp->cur_gs);
   } else {
      vp_cso_evict_module(vp->cur_ts);
      vp_cso_evict_module(vp->cur_ms);
   }
}

/* A mesh draw nothing of which is rasterized: its task and mesh stages still
 * run, for their memory stores and the statistics, as a batch of their own. */
static bool
vp_draw_mesh_batch(struct pipe_context *pipe, struct vp_context *vp, struct vp_cso *ts,
                   struct vp_cso *ms, struct vp_mesh_params *msp, unsigned drawid_offset,
                   const struct vp_rast_state *rs, const struct vp_viewports *vports,
                   enum vp_cpu_reason *why)
{
   struct vp_fs_consts ms_consts, ts_consts;
   struct pipe_transfer *mxfer[GFX_FS_DESC_SLOTS], *txfer[GFX_FS_DESC_SLOTS] = { NULL };
   memset(&ts_consts, 0, sizeof ts_consts);
   bool ok = vp_vs_consts_gather(pipe, vp, ms, PIPE_SHADER_MESH, true, &ms_consts, mxfer, why);
   msp->ms_consts = &ms_consts;
   if (ts) {
      ok = vp_vs_consts_gather(pipe, vp, ts, PIPE_SHADER_TASK, ok, &ts_consts, txfer, why) && ok;
      msp->ts_consts = &ts_consts;
   }
   msp->query_block = rs->query_block;
   const struct vp_om_params om = { .samples = 1u };
   if (ok) {
      vp_claim_stage_slots(vp, true);
      ok = vp_raster_draw(pipe->screen, vp->dev, vp->raster_pool,
                          NULL, 0, NULL, NULL, NULL, 0, NULL, NULL,
                          0, 0, 1, 0, &ms->ms_info.layout, NULL, 0, 0, 0, 0, 0, &om,
                          0, NULL, NULL, rs, 0u, drawid_offset, 0,
                          false, false, false, vports, NULL, NULL, NULL, NULL, NULL, NULL, msp,
                          NULL);
   }
   if (ok) {
      vp->draws_device++;
      vp_dbg("vortexpipe: draw_mesh_tasks -> Vortex %s only (%ux%ux%u workgroups, nothing "
             "rasterized)", ts ? "task+mesh" : "mesh", msp->grid[0], msp->grid[1], msp->grid[2]);
   }
   vp_vs_consts_release(pipe, &ms_consts, mxfer);
   vp_vs_consts_release(pipe, &ts_consts, txfer);
   return ok;
}

/* One command of an indirect mesh dispatch whose grid the device reads: the
 * device addresses of its grid and of the count buffer's word (0 = none), its
 * index among the commands, and the indirect dispatch it came from, which
 * llvmpipe runs this command of should the draw fall back. A continuation
 * draws the grid from workgroup first_mesh on. overflow_first is returned: the
 * first workgroup the device's windows left, 0 for none. */
struct vp_mesh_dev {
   uint64_t record, count;
   uint32_t index;
   uint32_t first_mesh;
   uint32_t overflow_first;
   const struct pipe_grid_info *src;
};

static void vp_draw_mesh_command_llvmpipe(struct pipe_context *pipe, struct vp_context *vp,
                                          unsigned drawid_offset,
                                          const struct vp_mesh_dev *m);

/* A draw: a vertex-shader draw, or with `mesh` -- a direct mesh-task dispatch,
 * the grid of workgroups the bound task shader, or mesh shader without one,
 * runs -- a mesh draw, whose `info` describes the primitives the mesh shader
 * makes, one draw of them. The two share everything from the last stage before
 * rasterization on. */
static void
vp_draw(struct pipe_context *pipe,
        const struct pipe_draw_info *info,
        unsigned drawid_offset,
        const struct pipe_draw_indirect_info *indirect,
        const struct pipe_draw_start_count_bias *draws,
        unsigned num_draws,
        const struct pipe_grid_info *mesh,
        struct vp_mesh_dev *mdev)
{
   struct vp_context *vp = vp_reg_get(pipe);
   const uint32_t *mesh_grid = mesh ? mesh->grid : NULL;
   struct vp_cso     *ms = mesh_grid ? vp->cur_ms : NULL;
   struct vp_cso     *ts = mesh_grid ? vp->cur_ts : NULL;
   struct vp_cso     *vs = mesh_grid ? NULL : vp->cur_vs;
   struct vp_cso     *gs = mesh_grid ? NULL : vp->cur_gs;
   /* A patch list runs the tessellation stages. */
   const bool tess = !mesh_grid && info->mode == MESA_PRIM_PATCHES;
   struct vp_cso     *tcs = tess ? vp->cur_tcs : NULL;
   struct vp_cso     *tes = tess ? vp->cur_tes : NULL;
   /* The views of a multiview pass llvmpipe still has to draw, 0 for all. */
   uint8_t lp_views = 0;
   /* The device captured this draw before part of it failed. */
   bool xfb_captured = false;
   struct vp_cso     *fs = vp->cur_fs;

   /* The render condition gates every path here; the llvmpipe fallback
    * re-tests it itself, so a device-evaluated condition leaves it correct. */
   struct vp_dev_args cond = { 0 };
   if (vp_render_cond_resolve(pipe, vp, &cond) == VP_COND_SKIP)
      return;

   /* An indirect draw carries its vertex count, instance count and first
    * vertex in a buffer rather than in the call. Nothing below reads that
    * buffer, so resolve it here and re-enter as the direct draws it describes
    * -- the same shape launch_grid uses for an indirect dispatch. Doing it
    * here rather than in the device path also fixes the fallback: llvmpipe
    * then receives ordinary direct draws.
    *
    * Reading the buffer on the host means its contents must already be final,
    * which holds while every path that writes it completes before submit. A
    * draw-count buffer is read the same way, and caps the draw count at the
    * maximum the call gives. A stream-output count is left to llvmpipe. */
   unsigned draw_count = indirect ? indirect->draw_count : 0;
   if (indirect && indirect->buffer && !indirect->count_from_stream_output &&
       draw_count == 0)
      return;
   bool count_ok = true;
   if (indirect && indirect->buffer && indirect->indirect_draw_count &&
       !indirect->count_from_stream_output) {
      struct pipe_transfer *cxfer = NULL;
      const uint32_t *n = (const uint32_t *)pipe_buffer_map_range(
         pipe, indirect->indirect_draw_count, indirect->indirect_draw_count_offset,
         sizeof(*n), PIPE_MAP_READ, &cxfer);
      count_ok = n != NULL;
      if (n) {
         draw_count = MIN2(draw_count, *n);
         pipe_buffer_unmap(pipe, cxfer);
         if (draw_count == 0)
            return;
      }
   }
   if (indirect && indirect->buffer && !indirect->count_from_stream_output &&
       count_ok) {
      const unsigned words  = info->index_size ? 5u : 4u;
      const unsigned stride = indirect->stride ? indirect->stride : words * 4u;
      const unsigned span   = stride * (draw_count - 1) + words * 4u;
      struct pipe_transfer *xfer = NULL;
      const uint8_t *base = (const uint8_t *)pipe_buffer_map_range(
         pipe, indirect->buffer, indirect->offset, span, PIPE_MAP_READ, &xfer);
      if (base) {
         for (unsigned i = 0; i < draw_count; i++) {
            const uint32_t *c = (const uint32_t *)(base + (size_t)i * stride);
            struct pipe_draw_info di = *info;
            struct pipe_draw_start_count_bias d = { 0 };
            /* The index buffer belongs to the caller's info; a copy of it must
             * not also claim ownership, or it is released once per command. */
            di.take_index_buffer_ownership = false;
            /* The caller's bounds describe the whole buffer, not this command's
             * slice of it. */
            di.index_bounds_valid = false;
            if (info->index_size) {
               d.count = c[0]; di.instance_count = c[1];
               d.start = c[2]; d.index_bias = (int32_t)c[3];
               di.start_instance = c[4];
            } else {
               d.count = c[0]; di.instance_count = c[1];
               d.start = c[2]; di.start_instance = c[3];
            }
            if (d.count && di.instance_count)
               vp_draw(pipe, &di, drawid_offset + i, NULL, &d, 1, NULL, NULL);
         }
         pipe_buffer_unmap(pipe, xfer);
         return;
      }
   }

   /* A draw with no vertices or no instances produces nothing on any path. */
   if (!indirect && (info->instance_count == 0 ||
                     (num_draws == 1 && draws[0].count == 0)))
      return;

   /* A multi-draw is its draws in order, each with its own gl_DrawID. Unless
    * index_bias_varies, only the first draw's index_bias is meaningful: one
    * pVertexOffset serves them all, and the others' fields hold whatever the
    * application's draw structs did (lavapipe's vkCmdDrawMultiIndexedEXT). */
   if (!indirect && num_draws > 1) {
      struct pipe_draw_info di = *info;
      di.take_index_buffer_ownership = false;
      for (unsigned i = 0; i < num_draws; i++) {
         struct pipe_draw_start_count_bias d = draws[i];
         if (info->index_size && !info->index_bias_varies)
            d.index_bias = draws[0].index_bias;
         vp_draw(pipe, &di, drawid_offset + (info->increment_draw_id ? i : 0),
                 NULL, &d, 1, NULL, NULL);
      }
      return;
   }

   /* Run on Vortex for a simple direct single draw with a translated VS. The
    * device assembles the primitives itself: the VS reads each vertex's index
    * from the application's index buffer where it lives, at the position the
    * topology gives its corner (vp_ia_make). Everything else falls back wholly
    * to llvmpipe. */
   bool indexed = info->index_size == 1 || info->index_size == 2 ||
                  info->index_size == 4;
   bool expand_strip = info->mode == MESA_PRIM_TRIANGLE_STRIP ||
                   info->mode == MESA_PRIM_TRIANGLE_FAN ||
                   info->mode == MESA_PRIM_LINE_STRIP ||
                   info->mode == MESA_PRIM_LINE_STRIP_ADJACENCY ||
                   info->mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
   bool list_mode = info->mode == MESA_PRIM_TRIANGLES || info->mode == MESA_PRIM_LINES ||
                    info->mode == MESA_PRIM_POINTS ||
                    info->mode == MESA_PRIM_LINES_ADJACENCY ||
                    info->mode == MESA_PRIM_TRIANGLES_ADJACENCY ||
                    info->mode == MESA_PRIM_PATCHES;
   /* Instancing: a multi-instance draw runs on the device (the VS resolves
    * gl_InstanceIndex and the whole pipeline runs over instance_count ×
    * verts-per-instance vertices). Instance-RATE attributes ride the same path:
    * the divisor travels in the attribute table and the VS indexes by
    * instance/divisor. */
   bool device_draw =
      vp->dev && (vs || ms) &&
      !indirect && num_draws == 1 &&
      info->instance_count >= 1 &&
      (list_mode || expand_strip) &&
      draws[0].count > 0;
   /* The VS variant for the bound vertex formats, resolved only for a draw the
    * device would take: selecting one may compile and evict the resident VS. */
   if (device_draw && vs && vs->vs_nir) {
      struct vp_vs_fetch_key key;
      vp_vs_fetch_key_make(vp, vs, info, &key);
      vp_vs_variant_select(vs, &key);
   }
   enum vp_cpu_reason why = mesh_grid ? VP_CPU_MESH : VP_CPU_DEVICE_ERROR;
   bool simple = device_draw && (ms ? vp_mesh_draw_ok(pipe, ts, ms, &why)
                                    : vs->vxbin && vs->vs_layout.stride);

   if (!simple && !mesh_grid) {
      if (!vp->dev)
         why = VP_CPU_NO_DEVICE;
      else if (vs && vs->rtu_refused)
         why = (enum vp_cpu_reason)vs->rtu_refusal;
      else if (!vs || !vs->vxbin || !vs->vs_layout.stride)
         why = VP_CPU_NO_KERNEL;
      else if (indirect)
         why = VP_CPU_INDIRECT;
      else if (!list_mode && !expand_strip)
         why = VP_CPU_TOPOLOGY;
   }
   /* A geometry shader runs on the device between the vertex kernel and
    * setup, or the whole draw runs on llvmpipe, which runs it too. */
   if (simple && gs && !tess && !vp_gs_draw_ok(vp, &vs->vs_layout, gs, info, info->mode, &why))
      simple = false;
   /* The tessellation stages run on the device between the vertex kernel and
    * the geometry stage or setup, or the whole draw runs on llvmpipe. */
   if (simple && tess && !vp_ts_draw_ok(pipe->screen, vp, vs, tcs, tes, &why))
      simple = false;
   /* A geometry shader after them reads the tessellated primitives through
    * the tessellator's list, with its own kernel variant. */
   if (simple && gs && tess &&
       !vp_gs_draw_ok(vp, &tes->tes_info.layout, gs, info,
                      (enum mesa_prim)tes->tes_info.prim, &why)) {
      why = VP_CPU_TESS;
      simple = false;
   }
   const struct vp_gs_info *gsi = simple && gs ? vp_gs_draw_info(gs, info) : NULL;

   if (simple) {
      /* Vertices past the last complete primitive start none: the input
       * assembler drops them, so they are neither shaded nor counted. */
      unsigned vertices = draws[0].count;
      if (tess) {
         vertices -= vertices % vp->patch_vertices;
         if (!vertices)
            return;
      } else if (!ms && !u_trim_pipe_prim(info->mode, &vertices)) {
         return;
      }
      uint32_t count  = vertices;
      uint32_t stride = vs ? vs->vs_layout.stride : 0u;
      /* The draw has an input assembly whenever its vertex is not its
       * position or its primitives are not points, lines or triangles: it
       * reads an index buffer, its topology shares vertices, or its
       * primitives carry adjacent vertices (vp_vs_fetch_key_make). A mesh
       * draw has no vertex stage. */
      bool dev_indexed = !ms && (indexed || expand_strip || vp_prim_adjacency(info->mode));

      /* The device rasterizer's sample pattern is the fixed 4x table in
       * gfx_frag_rast.h, and the coverage mask it produces is always a 4-sample
       * mask. Merging that at any other count would silently use the wrong
       * sample positions -- a 2x draw would take samples 0 and 1 of the 4x
       * pattern -- so every other multisample count goes to llvmpipe. The test
       * precedes variant resolution so an unsupported count never compiles a
       * kernel that cannot be launched. */
      if (vp->fb_samples != 1 && vp->fb_samples != 4) {
         why = VP_CPU_SAMPLES;
         goto llvmpipe;
      }
      if (vp_force_llvmpipe("draw")) {
         why = VP_CPU_FORCED;
         goto llvmpipe;
      }

      /* A query only llvmpipe counts is counted as llvmpipe draws, and a draw
       * that runs on the device never reaches it -- the query would come back
       * short with no error. Stand aside while one is open; a device-counted
       * query (vp_query_device_counted) lets the draw stay and count into the
       * context's counter block. */
      if (vp->n_open_cpu_queries) {
         why = VP_CPU_QUERY;
         goto llvmpipe;
      }

      /* Transform feedback: the buffers this draw captures into, and whether
       * its primitives count as needed by a stream query. A shader whose
       * capture the vertex kernel cannot carry leaves the device only while
       * capture is active. */
      /* The last stage before rasterization: its records are the ones setup,
       * the fragment stage and the capture read. */
      const struct vp_vs_layout *lay = ms ? &ms->ms_info.layout
                                     : gs ? &gs->gs_info.layout
                                     : tess ? &tes->tes_info.layout : &vs->vs_layout;
      const bool xfb_on = vp_xfb_active(vp);
      /* A layout the capture cannot carry, and a geometry stage's capture
       * after tessellation, run on llvmpipe. */
      if (xfb_on && (lay->xfb_unsupported || (tess && gs && lay->xfb_mask))) {
         why = VP_CPU_XFB;
         goto llvmpipe;
      }
      const bool xfb_counts = xfb_on && lay->xfb_mask != 0;
      const unsigned xfb_mask = vp_xfb_mask(vp, lay);

      vp_cpu_sync(pipe, vp);

      /* Gather the vertex-buffer geometry if the VS fetches inputs;
       * if it needs them and we can't supply them, fall back wholly. */
      struct vp_vertex_input vin = { 0 };
      struct pipe_transfer  *vxfers[VP_MAX_VERTEX_ATTRIBS] = { NULL };
      bool vin_ok = !vs || !vs->vs_layout.needs_vertex_input ||
                    vp_gather_vertex_input(pipe, vp, draws, indexed, &vin, vxfers);

      /* The input assembly. The VS shades every vertex of every primitive,
       * `count` per instance: the closed form, which under a restart index is
       * the bound the device's count stays within. */
      struct vp_ia_params ia;
      struct pipe_transfer *ixfer = NULL;
      if (dev_indexed) {
         if (!vp_ia_make(pipe, vp, info, draws, vertices, &ia, &ixfer)) {
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            why = VP_CPU_INDEX_UPLOAD;
            goto llvmpipe;
         }
         count = ia.prims * ia.per;
         ia.query_block = vp_draw_query_block(vp);
         ia.query_scale = info->instance_count;
         ia.query_xfb   = xfb_counts;
         ia.gs_invocations = gsi && !tess ? gsi->invocations : 0u;
         ia.tess = tess;
      }
      const struct vp_ia_params *iap = dev_indexed ? &ia : NULL;

      /* Decide the hardware-raster path up front (caps only, no VS needed) so
       * the supported path can fold the VS into the device draw. The hardware
       * RASTER + OM + (optional) TEX path needs the matching ISA extensions —
       * a compute-only build traps on the first vx_rast/vx_om/vx_tex — so gate
       * on the cached caps; VORTEXPIPE_SW_RASTER forces the llvmpipe fallback. */
      static int sw_raster = -1;
      if (sw_raster < 0)
         sw_raster = getenv("VORTEXPIPE_SW_RASTER") != NULL;
      /* The viewport array for the device front end. Gallium already reduced
       * each VkViewport to window-space scale/translate (captured in
       * set_viewport_states); setup maps clip->screen through the slot each
       * primitive selects by gl_ViewportIndex, so a y-flip (scale_y<0) flips
       * the signed-area face-cull sign correctly. An unset slot takes the
       * default full-framebuffer y-down transform. A vertex shader that does
       * not write gl_ViewportIndex draws through slot 0 alone.
       *
       * Every primitive is confined to its slot's screen rect intersected with
       * the slot's scissor (the scissor applies only when the bound rasterizer
       * state asks for it), so offset / partial / scaled viewports raster only
       * within their rectangle on the device. */
      struct vp_viewports vports;
      memset(&vports, 0, sizeof vports);
      vports.count = (lay->vpi_off >= 0) ? MAX2(vp->vp_count, 1u) : 1u;
      const bool sc_on = vp->cur_rast && vp->cur_rast->scissor;
      /* Gallium reduces minDepth/maxDepth to scale/translate. Under Vulkan's
       * [0,w] clip z the range is translate..translate+scale; under the [-w,w]
       * of VK_EXT_depth_clip_control it is translate±scale. */
      const bool vp_halfz = !vp->cur_rast || vp->cur_rast->clip_halfz;
      /* Each slot's depth range, which the fragment stage clips and clamps
       * against. */
      float slot_zmin[SETUP_MAX_VIEWPORTS], slot_zmax[SETUP_MAX_VIEWPORTS];
      for (unsigned i = 0; i < vports.count; i++) {
         struct vp_viewport *v = &vports.vp[i];
         v->sx = 0.5f * (float)vp->fb_width;  v->tx = 0.5f * (float)vp->fb_width;
         v->sy = 0.5f * (float)vp->fb_height; v->ty = 0.5f * (float)vp->fb_height;
         float zmin = 0.0f, zmax = 1.0f;
         if (vp->vp_valid & (1u << i)) {
            const struct pipe_viewport_state *ps = &vp->vp_state[i];
            v->sx = ps->scale[0]; v->tx = ps->translate[0];
            v->sy = ps->scale[1]; v->ty = ps->translate[1];
            zmin = vp_halfz ? ps->translate[2] : ps->translate[2] - ps->scale[2];
            zmax = ps->translate[2] + ps->scale[2];
         }
         slot_zmin[i] = zmin;
         slot_zmax[i] = zmax;
         /* A range of one value has setup interpolate the plane over [0, 1];
          * the clamp then puts every fragment at that depth. */
         v->min_z = zmin == zmax ? 0.0f : zmin;
         v->max_z = zmin == zmax ? 1.0f : zmax;
         v->scissor = sc_on && (vp->sc_valid & (1u << i));
         if (v->scissor) {
            v->sc.minx = vp->sc_state[i].minx; v->sc.miny = vp->sc_state[i].miny;
            v->sc.maxx = vp->sc_state[i].maxx; v->sc.maxy = vp->sc_state[i].maxy;
         }
      }

      /* A last pre-raster stage writing gl_Layer into a layered framebuffer draws
       * every layer in one pass, each primitive into the layer it selects. A
       * multiview pass cannot write gl_Layer; it draws once per view. */
      const unsigned fb_layers = (!vp->fb_viewmask && lay->layer_off >= 0)
                               ? MAX2(util_framebuffer_get_num_layers(&vp->fb_state), 1u) : 1u;
      uint32_t layer_rows = 0;
      vports.layer_max = fb_layers - 1u;
      /* The primitives the rasterizer sees: the geometry shader's output
       * strips, split into lists, or the draw's own. */
      const enum mesa_prim rast_mode = gs ? (enum mesa_prim)gs->gs_info.out_prim
                                     : tess ? (enum mesa_prim)tes->tes_info.prim : info->mode;
      /* The tessellation stages' view of the draw: its patches, every
       * instance's, from the records the vertex kernel shades -- under a
       * restart index a bound on them, whose count the device finds. */
      struct vp_ts_params tsp;
      memset(&tsp, 0, sizeof tsp);
      uint64_t ts_made = 0;
      if (tess) {
         const struct vp_screen *vps = vp_reg_get(pipe->screen);
         const uint32_t per_inst = count / vp->patch_vertices;
         const unsigned M = tcs->tcs_info.out_verts;
         tsp.tcs_vxbin      = tcs->vxbin;
         tsp.tcs_vxbin_size = tcs->vxbin_size;
         tsp.tcs_module_io  = &tcs->vx_module;
         tsp.tcs_kernel_io  = &tcs->vx_kernel;
         tsp.tes_vxbin      = tes->vxbin;
         tsp.tes_vxbin_size = tes->vxbin_size;
         tsp.tes_module_io  = &tes->vx_module;
         tsp.tes_kernel_io  = &tes->vx_kernel;
         /* The capture entry rides the module's second kernel handle. */
         tsp.tes_xfb_io     = tes->tes_info.layout.xfb_mask ? &tes->vx_kernel_post : NULL;
         tsp.tcs            = &tcs->tcs_info;
         tsp.tes            = &tes->tes_info;
         tsp.in_verts       = vp->patch_vertices;
         tsp.patches        = per_inst * info->instance_count;
         tsp.inst_patches   = info->instance_count > 1 ? per_inst : 0u;
         /* A CTA is one warp of whole patches, so the control stage's barrier
          * is one warp's and the CTAs spread over the cores -- or one patch
          * of more control points than a warp has. Patches share a CTA only
          * when every barrier is in uniform top-level control flow, which
          * every invocation of the CTA reaches. */
         tsp.cta_patches    = tcs->tcs_info.barrier_nested
                                 ? 1u : MAX2(vps->hw_num_threads / M, 1u);
         tsp.tcs_inputs     = vp_gs_inputs(&vs->vs_layout);
         tsp.tes_inputs     = vp_gs_inputs(&tcs->tcs_info.layout);
         /* Levels the host knows give every patch the same counts, which
          * only places them when the host knows the patches too. */
         tsp.static_levels  = vp_ts_levels_static(tcs, tes) && !(iap && ia.restart);
         tsp.made           = &ts_made;
      }
      /* The geometry kernel's view of the draw: its input primitives, every
       * instance's, as the list the vertex kernel shades. */
      struct vp_gs_params gsp;
      memset(&gsp, 0, sizeof gsp);
      if (gs) {
         const uint32_t per_inst = tess ? 0u : count / gs->gs_info.in_verts;
         /* The shader's kernel and its variants share the stage's device
          * address: one is resident. */
         struct vp_gs_variant *gv = vp_gs_draw_variant(gs, info);
         vp_gs_evict_other(gs, gv);
         gsp.vxbin      = gv ? gv->vxbin : gs->vxbin;
         gsp.vxbin_size = gv ? gv->vxbin_size : gs->vxbin_size;
         gsp.module_io  = gv ? &gv->module : &gs->vx_module;
         gsp.kernel_io  = gv ? &gv->kernel : &gs->vx_kernel;
         gsp.post_io    = gv ? &gv->post : &gs->vx_kernel_post;
         gsp.info       = gsi;
         /* After tessellation the input primitives are the tessellator's,
          * counted as it makes them. */
         gsp.in_prims   = per_inst * info->instance_count;
         gsp.inst_prims = info->instance_count > 1 ? per_inst : 0u;
         gsp.inputs     = vp_gs_inputs(tess ? &tes->tes_info.layout : &vs->vs_layout);
      }
      /* The task and mesh kernels' view of a mesh draw. */
      struct vp_mesh_params msp;
      memset(&msp, 0, sizeof msp);
      if (ms) {
         vp_mesh_params_make(ts, ms, mesh_grid, &msp);
         msp.host_reads = &vp->host_mesh_reads;
         if (mdev) {
            msp.record_addr    = mdev->record;
            msp.count_addr     = mdev->count;
            msp.draw_index     = mdev->index;
            msp.first_mesh     = mdev->first_mesh;
            msp.overflow_first = &mdev->overflow_first;
         }
      }

      /* Culling every face and discarding the rasterizer both leave nothing to
       * rasterize. The vertex stage still runs for its side effects -- memory
       * stores and the capture -- as a batch of its own, without the front end
       * or a fragment shader; a draw without side effects is only counted. */
      const bool polygons = u_reduced_prim(rast_mode) == MESA_PRIM_TRIANGLES;
      if (vp->cur_rast && ((polygons && vp->cur_rast->cull_face == PIPE_FACE_FRONT_AND_BACK) ||
                           vp->cur_rast->rasterizer_discard)) {
         /* A byte-count draw that rasterizes nothing is left to the host,
          * which reads its counter: counting the bound here would count
          * vertices the draw does not have. */
         if (vp->byte_count) {
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            if (ixfer) pipe_buffer_unmap(pipe, ixfer);
            return;
         }
         /* A geometry shader whose counts are not static has to run for an
          * open query to count what it emits. */
         const bool gs_counts = ((gs && gsi->dynamic) || (tess && !tsp.static_levels)) &&
                                vp->n_open_counting_queries && !vp->queries_disabled;
         /* A mesh draw's statistics come from its run. */
         const bool mesh_counts = ms && vp->n_open_counting_queries && !vp->queries_disabled;
         const bool stores = ms ? ms->ms_stores || (ts && ts->ms_stores)
                                : vs->vs_stores || (gs && gs->gs_stores) ||
                                  (tess && (tcs->ts_stores || tes->ts_stores));
         if (!stores && !xfb_mask && !gs_counts && !mesh_counts) {
            vp_dbg("vortexpipe: draw_vbo -> no primitive survives, nothing drawn");
            const unsigned views = vp->fb_viewmask ? util_bitcount(vp->fb_viewmask) : 1u;
            /* What a restart index leaves is counted where it is found. */
            const bool dev_prims = iap && ia.restart;
            bool counted = true;
            if (dev_prims && ia.query_block) {
               ia.query_scale = info->instance_count * views;
               counted = vp_raster_ia_count(pipe->screen, vp->dev, vp->raster_pool, &ia,
                                            info->instance_count, info->start_instance);
            }
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            if (ixfer) pipe_buffer_unmap(pipe, ixfer);
            if (!counted)
               goto llvmpipe;
            if (!ms)
               vp_count_draw(vp, info, vertices, views, xfb_counts, dev_prims, gsi,
                             tess ? &tsp : NULL);
            return;
         }
         bool drew = false;
         if (ms) {
            const struct vp_rast_state rs = vp_rast_state_make(vp, vp_cull_mode(vp->cur_rast),
                                                               slot_zmin, slot_zmax,
                                                               vports.count, rast_mode,
                                                               pipe->screen->caps.max_point_size);
            drew = vp_draw_mesh_batch(pipe, vp, ts, ms, &msp, drawid_offset, &rs, &vports,
                                      &why);
         } else if (vin_ok) {
            const struct vp_rast_state rs = vp_rast_state_make(vp, vp_cull_mode(vp->cur_rast),
                                                               slot_zmin, slot_zmax,
                                                               vports.count, rast_mode,
                                                               pipe->screen->caps.max_point_size);
            uint8_t drawn_views = 0;
            why = VP_CPU_DEVICE_ERROR;
            vp_claim_stage_slots(vp, false);
            drew = vp_draw_vs_batch(pipe, vp, vs, gs, &gsp, tess ? &tsp : NULL, info,
                                    drawid_offset, draws, count,
                                    indexed,
                                    vs->vs_layout.needs_vertex_input ? &vin : NULL,
                                    iap, &rs, &vports, vertices,
                                    xfb_counts, &cond, &drawn_views, &xfb_captured, &why);
            /* Views the device finished are not drawn or counted again. */
            if (!drew && drawn_views)
               lp_views = vp->fb_viewmask & ~drawn_views;
         }
         vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
         if (ixfer) pipe_buffer_unmap(pipe, ixfer);
         if (drew)
            return;
         if (!vin_ok)
            why = VP_CPU_VERTEX_INPUT;
         goto llvmpipe;
      }

      /* The attachments as this draw merges them: an sRGB one that blends is
       * the software merger's float-precision sRGB format (vp_om_ff_routes),
       * a wide attachment whose four channels the shader hands over as floats
       * in RGBA order, so it is neither blue-first nor shader-encoded. */
      uint8_t srgbf_mask = 0;
      uint32_t eff_fmt[GFX_OM_MAX_RT];
      for (unsigned i = 0; i < GFX_OM_MAX_RT; i++) {
         eff_fmt[i] = vp->fb_color_format[i];
         if (i < vp->fb_nr_cbufs && vp_om_srgb_blends(vp, i)) {
            srgbf_mask |= (uint8_t)(1u << i);
            eff_fmt[i] = ((vp->fb_color_bgra_mask >> i) & 1u) ? VX_OM_COLOR_FORMAT_SBGR8A8F
                                                               : VX_OM_COLOR_FORMAT_SRGB8A8F;
         }
      }
      uint8_t eff_bgra = vp->fb_color_bgra_mask & (uint8_t)~srgbf_mask;
      uint8_t eff_wide = vp->fb_color_wide_mask | srgbf_mask;

      /* Only a draw that rasterizes gets this far, so a fragment variant is
       * resolved -- and compiled, the first time -- for drawing alone. */
      struct vp_fs_variant *fsv = NULL;
      if (fs) {
         /* A colour format the fixed-function merger cannot store has to be
          * merged in software, and which merger the shader calls is decided
          * when it is translated. So the routing goes into the key rather than
          * being read at draw time from a kernel already compiled for the
          * other one. */
         struct vp_sw_routing routing = fs->fs_routing;
         const struct vp_screen *vps_tf = vp_reg_get(pipe->screen);
         /* The fixed-function merger has no second-source factors, and
          * addresses rows only, not a sparse attachment's tiles. */
         if ((vp->cur_blend && vp->cur_blend->uses_src1) || vp_fb_tiled(vp))
            routing.sw_om = true;
         for (unsigned i = 0; i < vp->fb_nr_cbufs; i++) {
            if (!vp_om_ff_routes(vp, vp_reg_get(pipe->screen), i)) {
               routing.sw_om = true;
               break;
            }
         }
         /* A multi-attachment fragment is several exports, and each one re-runs
          * the depth/stencil stage. That is only self-consistent while the stage
          * cannot change state between them, so a depth- or stencil-WRITING MRT
          * draw merges in software. Depth testing is fine: every export tests the
          * same unchanged value. The device asserts this rather than trusting the
          * driver, in both the RTL and the SimX model. */
         if (vp_fs_draw_colors(vp, fs) > 1 && vp->cur_dsa &&
             (vp->cur_dsa->depth_write ||
              vp->cur_dsa->stencil_writemask[0] ||
              vp->cur_dsa->stencil_writemask[1])) {
            routing.sw_om = true;
         }
         /* A layered draw stacks its layers on the fixed-function merger, which
          * needs every attachment to step a layer by the same whole number of
          * rows, and the stack within the merger's row range; otherwise the
          * software merger places each layer by its own stride. */
         if (fb_layers > 1u) {
            layer_rows = vp_fb_layer_rows(pipe, vp, vp->fb_height);
            if (!layer_rows ||
                (uint64_t)(fb_layers - 1u) * layer_rows + vp->fb_height >
                   (1u << VX_OM_DIM_BITS))
               routing.sw_om = true;
         }
         const uint32_t stack_h = fb_layers > 1u && layer_rows
                                ? (fb_layers - 1u) * layer_rows + vp->fb_height
                                : vp->fb_height;
         /* The export address holds x and y in power-of-two fields, so a large
          * enough render target runs off the top of the aperture window and
          * would land on another pixel's record. The record is a one-word depth
          * record for a single-attachment draw with its colour masked off
          * (vp_raster_draw), a colour+depth pair otherwise. A multisample target
          * must also fit the merger's column and pitch fields. */
         const bool depth_only = vp_fs_draw_colors(vp, fs) <= 1 &&
            (!(fs->fs_color_written & 1u) ||
             (vp->cur_blend && (vp->cur_blend->colormask & 0xfu) == 0u));
         if (!vp_om_aperture_fits(vp->fb_width, stack_h,
                                  vp_fs_zfmt(vp->fb_depth) == VP_FS_Z_FLOAT32,
                                  vp_fs_draw_colors(vp, fs), vp->fb_samples, depth_only))
            routing.sw_om = true;
         if (!vp_om_ff_samples_fit(vp))
            routing.sw_om = true;
         /* A draw the software merger takes -- for any reason above, or one
          * vp_fs_key_make sends there for a wide attachment or software
          * rasterization -- encodes every sRGB attachment in that merger, so
          * each takes the merger's float-precision sRGB format, not only one
          * that blends: the byte format converts through 8-bit linear
          * (om_encode_color), which cannot produce 73 of the 256 sRGB codes. */
         if (routing.sw_om || routing.sw_raster || eff_wide) {
            for (unsigned i = 0; i < vp->fb_nr_cbufs && i < GFX_OM_MAX_RT; i++) {
               if (vp->fb_color_format[i] == VX_OM_COLOR_FORMAT_SRGB8A8 &&
                   !((srgbf_mask >> i) & 1u)) {
                  srgbf_mask |= (uint8_t)(1u << i);
                  eff_fmt[i] = ((vp->fb_color_bgra_mask >> i) & 1u)
                             ? VX_OM_COLOR_FORMAT_SBGR8A8F : VX_OM_COLOR_FORMAT_SRGB8A8F;
               }
            }
            eff_bgra = vp->fb_color_bgra_mask & (uint8_t)~srgbf_mask;
            eff_wide = vp->fb_color_wide_mask | srgbf_mask;
         }
         /* The shader encodes an sRGB attachment the merger stores as bytes;
          * one it blends (routed there only when it converts sRGB itself) is
          * left linear for the merger to encode after the blend. */
         uint8_t srgb_mask = 0;
         uint8_t int_fmt[GFX_OM_MAX_RT] = { 0 };
         for (unsigned i = 0; i < vp->fb_nr_cbufs && i < GFX_OM_MAX_RT; i++) {
            if (vp->fb_color_format[i] == VX_OM_COLOR_FORMAT_SRGB8A8 &&
                !vp_om_srgb_blends(vp, i))
               srgb_mask |= (uint8_t)(1u << i);
            if ((vp->fb_color_int_mask >> i) & 1u)
               int_fmt[i] = (uint8_t)vp->fb_color_format[i];
         }
         uint8_t om_fmt[GFX_OM_MAX_RT] = { 0 };
         for (unsigned i = 0; i < vp->fb_nr_cbufs && i < GFX_OM_MAX_RT; i++) {
            if (vp->fb_cbufs[i])
               om_fmt[i] = (uint8_t)(eff_fmt[i] + 1u);
         }
         /* TEX format extension: the variant carries the wide-format arm of a
          * HW sample only when the draw binds a texture of a wide class, so a
          * draw of FF and narrow formats runs the A8R8G8B8 arm alone. The
          * stages resolve again when the textures are gathered below. */
         routing.tex_wide = false;
         if (vps_tf && vps_tf->has_tex_fmt && fs->fs_uses_tex && !fs->fs_bindless_tex &&
             !routing.sw_tex) {
            const unsigned ns = fs->num_tex_stages ? fs->num_tex_stages : 1u;
            for (unsigned s = 0; s < ns && !routing.tex_wide; s++) {
               if (vp_resolve_tex_from_desc(pipe, vp, fs, s) == VP_TEX_MISS && ns > 1)
                  continue;
               if (vp->cur_tex && vp->cur_tex_target != PIPE_BUFFER &&
                   vp_tex_fmt_class(vp_vx_image_format(vp_cur_tex_format(vp))) >= 2u)
                  routing.tex_wide = true;
            }
         }
         const unsigned ms_flags =
            (vp->cur_blend ? vp->cur_blend->ms_flags : 0u) |
            (fb_layers > 1u ? VP_FS_LAYERED : 0u) |
            ((vp->fb_samples > 1 && (vp->min_samples > 1 || fs->fs_sample_shading))
             ? VP_FS_MS_SAMPLE_RATE : 0u);
         struct vp_fs_variant_key key =
            vp_fs_key_make(&routing, vp->fb_samples, eff_bgra,
                           eff_wide, srgb_mask, int_fmt,
                           vp_fs_zfmt(vp->fb_depth), ms_flags, om_fmt,
                           fs->fs_dual_src, vp_fs_draw_colors(vp, fs));
         /* A merger built for the attachments' formats is an optimisation: one
          * not compiled yet takes a variant slot only while another stays free
          * for the general key, which a shader drawn into many formats shares. */
         static const uint8_t no_fmt[GFX_OM_MAX_RT];
         if (memcmp(key.om_fmt, no_fmt, sizeof no_fmt) &&
             !vp_fs_variant_find(fs, &key) &&
             fs->num_fs_variants + 1 >= vp_fs_variant_cap())
            memset(key.om_fmt, 0, sizeof key.om_fmt);
         fsv = vp_fs_variant_get(fs, &key);
      }

      struct vp_screen *vps = vp_reg_get(pipe->screen);
      /* A unit absent from the device runs in software (the FS was compiled
       * for it) rather than dropping the whole draw to llvmpipe. RASTER, OM and
       * TEX may each be HW or SW; the device path is taken as long as every unit
       * the draw needs is satisfied HW-or-SW. */
      bool fs_sw_om     = fsv && fsv->key.routing.sw_om;
      bool fs_sw_raster = fsv && fsv->key.routing.sw_raster;
      bool gfx_hw = vps && (vps->has_raster || fs_sw_raster)
                        && (vps->has_om     || fs_sw_om);
      bool tex_needed = fs && fs->fs_uses_tex && vp->cur_tex != NULL;
      /* A sampler on a TEX-less device no longer drops to llvmpipe — the FS was
       * compiled to sample in software (fs_routing.sw_tex), so the device path
       * runs HW raster + (HW/SW) OM + SW TEX. Only skip if the FS was NOT built
       * for SW texturing (e.g. caps changed under a cached shader). */
      bool fs_sw_tex = fsv && fsv->key.routing.sw_tex;
      if (gfx_hw && tex_needed && !vps->has_tex && !fs_sw_tex) {
         mesa_logw("vortexpipe: draw_vbo: device lacks TEX extension and FS not "
                   "compiled for SW texturing — skipping hardware RASTER+OM path");
         gfx_hw = false;
      }
      /* OM_SRGB (misa ext bit 18): an sRGB attachment the fragment variant left
       * linear is the merger's to encode, which only a merger with the sRGB
       * conversion does. vp_om_ff_routes has the shader encode every such
       * attachment the merger takes, so none reaches it today; a merger without
       * the conversion must never be handed one. */
      if (gfx_hw && fsv && !fs_sw_om && !vps->has_om_srgb) {
         for (unsigned i = 0; i < vp->fb_nr_cbufs && i < GFX_OM_MAX_RT; i++) {
            if (vp->fb_color_format[i] == VX_OM_COLOR_FORMAT_SRGB8A8 &&
                !((fsv->key.srgb_mask >> i) & 1u)) {
               mesa_logw("vortexpipe: draw_vbo: attachment %u needs the merger's sRGB "
                         "conversion, which the device lacks", i);
               gfx_hw = false;
            }
         }
      }
      /* A pass with no attachment at all still rasterizes for the shader's side
       * effects; its writes are discarded. */
      bool hw_path = vin_ok && !sw_raster && gfx_hw && fsv && vp->fb_color_ok &&
                     vp->fb_width && vp->fb_height;
      if (!hw_path) {
         if (!vin_ok)
            why = VP_CPU_VERTEX_INPUT;
         else if (!fs)
            why = VP_CPU_NO_FS;
         else if (fs->rtu_refused)
            why = (enum vp_cpu_reason)fs->rtu_refusal;
         else if (!fsv)
            why = VP_CPU_NO_KERNEL;
         else if (sw_raster || !gfx_hw)
            why = VP_CPU_RASTER_UNIT;
         else
            why = VP_CPU_FRAMEBUFFER;
      }

      /* Vortex hardware raster + OM path: the VS is folded into the draw —
       * vp_raster_draw runs it as stage 0, so the whole VS→setup→bin→FF→FS
       * draw is one device-orchestrated OP_DRAW with NO host round-trip (no
       * separate host-blocking VS launch). */
      if (hw_path) {
         uint32_t w = vp->fb_width, h = vp->fb_height;

         const uint32_t cull_mode = vp_cull_mode(vp->cur_rast);

         /* gather the OM state from the bound depth/blend csos */
         struct vp_om_params om = { 0 };
         /* Never zero: the merger multiplies its row stride by this. */
         om.samples = vp->fb_samples ? vp->fb_samples : 1u;
         om.color_format = eff_fmt[0];
         om.color_bpp    = vp->fb_color_bpp[0];
         /* An sRGB attachment the shader left linear is the merger's to
          * convert: its fragment variant was keyed for exactly that. */
         if (!fs_sw_om && vps->has_om_srgb) {
            for (unsigned i = 0; i < vp->fb_nr_cbufs && i < GFX_OM_MAX_RT; i++) {
               if (vp->fb_color_format[i] == VX_OM_COLOR_FORMAT_SRGB8A8 &&
                   !((fsv->key.srgb_mask >> i) & 1u))
                  om.srgb_merge_mask |= (uint8_t)(1u << i);
            }
         }
         /* With no depth/stencil attachment both tests are disabled, whatever
          * the pipeline says; the merger reads that as ALWAYS/KEEP. */
         om.depth_func   = VX_OM_DEPTH_FUNC_ALWAYS;
         om.stencil_func = VX_OM_DEPTH_FUNC_ALWAYS | (VX_OM_DEPTH_FUNC_ALWAYS << 16);
         om.stencil_fail = om.stencil_zfail = om.stencil_zpass =
            VX_OM_STENCIL_OP_KEEP | (VX_OM_STENCIL_OP_KEEP << 16);
         const bool fb_has_depth = vp->fb_depth &&
                                   util_format_has_depth(util_format_description(vp->fb_depth->format));
         const bool fb_has_stencil = vp->fb_depth &&
                                     util_format_has_stencil(util_format_description(vp->fb_depth->format));
         if (vp->cur_dsa && vp->fb_depth) {
            om.depth_test  = vp->cur_dsa->depth_test && fb_has_depth;
            om.depth_func  = vp->cur_dsa->depth_func;
            om.depth_write = vp->cur_dsa->depth_write;
            /* Pack the two faces as every consumer decodes them: front in the
             * low half, back in the high half. */
            #define VP_FACE_PACK(field) \
               (vp->cur_dsa->field[0] | (vp->cur_dsa->field[1] << 16))
            om.stencil_func      = VP_FACE_PACK(stencil_func);
            om.stencil_fail      = VP_FACE_PACK(stencil_fail);
            om.stencil_zfail     = VP_FACE_PACK(stencil_zfail);
            om.stencil_zpass     = VP_FACE_PACK(stencil_zpass);
            om.stencil_mask      = VP_FACE_PACK(stencil_mask);
            om.stencil_writemask = VP_FACE_PACK(stencil_writemask);
            #undef VP_FACE_PACK
            om.stencil_ref = (vp->cur_stencil_ref[0] & 0xffffu)
                           | (vp->cur_stencil_ref[1] << 16);
            /* An attachment without stencil passes the stencil test and
             * writes nothing, whatever the pipeline says. */
            if (!fb_has_stencil) {
               om.stencil_func = VX_OM_DEPTH_FUNC_ALWAYS | (VX_OM_DEPTH_FUNC_ALWAYS << 16);
               om.stencil_fail = om.stencil_zfail = om.stencil_zpass =
                  VX_OM_STENCIL_OP_KEEP | (VX_OM_STENCIL_OP_KEEP << 16);
               om.stencil_writemask = 0;
            }
            /* Early-Z drops quads the committed depth already occludes, before
             * the shader runs. That is only equivalent to the late test when
             * the compare is monotone in depth, the shader does not supply its
             * own depth, and no stencil write depends on the fragment arriving
             * -- a culled fragment performs no stencil op. */
            const bool monotone =
               om.depth_func == VX_OM_DEPTH_FUNC_LESS ||
               om.depth_func == VX_OM_DEPTH_FUNC_LEQUAL ||
               om.depth_func == VX_OM_DEPTH_FUNC_GREATER ||
               om.depth_func == VX_OM_DEPTH_FUNC_GEQUAL;
            /* A D16 fragment is quantized after the plane, so the raster's
             * unquantized compare could cull one the late test passes, and a
             * D32F one is not on the 24-bit plane at all. A shader
             * with side effects must run for every fragment that reaches it
             * unless it asked for the tests first. */
            om.earlyz_safe = om.depth_test && monotone
                           && !vp_fb_tiles(vp->fb_depth, vp->fb_zs_level)
                           && om.stencil_writemask == 0u
                           && !(fs && fs->fs_writes_depth)
                           && vp->fb_depth->format != PIPE_FORMAT_Z16_UNORM
                           && vp_fs_zfmt(vp->fb_depth) != VP_FS_Z_FLOAT32
                           && !(fs && fs->fs_writes_memory && !fs->fs_early_tests);
         }
         const struct vp_rast_state rs = vp_rast_state_make(vp, cull_mode, slot_zmin, slot_zmax,
                                                            vports.count, rast_mode,
                                                            pipe->screen->caps.max_point_size);
         vp_dbg("vortexpipe: rast halfz=%d near_clip=%d zkill=[%d,%d] zclamp=[%d,%d] "
                "zslots=%u bias=%d provoke=%u", rs.halfz, !rs.near_clip_off, rs.z.zkill_lo,
                rs.z.zkill_hi, rs.z.zclamp_lo, rs.z.zclamp_hi, rs.zslots,
                rs.depth_bias.enable, rs.provoke);
         /* Early-Z tests the plane depth, which a clamp then changes. */
         if (rs.z.zclamp_lo != INT32_MIN)
            om.earlyz_safe = false;
         /* A draw rasterized at the pixel centre on a multisample target runs
          * the rasterizer at one sample, so its early-Z would test one slot of
          * pixels whose every sample the merger writes. */
         if (om.samples > 1 && (rs.rast & GFX_FS_RAST_CENTRE))
            om.earlyz_safe = false;
         for (unsigned i = 0; i < rs.zslots; i++)
            if (rs.zslot[i].zclamp_lo != INT32_MIN)
               om.earlyz_safe = false;
         if (vp->cur_blend) {
            om.blend_const = vp_om_color_order(vp->cur_blend_color,
                                               eff_bgra & 1u);
            om.logic_op    = vp->cur_blend->logic_op;
            om.blend_mode = vp->cur_blend->blend_mode;
            om.blend_func = vp->cur_blend->blend_func;
            om.colormask  = vp_om_colormask_order(vp->cur_blend->colormask,
                                                  eff_bgra & 1u);
         } else {
            /* no blend cso bound: passthrough (src*ONE + dst*ZERO) */
            om.blend_mode = (VX_OM_BLEND_MODE_ADD << 16)
                          | VX_OM_BLEND_MODE_ADD;
            om.blend_func = (VX_OM_BLEND_FUNC_ZERO << 24)
                          | (VX_OM_BLEND_FUNC_ZERO << 16)
                          | (VX_OM_BLEND_FUNC_ONE  << 8)
                          | (VX_OM_BLEND_FUNC_ONE  << 0);
            om.colormask  = 0xf;
         }
         if (fs && !(fs->fs_color_written & 1u))
            om.colormask = 0;
         memcpy(om.blend_constf, vp->cur_blend_colorf, sizeof om.blend_constf);
         if (!vp_om_logic_op_applies(eff_fmt[0], om.blend_mode))
            vp_om_blend_passthrough(&om.blend_mode, &om.blend_func);
         /* Writes to an unbound attachment are discarded. */
         if (!vp->fb_color)
            om.colormask = 0;
         om.early_tests = fs && fs->fs_early_tests;
         om.depth_format = vp_om_depth_format(vp->fb_depth);
         om.stencil_export = fs && fs->fs_writes_stencil && !fs->fs_early_tests;

         /* gather the bound textures, one per TEX stage the FS samples, with
          * their real integer dims. Each stage is resolved from its own FS
          * descriptor into the cur_tex state; stage 0 goes last, so that state
          * ends on it. Only a single-stage FS may fall back to the captured
          * texture when its descriptor does not resolve: with two, the state
          * left behind is the other stage's, so the draw cannot stay on the
          * device. */
         struct vp_tex_params tex[VX_TEX_STAGE_COUNT];
         memset(tex, 0, sizeof tex);
         /* A bindless FS samples through its descriptors' sideband, never
          * through a TEX stage, so it has no stage texture to gather. */
         const bool fs_samples = fs && fs->fs_uses_tex && !fs->fs_bindless_tex;
         const unsigned num_stages = (fs_samples && fs->num_tex_stages) ? fs->num_tex_stages : 1u;
         unsigned num_tex = 0;
         for (int s = (int)num_stages - 1; s >= 0; --s) {
            const enum vp_tex_resolve res = fs_samples
               ? vp_resolve_tex_from_desc(pipe, vp, fs, (unsigned)s) : VP_TEX_MISS;
            if (fs_samples && res == VP_TEX_MISS && num_stages > 1) {
               vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
               if (ixfer) pipe_buffer_unmap(pipe, ixfer);
               why = VP_CPU_TEXTURE;
               goto llvmpipe;
            }
            /* A null descriptor's stage samples no texture: it reads zero and
             * reports no size, levels or samples (vp_raster_draw). */
            if (res == VP_TEX_NULL) {
               tex[s].width = tex[s].height = 1;
               tex[s].null_view = true;
               if (s == 0)
                  num_tex = num_stages;
               continue;
            }
            /* An integer texture with no device decode must leave the device
             * path: the TEX unit's A8R8G8B8 pack has no form for it, and the host
             * upload's util_format_read_4ub has no 8-unorm unpack for a
             * pure-integer format. The test sits after the per-draw resolve so
             * it sees the texture this draw samples. */
            if (fs_samples && vp->cur_tex &&
                util_format_is_pure_integer(vp_cur_tex_format(vp)) &&
                vp_vx_tex_format(vp_cur_tex_format(vp), NULL) == VX_TEX_FORMAT_A8R8G8B8) {
               vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
               if (ixfer) pipe_buffer_unmap(pipe, ixfer);
               why = VP_CPU_TEXTURE;
               goto llvmpipe;
            }
            if (fs_samples && vp->cur_tex) {
               if (vp->cur_tex->width0 && vp->cur_tex->height0) {
                  vp_tex_params_init(&tex[s], vp->cur_tex, vp_cur_tex_format(vp),
                                     vp->cur_tex_target, vp->cur_tex_layers,
                                     vp->cur_tex_swizzle, vp->cur_sampler);
                  if (s == 0)
                     num_tex = num_stages;
               }
            }
         }

         /* The merger's targets: every layer the pass reaches -- all of a
          * layered draw's, or up to a multiview pass' last view, each view
          * rendering into its own layer -- in place, or in the pass' resident
          * planes. num_color is the min of what the shader writes and what the
          * framebuffer binds; above one, every attachment is merged in
          * software. */
         const uint8_t vmask = vp->fb_viewmask;
         const unsigned pass_layers = vmask ? (unsigned)util_last_bit(vmask) : fb_layers;
         unsigned num_color = vp_fs_draw_colors(vp, fs);
         if (num_color > GFX_OM_MAX_RT) num_color = GFX_OM_MAX_RT;
         struct vp_fb_target ctgt[GFX_OM_MAX_RT], ztgt;
         uint64_t tex_dev[VX_TEX_STAGE_COUNT] = { 0 };
         bool drew = vp_fb_ensure(pipe, vp, w, h, pass_layers, num_color, ctgt, &ztgt);
         /* Views of a multiview pass the device rendered, kept when a later view
          * fails so that what they wrote is not lost. */
         uint8_t views_done = 0;
         uint64_t color_dev = ctgt[0].dev, depth_dev = ztgt.dev;
         vp_om_bind_targets(&om, ctgt, &ztgt);
         om.layers = fb_layers;
         om.layer_rows = fb_layers > 1u ? layer_rows : 0u;
         /* RASTER's early depth test reads the depth plane at the layer's own
          * row, which only the merger moves to the primitive's layer. */
         if (fb_layers > 1u)
            om.earlyz_safe = false;
         for (int s = (int)num_tex - 1; drew && s >= 0; --s) {
            if (tex[s].null_view)
               continue;
            if (num_tex > 1)
               drew = vp_resolve_tex_from_desc(pipe, vp, fs, (unsigned)s) == VP_TEX_VIEW;
            if (!drew)
               break;
            if (vp->cur_tex_target == PIPE_BUFFER) {
               drew = vp_tex_buffer_view(pipe, vp, vp->cur_tex, vp_cur_tex_format(vp),
                                         vp->cur_tex_buf_offset, vp->cur_tex_buf_size,
                                         &tex[s], &tex_dev[s]);
            } else {
               drew = vp_tex_ensure(pipe, vp, vp->cur_tex, vp_cur_tex_format(vp), !fs_sw_tex,
                                    &tex[s], &tex_dev[s]);
               /* Sampler-view baseMipLevel: re-base the (view-independent) resident
                * chain so the shader's level 0 is resource level N. Offset the base
                * to level N, make mip_off relative to it (level i -> resource level
                * N+i), and report the base-level dims. Both the SW sampler and the
                * HW TEX DCRs read these, so the two paths stay consistent. */
               if (drew) {
                  vp_tex_rebase_level(&tex[s], &tex_dev[s], vp->cur_tex_first_level,
                                      vp->cur_tex_last_level);
                  vp_tex_view_units(&tex[s], vp->cur_tex->format, vp_cur_tex_format(vp));
                  vp_tex_first_layer(&tex[s], vp->cur_tex_first_layer);
               }
            }
         }

         /* A draw whose FS writes >1 colour output AND targets >1 bound
          * attachment merges each attachment through gfx_om_fragment_mrt_sw
          * (SW OM). */
         struct vp_mrt_params mrt;
         memset(&mrt, 0, sizeof mrt);
         bool use_mrt = drew && num_color > 1;
         if (use_mrt) {
            mrt.num_color = num_color;
            vp_mrt_bind_targets(&mrt, ctgt);
            for (unsigned k = 0; k < num_color; k++) {
               /* Every per-attachment value expressed in channel order is
                * swizzled to that attachment's own, so the merger and the DCR
                * writes downstream stay a mechanical widening of what they are
                * handed. The blend constant is pipeline-wide in Vulkan, but its
                * order is not, so each target gets its own permutation of it. */
               /* An unbound attachment, or one the shader leaves unwritten,
                * gets no writes, through RT0's plane as a placeholder address. */
               if (!vp_mrt_bound(vp, k) || !((fs->fs_color_written >> k) & 1u)) {
                  mrt.color_format[k] = VX_OM_COLOR_FORMAT_A8R8G8B8;
                  mrt.blend_mode[k]   = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
                  mrt.blend_func[k]   = (VX_OM_BLEND_FUNC_ZERO << 24)
                                      | (VX_OM_BLEND_FUNC_ZERO << 16)
                                      | (VX_OM_BLEND_FUNC_ONE  << 8)
                                      | (VX_OM_BLEND_FUNC_ONE  << 0);
                  mrt.colormask[k]    = 0;
                  continue;
               }
               const bool kbgra = (eff_bgra >> k) & 1u;
               mrt.color_format[k] = eff_fmt[k];
               mrt.blend_const[k]  = vp_om_color_order(vp->cur_blend_color,
                                                       kbgra);
               if (vp->cur_blend) {
                  mrt.blend_mode[k] = vp->cur_blend->rt_blend_mode[k];
                  mrt.blend_func[k] = vp->cur_blend->rt_blend_func[k];
                  mrt.colormask[k]  =
                     vp_om_colormask_order(vp->cur_blend->rt_colormask[k],
                                           kbgra);
                  if (!vp_om_logic_op_applies(mrt.color_format[k], mrt.blend_mode[k]))
                     vp_om_blend_passthrough(&mrt.blend_mode[k], &mrt.blend_func[k]);
               } else {
                  mrt.blend_mode[k] = (VX_OM_BLEND_MODE_ADD << 16) | VX_OM_BLEND_MODE_ADD;
                  mrt.blend_func[k] = (VX_OM_BLEND_FUNC_ZERO << 24)
                                    | (VX_OM_BLEND_FUNC_ZERO << 16)
                                    | (VX_OM_BLEND_FUNC_ONE  << 8)
                                    | (VX_OM_BLEND_FUNC_ONE  << 0);
                  mrt.colormask[k]  = 0xf;
               }
            }
         }
         /* Gather the fragment stage's bound constant buffers (push
          * constants at index 0, descriptor set-0 blob at 1, UBOs at their
          * bound index) so vp_raster_draw can upload them + build the resident
          * FS descriptor table. Mapped only across the synchronous draw. */
         struct vp_fs_consts fs_consts;
         memset(&fs_consts, 0, sizeof(fs_consts));
         fs_consts.descs     = fs->descs;
         fs_consts.num_descs = fs->num_descs;
         fs_consts.uses_addr_table = fs->uses_addr_table;
         struct pipe_transfer *cbxfer[GFX_FS_DESC_SLOTS] = { NULL };
         for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
            if (!vp->fs_cbuf[i] || !vp->fs_cbuf_sz[i])
               continue;
            void *m = pipe_buffer_map(pipe, vp->fs_cbuf[i], PIPE_MAP_READ,
                                      &cbxfer[i]);
            if (!m) { cbxfer[i] = NULL; continue; }
            fs_consts.data[i] = (const uint8_t *)m + vp->fs_cbuf_off[i];
            fs_consts.size[i] = vp->fs_cbuf_sz[i];
            /* A shader sampling several textures reaches each through its own
             * bindless descriptor rather than the single stage-0 one. */
            if ((fs->fs_bindless_tex || fs->typeless_indexed) && drew &&
                !vp_build_tex_heap(pipe, vp, fs->descs, fs->num_descs, (int)i,
                                   fs_consts.data[i], fs_consts.size[i],
                                   fs->fs_bindless_tex, fs->typeless_indexed,
                                   fs->fs_bindless_tex && ((fs->tex_handle_blobs >> i) & 1u),
                                   &fs_consts.heap[i])) {
               mesa_loge("vortexpipe: fragment shader textures could not be made "
                         "resident");
               drew = false;
            }
         }
         if (drew && !vp_build_tex_pairs(pipe, vp, fs->tex_pairs, fs->num_tex_pairs,
                                         fs_consts.data, fs_consts.size, &fs_consts.pairs)) {
            mesa_loge("vortexpipe: fragment shader texture/sampler pairs could not be "
                      "made resident");
            drew = false;
         }
         fs_consts.num_pairs = fs->num_tex_pairs;
         if (drew && !vp_build_tex_partners(pipe, vp, fs->tex_partners,
                                            fs->num_tex_partners, fs_consts.data,
                                            fs_consts.size, &fs_consts.partners)) {
            mesa_loge("vortexpipe: fragment shader texture partners could not be "
                      "made resident");
            drew = false;
         }
         /* Same gather for the vertex stage, which needs its own table. */
         struct vp_fs_consts vs_consts, gs_consts;
         struct pipe_transfer *vscbxfer[GFX_FS_DESC_SLOTS] = { NULL };
         struct pipe_transfer *gscbxfer[GFX_FS_DESC_SLOTS] = { NULL };
         memset(&vs_consts, 0, sizeof vs_consts);
         memset(&gs_consts, 0, sizeof gs_consts);
         /* A mesh draw's task and mesh tables take the two stage slots. */
         if (ms) {
            drew = vp_vs_consts_gather(pipe, vp, ms, PIPE_SHADER_MESH, drew, &vs_consts,
                                       vscbxfer, &why) && drew;
            msp.ms_consts = &vs_consts;
            if (ts) {
               drew = vp_vs_consts_gather(pipe, vp, ts, PIPE_SHADER_TASK, drew, &gs_consts,
                                          gscbxfer, &why) && drew;
               msp.ts_consts = &gs_consts;
            }
         } else {
            drew = vp_vs_consts_gather(pipe, vp, vs, PIPE_SHADER_VERTEX, drew, &vs_consts,
                                       vscbxfer, &why) && drew;
         }
         if (gs) {
            drew = vp_vs_consts_gather(pipe, vp, gs, PIPE_SHADER_GEOMETRY, drew, &gs_consts,
                                       gscbxfer, &why) && drew;
            gsp.consts = &gs_consts;
         }
         struct vp_fs_consts tcs_consts, tes_consts;
         struct pipe_transfer *tcxfer[GFX_FS_DESC_SLOTS] = { NULL };
         struct pipe_transfer *texfer[GFX_FS_DESC_SLOTS] = { NULL };
         memset(&tcs_consts, 0, sizeof tcs_consts);
         memset(&tes_consts, 0, sizeof tes_consts);
         if (tess) {
            drew = vp_vs_consts_gather(pipe, vp, tcs, PIPE_SHADER_TESS_CTRL, drew, &tcs_consts,
                                       tcxfer, &why) && drew;
            drew = vp_vs_consts_gather(pipe, vp, tes, PIPE_SHADER_TESS_EVAL, drew, &tes_consts,
                                       texfer, &why) && drew;
            tsp.tcs_consts = &tcs_consts;
            tsp.tes_consts = &tes_consts;
         }
         if (drew && !vp_storage_images_addressable(pipe->screen, vp, fs->descs, fs->num_descs,
                                                    fs->indexed_cbufs,
                                                    fs_consts.data, fs_consts.size)) {
            why = VP_CPU_SPARSE;
            drew = false;
         }
         if (drew) {
            /* Claim the fixed FS device address for this variant, releasing
             * whichever image held it -- a compute kernel included, since both
             * stages link at that base: the draw below loads the module only
             * when the handle is null, and an overlapping reservation is
             * rejected. Switching variants inside this CSO is left to
             * vp_fs_variant_make_resident, which releases only on a real
             * change. */
            if (vp->startup_fs_owner != fs || vp->startup_fs_is_compute) {
               vp_release_startup_fs(vp);
            }
            vp_fs_variant_make_resident(fs, (int)(fsv - fs->fs_variants));
            vp->startup_fs_owner = fs;
            vp->startup_fs_is_compute = false;
            /* One draw per view of a multiview pass, with that view as
             * gl_ViewIndex and its layer's images as the targets; one draw for
             * any other pass, a layered one included. */
            uint8_t drawn_views = 0;
            const unsigned replays = vmask ? 8u : 1u;
            /* The capture runs in the first replay only: one draw, captured once. */
            struct vp_xfb_params xfbp;
            const unsigned ts_per = tess ? vp_prim_verts((enum mesa_prim)tes->tes_info.prim)
                                         : 0u;
            const bool xfb_ok = vp_xfb_params_make(vp, lay,
                                                   gs ? gs->gs_info.out_verts
                                                      : tess ? ts_per
                                                      : vp_prim_own_verts(info->mode),
                                                   gs ? gs->gs_info.out_verts
                                                      : tess ? ts_per
                                                      : vp_prim_verts(info->mode),
                                                   rs.query_block, &xfbp);
            if (!xfb_ok) {
               mesa_loge("vortexpipe: transform-feedback buffers could not be made "
                         "resident");
               drew = false;
            }
            uint32_t xfb_flips = 0;
            xfbp.commits = &xfb_flips;
            bool xfb_pending = xfb_ok && xfbp.mask != 0;
            /* A byte-count draw takes the device as a plain list of one
             * instance in one view, capturing nothing; otherwise the host
             * reads its counter (vp_draw_byte_count). */
            struct vp_byte_count *bc = vp->byte_count;
            if (bc && (gs || tess || ms || iap || info->instance_count != 1 || vmask ||
                       xfb_pending)) {
               drew = false;
            } else if (bc) {
               cond.count_addr   = bc->counter_addr;
               cond.count_bias   = bc->bias;
               cond.count_stride = bc->stride;
               cond.count_per    = bc->per;
               cond.count_out    = bc->out;
            }
            for (unsigned v = 0; xfb_ok && v < replays && (drew || !bc); v++) {
               if (vmask && !(vmask & (1u << v))) {
                  continue;
               }
               if (vmask) {
                  struct vp_fb_target vc[GFX_OM_MAX_RT], vz = ztgt;
                  for (unsigned k = 0; k < GFX_OM_MAX_RT; k++) {
                     vc[k] = ctgt[k];
                     if (vc[k].dev)
                        vc[k].dev += (uint64_t)v * vc[k].layer_stride;
                  }
                  if (vz.dev)
                     vz.dev += (uint64_t)v * vz.layer_stride;
                  color_dev = vc[0].dev;
                  depth_dev = vz.dev;
                  vp_om_bind_targets(&om, vc, &vz);
                  om.layers = 1u;
                  om.layer_rows = 0u;
                  if (use_mrt)
                     vp_mrt_bind_targets(&mrt, vc);
               }
               gsp.query_block = rs.query_block;
               tsp.query_block = rs.query_block;
               ts_made = 0;
               msp.query_block = rs.query_block;
               vp_claim_stage_slots(vp, ms != NULL);
               drew = vp_raster_draw(pipe->screen, vp->dev, vp->raster_pool,
                                     vs ? vs->vxbin : NULL, vs ? vs->vxbin_size : 0,
                                     vs ? &vs->vx_module : NULL, vs ? &vs->vx_kernel : NULL,
                                     fsv->vxbin, fsv->vxbin_size,
                                     &fsv->vx_module, &fsv->vx_kernel,
                                     ms ? 0u : count, indexed ? 0u : draws[0].start,
                                     info->instance_count, info->start_instance,
                                     vs ? &vs->vs_layout : lay,
                                     vs && vs->vs_layout.needs_vertex_input ? &vin
                                                                            : NULL,
                                     iap,
                                     color_dev, depth_dev, w, h, &om,
                                     num_tex, tex_dev, tex,
                                     &rs, vmask ? v : 0u, drawid_offset,
                                     info->index_size ? draws[0].index_bias
                                                      : (int32_t)draws[0].start,
                                     fs_sw_tex, fs_sw_om,
                                     fs_sw_raster, &vports,
                                     &fs_consts, &vs_consts,
                                     use_mrt ? &mrt : NULL,
                                     xfb_pending ? &xfbp : NULL,
                                     gs ? &gsp : NULL, tess ? &tsp : NULL, ms ? &msp : NULL,
                                     &cond);
               if (drew && xfb_pending) {
                  vp_xfb_committed(vp, &xfbp, xfb_flips);
                  xfb_pending = false;
                  xfb_captured = true;
               }
               if (drew && bc)
                  bc->taken = true;
               else if (drew && !ms)
                  vp_count_draw(vp, info, vertices, 1u, xfb_counts, iap && ia.restart, gsi,
                                tess ? &tsp : NULL);
               if (drew)
                  drawn_views |= vmask ? (uint8_t)(1u << v) : 0u;
               if (!drew) {
                  break;
               }
            }
            /* Views the device finished before one failed: llvmpipe draws only
             * the rest, or it would blend and count the finished ones twice. */
            if (!drew && drawn_views)
               lp_views = vmask & ~drawn_views;
            views_done = drawn_views;
         }
         for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++)
            if (cbxfer[i]) pipe_buffer_unmap(pipe, cbxfer[i]);
         for (unsigned i = 0; i < GFX_FS_DESC_SLOTS; i++) {
            free((void *)fs_consts.heap[i].slot);
            free((void *)fs_consts.heap[i].entries);
            free((void *)fs_consts.heap[i].formats);
         }
         free((void *)fs_consts.pairs);
         vp_tex_partners_free(&fs_consts.partners);
         vp_vs_consts_release(pipe, &vs_consts, vscbxfer);
         vp_vs_consts_release(pipe, &gs_consts, gscbxfer);
         vp_vs_consts_release(pipe, &tcs_consts, tcxfer);
         vp_vs_consts_release(pipe, &tes_consts, texfer);
         if (drew || views_done) {
            /* An attachment rendered in place has changed under any copy of it,
             * and the resident planes are ahead of their attachments -- also
             * when only some views of a multiview pass were rendered, which the
             * fallback's sync-out must then carry back. */
            for (unsigned i = 0; i < vp->fb_state.nr_cbufs; i++) {
               if (vp->fb_state.cbufs[i])
                  vp_device_wrote(pipe, vp->fb_state.cbufs[i]->texture);
            }
            if (vp->fb_state.zsbuf)
               vp_device_wrote(pipe, vp->fb_state.zsbuf->texture);
            vp->rfb_dirty = true;
            vp->rfb_zdirty |= om.depth_test && om.depth_write;
            vp->rfb_sdirty |= om.stencil_writemask != 0u;
         }
         if (drew) {
            vp->draws_device++;
            if (tess) {
               (*(tsp.static_levels ? &vp->ts_draws_static : &vp->ts_draws_dynamic))++;
            }
            vp_dbg("vortexpipe: draw_vbo -> Vortex VS+RASTER+OM (one OP_DRAW) "
                   "(%u verts x %u instances from %u, %ux%u, depth_test=%d, early_tests=%d, "
                   "earlyz=%d, textures=%u)",
                   count, info->instance_count, info->start_instance, w, h,
                   om.depth_test, om.early_tests, om.earlyz_safe, num_tex);
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            if (ixfer) pipe_buffer_unmap(pipe, ixfer);
            return;
         }
         if (lp_views) {
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            if (ixfer) pipe_buffer_unmap(pipe, ixfer);
            goto llvmpipe;
         }
         /* The host draws a byte-count draw the device did not take. */
         if (vp->byte_count) {
            vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
            if (ixfer) pipe_buffer_unmap(pipe, ixfer);
            return;
         }
         /* hw path failed → fall through to VS-on-Vortex + llvmpipe raster */
      }

      /* Rasterizing on llvmpipe is a fallback like any other, even with the
       * vertex stage on the device. */
      if (vp_strict_mode()) {
         vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
         if (ixfer) pipe_buffer_unmap(pipe, ixfer);
         goto llvmpipe;
      }

      /* Taking an llvmpipe path: flush any resident hw renders back to the
       * colour resource (so llvmpipe composites on top) and drop the resident
       * buffers (the next hw draw re-initialises from the resource). */
      vp_fb_invalidate(pipe, vp);
      /* llvmpipe writes host allocations directly and reports none of them, so
       * every resident device copy is now suspect and must re-upload. */
      vp_screen_resident_dirty_all(pipe->screen);

      /* fallback: run the VS on Vortex as a standalone launch, read its output
       * back to a host vertex buffer and rasterize on llvmpipe (unsupported
       * state / no hardware raster). Indexed draws skip this path — the
       * standalone VS launch does not resolve the index buffer — and drop
       * straight to the llvmpipe indexed draw. Instanced draws also skip it (the
       * standalone launch runs one instance only, with no base instance);
       * llvmpipe handles instancing. STRICT refuses it, since llvmpipe still
       * rasterizes. */
      if (vin_ok && !dev_indexed && info->instance_count == 1 &&
          info->start_instance == 0 && !vp_strict_mode() && !xfb_on && !gs && !tess && !ms) {
         vx_buffer_h vsbuf  = NULL;
         uint64_t    vsaddr = 0;
         if (vp_launch_vs(pipe->screen, vp->dev, vs->vxbin, vs->vxbin_size,
                          count, count * stride,
                          vs->vs_layout.needs_vertex_input ? &vin : NULL,
                          &vsbuf, &vsaddr)) {
            void *xverts = malloc((size_t)count * stride);
            if (xverts &&
                vp_buffer_readback(vp->dev, vsbuf, xverts,
                                   (uint32_t)((size_t)count * stride)) &&
                vp_draw_passthrough(vp, pipe, info, drawid_offset,
                                    xverts, count)) {
               vp_dbg("vortexpipe: draw_vbo ran the %u-vertex VS on Vortex "
                      "(llvmpipe raster)", count);
               vp->draws_cpu++;
               vp_cpu_work(vp, "draw_vbo", why, false);
               free(xverts);
               vx_buffer_release(vsbuf);
               vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
               return;
            }
            free(xverts);
            if (vsbuf) vx_buffer_release(vsbuf);
         }
      }
      vp_unmap_vertex_input(pipe, vxfers, vin.num_bufs);
      if (ixfer) pipe_buffer_unmap(pipe, ixfer);
   }

llvmpipe:
   /* The host draws a byte-count draw the device did not take, from its counter. */
   if (vp->byte_count)
      return;
   /* The device already drew the workgroups ahead of first_mesh; llvmpipe can
    * only draw a whole grid, which would draw and count them again. */
   if (mdev && mdev->first_mesh) {
      mesa_loge("vortexpipe: draw_mesh_tasks: the mesh workgroups from %u on cannot run "
                "on the device; they are not drawn", mdev->first_mesh);
      return;
   }
   vp->draws_cpu++;
   if (vp_cpu_work(vp, mesh_grid ? "draw_mesh_tasks" : "draw_vbo", why, true))
      return;
   /* sync + drop any resident hw renders before llvmpipe draws into the FB. */
   vp_fb_invalidate(pipe, vp);
   /* llvmpipe writes host allocations directly and reports none of them, so
    * every resident device copy is suspect from here on. */
   vp_screen_resident_dirty_all(pipe->screen);
   /* A draw the device already captured is redrawn with no stream-output
    * target, so nothing is captured or counted a second time; the filled sizes
    * stay the device's. */
   if (xfb_captured)
      vp->lp_set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_UNKNOWN);
   else
      vp_xfb_before_llvmpipe(vp);
   if (mdev && mdev->record) {
      vp_draw_mesh_command_llvmpipe(pipe, vp, drawid_offset, mdev);
   } else if (mesh) {
      vp->lp_draw_mesh_tasks(pipe, drawid_offset, mesh);
   } else if (lp_views) {
      struct pipe_framebuffer_state rest = vp->fb_state;
      rest.viewmask = lp_views;
      vp->lp_set_framebuffer_state(pipe, &rest);
      vp->lp_draw_vbo(pipe, info, drawid_offset, indirect, draws, num_draws);
      vp->lp_set_framebuffer_state(pipe, &vp->fb_state);
   } else {
      vp->lp_draw_vbo(pipe, info, drawid_offset, indirect, draws, num_draws);
   }
   if (xfb_captured) {
      const unsigned append[PIPE_MAX_SO_BUFFERS] = { ~0u, ~0u, ~0u, ~0u };
      vp->lp_set_stream_output_targets(pipe, vp->num_so_targets, vp->so_targets, append,
                                       MESA_PRIM_UNKNOWN);
   }
}

/* present / sync point: copy any resident hw renders back to the colour
 * resource before llvmpipe flushes, so a present / readback observes them.
 *
 * It also ends a submission. lavapipe keeps every allocation persistently
 * mapped, so the host can rewrite one between submissions with no call
 * reaching the driver, and Vulkan makes those writes visible to the next
 * submission: every device copy of mappable memory is suspect from here on. */
static void
vp_flush(struct pipe_context *pipe, struct pipe_fence_handle **fence,
         unsigned flags)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_fb_sync_out(pipe, vp);
   vp->lp_flush(pipe, fence, flags);
   vp_screen_resident_dirty_mapped(pipe->screen);
}

static void
vp_context_destroy(struct pipe_context *pipe)
{
   struct vp_context *vp = vp_reg_get(pipe);
   void (*lp_destroy)(struct pipe_context *) = vp->lp_context_destroy;

   /* Work placement for this context, in one machine-readable line the smoke
    * harness greps: <on device>/<total> for each of dispatch and draw. */
   const bool attrib = getenv("VORTEXPIPE_ATTRIB") != NULL;
   if (attrib) {
      const struct vp_xfer_stats *b = &vp->xfer_base;
      fprintf(stderr, "vortexpipe-attrib: launches=%u/%u draws=%u/%u up=%" PRIu64
              " down=%" PRIu64 " conv=%" PRIu64 " finish=%" PRIu64 " planes=%" PRIu64 "\n",
              vp->launches_device, vp->launches_device + vp->launches_cpu,
              vp->draws_device, vp->draws_device + vp->draws_cpu,
              p_atomic_read(&vp_xfer.up_bytes) - b->up_bytes,
              p_atomic_read(&vp_xfer.down_bytes) - b->down_bytes,
              p_atomic_read(&vp_xfer.conv_bytes) - b->conv_bytes,
              p_atomic_read(&vp_xfer.finishes) - b->finishes,
              p_atomic_read(&vp_xfer.plane_syncs) - b->plane_syncs);
   }
   if (attrib)
      fprintf(stderr, "vortexpipe-hostread: dispatch=%u cond=%u mesh=%u bytecount=%u\n",
              vp->host_dispatch_reads, vp->host_cond_reads, vp->host_mesh_reads,
              vp->host_bytecount_reads);
   if (attrib && (vp->ts_draws_static || vp->ts_draws_dynamic))
      fprintf(stderr, "vortexpipe-tess: static=%u dynamic=%u\n", vp->ts_draws_static,
              vp->ts_draws_dynamic);
   /* Every llvmpipe execution this context made, by reason, in one line. */
   if (attrib || (vp_strict_mode() && vp->cpu_reported)) {
      char line[512];
      int n = snprintf(line, sizeof line, "vortexpipe-cpu:");
      for (unsigned r = 0; r < VP_CPU_REASON_COUNT; r++) {
         if (vp->cpu_work[r] && n > 0 && (size_t)n < sizeof line)
            n += snprintf(line + n, sizeof line - n, " %s=%u",
                          vp_cpu_reason_name[r], vp->cpu_work[r]);
      }
      fprintf(stderr, "%s\n", line);
   }

   util_unreference_framebuffer_state(&vp->fb_state);
   free(vp->counting_queries);
   if (vp->query_block)
      vx_buffer_release(vp->query_block);
   if (vp->xfb_state)
      vx_buffer_release(vp->xfb_state);
   vp->counting_queries = NULL;
   vp->n_counting_queries = 0;
   vp->counting_queries_cap = 0;

   /* release the cached draw-integration objects (need a
    * live pipe) */
   if (vp->passthrough_vs)
      vp->lp_delete_vs_state(pipe, vp->passthrough_vs);
   if (vp->velems)
      pipe->delete_vertex_elements_state(pipe, vp->velems);

   /* Residency: flush + release the resident framebuffer + texture. */
   vp_fb_invalidate(pipe, vp);
   for (unsigned i = 0; i < vp->n_views; i++)
      pipe_resource_reference(&vp->views[i].res, NULL);
   free(vp->views);
   free(vp->image_functions);
   free(vp->samplers);
   free(vp->sampler_valid);

   /* release the persistent front-end pool's device buffers (the screen
    * still holds the device open until its own teardown). */
   vp_raster_pool_destroy(vp->raster_pool);

   /* llvmpipe_destroy tears down util_blitter, which calls back into
    * our delete_*_state hooks -- and those need `vp`. So destroy the
    * llvmpipe context first, then drop vortexpipe's own state. */
   lp_destroy(pipe);
   vp_reg_del(pipe);
   FREE(vp);
}

/* ---- host writes invalidate the device's copy ---------------------------- *
 * A resident device buffer may only skip its upload while the host bytes it
 * mirrors are unchanged. The wrappers below are every route by which gallium
 * hands llvmpipe a write to a resource's contents; anything not listed here
 * must leave the range dirty, which is why the flag defaults that way.
 *
 * The list is the contract, and it is easy to under-fill: a buffer-to-image
 * copy reaches resource_copy_region rather than any of the subdata or map
 * entry points, and a driver that stopped at those would serve a storage image
 * its previous dispatch's texels with nothing to indicate it. Where the write
 * region is not trivially a byte range in the resource -- a texel box, a
 * surface rectangle -- the whole resource is invalidated rather than guessed
 * at: over-invalidating costs an upload, under-invalidating is silent. */

/* A device write to `res` where it lives: copies built from its texels are out
 * of date, its own device copy is not. */
static void
vp_device_wrote(struct pipe_context *pipe, struct pipe_resource *res)
{
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (res && vp_resource_host_range(res, &base, &total))
      vp_screen_tex_mirror_stale(pipe->screen, base, total);
}

static void
vp_dirty_resource(struct pipe_context *pipe, struct pipe_resource *res)
{
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (res && vp_resource_host_range(res, &base, &total)) {
      vp_screen_resident_dirty(pipe->screen, base, total);
   }
}

static void
vp_buffer_subdata(struct pipe_context *pipe, struct pipe_resource *res,
                  unsigned usage, unsigned offset, unsigned size,
                  const void *data)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->lp_buffer_subdata(pipe, res, usage, offset, size, data);
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (vp_resource_host_range(res, &base, &total)) {
      vp_screen_resident_dirty(pipe->screen, base + offset, size);
   }
}

static void
vp_texture_subdata(struct pipe_context *pipe, struct pipe_resource *res,
                   unsigned level, unsigned usage, const struct pipe_box *box,
                   const void *data, unsigned stride, uintptr_t layer_stride)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp->lp_texture_subdata(pipe, res, level, usage, box, data, stride,
                          layer_stride);
   /* A resident mirror is keyed on the host range an image descriptor handed
    * over, which is a level's base rather than the resource's, so the whole
    * resource is invalidated rather than the box: narrowing it would need the
    * level's byte range, and being wrong there is a stale texel with no
    * diagnostic. */
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (vp_resource_host_range(res, &base, &total)) {
      vp_screen_resident_dirty(pipe->screen, base, total);
   }
}

/* Serves both buffer_unmap and texture_unmap -- llvmpipe implements them with
 * one function, and the difference that matters here is that a buffer's box is
 * a byte range while a texture's is in texels. */
static void
vp_transfer_unmap(struct pipe_context *pipe, struct pipe_transfer *xfer)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* Read the transfer before handing it over -- unmap frees it. */
   const bool wrote = (xfer->usage & PIPE_MAP_WRITE) != 0;
   struct pipe_resource *res = xfer->resource;
   const bool is_buffer = res && res->target == PIPE_BUFFER;
   const unsigned offset = xfer->box.x;
   const unsigned size   = xfer->box.width;
   vp->lp_buffer_unmap(pipe, xfer);
   if (!wrote) {
      return;
   }
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (res && vp_resource_host_range(res, &base, &total)) {
      if (is_buffer) {
         vp_screen_resident_dirty(pipe->screen, base + offset, size);
      } else {
         vp_screen_resident_dirty(pipe->screen, base, total);
      }
   }
}

static bool vp_clear_texture_device(struct pipe_context *pipe, struct vp_context *vp,
                                    struct pipe_resource *res, unsigned level,
                                    const struct pipe_box *box, const void *data);
static bool vp_clear_rt_device(struct pipe_context *pipe, struct vp_context *vp,
                               struct pipe_surface *dst,
                               const union pipe_color_union *color,
                               unsigned x, unsigned y, unsigned w, unsigned h,
                               const struct vp_dev_args *pred);
static bool vp_clear_zs_device(struct pipe_context *pipe, struct vp_context *vp,
                               struct pipe_surface *dst, unsigned flags,
                               double depth, unsigned stencil,
                               unsigned x, unsigned y, unsigned w, unsigned h,
                               const struct vp_dev_args *pred);
static bool vp_render_cond_skips(struct pipe_context *pipe, struct vp_context *vp);

static void
vp_clear_texture(struct pipe_context *pipe, struct pipe_resource *res,
                 unsigned level, const struct pipe_box *box, const void *data)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   if (!vp_clear_texture_device(pipe, vp, res, level, box, data)) {
      if (!vp_cpu_work(vp, "clear_texture", VP_CPU_CLEAR, true)) {
         vp->lp_clear_texture(pipe, res, level, box, data);
      }
   }
   vp_dirty_resource(pipe, res);
}

static void
vp_clear_render_target(struct pipe_context *pipe, struct pipe_surface *dst,
                       const union pipe_color_union *color,
                       unsigned dstx, unsigned dsty,
                       unsigned width, unsigned height,
                       bool render_condition_enabled)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   struct vp_dev_args cond = { 0 };
   if (render_condition_enabled &&
       vp_render_cond_resolve(pipe, vp, &cond) == VP_COND_SKIP)
      return;
   if (!vp_clear_rt_device(pipe, vp, dst, color, dstx, dsty, width, height, &cond)) {
      if (!vp_cpu_work(vp, "clear_render_target", VP_CPU_CLEAR, true)) {
         vp->lp_clear_render_target(pipe, dst, color, dstx, dsty, width, height,
                                    render_condition_enabled);
      }
   }
   vp_dirty_resource(pipe, dst ? dst->texture : NULL);
}

static void
vp_clear_depth_stencil(struct pipe_context *pipe, struct pipe_surface *dst,
                       unsigned clear_flags, double depth, unsigned stencil,
                       unsigned dstx, unsigned dsty,
                       unsigned width, unsigned height,
                       bool render_condition_enabled)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   struct vp_dev_args cond = { 0 };
   if (render_condition_enabled &&
       vp_render_cond_resolve(pipe, vp, &cond) == VP_COND_SKIP)
      return;
   if (!vp_clear_zs_device(pipe, vp, dst, clear_flags, depth, stencil,
                           dstx, dsty, width, height, &cond)) {
      if (!vp_cpu_work(vp, "clear_depth_stencil", VP_CPU_CLEAR, true)) {
         vp->lp_clear_depth_stencil(pipe, dst, clear_flags, depth, stencil,
                                    dstx, dsty, width, height,
                                    render_condition_enabled);
      }
   }
   vp_dirty_resource(pipe, dst ? dst->texture : NULL);
}

/* Host byte layout of one level of a resource: where it starts and how its
 * rows and slices (3D slices, cube faces, array layers) are pitched. A
 * multisample texture holds `samples` such planes, `sample_stride` apart. A
 * level of a sparse texture that linear addressing does not follow is tiled:
 * `shape` is its tile shape (0 for every other level), `wb` x `hb` its extent
 * in blocks, and `level_bytes` the bytes of its tiles from `base`. */
struct vp_copy_geom {
   uint8_t *base;
   uint32_t row_pitch;
   uint64_t slice_pitch;
   unsigned samples;
   uint64_t sample_stride;
   uint32_t shape;
   uint32_t wb, hb;
   uint64_t level_bytes;
};

/* The host layout of `res` at `level`, after waiting for llvmpipe's queued
 * work on it, which may still be reading or writing that host copy. */
static bool
vp_copy_geom_of(struct pipe_context *pipe, struct pipe_resource *res,
                unsigned level, bool write, struct vp_copy_geom *g)
{
   struct llvmpipe_resource *lpr = llvmpipe_resource(res);
   llvmpipe_flush_resource(pipe, res, level, !write, true, false, "vortexpipe transfer");
   g->samples = 1;
   g->sample_stride = 0;
   g->shape = 0;
   if (res->target == PIPE_BUFFER) {
      g->base = lpr->data;
      g->row_pitch = res->width0;
      g->slice_pitch = res->width0;
      return g->base != NULL;
   }
   if (!lpr->tex_data)
      return false;
   g->base = (uint8_t *)lpr->tex_data + lpr->mip_offsets[level];
   g->row_pitch = lpr->row_stride[level];
   g->slice_pitch = lpr->img_stride[level];
   if (res->nr_samples > 1) {
      g->samples = res->nr_samples;
      g->sample_stride = lpr->sample_stride;
   }
   if (res->flags & PIPE_RESOURCE_FLAG_SPARSE) {
      const uint32_t shape = vp_sparse_tile_shape(res->format, res->target, res->nr_samples);
      if (shape == VP_SPARSE_UNADDRESSABLE)
         return false;
      g->wb = util_format_get_nblocksx(res->format, u_minify(res->width0, level));
      g->hb = util_format_get_nblocksy(res->format, u_minify(res->height0, level));
      if (!vp_sparse_level_linear(shape, g->wb, g->hb, g->row_pitch)) {
         /* Each sample's image is a mip chain of its own, sample_stride long. */
         const uint64_t end = level < res->last_level ? lpr->mip_offsets[level + 1]
                            : g->samples > 1 ? g->sample_stride : lpr->size_required;
         g->shape = shape;
         g->level_bytes = end - lpr->mip_offsets[level];
      }
   }
   return true;
}

/* A tiled level's box (x, y in blocks, z the slice or layer), as a transfer
 * kernel addresses it from the level's start. */
static gfx_sparse_box_t
vp_tiles_of(const struct vp_copy_geom *g, unsigned x, unsigned y, unsigned z)
{
   return (gfx_sparse_box_t){ .shape = g->shape, .w = g->wb, .h = g->hb,
                              .x = x, .y = y, .z = z };
}

/* A transfer's view of [host, host+bytes): the device's own memory when the
 * range lies in an imported allocation or sparse reservation, the host bytes
 * otherwise. */
static void
vp_span_of(struct pipe_context *pipe, void *host, uint64_t bytes, struct vp_span *s)
{
   s->buf = NULL;
   s->off = 0;
   s->host = host;
   s->bytes = (uint32_t)bytes;
   if (!vp_screen_imports(pipe->screen) ||
       (!vp_screen_range_mapped(pipe->screen, host, bytes) &&
        !vp_screen_range_sparse(pipe->screen, host, bytes)))
      return;
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   if (vp_screen_resident_addr(pipe->screen, host, s->bytes, &buf, &off) &&
       vp_screen_resident_shared(pipe->screen, host, s->bytes)) {
      s->buf = buf;
      s->off = off;
   }
}

/* One side of a texel-copy kernel's box of `rows` block rows of `row_bytes`
 * and `d` slices, at block (x, y) and slice or layer z of `g`'s level: the
 * span it reaches, and the tiles it is addressed through (all zero for a
 * linear level, whose span starts at the box's first texel). */
static bool
vp_copy_side(struct pipe_context *pipe, const struct vp_copy_geom *g, unsigned bpp,
             unsigned x, unsigned y, unsigned z, uint64_t row_bytes, uint64_t rows,
             unsigned d, struct vp_span *s, gfx_sparse_box_t *tiles)
{
   memset(tiles, 0, sizeof *tiles);
   if (g->shape) {
      if (g->level_bytes > UINT32_MAX)
         return false;
      *tiles = vp_tiles_of(g, x, y, z);
      vp_span_of(pipe, g->base, g->level_bytes, s);
      return true;
   }
   const uint64_t first = z * g->slice_pitch + y * (uint64_t)g->row_pitch + x * (uint64_t)bpp;
   const uint64_t span = (d - 1) * g->slice_pitch + (rows - 1) * g->row_pitch + row_bytes;
   if (span > UINT32_MAX)
      return false;
   vp_span_of(pipe, g->base + first, span, s);
   return true;
}

/* One slice of a blit kernel's side: the w x h block box at block (x, y) of
 * slice or layer z of `g`'s level, as vp_copy_side, except that a tiled array
 * layer is folded into the span, the kernels addressing one slice. */
static bool
vp_slice_side(struct pipe_context *pipe, const struct vp_copy_geom *g, unsigned bpp,
              unsigned x, unsigned y, unsigned z, unsigned w, unsigned h,
              struct vp_span *s, gfx_sparse_box_t *tiles)
{
   if (!g->shape || GFX_SPARSE_LD(g->shape))
      return vp_copy_side(pipe, g, bpp, x, y, z, (uint64_t)w * bpp, h, 1, s, tiles);
   const uint64_t at = z * g->slice_pitch;
   if (at >= g->level_bytes || g->level_bytes - at > UINT32_MAX)
      return false;
   *tiles = vp_tiles_of(g, x, y, 0);
   vp_span_of(pipe, g->base + at, g->level_bytes - at, s);
   return true;
}

/* A copy between resources of one block size where a side is tiled: runs of
 * blocks through texel_copy_k, each side addressed by its layout, sample
 * plane by sample plane (a single-sample source fills every sample). */
static bool
vp_copy_region_tiled(struct pipe_context *pipe, struct vp_context *vp,
                     const struct vp_copy_geom *sg, unsigned sx, unsigned sy, unsigned sz,
                     const struct vp_copy_geom *dg, unsigned dx, unsigned dy, unsigned dz,
                     unsigned bpp, unsigned wb, unsigned hb, unsigned d)
{
   if (!vp->raster_pool || bpp > 16 ||
       sg->slice_pitch > UINT32_MAX || dg->slice_pitch > UINT32_MAX)
      return false;
   texel_copy_arg_t a;
   memset(&a, 0, sizeof a);
   a.w = wb;
   a.h = hb;
   a.d = d;
   a.bytes = bpp;
   memset(a.mask, 0xff, bpp);
   a.src_texel = a.dst_texel = bpp;
   a.src_row = sg->row_pitch;
   a.src_slice = (uint32_t)sg->slice_pitch;
   a.dst_row = dg->row_pitch;
   a.dst_slice = (uint32_t)dg->slice_pitch;
   const uint64_t row_bytes = (uint64_t)wb * bpp;
   bool ok = true;
   for (unsigned s = 0; ok && s < dg->samples; s++) {
      struct vp_copy_geom sp = *sg, dp = *dg;
      sp.base += sg->samples > 1 ? s * sg->sample_stride : 0;
      dp.base += s * dg->sample_stride;
      struct vp_span ss, ds;
      ok = vp_copy_side(pipe, &sp, bpp, sx, sy, sz, row_bytes, hb, d, &ss, &a.src_tiles) &&
           vp_copy_side(pipe, &dp, bpp, dx, dy, dz, row_bytes, hb, d, &ds, &a.dst_tiles) &&
           vp_raster_texel_copy(vp->dev, vp->raster_pool, &a, &ss, &ds);
   }
   return ok;
}

/* True while `res` has a device-resident copy of a render pass ahead of it. */
static bool
vp_res_in_resident_fb(const struct vp_context *vp, const struct pipe_resource *res)
{
   if (res == vp->rfb_res || res == vp->rfb_zres)
      return true;
   for (unsigned k = 0; k < GFX_OM_MAX_RT; k++) {
      if (res == vp->rmrt_res[k])
         return true;
   }
   return false;
}

/* resource_copy_region on the device's DMA engine. The two resources share a
 * block size (a gallium requirement), so the copy is a byte rect over block
 * rows. A 1D array's rows and layers are equally pitched, so its layers may
 * sit in either y or z. Returns false for a copy the rect cannot express;
 * a failure part-way through leaves the samples before it copied. */
static bool
vp_copy_region_device(struct pipe_context *pipe, struct vp_context *vp,
                      struct pipe_resource *dst, unsigned dst_level,
                      unsigned dstx, unsigned dsty, unsigned dstz,
                      struct pipe_resource *src, unsigned src_level,
                      const struct pipe_box *box)
{
   struct vp_copy_geom sg, dg;
   if (!vp->dev || !box || box->width <= 0 || box->height <= 0 || box->depth <= 0 ||
       !vp_copy_geom_of(pipe, src, src_level, false, &sg) ||
       !vp_copy_geom_of(pipe, dst, dst_level, true, &dg))
      return false;
   /* Sample planes copy plane for plane; a single-sample source fills every
    * sample of a multisample destination, the way a multisampled render to a
    * single-sampled attachment loads it. */
   if ((src->target == PIPE_BUFFER) != (dst->target == PIPE_BUFFER) ||
       (sg.samples != dg.samples && sg.samples != 1))
      return false;
   const unsigned bpp = util_format_get_blocksize(src->format);
   if (!bpp || bpp != util_format_get_blocksize(dst->format))
      return false;

   /* Block sizes match but block dimensions need not (BC1 <-> R32G32_UINT):
    * each offset is in its own resource's texels. */
   const unsigned bw = util_format_get_blockwidth(src->format);
   const unsigned bh = util_format_get_blockheight(src->format);
   const unsigned dbw = util_format_get_blockwidth(dst->format);
   const unsigned dbh = util_format_get_blockheight(dst->format);
   const unsigned w = box->width, h = box->height, d = box->depth;
   const uint64_t row_bytes = (uint64_t)DIV_ROUND_UP(w, bw) * bpp;
   const uint64_t rows = DIV_ROUND_UP(h, bh);
   if (sg.shape || dg.shape) {
      if (vp_res_in_resident_fb(vp, src) || vp_res_in_resident_fb(vp, dst))
         vp_fb_invalidate(pipe, vp);
      return vp_copy_region_tiled(pipe, vp, &sg, box->x / bw, box->y / bh, box->z,
                                  &dg, dstx / dbw, dsty / dbh, dstz, bpp,
                                  DIV_ROUND_UP(w, bw), (unsigned)rows, d);
   }
   const uint64_t s_first = box->z * sg.slice_pitch + (box->y / bh) * (uint64_t)sg.row_pitch +
                            (box->x / bw) * (uint64_t)bpp;
   const uint64_t d_first = dstz * dg.slice_pitch + (dsty / dbh) * (uint64_t)dg.row_pitch +
                            (dstx / dbw) * (uint64_t)bpp;
   const uint64_t s_span = (d - 1) * sg.slice_pitch + (rows - 1) * sg.row_pitch + row_bytes;
   const uint64_t d_span = (d - 1) * dg.slice_pitch + (rows - 1) * dg.row_pitch + row_bytes;
   if (s_span > UINT32_MAX || d_span > UINT32_MAX)
      return false;

   /* A resident render target is ahead of its resource; bring it back first. */
   if (vp_res_in_resident_fb(vp, src) || vp_res_in_resident_fb(vp, dst))
      vp_fb_invalidate(pipe, vp);

   vx_rect_info_t rect;
   memset(&rect, 0, sizeof rect);
   rect.struct_size = sizeof rect;
   rect.region[0] = row_bytes;
   rect.region[1] = rows;
   rect.region[2] = d;
   rect.buffer_row_pitch = dg.row_pitch;
   rect.buffer_slice_pitch = dg.slice_pitch;
   rect.host_row_pitch = sg.row_pitch;
   rect.host_slice_pitch = sg.slice_pitch;
   bool ok = true;
   for (unsigned s = 0; ok && s < dg.samples; s++) {
      struct vp_span ss, ds;
      vp_span_of(pipe, sg.base + (sg.samples > 1 ? s * sg.sample_stride : 0) + s_first,
                 s_span, &ss);
      vp_span_of(pipe, dg.base + s * dg.sample_stride + d_first, d_span, &ds);
      ok = vp_dev_copy_rect(vp->dev, &ss, &ds, &rect);
   }
   return ok;
}

/* For an operation that honours the render condition: true when the bound
 * predicate says to skip it. */
static bool
vp_render_cond_skips(struct pipe_context *pipe, struct vp_context *vp)
{
   /* A query predicate is the query's result: its device counts folded into
    * llvmpipe's, then llvmpipe's own test with the condition's polarity. The
    * fold waits for the query even in a no-wait mode, which may wait; testing
    * first could read llvmpipe's count without the device's. */
   if (vp->render_cond_query) {
      vp_query_fold(pipe, vp_query_find(vp, vp->render_cond_q));
      return !llvmpipe_check_render_cond(llvmpipe_context(pipe));
   }
   if (!vp->render_cond_buf)
      return false;
   vp->host_cond_reads++;
   uint32_t pred = 0;
   pipe_buffer_read(pipe, vp->render_cond_buf, vp->render_cond_offset,
                    sizeof(pred), &pred);
   return (pred == 0) != vp->render_cond_cond;
}

/* Can the command processor evaluate a launch's arguments itself? Not while
 * the host must know the outcome: an open query counts what a launch does on
 * the host, and stream output advances host-tracked offsets. */
static bool
vp_dev_args_usable(struct pipe_context *pipe, struct vp_context *vp)
{
   const struct vp_screen *vps = vp_reg_get(pipe->screen);
   return vp->dev && vps && vps->cp_indirect &&
          (vp->queries_disabled || vp->n_open_counting_queries == 0) &&
          !vp_xfb_active(vp);
}

/* For an operation that honours the render condition. A predicate in memory
 * is left to the device where it can evaluate it (VP_COND_DEVICE, *pred set):
 * the operation's device work carries it, and llvmpipe, should the operation
 * fall back, tests the condition itself. Otherwise it is decided here. */
static enum vp_cond
vp_render_cond_resolve(struct pipe_context *pipe, struct vp_context *vp,
                       struct vp_dev_args *pred)
{
   if (!vp->render_cond_query && !vp->render_cond_buf)
      return VP_COND_RUN;
   if (!vp->render_cond_query && vp_dev_args_usable(pipe, vp)) {
      const uint8_t *base = NULL;
      uint32_t size = 0;
      if (vp_resource_host_range(vp->render_cond_buf, &base, &size) &&
          (uint64_t)vp->render_cond_offset + sizeof(uint32_t) <= size &&
          vp_dev_args_stage(pipe->screen, vp->dev, base + vp->render_cond_offset,
                            sizeof(uint32_t), &pred->pred_addr)) {
         /* Run iff the word is non-zero, or iff it is zero when inverted. */
         pred->pred_inv = vp->render_cond_cond;
         return VP_COND_DEVICE;
      }
   }
   return vp_render_cond_skips(pipe, vp) ? VP_COND_SKIP : VP_COND_RUN;
}

/* Largest fill (in bytes of texels) the DMA engine writes instead of clear_k. */
#define VP_DMA_FILL_MAX (64u * 1024u)

/* Fill a box of one level on the device: every texel takes `value` under
 * `mask`. The box is in texels; a 1D array's layers may sit in y or z (its
 * rows and layers are equally pitched). Returns false for a fill the device
 * kernel cannot express. */
static bool
vp_fill_box_device(struct pipe_context *pipe, struct vp_context *vp,
                   struct pipe_resource *res, unsigned level,
                   const struct pipe_box *box,
                   const uint32_t value[4], const uint32_t mask[4],
                   const struct vp_dev_args *pred)
{
   struct vp_copy_geom g;
   const unsigned tb = util_format_get_blocksize(res->format);
   if (!vp->dev || !vp->raster_pool || !box || box->width <= 0 ||
       box->height <= 0 || box->depth <= 0 || !tb || tb > 16 ||
       util_format_get_blockwidth(res->format) != 1 ||
       util_format_get_blockheight(res->format) != 1 ||
       !vp_copy_geom_of(pipe, res, level, true, &g) || g.slice_pitch > UINT32_MAX)
      return false;
   const unsigned x = box->x, y = box->y, z = box->z;
   const unsigned w = box->width, h = box->height, d = box->depth;
   const uint64_t first = z * g.slice_pitch + y * (uint64_t)g.row_pitch +
                          x * (uint64_t)tb;
   const uint64_t span = (d - 1) * g.slice_pitch + (h - 1) * (uint64_t)g.row_pitch +
                         w * (uint64_t)tb;
   if (span > UINT32_MAX)
      return false;

   if (vp_res_in_resident_fb(vp, res))
      vp_fb_invalidate(pipe, vp);

   /* A small fill of whole texels of a linear level is a DMA write of the
    * texel repeated: the launch it would otherwise take costs far more than
    * the texels. A device predicate needs the launch. */
   bool whole = true;
   for (unsigned i = 0; i < tb; i++)
      whole = whole && ((const uint8_t *)mask)[i] == 0xff;
   const uint64_t fill_bytes = (uint64_t)w * tb * h * d;
   if (!g.shape && !pred && whole && fill_bytes <= VP_DMA_FILL_MAX) {
      uint8_t *pat = (uint8_t *)malloc(fill_bytes);
      if (!pat)
         return false;
      for (uint64_t o = 0; o < fill_bytes; o += tb)
         memcpy(pat + o, value, tb);
      vx_rect_info_t rect;
      memset(&rect, 0, sizeof rect);
      rect.struct_size = sizeof rect;
      rect.region[0] = (size_t)w * tb;
      rect.region[1] = h;
      rect.region[2] = d;
      rect.buffer_row_pitch = g.row_pitch;
      rect.buffer_slice_pitch = g.slice_pitch;
      rect.host_row_pitch = (size_t)w * tb;
      rect.host_slice_pitch = (size_t)w * tb * h;
      bool ok = true;
      for (unsigned s = 0; ok && s < g.samples; s++) {
         struct vp_span ds;
         vp_span_of(pipe, g.base + s * g.sample_stride + first, span, &ds);
         ok = vp_dev_write_rect(vp->dev, &ds, pat, &rect);
      }
      free(pat);
      return ok;
   }

   clear_arg_t a;
   memset(&a, 0, sizeof a);
   a.texel_bytes = tb;
   a.w = w;
   a.h = h;
   a.d = d;
   a.row_pitch = g.row_pitch;
   a.slice_pitch = (uint32_t)g.slice_pitch;
   memcpy(a.value, value, sizeof a.value);
   memcpy(a.mask, mask, sizeof a.mask);
   bool ok = true;
   if (g.shape) {
      for (unsigned s = 0; ok && s < g.samples; s++) {
         struct vp_copy_geom gs = g;
         gs.base += s * g.sample_stride;
         struct vp_span ds;
         clear_arg_t as = a;
         ok = vp_copy_side(pipe, &gs, tb, x, y, z, (uint64_t)w * tb, h, d, &ds, &as.dst_tiles) &&
              vp_raster_clear(vp->dev, vp->raster_pool, &as, &ds, pred);
      }
      return ok;
   }
   for (unsigned s = 0; ok && s < g.samples; s++) {
      clear_arg_t as = a;
      struct vp_span ds;
      vp_span_of(pipe, g.base + s * g.sample_stride + first, span, &ds);
      ok = vp_raster_clear(vp->dev, vp->raster_pool, &as, &ds, pred);
   }
   return ok;
}

static bool
vp_clear_texture_device(struct pipe_context *pipe, struct vp_context *vp,
                        struct pipe_resource *res, unsigned level,
                        const struct pipe_box *box, const void *data)
{
   const unsigned tb = res ? util_format_get_blocksize(res->format) : 0;
   if (!res || !data || !tb || tb > 16)
      return false;
   uint32_t value[4] = { 0 }, mask[4] = { 0 };
   memcpy(value, data, tb);
   memset(mask, 0xff, tb);
   return vp_fill_box_device(pipe, vp, res, level, box, value, mask, NULL);
}

static bool
vp_clear_buffer_device(struct pipe_context *pipe, struct vp_context *vp,
                       struct pipe_resource *res, unsigned offset, unsigned size,
                       const void *value, int value_size)
{
   struct vp_copy_geom g;
   if (!vp->dev || !vp->raster_pool || !res || !value || value_size <= 0 ||
       value_size > 16 || !size || size % value_size ||
       !vp_copy_geom_of(pipe, res, 0, true, &g))
      return false;
   clear_arg_t a;
   memset(&a, 0, sizeof a);
   a.texel_bytes = value_size;
   a.w = size / value_size;
   a.h = 1;
   a.d = 1;
   a.row_pitch = size;
   a.slice_pitch = size;
   memcpy(a.value, value, value_size);
   memset(a.mask, 0xff, value_size);
   struct vp_span ds;
   vp_span_of(pipe, g.base + offset, size, &ds);
   return vp_raster_clear(vp->dev, vp->raster_pool, &a, &ds, NULL);
}

/* The box of its level a surface's rectangle covers, every layer (or 3D slice)
 * of the surface included. */
static void
vp_surface_box(const struct pipe_surface *s, unsigned x, unsigned y,
               unsigned w, unsigned h, struct pipe_box *b)
{
   const unsigned layers = s->u.tex.last_layer - s->u.tex.first_layer + 1;
   u_box_3d(x, y, s->u.tex.first_layer, w, h, layers, b);
}

static bool
vp_clear_rt_device(struct pipe_context *pipe, struct vp_context *vp,
                   struct pipe_surface *dst, const union pipe_color_union *color,
                   unsigned x, unsigned y, unsigned w, unsigned h,
                   const struct vp_dev_args *pred)
{
   if (!dst || !dst->texture || !color || !w || !h)
      return false;
   union util_color uc;
   util_pack_color_union(dst->format, &uc, color);
   uint32_t mask[4];
   memset(mask, 0xff, sizeof mask);
   struct pipe_box b;
   vp_surface_box(dst, x, y, w, h, &b);
   return vp_fill_box_device(pipe, vp, dst->texture, dst->u.tex.level, &b,
                             uc.ui, mask, pred);
}

/* The bits of a depth/stencil texel holding its depth (which == 0) or stencil
 * (which == 1) channel. */
static uint64_t
vp_zs_bits(enum pipe_format format, unsigned which)
{
   const struct util_format_description *desc = util_format_description(format);
   const unsigned c = desc->swizzle[which];
   if (c >= 4)
      return 0;
   const unsigned size = desc->channel[c].size;
   return (size >= 64 ? ~0ull : ((1ull << size) - 1)) << desc->channel[c].shift;
}

static bool
vp_clear_zs_device(struct pipe_context *pipe, struct vp_context *vp,
                   struct pipe_surface *dst, unsigned flags,
                   double depth, unsigned stencil,
                   unsigned x, unsigned y, unsigned w, unsigned h,
                   const struct vp_dev_args *pred)
{
   if (!dst || !dst->texture || !w || !h ||
       !util_format_is_depth_or_stencil(dst->format))
      return false;
   const uint64_t packed = util_pack64_z_stencil(dst->format, depth, (uint8_t)stencil);
   const uint64_t m = ((flags & PIPE_CLEAR_DEPTH) ? vp_zs_bits(dst->format, 0) : 0) |
                      ((flags & PIPE_CLEAR_STENCIL) ? vp_zs_bits(dst->format, 1) : 0);
   if (!m)
      return true;
   const uint32_t value[4] = { (uint32_t)packed, (uint32_t)(packed >> 32), 0, 0 };
   const uint32_t mask[4] = { (uint32_t)m, (uint32_t)(m >> 32), 0, 0 };
   struct pipe_box b;
   vp_surface_box(dst, x, y, w, h, &b);
   return vp_fill_box_device(pipe, vp, dst->texture, dst->u.tex.level, &b,
                             value, mask, pred);
}

static void
vp_resource_copy_region(struct pipe_context *pipe,
                        struct pipe_resource *dst, unsigned dst_level,
                        unsigned dstx, unsigned dsty, unsigned dstz,
                        struct pipe_resource *src, unsigned src_level,
                        const struct pipe_box *src_box)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   if (!vp_copy_region_device(pipe, vp, dst, dst_level, dstx, dsty, dstz,
                              src, src_level, src_box)) {
      if (!vp_cpu_work(vp, "resource_copy_region", VP_CPU_COPY, true)) {
         vp->lp_resource_copy_region(pipe, dst, dst_level, dstx, dsty, dstz,
                                     src, src_level, src_box);
      }
   }
   vp_dirty_resource(pipe, dst);
}

/* The buffer<->texture copy hooks. A copy keeping the texture's format is a DMA
 * rect; one moving a single aspect of a depth/stencil texture runs the texel
 * copy kernel over that aspect's bytes, writing only its bits into a texture. */
static bool
vp_copy_buffer_texture(struct pipe_context *pipe, struct vp_context *vp,
                       struct pipe_resource *tex, unsigned level,
                       const struct pipe_box *box, struct pipe_resource *buf,
                       uint64_t offset, unsigned row_stride, uint64_t image_stride,
                       enum pipe_format bfmt, bool to_texture)
{
   struct vp_copy_geom tg, bg;
   if (!vp->dev || !vp->raster_pool || !box || box->width <= 0 || box->height <= 0 ||
       box->depth <= 0 || !vp_copy_geom_of(pipe, tex, level, to_texture, &tg) ||
       !vp_copy_geom_of(pipe, buf, 0, !to_texture, &bg) || tg.samples > 1)
      return false;
   const enum pipe_format tfmt = tex->format;
   const unsigned tt = util_format_get_blocksize(tfmt);
   const unsigned tb = util_format_get_blocksize(bfmt);
   const unsigned bw = util_format_get_blockwidth(tfmt);
   const unsigned bh = util_format_get_blockheight(tfmt);
   unsigned so = 0;
   uint64_t m = ~0ull;
   if (bfmt != tfmt) {
      if (!util_format_is_depth_or_stencil(tfmt) || bw != 1 || bh != 1 || tb > 8)
         return false;
      const uint64_t bits = vp_zs_bits(tfmt, bfmt == PIPE_FORMAT_S8_UINT ? 1 : 0);
      if (!bits)
         return false;
      so = tb == tt ? 0 : (unsigned)(ffsll((long long)bits) - 1) / 8;
      m = bits >> (so * 8);
   } else if (!tt || tt != tb) {
      return false;
   }

   const uint64_t row_bytes = (uint64_t)DIV_ROUND_UP(box->width, bw) * tt;
   const uint64_t rows = DIV_ROUND_UP(box->height, bh);
   const uint64_t bx = DIV_ROUND_UP(box->width, bw);
   const uint64_t b_span = (box->depth - 1) * image_stride + (rows - 1) * row_stride +
                           bx * tb;
   if (b_span > UINT32_MAX || tg.slice_pitch > UINT32_MAX || image_stride > UINT32_MAX)
      return false;

   if (vp_res_in_resident_fb(vp, tex))
      vp_fb_invalidate(pipe, vp);

   struct vp_span ts, bs;
   gfx_sparse_box_t tiles;
   if (!vp_copy_side(pipe, &tg, tt, box->x / bw, box->y / bh, box->z, row_bytes, rows,
                     box->depth, &ts, &tiles))
      return false;
   vp_span_of(pipe, bg.base + offset, b_span, &bs);
   if (bfmt == tfmt && !tg.shape) {
      vx_rect_info_t rect;
      memset(&rect, 0, sizeof rect);
      rect.struct_size = sizeof rect;
      rect.region[0] = row_bytes;
      rect.region[1] = rows;
      rect.region[2] = box->depth;
      rect.buffer_row_pitch = to_texture ? tg.row_pitch : row_stride;
      rect.buffer_slice_pitch = to_texture ? tg.slice_pitch : image_stride;
      rect.host_row_pitch = to_texture ? row_stride : tg.row_pitch;
      rect.host_slice_pitch = to_texture ? image_stride : tg.slice_pitch;
      return to_texture ? vp_dev_copy_rect(vp->dev, &bs, &ts, &rect)
                        : vp_dev_copy_rect(vp->dev, &ts, &bs, &rect);
   }

   texel_copy_arg_t a;
   memset(&a, 0, sizeof a);
   a.w = (uint32_t)bx;
   a.h = (uint32_t)rows;
   a.d = box->depth;
   a.bytes = tb;
   if (to_texture) {
      a.src_texel = tb;
      a.src_row = row_stride;
      a.src_slice = (uint32_t)image_stride;
      a.dst_texel = tt;
      a.dst_row = tg.row_pitch;
      a.dst_slice = (uint32_t)tg.slice_pitch;
      a.dst_byte = so;
      a.dst_tiles = tiles;
      for (unsigned k = 0; k < tb; k++)
         ((uint8_t *)a.mask)[k] = (uint8_t)(m >> (8 * k));
      return vp_raster_texel_copy(vp->dev, vp->raster_pool, &a, &bs, &ts);
   }
   a.src_texel = tt;
   a.src_row = tg.row_pitch;
   a.src_slice = (uint32_t)tg.slice_pitch;
   a.src_tiles = tiles;
   a.dst_texel = tb;
   a.dst_row = row_stride;
   a.dst_slice = (uint32_t)image_stride;
   a.src_byte = so;
   memset(a.mask, 0xff, tb);
   return vp_raster_texel_copy(vp->dev, vp->raster_pool, &a, &ts, &bs);
}

static bool
vp_copy_buffer_to_texture(struct pipe_context *pipe, struct pipe_resource *dst,
                          unsigned level, const struct pipe_box *box,
                          struct pipe_resource *src, uint64_t offset,
                          unsigned row_stride, uint64_t image_stride,
                          enum pipe_format buffer_format)
{
   struct vp_context *vp = vp_reg_get(pipe);
   if (!vp_copy_buffer_texture(pipe, vp, dst, level, box, src, offset, row_stride,
                               image_stride, buffer_format, true)) {
      /* Under STRICT the copy is refused: report it done so the caller does
       * not run it on the CPU instead. */
      return vp_cpu_work(vp, "copy_buffer_to_texture", VP_CPU_COPY, true);
   }
   vp_dirty_resource(pipe, dst);
   return true;
}

static bool
vp_copy_texture_to_buffer(struct pipe_context *pipe, struct pipe_resource *dst,
                          uint64_t offset, unsigned row_stride, uint64_t image_stride,
                          enum pipe_format buffer_format, struct pipe_resource *src,
                          unsigned level, const struct pipe_box *box)
{
   struct vp_context *vp = vp_reg_get(pipe);
   if (!vp_copy_buffer_texture(pipe, vp, src, level, box, dst, offset, row_stride,
                               image_stride, buffer_format, false)) {
      /* Under STRICT the copy is refused: report it done so the caller does
       * not run it on the CPU instead. */
      return vp_cpu_work(vp, "copy_texture_to_buffer", VP_CPU_COPY, true);
   }
   vp_dirty_resource(pipe, dst);
   return true;
}

/* A blit that moves texels unchanged: same format, no scaling or mirroring, all
 * of the format's channels written, nothing clipped, blended or swizzled. It is
 * then a copy, which the DMA path takes for any format and layer count. */
static bool
vp_blit_as_copy(struct pipe_context *pipe, struct vp_context *vp,
                const struct pipe_blit_info *info)
{
   const struct pipe_box *sb = &info->src.box, *db = &info->dst.box;
   const unsigned full = util_format_is_depth_or_stencil(info->dst.format)
      ? ((util_format_has_depth(util_format_description(info->dst.format)) ? PIPE_MASK_Z : 0) |
         (util_format_has_stencil(util_format_description(info->dst.format)) ? PIPE_MASK_S : 0))
      : PIPE_MASK_RGBA;
   if (info->src.format != info->dst.format ||
       info->src.resource->format != info->dst.resource->format ||
       info->mask != full || info->scissor_enable || info->alpha_blend ||
       info->swizzle_enable || info->num_window_rectangles ||
       sb->width != db->width || sb->height != db->height || sb->depth != db->depth ||
       sb->width <= 0 || sb->height <= 0 || sb->depth <= 0)
      return false;
   return vp_copy_region_device(pipe, vp, info->dst.resource, info->dst.level,
                                db->x, db->y, db->z, info->src.resource,
                                info->src.level, sb);
}

/* An unfiltered blit between two resources of one integer or depth/stencil
 * format: each destination texel takes the bytes of its nearest source texel,
 * under the blit mask, slice by slice. Scaling, mirroring (in z too) and the
 * scissor are honoured. Returns false, having done nothing, for anything else. */
static bool
vp_blit_raw_device(struct pipe_context *pipe, struct vp_context *vp,
                   const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   const enum pipe_format fmt = info->dst.format;
   const bool zs = util_format_is_depth_or_stencil(fmt);
   if (!vp->dev || !vp->raster_pool || !src || !dst ||
       info->src.format != fmt || src->format != dst->format ||
       !(zs || util_format_is_pure_integer(fmt)) ||
       info->alpha_blend || info->swizzle_enable || info->num_window_rectangles ||
       src->nr_samples > 1 || dst->nr_samples > 1 ||
       src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER ||
       src->target == PIPE_TEXTURE_1D_ARRAY || dst->target == PIPE_TEXTURE_1D_ARRAY ||
       !info->src.box.width || !info->src.box.height || !info->src.box.depth ||
       !info->dst.box.depth)
      return false;
   const unsigned tb = util_format_get_blocksize(fmt);
   if (!tb || tb > 16)
      return false;
   uint32_t mask[4] = { 0 };
   if (zs) {
      const uint64_t m = ((info->mask & PIPE_MASK_Z) ? vp_zs_bits(fmt, 0) : 0) |
                         ((info->mask & PIPE_MASK_S) ? vp_zs_bits(fmt, 1) : 0);
      mask[0] = (uint32_t)m;
      mask[1] = (uint32_t)(m >> 32);
   } else if ((info->mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA) {
      memset(mask, 0xff, tb);
   } else {
      return false;
   }

   struct vp_copy_geom sg, dg;
   if (!vp_copy_geom_of(pipe, src, info->src.level, false, &sg) ||
       !vp_copy_geom_of(pipe, dst, info->dst.level, true, &dg))
      return false;
   const unsigned sw = u_minify(src->width0, info->src.level);
   const unsigned sh = u_minify(src->height0, info->src.level);
   const unsigned sd = src->target == PIPE_TEXTURE_3D
                     ? u_minify(src->depth0, info->src.level) : src->array_size;

   int dx0 = info->dst.box.x, dy0 = info->dst.box.y, dz0 = info->dst.box.z;
   int dw = info->dst.box.width, dh = info->dst.box.height, dd = info->dst.box.depth;
   if (dw < 0) { dx0 += dw; dw = -dw; }
   if (dh < 0) { dy0 += dh; dh = -dh; }
   if (dd < 0) { dz0 += dd; dd = -dd; }
   if (info->scissor_enable) {
      const int x1 = MIN2(dx0 + dw, (int)info->scissor.maxx);
      const int y1 = MIN2(dy0 + dh, (int)info->scissor.maxy);
      dx0 = MAX2(dx0, (int)info->scissor.minx);
      dy0 = MAX2(dy0, (int)info->scissor.miny);
      dw = x1 - dx0;
      dh = y1 - dy0;
   }
   if (dw <= 0 || dh <= 0)
      return true;
   const float kx = (float)info->src.box.width / (float)info->dst.box.width;
   const float ky = (float)info->src.box.height / (float)info->dst.box.height;
   const float kz = (float)info->src.box.depth / (float)info->dst.box.depth;

   if (vp_res_in_resident_fb(vp, src) || vp_res_in_resident_fb(vp, dst))
      vp_fb_invalidate(pipe, vp);

   blit_raw_arg_t a;
   memset(&a, 0, sizeof a);
   a.texel_bytes = tb;
   a.src_w = sw;
   a.src_h = sh;
   a.src_pitch = sg.row_pitch;
   a.dst_w = (uint32_t)dw;
   a.dst_h = (uint32_t)dh;
   a.dst_pitch = dg.row_pitch;
   a.src_x0 = (float)info->src.box.x + (float)(dx0 - info->dst.box.x) * kx;
   a.src_y0 = (float)info->src.box.y + (float)(dy0 - info->dst.box.y) * ky;
   a.scale_x = kx;
   a.scale_y = ky;
   memcpy(a.mask, mask, sizeof a.mask);

   bool ok = true;
   for (int k = 0; ok && k < dd; k++) {
      const int dz = dz0 + k;
      const float pz = (float)info->src.box.z + ((float)(dz - info->dst.box.z) + 0.5f) * kz;
      int sz = (int)pz;
      if ((float)sz > pz)
         sz--;
      sz = CLAMP(sz, 0, (int)sd - 1);
      struct vp_span ss, ds;
      ok = vp_slice_side(pipe, &sg, tb, 0, 0, (unsigned)sz, sw, sh, &ss, &a.src_tiles) &&
           vp_slice_side(pipe, &dg, tb, (unsigned)dx0, (unsigned)dy0, (unsigned)dz,
                         (unsigned)dw, (unsigned)dh, &ds, &a.dst_tiles) &&
           vp_raster_blit_raw(vp->dev, vp->raster_pool, &a, &ss, &ds);
   }
   return ok;
}

/* A colour blit on the device: every destination pixel samples the source level
 * through the software sampler and is encoded into the destination format by the
 * merger's encoders, slice by slice, within the scissor. A 3D source is sampled
 * at each destination slice's depth, filtered between source slices; an array
 * source takes the layer that depth lands on. Returns false, having done
 * nothing, for a blit outside that: depth/stencil, multisample, blended,
 * swizzled or windowed. An integer blit samples the stored integers, which the
 * encoders saturate to the destination's fields; Vulkan allows it only between
 * integer formats, unfiltered. */
static bool
vp_blit_device(struct pipe_context *pipe, struct vp_context *vp,
               const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   if (!vp->dev || !src || !dst || info->alpha_blend ||
       info->swizzle_enable || info->num_window_rectangles ||
       (info->mask & ~PIPE_MASK_RGBA) ||
       !(info->mask & PIPE_MASK_RGBA) || src->nr_samples > 1 || dst->nr_samples > 1 ||
       src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER ||
       !info->src.box.depth || !info->dst.box.depth ||
       util_format_is_pure_integer(info->src.format) !=
          util_format_is_pure_integer(info->dst.format) ||
       (util_format_is_pure_integer(info->src.format) &&
        info->filter != PIPE_TEX_FILTER_NEAREST) ||
       util_format_is_depth_or_stencil(info->src.format) ||
       util_format_is_depth_or_stencil(info->dst.format))
      return false;
   if (info->filter != PIPE_TEX_FILTER_NEAREST && info->filter != PIPE_TEX_FILTER_LINEAR)
      return false;
   /* The resident source is laid out by the resource format; the blit may only
    * reinterpret it within the same layout (sRGB against UNORM). */
   if (util_format_linear(info->src.format) != util_format_linear(src->format) ||
       !pipe->screen->is_format_supported(pipe->screen, info->src.format, src->target,
                                          0, 0, PIPE_BIND_SAMPLER_VIEW))
      return false;
   uint32_t vxfmt, dbpp;
   bool bgra;
   if (!vp_om_color_format(info->dst.format, &vxfmt, &dbpp, &bgra) ||
       util_format_get_blocksize(dst->format) != dbpp)
      return false;

   /* A resident render target is ahead of its resource; bring it back first. */
   if (vp_res_in_resident_fb(vp, src) || vp_res_in_resident_fb(vp, dst))
      vp_fb_invalidate(pipe, vp);

   struct vp_sampler_cso smp;
   memset(&smp, 0, sizeof smp);
   smp.filter = smp.min_filter = (info->filter == PIPE_TEX_FILTER_LINEAR)
                               ? VX_TEX_FILTER_BILINEAR : VX_TEX_FILTER_POINT;
   smp.wrap_u = smp.wrap_v = smp.wrap_w = VX_TEX_WRAP_CLAMP;
   struct vp_tex_params tp;
   vp_tex_params_init(&tp, src, info->src.format, src->target,
                      src->array_size ? src->array_size : 1u,
                      0x688u /* identity swizzle */, &smp);
   uint64_t tex_dev = 0;
   if (!vp_tex_ensure(pipe, vp, src, info->src.format, false, &tp, &tex_dev))
      return false;
   vp_tex_rebase_level(&tp, &tex_dev, info->src.level, info->src.level);
   gfx_sw_texstate_t ts;
   vp_texstate_fill(&ts, tex_dev, &tp);

   /* Destination box in increasing order; a negative extent is a mirrored
    * mapping, which the source position below absorbs. */
   int dx0 = info->dst.box.x, dy0 = info->dst.box.y;
   int dw = info->dst.box.width, dh = info->dst.box.height;
   if (dw < 0) { dx0 += dw; dw = -dw; }
   if (dh < 0) { dy0 += dh; dh = -dh; }
   /* The source position is affine in the destination pixel, so clipping the
    * destination box to the scissor needs no other change. */
   if (info->scissor_enable) {
      const int x1 = MIN2(dx0 + dw, (int)info->scissor.maxx);
      const int y1 = MIN2(dy0 + dh, (int)info->scissor.maxy);
      dx0 = MAX2(dx0, (int)info->scissor.minx);
      dy0 = MAX2(dy0, (int)info->scissor.miny);
      dw = x1 - dx0;
      dh = y1 - dy0;
   }
   if (dw <= 0 || dh <= 0)
      return true;
   const float kx = (float)info->src.box.width / (float)info->dst.box.width;
   const float ky = (float)info->src.box.height / (float)info->dst.box.height;

   struct vp_copy_geom dg;
   if (!vp_copy_geom_of(pipe, dst, info->dst.level, true, &dg))
      return false;
   blit_arg_t a;
   memset(&a, 0, sizeof a);
   a.dst_w = (uint32_t)dw;
   a.dst_h = (uint32_t)dh;
   a.dst_pitch = dg.row_pitch;
   a.dst_format = vxfmt;
   a.dst_bgra = bgra ? 1u : 0u;
   a.dst_mask = info->mask & PIPE_MASK_RGBA;
   a.filter = smp.filter;
   a.src_x0 = (float)info->src.box.x + (float)(dx0 - info->dst.box.x) * kx;
   a.src_y0 = (float)info->src.box.y + (float)(dy0 - info->dst.box.y) * ky;
   a.scale_x = kx;
   a.scale_y = ky;
   a.inv_src_w = 1.0f / (float)tp.width;
   a.inv_src_h = 1.0f / (float)tp.height;

   const bool layered = !(src->target == PIPE_TEXTURE_2D || src->target == PIPE_TEXTURE_RECT);
   const bool src3d = src->target == PIPE_TEXTURE_3D;
   const float kz = (float)info->src.box.depth / (float)info->dst.box.depth;
   const unsigned sd = src3d ? u_minify(src->depth0, info->src.level) : src->array_size;
   int dz0 = info->dst.box.z, dd = info->dst.box.depth;
   if (dd < 0) { dz0 += dd; dd = -dd; }
   a.src_3d = src3d ? 1u : 0u;
   bool ok = true;
   for (int k = 0; ok && k < dd; k++) {
      const int dz = dz0 + k;
      const float pz = (float)info->src.box.z + ((float)(dz - info->dst.box.z) + 0.5f) * kz;
      if (src3d) {
         a.src_r = (int32_t)(pz / (float)sd * (float)(1 << (VX_TEX_DIM_BITS + VX_TEX_SUBPIXEL_BITS)));
      } else if (layered) {
         int sz = (int)pz;
         if ((float)sz > pz)
            sz--;
         a.layer = (uint32_t)CLAMP(sz, 0, (int)sd - 1);
      } else {
         a.layer = 0u;
      }
      struct vp_span ds;
      ok = vp_slice_side(pipe, &dg, dbpp, (unsigned)dx0, (unsigned)dy0, (unsigned)dz,
                         (unsigned)dw, (unsigned)dh, &ds, &a.dst_tiles) &&
           vp_raster_blit(vp->dev, vp->raster_pool, &ts, &a, &ds);
   }
   return ok;
}

/* lavapipe stored into mapped memory itself, inside a submission: the resident
 * copy of exactly those pages is stale. */
static void
vp_host_memory_written(struct pipe_context *pipe, const void *ptr, size_t size)
{
   vp_screen_resident_dirty(pipe->screen, ptr, (uint32_t)size);
}

static bool
vp_encode_acceleration_structure(struct pipe_context *pipe,
                                 const struct pipe_accel_encode_info *info)
{
   struct vp_context *vp = vp_reg_get(pipe);
   if (!vp || !vp_raster_as_encode(pipe->screen, vp->dev, vp->raster_pool, info)) {
      mesa_loge("vortexpipe: acceleration structure encode failed");
      return false;
   }
   return true;
}

static bool vp_blit_resolve_layer(struct pipe_context *pipe, struct vp_context *vp,
                                  const struct pipe_blit_info *info, uint32_t vxfmt,
                                  uint32_t bpp, unsigned i);

/* A colour resolve -- an unscaled blit from a multisample image to a
 * single-sample one of the same format, any box and layer -- folded on the
 * device: the samples of each pixel average in their format (an integer format
 * takes sample 0), with msaa_resolve_k. A source the bound pass is rendering is
 * read from its resident plane; any other is uploaded from its sample planes.
 * Returns false, having done nothing, for a blit this does not take. */
static bool
vp_blit_resolve_device(struct pipe_context *pipe, struct vp_context *vp,
                       const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   if (!vp->dev || !src || !dst || src->nr_samples <= 1 || dst->nr_samples > 1 ||
       src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER ||
       info->mask != PIPE_MASK_RGBA || info->swizzle_enable ||
       info->num_window_rectangles || info->dst_sample ||
       info->src.format != info->dst.format || info->scissor_enable ||
       info->render_condition_enable || info->alpha_blend ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height ||
       info->src.box.depth != info->dst.box.depth || info->src.box.depth <= 0 ||
       info->src.box.width <= 0 || info->src.box.height <= 0 ||
       info->src.box.x < 0 || info->src.box.y < 0 ||
       info->dst.box.x < 0 || info->dst.box.y < 0)
      return false;
   uint32_t vxfmt = 0, bpp = 0;
   bool bgra = false;
   if (!vp_om_color_format(info->src.format, &vxfmt, &bpp, &bgra) ||
       bpp != util_format_get_blocksize(src->format))
      return false;
   bool ok = true;
   for (int i = 0; i < info->src.box.depth; i++)
      ok = vp_blit_resolve_layer(pipe, vp, info, vxfmt, bpp, (unsigned)i) && ok;
   if (!ok) {
      mesa_loge("vortexpipe: multisample resolve failed on the device; the "
                "resolve target keeps what it held");
   }
   vp_dirty_resource(pipe, dst);
   return true;
}

/* One layer of a colour resolve: layer `i` of the blit's box, from the resident
 * plane when the bound pass renders it. */
static bool
vp_blit_resolve_layer(struct pipe_context *pipe, struct vp_context *vp,
                      const struct pipe_blit_info *info, uint32_t vxfmt, uint32_t bpp,
                      unsigned i)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   const unsigned S = src->nr_samples;
   const unsigned level = info->src.level, layer = info->src.box.z + i;
   /* The resident plane covers the framebuffer, which may be smaller than the
    * image: a box past it is resolved from the resource after a sync-out. */
   const bool resident = src == vp->rfb_res && vp->rcb && vp->rfb_s == S &&
                         vp->rfb_level == level && layer >= vp->rfb_layer &&
                         layer - vp->rfb_layer < vp->rfb_layers &&
                         vp->rfb_bpp == bpp &&
                         (uint32_t)(info->src.box.x + info->src.box.width) <= vp->rfb_w &&
                         (uint32_t)(info->src.box.y + info->src.box.height) <= vp->rfb_h;
   /* The plane covers the framebuffer when resident, the level otherwise. */
   const uint32_t pw = resident ? vp->rfb_w : u_minify(src->width0, level);
   const uint32_t ph = resident ? vp->rfb_h : u_minify(src->height0, level);
   if ((uint32_t)(info->src.box.x + info->src.box.width) > pw ||
       (uint32_t)(info->src.box.y + info->src.box.height) > ph)
      return false;
   /* Neither side may be stale on the host behind a resident copy, nor written
    * on the host while one is live. */
   if (!resident && vp_res_in_resident_fb(vp, src))
      vp_fb_sync_out(pipe, vp);
   if (vp_res_in_resident_fb(vp, dst))
      vp_fb_invalidate(pipe, vp);
   const bool still_resident = resident && vp->rcb && src == vp->rfb_res;

   /* The source: the resident plane, the image itself in device memory, or an
    * upload of its sample images. */
   bool ok = true;
   vx_buffer_h sbuf = still_resident ? vp->rcb : NULL;
   const uint32_t ppitch = vp_plane_pitch(pw, bpp, resident ? vp->rfb_layers : 1u);
   const uint32_t plane = ppitch * ph;
   struct vp_fb_target st = { 0, ppitch, plane, plane };
   if (still_resident) {
      /* The layer's images within the planes, which hold the pass' layers. */
      ok = vx_buffer_address(sbuf, &st.dev) == VX_SUCCESS;
      st.dev += (uint64_t)(layer - vp->rfb_layer) * plane;
      st.sample_stride = plane * vp->rfb_layers;
   } else if (!vp_fb_inplace(pipe, src, level, layer, &st)) {
      st.pitch = ppitch;
      st.sample_stride = plane;
      uint8_t *ms = malloc((size_t)plane * S);
      ok = ms && vp_plane_rw(pipe, src, level, layer, 1, pw, ph, bpp, ppitch, S, ms, false) &&
           vp_dev_upload(vp->dev, ms, plane * S, VX_MEM_READ, &sbuf, &st.dev);
      free(ms);
   }
   /* The box of both sides from its first texel. */
   struct vp_copy_geom dg;
   const unsigned bw = info->src.box.width, bh = info->src.box.height;
   /* A resolve writes its destination linearly; a tiled one is left to llvmpipe. */
   ok = ok && vp_copy_geom_of(pipe, dst, info->dst.level, true, &dg) && !dg.shape;
   if (ok) {
      const uint64_t dfirst = (uint64_t)(info->dst.box.z + i) * dg.slice_pitch +
                              (uint64_t)info->dst.box.y * dg.row_pitch +
                              (uint64_t)info->dst.box.x * bpp;
      struct vp_span ds;
      vp_span_of(pipe, dg.base + dfirst, (uint64_t)(bh - 1) * dg.row_pitch + (uint64_t)bw * bpp,
                 &ds);
      ok = vp_raster_resolve_msaa(vp->dev, vp->raster_pool,
                                  st.dev + (uint64_t)info->src.box.y * st.pitch +
                                     (uint64_t)info->src.box.x * bpp,
                                  st.pitch, st.sample_stride, &ds, dg.row_pitch, bw, bh, S,
                                  vxfmt);
   }
   if (sbuf && !still_resident)
      vx_buffer_release(sbuf);
   return ok;
}

/* A depth/stencil resolve on the device, one masked texel copy over the
 * aspects the blit names and every layer of the box: from the first sample
 * plane for SAMPLE_ZERO (the only mode stencil has), or with the depth field
 * averaged over every plane for AVERAGE. Returns false, having done nothing,
 * for a blit this does not take. */
static bool
vp_blit_resolve_zs_device(struct pipe_context *pipe, struct vp_context *vp,
                          const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   if (!vp->dev || !vp->raster_pool || !src || !dst || src->nr_samples <= 1 ||
       dst->nr_samples > 1 || !util_format_is_depth_or_stencil(src->format) ||
       src->format != dst->format || info->src.format != src->format ||
       info->dst.format != dst->format ||
       (info->mask & ~PIPE_MASK_ZS) || !(info->mask & PIPE_MASK_ZS) ||
       info->scissor_enable || info->render_condition_enable ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height ||
       info->src.box.depth != info->dst.box.depth ||
       info->src.box.width <= 0 || info->src.box.height <= 0 || info->src.box.depth <= 0 ||
       info->src.box.x < 0 || info->src.box.y < 0 || info->dst.box.x < 0 || info->dst.box.y < 0)
      return false;
   const unsigned bpp = util_format_get_blocksize(src->format);
   const uint64_t m = ((info->mask & PIPE_MASK_Z) ? vp_zs_bits(src->format, 0) : 0) |
                      ((info->mask & PIPE_MASK_S) ? vp_zs_bits(src->format, 1) : 0);
   if (!m || bpp > 8)
      return false;
   /* The source is read from its resource, so bring a resident copy back; only
    * a resident destination has to give its planes up. */
   if (vp_res_in_resident_fb(vp, dst))
      vp_fb_invalidate(pipe, vp);
   else if (vp_res_in_resident_fb(vp, src))
      vp_fb_sync_out(pipe, vp);
   struct vp_copy_geom sg, dg;
   if (!vp_copy_geom_of(pipe, src, info->src.level, false, &sg) ||
       !vp_copy_geom_of(pipe, dst, info->dst.level, true, &dg) || dg.shape ||
       sg.slice_pitch > UINT32_MAX || dg.slice_pitch > UINT32_MAX)
      return false;
   const unsigned w = info->src.box.width, h = info->src.box.height, d = info->src.box.depth;
   const uint64_t s_first = info->src.box.z * sg.slice_pitch + info->src.box.y * sg.row_pitch +
                            (uint64_t)info->src.box.x * bpp;
   const uint64_t d_first = info->dst.box.z * dg.slice_pitch + info->dst.box.y * dg.row_pitch +
                            (uint64_t)info->dst.box.x * bpp;
   const bool average = (info->mask & PIPE_MASK_Z) && !info->sample0_only;
   const uint64_t s_span = (average ? (uint64_t)(sg.samples - 1) * sg.sample_stride : 0) +
                           (d - 1) * sg.slice_pitch + (h - 1) * sg.row_pitch + (uint64_t)w * bpp;
   const uint64_t d_span = (d - 1) * dg.slice_pitch + (h - 1) * dg.row_pitch + (uint64_t)w * bpp;
   if (s_span > UINT32_MAX || d_span > UINT32_MAX || sg.sample_stride > UINT32_MAX)
      return false;
   texel_copy_arg_t a;
   memset(&a, 0, sizeof a);
   a.w = w;
   a.h = h;
   a.d = d;
   a.bytes = bpp;
   a.src_texel = a.dst_texel = bpp;
   a.src_row = sg.row_pitch;
   a.src_slice = (uint32_t)sg.slice_pitch;
   a.dst_row = dg.row_pitch;
   a.dst_slice = (uint32_t)dg.slice_pitch;
   for (unsigned k = 0; k < bpp; k++)
      ((uint8_t *)a.mask)[k] = (uint8_t)(m >> (8 * k));
   if (average) {
      const struct util_format_description *desc = util_format_description(src->format);
      const struct util_format_channel_description *zc = &desc->channel[desc->swizzle[0]];
      a.samples = sg.samples;
      a.sample_stride = (uint32_t)sg.sample_stride;
      a.depth_shift = zc->shift;
      a.depth_bits = zc->size;
      a.depth_float = zc->type == UTIL_FORMAT_TYPE_FLOAT;
   }
   struct vp_span ss, ds;
   vp_span_of(pipe, sg.base + s_first, s_span, &ss);
   vp_span_of(pipe, dg.base + d_first, d_span, &ds);
   if (!vp_raster_texel_copy(vp->dev, vp->raster_pool, &a, &ss, &ds))
      mesa_loge("vortexpipe: depth/stencil resolve failed on the device; the "
                "resolve target keeps what it held");
   vp_dirty_resource(pipe, dst);
   return true;
}

static void
vp_blit(struct pipe_context *pipe, const struct pipe_blit_info *info)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   if (info && (vp_blit_resolve_device(pipe, vp, info) ||
                vp_blit_resolve_zs_device(pipe, vp, info)))
      return;
   if (info && info->render_condition_enable && vp_render_cond_skips(pipe, vp))
      return;
   if (info && (vp_blit_as_copy(pipe, vp, info) || vp_blit_raw_device(pipe, vp, info) ||
                vp_blit_device(pipe, vp, info))) {
      vp_dirty_resource(pipe, info->dst.resource);
      return;
   }
   if (!vp_cpu_work(vp, "blit", VP_CPU_BLIT, true)) {
      vp->lp_blit(pipe, info);
   }
   vp_dirty_resource(pipe, info ? info->dst.resource : NULL);
}

static void
vp_clear_buffer(struct pipe_context *pipe, struct pipe_resource *res,
                unsigned offset, unsigned size, const void *clear_value,
                int clear_value_size)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   if (!vp_clear_buffer_device(pipe, vp, res, offset, size, clear_value,
                               clear_value_size)) {
      if (!vp_cpu_work(vp, "clear_buffer", VP_CPU_CLEAR, true)) {
         vp->lp_clear_buffer(pipe, res, offset, size, clear_value, clear_value_size);
      }
   }
   const uint8_t *base = NULL;
   uint32_t total = 0;
   if (vp_resource_host_range(res, &base, &total)) {
      vp_screen_resident_dirty(pipe->screen, base + offset, size);
   }
}

/* The render-pass load-op clear of the bound attachments, within the scissor
 * when one is given. Every attachment is cleared on the device or, if any one
 * cannot be, all of them on llvmpipe (clearing twice to one value is harmless). */
static void
vp_clear(struct pipe_context *pipe, unsigned buffers,
         const struct pipe_scissor_state *scissor_state,
         const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct vp_context *vp = vp_reg_get(pipe);
   vp_cpu_sync(pipe, vp);
   const struct pipe_framebuffer_state *fb = &vp->fb_state;
   struct vp_dev_args cond = { 0 };
   if (vp_render_cond_resolve(pipe, vp, &cond) == VP_COND_SKIP)
      return;

   unsigned x0 = 0, y0 = 0, x1 = fb->width, y1 = fb->height;
   if (scissor_state) {
      x0 = MIN2(scissor_state->minx, x1);
      y0 = MIN2(scissor_state->miny, y1);
      x1 = MIN2(scissor_state->maxx, x1);
      y1 = MIN2(scissor_state->maxy, y1);
   }
   bool ok = true;
   if (x1 > x0 && y1 > y0) {
      for (unsigned i = 0; ok && i < fb->nr_cbufs; i++) {
         if ((buffers & (PIPE_CLEAR_COLOR0 << i)) && fb->cbufs[i])
            ok = vp_clear_rt_device(pipe, vp, fb->cbufs[i], color,
                                    x0, y0, x1 - x0, y1 - y0, &cond);
      }
      if (ok && (buffers & PIPE_CLEAR_DEPTHSTENCIL) && fb->zsbuf)
         ok = vp_clear_zs_device(pipe, vp, fb->zsbuf, buffers & PIPE_CLEAR_DEPTHSTENCIL,
                                 depth, stencil, x0, y0, x1 - x0, y1 - y0, &cond);
   }
   if (!ok) {
      if (!vp_cpu_work(vp, "clear", VP_CPU_CLEAR, true)) {
         vp->lp_clear(pipe, buffers, scissor_state, color, depth, stencil);
      }
   }
   for (unsigned i = 0; i < fb->nr_cbufs; i++) {
      if ((buffers & (PIPE_CLEAR_COLOR0 << i)) && fb->cbufs[i])
         vp_dirty_resource(pipe, fb->cbufs[i]->texture);
   }
   if ((buffers & PIPE_CLEAR_DEPTHSTENCIL) && fb->zsbuf)
      vp_dirty_resource(pipe, fb->zsbuf->texture);
}

/* A mesh-task dispatch the device cannot take, run by llvmpipe once the
 * resident renders are home. */
static void
vp_draw_mesh_tasks_llvmpipe(struct pipe_context *pipe, struct vp_context *vp,
                            unsigned drawid_offset, const struct pipe_grid_info *info,
                            enum vp_cpu_reason why)
{
   vp->draws_cpu++;
   if (vp_cpu_work(vp, "draw_mesh_tasks", why, true))
      return;
   vp_fb_invalidate(pipe, vp);
   vp_screen_resident_dirty_all(pipe->screen);
   vp->lp_draw_mesh_tasks(pipe, drawid_offset, info);
}

/* Command `m->index` of the indirect dispatch `m->src`, run by llvmpipe: the
 * device draw that would have read its grid could not be taken. */
static void
vp_draw_mesh_command_llvmpipe(struct pipe_context *pipe, struct vp_context *vp,
                              unsigned drawid_offset, const struct vp_mesh_dev *m)
{
   struct pipe_grid_info d = *m->src;
   if (d.indirect_draw_count) {
      struct pipe_transfer *cxfer = NULL;
      const uint32_t *c = (const uint32_t *)pipe_buffer_map_range(
         pipe, d.indirect_draw_count, d.indirect_draw_count_offset, sizeof(*c), PIPE_MAP_READ,
         &cxfer);
      if (!c) {
         mesa_loge("vortexpipe: draw_mesh_tasks: the draw count is unreadable; the draw is skipped");
         return;
      }
      const bool live = m->index < *c;
      pipe_buffer_unmap(pipe, cxfer);
      if (!live)
         return;
      d.indirect_draw_count = NULL;
   }
   d.indirect_offset += m->index * (d.indirect_stride ? d.indirect_stride : 12u);
   d.draw_count = 1;
   vp->lp_draw_mesh_tasks(pipe, drawid_offset, &d);
}

/* One mesh-task dispatch: `info`'s grid, or with `m` the grid the device reads. */
static void
vp_draw_mesh_one(struct pipe_context *pipe, struct vp_context *vp, unsigned drawid_offset,
                 const struct pipe_grid_info *info, struct vp_mesh_dev *m)
{
   if (!(m && m->record) && (!info->grid[0] || !info->grid[1] || !info->grid[2]))
      return;
   const struct vp_cso *ms = vp->cur_ms;
   struct pipe_draw_info di;
   memset(&di, 0, sizeof di);
   di.mode = ms ? (enum mesa_prim)ms->ms_info.prim_type : MESA_PRIM_TRIANGLES;
   di.instance_count = 1;
   const struct pipe_draw_start_count_bias d = { .start = 0, .count = 1 };
   vp_draw(pipe, &di, drawid_offset, NULL, &d, 1, info, m);
}

/* An indirect mesh dispatch without a task shader, its grids and count left on
 * the device: each command is a draw whose windows the device sizes from the
 * grid it reads, a command past the count drawing nothing. A grid larger than
 * the windows recorded for it is finished by a draw of the rest, its grid read
 * on the host. False when the device cannot read the commands. */
static bool
vp_draw_mesh_tasks_device(struct pipe_context *pipe, struct vp_context *vp,
                          unsigned drawid_offset, const struct pipe_grid_info *info)
{
   if (vp->cur_ts || !vp->cur_ms || !vp_dev_args_usable(pipe, vp))
      return false;
   if (!info->draw_count)
      return true;
   const unsigned stride = info->indirect_stride ? info->indirect_stride : 12u;
   const uint64_t span = (uint64_t)stride * (info->draw_count - 1u) + 12u;
   const uint8_t *base = NULL;
   uint32_t size = 0;
   uint64_t rec = 0, cnt = 0;
   if (!vp_resource_host_range(info->indirect, &base, &size) ||
       (uint64_t)info->indirect_offset + span > size ||
       !vp_dev_args_stage(pipe->screen, vp->dev, base + info->indirect_offset, (uint32_t)span,
                          &rec))
      return false;
   if (info->indirect_draw_count) {
      const uint8_t *cbase = NULL;
      uint32_t csize = 0;
      if (!vp_resource_host_range(info->indirect_draw_count, &cbase, &csize) ||
          (uint64_t)info->indirect_draw_count_offset + sizeof(uint32_t) > csize ||
          !vp_dev_args_stage(pipe->screen, vp->dev, cbase + info->indirect_draw_count_offset,
                             sizeof(uint32_t), &cnt))
         return false;
   }
   for (unsigned i = 0; i < info->draw_count; i++) {
      struct pipe_grid_info d = *info;
      d.indirect = NULL;
      d.indirect_draw_count = NULL;
      d.draw_count = 1;
      d.grid[0] = d.grid[1] = d.grid[2] = 1;
      struct vp_mesh_dev m = { .record = rec + (uint64_t)i * stride, .count = cnt, .index = i,
                               .src = info };
      vp_draw_mesh_one(pipe, vp, drawid_offset + i, &d, &m);
      if (!m.overflow_first)
         continue;
      vp->host_mesh_reads++;
      struct pipe_transfer *xfer = NULL;
      const uint32_t *g = (const uint32_t *)pipe_buffer_map_range(
         pipe, info->indirect, info->indirect_offset + i * stride, 12u, PIPE_MAP_READ, &xfer);
      if (!g) {
         mesa_loge("vortexpipe: draw_mesh_tasks: an indirect grid past its windows is unreadable");
         continue;
      }
      memcpy(d.grid, g, sizeof d.grid);
      pipe_buffer_unmap(pipe, xfer);
      struct vp_mesh_dev rest = { .first_mesh = m.overflow_first };
      vp_draw_mesh_one(pipe, vp, drawid_offset + i, &d, &rest);
   }
   return true;
}

/* A mesh-task dispatch. An indirect one without a task shader leaves its grids
 * and draw count to the device where it can; otherwise it reads them -- and
 * its draw count from a count buffer -- on the host, each grid becoming the
 * direct dispatch it describes with its own draw index, as an indirect draw
 * does. A grid with a zero dimension launches nothing. */
static void
vp_draw_mesh_tasks(struct pipe_context *pipe, unsigned drawid_offset,
                   const struct pipe_grid_info *info)
{
   struct vp_context *vp = vp_reg_get(pipe);
   if (info->indirect) {
      if (vp_draw_mesh_tasks_device(pipe, vp, drawid_offset, info))
         return;
      vp->host_mesh_reads++;
      unsigned n = info->draw_count;
      if (info->indirect_draw_count) {
         struct pipe_transfer *cxfer = NULL;
         const uint32_t *c = (const uint32_t *)pipe_buffer_map_range(
            pipe, info->indirect_draw_count, info->indirect_draw_count_offset, sizeof(*c),
            PIPE_MAP_READ, &cxfer);
         if (!c) {
            vp_draw_mesh_tasks_llvmpipe(pipe, vp, drawid_offset, info, VP_CPU_INDIRECT);
            return;
         }
         n = MIN2(n, *c);
         pipe_buffer_unmap(pipe, cxfer);
      }
      if (!n)
         return;
      const unsigned stride = info->indirect_stride ? info->indirect_stride : 12u;
      struct pipe_transfer *xfer = NULL;
      const uint8_t *base = (const uint8_t *)pipe_buffer_map_range(
         pipe, info->indirect, info->indirect_offset, stride * (n - 1u) + 12u, PIPE_MAP_READ,
         &xfer);
      if (!base) {
         vp_draw_mesh_tasks_llvmpipe(pipe, vp, drawid_offset, info, VP_CPU_INDIRECT);
         return;
      }
      for (unsigned i = 0; i < n; i++) {
         struct pipe_grid_info d = *info;
         d.indirect = NULL;
         d.indirect_draw_count = NULL;
         d.draw_count = 1;
         memcpy(d.grid, base + (size_t)i * stride, sizeof d.grid);
         vp_draw_mesh_one(pipe, vp, drawid_offset + i, &d, NULL);
      }
      pipe_buffer_unmap(pipe, xfer);
      return;
   }
   vp_draw_mesh_one(pipe, vp, drawid_offset, info, NULL);
}

/* Most vertices a byte-count draw is sized for on the device; more are drawn
 * by the host after it, from the counter. VORTEXPIPE_BYTECOUNT_BOUND lowers it
 * (tests/vulkan/drawindirect drives the split with it). */
static uint32_t
vp_byte_count_bound(void)
{
   static int bound = -1;
   if (bound < 0) {
      const char *e = getenv("VORTEXPIPE_BYTECOUNT_BOUND");
      const long v = e ? strtol(e, NULL, 0) : 0;
      bound = v > 0 && v < 3072 ? (int)v : 3072;
   }
   return (uint32_t)bound;
}

/* A byte-count draw (pipe_caps::draw_indirect_byte_count): its vertex count is
 * a byte counter in device memory. On the device it stays there: the draw is
 * sized for a bound, and bytecount_k turns the counter into the vertex launch's
 * size and setup's primitive count where the draw runs. A draw the device does
 * not take as a plain list -- or the vertices past the bound -- the host reads
 * the counter for and draws directly. */
static void
vp_draw_byte_count(struct pipe_context *pipe, struct vp_context *vp,
                   const struct pipe_draw_info *info, unsigned drawid_offset,
                   const struct pipe_draw_indirect_info *indirect)
{
   const bool list = info->mode == MESA_PRIM_POINTS || info->mode == MESA_PRIM_LINES ||
                     info->mode == MESA_PRIM_TRIANGLES;
   const uint32_t per = vp_prim_verts(info->mode);
   struct vp_byte_count bc = {
      .bias = indirect->byte_count_bias,
      .stride = indirect->byte_count_stride,
      .per = per,
   };
   const uint8_t *base = NULL;
   uint32_t size = 0;
   if (list && info->instance_count == 1 && vp_byte_count_bound() >= per &&
       vp_dev_args_usable(pipe, vp) &&
       vp_resource_host_range(indirect->buffer, &base, &size) &&
       (uint64_t)indirect->offset + sizeof(uint32_t) <= size &&
       vp_dev_args_stage(pipe->screen, vp->dev, base + indirect->offset, sizeof(uint32_t),
                         &bc.counter_addr)) {
      const struct pipe_draw_start_count_bias d = {
         .count = vp_byte_count_bound() - vp_byte_count_bound() % per,
      };
      vp->byte_count = &bc;
      vp_draw(pipe, info, drawid_offset, NULL, &d, 1, NULL, NULL);
      vp->byte_count = NULL;
   }
   struct pipe_draw_start_count_bias rest = { 0 };
   if (bc.taken) {
      vp_count_draw(vp, info, bc.out[0], 1u, false, false, NULL, NULL);
      if (!bc.out[1])
         return;
      rest.start = bc.out[0];
      rest.count = bc.out[1];
   } else {
      uint32_t bytes = 0;
      pipe_buffer_read(pipe, indirect->buffer, indirect->offset, sizeof bytes, &bytes);
      rest.count = (bytes > bc.bias ? bytes - bc.bias : 0u) / bc.stride;
   }
   vp->host_bytecount_reads++;
   if (rest.count)
      vp_draw(pipe, info, drawid_offset, NULL, &rest, 1, NULL, NULL);
}

static void
vp_draw_vbo(struct pipe_context *pipe,
            const struct pipe_draw_info *info,
            unsigned drawid_offset,
            const struct pipe_draw_indirect_info *indirect,
            const struct pipe_draw_start_count_bias *draws,
            unsigned num_draws)
{
   if (indirect && indirect->byte_count_stride) {
      vp_draw_byte_count(pipe, vp_reg_get(pipe), info, drawid_offset, indirect);
      return;
   }
   vp_draw(pipe, info, drawid_offset, indirect, draws, num_draws, NULL, NULL);
}

static void
vp_get_query_result_resource(struct pipe_context *pipe, struct pipe_query *q,
                             enum pipe_query_flags flags,
                             enum pipe_query_value_type result_type,
                             int index, struct pipe_resource *resource,
                             unsigned offset)
{
   struct vp_context *vp = vp_reg_get(pipe);
   /* Folded even without PIPE_QUERY_WAIT: llvmpipe could find the query done
    * and write a result that lacks the device's counts. */
   vp_query_fold(pipe, vp_query_find(vp, q));
   vp_cpu_work(vp, "get_query_result_resource", VP_CPU_QUERY_RESULT, false);
   vp->lp_get_query_result_resource(pipe, q, flags, result_type, index,
                                    resource, offset);
   vp_dirty_resource(pipe, resource);
}

/* ---- context creation ----------------------------------------------- */

struct pipe_context *
vp_context_create(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct vp_screen *vps = vp_reg_get(screen);
   struct pipe_context *pipe = vps->lp_context_create(screen, priv, flags);
   if (!pipe)
      return NULL;

   struct vp_context *vp = CALLOC_STRUCT(vp_context);
   if (!vp)
      return pipe;          /* degrade to plain llvmpipe context */

   vp->dev                     = vps->dev;
   vp->xfer_base               = vp_xfer;
   vp->raster_pool             = vp_raster_pool_create();
   vp->sample_mask             = ~0u;
   vp->lp_create_compute_state = pipe->create_compute_state;
   vp->lp_bind_compute_state   = pipe->bind_compute_state;
   vp->lp_delete_compute_state = pipe->delete_compute_state;
   vp->lp_launch_grid          = pipe->launch_grid;
   vp->lp_set_constant_buffer  = pipe->set_constant_buffer;
   vp->lp_set_shader_buffers   = pipe->set_shader_buffers;
   vp->lp_create_vs_state      = pipe->create_vs_state;
   vp->lp_bind_vs_state        = pipe->bind_vs_state;
   vp->lp_delete_vs_state      = pipe->delete_vs_state;
   vp->lp_create_gs_state      = pipe->create_gs_state;
   vp->lp_bind_gs_state        = pipe->bind_gs_state;
   vp->lp_delete_gs_state      = pipe->delete_gs_state;
   vp->lp_create_tcs_state     = pipe->create_tcs_state;
   vp->lp_bind_tcs_state       = pipe->bind_tcs_state;
   vp->lp_delete_tcs_state     = pipe->delete_tcs_state;
   vp->lp_create_tes_state     = pipe->create_tes_state;
   vp->lp_bind_tes_state       = pipe->bind_tes_state;
   vp->lp_delete_tes_state     = pipe->delete_tes_state;
   vp->lp_set_patch_vertices   = pipe->set_patch_vertices;
   vp->lp_create_ts_state      = pipe->create_ts_state;
   vp->lp_bind_ts_state        = pipe->bind_ts_state;
   vp->lp_delete_ts_state      = pipe->delete_ts_state;
   vp->lp_create_ms_state      = pipe->create_ms_state;
   vp->lp_bind_ms_state        = pipe->bind_ms_state;
   vp->lp_delete_ms_state      = pipe->delete_ms_state;
   vp->lp_draw_vbo             = pipe->draw_vbo;
   vp->lp_create_fs_state      = pipe->create_fs_state;
   vp->lp_bind_fs_state        = pipe->bind_fs_state;
   vp->lp_delete_fs_state      = pipe->delete_fs_state;
   vp->lp_set_framebuffer_state = pipe->set_framebuffer_state;
   vp->lp_create_query         = pipe->create_query;
   vp->lp_destroy_query        = pipe->destroy_query;
   vp->lp_begin_query          = pipe->begin_query;
   vp->lp_end_query            = pipe->end_query;
   vp->lp_get_query_result     = pipe->get_query_result;
   vp->lp_set_active_query_state = pipe->set_active_query_state;
   vp->lp_create_dsa_state     = pipe->create_depth_stencil_alpha_state;
   vp->lp_bind_dsa_state       = pipe->bind_depth_stencil_alpha_state;
   vp->lp_delete_dsa_state     = pipe->delete_depth_stencil_alpha_state;
   vp->lp_create_blend_state   = pipe->create_blend_state;
   vp->lp_bind_blend_state     = pipe->bind_blend_state;
   vp->lp_delete_blend_state   = pipe->delete_blend_state;
   vp->lp_set_blend_color      = pipe->set_blend_color;
   vp->lp_set_sample_mask      = pipe->set_sample_mask;
   vp->lp_set_min_samples      = pipe->set_min_samples;
   vp->lp_set_stencil_ref      = pipe->set_stencil_ref;
   vp->lp_create_rasterizer_state = pipe->create_rasterizer_state;
   vp->lp_bind_rasterizer_state   = pipe->bind_rasterizer_state;
   vp->lp_delete_rasterizer_state = pipe->delete_rasterizer_state;
   vp->lp_set_viewport_states  = pipe->set_viewport_states;
   vp->lp_set_scissor_states   = pipe->set_scissor_states;
   vp->lp_create_texture_handle = pipe->create_texture_handle;
   vp->lp_create_image_handle  = pipe->create_image_handle;
   vp->lp_delete_texture_handle = pipe->delete_texture_handle;
   vp->lp_create_vertex_elements_state = pipe->create_vertex_elements_state;
   vp->lp_bind_vertex_elements_state   = pipe->bind_vertex_elements_state;
   vp->lp_delete_vertex_elements_state = pipe->delete_vertex_elements_state;
   vp->lp_set_vertex_buffers   = pipe->set_vertex_buffers;
   vp->lp_flush                = pipe->flush;
   vp->lp_render_condition     = pipe->render_condition;
   vp->lp_render_condition_mem = pipe->render_condition_mem;
   vp->lp_context_destroy      = pipe->destroy;
   vp_reg_put(pipe, vp);

   vp->lp_buffer_subdata       = pipe->buffer_subdata;
   vp->lp_texture_subdata      = pipe->texture_subdata;
   vp->lp_buffer_unmap         = pipe->buffer_unmap;
   vp->lp_texture_unmap        = pipe->texture_unmap;
   vp->lp_clear_buffer         = pipe->clear_buffer;
   vp->lp_clear_texture        = pipe->clear_texture;
   vp->lp_clear_render_target  = pipe->clear_render_target;
   vp->lp_clear_depth_stencil  = pipe->clear_depth_stencil;
   vp->lp_resource_copy_region = pipe->resource_copy_region;
   vp->lp_blit                 = pipe->blit;
   vp->lp_clear                = pipe->clear;
   vp->lp_draw_mesh_tasks      = pipe->draw_mesh_tasks;
   vp->lp_get_query_result_resource = pipe->get_query_result_resource;
   vp->lp_set_stream_output_targets = pipe->set_stream_output_targets;
   vp->lp_stream_output_target_offset = pipe->stream_output_target_offset;
   pipe->buffer_subdata        = vp_buffer_subdata;
   pipe->texture_subdata       = vp_texture_subdata;
   pipe->buffer_unmap          = vp_transfer_unmap;
   pipe->texture_unmap         = vp_transfer_unmap;
   pipe->clear_buffer          = vp_clear_buffer;
   pipe->clear_texture         = vp_clear_texture;
   pipe->clear_render_target   = vp_clear_render_target;
   pipe->clear_depth_stencil   = vp_clear_depth_stencil;
   pipe->resource_copy_region  = vp_resource_copy_region;
   pipe->blit                  = vp_blit;
   pipe->copy_buffer_to_texture = vp_copy_buffer_to_texture;
   pipe->copy_texture_to_buffer = vp_copy_texture_to_buffer;
   pipe->host_memory_written    = vp_host_memory_written;
   if (vp_screen_has_rtu(pipe->screen))
      pipe->encode_acceleration_structure = vp_encode_acceleration_structure;
   if (vp->lp_clear)
      pipe->clear              = vp_clear;
   if (vp->lp_draw_mesh_tasks && vp->lp_create_ms_state) {
      pipe->draw_mesh_tasks    = vp_draw_mesh_tasks;
      pipe->create_ts_state    = vp_create_ts_state;
      pipe->bind_ts_state      = vp_bind_ts_state;
      pipe->delete_ts_state    = vp_delete_ts_state;
      pipe->create_ms_state    = vp_create_ms_state;
      pipe->bind_ms_state      = vp_bind_ms_state;
      pipe->delete_ms_state    = vp_delete_ms_state;
   }
   if (vp->lp_get_query_result_resource)
      pipe->get_query_result_resource = vp_get_query_result_resource;
   if (vp->lp_set_active_query_state)
      pipe->set_active_query_state = vp_set_active_query_state;
   pipe->set_stream_output_targets   = vp_set_stream_output_targets;
   pipe->stream_output_target_offset = vp_stream_output_target_offset;

   pipe->create_compute_state = vp_create_compute_state;
   pipe->bind_compute_state   = vp_bind_compute_state;
   pipe->delete_compute_state = vp_delete_compute_state;
   pipe->launch_grid          = vp_launch_grid;
   pipe->set_constant_buffer  = vp_set_constant_buffer;
   pipe->set_shader_buffers   = vp_set_shader_buffers;
   pipe->create_vs_state      = vp_create_vs_state;
   pipe->bind_vs_state        = vp_bind_vs_state;
   pipe->delete_vs_state      = vp_delete_vs_state;
   pipe->create_gs_state      = vp_create_gs_state;
   pipe->create_tcs_state     = vp_create_tcs_state;
   pipe->bind_tcs_state       = vp_bind_tcs_state;
   pipe->delete_tcs_state     = vp_delete_tcs_state;
   pipe->create_tes_state     = vp_create_tes_state;
   pipe->bind_tes_state       = vp_bind_tes_state;
   pipe->delete_tes_state     = vp_delete_tes_state;
   pipe->set_patch_vertices   = vp_set_patch_vertices;
   pipe->bind_gs_state        = vp_bind_gs_state;
   pipe->delete_gs_state      = vp_delete_gs_state;
   pipe->draw_vbo             = vp_draw_vbo;
   pipe->render_condition     = vp_render_condition;
   pipe->render_condition_mem = vp_render_condition_mem;
   pipe->create_fs_state      = vp_create_fs_state;
   pipe->bind_fs_state        = vp_bind_fs_state;
   pipe->delete_fs_state      = vp_delete_fs_state;
   pipe->set_framebuffer_state = vp_set_framebuffer_state;
   pipe->create_query         = vp_create_query;
   pipe->destroy_query        = vp_destroy_query;
   pipe->begin_query          = vp_begin_query;
   pipe->end_query            = vp_end_query;
   pipe->get_query_result     = vp_get_query_result;
   pipe->flush                 = vp_flush;
   pipe->create_depth_stencil_alpha_state = vp_create_dsa_state;
   pipe->bind_depth_stencil_alpha_state   = vp_bind_dsa_state;
   pipe->delete_depth_stencil_alpha_state = vp_delete_dsa_state;
   pipe->create_blend_state   = vp_create_blend_state;
   pipe->bind_blend_state     = vp_bind_blend_state;
   pipe->delete_blend_state   = vp_delete_blend_state;
   pipe->set_blend_color      = vp_set_blend_color;
   pipe->set_sample_mask      = vp_set_sample_mask;
   pipe->set_min_samples      = vp_set_min_samples;
   pipe->set_stencil_ref      = vp_set_stencil_ref;
   pipe->create_rasterizer_state = vp_create_rasterizer_state;
   pipe->bind_rasterizer_state   = vp_bind_rasterizer_state;
   pipe->delete_rasterizer_state = vp_delete_rasterizer_state;
   pipe->set_viewport_states   = vp_set_viewport_states;
   pipe->set_scissor_states    = vp_set_scissor_states;
   pipe->create_texture_handle = vp_create_texture_handle;
   pipe->create_image_handle   = vp_create_image_handle;
   pipe->delete_texture_handle = vp_delete_texture_handle;
   pipe->create_vertex_elements_state = vp_create_vertex_elements_state;
   pipe->bind_vertex_elements_state   = vp_bind_vertex_elements_state;
   pipe->delete_vertex_elements_state = vp_delete_vertex_elements_state;
   pipe->set_vertex_buffers   = vp_set_vertex_buffers;
   pipe->destroy              = vp_context_destroy;

   vp_dbg("vortexpipe: context created -- hooks installed");
   return pipe;
}
