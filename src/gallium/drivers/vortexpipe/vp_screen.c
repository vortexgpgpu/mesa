/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vortexpipe -- Vortex GPU Gallium driver.
 *
 * vortexpipe_create_screen() builds an llvmpipe pipe_screen, opens
 * the Vortex device, and patches the screen's context_create /
 * destroy entry points so vortexpipe can intercept context
 * creation (and, through it, the compute hooks -- see vp_context.c).
 * Everything not overridden continues to run on llvmpipe; the
 * Vortex compute path is filled in by the later Phase 2 increments.
 * See docs/proposals/vulkan_support_proposal.md in the Vortex tree.
 */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vp_public.h"
#include "vp_private.h"
#include "vp_raster.h"            /* vp_raster_frontend_release */
#include "vp_compile.h"          /* vp_compile_set_zacas */
#include "vp_nir_to_llvm.h"       /* vp_nir_lower_fdiv_to_tfu */
#include "gfx_mesh_abi.h"         /* GFX_MESH_LMEM_BYTES */
#include "llvmpipe/lp_public.h"
#include "llvmpipe/lp_texture.h"   /* struct llvmpipe_resource: a resource's host base */
#include "gallivm/lp_bld_jit_types.h" /* lp_descriptor, lp_texture_functions */
#include "gallivm/lp_bld_sample.h"    /* lp_static_texture_state */
#include "gfx_sparse.h"
#include "util/format/u_format.h"     /* util_format_get_tilesize */
#include "nir.h"
#include "gallivm/lp_bld_nir.h"
#include "util/u_memory.h"
#include "util/set.h"
#include "util/log.h"
#include "util/os_misc.h"        /* os_get_page_size */

struct vp_xfer_stats vp_xfer;

/* ---- resource residency -------------------------------------------------- *
 * A device buffer per host allocation, living as long as the resource does
 * rather than as long as one dispatch. See struct vp_screen for why eviction,
 * not lookup, is the load-bearing half. */

/* The host bytes a resource owns, whatever its shape. Both kinds reach the
 * residency table -- a buffer through its descriptor's pointer, a texture
 * through the base an image descriptor carries -- so a hook that understood
 * only buffers would leave every resident image un-evicted and un-invalidated.
 * llvmpipe stores the two in different members and asserts on the wrong one,
 * which is why this cannot be a single accessor. Returns false when the range
 * is unknown, and the caller must then treat the resource as not resident. */
bool
vp_resource_host_range(struct pipe_resource *pres, const uint8_t **out_base,
                       uint32_t *out_size)
{
   const struct llvmpipe_resource *lpr = llvmpipe_resource_const(pres);

   if (llvmpipe_resource_is_texture(pres)) {
      *out_base = lpr->tex_data;
      /* size_required, not total_alloc_size: the latter is left at zero for a
       * texture allocated through the backing-memory path, which is how an
       * ordinary storage image arrives, and a zero size reads as "no range" and
       * silently skips the invalidation this exists to perform. */
      *out_size = (uint32_t)lpr->size_required;
   } else {
      *out_base = lpr->data;
      *out_size = pres->width0;
   }
   return *out_base && *out_size;
}

/* Drop every entry whose host range overlaps [base, base+size). A descriptor
 * may point partway into a resource, so an entry's host_base is the range that
 * was first asked for and need not equal the resource's own base -- overlap is
 * the test that catches all of them, equality would not. */
static void
vp_resident_evict_range(struct vp_screen *vps, const uint8_t *base, uint32_t size)
{
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; ) {
      struct vp_resident *e = &vps->resident[i];
      if (e->host_base < base + size && base < e->host_base + e->size) {
         vx_buffer_release(e->buf);
         free(e->dirty);
         vps->resident[i] = vps->resident[--vps->n_resident];
      } else {
         i++;
      }
   }
   for (unsigned i = 0; i < vps->n_tex_mirror; ) {
      struct vp_tex_mirror *m = &vps->tex_mirror[i];
      if (m->host_base < base + size && base < m->host_base + m->size) {
         vx_buffer_release(m->buf);
         vps->tex_mirror[i] = vps->tex_mirror[--vps->n_tex_mirror];
      } else {
         i++;
      }
   }
   simple_mtx_unlock(&vps->resident_lock);
}

/* Mark the pages of `e` that [base, base+size) touches. */
static void
vp_resident_mark(struct vp_resident *e, const uint8_t *base, uint32_t size, bool dirty)
{
   if (e->alias)
      return;
   const uint8_t *lo = MAX2(base, e->host_base);
   const uint8_t *hi = MIN2(base + size, e->host_base + e->size);
   if (lo >= hi)
      return;
   const uint32_t first = (uint32_t)(lo - e->host_base) / VP_RESIDENT_PAGE;
   const uint32_t last = (uint32_t)(hi - e->host_base - 1) / VP_RESIDENT_PAGE;
   for (uint32_t pg = first; pg <= last; pg++) {
      if (dirty)
         e->dirty[pg / 32] |= 1u << (pg % 32);
      else
         e->dirty[pg / 32] &= ~(1u << (pg % 32));
   }
}

static void
vp_resident_mark_all(struct vp_resident *e)
{
   vp_resident_mark(e, e->host_base, e->size, true);
}

/* Every entry overlapping [base, base+size) is marked as the caller asks; the
 * walk covers the whole table, since a range can span entries. */
static void
vp_resident_set_dirty(struct vp_screen *vps, const uint8_t *base, uint32_t size,
                      bool dirty)
{
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; i++)
      vp_resident_mark(&vps->resident[i], base, size, dirty);
   /* A mirror is only ever cleaned by vp_screen_tex_mirror_put, never by a
    * buffer upload that happens to overlap it. */
   if (dirty) {
      for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
         struct vp_tex_mirror *m = &vps->tex_mirror[i];
         if (m->host_base < base + size && base < m->host_base + m->size)
            m->dirty = true;
      }
   }
   simple_mtx_unlock(&vps->resident_lock);
}

void
vp_screen_resident_dirty(struct pipe_screen *screen, const void *host,
                         uint32_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (vps) {
      vp_resident_set_dirty(vps, host, bytes, true);
   }
}

/* The RTU walks a scene of its own, which the device encodes into each
 * acceleration structure next to lavapipe's (vp_raster_as_encode). */
static uint32_t
vp_accel_struct_driver_size(struct pipe_screen *screen, unsigned geometry, uint32_t leaf_count)
{
   return pipe_as_region_bytes(geometry, leaf_count);
}

/* Debug overrides of the device's stage bits, each a comma-separated list of
 * tex, raster, om, rtu, zacas, amo64, zfhmin, om_srgb, tfu, tfu_rcp, tfu_rsqrt,
 * cp_indirect:
 *   VORTEXPIPE_CAPS_MASK  hides a unit the device has, so its software path runs
 *                         on hardware that could do the work (a positive test of
 *                         the fallback on a full build).
 *   VORTEXPIPE_CAPS_FORCE claims a unit the device lacks, so vortexpipe emits that
 *                         unit's instructions, registers and commands anyway: the
 *                         known-bad control of a build without the unit, which
 *                         must fail (illegal instruction, mismatch or error).
 * Neither has any use outside testing. */
static const struct {
   const char *name;
   uint64_t    bit;   /* VX_CAPS_ISA_FLAGS bit; 0 = VX_CAPS_CP_INDIRECT */
} vp_caps_names[] = {
   { "tex",         VX_ISA_EXT_TEX },      /* misa ext bit 6 */
   { "raster",      VX_ISA_EXT_RASTER },   /* misa ext bit 7 */
   { "om",          VX_ISA_EXT_OM },       /* misa ext bit 8 */
   { "rtu",         VX_ISA_EXT_RTU },      /* misa ext bit 11 */
   { "zacas",       VX_ISA_EXT_ZACAS },    /* misa ext bit 16 */
   { "amo64",       VX_ISA_EXT_AMO64 },    /* misa ext bit 17 */
#ifdef VX_ISA_EXT_ZFHMIN
   { "zfhmin",      VX_ISA_EXT_ZFHMIN },   /* misa ext bit 13 */
#endif
#ifdef VX_ISA_EXT_OM_SRGB
   { "om_srgb",     VX_ISA_EXT_OM_SRGB },  /* misa ext bit 18 */
#endif
#ifdef VX_ISA_EXT_TFU
   { "tfu",         VX_ISA_EXT_TFU },      /* misa ext bit 12 */
#endif
#ifdef VX_ISA_TFU_RCP_FAST
   { "tfu_rcp",     VX_ISA_TFU_RCP_FAST },   /* misa ext bit 25 */
#endif
#ifdef VX_ISA_TFU_RSQRT_FAST
   { "tfu_rsqrt",   VX_ISA_TFU_RSQRT_FAST }, /* misa ext bit 26 */
#endif
   { "cp_indirect", 0 },
};

static uint64_t
vp_caps_env(const char *var, bool *cp_indirect)
{
   uint64_t bits = 0;
   const char *v = getenv(var);
   *cp_indirect = false;
   while (v && *v) {
      size_t n = strcspn(v, ",: ");
      bool known = false;
      for (unsigned i = 0; i < ARRAY_SIZE(vp_caps_names); i++) {
         if (n == strlen(vp_caps_names[i].name) && !strncmp(v, vp_caps_names[i].name, n)) {
            if (vp_caps_names[i].bit)
               bits |= vp_caps_names[i].bit;
            else
               *cp_indirect = true;
            known = true;
         }
      }
      if (n && !known)
         mesa_logw("vortexpipe: %s: unknown unit '%.*s'", var, (int)n, v);
      v += n;
      v += strspn(v, ",: ");
   }
   return bits;
}

bool
vp_screen_has_rtu(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   return vps && vps->has_rtu;
}

void
vp_screen_resident_dirty_all(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps) {
      return;
   }
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; i++) {
      vp_resident_mark_all(&vps->resident[i]);
   }
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      vps->tex_mirror[i].dirty = true;
   }
   simple_mtx_unlock(&vps->resident_lock);
}

/* The device copies the host can change without a gallium call: every buffer
 * (each allocation stays persistently mapped) and linear images. Optimal-tiling
 * images change only through calls that already mark them. */
void
vp_screen_resident_dirty_mapped(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps) {
      return;
   }
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; i++) {
      vp_resident_mark_all(&vps->resident[i]);
   }
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      if (vps->tex_mirror[i].res->bind & PIPE_BIND_LINEAR)
         vps->tex_mirror[i].dirty = true;
   }
   simple_mtx_unlock(&vps->resident_lock);
}

uint64_t
vp_screen_resident_addr(struct pipe_screen *screen, const void *host,
                        uint32_t bytes, vx_buffer_h *out_buf, uint32_t *out_off)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;

   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; i++) {
      struct vp_resident *e = &vps->resident[i];
      if (p >= e->host_base && p + bytes <= e->host_base + e->size) {
         uint32_t off = (uint32_t)(p - e->host_base);
         *out_buf = e->buf;
         *out_off = e->pad + off;
         uint64_t addr = e->dev_addr + off;
         simple_mtx_unlock(&vps->resident_lock);
         return addr;
      }
   }

   /* No entry contains the range. A range of a mapped allocation takes the
    * whole allocation, which no other entry can overlap. */
   const uint8_t *lo = p;
   const uint8_t *hi = p + bytes;
   bool in_alloc = false;
   vx_buffer_h vbuf = NULL;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem; i++) {
      const struct vp_mem_alloc *m = &vps->mem[i];
      if (m->host && m->size <= UINT32_MAX && lo >= m->host && hi <= m->host + m->size) {
         lo = m->host;
         hi = m->host + m->size;
         in_alloc = true;
         break;
      }
   }
   /* A sparse resource's reservation and its residency bitmap are page
    * aligned and live as long as the resource, like an allocation. */
   for (unsigned i = 0; !in_alloc && i < vps->n_sparse; i++) {
      const struct vp_sparse_res *sp = &vps->sparse[i];
      const uint8_t *bm = (const uint8_t *)sp->bitmap;
      if (lo >= sp->host && hi <= sp->host + sp->size) {
         lo = sp->host;
         hi = sp->host + sp->size;
         in_alloc = true;
         vbuf = sp->vbuf;
      } else if (bm && lo >= bm && hi <= bm + sp->bitmap_bytes) {
         lo = bm;
         hi = bm + sp->bitmap_bytes;
         in_alloc = true;
      }
   }
   simple_mtx_unlock(&vps->mem_lock);

   /* Anything else that merely overlaps is absorbed rather than left beside a
    * second device copy of the same host bytes, whose write-backs would race.
    * Its buffer is released, so this can only be met outside a submission:
    * every range a submission resolves either lies in an allocation or is
    * resolved before the work that uses it is enqueued. */
   for (unsigned i = 0; i < vps->n_resident; ) {
      struct vp_resident *e = &vps->resident[i];
      if (e->host_base < hi && lo < e->host_base + e->size) {
         if (e->host_base < lo) {
            lo = e->host_base;
         }
         if (e->host_base + e->size > hi) {
            hi = e->host_base + e->size;
         }
         vx_buffer_release(e->buf);
         free(e->dirty);
         vps->resident[i] = vps->resident[--vps->n_resident];
      } else {
         i++;
      }
   }

   if (vps->n_resident == vps->resident_cap) {
      unsigned cap = vps->resident_cap ? vps->resident_cap * 2 : 16;
      struct vp_resident *t = realloc(vps->resident, cap * sizeof *t);
      if (!t) {
         simple_mtx_unlock(&vps->resident_lock);
         return 0;
      }
      vps->resident     = t;
      vps->resident_cap = cap;
   }

   uint32_t span = (uint32_t)(hi - lo);
   vx_buffer_h buf = NULL;
   uint64_t addr = 0;
   uint32_t *dirty = NULL;
   uint32_t pad = 0;

   /* An allocation's pages are the device's own when the backend can import
    * them: llvmpipe maps each one page aligned, over whole pages. Anything
    * else -- a host range outside any allocation, or a backend without the
    * import -- is mirrored. */
   bool alias = false;
   if (vbuf) {
      /* The device's own reservation: its MMU maps the bound tiles onto the
       * allocations behind them, so it is never copied. */
      vx_buffer_retain(vbuf);
      buf = vbuf;
      alias = true;
   } else if (in_alloc && p_atomic_read(&vps->import_host) &&
       ((uintptr_t)lo % VP_RESIDENT_PAGE) == 0) {
      buf = (vx_buffer_h)lo;
      vx_result_t r = vx_buffer_create(vps->dev, span,
                                       VX_MEM_READ_WRITE | VX_MEM_IMPORT_HOST, &buf);
      if (r == VX_SUCCESS) {
         alias = true;
      } else {
         if (r == VX_ERR_NOT_SUPPORTED) {
            p_atomic_set(&vps->import_host, false);
            mesa_logw("vortexpipe: the device cannot import host memory; "
                      "allocations are mirrored");
         }
         buf = NULL;
      }
   }
   if (!alias) {
      const uint32_t words = DIV_ROUND_UP(DIV_ROUND_UP(span, VP_RESIDENT_PAGE), 32u);
      dirty = malloc(words * sizeof *dirty);
      /* The copy starts where lo sits within VP_RESIDENT_ALIGN bytes, so every
       * host address keeps its alignment on the device: llvmpipe's ranges need
       * not start 8-byte aligned, and an 8-byte field 8 bytes into a range that
       * starts 4 bytes into a block must not become a misaligned rv64 access. */
      pad = (uint32_t)((uintptr_t)lo % VP_RESIDENT_ALIGN);
      if (!dirty || vx_buffer_create(vps->dev, (uint64_t)span + pad, VX_MEM_READ_WRITE,
                                     &buf) != VX_SUCCESS) {
         free(dirty);
         simple_mtx_unlock(&vps->resident_lock);
         return 0;
      }
      memset(dirty, 0xff, words * sizeof *dirty);   /* never written: holds nothing */
   }
   if (vx_buffer_address(buf, &addr) != VX_SUCCESS) {
      vx_buffer_release(buf);
      free(dirty);
      simple_mtx_unlock(&vps->resident_lock);
      return 0;
   }

   addr += pad;
   vps->resident[vps->n_resident++] = (struct vp_resident){
      .host_base = lo, .size = span, .buf = buf, .pad = pad, .dev_addr = addr,
      .alias = alias, .dirty = dirty,
   };
   vp_dbg("vortexpipe: resident %s %u bytes at +%u (%u live)", alias ? "import" : "alloc",
          span, pad, vps->n_resident);
   simple_mtx_unlock(&vps->resident_lock);
   *out_buf = buf;
   *out_off = pad + (uint32_t)(p - lo);
   return addr + (uint32_t)(p - lo);
}

static inline bool
vp_resident_page_dirty(const struct vp_resident *e, uint32_t page)
{
   return e->dirty[page / 32] & (1u << (page % 32));
}

bool
vp_screen_resident_sync(struct pipe_screen *screen, const void *host, uint32_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool stale = false;
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; !stale && i < vps->n_resident; i++) {
      const struct vp_resident *e = &vps->resident[i];
      const uint8_t *lo = MAX2(p, e->host_base);
      const uint8_t *hi = MIN2(p + bytes, e->host_base + e->size);
      if (lo >= hi || e->alias)
         continue;
      const uint32_t first = (uint32_t)(lo - e->host_base) / VP_RESIDENT_PAGE;
      const uint32_t last = (uint32_t)(hi - e->host_base - 1) / VP_RESIDENT_PAGE;
      for (uint32_t pg = first; !stale && pg <= last; pg++)
         stale = vp_resident_page_dirty(e, pg);
   }
   simple_mtx_unlock(&vps->resident_lock);
   if (!stale)
      return true;
   vx_queue_h q = NULL;
   bool ok = vx_queue_create(vps->dev, NULL, &q) == VX_SUCCESS &&
             vp_screen_resident_upload(screen, q, host, bytes) &&
             vp_queue_finish(q) == VX_SUCCESS;
   if (q)
      vx_queue_release(q);
   return ok;
}

void
vp_screen_tex_mirror_stale(struct pipe_screen *screen, const void *host, uint32_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   if (!vps)
      return;
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      struct vp_tex_mirror *m = &vps->tex_mirror[i];
      if (m->host_base < p + bytes && p < m->host_base + m->size)
         m->dirty = true;
   }
   simple_mtx_unlock(&vps->resident_lock);
}

bool
vp_screen_resident_upload(struct pipe_screen *screen, vx_queue_h q,
                          const void *host, uint32_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool ok = true;
   uint32_t sent = 0;
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; ok && i < vps->n_resident; i++) {
      struct vp_resident *e = &vps->resident[i];
      const uint8_t *lo = MAX2(p, e->host_base);
      const uint8_t *hi = MIN2(p + bytes, e->host_base + e->size);
      if (lo >= hi || e->alias)
         continue;
      const uint32_t first = (uint32_t)(lo - e->host_base) / VP_RESIDENT_PAGE;
      const uint32_t last = (uint32_t)(hi - e->host_base - 1) / VP_RESIDENT_PAGE;
      /* Each run of dirty pages is one write, clipped to the entry. */
      for (uint32_t pg = first; ok && pg <= last; ) {
         if (!vp_resident_page_dirty(e, pg)) {
            pg++;
            continue;
         }
         uint32_t end = pg;
         while (end + 1 <= last && vp_resident_page_dirty(e, end + 1))
            end++;
         const uint32_t off = pg * VP_RESIDENT_PAGE;
         const uint32_t size = MIN2((end + 1) * VP_RESIDENT_PAGE, e->size) - off;
         ok = vx_enqueue_write(q, e->buf, e->pad + off, e->host_base + off, size,
                               0, NULL, NULL) == VX_SUCCESS;
         if (ok) {
            vp_resident_mark(e, e->host_base + off, size, false);
            VP_XFER_ADD(up_bytes, size);
            sent += size;
         }
         pg = end + 1;
      }
   }
   simple_mtx_unlock(&vps->resident_lock);
   if (!ok)
      mesa_loge("vortexpipe: resident upload failed");
   else if (!sent)
      vp_dbg("vortexpipe: resident upload skipped, %u bytes clean", bytes);
   return ok;
}

bool
vp_screen_imports(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   return vps && p_atomic_read(&vps->import_host);
}

uint64_t
vp_screen_zero_cbuf(struct pipe_screen *screen, vx_queue_h q)
{
   static const uint8_t zeros[VP_ZERO_CBUF_BYTES];
   struct vp_screen *vps = vp_reg_get(screen);
   simple_mtx_lock(&vps->zero_cbuf_lock);
   if (!vps->zero_cbuf) {
      vx_buffer_h b = NULL;
      uint64_t dev = 0;
      if (vx_buffer_create(vps->dev, VP_ZERO_CBUF_BYTES, VX_MEM_READ, &b) == VX_SUCCESS &&
          vx_buffer_address(b, &dev) == VX_SUCCESS &&
          vx_enqueue_write(q, b, 0, zeros, VP_ZERO_CBUF_BYTES, 0, NULL, NULL) == VX_SUCCESS) {
         vps->zero_cbuf = b;
         vps->zero_cbuf_dev = dev;
      } else if (b) {
         vx_buffer_release(b);
      }
   }
   const uint64_t dev = vps->zero_cbuf_dev;
   simple_mtx_unlock(&vps->zero_cbuf_lock);
   return dev;
}

bool
vp_screen_resident_shared(struct pipe_screen *screen, const void *host, uint32_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool shared = false;
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_resident; i++) {
      const struct vp_resident *e = &vps->resident[i];
      if (p >= e->host_base && p + bytes <= e->host_base + e->size) {
         shared = e->alias;
         break;
      }
   }
   simple_mtx_unlock(&vps->resident_lock);
   return shared;
}

bool
vp_screen_tex_mirror_get(struct pipe_screen *screen, struct pipe_resource *res,
                         uint32_t vx_format, enum pipe_format src_format,
                         struct vp_tex_mirror *out)
{
   struct vp_screen *vps = vp_reg_get(screen);
   bool hit = false;
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      const struct vp_tex_mirror *m = &vps->tex_mirror[i];
      if (m->res == res && m->vx_format == vx_format && m->src_format == src_format) {
         if (!m->dirty) {
            *out = *m;
            hit = true;
         }
         break;
      }
   }
   simple_mtx_unlock(&vps->resident_lock);
   return hit;
}

bool
vp_screen_tex_mirror_put(struct pipe_screen *screen, const struct vp_tex_mirror *m)
{
   struct vp_screen *vps = vp_reg_get(screen);
   simple_mtx_lock(&vps->resident_lock);
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      struct vp_tex_mirror *e = &vps->tex_mirror[i];
      if (e->res == m->res && e->vx_format == m->vx_format &&
          e->src_format == m->src_format) {
         if (e->buf != m->buf)
            vx_buffer_release(e->buf);
         *e = *m;
         simple_mtx_unlock(&vps->resident_lock);
         return true;
      }
   }
   if (vps->n_tex_mirror == vps->tex_mirror_cap) {
      unsigned cap = vps->tex_mirror_cap ? vps->tex_mirror_cap * 2 : 16;
      struct vp_tex_mirror *t = realloc(vps->tex_mirror, cap * sizeof *t);
      if (!t) {
         simple_mtx_unlock(&vps->resident_lock);
         return false;
      }
      vps->tex_mirror     = t;
      vps->tex_mirror_cap = cap;
   }
   vps->tex_mirror[vps->n_tex_mirror++] = *m;
   simple_mtx_unlock(&vps->resident_lock);
   return true;
}

/* ---- sparse resources ---------------------------------------------------- */

static struct vp_sparse_res *
vp_sparse_find_locked(struct vp_screen *vps, const struct pipe_resource *res)
{
   for (unsigned i = 0; i < vps->n_sparse; i++) {
      if (vps->sparse[i].res == res)
         return &vps->sparse[i];
   }
   return NULL;
}

/* Record a sparse resource llvmpipe just created: its reservation, and for a
 * texture a residency bitmap with no tile bound. */
static void
vp_sparse_add(struct vp_screen *vps, struct pipe_resource *pres)
{
   const uint8_t *host = NULL;
   uint32_t size = 0;
   if (!vp_resource_host_range(pres, &host, &size) || (uintptr_t)host % VP_RESIDENT_PAGE)
      return;
   uint32_t *bitmap = NULL;
   uint32_t bitmap_bytes = 0;
   if (llvmpipe_resource_is_texture(pres)) {
      const uint32_t words = DIV_ROUND_UP(size, 32u << GFX_SPARSE_TILE_LOG2);
      bitmap_bytes = align(words * (uint32_t)sizeof(uint32_t), VP_RESIDENT_PAGE);
      if (posix_memalign((void **)&bitmap, VP_RESIDENT_PAGE, bitmap_bytes))
         return;
      memset(bitmap, 0, bitmap_bytes);
   }
   /* Nothing is bound yet: every page of the device's reservation is unbound,
    * as every tile of llvmpipe's is. */
   vx_buffer_h vbuf = NULL;
   if (vps->sparse_vm &&
       vx_buffer_create(vps->dev, align(size, VP_RESIDENT_PAGE),
                        VX_MEM_READ_WRITE | VX_MEM_SPARSE, &vbuf) != VX_SUCCESS) {
      mesa_loge("vortexpipe: no device reservation for a %u-byte sparse resource", size);
      free(bitmap);
      return;
   }
   simple_mtx_lock(&vps->mem_lock);
   if (vps->n_sparse == vps->sparse_cap) {
      const unsigned cap = vps->sparse_cap ? vps->sparse_cap * 2 : 16;
      struct vp_sparse_res *t = realloc(vps->sparse, cap * sizeof *t);
      if (!t) {
         simple_mtx_unlock(&vps->mem_lock);
         free(bitmap);
         if (vbuf)
            vx_buffer_release(vbuf);
         return;
      }
      vps->sparse = t;
      vps->sparse_cap = cap;
   }
   vps->sparse[vps->n_sparse++] = (struct vp_sparse_res){
      .res = pres, .host = host, .size = size, .bitmap = bitmap, .bitmap_bytes = bitmap_bytes,
      .vbuf = vbuf,
   };
   simple_mtx_unlock(&vps->mem_lock);
}

/* Drop a sparse resource's record and the device copies of its bitmap; its
 * reservation's go with the resource's own range. */
static void
vp_sparse_forget(struct vp_screen *vps, const struct pipe_resource *pres)
{
   uint32_t *bitmap = NULL;
   uint32_t bitmap_bytes = 0;
   vx_buffer_h vbuf = NULL;
   simple_mtx_lock(&vps->mem_lock);
   struct vp_sparse_res *sp = vp_sparse_find_locked(vps, pres);
   if (sp) {
      bitmap = sp->bitmap;
      bitmap_bytes = sp->bitmap_bytes;
      vbuf = sp->vbuf;
      *sp = vps->sparse[--vps->n_sparse];
   }
   simple_mtx_unlock(&vps->mem_lock);
   if (vbuf)
      vx_buffer_release(vbuf);
   if (bitmap) {
      if (vps->dev)
         vp_resident_evict_range(vps, (const uint8_t *)bitmap, bitmap_bytes);
      free(bitmap);
   }
}

static struct pipe_resource *
vp_resource_create_unbacked(struct pipe_screen *screen, const struct pipe_resource *templ,
                            uint64_t *size_required)
{
   struct vp_screen *vps = vp_reg_get(screen);
   struct pipe_resource *pres = vps->lp_resource_create_unbacked(screen, templ, size_required);
   if (pres && (pres->flags & PIPE_RESOURCE_FLAG_SPARSE))
      vp_sparse_add(vps, pres);
   return pres;
}

/* Map pages [offset, offset + size) of a device reservation onto the
 * allocation behind `pmem` from fd_offset (mapped at mem_host), or back to
 * unbound. The allocation is imported, so its pages are the device's own. */
static bool
vp_sparse_vm_bind(struct pipe_screen *screen, vx_buffer_h vbuf, uint64_t offset, uint64_t size,
                  struct pipe_memory_allocation *pmem, const uint8_t *mem_host,
                  uint64_t fd_offset)
{
   vx_buffer_h mbuf = NULL;
   uint32_t moff = 0;
   if (pmem) {
      if (!mem_host ||
          !vp_screen_resident_addr(screen, mem_host + fd_offset, (uint32_t)size, &mbuf, &moff) ||
          !vp_screen_resident_shared(screen, mem_host + fd_offset, (uint32_t)size)) {
         mesa_loge("vortexpipe: sparse bind: the bound memory is not in the device's address space");
         return false;
      }
   }
   if (vx_buffer_bind(vbuf, offset, mbuf, moff, size) != VX_SUCCESS) {
      mesa_loge("vortexpipe: sparse bind of %" PRIu64 " bytes at %" PRIu64 " failed", size, offset);
      return false;
   }
   return true;
}

/* Every bind of a sparse resource passes through here. llvmpipe remaps the
 * tiles' host pages, which an imported reservation follows by construction;
 * the residency bitmap is brought in line, and the device copies that the
 * remap made stale -- a mirrored reservation's pages, the bitmap's own copy,
 * texture packs -- are marked. */
static bool
vp_resource_bind_backing(struct pipe_screen *screen, struct pipe_resource *pres,
                         struct pipe_memory_allocation *pmem, uint64_t fd_offset,
                         uint64_t size, uint64_t offset)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const bool ok = vps->lp_resource_bind_backing(screen, pres, pmem, fd_offset, size, offset);
   if (!ok || !(pres->flags & PIPE_RESOURCE_FLAG_SPARSE))
      return ok;
   const uint8_t *host = NULL;
   uint32_t span = 0;
   uint32_t *bitmap = NULL;
   uint32_t bitmap_bytes = 0;
   vx_buffer_h vbuf = NULL;
   const uint8_t *mem_host = NULL;
   simple_mtx_lock(&vps->mem_lock);
   const struct vp_sparse_res *sp = vp_sparse_find_locked(vps, pres);
   if (sp && offset < sp->size) {
      host = sp->host;
      span = sp->size;
      bitmap = sp->bitmap;
      bitmap_bytes = sp->bitmap_bytes;
      vbuf = sp->vbuf;
   }
   for (unsigned i = 0; vbuf && pmem && i < vps->n_mem; i++) {
      if (vps->mem[i].pmem == pmem)
         mem_host = vps->mem[i].host;
   }
   simple_mtx_unlock(&vps->mem_lock);
   if (!host)
      return ok;
   const uint64_t end = MIN2(offset + size, (uint64_t)span);
   if (vbuf && !vp_sparse_vm_bind(screen, vbuf, offset, align64(end, VP_RESIDENT_PAGE) - offset,
                                  pmem, mem_host, fd_offset))
      return false;
   if (bitmap) {
      const uint64_t first = offset >> GFX_SPARSE_TILE_LOG2;
      const uint64_t last = DIV_ROUND_UP(end, 1u << GFX_SPARSE_TILE_LOG2);
      for (uint64_t t = first; t < last; t++) {
         if (pmem)
            bitmap[t / 32] |= 1u << (t % 32);
         else
            bitmap[t / 32] &= ~(1u << (t % 32));
      }
   }
   if (vps->dev) {
      vp_resident_set_dirty(vps, host + offset, (uint32_t)(end - offset), true);
      if (bitmap)
         vp_resident_set_dirty(vps, (const uint8_t *)bitmap, bitmap_bytes, true);
   }
   return ok;
}

uint64_t
vp_screen_sparse_residency(struct pipe_screen *screen, struct pipe_resource *res,
                           uint32_t *shape)
{
   struct vp_screen *vps = vp_reg_get(screen);
   *shape = vp_sparse_tile_shape(res->format, res->target, res->nr_samples);
   if (*shape == VP_SPARSE_UNADDRESSABLE)
      return 0;
   const uint8_t *bitmap = NULL;
   uint32_t bytes = 0;
   simple_mtx_lock(&vps->mem_lock);
   const struct vp_sparse_res *sp = vp_sparse_find_locked(vps, res);
   if (sp) {
      bitmap = (const uint8_t *)sp->bitmap;
      bytes = sp->bitmap_bytes;
   }
   simple_mtx_unlock(&vps->mem_lock);
   if (!bitmap)
      return 0;
   vx_buffer_h buf = NULL;
   uint32_t off = 0;
   const uint64_t addr = vp_screen_resident_addr(screen, bitmap, bytes, &buf, &off);
   return addr && vp_screen_resident_sync(screen, bitmap, bytes) ? addr : 0;
}

bool
vp_desc_sparse_texture(const void *desc)
{
   const struct lp_descriptor *d = desc;
   const struct lp_texture_functions *f = d->functions;
   return d->image.base && f && f->state.tiled && f->state.res_target != PIPE_BUFFER;
}

/* llvmpipe's tiled layout (llvmpipe_get_texel_offset, lp_build_tiled_sample_offset)
 * in gfx_sparse_off's terms: the standard block shape of the resource's format,
 * for as many dimensions as the resource has. */
uint32_t
vp_sparse_tile_shape(enum pipe_format fmt, enum pipe_texture_target target, unsigned samples)
{
   unsigned dims = 1;
   switch (target) {
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_RECT:
   case PIPE_TEXTURE_2D_ARRAY:
      dims = 2;
      break;
   case PIPE_TEXTURE_3D:
      dims = 3;
      break;
   default:
      break;
   }
   /* A multisample image keeps a whole tiled image per sample, sample_stride
    * apart, in the block shape of its sample count. */
   samples = MAX2(samples, 1u);
   if (samples > 1 && dims != 2)
      return VP_SPARSE_UNADDRESSABLE;
   const uint32_t bpp = util_format_get_blocksize(fmt);
   /* A 1D tile -- llvmpipe tiles every target not listed above that way,
    * cube arrays included -- is 64Ki blocks long, longer than any level
    * (lavapipe's 1D limit is 16384), so a 32Ki-block tile addresses every texel
    * the same way. */
   if (dims == 1)
      return bpp && bpp <= 16 ? GFX_SPARSE_SHAPE(15, 0, 0, bpp) : VP_SPARSE_UNADDRESSABLE;
   const uint32_t tw = util_format_get_tilesize(fmt, dims, samples, 0);
   const uint32_t th = util_format_get_tilesize(fmt, dims, samples, 1);
   const uint32_t td = util_format_get_tilesize(fmt, dims, samples, 2);
   if (!bpp || bpp > 16 || !util_is_power_of_two_nonzero(tw) ||
       !util_is_power_of_two_nonzero(th) || !util_is_power_of_two_nonzero(td) ||
       util_logbase2(tw) > 15 || util_logbase2(th) > 15 || util_logbase2(td) > 15)
      return VP_SPARSE_UNADDRESSABLE;
   return GFX_SPARSE_SHAPE(util_logbase2(tw), util_logbase2(th), util_logbase2(td), bpp);
}

bool
vp_sparse_view_layers_addressable(enum pipe_texture_target res_target,
                                  enum pipe_texture_target view_target, uint32_t layers)
{
   return res_target != PIPE_TEXTURE_3D || view_target == PIPE_TEXTURE_3D || layers <= 1;
}

/* Linear addressing, x * bpp + y * row_stride + layer * img_stride, lands
 * where the tiles put a texel when the level is one tile wide and either has
 * one row, or its rows are exactly a tile wide and one tile spans its height
 * or a band of tile rows is a whole 64 KiB tile -- which a 3D tile, several
 * slices deep, never is. Layers and slices then advance by whole tiles. */
bool
vp_sparse_level_linear(uint32_t shape, uint32_t w_blocks, uint32_t h_blocks,
                       uint64_t row_stride)
{
   const uint32_t tw = 1u << GFX_SPARSE_LW(shape), th = 1u << GFX_SPARSE_LH(shape);
   const uint32_t bpp = GFX_SPARSE_BPP(shape);
   if (w_blocks > tw)
      return false;
   if (h_blocks <= 1)
      return true;
   if (row_stride != (uint64_t)tw * bpp)
      return false;
   return h_blocks <= th ||
          (GFX_SPARSE_LD(shape) == 0 && (uint64_t)tw * th * bpp == 1u << GFX_SPARSE_TILE_LOG2);
}

/* The tile shape of the texture behind a sparse view's descriptor. */
static uint32_t
vp_desc_sparse_shape(const struct lp_descriptor *d)
{
   const struct lp_static_texture_state *st =
      &((const struct lp_texture_functions *)d->functions)->state;
   if (!vp_sparse_view_layers_addressable(st->res_target, st->target, d->image.depth)) {
      mesa_logw("vortexpipe: a %u-layer 2D-array view of a sparse 3D image has no device path",
                (unsigned)d->image.depth);
      return VP_SPARSE_UNADDRESSABLE;
   }
   return vp_sparse_tile_shape(st->res_format, st->res_target, st->tiled_samples);
}

/* The record of the sparse texture whose reservation holds `base`: its bitmap
 * and the bytes from `base` to the reservation's end. False when none does. */
static bool
vp_sparse_of_base(struct vp_screen *vps, const uint8_t *base, const uint8_t **bitmap,
                  uint32_t *bitmap_bytes, uint32_t *end)
{
   bool found = false;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_sparse && !found; i++) {
      const struct vp_sparse_res *r = &vps->sparse[i];
      if (r->bitmap && base >= r->host && base < r->host + r->size) {
         *bitmap = (const uint8_t *)r->bitmap;
         *bitmap_bytes = r->bitmap_bytes;
         *end = (uint32_t)(r->host + r->size - base);
         found = true;
      }
   }
   simple_mtx_unlock(&vps->mem_lock);
   return found;
}

uint32_t
vp_screen_sparse_view_shape(struct pipe_screen *screen, const void *desc)
{
   const struct lp_descriptor *d = desc;
   const uint8_t *bitmap = NULL;
   uint32_t bitmap_bytes = 0, end = 0;
   if (!vp_sparse_of_base(vp_reg_get(screen), d->image.base, &bitmap, &bitmap_bytes, &end))
      return VP_SPARSE_UNADDRESSABLE;
   return vp_desc_sparse_shape(d);
}

bool
vp_screen_image_sparse(struct pipe_screen *screen, vx_queue_h q, void *desc, uint32_t *bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   gfx_sparse_t sp = { 0 };
   STATIC_ASSERT(offsetof(struct lp_jit_image, residency) % 8 == 0);
   STATIC_ASSERT(offsetof(struct lp_jit_image, base_offset) ==
                 offsetof(struct lp_jit_image, residency) + offsetof(gfx_sparse_t, view_base));
   STATIC_ASSERT(offsetof(struct lp_jit_image, residency) + sizeof(gfx_sparse_t) <=
                 offsetof(struct lp_descriptor, functions));
   uint8_t *const field = (uint8_t *)desc + offsetof(struct lp_descriptor, image) +
                          offsetof(struct lp_jit_image, residency);
   bool ok = true;
   if (vp_desc_sparse_texture(desc)) {
      const struct lp_descriptor *d = desc;
      const uint8_t *bitmap = NULL;
      uint32_t bitmap_bytes = 0, end = 0;
      /* The tiled offset is exact for every view, linear-looking ones too, and
       * a residency lookup needs it, so a sparse view is always tiled here. */
      sp.shape = vp_desc_sparse_shape(d);
      sp.view_base = d->image.base_offset;
      /* A sliced view of a 3D level starts at its first slice's first texel,
       * which lies that slice's depth into a tile: the level starts on a tile,
       * so the offset inside the tile holds the depth. */
      if (sp.shape != VP_SPARSE_UNADDRESSABLE && GFX_SPARSE_LD(sp.shape)) {
         const uint32_t in_tile = sp.view_base & ((1u << GFX_SPARSE_TILE_LOG2) - 1u);
         sp.shape = GFX_SPARSE_WITH_Z0(sp.shape, in_tile / GFX_SPARSE_BPP(sp.shape) >>
                                                 (GFX_SPARSE_LW(sp.shape) +
                                                  GFX_SPARSE_LH(sp.shape)));
      }
      ok = vp_sparse_of_base(vps, d->image.base, &bitmap, &bitmap_bytes, &end) &&
           sp.shape != VP_SPARSE_UNADDRESSABLE;
      if (ok) {
         vx_buffer_h buf = NULL;
         uint32_t off = 0;
         sp.bitmap = vp_screen_resident_addr(screen, bitmap, bitmap_bytes, &buf, &off);
         ok = sp.bitmap && vp_screen_resident_upload(screen, q, bitmap, bitmap_bytes);
         /* The view's tiles reach past where linear rows stop; the span runs
          * to the end of the reservation, which covers them. */
         *bytes = MAX2(*bytes, end);
      }
      if (!ok)
         sp = (gfx_sparse_t){ 0 };
   }
   memcpy(field, &sp, sizeof sp);
   return ok;
}

/* A destroyed resource's device copies must not serve the next resource the
 * allocator places at the same host address: its texture mirrors go, and so
 * does a resident entry of its own range. An entry of the whole allocation it
 * was bound into stays -- its other resources may be in flight -- with the
 * range marked changed. */
static void
vp_resource_destroy(struct pipe_screen *screen, struct pipe_resource *pres)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *base = NULL;
   uint32_t size = 0;
   if (vps->dev && vp_resource_host_range(pres, &base, &size)) {
      simple_mtx_lock(&vps->resident_lock);
      for (unsigned i = 0; i < vps->n_resident; ) {
         struct vp_resident *e = &vps->resident[i];
         if (e->host_base >= base && e->host_base + e->size <= base + size) {
            vx_buffer_release(e->buf);
            free(e->dirty);
            vps->resident[i] = vps->resident[--vps->n_resident];
         } else {
            vp_resident_mark(e, base, size, true);
            i++;
         }
      }
      for (unsigned i = 0; i < vps->n_tex_mirror; ) {
         struct vp_tex_mirror *m = &vps->tex_mirror[i];
         if (m->host_base < base + size && base < m->host_base + m->size) {
            vx_buffer_release(m->buf);
            vps->tex_mirror[i] = vps->tex_mirror[--vps->n_tex_mirror];
         } else {
            i++;
         }
      }
      simple_mtx_unlock(&vps->resident_lock);
   }
   if (pres->flags & PIPE_RESOURCE_FLAG_SPARSE)
      vp_sparse_forget(vps, pres);
   struct pipe_memory_allocation *pmem = NULL;
   if (vps->owned_mem) {
      simple_mtx_lock(&vps->resident_lock);
      struct hash_entry *owned = _mesa_hash_table_search(vps->owned_mem, pres);
      if (owned) {
         pmem = owned->data;
         _mesa_hash_table_remove(vps->owned_mem, owned);
      }
      simple_mtx_unlock(&vps->resident_lock);
   }
   vps->lp_resource_destroy(screen, pres);
   if (pmem)
      screen->free_memory(screen, pmem);
}

/* A resource created without application memory -- a multisample render
 * surface lavapipe makes for itself, a blit temporary -- would otherwise live
 * in llvmpipe's private heap, outside any allocation the device can import,
 * and stay a mirror. It is given an allocation of its own instead, made and
 * mapped through the same entry points as the application's memory. Display
 * targets and sparse resources keep llvmpipe's own storage. */
static struct pipe_resource *
vp_resource_create(struct pipe_screen *screen, const struct pipe_resource *templ)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const unsigned foreign = PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED;
   if (templ->flags & PIPE_RESOURCE_FLAG_SPARSE) {
      struct pipe_resource *pres = vps->lp_resource_create(screen, templ);
      if (pres)
         vp_sparse_add(vps, pres);
      return pres;
   }
   if (!p_atomic_read(&vps->import_host) || !vps->owned_mem || (templ->bind & foreign) ||
       !screen->resource_create_unbacked)
      return vps->lp_resource_create(screen, templ);

   uint64_t size = 0;
   struct pipe_resource *pres = screen->resource_create_unbacked(screen, templ, &size);
   if (!pres)
      return vps->lp_resource_create(screen, templ);
   struct pipe_memory_allocation *pmem = size ? screen->allocate_memory(screen, size) : NULL;
   if (!pmem || !screen->map_memory(screen, pmem) ||
       !screen->resource_bind_backing(screen, pres, pmem, 0, 0, 0)) {
      if (pmem)
         screen->free_memory(screen, pmem);
      vps->lp_resource_destroy(screen, pres);
      return vps->lp_resource_create(screen, templ);
   }
   simple_mtx_lock(&vps->resident_lock);
   _mesa_hash_table_insert(vps->owned_mem, pres, pmem);
   simple_mtx_unlock(&vps->resident_lock);
   return pres;
}

/* ---- device memory registry ---------------------------------------------- */

static void
vp_mem_add(struct vp_screen *vps, struct pipe_memory_allocation *pmem, uint64_t size)
{
   if (!pmem)
      return;
   simple_mtx_lock(&vps->mem_lock);
   if (vps->n_mem == vps->mem_cap) {
      unsigned cap = vps->mem_cap ? vps->mem_cap * 2 : 32;
      struct vp_mem_alloc *t = realloc(vps->mem, cap * sizeof *t);
      if (!t) {
         simple_mtx_unlock(&vps->mem_lock);
         return;
      }
      vps->mem = t;
      vps->mem_cap = cap;
   }
   /* llvmpipe backs an allocation with whole pages (llvmpipe_allocate_memory
    * rounds it up), and a range the device reads may run into that tail: a
    * uniform buffer's descriptor counts dwords, so a 2-byte block at the end
    * of its allocation is read as 4. Track the allocation at the extent that
    * is mapped, so such a range still resolves inside it. */
   uint64_t page = 0;
   if (os_get_page_size(&page) && page)
      size = align64(size, page);
   vps->mem[vps->n_mem++] = (struct vp_mem_alloc){ .pmem = pmem, .size = size };
   simple_mtx_unlock(&vps->mem_lock);
}

/* Forget an allocation's mapping (and, with `remove`, the allocation). Its
 * resident copy is evicted either way: the host range is about to be reused. */
static void
vp_mem_drop(struct vp_screen *vps, struct pipe_memory_allocation *pmem, bool remove)
{
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem; i++) {
      struct vp_mem_alloc *m = &vps->mem[i];
      if (m->pmem != pmem)
         continue;
      const uint8_t *host = m->host;
      const uint64_t size = m->size;
      m->host = NULL;
      if (remove)
         vps->mem[i] = vps->mem[--vps->n_mem];
      simple_mtx_unlock(&vps->mem_lock);
      if (host && vps->dev)
         vp_resident_evict_range(vps, host, (uint32_t)size);
      return;
   }
   simple_mtx_unlock(&vps->mem_lock);
}

static struct pipe_memory_allocation *
vp_allocate_memory(struct pipe_screen *screen, uint64_t size)
{
   struct vp_screen *vps = vp_reg_get(screen);
   struct pipe_memory_allocation *pmem = vps->lp_allocate_memory(screen, size);
   vp_mem_add(vps, pmem, size);
   return pmem;
}

static struct pipe_memory_allocation *
vp_allocate_memory_fd(struct pipe_screen *screen, uint64_t size, int *fd, bool dmabuf)
{
   struct vp_screen *vps = vp_reg_get(screen);
   struct pipe_memory_allocation *pmem =
      vps->lp_allocate_memory_fd(screen, size, fd, dmabuf);
   vp_mem_add(vps, pmem, size);
   return pmem;
}

static bool
vp_import_memory_fd(struct pipe_screen *screen, int fd,
                    struct pipe_memory_allocation **pmem, uint64_t *size, bool dmabuf)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps->lp_import_memory_fd(screen, fd, pmem, size, dmabuf))
      return false;
   vp_mem_add(vps, *pmem, *size);
   return true;
}

static void
vp_free_memory(struct pipe_screen *screen, struct pipe_memory_allocation *pmem)
{
   struct vp_screen *vps = vp_reg_get(screen);
   vp_mem_drop(vps, pmem, true);
   vps->lp_free_memory(screen, pmem);
}

static void
vp_free_memory_fd(struct pipe_screen *screen, struct pipe_memory_allocation *pmem)
{
   struct vp_screen *vps = vp_reg_get(screen);
   vp_mem_drop(vps, pmem, true);
   vps->lp_free_memory_fd(screen, pmem);
}

static void *
vp_map_memory(struct pipe_screen *screen, struct pipe_memory_allocation *pmem)
{
   struct vp_screen *vps = vp_reg_get(screen);
   void *host = vps->lp_map_memory(screen, pmem);
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem; i++) {
      if (vps->mem[i].pmem == pmem) {
         vps->mem[i].host = host;
         break;
      }
   }
   simple_mtx_unlock(&vps->mem_lock);
   return host;
}

static void
vp_unmap_memory(struct pipe_screen *screen, struct pipe_memory_allocation *pmem)
{
   struct vp_screen *vps = vp_reg_get(screen);
   vp_mem_drop(vps, pmem, false);
   vps->lp_unmap_memory(screen, pmem);
}

static int
vp_mem_range_cmp(const void *a, const void *b)
{
   const struct vp_mem_range *x = a, *y = b;
   return (x->host > y->host) - (x->host < y->host);
}

bool
vp_screen_host_mapped(struct pipe_screen *screen, const void *host)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool hit = false;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem && !hit; i++)
      hit = vps->mem[i].host && p >= vps->mem[i].host && p < vps->mem[i].host + vps->mem[i].size;
   simple_mtx_unlock(&vps->mem_lock);
   return hit;
}

uint64_t
vp_screen_host_extent(struct pipe_screen *screen, const void *host)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   uint64_t extent = 0;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem && !extent; i++) {
      const struct vp_mem_alloc *m = &vps->mem[i];
      if (m->host && p >= m->host && p < m->host + m->size)
         extent = m->host + m->size - p;
   }
   for (unsigned i = 0; i < vps->n_sparse && !extent; i++) {
      const struct vp_sparse_res *sp = &vps->sparse[i];
      if (p >= sp->host && p < sp->host + sp->size)
         extent = sp->host + sp->size - p;
   }
   simple_mtx_unlock(&vps->mem_lock);
   return extent;
}

/* lavapipe writes only the fields a descriptor's kind uses -- a storage texel
 * buffer from a device address leaves the strides unset -- and a descriptor
 * buffer is application memory, so the rest of a slot holds whatever was there.
 * The memory that holds the base bounds what the descriptor can reach; a base
 * no allocation or reservation holds is no image the device can address (a null
 * descriptor, or a mutable slot holding another type). */
uint32_t
vp_screen_image_bytes(struct pipe_screen *screen, const void *desc)
{
   const struct lp_descriptor *d = desc;
   const uint64_t extent = vp_screen_host_extent(screen, d->image.base);
   if (!extent)
      return 0;
   return (uint32_t)MIN2((uint64_t)vp_desc_image_bytes(desc), extent);
}

void
vp_desc_image_null(void *desc)
{
   struct lp_descriptor *d = desc;
   d->image.base = NULL;
   d->image.width = 0;
   d->image.height = 0;
   d->image.depth = 0;
}

bool
vp_screen_range_mapped(struct pipe_screen *screen, const void *host, uint64_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool hit = false;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_mem && !hit; i++) {
      const struct vp_mem_alloc *m = &vps->mem[i];
      hit = m->host && p >= m->host && p + bytes <= m->host + m->size;
   }
   simple_mtx_unlock(&vps->mem_lock);
   return hit;
}

bool
vp_screen_sparse_vm(struct pipe_screen *screen)
{
   const struct vp_screen *vps = vp_reg_get(screen);
   return vps->sparse_vm;
}

bool
vp_screen_range_sparse(struct pipe_screen *screen, const void *host, uint64_t bytes)
{
   struct vp_screen *vps = vp_reg_get(screen);
   const uint8_t *p = host;
   bool hit = false;
   simple_mtx_lock(&vps->mem_lock);
   for (unsigned i = 0; i < vps->n_sparse && !hit; i++) {
      const struct vp_sparse_res *sp = &vps->sparse[i];
      hit = p >= sp->host && p + bytes <= sp->host + sp->size;
   }
   simple_mtx_unlock(&vps->mem_lock);
   return hit;
}

int
vp_screen_mem_ranges(struct pipe_screen *screen, struct vp_mem_range *out, unsigned cap)
{
   struct vp_screen *vps = vp_reg_get(screen);
   simple_mtx_lock(&vps->mem_lock);
   unsigned n = 0;
   for (unsigned i = 0; i < vps->n_mem; i++) {
      const struct vp_mem_alloc *m = &vps->mem[i];
      if (!m->host || !m->size || m->size > UINT32_MAX)
         continue;
      if (out) {
         if (n == cap) {
            simple_mtx_unlock(&vps->mem_lock);
            return -1;
         }
         out[n] = (struct vp_mem_range){ .host = m->host, .size = (uint32_t)m->size };
      }
      n++;
   }
   /* A sparse buffer's device address is its reservation (lavapipe hands the
    * mapping out as the address), so a pointer into it translates too. */
   for (unsigned i = 0; i < vps->n_sparse; i++) {
      const struct vp_sparse_res *sp = &vps->sparse[i];
      if (sp->bitmap)
         continue;
      if (out) {
         if (n == cap) {
            simple_mtx_unlock(&vps->mem_lock);
            return -1;
         }
         out[n] = (struct vp_mem_range){ .host = sp->host, .size = sp->size };
      }
      n++;
   }
   simple_mtx_unlock(&vps->mem_lock);
   if (out)
      qsort(out, n, sizeof *out, vp_mem_range_cmp);
   return (int)n;
}

/* One Vortex device per process, shared by every screen (one per VkInstance):
 * each backend holds a single device model per process, so a second
 * vx_device_open would build a second simulator into the same platform.
 */
static simple_mtx_t vp_shared_dev_lock = SIMPLE_MTX_INITIALIZER;
static vx_device_h vp_shared_dev;
static unsigned vp_shared_dev_refs;

static bool
vp_device_get(vx_device_h *out)
{
   bool ok = true;
   simple_mtx_lock(&vp_shared_dev_lock);
   if (vp_shared_dev_refs == 0) {
      uint32_t ndev = 0;
      ok = vx_device_count(&ndev) == VX_SUCCESS && ndev > 0 &&
           vx_device_open(0, &vp_shared_dev) == VX_SUCCESS;
   }
   if (ok) {
      vp_shared_dev_refs++;
      *out = vp_shared_dev;
   }
   simple_mtx_unlock(&vp_shared_dev_lock);
   return ok;
}

static void
vp_device_put(vx_device_h dev)
{
   simple_mtx_lock(&vp_shared_dev_lock);
   assert(dev == vp_shared_dev && vp_shared_dev_refs > 0);
   if (--vp_shared_dev_refs == 0) {
      /* Dump GPU perf counters at device teardown, matching pocl_vortex's
       * pocl-vortex.c:373 pattern. Output is gated by $VORTEX_PROFILING
       * inside the runtime; a no-op when unset. */
      vx_device_dump_perf(dev, stdout);
      vp_raster_frontend_release(dev);
      vx_device_release(dev);
      vp_shared_dev = NULL;
   }
   simple_mtx_unlock(&vp_shared_dev_lock);
}

static void
vp_screen_destroy(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   void (*lp_destroy)(struct pipe_screen *) = vps->lp_screen_destroy;

   /* Hand resource_destroy back to llvmpipe before the state it needs goes
    * away: llvmpipe's own teardown below destroys whatever resources are still
    * alive, and each of those would otherwise re-enter vp_resource_destroy
    * after vps has been freed. */
   screen->resource_destroy = vps->lp_resource_destroy;
   screen->resource_create  = vps->lp_resource_create;
   if (vps->lp_resource_create_unbacked)
      screen->resource_create_unbacked = vps->lp_resource_create_unbacked;
   if (vps->lp_resource_bind_backing)
      screen->resource_bind_backing = vps->lp_resource_bind_backing;
   /* The device copies and imports go first: an import aliases host pages
    * that freeing the memory below unmaps. */
   for (unsigned i = 0; i < vps->n_resident; i++) {
      vx_buffer_release(vps->resident[i].buf);
      free(vps->resident[i].dirty);
   }
   free(vps->resident);
   for (unsigned i = 0; i < vps->n_tex_mirror; i++) {
      vx_buffer_release(vps->tex_mirror[i].buf);
   }
   free(vps->tex_mirror);
   /* llvmpipe never frees the storage of a resource bound to memory, so the
    * allocations behind the ones still alive can go before it tears them down. */
   if (vps->owned_mem) {
      hash_table_foreach(vps->owned_mem, e)
         vps->lp_free_memory(screen, e->data);
      _mesa_hash_table_destroy(vps->owned_mem, NULL);
   }
   screen->allocate_memory    = vps->lp_allocate_memory;
   screen->allocate_memory_fd = vps->lp_allocate_memory_fd;
   screen->import_memory_fd   = vps->lp_import_memory_fd;
   screen->free_memory        = vps->lp_free_memory;
   screen->free_memory_fd     = vps->lp_free_memory_fd;
   screen->map_memory         = vps->lp_map_memory;
   screen->unmap_memory       = vps->lp_unmap_memory;
   free(vps->mem);
   for (unsigned i = 0; i < vps->n_sparse; i++)
      free(vps->sparse[i].bitmap);
   free(vps->sparse);
   simple_mtx_destroy(&vps->resident_lock);
   if (vps->zero_cbuf)
      vx_buffer_release(vps->zero_cbuf);
   simple_mtx_destroy(&vps->zero_cbuf_lock);

   if (vps->dev)
      vp_device_put(vps->dev);
   if (vps->dev_nir) {
      hash_table_foreach(vps->dev_nir, e)
         ralloc_free((struct nir_shader *)e->data);
      _mesa_hash_table_destroy(vps->dev_nir, NULL);
      _mesa_hash_table_destroy(vps->rtu_refused_nir, NULL);
      simple_mtx_destroy(&vps->dev_nir_lock);
   }
   vp_reg_del(screen);
   FREE(vps);
   lp_destroy(screen);
}

/* Vortex-distinct device name so Vulkan apps (and the test harness)
 * can tell vortexpipe from plain llvmpipe via VkPhysicalDeviceProperties
 * .deviceName. When the Vortex device opened successfully, prefix
 * "vortexpipe" — otherwise fall through to llvmpipe's name so callers
 * see honest "I'm just CPU" without the marketing prefix. */
static const char *
vp_screen_get_name(struct pipe_screen *screen)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps || !vps->dev)
      return vps->lp_screen_get_name(screen);   /* no Vortex — be honest */
   /* Buffer is screen-resident so the returned pointer remains valid as
    * long as Vulkan holds the screen. */
   if (vps->name_str[0] == '\0') {
      const char *base = vps->lp_screen_get_name(screen);
      snprintf(vps->name_str, sizeof(vps->name_str),
               "vortexpipe (Vortex on %s)", base ? base : "llvmpipe");
   }
   return vps->name_str;
}

/* Does the shader's call graph hold a cycle? Depth-first from the entrypoint;
 * `state` is 1 while a function is on the walk, 2 once it is done. */
static bool
vp_nir_call_cycle_from(nir_function *f, struct hash_table *state)
{
   struct hash_entry *e = _mesa_hash_table_search(state, f);
   if (e)
      return (uintptr_t)e->data == 1;
   _mesa_hash_table_insert(state, f, (void *)(uintptr_t)1);
   bool cycle = false;
   if (f->impl) {
      nir_foreach_block(block, f->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call &&
                vp_nir_call_cycle_from(nir_instr_as_call(instr)->callee, state))
               cycle = true;
         }
      }
   }
   _mesa_hash_table_insert(state, f, (void *)(uintptr_t)2);
   return cycle;
}

static bool
vp_nir_call_cycle(struct nir_shader *nir)
{
   struct hash_table *state = _mesa_pointer_hash_table_create(NULL);
   bool cycle = false;
   nir_foreach_function(func, nir) {
      if (func->is_entrypoint && vp_nir_call_cycle_from(func, state))
         cycle = true;
   }
   _mesa_hash_table_destroy(state, NULL);
   return cycle;
}

/* llvmpipe's finalize, on the form llvmpipe runs. lavapipe keeps textureGrad
 * (txd) for a vortexpipe screen (lvp_shader_lower), but llvmpipe's
 * descriptor-indexed sample functions take no gradients (lp_bld_jit_sample
 * passes none): a txd would sample at the quad-derivative LOD. Lower it to
 * txl here, as lavapipe does for plain llvmpipe; the device copy, taken
 * before, keeps the txd. */
static char *
vp_lp_finalize(struct vp_screen *vps, struct pipe_screen *screen, struct nir_shader *nir)
{
   const nir_lower_tex_options txd = { .lower_txd = true };
   NIR_PASS(_, nir, nir_lower_tex, &txd);
   return vps->lp_finalize_nir(screen, nir);
}

/* NIR finalize hook. lavapipe leaves Vulkan ray queries intact in the stages
 * of driver_ray_query_stages (RTU present); lower them here for the device.
 * llvmpipe never runs this form of such a shader: it gets the shader state's
 * software fallback (vp_screen_finalize_fallback). */
static char *
vp_finalize_nir(struct pipe_screen *screen, struct nir_shader *nir)
{
   struct vp_screen *vps = vp_reg_get(screen);

   /* Vortex emits one flat kernel. The ray-tracing pipeline keeps each loop
    * function (a stage, or the part of one after a shader call) as a separate
    * nir_function called once from the entry shader's dispatch loop; inline
    * them into the entrypoint. The calls are direct and acyclic: recursion is
    * the dispatch loop, not a nested call. */
   if (exec_list_length(&nir->functions) > 1 && vp_nir_call_cycle(nir)) {
      /* Without the RTU (misa ext bit 11) lavapipe compiles a ray-tracing
       * pipeline itself, and a stage that traces again calls back into the
       * traversal: inlining that never ends (it recursed until the stack ran
       * out). Such a shader is llvmpipe's -- refused for the device, with no
       * device copy. */
      if (vps->rtu_refused_nir) {
         simple_mtx_lock(&vps->dev_nir_lock);
         _mesa_hash_table_insert(vps->rtu_refused_nir, nir,
                                 (void *)(uintptr_t)VP_CPU_RECURSION);
         simple_mtx_unlock(&vps->dev_nir_lock);
      }
      return vp_lp_finalize(vps, screen, nir);
   }
   if (exec_list_length(&nir->functions) > 1) {
      /* nir_inline_functions with driver_functions set only inlines functions
       * flagged should_inline (or small ones); the RT stage functions are
       * large, so force them. */
      nir_foreach_function(func, nir) {
         if (!func->is_entrypoint)
            func->should_inline = true;
      }
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_inline_functions);
      NIR_PASS(_, nir, nir_opt_copy_prop_vars);
      nir_remove_non_entrypoints(nir);
   }
   /* After inlining, so a ray query inside a ray-tracing stage function is in
    * the entrypoint the lowering walks, and a ray-tracing launch counts its own
    * trace under the queries its any-hit and intersection stages hold. A
    * shader that may hold more traces open at once than a warp can would wait
    * at a TRACE for a trace only it can close: the device cannot run it. */
   if (vps && vps->has_rtu) {
      /* Queries initialized together trace at their first proceed instead when
       * that holds fewer traces open. */
      bool lazy = false;
      if (vp_nir_rtu_traces_open(nir, false) > vps->hw_rtu_trace_depth) {
         lazy = true;
         if (vps->rtu_refused_nir &&
             vp_nir_rtu_traces_open(nir, true) > vps->hw_rtu_trace_depth) {
            simple_mtx_lock(&vps->dev_nir_lock);
            _mesa_hash_table_insert(vps->rtu_refused_nir, nir,
                                    (void *)(uintptr_t)VP_CPU_NESTED_TRACE);
            simple_mtx_unlock(&vps->dev_nir_lock);
         }
      }
      vp_nir_lower_ray_tracing_to_rtu(nir, lazy);
   }
   /* Promote indexable scratch to SSA/vars where possible (after inlining, so
    * callee scratch is covered). A compute shader is promoted when its state is
    * created (vp_create_compute_state), which knows whether it is a ray-tracing
    * launch: that one keeps its scratch, the pipeline's stack. */
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_lower_scratch_to_var);

   /* Subgroup lowering constant-folds gl_SubgroupSize and sizes ballot and
    * shuffle lowering, so the width is baked into the shader. llvmpipe
    * finalizes for the width it executes at; the device needs its warp width.
    * One shader object cannot carry both, and it has two consumers here --
    * llvmpipe runs every dispatch that falls back. Keep a device copy lowered
    * for the warp and let llvmpipe finalize the original for itself.
    *
    * The fragment stage needs this as much as the other two -- the driver
    * advertises subgroup operations in it -- but its copy is not finished here:
    * llvmpipe lowers FRAG_RESULT_COLOR when the state is created, after this
    * runs, so vp_create_fs_state applies that one pass to the clone before
    * using it. Taking the clone later instead would be too late for the
    * subgroup width, which is constant-folded in and cannot be re-lowered. */
   struct nir_shader *dev = NULL;
   if (vps->dev_nir && vps->hw_num_threads &&
       (nir->info.stage == MESA_SHADER_COMPUTE ||
        nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_GEOMETRY ||
        nir->info.stage == MESA_SHADER_TESS_CTRL ||
        nir->info.stage == MESA_SHADER_TESS_EVAL ||
        nir->info.stage == MESA_SHADER_TASK ||
        nir->info.stage == MESA_SHADER_MESH ||
        nir->info.stage == MESA_SHADER_FRAGMENT)) {
      dev = nir_shader_clone(NULL, nir);
      lp_build_opt_nir(dev, vps->hw_num_threads);
      /* llvmpipe builds quad ops and rotates in its own LLVM; the device path
       * takes them as the shuffles it already emits. */
      const nir_lower_subgroups_options sg = {
         .subgroup_size = vps->hw_num_threads,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_quad = true,
         .lower_quad_vote = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
      };
      NIR_PASS(_, dev, nir_lower_subgroups, &sg);
      /* lp_build_opt_nir only runs DCE when its late loop makes progress, so
       * a lowered cast (f2f16_rtz from nir_lower_fp16_casts) can be left
       * behind dead; the device translator walks every instruction and would
       * refuse the shader over an op nothing reads. */
      NIR_PASS(_, dev, nir_opt_dce);
      vp_nir_lower_fdiv_to_tfu(dev);
   }

   char *err = vp_lp_finalize(vps, screen, nir);

   if (dev) {
      simple_mtx_lock(&vps->dev_nir_lock);
      _mesa_hash_table_insert(vps->dev_nir, nir, dev);
      simple_mtx_unlock(&vps->dev_nir_lock);
   }
   return err;
}

struct nir_shader *
vp_screen_take_dev_nir(struct pipe_screen *screen, struct nir_shader *finalized)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps || !vps->dev_nir)
      return NULL;
   simple_mtx_lock(&vps->dev_nir_lock);
   struct hash_entry *e = _mesa_hash_table_search(vps->dev_nir, finalized);
   struct nir_shader *dev = e ? e->data : NULL;
   if (e)
      _mesa_hash_table_remove(vps->dev_nir, e);
   simple_mtx_unlock(&vps->dev_nir_lock);
   return dev;
}

void
vp_screen_finalize_fallback(struct pipe_screen *screen, struct nir_shader *nir)
{
   struct vp_screen *vps = vp_reg_get(screen);
   free(vp_lp_finalize(vps, screen, nir));
}

bool
vp_screen_take_rtu_refusal(struct pipe_screen *screen, struct nir_shader *finalized,
                           unsigned *why)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps || !vps->rtu_refused_nir)
      return false;
   simple_mtx_lock(&vps->dev_nir_lock);
   struct hash_entry *e = _mesa_hash_table_search(vps->rtu_refused_nir, finalized);
   if (e) {
      *why = (unsigned)(uintptr_t)e->data;
      _mesa_hash_table_remove(vps->rtu_refused_nir, e);
   }
   simple_mtx_unlock(&vps->dev_nir_lock);
   return e != NULL;
}

/* What the device can carry, per usage. A format outside a set would be
 * reinterpreted rather than converted -- wrong pixels with no error, or worse --
 * so it is reported unsupported and Vulkan skips it.
 *
 * The four sets differ, and answering one list for every bind flag is what let
 * a 16-bit colour attachment through while refusing a float texture that works.
 * They are kept apart deliberately. */

/* Textures the sampler path carries: every format the software sampler decodes
 * as stored (vp_vx_image_format), which it reads in place. The TEX unit reads
 * the 8-bit colour formats from an A8R8G8B8 copy the device packs.
 *
 * sRGB keeps its stored codes and the SW sampler converts them to linear in
 * float ahead of filtering, the precision Vulkan requires. */
static bool
vp_format_sampled(enum pipe_format format)
{
   switch (format) {
   /* 32-bit colour, which the TEX unit samples from an A8R8G8B8 pack */
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   /* packed and narrow colour, likewise */
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   /* sRGB, linearised by the SW sampler */
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   /* 4-bit channels, packed to A8R8G8B8 without loss */
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   /* integer and wider normalized formats, decoded field by field by the SW
    * sampler (vp_vx_tex_format) */
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   /* float, sampled as floats */
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R11G11B10_FLOAT:
   case PIPE_FORMAT_R9G9B9E5_FLOAT:
   /* more field layouts, decoded by the SW sampler */
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UINT:
   case PIPE_FORMAT_B8G8R8A8_SINT:
   case PIPE_FORMAT_B8G8R8A8_SNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_SNORM:
   case PIPE_FORMAT_B10G10R10A2_UINT:
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_R32G32B32_UINT:
   case PIPE_FORMAT_R32G32B32_SINT:
   case PIPE_FORMAT_R32G32B32_FLOAT:
   /* block-compressed, stored compressed and decoded per texel by the SW
    * sampler (VX_TEX_FORMAT_BC*) */
   case PIPE_FORMAT_DXT1_RGB:
   case PIPE_FORMAT_DXT1_RGBA:
   case PIPE_FORMAT_DXT3_RGBA:
   case PIPE_FORMAT_DXT5_RGBA:
   case PIPE_FORMAT_DXT1_SRGB:
   case PIPE_FORMAT_DXT1_SRGBA:
   case PIPE_FORMAT_DXT3_SRGBA:
   case PIPE_FORMAT_DXT5_SRGBA:
   case PIPE_FORMAT_RGTC1_UNORM:
   case PIPE_FORMAT_RGTC1_SNORM:
   case PIPE_FORMAT_RGTC2_UNORM:
   case PIPE_FORMAT_RGTC2_SNORM:
   case PIPE_FORMAT_BPTC_RGB_UFLOAT:
   case PIPE_FORMAT_BPTC_RGB_FLOAT:
   case PIPE_FORMAT_BPTC_RGBA_UNORM:
   case PIPE_FORMAT_BPTC_SRGBA:
   /* depth, the packed formats' depth aspect read in place, and stencil,
    * sampled as an 8-bit unsigned integer */
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_S8_UINT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return true;
   default:
      return false;
   }
}

/* Colour attachments: the formats the output merger can encode, at the texel
 * width the resident planes and the pass-end transfer carry them.
 *
 * The BGRA orders stay advertised even though the device fragment path cannot
 * produce them: vp_set_framebuffer_state routes a pass that uses one to
 * llvmpipe, which renders it correctly, so the support is real. Withdrawing
 * them here would remove a working capability rather than an untruthful
 * claim. */
static bool
vp_format_render_target(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   /* R8 and RG8 merge on the fixed-function merger at their own texel width;
    * an sRGB attachment does too when it does not blend, encoded by the
    * shader, and merges in software when it does. */
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   /* The rest: R5G6B5, A1R5G5B5 and the integer formats of at most 32 bits
    * merge on the fixed-function merger, the others in software from the
    * shader's raw output lanes (float and unorm blend in float). */
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R11G11B10_FLOAT:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   /* field-described formats the software merger encodes */
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_B8G8R8A8_SNORM:
   case PIPE_FORMAT_B8G8R8A8_UINT:
   case PIPE_FORMAT_B8G8R8A8_SINT:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_SNORM:
   case PIPE_FORMAT_B10G10R10A2_UINT:
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R32G32B32_FLOAT:
   case PIPE_FORMAT_R32G32B32_UINT:
   case PIPE_FORMAT_R32G32B32_SINT:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_A8_UNORM:
   case PIPE_FORMAT_X6R10_UNORM:
   case PIPE_FORMAT_X6R10X6G10_UNORM:
   case PIPE_FORMAT_X4R12_UNORM:
   case PIPE_FORMAT_X4R12X4G12_UNORM:
      return true;
   default:
      return false;
   }
}

/* Depth/stencil attachments the output merger tests and writes, each stored as
 * the API defines it (VX_DCR_OM_DEPTH_FORMAT); a format without one of the two
 * aspects has that aspect's test turned off for the pass. */
static bool
vp_format_depth_stencil(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_S8_UINT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return true;
   default:
      return false;
   }
}

/* Storage images: the layouts the fragment translator emits image_load and
 * image_store for. Anything else fails the translation loudly rather than
 * reading wrong texels, but advertising it would still be a promise the driver
 * cannot keep. */
static bool
vp_format_shader_image(enum pipe_format format)
{
   switch (format) {
   /* written without a format, through the view's own encode */
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_A8_UNORM:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R11G11B10_FLOAT:
   /* one 8- or 16-bit element per channel */
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
      return true;
   default:
      return false;
   }
}

/* Every requested bind must be one the device can honour for this format. */
static bool
vp_device_format_supported(enum pipe_format format, unsigned usage)
{
   if ((usage & PIPE_BIND_SAMPLER_VIEW) && !vp_format_sampled(format))
      return false;
   if ((usage & PIPE_BIND_RENDER_TARGET) && !vp_format_render_target(format))
      return false;
   if ((usage & PIPE_BIND_DEPTH_STENCIL) && !vp_format_depth_stencil(format))
      return false;
   if ((usage & PIPE_BIND_SHADER_IMAGE) && !vp_format_shader_image(format))
      return false;
   return true;   /* buffer / vertex / transfer use is format-agnostic here */
}

static bool
vp_screen_is_format_supported(struct pipe_screen *screen,
                              enum pipe_format format,
                              enum pipe_texture_target target,
                              unsigned sample_count,
                              unsigned storage_sample_count,
                              unsigned usage)
{
   struct vp_screen *vps = vp_reg_get(screen);
   if (!vps->lp_is_format_supported(screen, format, target, sample_count,
                                    storage_sample_count, usage))
      return false;
   /* Without a Vortex device this screen is plain llvmpipe; keep its answer. */
   if (!vps->dev)
      return true;
   /* The rasterizer places the standard 4x pattern and nothing else, so 4 is
    * the only sample count beyond 1 the device serves -- for every format it
    * can store, which the merger and the resolve handle per sample. */
   if ((sample_count > 1 && sample_count != 4) ||
       (storage_sample_count > 1 && storage_sample_count != 4))
      return false;
   return vp_device_format_supported(format, usage);
}

struct pipe_screen *
vortexpipe_create_screen(struct sw_winsys *winsys)
{
   struct pipe_screen *screen = llvmpipe_create_screen(winsys);
   if (!screen)
      return NULL;

   struct vp_screen *vps = CALLOC_STRUCT(vp_screen);
   if (!vps) {
      mesa_loge("vortexpipe: out of memory; running as plain llvmpipe");
      return screen;
   }

   /* A miss here is not fatal: the device simply falls back to the shader
    * llvmpipe finalized, which is what it used before this table existed. */
   vps->dev_nir = _mesa_pointer_hash_table_create(NULL);
   vps->rtu_refused_nir = _mesa_pointer_hash_table_create(NULL);
   simple_mtx_init(&vps->dev_nir_lock, mtx_plain);

   simple_mtx_init(&vps->resident_lock, mtx_plain);
   simple_mtx_init(&vps->zero_cbuf_lock, mtx_plain);

   /* The process's Vortex device, held for the screen's lifetime. */
   if (vp_device_get(&vps->dev)) {
      vp_dbg("vortexpipe: holding Vortex device 0");

      /* Cache the per-device caps the launch + draw paths need. Query
       * up-front so every vp_launch_grid / vp_raster_draw can refuse
       * fast (without re-querying) when the workload exceeds them. */
      uint64_t nt = 0, nw = 0, isa = 0;
      if (vx_device_query(vps->dev, VX_CAPS_NUM_THREADS, &nt) == VX_SUCCESS &&
          vx_device_query(vps->dev, VX_CAPS_NUM_WARPS,   &nw) == VX_SUCCESS &&
          vx_device_query(vps->dev, VX_CAPS_ISA_FLAGS,   &isa) == VX_SUCCESS) {
         bool force_cpi, mask_cpi;
         const uint64_t force = vp_caps_env("VORTEXPIPE_CAPS_FORCE", &force_cpi);
         const uint64_t mask  = vp_caps_env("VORTEXPIPE_CAPS_MASK", &mask_cpi);
         if (force || mask || force_cpi || mask_cpi) {
            mesa_logw("vortexpipe: debug caps override: ISA flags 0x%" PRIx64 " -> 0x%" PRIx64
                      "%s%s", isa, (isa | force) & ~mask,
                      force_cpi ? ", cp_indirect forced" : "",
                      mask_cpi ? ", cp_indirect masked" : "");
            isa = (isa | force) & ~mask;
         }
         vps->hw_num_threads    = (uint32_t)nt;
         vps->hw_num_warps      = (uint32_t)nw;
         vps->hw_max_block_size = (uint32_t)(nt * nw);
         vps->hw_isa_flags      = isa;
         /* Every kernel vortexpipe builds -- the shaders and the graphics front
          * end alike -- is compiled for rv32ima_zfinx / rv64ima_zdinx: the toolchain
          * emits AMOs and LR/SC for atomics, the front end's binning and its
          * descriptor allocator. A device configured without the A extension
          * cannot execute them: SimX stops at the first one, and the RTL
          * retires it as something else and renders wrong pixels without a
          * word (vortexgpgpu/vortex#440). So no device is offered at all. The
          * same holds for a device without the FPU (Zfinx): every shader
          * computes in float, and on RV64 for one without Zdinx (D), which
          * rv64ima_zdinx kernels use for every double. A vortex2.h without
          * the Zfinx bit is from a Vortex with f registers, which these
          * kernels never use: the build stops there. */
#ifndef VX_ISA_EXT_ZFINX
#error "vortexpipe needs a Zfinx Vortex: this vortex2.h has no VX_ISA_EXT_ZFINX"
#endif
         const bool has_zfinx = (isa & VX_ISA_EXT_ZFINX) != 0;
         const bool has_zdinx = !vp_xlen_is_64() || (isa & VX_ISA_EXT_ZDINX) != 0;
         if (!(isa & VX_ISA_STD_A) || !has_zfinx || !has_zdinx) {
            const char *ext = !has_zfinx ? "Zfinx" : !has_zdinx ? "Zdinx" : "A";
            const char *cfg = !has_zfinx ? "VX_CFG_EXT_F_ENABLE"
                            : !has_zdinx ? "VX_CFG_EXT_D_ENABLE" : "VX_CFG_EXT_A_ENABLE";
            mesa_loge("vortexpipe: the Vortex device has no RISC-V %s extension "
                      "(%s), which every vortexpipe kernel is "
                      "compiled to use (%s); refusing the device -- rebuild "
                      "the hardware with the %s extension enabled",
                      ext, cfg,
                      vp_xlen_is_64() ? "rv64ima_zdinx" : "rv32ima_zfinx", ext);
            vp_device_put(vps->dev);
            vps->dev = NULL;
            _mesa_hash_table_destroy(vps->dev_nir, NULL);
            _mesa_hash_table_destroy(vps->rtu_refused_nir, NULL);
            simple_mtx_destroy(&vps->dev_nir_lock);
            simple_mtx_destroy(&vps->resident_lock);
            simple_mtx_destroy(&vps->zero_cbuf_lock);
            FREE(vps);
            screen->destroy(screen);
            return NULL;
         }
         uint64_t lmem = 0;
         vps->hw_lmem_size = vx_device_query(vps->dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem) == VX_SUCCESS
                           ? lmem : 0u;
         uint64_t nc = 1;
         vps->hw_num_clusters = (vx_device_query(vps->dev, VX_CAPS_NUM_CLUSTERS, &nc) == VX_SUCCESS)
                              ? (uint32_t)nc : 1u;
         vps->has_tex    = (isa & VX_ISA_EXT_TEX)    != 0;
         vps->has_raster = (isa & VX_ISA_EXT_RASTER) != 0;
         vps->has_om     = (isa & VX_ISA_EXT_OM)     != 0;
         vps->has_rtu    = (isa & VX_ISA_EXT_RTU)    != 0;
#ifdef VX_ISA_EXT_OM_SRGB
         vps->has_om_srgb = vps->has_om && (isa & VX_ISA_EXT_OM_SRGB) != 0;
#else
         vps->has_om_srgb = false;
#endif
         /* VORTEXPIPE_IGNORE_TEX_FMT / _TEX_BPTC / _TEX_UNORM: negative controls
          * for the capability gates (CI) -- take the extension as present
          * whatever misa or the caps say, so a device without it renders wrong. */
#ifdef VX_ISA_EXT_TEX_FMT
         vps->has_tex_fmt = vps->has_tex &&
                            ((isa & VX_ISA_EXT_TEX_FMT) != 0 || getenv("VORTEXPIPE_IGNORE_TEX_FMT")) &&
                            !getenv("VORTEXPIPE_NO_TEX_FMT");
#else
         vps->has_tex_fmt = false;
#endif
#ifdef VX_ISA_EXT_TEX_BPTC
         vp_tex_fmt_set_bptc((isa & VX_ISA_EXT_TEX_BPTC) != 0 || getenv("VORTEXPIPE_IGNORE_TEX_BPTC"));
#endif
         {
            /* RGB10A2 / RGBA16 unorm on the unit: VX_CAPS_TEX_FEATURES, which
             * a device or runtime without the decoder reads as 0 or refuses. */
            uint64_t tex_features = 0;
            if (vx_device_query(vps->dev, VX_CAPS_TEX_FEATURES, &tex_features) != VX_SUCCESS)
               tex_features = 0;
            vp_tex_fmt_set_unorm((tex_features & VX_TEX_FEATURE_FMT_UNORM) != 0 ||
                                 getenv("VORTEXPIPE_IGNORE_TEX_UNORM"));
         }
#ifdef VX_ISA_EXT_TEX_DESC
         /* Descriptor-mode TEX uses the format extension's formats and layout;
          * its handle is an XLEN-bit device address (VX_CSR_TEX_DESC is XLEN
          * bits wide). */
         vps->has_tex_desc = vps->has_tex_fmt && (isa & VX_ISA_EXT_TEX_DESC) != 0 &&
                             !getenv("VORTEXPIPE_NO_TEX_DESC");
#else
         vps->has_tex_desc = false;
#endif
#ifdef VX_ISA_EXT_TEX_DESC_CMP
         /* Descriptor-mode depth compare: vx_tex_cmp may name the warp's
          * descriptor, whose filter word carries the compare function.
          * VORTEXPIPE_TEX_T4=0 keeps such shadow samples off it (A/B runs). */
         {
            const char *t4 = getenv("VORTEXPIPE_TEX_T4");
            vps->has_tex_desc_cmp = vps->has_tex_desc &&
                                    (isa & VX_ISA_EXT_TEX_DESC_CMP) != 0 &&
                                    !(t4 && t4[0] == '0');
         }
#else
         vps->has_tex_desc_cmp = false;
#endif
         uint64_t depth = 1;
         vps->hw_rtu_trace_depth =
            (vx_device_query(vps->dev, VX_CAPS_RTU_TRACE_DEPTH, &depth) == VX_SUCCESS && depth)
            ? (uint32_t)depth : 1u;
         /* The geometry front end (VX_ISA_EXT_GEOM) lives inside the rasterizer:
          * without RASTER it is absent whatever the bit says. Each stage is a
          * build option, so the path is chosen from the caps and logged once.
          * VORTEXPIPE_NO_GEOM keeps the SIMT setup on a GEOM device;
          * VORTEXPIPE_DBG_IGNORE_GEOM_CAP is a known-bad control that takes the
          * hardware path from RASTER alone (it must fail on a build without
          * the unit). */
#ifdef VX_ISA_EXT_GEOM
         const bool geom_bit = (isa & VX_ISA_EXT_GEOM) != 0;
#else
         const bool geom_bit = false;
#endif
         const bool geom_ctl = getenv("VORTEXPIPE_DBG_IGNORE_GEOM_CAP") != NULL;
         vps->has_geom = vps->has_raster && (geom_bit || geom_ctl) &&
                         !getenv("VORTEXPIPE_NO_GEOM");
         fprintf(stderr, "vortexpipe: front end: %s (raster=%d geom_bit=%d%s%s)\n",
                 vps->has_geom ? "geometry unit" : "SIMT setup",
                 vps->has_raster, geom_bit,
                 getenv("VORTEXPIPE_NO_GEOM") ? " VORTEXPIPE_NO_GEOM" : "",
                 geom_ctl ? " VORTEXPIPE_DBG_IGNORE_GEOM_CAP" : "");
         const bool zacas = (isa & VX_ISA_EXT_ZACAS) != 0;
         vps->has_zacas = zacas;
         uint64_t cpi = 0;
         vps->cp_indirect = ((vx_device_query(vps->dev, VX_CAPS_CP_INDIRECT, &cpi) == VX_SUCCESS
                              && cpi != 0) || force_cpi) && !mask_cpi;
         /* The TFU meets Vulkan's precision for exp2 (0.964 ULP of 3 + 2|x|),
          * log2 (1.093 ULP of 3, absolute 2^-23.25 of 2^-21 in [0.5, 2]) and
          * sin/cos as sinpi/cospi of x / pi (absolute 2^-20.9 of 2^-11 in
          * [-pi, pi]), so a device with one takes them there in place of
          * inline software routines. Its rcp (0.834 ULP) meets OpFDiv (2.5 ULP:
          * x * rcp(y) is within 2.168 ULP for |y| in [2^-126, 2^126]) and its
          * rsqrt (1.257 ULP) inversesqrt (2 ULP), but these replace the
          * divider and the square-root unit, so each runs on the TFU only where
          * the device says the TFU keeps up with that unit (VX_ISA_TFU_RCP_FAST,
          * VX_ISA_TFU_RSQRT_FAST). sqrt stays on the FPU: on the TFU it takes
          * two operations, rcp(rsqrt(x)), against a bit that promises one. The
          * TFU reads a subnormal input as zero, which Vulkan's default flush
          * allows. VORTEXPIPE_CAPS_MASK=tfu keeps all of them off the TFU. */
         vp_compile_set_tfu(isa & VX_ISA_EXT_TFU, isa & VP_ISA_TFU_RCP_FAST,
                            isa & VP_ISA_TFU_RSQRT_FAST);
         vp_compile_set_zacas(zacas);
         /* Shaders are compiled for the device's x registers per thread; a
          * runtime that predates VX_CAPS_NUM_RV_REGS has 32. */
         uint64_t rv_regs = 32;
#ifdef VX_CAPS_NUM_RV_REGS
         if (vx_device_query(vps->dev, VX_CAPS_NUM_RV_REGS, &rv_regs) != VX_SUCCESS)
            rv_regs = 32;
#endif
         vp_compile_set_rv_regs((unsigned)rv_regs);
         /* The register file the dispatcher fits a CTA's warps in; a runtime
          * that predates the queries, or a device that does not report it,
          * leaves every kernel at rv_regs. */
         uint64_t rf_rows = 0, rf_parts = 0, rf_align = 0;
#ifdef VX_CAPS_REG_FILE_ALIGN
         if (vx_device_query(vps->dev, VX_CAPS_REG_FILE_ROWS, &rf_rows) != VX_SUCCESS ||
             vx_device_query(vps->dev, VX_CAPS_REG_FILE_PARTS, &rf_parts) != VX_SUCCESS ||
             vx_device_query(vps->dev, VX_CAPS_REG_FILE_ALIGN, &rf_align) != VX_SUCCESS)
            rf_rows = rf_parts = rf_align = 0;
#endif
         vp_compile_set_reg_file((unsigned)nt, (unsigned)nw, (unsigned)rf_rows,
                                 (unsigned)rf_parts, (unsigned)rf_align);
         uint64_t line = 0;
         if (vx_device_query(vps->dev, VX_CAPS_CACHE_LINE_SIZE, &line) != VX_SUCCESS)
            line = 0;
         vp_compile_set_lmem(vps->hw_lmem_size, (unsigned)line);
#ifdef VX_ISA_EXT_ZFHMIN
         vp_compile_set_zfhmin((isa & VX_ISA_EXT_ZFHMIN) != 0);
#endif
         vp_compile_set_tex_fmt(vps->has_tex_fmt);
         vp_compile_set_tex_desc(vps->has_tex_desc);
         vp_compile_set_tex_desc_cmp(vps->has_tex_desc_cmp);
         /* 64-bit integer atomics: the .D atomics, native on a 64-bit device and
          * register-pair atomics (AMO64) on a 32-bit one; compare-and-swap is
          * amocas.d either way. */
         vps->has_int64_atomics = (isa & VX_ISA_STD_A) && zacas &&
                                  (vp_xlen_is_64() || (isa & VX_ISA_EXT_AMO64));
         vp_compile_set_int64_atomics(vps->has_int64_atomics);
         if (!zacas)
            mesa_logw("vortexpipe: the device has no Zacas; a compare-and-swap run by "
                      "more than one lane is unreliable");
         vp_dbg("vortexpipe: caps: threads=%u, warps=%u, max_block=%u, "
                "tex=%d, tex_fmt=%d, tex_desc=%d, raster=%d, om=%d, om_srgb=%d, rtu=%d, zacas=%d, int64_atomics=%d, "
                "tfu=%d (div=%d rsqrt=%d)",
                vps->hw_num_threads, vps->hw_num_warps, vps->hw_max_block_size,
                vps->has_tex, vps->has_tex_fmt, vps->has_tex_desc, vps->has_raster, vps->has_om, vps->has_om_srgb,
                vps->has_rtu, zacas,
                vps->has_int64_atomics, vp_compile_tfu(), vp_compile_tfu_div(),
                vp_compile_tfu_rsq());
         /* Name the path each absent unit's work takes, once per device, so a
          * run on a reduced build says which route it chose. A full build
          * prints nothing. */
         const bool full = vps->has_tex && vps->has_raster && vps->has_om &&
                           vps->has_om_srgb && vps->has_rtu && zacas &&
                           vps->has_int64_atomics && vps->cp_indirect;
         if (!full)
            mesa_logi("vortexpipe: reduced device: tex=%s raster=%s om=%s om_srgb=%s "
                      "rtu=%s cas=%s atomic64=%s indirect=%s",
                      vps->has_tex ? "hw" : "sw-sampler",
                      vps->has_raster ? "hw" : "sw-raster",
                      vps->has_om ? (vps->has_raster ? "hw" : "sw-om (no rasterizer)")
                                  : "sw-om",
                      vps->has_om_srgb ? "hw" : "sw-om",
                      vps->has_rtu ? "hw" : "sw-walk",
                      zacas ? "amocas" : "lr/sc",
                      vps->has_int64_atomics ? "amo" : "not offered",
                      vps->cp_indirect ? "device" : "host");
      } else {
         mesa_logw("vortexpipe: failed to query device caps; treating as bare");
         /* Leave caps fields zero — every cap-gated path then refuses. */
      }
   } else {
      mesa_logw("vortexpipe: no Vortex device; compute falls back to llvmpipe");
      vps->dev = NULL;
   }

   /* Patch the entry points vortexpipe intercepts; record originals. */
   vps->lp_context_create      = screen->context_create;
   vps->lp_screen_destroy      = screen->destroy;
   vps->lp_screen_get_name     = screen->get_name;
   vps->lp_finalize_nir        = screen->finalize_nir;
   vps->lp_is_format_supported = screen->is_format_supported;
   vps->lp_resource_destroy    = screen->resource_destroy;
   vps->lp_resource_create     = screen->resource_create;
   vps->lp_allocate_memory     = screen->allocate_memory;
   vps->lp_allocate_memory_fd  = screen->allocate_memory_fd;
   vps->lp_import_memory_fd    = screen->import_memory_fd;
   vps->lp_free_memory         = screen->free_memory;
   vps->lp_free_memory_fd      = screen->free_memory_fd;
   vps->lp_map_memory          = screen->map_memory;
   vps->lp_unmap_memory        = screen->unmap_memory;
   vps->lp_resource_create_unbacked = screen->resource_create_unbacked;
   vps->lp_resource_bind_backing    = screen->resource_bind_backing;
   simple_mtx_init(&vps->mem_lock, mtx_plain);
   vp_reg_put(screen, vps);

   screen->context_create      = vp_context_create;
   screen->destroy             = vp_screen_destroy;
   screen->get_name            = vp_screen_get_name;
   screen->finalize_nir        = vp_finalize_nir;
   screen->is_format_supported = vp_screen_is_format_supported;
   screen->resource_destroy    = vp_resource_destroy;
   screen->resource_create     = vp_resource_create;
   /* Imported allocations: see vp_screen_resident_addr. Owned memory needs
    * the allocation hooks and the backing entry points llvmpipe provides. */
   vps->import_host = vps->dev && !getenv("VORTEXPIPE_NO_IMPORT");
   if (vps->import_host && vps->lp_allocate_memory && vps->lp_map_memory &&
       vps->lp_free_memory && screen->resource_bind_backing)
      vps->owned_mem = _mesa_pointer_hash_table_create(NULL);
   if (vps->lp_allocate_memory)    screen->allocate_memory    = vp_allocate_memory;
   if (vps->lp_allocate_memory_fd) screen->allocate_memory_fd = vp_allocate_memory_fd;
   if (vps->lp_import_memory_fd)   screen->import_memory_fd   = vp_import_memory_fd;
   if (vps->lp_free_memory)        screen->free_memory        = vp_free_memory;
   if (vps->lp_free_memory_fd)     screen->free_memory_fd     = vp_free_memory_fd;
   if (vps->lp_map_memory)         screen->map_memory         = vp_map_memory;
   if (vps->lp_unmap_memory)       screen->unmap_memory       = vp_unmap_memory;
   if (vps->lp_resource_create_unbacked)
      screen->resource_create_unbacked = vp_resource_create_unbacked;
   if (vps->lp_resource_bind_backing)
      screen->resource_bind_backing = vp_resource_bind_backing;

   /* Clamp llvmpipe's compute caps to the Vortex hardware cap so well-
    * behaved Vulkan apps that read maxComputeWorkGroupSize /
    * maxComputeWorkGroupInvocations pick a workgroup size that fits one
    * Vortex CTA. Without this clamp, the inherited llvmpipe value (1024)
    * lets apps declare local_size_x=64 and beyond, which the launch_grid
    * cap check then refuses — fine, but Vulkan-clean apps should never
    * see the refusal in the first place. */
   if (vps->dev && vps->hw_max_block_size != 0) {
      struct pipe_compute_caps *caps =
         (struct pipe_compute_caps *)&screen->compute_caps;
      const uint32_t hw_max = vps->hw_max_block_size;
      if (caps->max_block_size[0] > hw_max) caps->max_block_size[0] = hw_max;
      if (caps->max_block_size[1] > hw_max) caps->max_block_size[1] = hw_max;
      if (caps->max_block_size[2] > hw_max) caps->max_block_size[2] = hw_max;
      if (caps->max_threads_per_block > hw_max)
         caps->max_threads_per_block = hw_max;

      /* A subgroup is a Vortex warp. The inherited llvmpipe number is its own SIMD
       * width (lp_native_vector_width / 32) and has never described this hardware;
       * a shader that asks for the subgroup size, or whose quad ops are lowered
       * against it, would be reasoning about the wrong machine.
       *
       * subgroup_sizes is a BITMASK of supported sizes (bit b => size 1<<b). A warp
       * width is a power of two, so assigning it sets exactly the one bit that says
       * "the only subgroup size is NT". */
      caps->subgroup_sizes = vps->hw_num_threads;
      caps->max_subgroups  = vps->hw_num_warps;

      /* A workgroup's shared memory is the core's local memory, so
       * maxComputeSharedMemorySize cannot promise more than the core has. */
      const uint64_t lmem = vps->hw_lmem_size;
      if (lmem && caps->max_local_size > lmem)
         caps->max_local_size = (unsigned)lmem;

      /* A mesh workgroup's memory is the core's local memory too, less what
       * the mesh stage kernel takes past the shader's for the largest
       * workgroup lavapipe advertises; at most the 28 KiB the spec requires. */
      const uint64_t mesh_scratch = GFX_MESH_LMEM_BYTES(MIN2(1024u, caps->max_threads_per_block));
      ((struct pipe_caps *)&screen->caps)->max_mesh_shared_memory_size =
         lmem > mesh_scratch ? (unsigned)MIN2(lmem - mesh_scratch, (uint64_t)28672) : 0u;
   }

   /* maxViewports: the slots the device front end selects from per primitive
    * by gl_ViewportIndex (setup_vp_slot_t[SETUP_MAX_VIEWPORTS]). */
   ((struct pipe_caps *)&screen->caps)->max_viewports =
      MIN2(screen->caps.max_viewports, SETUP_MAX_VIEWPORTS);

   /* Sparse resources reach the device through the import of their
    * reservations, so the device offers them only when it can import host
    * memory: without it every operation moves a copy of the whole virtual
    * range, and resources aliased on one memory are separate copies. Probed
    * once with a page of its own. */
   if (vps->dev) {
      void *page = NULL;
      if (!posix_memalign(&page, VP_RESIDENT_PAGE, VP_RESIDENT_PAGE)) {
         vx_buffer_h probe = (vx_buffer_h)page;
         if (vx_buffer_create(vps->dev, VP_RESIDENT_PAGE, VX_MEM_READ_WRITE | VX_MEM_IMPORT_HOST,
                              &probe) == VX_SUCCESS) {
            ((struct pipe_caps *)&screen->caps)->device_sparse_binding = true;
            vx_buffer_release(probe);
         }
         free(page);
      }
   }
   /* A device with an MMU keeps its own reservation of every sparse resource
    * and maps the bound tiles onto the imported allocations behind them, so
    * unbound tiles read 0 and drop writes in hardware. */
   if (vps->dev && vps->import_host && screen->caps.device_sparse_binding) {
      vx_buffer_h probe = NULL;
      if (vx_buffer_create(vps->dev, VP_RESIDENT_PAGE, VX_MEM_READ_WRITE | VX_MEM_SPARSE,
                           &probe) == VX_SUCCESS) {
         vps->sparse_vm = true;
         vx_buffer_release(probe);
      }
   }
   /* An indirect trace sizes its grid from the record where the launch runs
    * (vp_launch_grid), on the command processor when the device has one. */
   ((struct pipe_caps *)&screen->caps)->launch_grid_indirect_invocations = true;

   if (vps->has_rtu)
      screen->acceleration_structure_driver_size = vp_accel_struct_driver_size;

   /* Tell the lavapipe frontend to leave Vulkan ray queries intact for
    * vortexpipe to lower (vp_nir_lower_ray_tracing_to_rtu) in the stages the
    * device runs -- compute, vertex, tessellation, geometry, task, mesh, fragment
    * and the ray-tracing stages of the pipelines it traces -- and to hand it a
    * software-walked copy of each such shader for the llvmpipe fallback. A stage the device
    * runs cannot keep lavapipe's walk: the draw hands it the acceleration
    * structure in the RTU's layout, not the one the walk reads. The other
    * stages run on llvmpipe only and keep the walk. */
   if (vps->has_rtu)
      ((struct pipe_caps *)&screen->caps)->driver_ray_query_stages =
         BITFIELD_BIT(MESA_SHADER_COMPUTE) | BITFIELD_BIT(MESA_SHADER_VERTEX) |
         BITFIELD_BIT(MESA_SHADER_TESS_CTRL) | BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |
         BITFIELD_BIT(MESA_SHADER_GEOMETRY) | BITFIELD_BIT(MESA_SHADER_TASK) |
         BITFIELD_BIT(MESA_SHADER_MESH) | BITFIELD_BIT(MESA_SHADER_FRAGMENT) |
         BITFIELD_BIT(MESA_SHADER_RAYGEN) |
         BITFIELD_BIT(MESA_SHADER_ANY_HIT) | BITFIELD_BIT(MESA_SHADER_CLOSEST_HIT) |
         BITFIELD_BIT(MESA_SHADER_MISS) | BITFIELD_BIT(MESA_SHADER_INTERSECTION) |
         BITFIELD_BIT(MESA_SHADER_CALLABLE);

   /* Vertex and fragment invocations run on the device's cores, whose L1s
    * other cores do not keep coherent: their memory barriers must reach the
    * device fence. */
   ((struct pipe_caps *)&screen->caps)->graphics_memory_barriers = vps->dev != NULL;
   /* A byte-count draw reads its counter where the draw runs
    * (vp_draw_byte_count), on the host when the device cannot. */
   ((struct pipe_caps *)&screen->caps)->draw_indirect_byte_count = true;

   /* A float atomic add, and a float min/max that meets a NaN in memory, are
    * compare-and-swap retry loops. Without Zacas the toolchain expands each
    * compare-and-swap into an LR/SC loop after the divergence passes, which the
    * contending lanes of one warp cannot all get through, so neither is offered.
    * Exchange, load and store need no compare-and-swap and stay. */
   if (vps->dev && !vps->has_zacas) {
      struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
      caps->image_atomic_float_add = false;
      caps->atomic_float_minmax = false;
   }

   /* 64-bit integer atomics on buffers and shared memory run on the device
    * only when it has every 64-bit atomic as one AMO (has_int64_atomics). */
   if (vps->dev)
      ((struct pipe_caps *)&screen->caps)->shader_atomic_int64 = vps->has_int64_atomics;

   vp_dbg("vortexpipe: screen ready (llvmpipe base, Vortex hooks armed)");
   return screen;
}
