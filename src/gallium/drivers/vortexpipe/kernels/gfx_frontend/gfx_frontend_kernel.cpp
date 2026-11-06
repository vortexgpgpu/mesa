// gfx_v2 on-device setup -> binning front end — vortexpipe device kernel.
//
// Single translation unit that materialises the front-end kernel entries
// (setup_k stages 0-2, binning_k stages 3-8) for vortexpipe to launch in place
// of the host graphics::Binning(), plus the input assembly of a draw with
// primitive restart, the pass-end multisample resolve, the image blits, the
// masked texel fill, the texel copy, the TEX unit's texture pack, the
// device-wide scan, the tessellator's stitch kernel, the mesh stage's list
// compaction and the acceleration-structure encode. The logic lives in
// gfx_frontend_k.h, gfx_ia_k.h, gfx_resolve_k.h, gfx_blit_k.h, gfx_clear_k.h,
// gfx_copy_k.h, gfx_tex_pack_k.h, gfx_scan_k.h, gfx_tess_k.h, gfx_mesh_post_k.h
// and gfx_as_k.h; this file is the compile unit the Vortex kernel toolchain
// turns into a .vxbin (see Makefile).
// Device-only (pulls vx_spawn2.h via those headers).
//
// The resolve and the blit ride in this module rather than ones of their own because
// vortexpipe already keeps this one resident across the pass, and a second
// module would have to be linked at a third base address to co-reside with it
// and the per-draw fragment shader.

#include "gfx_frontend_k.h"
#include "gfx_ia_k.h"
#include "gfx_resolve_k.h"
#include "gfx_blit_k.h"
#include "gfx_clear_k.h"
#include "gfx_copy_k.h"
#include "gfx_tex_pack_k.h"
#include "gfx_scan_k.h"
#include "gfx_tess_k.h"
#include "gfx_mesh_post_k.h"
#include "gfx_as_k.h"

// The block copies and fills of the image. Its kernels move whole records --
// a primitive, a vertex, a sampler state -- word-aligned and a word multiple
// long, as struct assignments and zero-initialisations the compiler hands to
// memcpy and memset. libc's take an unaligned-head and -tail path on every
// call, which on a single warp costs more than the record itself; these keep
// to a word loop when the operands allow and fall back to bytes otherwise.
// (The loop idioms that would turn these back into calls are disabled for the
// whole image by -disable-loop-idiom-all.)
extern "C" __attribute__((used)) void* memcpy(void* __restrict dst, const void* __restrict src,
                                              size_t n) {
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 3u) == 0) {
    auto* dw = reinterpret_cast<uint32_t*>(d);
    const auto* sw = reinterpret_cast<const uint32_t*>(s);
    for (; n >= 16; n -= 16, dw += 4, sw += 4) {
      const uint32_t w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
      dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
    }
    for (; n >= 4; n -= 4) {
      *dw++ = *sw++;
    }
    d = reinterpret_cast<uint8_t*>(dw);
    s = reinterpret_cast<const uint8_t*>(sw);
  }
  for (; n; --n) {
    *d++ = *s++;
  }
  return dst;
}

extern "C" __attribute__((used)) void* memset(void* dst, int c, size_t n) {
  auto* d = static_cast<uint8_t*>(dst);
  if ((reinterpret_cast<uintptr_t>(d) & 3u) == 0) {
    const uint32_t v = 0x01010101u * static_cast<uint8_t>(c);
    auto* dw = reinterpret_cast<uint32_t*>(d);
    for (; n >= 32; n -= 32, dw += 8) {
      dw[0] = v; dw[1] = v; dw[2] = v; dw[3] = v;
      dw[4] = v; dw[5] = v; dw[6] = v; dw[7] = v;
    }
    for (; n >= 4; n -= 4) {
      *dw++ = v;
    }
    d = reinterpret_cast<uint8_t*>(dw);
  }
  for (; n; --n) {
    *d++ = static_cast<uint8_t>(c);
  }
  return dst;
}
