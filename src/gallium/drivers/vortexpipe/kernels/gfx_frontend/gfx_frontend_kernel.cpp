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
