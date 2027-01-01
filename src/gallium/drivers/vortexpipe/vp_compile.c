/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vp_compile -- Phase 2 #4b: LLVM IR -> Vortex .vxbin.
 *
 * Drives the existing Vortex device toolchain on the kernel module
 * vp_nir_to_llvm emits: llvm-vortex's clang compiles + links the IR
 * (riscv32 or riscv64, +xvortex) against the KMU device kernel
 * library (libvortex2.a) and the baremetal libc/compiler-rt, then
 * vxbin.py packages the ELF into a .vxbin. First cut: fork/exec the
 * tools via system(); moving in-process is a later optimization
 * (§3 n.4).
 *
 * Paths come from VORTEX_HOME (the Vortex tree) and TOOLDIR (the
 * $HOME/tools install root) -- the meson-baked defaults below,
 * overridable by the VORTEX_HOME / VORTEX_TOOLDIR env vars. The
 * Vortex out-of-tree build dir (where libvortex2.a is built) is
 * VORTEX_HOME/build by convention; VORTEX_BUILD overrides it for
 * trees configured under a differently named build dir (e.g. the
 * CI build32/build64).
 *
 * The target XLEN is picked from the MESA_VORTEX_XLEN env var
 * (default "32"; "64" selects riscv64). Mesa-namespaced so it does
 * not collide with anything the linked Vortex runtime reads; mirrors
 * pocl_vortex/POCL_VORTEX_XLEN in shape (one ICD, env-var dispatch).
 */

#define _GNU_SOURCE
#include "vp_compile.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <elf.h>
#include <sys/stat.h>
#include <sys/wait.h>

#include "vp_private.h"   /* vp_dbg */
#include "util/log.h"
#include "util/strtod.h"  /* _mesa_strtod */
#include "util/u_math.h"  /* util_logbase2 */

#ifndef VP_VORTEX_HOME
#define VP_VORTEX_HOME ""
#endif
#ifndef VP_TOOLDIR
#define VP_TOOLDIR ""
#endif

static bool
write_text(const char *path, const char *data)
{
   FILE *f = fopen(path, "wb");
   if (!f)
      return false;
   size_t n = strlen(data);
   bool ok = fwrite(data, 1, n, f) == n;
   fclose(f);
   return ok;
}

static void *
read_blob(const char *path, size_t *out_size)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *buf = (sz > 0) ? malloc((size_t)sz) : NULL;
   if (buf && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
      free(buf);
      buf = NULL;
   }
   fclose(f);
   if (buf)
      *out_size = (size_t)sz;
   return buf;
}

/* The stack each hardware thread owns (the stack check's limit). */
#define VP_STACK_BYTES (1ull << VX_MEM_STACK_LOG2_SIZE)

/* ---- per-thread stack need -------------------------------------------- *
 *
 * Each hardware thread owns a fixed 1 << VX_MEM_STACK_LOG2_SIZE stack, and
 * nothing at run time stops a frame from growing past it into the neighbouring
 * thread's stack, where the two silently corrupt each other (a saved return
 * address overwritten with the neighbour's data sends the thread into the
 * weeds). So the linked kernel's deepest call chain is measured here and a
 * kernel that cannot fit is refused at compile time.
 *
 * Frames come from the .stack_sizes section -fstack-size-section emits for the
 * code compiled here; the prebuilt libraries (libc, compiler-rt, libvortex2)
 * have none, and their small frames are read from the prologue's sp
 * adjustment. Calls are the direct jal / c.jal / c.j / auipc+jalr ones; a
 * jump that links nothing is a tail call, which frees its caller's frame
 * first. An indirect call and recursion add nothing, so the result is the
 * need along the deepest direct chain -- a kernel past the stack on that
 * chain certainly overflows. */

struct vp_elf_fn {
   uint64_t addr, size, off;   /* off: file offset of the code */
   uint64_t frame, need;
   unsigned first_edge, num_edges;
   uint8_t  walk;              /* 0 unvisited, 1 on the current chain, 2 done */
};

struct vp_elf_edge {
   unsigned from, to;
   bool tail;
};

static uint64_t
vp_rd(const uint8_t *p, unsigned bytes)
{
   uint64_t v = 0;
   for (unsigned i = 0; i < bytes; i++)
      v |= (uint64_t)p[i] << (8 * i);
   return v;
}

static int
vp_fn_cmp(const void *a, const void *b)
{
   const struct vp_elf_fn *x = a, *y = b;
   return x->addr < y->addr ? -1 : x->addr > y->addr;
}

static int
vp_edge_cmp(const void *a, const void *b)
{
   const struct vp_elf_edge *x = a, *y = b;
   return x->from != y->from ? (x->from < y->from ? -1 : 1)
                             : (x->to < y->to ? -1 : x->to > y->to);
}

/* The function starting exactly at `addr`, or -1. */
static int
vp_fn_at(const struct vp_elf_fn *fns, unsigned n, uint64_t addr)
{
   unsigned lo = 0, hi = n;
   while (lo < hi) {
      const unsigned mid = (lo + hi) / 2;
      if (fns[mid].addr < addr)
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo < n && fns[lo].addr == addr ? (int)lo : -1;
}

/* The sp adjustment of a prologue: addi sp,sp,-N or c.addi16sp sp,-N among
 * the first instructions. */
static uint64_t
vp_prologue_frame(const uint8_t *code, uint64_t size)
{
   for (uint64_t pc = 0, n = 0; pc + 2 <= size && n < 4; n++) {
      const uint32_t h = (uint32_t)vp_rd(code + pc, 2);
      if ((h & 3) != 3) {
         if ((h & 0xef83) == 0x6101) {
            int32_t imm = ((h >> 12) & 1) << 9 | ((h >> 6) & 1) << 4 |
                          ((h >> 5) & 1) << 6 | ((h >> 3) & 3) << 7 |
                          ((h >> 2) & 1) << 5;
            if (imm & 0x200)
               imm -= 0x400;
            return imm < 0 ? (uint64_t)-imm : 0;
         }
         pc += 2;
         continue;
      }
      if (pc + 4 > size)
         break;
      const uint32_t w = (uint32_t)vp_rd(code + pc, 4);
      if ((w & 0x000fffff) == 0x00010113) {
         const int32_t imm = (int32_t)w >> 20;
         return imm < 0 ? (uint64_t)-imm : 0;
      }
      pc += 4;
   }
   return 0;
}

static uint64_t
vp_fn_need(struct vp_elf_fn *fns, const struct vp_elf_edge *edges, unsigned f)
{
   struct vp_elf_fn *fn = &fns[f];
   if (fn->walk == 2)
      return fn->need;
   fn->walk = 1;
   uint64_t deepest = 0, deepest_tail = 0;
   for (unsigned e = fn->first_edge; e < fn->first_edge + fn->num_edges; e++) {
      const unsigned c = edges[e].to;
      if (fns[c].walk == 1)
         continue;
      const uint64_t need = vp_fn_need(fns, edges, c);
      uint64_t *d = edges[e].tail ? &deepest_tail : &deepest;
      if (need > *d)
         *d = need;
   }
   const uint64_t called = fn->frame + deepest;
   fn->need = called > deepest_tail ? called : deepest_tail;
   fn->walk = 2;
   return fn->need;
}

struct vp_elf_sec {
   uint32_t name, type, link;
   uint64_t flags, addr, off, size;
};

static bool
vp_elf_sec_get(const uint8_t *elf, size_t size, bool is64, unsigned i,
               struct vp_elf_sec *s)
{
   uint64_t shoff, shentsize;
   if (is64) {
      Elf64_Ehdr eh;
      memcpy(&eh, elf, sizeof eh);
      shoff = eh.e_shoff;
      shentsize = eh.e_shentsize;
   } else {
      Elf32_Ehdr eh;
      memcpy(&eh, elf, sizeof eh);
      shoff = eh.e_shoff;
      shentsize = eh.e_shentsize;
   }
   const uint64_t at = shoff + i * shentsize;
   if (is64) {
      Elf64_Shdr sh;
      if (shentsize < sizeof sh || at + sizeof sh > size)
         return false;
      memcpy(&sh, elf + at, sizeof sh);
      *s = (struct vp_elf_sec){ sh.sh_name, sh.sh_type, sh.sh_link, sh.sh_flags,
                                sh.sh_addr, sh.sh_offset, sh.sh_size };
   } else {
      Elf32_Shdr sh;
      if (shentsize < sizeof sh || at + sizeof sh > size)
         return false;
      memcpy(&sh, elf + at, sizeof sh);
      *s = (struct vp_elf_sec){ sh.sh_name, sh.sh_type, sh.sh_link, sh.sh_flags,
                                sh.sh_addr, sh.sh_offset, sh.sh_size };
   }
   return s->type == SHT_NOBITS || s->off + s->size <= size;
}

/* Bytes of stack kernel_main's deepest direct call chain needs; 0 when the
 * ELF cannot be read. */
static uint64_t
vp_kernel_stack_need(const char *elf_path, bool is64)
{
   size_t size = 0;
   uint8_t *elf = read_blob(elf_path, &size);
   const size_t ehsize = is64 ? sizeof(Elf64_Ehdr) : sizeof(Elf32_Ehdr);
   if (!elf || size < ehsize || memcmp(elf, ELFMAG, SELFMAG) ||
       elf[EI_CLASS] != (is64 ? ELFCLASS64 : ELFCLASS32)) {
      free(elf);
      return 0;
   }
   unsigned shnum, shstrndx;
   if (is64) {
      Elf64_Ehdr eh;
      memcpy(&eh, elf, sizeof eh);
      shnum = eh.e_shnum;
      shstrndx = eh.e_shstrndx;
   } else {
      Elf32_Ehdr eh;
      memcpy(&eh, elf, sizeof eh);
      shnum = eh.e_shnum;
      shstrndx = eh.e_shstrndx;
   }

   struct vp_elf_sec names = {0}, sec, symtab = {0}, sizes = {0};
   struct vp_elf_sec *secs = calloc(shnum ? shnum : 1, sizeof *secs);
   bool ok = secs && vp_elf_sec_get(elf, size, is64, shstrndx, &names);
   for (unsigned i = 0; ok && i < shnum; i++) {
      ok = vp_elf_sec_get(elf, size, is64, i, &sec);
      secs[i] = sec;
      if (ok && sec.type == SHT_SYMTAB)
         symtab = sec;
      if (ok && sec.name < names.size &&
          !strcmp((const char *)elf + names.off + sec.name, ".stack_sizes"))
         sizes = sec;
   }
   ok = ok && symtab.type == SHT_SYMTAB && symtab.link < shnum;

   /* Functions, by address; an alias (kernel_main and its __vx_kentry_ twin)
    * is one function. */
   const unsigned symsz = is64 ? sizeof(Elf64_Sym) : sizeof(Elf32_Sym);
   const unsigned nsyms = ok ? (unsigned)(symtab.size / symsz) : 0;
   struct vp_elf_fn *fns = calloc(nsyms ? nsyms : 1, sizeof *fns);
   unsigned nfns = 0;
   uint64_t entry = 0;
   bool have_entry = false;
   const struct vp_elf_sec strtab = ok ? secs[symtab.link] : (struct vp_elf_sec){0};
   for (unsigned i = 0; ok && fns && i < nsyms; i++) {
      uint64_t value, sz;
      unsigned type, shndx, name;
      const uint8_t *p = elf + symtab.off + (uint64_t)i * symsz;
      if (is64) {
         Elf64_Sym sym;
         memcpy(&sym, p, sizeof sym);
         value = sym.st_value; sz = sym.st_size; name = sym.st_name;
         type = ELF64_ST_TYPE(sym.st_info); shndx = sym.st_shndx;
      } else {
         Elf32_Sym sym;
         memcpy(&sym, p, sizeof sym);
         value = sym.st_value; sz = sym.st_size; name = sym.st_name;
         type = ELF32_ST_TYPE(sym.st_info); shndx = sym.st_shndx;
      }
      if (type != STT_FUNC || !sz || shndx == SHN_UNDEF || shndx >= shnum ||
          !(secs[shndx].flags & SHF_EXECINSTR) || secs[shndx].type == SHT_NOBITS ||
          value < secs[shndx].addr || value + sz > secs[shndx].addr + secs[shndx].size)
         continue;
      if (name < strtab.size &&
          !strcmp((const char *)elf + strtab.off + name, "kernel_main")) {
         entry = value;
         have_entry = true;
      }
      fns[nfns++] = (struct vp_elf_fn){
         .addr = value, .size = sz,
         .off = secs[shndx].off + (value - secs[shndx].addr),
      };
   }
   uint64_t need = 0;
   if (fns && have_entry) {
      qsort(fns, nfns, sizeof *fns, vp_fn_cmp);
      unsigned n = 0;
      for (unsigned i = 0; i < nfns; i++) {
         if (n && fns[n - 1].addr == fns[i].addr)
            continue;
         fns[n++] = fns[i];
      }
      nfns = n;

      for (unsigned i = 0; i < nfns; i++)
         fns[i].frame = vp_prologue_frame(elf + fns[i].off, fns[i].size);
      const unsigned asz = is64 ? 8 : 4;
      for (uint64_t at = sizes.off, end = sizes.off + sizes.size; sizes.size && at + asz < end;) {
         const uint64_t addr = vp_rd(elf + at, asz);
         at += asz;
         uint64_t frame = 0;
         for (unsigned shift = 0; at < end && shift < 64; shift += 7) {
            const uint8_t b = elf[at++];
            frame |= (uint64_t)(b & 0x7f) << shift;
            if (!(b & 0x80))
               break;
         }
         const int f = vp_fn_at(fns, nfns, addr);
         if (f >= 0)
            fns[f].frame = frame;
      }

      /* Direct calls. A jump that stays inside its function is a branch. */
      unsigned nedges = 0, cap = 64;
      struct vp_elf_edge *edges = malloc(cap * sizeof *edges);
      for (unsigned f = 0; edges && f < nfns; f++) {
         const uint8_t *code = elf + fns[f].off;
         int auipc_rd = -1;
         uint64_t auipc_val = 0;
         for (uint64_t pc = 0; pc + 2 <= fns[f].size;) {
            const uint64_t addr = fns[f].addr + pc;
            const uint32_t h = (uint32_t)vp_rd(code + pc, 2);
            bool call = false, tail = false;
            uint64_t target = 0;
            int rd = -1;
            if ((h & 3) != 3) {
               if (((h & 0xe003) == 0x2001 && !is64) || (h & 0xe003) == 0xa001) {
                  int32_t imm = ((h >> 12) & 1) << 11 | ((h >> 11) & 1) << 4 |
                                ((h >> 9) & 3) << 8 | ((h >> 8) & 1) << 10 |
                                ((h >> 7) & 1) << 6 | ((h >> 6) & 1) << 7 |
                                ((h >> 3) & 7) << 1 | ((h >> 2) & 1) << 5;
                  if (imm & 0x800)
                     imm -= 0x1000;
                  target = addr + (int64_t)imm;
                  call = true;
                  tail = (h & 0xe003) == 0xa001;
               }
               pc += 2;
            } else {
               if (pc + 4 > fns[f].size)
                  break;
               const uint32_t w = (uint32_t)vp_rd(code + pc, 4);
               const unsigned op = w & 0x7f, wrd = (w >> 7) & 0x1f, rs1 = (w >> 15) & 0x1f;
               if (op == 0x6f) {
                  int32_t imm = ((w >> 31) & 1) << 20 | ((w >> 21) & 0x3ff) << 1 |
                                ((w >> 20) & 1) << 11 | ((w >> 12) & 0xff) << 12;
                  if (imm & 0x100000)
                     imm -= 0x200000;
                  target = addr + (int64_t)imm;
                  call = true;
                  tail = wrd == 0;
               } else if (op == 0x67 && (int)rs1 == auipc_rd) {
                  target = auipc_val + (int64_t)((int32_t)w >> 20);
                  call = true;
                  tail = wrd == 0;
               } else if (op == 0x17) {
                  rd = (int)wrd;
                  auipc_val = addr + (int64_t)(int32_t)(w & 0xfffff000);
               }
               pc += 4;
            }
            auipc_rd = rd;
            if (!call || (target >= fns[f].addr && target < fns[f].addr + fns[f].size))
               continue;
            const int to = vp_fn_at(fns, nfns, target);
            if (to < 0)
               continue;
            if (nedges == cap) {
               struct vp_elf_edge *grown = realloc(edges, 2 * cap * sizeof *edges);
               if (!grown) {
                  free(edges);
                  edges = NULL;
                  break;
               }
               edges = grown;
               cap *= 2;
            }
            edges[nedges++] = (struct vp_elf_edge){ f, (unsigned)to, tail };
         }
      }
      if (edges) {
         qsort(edges, nedges, sizeof *edges, vp_edge_cmp);
         for (unsigned e = 0; e < nedges; e++) {
            if (!e || edges[e].from != edges[e - 1].from)
               fns[edges[e].from].first_edge = e;
            fns[edges[e].from].num_edges++;
         }
         need = vp_fn_need(fns, edges, (unsigned)vp_fn_at(fns, nfns, entry));
         free(edges);
      }
   }
   free(fns);
   free(secs);
   free(elf);
   return need;
}

static bool vp_zacas;
/* The device's TEX unit has the format extension (VX_ISA_EXT_TEX_FMT): shaders
 * then carry the wide-format arm of every TEX sample. */
static bool vp_tex_fmt;

void
vp_compile_set_tex_fmt(bool on)
{
   vp_tex_fmt = on;
}

bool
vp_compile_tex_fmt(void)
{
   return vp_tex_fmt;
}

/* Descriptor-mode TEX (VX_ISA_EXT_TEX_DESC): a non-fragment stage samples a
 * texture whose descriptor the unit can read on the TEX unit, naming it by
 * descriptor address (vp_nir_to_llvm.c emit_tex_desc). */
static bool vp_tex_desc;

void
vp_compile_set_tex_desc(bool on)
{
   vp_tex_desc = on;
}

bool
vp_compile_tex_desc(void)
{
   return vp_tex_desc;
}

/* Descriptor-mode depth compare (VX_ISA_EXT_TEX_DESC_CMP): a 2D shadow
 * textureLod of a non-fragment stage samples in descriptor mode too, a
 * vx_tex_cmp naming the warp's descriptor (vp_nir_to_llvm.c
 * emit_tex_desc_eligible). */
static bool vp_tex_desc_cmp;

void
vp_compile_set_tex_desc_cmp(bool on)
{
   vp_tex_desc_cmp = on;
}

bool
vp_compile_tex_desc_cmp(void)
{
   return vp_tex_desc_cmp;
}

static bool vp_tfu;
static bool vp_tfu_div;
static bool vp_tfu_rsq;

void
vp_compile_set_tfu(bool math, bool div, bool rsq)
{
   vp_tfu = math;
   vp_tfu_div = math && div;
   vp_tfu_rsq = math && rsq;
}

bool
vp_compile_tfu(void)
{
   return vp_tfu;
}

bool
vp_compile_tfu_div(void)
{
   return vp_tfu_div;
}

bool
vp_compile_tfu_rsq(void)
{
   return vp_tfu_rsq;
}

static bool vp_int64_atomics;

void
vp_compile_set_zacas(bool zacas)
{
   vp_zacas = zacas;
}

static bool vp_zfhmin;

void
vp_compile_set_zfhmin(bool on)
{
   vp_zfhmin = on;
}

bool
vp_compile_zfhmin(void)
{
   return vp_zfhmin;
}

static unsigned vp_rv_regs = 32;

void
vp_compile_set_rv_regs(unsigned regs)
{
   vp_rv_regs = regs < 32 ? 32 : regs;
}

/* The register file the CTA dispatcher places a kernel's warps in; 0 where
 * the device does not report it. */
static unsigned vp_rf_threads, vp_rf_warps, vp_rf_rows, vp_rf_parts, vp_rf_align;

void
vp_compile_set_reg_file(unsigned threads, unsigned warps, unsigned rows,
                        unsigned parts, unsigned align)
{
   vp_rf_threads = threads;
   vp_rf_warps = warps;
   vp_rf_rows = rows;
   vp_rf_parts = parts;
   vp_rf_align = align < 4 ? 4 : align;
}

/* The CTA dispatcher's rule: a warp of a kernel of `regs` registers, rounded up
 * to the alignment, takes that many rows of one of the partitions, and warps go
 * round-robin across them; a CTA whose warps do not all fit is refused
 * (VX_ERR_OUT_OF_RESOURCES). Mirrors: sw/runtime/common/occupancy.h */
static bool
vp_regs_fit(unsigned regs, unsigned warps)
{
   const unsigned r = (regs + vp_rf_align - 1) / vp_rf_align * vp_rf_align;
   return (uint64_t)(vp_rf_rows / r) * vp_rf_parts >= warps;
}

static uint64_t vp_lmem_bytes;
static unsigned vp_lmem_align = 16;

void
vp_compile_set_lmem(uint64_t bytes, unsigned slot_align)
{
   vp_lmem_bytes = bytes;
   vp_lmem_align = slot_align > 16 && util_is_power_of_two_nonzero(slot_align) ?
                   slot_align : 16;
}

/* At most the CTAs of `lmem` bytes of workgroup memory a core's local memory
 * holds, and its warp slots. Mirrors: Kernel::max_active_ctas
 * (sw/runtime/common/module.cpp), whose slot pitch rounds `lmem` up to the
 * cache line, or to more on a device with an LMEM DMA engine, where this
 * bounds it from above. */
static unsigned
vp_ctas_lmem(unsigned lmem)
{
   uint64_t slots = vp_rf_warps ? vp_rf_warps : UINT32_MAX;
   if (lmem && vp_lmem_bytes) {
      const uint64_t fit = vp_lmem_bytes / ((lmem + vp_lmem_align - 1u) & ~(vp_lmem_align - 1u));
      if (fit < slots)
         slots = fit ? fit : 1;
   }
   return (unsigned)slots;
}

/* The CTAs of `warps` warps a core holds at once for a kernel naming `regs`
 * registers and taking `lmem` bytes of local memory: the warp slots whose
 * register sets fit (sw/runtime/common/occupancy.h), at most the core's warps
 * (VX_CAPS_NUM_WARPS), in whole CTAs, and at most vp_ctas_lmem. */
static unsigned
vp_ctas_resident(unsigned regs, unsigned warps, unsigned lmem)
{
   const unsigned r = (regs + vp_rf_align - 1) / vp_rf_align * vp_rf_align;
   uint64_t fit = (uint64_t)(vp_rf_rows / r) * vp_rf_parts;
   if (vp_rf_warps && fit > vp_rf_warps)
      fit = vp_rf_warps;
   const unsigned ctas = (unsigned)(fit / warps), slots = vp_ctas_lmem(lmem);
   return ctas < slots ? ctas : slots;
}

unsigned
vp_compile_regs_for_block(unsigned block_threads)
{
   if (!block_threads || !vp_rf_threads || !vp_rf_rows || !vp_rf_parts ||
       vp_rv_regs <= 32)
      return vp_rv_regs;
   const unsigned warps = (block_threads + vp_rf_threads - 1) / vp_rf_threads;
   if (vp_regs_fit(vp_rv_regs, warps))
      return vp_rv_regs;
   /* The largest count below the device's whose warps all fit, from the
    * counts the pinned toolchain's -riscv-vortex-max-regs takes: 32, 64, 128
    * and 256 (to widen when the toolchain takes finer counts). When not even
    * 32 fits, the launch refuses the workgroup whatever the count: keep the
    * device's, and its compile and cache entry. */
   for (unsigned p = 1u << util_logbase2(vp_rv_regs - 1); p >= 32; p /= 2) {
      if (vp_regs_fit(p, warps))
         return p;
   }
   return vp_rv_regs;
}

void
vp_compile_set_int64_atomics(bool enable)
{
   vp_int64_atomics = enable;
}

bool
vp_has_int64_atomics(void)
{
   return vp_int64_atomics;
}

/* Target XLEN from $MESA_VORTEX_XLEN (default "32"). "64" selects
 * riscv64, anything else selects riscv32. Mesa-namespaced so it
 * doesn't collide with the linked Vortex runtime. */
bool
vp_xlen_is_64(void)
{
   const char *s = getenv("MESA_VORTEX_XLEN");
   return s && strcmp(s, "64") == 0;
}

/* ---- shader disk cache ------------------------------------------------ *
 * Compiling a shader forks clang and vxbin.py, which dominates the cost of a
 * short test. The product is a pure function of the IR and the toolchain
 * invocation, so key the binary on both and reuse it across processes.
 *
 * The key covers the whole command string, so a toolchain, flag or link-layout
 * change can never serve a stale binary. VORTEXPIPE_NO_CACHE=1 bypasses the
 * cache entirely when a compile-path bug is suspected. */

/* FNV-1a, 64-bit. */
static uint64_t
vp_hash(uint64_t h, const void *data, size_t len)
{
   const uint8_t *p = data;
   for (size_t i = 0; i < len; i++) {
      h ^= p[i];
      h *= 0x100000001b3ull;
   }
   return h;
}

/* Fold one file's identity (name, size, mtime) into an order-independent sum. */
static uint64_t
vp_file_stamp(const char *path)
{
   struct stat st;
   if (stat(path, &st) != 0)
      return 0;
   uint64_t h = vp_hash(0xcbf29ce484222325ull, path, strlen(path));
   h = vp_hash(h, &st.st_size, sizeof st.st_size);
   h = vp_hash(h, &st.st_mtim, sizeof st.st_mtim);
   return h;
}

static uint64_t
vp_dir_stamp(const char *dir)
{
   uint64_t acc = 0;
   DIR *d = opendir(dir);
   if (!d)
      return 0;
   struct dirent *e;
   char path[1024];
   while ((e = readdir(d)) != NULL) {
      if (e->d_name[0] == '.')
         continue;
      snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
      acc += vp_file_stamp(path);
   }
   closedir(d);
   return acc;
}

/* The kernel links code the IR does not contain: libvortex2.a, the link script,
 * and -- when a unit runs in software -- gfx_sw_abi.cpp compiled from the Vortex
 * tree's headers. A cached binary is only valid while those are unchanged. */
static uint64_t
vp_link_inputs_stamp(const char *vh, const char *bd, const char *linker,
                     unsigned link, const char *stage_src)
{
   char path[1024];
   uint64_t acc = 0;
   snprintf(path, sizeof path, "%s/sw/kernel/libvortex2.a", bd);
   acc += vp_file_stamp(path);
   snprintf(path, sizeof path, "%s/sw/kernel/scripts/%s", vh, linker);
   acc += vp_file_stamp(path);
   if (link || stage_src) {
      snprintf(path, sizeof path, "%s/sw/VX_types.h", bd);
      acc += vp_file_stamp(path);
      snprintf(path, sizeof path, "%s/sw/gfx", vh);
      acc += vp_dir_stamp(path);
      snprintf(path, sizeof path, "%s/sw/common", vh);
      acc += vp_dir_stamp(path);
      snprintf(path, sizeof path, "%s/third_party/cocogfx/include", vh);
      acc += vp_dir_stamp(path);
   }
   return acc;
}

/* Cache directory, honoring $VORTEXPIPE_CACHE_DIR then $XDG_CACHE_HOME then
 * $HOME. Returns false when no writable home is known, which disables the
 * cache rather than falling back to a shared temp location. */
static bool
vp_cache_dir(char *out, size_t out_size)
{
   const char *d = getenv("VORTEXPIPE_CACHE_DIR");
   if (d && *d) {
      snprintf(out, out_size, "%s", d);
      return true;
   }
   d = getenv("XDG_CACHE_HOME");
   if (d && *d) {
      snprintf(out, out_size, "%s/vortexpipe", d);
      return true;
   }
   d = getenv("HOME");
   if (d && *d) {
      snprintf(out, out_size, "%s/.cache/vortexpipe", d);
      return true;
   }
   return false;
}

bool
vp_compile_vxbin(const char *llvm_ir, unsigned long long startup_addr,
                 bool link_gfx_sw, bool full_budget, void **out_blob, size_t *out_size)
{
   return vp_compile_vxbin_defs(llvm_ir, startup_addr, link_gfx_sw ? VP_LINK_GFX_SW : 0u,
                                NULL, NULL, full_budget, out_blob, out_size);
}

bool
vp_compile_vxbin_linked(const char *llvm_ir, unsigned long long startup_addr,
                        unsigned link, const char *stage_src, void **out_blob,
                        size_t *out_size)
{
   return vp_compile_vxbin_defs(llvm_ir, startup_addr, link, stage_src, NULL,
                                (link & VP_LINK_GFX_TESS) != 0, out_blob, out_size);
}

/* What the register allocator left in a kernel (the toolchain's regalloc and
 * asm-printer remarks): its spill stores, reloads and copies, each weighted by
 * the estimated frequency of its block (a loop body counts its trip count
 * times; the entry block counts 1), and its static counts. */
struct vp_regalloc_stats {
   double cost;        /* frequency-weighted spills + reloads + copies, in the kernel */
   double stage_cost;  /* the same, in the stage loop a mesh or task kernel links as its entry */
   double helper_cost; /* the same, in the other helpers the link step compiled */
   unsigned spill_ops; /* static spill stores + reloads, helpers included */
   unsigned instrs;    /* static instructions, the kernel's own object only */
   bool valid;
};

static bool
vp_compile_vxbin_regs(const char *llvm_ir, unsigned long long startup_addr,
                      unsigned link, const char *stage_src, const char *defs,
                      unsigned regs, struct vp_regalloc_stats *stats, bool probe,
                      void **out_blob, size_t *out_size);
static bool
vp_compile_occupancy(const char *llvm_ir, unsigned long long startup_addr,
                     unsigned link, const char *stage_src, const char *defs,
                     unsigned regs, unsigned warps, unsigned lmem_bytes,
                     void **out_blob, size_t *out_size);

bool
vp_compile_vxbin_defs(const char *llvm_ir, unsigned long long startup_addr,
                      unsigned link, const char *stage_src, const char *defs,
                      bool full_budget, void **out_blob, size_t *out_size)
{
   /* A draw stage's warps are resident as many as their named registers fit:
    * the fragment distributor's waves and TCS launches are one-warp CTAs, and
    * the vertex, geometry and evaluation launches are capped to the warps every
    * kernel of the draw fits (vp_raster.cpp, cta_max). The budget is chosen as
    * for one-warp CTAs with no local memory, a deliberate model for the fit
    * check (vp_compile_vxbin_block). `full_budget` keeps the device's budget
    * for a kernel whose linked helpers run in its hot path -- a tessellation
    * stage calls the tessellator per point, a textured vertex or geometry
    * kernel the per-thread software sampler per vertex or primitive, and a
    * fragment variant routed to the software sampler or merger calls it per
    * pixel -- because the rule does not weigh helper cost; weighing it per
    * call site could release them. */
   const bool pick = vp_rf_rows && vp_rf_parts && vp_rv_regs > 32;
   if (pick && full_budget)
      vp_dbg("vortexpipe: draw kernel with hot helpers: compiled for all %u registers",
             vp_rv_regs);
   if (pick && !full_budget)
      return vp_compile_occupancy(llvm_ir, startup_addr, link, stage_src, defs,
                                  vp_rv_regs, 1, 0, out_blob, out_size);
   return vp_compile_vxbin_regs(llvm_ir, startup_addr, link, stage_src, defs,
                                vp_rv_regs, NULL, false, out_blob, out_size);
}

unsigned
vp_vxbin_regs_named(const void *blob, size_t size)
{
   /* The VXREGS trailer, 20 bytes last in the image: [named : u32]
    * [built_for : u32][version : u32]['VXREGS\0\0']. Without it the image names
    * x0-x31. */
   const uint8_t *p = blob;
   if (!p || size < 20 || memcmp(p + size - 8, "VXREGS\0\0", 8) != 0)
      return 32;
   return (unsigned)vp_rd(p + size - 20, 4);
}

/* Each smaller register budget is weighed against the budget kept so far, not
 * against the largest one, so better code at the largest budget cannot cost
 * warps. A kernel's work is a fixed part -- its static instructions at the
 * largest budget, but at most VP_OCC_WORK_CAP times that budget's spill cost,
 * so a large kernel's cold code cannot dilute a spill cost that triples, and at
 * least 1/VP_OCC_WORK_FLOOR of them, so a kernel that barely spills at the
 * largest budget does not read a few reloads as a multiple of its work -- plus
 * the frequency-weighted spill, reload and copy cost the allocator reports at
 * the budget in question in the kernel itself. A smaller budget is kept while
 * its work stays within half the gain in resident warps -- warps counted up to
 * VP_OCC_SAT_WARPS, past which more of them no longer hide latency -- and never
 * below a tolerance of 1/VP_OCC_COST_SHARE, plus VP_OCC_SLACK operations in the
 * entry block. The stage loop a mesh or task kernel links in as its entry
 * (gfx_*_k.cpp) runs the kernel, so its cost is the kernel's own too, but it
 * is weighted from the loop's entry, where the kernel's is weighted per call:
 * summed, a drop in the loop's cost could hide the kernel's growth. The loop's
 * cost must therefore pass the same bound on its own, against the loop's cost
 * at the kept budget, and it stays out of the fixed part. The other helpers linked into the kernel (the software
 * samplers, the tessellation code) are measured and logged with it but not
 * weighed: most of what they compile is fallback code a given kernel never
 * runs, and their cost is weighted by frequency within each helper, not by how
 * often the kernel calls it.
 * The weighted cost, not the static spill count, decides: one more reload in
 * a sample loop can cost more than the warps it frees gain, while spills
 * outside loops cost little. */
#define VP_OCC_SAT_WARPS 16
#define VP_OCC_COST_SHARE 8
#define VP_OCC_WORK_CAP 4
#define VP_OCC_WORK_FLOOR 8
#define VP_OCC_SLACK 4.0

/* Whether `st`, a smaller budget's allocator report, is worth its
 * `warps_new` resident warps over the kept budget's `cur` and `warps_cur`. */
static bool
vp_occ_keep(const struct vp_regalloc_stats *top, const struct vp_regalloc_stats *cur,
            const struct vp_regalloc_stats *st, unsigned warps_cur, unsigned warps_new,
            double *work_ratio, double *own_ratio, double *stage_ratio, double *allowed)
{
   const unsigned wc = warps_cur < VP_OCC_SAT_WARPS ? warps_cur : VP_OCC_SAT_WARPS;
   const unsigned wn = warps_new < VP_OCC_SAT_WARPS ? warps_new : VP_OCC_SAT_WARPS;
   const double gain = wc ? (double)wn / wc : 1.0;
   const double tol = 1.0 + 1.0 / VP_OCC_COST_SHARE;
   const double least = (double)top->instrs / VP_OCC_WORK_FLOOR;
   const double cap = MAX2(VP_OCC_WORK_CAP * top->cost, least);
   const double fixed = MIN2((double)top->instrs, cap);
   const double base = fixed + cur->cost + cur->stage_cost + cur->helper_cost;
   const double work = fixed + st->cost + st->stage_cost + st->helper_cost;
   const double own_base = fixed + cur->cost;
   const double own = fixed + st->cost;
   *allowed = (1.0 + gain) / 2 > tol ? (1.0 + gain) / 2 : tol;
   *work_ratio = base > 0 ? work / base : work > 0 ? INFINITY : 1.0;
   *own_ratio = own_base > 0 ? own / own_base : own > 0 ? INFINITY : 1.0;
   *stage_ratio = cur->stage_cost > 0 ? st->stage_cost / cur->stage_cost :
                  st->stage_cost > 0 ? INFINITY : 1.0;
   return st->valid && own <= own_base * *allowed + VP_OCC_SLACK &&
          st->stage_cost <= cur->stage_cost * *allowed + VP_OCC_SLACK;
}

bool
vp_compile_vxbin_block(const char *llvm_ir, unsigned long long startup_addr,
                       unsigned link, const char *stage_src, unsigned block_threads,
                       unsigned lmem_bytes, void **out_blob, size_t *out_size)
{
   const unsigned regs = vp_compile_regs_for_block(block_threads);
   if (regs != vp_rv_regs)
      vp_dbg("vortexpipe: %u-thread workgroup: compiled for %u registers, not %u, "
             "so its warps fit the register file", block_threads, regs, vp_rv_regs);
   const unsigned warps = block_threads && vp_rf_threads ?
      (block_threads + vp_rf_threads - 1) / vp_rf_threads : 0;
   if (!warps || !vp_rf_rows || !vp_rf_parts || regs <= 32 || !vp_regs_fit(regs, warps))
      return vp_compile_vxbin_regs(llvm_ir, startup_addr, link, stage_src, NULL,
                                   regs, NULL, false, out_blob, out_size);
   return vp_compile_occupancy(llvm_ir, startup_addr, link, stage_src, NULL, regs, warps,
                               lmem_bytes, out_blob, out_size);
}

/* Compiles a kernel of `warps`-warp CTAs taking `lmem_bytes` of local memory
 * each for at most `regs` registers, and for fewer where a core then holds more
 * of its CTAs at little cost. */
static bool
vp_compile_occupancy(const char *llvm_ir, unsigned long long startup_addr,
                     unsigned link, const char *stage_src, const char *defs,
                     unsigned regs, unsigned warps, unsigned lmem_bytes,
                     void **out_blob, size_t *out_size)
{
   /* Occupancy first, as a GPU compiler weighs registers against the warps
    * they leave resident: the loader runs a kernel with the registers it names
    * (32 per window it reaches), so the CTAs a core holds follow the named
    * count, not the budget. Each smaller budget that adds CTAs is compiled, and
    * kept while the spill, reload and copy work it adds where the kernel spends
    * its time (frequency-weighted) stays small: more resident warps hide
    * texture, ray and memory latency, but a reload inside a hot loop costs every
    * warp on every trip. */
   struct vp_regalloc_stats top;
   if (!vp_compile_vxbin_regs(llvm_ir, startup_addr, link, stage_src, defs,
                              regs, &top, false, out_blob, out_size))
      return false;
   struct vp_regalloc_stats cur = top;
   unsigned named = vp_vxbin_regs_named(*out_blob, *out_size);
   unsigned ctas = vp_ctas_resident(named, warps, lmem_bytes);
   /* The budgets below the named count that -riscv-vortex-max-regs takes. */
   for (unsigned p = named > 32 ? 1u << util_logbase2(named - 1) : 0; top.valid && p >= 32; p /= 2) {
      if (vp_ctas_resident(p, warps, lmem_bytes) <= ctas)
         continue;
      struct vp_regalloc_stats st;
      void *blob = NULL;
      size_t size = 0;
      if (!vp_compile_vxbin_regs(llvm_ir, startup_addr, link, stage_src, defs,
                                 p, &st, true, &blob, &size)) {
         vp_dbg("vortexpipe: %u-warp CTAs at %u registers: does not compile: "
                "not kept", warps, p);
         break;
      }
      const unsigned ctas_new = vp_ctas_resident(vp_vxbin_regs_named(blob, size), warps,
                                                 lmem_bytes);
      double ratio, own_ratio, stage_ratio, allowed;
      const bool keep = vp_occ_keep(&top, &cur, &st, ctas * warps, ctas_new * warps,
                                    &ratio, &own_ratio, &stage_ratio, &allowed);
      char stage[64] = "";
      if (stage_src && *stage_src)
         snprintf(stage, sizeof stage, ", stage loop %.2f x%.3f", st.stage_cost, stage_ratio);
      vp_dbg("vortexpipe: %u-warp CTAs at %u registers: spill/reload/copy cost %.2f, "
             "%.2f of it in helpers (%.2f kept, %.2f at %u, %.2f of it in helpers; %u "
             "instructions; %u spill ops, not %u), %u CTAs a core, not %u: work x%.3f "
             "(own x%.3f%s), allowed x%.3f: %s", warps, p,
             st.cost + st.stage_cost + st.helper_cost, st.helper_cost,
             cur.cost + cur.stage_cost + cur.helper_cost,
             top.cost + top.stage_cost + top.helper_cost, regs, top.helper_cost, top.instrs,
             st.spill_ops, top.spill_ops, ctas_new, ctas, ratio, own_ratio, stage,
             allowed, keep ? "kept" : "not kept");
      if (!keep) {
         vp_free_blob(blob);
         break;
      }
      vp_free_blob(*out_blob);
      *out_blob = blob;
      *out_size = size;
      cur = st;
      named = vp_vxbin_regs_named(blob, size);
      ctas = ctas_new;
   }
   return true;
}

/* `p` as an absolute path in `buf`, or `p` itself when it already is one or
 * cannot be resolved. */
static const char *
vp_abs_path(const char *p, char *buf, size_t size)
{
   if (p[0] == '/')
      return p;
   char *abs = realpath(p, NULL);
   const bool fits = abs && strlen(abs) < size;
   if (fits)
      strcpy(buf, abs);
   free(abs);
   return fits ? buf : p;
}

/* The identity (path, size, mtime) of the clang driver and of the code
 * generator libraries it loads, when it is built with shared libraries: the
 * allocator report cached next to a kernel (<key>.vxbin.ra) holds it, so a
 * rebuilt toolchain at the same path recompiles. The report is a property of
 * the compiled code alone; the device's register file, warps and local memory
 * are applied anew each time the budget is chosen (vp_compile_occupancy), so
 * they are not part of it. */
static uint64_t
vp_clang_stamp(const char *td)
{
   char path[600];
   static const char *const files[] = {
      "bin/clang", "lib/libLLVMCodeGen.so", "lib/libLLVMRISCVCodeGen.so",
   };
   uint64_t acc = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(files); i++) {
      snprintf(path, sizeof path, "%s/llvm-vortex/%s", td, files[i]);
      acc += vp_file_stamp(path);
   }
   return acc;
}

/* Reads what the regalloc and asm-printer remarks in clang.log report. */
static void
vp_read_regalloc_stats(const char *dir, struct vp_regalloc_stats *stats)
{
   char path[600];
   snprintf(path, sizeof path, "%s/clang.log", dir);
   FILE *f = fopen(path, "r");
   stats->spill_ops = stats->instrs = 0;
   stats->cost = stats->stage_cost = stats->helper_cost = 0;
   stats->valid = false;
   if (!f)
      return;
   char line[1024];
   while (fgets(line, sizeof line, f)) {
      const char *r = strstr(line, ": ");
      if (!r)
         continue;
      if (strstr(line, "generated in function")) {
         /* "<n> spills <cost> total spills cost <n> reloads <cost> total
          * reloads cost <n> virtual registers copies <cost> total copies cost
          * generated in function" (counts of zero are left out) */
         for (const char *t = r + 2; *t; ) {
            char *end;
            const double v = _mesa_strtod(t, &end);
            if (end != t && !strncmp(end, " total ", 7))
               stats->cost += v;
            else if (end != t && (!strncmp(end, " spills ", 8) || !strncmp(end, " reloads ", 9)))
               stats->spill_ops += (unsigned)v;
            t = end != t ? end : t + 1;
         }
      } else if ((r = strstr(line, " instructions in function"))) {
         /* "remark: <loc>: <n> instructions in function" */
         const char *d = r;
         while (d > line && d[-1] >= '0' && d[-1] <= '9')
            d--;
         if (d < r) {
            stats->instrs += (unsigned)strtoul(d, NULL, 10);
            stats->valid = true;
         }
      }
   }
   fclose(f);
}

/* Adds to `stats` the spill, reload and copy cost of the sources the link step
 * compiled at the same budget (the software samplers, the stage loops): the
 * regalloc records clang saved next to each of them (<stem>.opt.yaml in
 * `dir`), for the functions whose section the linker kept from that source's
 * object (`dir`/link.map, after --gc-sections: "<tmp>/<stem>-<id>.o:
 * (.text.<function>)"). Matching by object, not by name, keeps a static or
 * inline function that another input also defines from counting twice. The
 * source named `own_stem` (the stage loop, or NULL) adds to the stage-loop
 * cost, the others to the helper cost. Their instructions stay out of the
 * kernel's: most of a helper source is cold or dropped, and would dilute the
 * fixed work. A map that keeps no helper section (an image helper inlined into
 * the kernel leaves its source nothing to keep) adds nothing. `own_ok` says
 * whether the stage loop is measured: it is not when the map is unreadable or
 * lists no input section of an object at all (the kernel's own object always
 * has one), when it keeps no section of the loop's source, or when that source
 * has no records. True when every other source a section was kept from is
 * measured as well. */
static bool
vp_read_helper_stats(const char *dir, const char *own_stem,
                     struct vp_regalloc_stats *stats, bool *own_ok)
{
   *own_ok = !own_stem;
   char path[600];
   snprintf(path, sizeof path, "%s/link.map", dir);
   FILE *m = fopen(path, "r");
   if (!m)
      return false;
   /* "\n<stem> <function>\n" per kept helper section, to search whole lines;
    * "\n<stem>\n" per source a section was kept from */
   size_t cap = 4096, len = 1, scap = 256, slen = 1;
   char *kept = malloc(cap), *stems = malloc(scap);
   if (!kept || !stems) {
      free(kept);
      free(stems);
      fclose(m);
      return false;
   }
   kept[0] = stems[0] = '\n';
   kept[1] = stems[1] = '\0';
   char line[1024];
   bool parsed = false;
   while (fgets(line, sizeof line, m)) {
      if (strstr(line, ".o:("))
         parsed = true;
      char *sec = strstr(line, ".o:(.text.");
      if (!sec)
         continue;
      char *fn = sec + 10, *fe = strchr(fn, ')');
      char *obj = sec;
      while (obj > line && obj[-1] != '/' && obj[-1] != ' ')
         obj--;
      char *dash = NULL;
      for (char *q = obj; q < sec; q++)
         if (*q == '-')
            dash = q;
      if (!fe || !dash)
         continue;
      const int sl = (int)(dash - obj);
      const size_t need = (size_t)sl + (size_t)(fe - fn) + 3;
      if (len + need >= cap) {
         char *k = realloc(kept, cap = 2 * (len + need));
         if (!k) {
            free(kept);
            free(stems);
            fclose(m);
            return false;
         }
         kept = k;
      }
      len += snprintf(kept + len, cap - len, "%.*s %.*s\n", sl, obj, (int)(fe - fn), fn);
      char sk[260];
      snprintf(sk, sizeof sk, "\n%.*s\n", sl, obj);
      if (!strstr(stems, sk)) {
         if (slen + (size_t)sl + 2 >= scap) {
            char *s = realloc(stems, scap = 2 * (slen + (size_t)sl + 2));
            if (!s) {
               free(kept);
               free(stems);
               fclose(m);
               return false;
            }
            stems = s;
         }
         slen += snprintf(stems + slen, scap - slen, "%.*s\n", sl, obj);
      }
   }
   fclose(m);
   if (!parsed) {
      free(kept);
      free(stems);
      return false;
   }

   DIR *d = opendir(dir);
   if (!d) {
      free(kept);
      free(stems);
      return false;
   }
   unsigned sources = 0;
   bool own_read = false;
   struct dirent *e;
   while ((e = readdir(d)) != NULL) {
      const size_t nl = strlen(e->d_name);
      if (nl < 9 || nl > 200 || strcmp(e->d_name + nl - 9, ".opt.yaml"))
         continue;
      snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
      const int stem = (int)(nl - 9);
      char sk[260];
      snprintf(sk, sizeof sk, "\n%.*s\n", stem, e->d_name);
      if (!strstr(stems, sk))
         continue;
      FILE *f = fopen(path, "r");
      if (!f)
         continue;
      const bool own = own_stem && strlen(own_stem) == (size_t)stem &&
                       !strncmp(e->d_name, own_stem, stem);
      if (own)
         own_read = true;
      else
         sources++;
      /* One record per "--- !Missed" document: the function-level one is
       * "Name: SpillReloadCopies"; the per-loop ones repeat its counts. */
      char fn[512] = "";
      bool whole = false;
      double cost = 0;
      unsigned ops = 0;
      for (bool more = true; more; ) {
         more = fgets(line, sizeof line, f) != NULL;
         if (!more || !strncmp(line, "--- ", 4)) {
            if (whole && fn[0]) {
               char key[720];
               snprintf(key, sizeof key, "\n%.*s %s\n", stem, e->d_name, fn);
               if (strstr(kept, key)) {
                  if (own)
                     stats->stage_cost += cost;
                  else
                     stats->helper_cost += cost;
                  stats->spill_ops += ops;
               }
            }
            whole = false;
            fn[0] = '\0';
            cost = 0;
            ops = 0;
            continue;
         }
         const char *v;
         if (strstr(line, "Name:") && strstr(line, " SpillReloadCopies"))
            whole = true;
         else if (sscanf(line, " Function: %511s", fn) == 1) {
            /* a name YAML had to quote */
            const size_t fl = strlen(fn);
            if (fl >= 2 && fn[0] == '\'' && fn[fl - 1] == '\'') {
               memmove(fn, fn + 1, fl - 2);
               fn[fl - 2] = '\0';
            }
         }
         else if (strstr(line, "Cost:") && (v = strchr(line, '\'')))
            cost += _mesa_strtod(v + 1, NULL);
         else if ((strstr(line, "NumSpills:") || strstr(line, "NumReloads:")) &&
                  (v = strchr(line, '\'')))
            ops += (unsigned)strtoul(v + 1, NULL, 10);
      }
      fclose(f);
   }
   closedir(d);
   /* every source a section was kept from has its records */
   unsigned kept_sources = 0;
   bool own_kept = false;
   for (const char *s = stems + 1; *s; s = strchr(s, '\n') + 1) {
      const char *nl = strchr(s, '\n');
      if (own_stem && (size_t)(nl - s) == strlen(own_stem) && !strncmp(s, own_stem, nl - s))
         own_kept = true;
      else
         kept_sources++;
   }
   /* the loop holds the entry, so --gc-sections always keeps a section of it */
   *own_ok = !own_stem || (own_kept && own_read);
   free(kept);
   free(stems);
   return sources == kept_sources;
}

/* The allocator report kept under a kernel's cache key (<key>.vxbin.ra):
 * "VPRA7 <clang stamp> <budget> ok <kernel cost> <stage-loop cost> <helper cost>
 * <spill ops> <instructions>", costs in thousandths; "... invalid" when the toolchain
 * printed no remarks or a stage loop's records could not be read (the image is
 * served, and its budget is not weighed); "... fail <stack bytes>" for a
 * probe budget whose code does not build (vp_toolchain_refused, or the stack
 * check against that stack size), honoured by probes only and while the stack
 * size is the same. Integers only, so the application's LC_NUMERIC cannot
 * change what is written or read. `stats` NULL writes a failure. */
static void
vp_ra_write(const char *path, uint64_t stamp, unsigned regs,
            const struct vp_regalloc_stats *stats)
{
   FILE *f = fopen(path, "w");
   if (!f)
      return;
   if (stats && stats->valid)
      fprintf(f, "VPRA7 %llx %u ok %llu %llu %llu %u %u\n", (unsigned long long)stamp, regs,
              (unsigned long long)llround(stats->cost * 1000.0),
              (unsigned long long)llround(stats->stage_cost * 1000.0),
              (unsigned long long)llround(stats->helper_cost * 1000.0), stats->spill_ops,
              stats->instrs);
   else if (stats)
      fprintf(f, "VPRA7 %llx %u invalid\n", (unsigned long long)stamp, regs);
   else
      fprintf(f, "VPRA7 %llx %u fail %llu\n", (unsigned long long)stamp, regs,
              (unsigned long long)VP_STACK_BYTES);
   fclose(f);
}

enum vp_ra_state { VP_RA_NONE, VP_RA_OK, VP_RA_INVALID, VP_RA_FAIL };

/* What `path` holds for this clang binary and budget; an OK report fills
 * `stats`. */
static enum vp_ra_state
vp_ra_read(const char *path, uint64_t stamp, unsigned regs,
           struct vp_regalloc_stats *stats)
{
   FILE *f = fopen(path, "r");
   if (!f)
      return VP_RA_NONE;
   unsigned long long cs = 0, co = 0, cl = 0, ch = 0;
   unsigned rg = 0, so = 0, in = 0;
   char state[8] = "";
   enum vp_ra_state r = VP_RA_NONE;
   if (fscanf(f, "VPRA7 %llx %u %7s", &cs, &rg, state) == 3 &&
       cs == (unsigned long long)stamp && rg == regs) {
      unsigned long long sb = 0;
      if (!strcmp(state, "fail")) {
         if (fscanf(f, " %llu", &sb) == 1 && sb == (unsigned long long)VP_STACK_BYTES)
            r = VP_RA_FAIL;
      } else if (!strcmp(state, "invalid")) {
         r = VP_RA_INVALID;
      } else if (!strcmp(state, "ok") &&
                 fscanf(f, " %llu %llu %llu %u %u", &co, &cl, &ch, &so, &in) == 5) {
         stats->cost = co / 1000.0;
         stats->stage_cost = cl / 1000.0;
         stats->helper_cost = ch / 1000.0;
         stats->spill_ops = so;
         stats->instrs = in;
         stats->valid = true;
         r = VP_RA_OK;
      }
   }
   fclose(f);
   return r;
}

/* Whether a toolchain step's failure (`rc` from system()) says the code does
 * not build at this budget, rather than that the step was stopped: it exited
 * with an error status of its own (not 126/127, a command that could not run,
 * nor 128 + n, a shell reporting a signal), its log holds a compiler diagnostic
 * ("error:", "LLVM ERROR"), and the log shows no kill, spawn failure or full
 * disk. A failure of either kind fails the compile; only the first is cached. */
static bool
vp_toolchain_refused(int rc, const char *dir)
{
   if (rc == -1 || !WIFEXITED(rc) || WEXITSTATUS(rc) == 0 || WEXITSTATUS(rc) >= 126)
      return false;
   char path[600];
   snprintf(path, sizeof path, "%s/clang.log", dir);
   FILE *f = fopen(path, "r");
   if (!f)
      return false;
   char line[1024];
   bool stopped = false, diagnosed = false;
   while (!stopped && fgets(line, sizeof line, f)) {
      stopped = strstr(line, "due to signal") || strstr(line, "Killed") ||
                strstr(line, "No space left") || strstr(line, "Cannot allocate memory") ||
                strstr(line, "unable to execute");
      diagnosed = diagnosed || strstr(line, "error:") || strstr(line, "LLVM ERROR");
   }
   fclose(f);
   return diagnosed && !stopped;
}

/* `regs`: the x registers per thread the kernel is compiled for, at most the
 * device's (-riscv-vortex-max-regs). `stats`, when not NULL, receives what the
 * register allocator left in the kernel. `probe`: a smaller budget tried for
 * occupancy, whose failure (spills past the stack, say) is not an error: it is
 * logged at debug level and its temp dir removed. A probe that the toolchain
 * refuses, or whose stack does not fit, is cached as failed, and later probes
 * of that budget skip it; a compile that is not a probe ignores that entry. */
static bool
vp_compile_vxbin_regs(const char *llvm_ir, unsigned long long startup_addr,
                      unsigned link, const char *stage_src, const char *defs,
                      unsigned regs, struct vp_regalloc_stats *stats, bool probe,
                      void **out_blob, size_t *out_size)
{
   *out_blob = NULL;
   *out_size = 0;
   if (stats)
      memset(stats, 0, sizeof *stats);

   const char *vh = getenv("VORTEX_HOME");
   if (!vh || !*vh) vh = VP_VORTEX_HOME;
   const char *td = getenv("VORTEX_TOOLDIR");
   if (!td || !*td) td = VP_TOOLDIR;
   if (!*vh || !*td) {
      mesa_loge("vortexpipe: VORTEX_HOME / TOOLDIR not configured");
      return false;
   }
   /* absolute, so the link step can run in the temp dir */
   char vh_buf[512], td_buf[512];
   vh = vp_abs_path(vh, vh_buf, sizeof vh_buf);
   td = vp_abs_path(td, td_buf, sizeof td_buf);
   const bool is64 = vp_xlen_is_64();
   const char *target  = is64 ? "riscv64-unknown-elf" : "riscv32-unknown-elf";
   const char *gnu_dir = is64 ? "riscv64-gnu-toolchain" : "riscv32-gnu-toolchain";
   /* The FPU computes on the x registers: Zfinx (Zdinx on RV64), and the half
    * conversions of VX_ISA_EXT_ZFHMIN are Zhinxmin. No f registers, so the
    * ABI is ilp32 / lp64. */
   char march[64];
   snprintf(march, sizeof march, "%s%s%s%s", is64 ? "rv64ima" : "rv32ima",
            vp_zacas ? "_zacas" : "", is64 ? "_zdinx" : "_zfinx",
            vp_zfhmin ? "_zhinxmin" : "");
   const char *mabi    = is64 ? "lp64"      : "ilp32";
   /* Shaders use `regs` registers through the register windows; the image
    * records the count and the loader refuses a device with fewer. */
   char max_regs[48] = "";
   if (regs > 32)
      snprintf(max_regs, sizeof max_regs, "-mllvm -riscv-vortex-max-regs=%u ",
               regs);
   const char *linker  = is64 ? "link64.ld" : "link32.ld";
   const char *libc    = is64 ? "libc64"    : "libc32";
   const char *libcrt  = is64 ? "libcrt64"  : "libcrt32";
   const char *crt_a   = is64 ? "libclang_rt.builtins-riscv64.a"
                              : "libclang_rt.builtins-riscv32.a";

   /* Build dir holding libvortex2.a -- VORTEX_HOME/build by default. */
   char bd_buf[512];
   const char *bd = getenv("VORTEX_BUILD");
   if (!bd || !*bd) {
      snprintf(bd_buf, sizeof bd_buf, "%s/build", vh);
      bd = bd_buf;
   } else {
      bd = vp_abs_path(bd, bd_buf, sizeof bd_buf);
   }

   /* Cache lookup. The key covers the IR and every input that shapes the
    * toolchain invocation; VP_CACHE_VERSION is bumped whenever the command
    * built below changes in a way the listed inputs do not capture. */
   enum { VP_CACHE_VERSION = 5 };
   char cache_path[640];
   bool cache_enabled = !getenv("VORTEXPIPE_NO_CACHE");
   cache_path[0] = '\0';
   if (cache_enabled) {
      char cfg[1024];
      snprintf(cfg, sizeof cfg, "%d|%s|%s|%s|%s|%s|%s|%s|%u|%s|%s|%s|%llx|%d|%s|%s",
               VP_CACHE_VERSION, td, vh, bd, target, gnu_dir, march, mabi,
               regs, linker, libc, libcrt, startup_addr, (int)link,
               stage_src ? stage_src : "", defs ? defs : "");
      uint64_t key = vp_hash(0xcbf29ce484222325ull, cfg, strlen(cfg));
      /* The feature that dev_flags adds for a TFU device: alone it changes no
       * code, but a device without it must not take such a binary. A key
       * without a TFU stays what it was. */
      if (vp_tfu)
         key = vp_hash(key, "+xvortextfu", strlen("+xvortextfu"));
      key = vp_hash(key, llvm_ir, strlen(llvm_ir));
      const uint64_t inputs = vp_link_inputs_stamp(vh, bd, linker, link, stage_src);
      key = vp_hash(key, &inputs, sizeof inputs);

      char cdir[512];
      if (vp_cache_dir(cdir, sizeof cdir)) {
         char *mk = NULL;
         int mk_rc = -1;
         if (asprintf(&mk, "mkdir -p %s", cdir) >= 0) {
            mk_rc = system(mk);
            free(mk);
         }
         if (mk_rc == 0) {
            snprintf(cache_path, sizeof cache_path, "%s/%016llx.vxbin", cdir,
                     (unsigned long long)key);
            /* The allocator's report is kept next to the image, under the
             * same key, and names the clang binary and the budget it came
             * from; without a matching one the kernel is compiled again. A
             * probe of a budget that did not build is not tried again. */
            enum vp_ra_state ra = VP_RA_OK;
            if (stats) {
               char sp[660];
               snprintf(sp, sizeof sp, "%s.ra", cache_path);
               ra = vp_ra_read(sp, vp_clang_stamp(td), regs, stats);
            }
            if (ra == VP_RA_FAIL && probe) {
               vp_dbg("vortexpipe: %u registers did not compile before (%s.ra)",
                      regs, cache_path);
               return false;
            }
            if (ra == VP_RA_OK || ra == VP_RA_INVALID)
               *out_blob = read_blob(cache_path, out_size);
            if (*out_blob) {
               vp_dbg("vortexpipe: shader cache hit (%s)", cache_path);
               return true;
            }
         }
      }
   }

   /* Compile scratch dir. Honor TMPDIR (falling back to /tmp) so the transient
    * kernel.ll/.elf/.vxbin files land on a roomy filesystem -- a full /tmp (the
    * default) intermittently fails the clang write and looks like a shader bug. */
   char dir[512];
   const char *tmpdir = getenv("TMPDIR");
   if (!tmpdir || !*tmpdir)
      tmpdir = "/tmp";
   snprintf(dir, sizeof dir, "%s/vortexpipe.XXXXXX", tmpdir);
   if (!mkdtemp(dir)) {
      mesa_loge("vortexpipe: mkdtemp failed");
      return false;
   }
   /* absolute, so the link step can run in it (a relative TMPDIR) */
   if (dir[0] != '/') {
      char *abs = realpath(dir, NULL);
      if (abs && strlen(abs) < sizeof dir)
         strcpy(dir, abs);
      free(abs);
   }

   char p_ll[256], p_obj[256], p_elf[256], p_bin[256];
   snprintf(p_ll,  sizeof p_ll,  "%s/kernel.ll",   dir);
   snprintf(p_obj, sizeof p_obj, "%s/kernel.o",    dir);
   snprintf(p_elf, sizeof p_elf, "%s/kernel.elf",  dir);
   snprintf(p_bin, sizeof p_bin, "%s/kernel.vxbin", dir);

   bool ok = write_text(p_ll, llvm_ir);
   char *cmd = NULL;
   /* the code does not build at this budget (vp_toolchain_refused, the stack) */
   bool refused = false;
   int rc;

   /* §5: when a unit is routed to software, co-compile the gfx_sw_abi C ABI into
    * the kernel (compiled from the SSOT C++ headers, so the divergent OM merge is
    * processed by the Vortex divergence pass over the whole kernel; --gc-sections
    * drops unused entry points). VX_types.h is the generated copy under $bd/sw. */
   char gfx_flags[768] = "";
   char gfx_seg[1024] = "";
   char stage_seg[1024] = "";
   /* The stage kernel whose shader body the IR is, from the Vortex tree. */
   char stage_stem[128] = "";
   if (ok && stage_src) {
      const char *b = strrchr(stage_src, '/');
      b = b ? b + 1 : stage_src;
      const char *x = strrchr(b, '.');
      snprintf(stage_stem, sizeof stage_stem, "%.*s", (int)(x ? (size_t)(x - b) : strlen(b)), b);
      snprintf(stage_seg, sizeof stage_seg,
         "-std=c++17 -fno-rtti -fno-exceptions -DNDEBUG -D__VORTEX__ "
         "-I%s/sw/gfx -I%s/sw/kernel/include -I%s/sw/common -I%s/sw %s/sw/gfx/%s",
         vh, vh, vh, bd, vh, stage_src);
   }
   if (ok && link) {
      /* -DNDEBUG: the shared tex/OM headers (and cocogfx) use assert(); the
       * baremetal link has no __assert_func, so compile assertions out. */
      char srcs[512] = "";
      if (link & VP_LINK_GFX_SW)
         snprintf(srcs, sizeof srcs, "%s/sw/gfx/gfx_sw_abi.cpp", vh);
      if (link & VP_LINK_GFX_TESS) {
         const size_t n = strlen(srcs);
         snprintf(srcs + n, sizeof srcs - n, "%s%s/sw/gfx/gfx_tess_abi.cpp", n ? " " : "", vh);
      }
      snprintf(gfx_flags, sizeof gfx_flags,
         "-std=c++17 -DNDEBUG -D__VORTEX__ -DGFX_SW_DIVERGENCE_OK %s "
         "-I%s/sw/gfx -I%s/sw/common -I%s/third_party -I%s/sw",
         defs ? defs : "", vh, vh, vh, bd);
      snprintf(gfx_seg, sizeof gfx_seg, "%s %s", gfx_flags, srcs);
   }

   /* compile + link the IR into a Vortex KMU kernel ELF */
   if (ok) {
      /* Device flags mirror the canonical Vortex kernel toolchain
       * invocation in tests/regression/common.mk: the llvm-vortex
       * clang with +xvortex (the Vortex ISA extension) and +zicond,
       * --sysroot / --gcc-toolchain pointing at the GNU toolchain
       * matching the target XLEN, and -disable-loop-idiom-all. The
       * Vortex branch-divergence pass is part of the +xvortex backend
       * and is left at its default (enabled): it is what lowers
       * divergent SIMT control flow into correct masked execution, so
       * we must never pass -mllvm -vortex-branch-divergence=0. Its
       * size guard skips functions above 100 blocks -- meant for libc
       * routines no SIMT code calls -- and a generated kernel (the
       * ray-tracing megashader, a shader with the SW sampler inlined)
       * is routinely past that, so every kernel raises it: a skipped
       * kernel runs divergent branches unmasked.
       *
       * x31 is the warp-gather register: WGATHER writes every lane of it,
       * active or not, so no value may live there in code that gathers -- an
       * inactive lane's copy would be overwritten under a divergent trace. The
       * backend allocates registers as if every write were masked, so the
       * generated kernel is compiled on its own with x31 withheld from
       * allocation (-ffixed-x31); only the pinned gather and its consumer name
       * it. The co-compiled C helpers never gather and keep the full register
       * file (their internal calls may pass arguments in x28-x31). */
      char dev_flags[512];
      snprintf(dev_flags, sizeof dev_flags,
            "-Xclang -target-feature -Xclang +xvortex "
            "-Xclang -target-feature -Xclang +zicond "
            "%s%s"
            "-mllvm -disable-loop-idiom-all "
            "-mllvm -vortex-divergence-max-bbs=65536 "
            "-Wno-unused-command-line-argument -Wno-override-module "
            "-O3 -mcmodel=medany -fdata-sections -ffunction-sections "
            "-fstack-size-section",
            vp_tfu ? "-Xclang -target-feature -Xclang +xvortextfu " : "",
            max_regs);
      /* The typeless image helpers (gfx_image_abi.cpp) join the kernel's IR
       * rather than its link, so they inline: as calls, every texel access
       * pays the frame of a helper that decodes any format. They are compiled
       * with x31 withheld like the kernel: a helper that does not inline
       * reaches its own helpers by fastcc, which passes arguments around the
       * registers each side reserves, so the toolchain rejects a caller and a
       * callee that reserve different ones ("fastcc callee reserves different
       * registers than its caller"). */
      char p_merged[256];
      const char *p_kernel = p_ll;
      if ((link & VP_LINK_GFX_SW) && strstr(llvm_ir, "@gfx_image_")) {
         snprintf(p_merged, sizeof p_merged, "%s/kernel.bc", dir);
         p_kernel = p_merged;
         if (asprintf(&cmd,
               "%s/llvm-vortex/bin/clang --target=%s --sysroot=%s/%s/%s "
               "--gcc-toolchain=%s/%s -march=%s -mabi=%s %s -ffixed-x31 %s -emit-llvm "
               "-c %s/sw/gfx/gfx_image_abi.cpp -o %s/image_abi.bc 2>%s/clang.log && "
               "%s/llvm-vortex/bin/llvm-link --only-needed --internalize "
               "%s %s/image_abi.bc -o %s 2>>%s/clang.log",
               td, target, td, gnu_dir, target, td, gnu_dir, march, mabi,
               dev_flags, gfx_flags, vh, dir, dir,
               td, p_ll, dir, p_merged, dir) < 0) {
            cmd = NULL;
            ok = false;
         }
         if (ok && (rc = system(cmd)) != 0) {
            if (!probe)
               mesa_loge("vortexpipe: linking the image helpers into the kernel failed "
                         "(kept %s/clang.log)", dir);
            refused = vp_toolchain_refused(rc, dir);
            ok = false;
         }
         free(cmd);
         cmd = NULL;
      }
      /* The remarks change no code: they report the spills and instructions
       * vp_compile_occupancy weighs. */
      if (ok && asprintf(&cmd,
            "%s/llvm-vortex/bin/clang --target=%s -march=%s -mabi=%s %s "
            "-ffixed-x31 %s-c %s -o %s 2>>%s/clang.log",
            td, target, march, mabi, dev_flags,
            stats ? "-Rpass-missed=regalloc -Rpass-analysis=asm-printer " : "",
            p_kernel, p_obj, dir) < 0) {
         cmd = NULL;
         ok = false;
      }
      if (ok && (rc = system(cmd)) != 0) {
         if (!probe)
            mesa_loge("vortexpipe: device clang failed (kept %s/clang.log)", dir);
         refused = vp_toolchain_refused(rc, dir);
         ok = false;
      }
      free(cmd);
      cmd = NULL;
   }
   /* The link step compiles the helpers and the stage loop at the same budget;
    * their allocator records (saved next to each source, in the working
    * directory, so the step runs in `dir` when every path is absolute) join the
    * kernel's, for the functions the link map shows it kept. */
   const bool helper_stats = stats && (gfx_seg[0] || stage_seg[0]) && dir[0] == '/' &&
                             vh[0] == '/' && bd[0] == '/' && td[0] == '/';
   char helper_pre[640] = "", helper_flags[720] = "";
   if (helper_stats) {
      snprintf(helper_pre, sizeof helper_pre, "cd %s && ", dir);
      snprintf(helper_flags, sizeof helper_flags,
               "-fsave-optimization-record -foptimization-record-passes=regalloc "
               "-Wl,-Map,%s/link.map ", dir);
   }
   if (ok) {
      if (asprintf(&cmd,
            "%s%s/llvm-vortex/bin/clang --target=%s "
            "--sysroot=%s/%s/%s "
            "--gcc-toolchain=%s/%s "
            "-march=%s -mabi=%s "
            "-Xclang -target-feature -Xclang +xvortex "
            "-Xclang -target-feature -Xclang +zicond "
            "-mllvm -disable-loop-idiom-all "
            "-mllvm -vortex-divergence-max-bbs=65536 "
            "%s"
            "-Wno-unused-command-line-argument -Wno-override-module "
            "-O3 -mcmodel=medany -nostartfiles -nostdlib "
            "-fdata-sections -ffunction-sections -fuse-ld=lld "
            "-fstack-size-section %s"
            "%s %s %s "
            "-Wl,-Bstatic,--gc-sections,-T,%s/sw/kernel/scripts/%s,"
            "--defsym=STARTUP_ADDR=0x%llx "
            "%s/sw/kernel/libvortex2.a "
            "-L%s/%s/lib -lm -lc "
            "%s/%s/lib/baremetal/%s "
            "-o %s 2>>%s/clang.log",
            helper_pre, td, target,
            td, gnu_dir, target,
            td, gnu_dir,
            march, mabi,
            max_regs, helper_flags,
            p_obj, gfx_seg, stage_seg,
            vh, linker,
            startup_addr,
            bd,
            td, libc,
            td, libcrt, crt_a,
            p_elf, dir) < 0) {
         cmd = NULL;
         ok = false;
      }
      if (ok && (rc = system(cmd)) != 0) {
         if (!probe)
            mesa_loge("vortexpipe: device clang/link failed (kept %s/clang.log)",
                      dir);
         refused = vp_toolchain_refused(rc, dir);
         ok = false;
      }
      free(cmd);
      cmd = NULL;
   }

   if (ok) {
      const uint64_t need = vp_kernel_stack_need(p_elf, is64);
      const uint64_t have = VP_STACK_BYTES;
      if (need > have) {
         if (!probe)
            mesa_loge("vortexpipe: kernel needs %llu bytes of stack per thread, "
                      "the device gives each %llu (kept %s)",
                      (unsigned long long)need, (unsigned long long)have, dir);
         refused = true;
         ok = false;
      } else {
         vp_dbg("vortexpipe: kernel stack need %llu of %llu bytes",
                (unsigned long long)need, (unsigned long long)have);
      }
   }

   /* package the ELF into a .vxbin */
   if (ok) {
      if (asprintf(&cmd,
            "OBJCOPY=%s/llvm-vortex/bin/llvm-objcopy python3 "
            "%s/sw/kernel/scripts/vxbin.py %s %s 2>%s/vxbin.log",
            td, vh, p_elf, p_bin, dir) < 0) {
         cmd = NULL;
         ok = false;
      }
      if (ok && system(cmd) != 0) {
         if (!probe)
            mesa_loge("vortexpipe: vxbin.py failed (kept %s/vxbin.log)", dir);
         ok = false;
      }
      free(cmd);
      cmd = NULL;
   }

   if (ok) {
      *out_blob = read_blob(p_bin, out_size);
      ok = (*out_blob != NULL);
   }

   if (ok && stats) {
      vp_read_regalloc_stats(dir, stats);
      if ((gfx_seg[0] || stage_seg[0]) && stats->valid) {
         bool own_ok = !stage_seg[0];
         const bool helpers_ok =
            helper_stats && vp_read_helper_stats(dir, stage_seg[0] ? stage_stem : NULL,
                                                 stats, &own_ok);
         /* the stage loop is the kernel's own code: unmeasured, its cost is
          * unknown; the other helpers are only logged */
         if (!own_ok) {
            vp_dbg("vortexpipe: the stage loop's regalloc records are missing (%s)", dir);
            stats->valid = false;
         } else if (!helpers_ok) {
            vp_dbg("vortexpipe: the linked helpers are not measured (%s); logged as 0", dir);
            stats->helper_cost = 0;
         }
      }
   }

   /* Populate the cache. Copy to a unique name in the cache directory and
    * rename into place, so a concurrent reader never observes a torn file. */
   if (ok && stats && !stats->valid)
      vp_dbg("vortexpipe: no regalloc report for the kernel or its stage loop "
             "(%s/clang.log): it keeps %u registers", dir, regs);
   if (ok && cache_path[0] && stats) {
      char sp[660];
      snprintf(sp, sizeof sp, "%s.ra", cache_path);
      vp_ra_write(sp, vp_clang_stamp(td), regs, stats);
   }
   if (ok && cache_path[0]) {
      char *cp = NULL;
      if (asprintf(&cp, "cp %s %s.%d.tmp && mv %s.%d.tmp %s",
                   p_bin, cache_path, (int)getpid(),
                   cache_path, (int)getpid(), cache_path) >= 0) {
         if (system(cp) != 0)
            vp_dbg("vortexpipe: shader cache store failed (%s)", cache_path);
         free(cp);
      }
   }

   if (!ok && probe) {
      vp_dbg("vortexpipe: compiling for %u registers failed%s (%s)", regs,
             refused ? "" : ", not for the budget: not cached",
             getenv("VORTEXPIPE_KEEP_TMP") ? dir : "set VORTEXPIPE_KEEP_TMP to keep it");
      if (refused && cache_path[0]) {
         char sp[660];
         snprintf(sp, sizeof sp, "%s.ra", cache_path);
         vp_ra_write(sp, vp_clang_stamp(td), regs, NULL);
      }
   }

   /* clean up on success and after a failed probe; keep the temp dir for
    * debugging on another failure or when VORTEXPIPE_KEEP_TMP is set (lets a
    * developer inspect kernel ELF / .vxbin contents, symbol tables, etc.). */
   if ((ok || probe) && !getenv("VORTEXPIPE_KEEP_TMP")) {
      if (asprintf(&cmd, "rm -rf %s", dir) >= 0) {
         system(cmd);
         free(cmd);
      }
   } else if (ok || probe) {
      fprintf(stderr, "vortexpipe: VORTEXPIPE_KEEP_TMP set; kept %s\n", dir);
   }
   return ok;
}

void
vp_free_blob(void *blob)
{
   free(blob);
}
