# gfx_v2 on-device front-end kernel — build to .vxbin.
#
# Compiles the setup -> binning front end (setup_k / binning_k) into a Vortex
# KMU kernel image vortexpipe loads at runtime. The toolchain invocation
# mirrors vp_compile.c (the driver's NIR-shader path) and tests/regression/
# common.mk: llvm-vortex clang with +xvortex/+zicond, the XLEN-matched GNU
# sysroot, link32.ld, libvortex2.a, then vxbin.py packages the ELF.
#
# Paths come from the same env the driver uses:
#   VORTEX_HOME    Vortex source tree   (sw/kernel/{scripts,include})
#   VORTEX_BUILD   Vortex build tree    (sw/kernel/libvortex2.a); default $(VORTEX_HOME)/build
#   VORTEX_TOOLDIR llvm-vortex + GNU toolchain + libc/libcrt
# XLEN selects the target ISA (32 -> rv32ima_zfinx/ilp32, 64 -> rv64ima_zdinx/lp64:
# Vortex's FPU computes on the x registers); the driver embeds one image per
# XLEN and loads the device-matched one. The image is built without
# -riscv-vortex-max-regs, so it stays in x0-x31 and runs on every register
# count a device has.

XLEN          ?= 32
VORTEX_HOME   ?= $(HOME)/dev/vortex_v3/prism_v3
VORTEX_BUILD  ?= $(VORTEX_HOME)/build
VORTEX_TOOLDIR?= $(HOME)/vortex_rtu_tools

# Artifact directory. Defaults to in-tree (standalone `make`); the meson
# custom_target passes OUTDIR=<build dir> for an out-of-tree build.
OUTDIR        ?= .

TARGET   := riscv$(XLEN)-unknown-elf
GNU_DIR  := riscv$(XLEN)-gnu-toolchain
ifeq ($(XLEN),64)
MARCH    := rv64ima_zdinx
MABI     := lp64
else
MARCH    := rv32ima_zfinx
MABI     := ilp32
endif
LINKER   := link$(XLEN).ld
LIBC     := libc$(XLEN)
LIBCRT   := libcrt$(XLEN)
CRT_A    := libclang_rt.builtins-riscv$(XLEN).a

CLANG    := $(VORTEX_TOOLDIR)/llvm-vortex/bin/clang
OBJCOPY  := $(VORTEX_TOOLDIR)/llvm-vortex/bin/llvm-objcopy

# -ffp-contract=off keeps the device setup math bit-faithful to the host
# Binning() oracle the front end was validated against.
#
# -vortex-divergence-max-bbs raises the divergence pass's basic-block budget.
# The fused nine-stage front end exceeds the default, and past it the pass
# silently skips StructurizeCFG + split/join and miscompiles divergent control
# flow instead of failing: a per-thread primitive store is dropped, so a draw
# keeps only the triangle its first thread emitted. The shader path
# (vp_compile.c) and libgfx_sw raise it for the same reason.
VX_CFLAGS := --target=$(TARGET) \
  --sysroot=$(VORTEX_TOOLDIR)/$(GNU_DIR)/$(TARGET) \
  --gcc-toolchain=$(VORTEX_TOOLDIR)/$(GNU_DIR) \
  -march=$(MARCH) -mabi=$(MABI) \
  -Xclang -target-feature -Xclang +xvortex \
  -Xclang -target-feature -Xclang +zicond \
  -mllvm -disable-loop-idiom-all \
  -mllvm -vortex-divergence-max-bbs=65536 \
  -Wno-unused-command-line-argument -Wno-override-module \
  -O3 -mcmodel=medany -nostartfiles -nostdlib -fuse-ld=lld \
  -fno-rtti -fno-exceptions -fdata-sections -ffunction-sections -ffp-contract=off \
  -D__VORTEX__ -DNDEBUG \
  -I. -I$(VORTEX_HOME)/sw/gfx -I$(VORTEX_HOME)/sw/kernel/include \
  -I$(VORTEX_HOME)/sw/common -I$(VORTEX_BUILD)/sw -I$(VORTEX_BUILD)/hw \
  -I$(VORTEX_HOME)/third_party

# The pass-end multisample resolve reuses the software merger's box filter, so
# the kernel pulls in gfx_sw.h. That header refuses to compile without this
# define, as a reminder that its merge inlines a large divergent CFG and needs a
# raised divergence-block guard -- which the flags above already carry, at a
# bound well past what this kernel adds.
VX_CFLAGS += -DGFX_SW_DIVERGENCE_OK

# gfx_v2 §6.4: link the front end at a distinct base (0x80200000) so it
# co-resides with the per-draw fragment-shader module (linked at the default
# 0x80000000 by vp_compile). Both stay loaded, letting one CP command batch
# sequence setup/binning then the FS with no host module swap. The 2 MB gap
# is well clear of the small FS image; device buffers allocate far below
# (VX_MEM_USER_BASE_ADDR), so the two code images never overlap.
STARTUP_ADDR  ?= 0x80200000

VX_LDFLAGS := -Wl,-Bstatic,--gc-sections,-T,$(VORTEX_HOME)/sw/kernel/scripts/$(LINKER),--defsym=STARTUP_ADDR=$(STARTUP_ADDR) \
  $(VORTEX_BUILD)/sw/kernel/libvortex2.a \
  -L$(VORTEX_TOOLDIR)/$(LIBC)/lib -lm -lc \
  $(VORTEX_TOOLDIR)/$(LIBCRT)/lib/baremetal/$(CRT_A)

all: $(OUTDIR)/gfx_frontend$(XLEN).vxbin

# A failed compile must not leave the previous image looking current.
.DELETE_ON_ERROR:

# Kernel sources are owned by the Vortex SDK (sw/gfx + sw/common), not copied
# here — this driver compiles them, the SDK is the single source of truth. The
# compiler records every header it reads, so an edit to any of them rebuilds
# the image.
DEPFILE := $(OUTDIR)/gfx_frontend$(XLEN).d

# The trees, toolchain and flags the image is built from. Times alone cannot
# tell an image built from another tree: a different VORTEX_HOME holds its own
# copies of the headers, which may be older than the image. The configuration
# is recorded beside the image and rewritten whenever it changes, which makes
# the image out of date.
CONFIG_FILE  := $(OUTDIR)/gfx_frontend$(XLEN).config
BUILD_CONFIG := $(VORTEX_HOME) $(VORTEX_BUILD) $(VORTEX_TOOLDIR) $(STARTUP_ADDR) $(VX_CFLAGS) $(VX_LDFLAGS)
ifneq ($(BUILD_CONFIG),$(shell cat $(CONFIG_FILE) 2>/dev/null))
$(shell mkdir -p $(OUTDIR) && echo '$(BUILD_CONFIG)' > $(CONFIG_FILE))
endif

$(OUTDIR)/gfx_frontend$(XLEN).elf: gfx_frontend_kernel.cpp Makefile $(CONFIG_FILE) \
                                   $(VORTEX_BUILD)/sw/kernel/libvortex2.a
	$(CLANG) $(VX_CFLAGS) -MMD -MP -MF $(DEPFILE) -MT $@ gfx_frontend_kernel.cpp $(VX_LDFLAGS) -o $@

-include $(DEPFILE)

$(OUTDIR)/gfx_frontend$(XLEN).vxbin: $(OUTDIR)/gfx_frontend$(XLEN).elf
	OBJCOPY=$(OBJCOPY) python3 $(VORTEX_HOME)/sw/kernel/scripts/vxbin.py $< $@

clean:
	rm -f $(OUTDIR)/gfx_frontend*.elf $(OUTDIR)/gfx_frontend*.vxbin $(OUTDIR)/gfx_frontend*.d \
	  $(OUTDIR)/gfx_frontend*.config
	rm -rf $(OUTDIR)/gfx_frontend_check

# check: the image builds, is then up to date, and is out of date for the same
# sources reached through another VORTEX_HOME path -- a copy of the image under
# gfx_frontend_check/ is asked, so the image itself stays current.
CHECK_DIR := $(OUTDIR)/gfx_frontend_check
check: all
	@mkdir -p $(CHECK_DIR)
	@cp -p $(OUTDIR)/gfx_frontend$(XLEN).* $(CHECK_DIR)/
	@ln -sfn $(VORTEX_HOME) $(CHECK_DIR)/home
	@$(MAKE) -s -q all OUTDIR=$(CHECK_DIR) || \
	  { echo "FAILED: the image is out of date right after its build"; exit 1; }
	@if $(MAKE) -s -q all OUTDIR=$(CHECK_DIR) VORTEX_HOME=$(CHECK_DIR)/home; then \
	  echo "FAILED: an image built from $(VORTEX_HOME) counts as current for $(CHECK_DIR)/home"; \
	  exit 1; fi
	@echo "PASSED: the image rebuilds when VORTEX_HOME changes"

.PHONY: all clean check
