CC      ?= cc
# _GNU_SOURCE exposes clock_gettime/CLOCK_MONOTONIC, aligned_alloc, etc. on glibc
# (macOS libc exposes them unconditionally, but Linux needs the feature-test macro).
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -ffast-math -D_GNU_SOURCE
LDFLAGS ?=
LDLIBS  ?= -lm -lpthread

UNAME   := $(shell uname 2>/dev/null)
UNAME_M := $(shell uname -m 2>/dev/null)

# ARM (Apple Silicon, AWS Graviton, etc.):
#  +dotprod (SDOT) baseline — required for the W8A8 micro-kernel (Apple M1+,
#                              Graviton 2+, all armv8.2-a cores with dotprod).
#  +i8mm   (SMMLA) opt-in   — 2×2 int8 matrix MAC; ~1.3× on top of SDOT at
#                              these shapes. Apple M2+, Graviton 3+, Neoverse V1+.
# Detected on macOS via sysctl and on Linux via /proc/cpuinfo. Missing → SDOT.
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
    ARM_ARCH := armv8.2-a+fp16+dotprod
    HAS_I8MM :=
    ifeq ($(UNAME),Darwin)
        ifeq ($(shell sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null),1)
            HAS_I8MM := 1
        endif
    endif
    ifeq ($(UNAME),Linux)
        ifneq (,$(shell grep -m1 i8mm /proc/cpuinfo 2>/dev/null))
            HAS_I8MM := 1
        endif
    endif
    ifdef HAS_I8MM
        ARM_ARCH := $(ARM_ARCH)+i8mm
    endif
    CFLAGS += -march=$(ARM_ARCH)
endif

# x86-64:
#  • AVX2+FMA (Haswell 2013+)     — fp32 kernel + int8 widen+madd kernel.
#  • AVX-VNNI / AVX-512 VNNI       — true int8 dot-product (32 MACs/instr),
#                                    x86 counterpart to SMMLA. Alder Lake+ /
#                                    Ice Lake+ / Zen 4+.
# Detected via /proc/cpuinfo on Linux; unconditional on macOS x86 (Haswell+
# since 2013, VNNI never). Users on pre-Haswell hosts can override CFLAGS.
ifneq (,$(filter x86_64 amd64,$(UNAME_M)))
    ifeq ($(UNAME),Linux)
        ifneq (,$(shell grep -m1 -E ' (avx2|fma)' /proc/cpuinfo 2>/dev/null))
            CFLAGS += -mavx2 -mfma
        endif
        ifneq (,$(shell grep -m1 -E ' (avx_vnni|avx512_vnni)' /proc/cpuinfo 2>/dev/null))
            CFLAGS += -mavxvnni
        endif
    endif
    # macOS x86 hosts are always Haswell+ (AVX2 since 2013). VNNI not available.
    ifeq ($(UNAME),Darwin)
        CFLAGS += -mavx2 -mfma
    endif
endif

vm_detect: main.o wav2vec_vm.o sgemm.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.c wav2vec_vm.h sgemm.h
	$(CC) $(CFLAGS) -c $< -o $@

# Optional diagnostics/bench binaries. Not built by default — `make tools`.
tools: test_sgemm test_concurrent bench_concurrent

test_sgemm: test_sgemm.c sgemm.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test_concurrent: test_concurrent.c wav2vec_vm.o sgemm.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

bench_concurrent: bench_concurrent.c wav2vec_vm.o sgemm.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

clean:
	rm -f *.o vm_detect test_sgemm test_concurrent bench_concurrent

.PHONY: clean tools
