# neve-decode-c: clean-room C decoder for Neve ERA5 files.
#
#   make BUILD=/some/build/dir            library, CLI and self-test
#   make BUILD=... test                   self-test (hash vectors, JSON, fixtures)
#   make BUILD=... asan                   the same with -fsanitize=address,undefined in BUILD/asan
#   make THREADS=0                        no pthreads
#   make ZSTD_PREFIX=/opt/zstd            where libzstd lives (default: Homebrew's, if any)
#
# Bit-exact output needs IEEE double arithmetic without FMA contraction:
# -ffp-contract=off is required (clang and gcc contract a*b+c by default on some
# targets) and -ffast-math must never be used.

BUILD ?= build
O ?= $(BUILD)
CC ?= cc
THREADS ?= 1
OPT ?= -O3
ZSTD_PREFIX ?= $(shell brew --prefix zstd 2>/dev/null)

CFLAGS_BASE = -std=c99 -Wall -Wextra -pedantic -ffp-contract=off -fno-fast-math
CPPFLAGS_ZSTD = $(if $(ZSTD_PREFIX),-I$(ZSTD_PREFIX)/include)
LDFLAGS_ZSTD = $(if $(ZSTD_PREFIX),-L$(ZSTD_PREFIX)/lib)
ifeq ($(THREADS),1)
  THREAD_FLAGS = -DND_THREADS -pthread
endif

CFLAGS ?= $(OPT) -g
ALL_CFLAGS = $(CFLAGS_BASE) $(CFLAGS) $(THREAD_FLAGS) $(CPPFLAGS_ZSTD) $(EXTRA_CFLAGS)
LIBS = $(LDFLAGS_ZSTD) -lzstd -lm $(THREAD_FLAGS)

LIB_SRC = src/nd_hash.c src/nd_json.c src/nd_blob.c src/nd_hier.c src/nd_ctx.c src/nd_pack.c
LIB_OBJ = $(LIB_SRC:src/%.c=$(O)/obj/%.o)
HDRS = src/neve_decode.h src/nd_internal.h src/nd_hash.h src/nd_json.h

.PHONY: all test asan clean

all: $(O)/libnevedecode.a $(O)/neve-decode-c $(O)/nd_selftest

$(O)/obj/%.o: src/%.c $(HDRS)
	@mkdir -p $(O)/obj
	$(CC) $(ALL_CFLAGS) -c $< -o $@

$(O)/libnevedecode.a: $(LIB_OBJ)
	rm -f $@
	ar rcs $@ $(LIB_OBJ)

$(O)/neve-decode-c: $(O)/obj/nd_cli.o $(O)/libnevedecode.a
	$(CC) $(ALL_CFLAGS) $^ -o $@ $(LIBS)

$(O)/nd_selftest: tests/nd_selftest.c $(O)/libnevedecode.a $(HDRS)
	$(CC) $(ALL_CFLAGS) tests/nd_selftest.c $(O)/libnevedecode.a -o $@ $(LIBS)

test: $(O)/nd_selftest
	$(O)/nd_selftest ../../rust/neve-decode/tests/fixtures

asan:
	$(MAKE) O=$(O)/asan OPT=-O1 EXTRA_CFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined" all

clean:
	rm -rf $(O)/obj $(O)/asan $(O)/libnevedecode.a $(O)/neve-decode-c $(O)/nd_selftest
