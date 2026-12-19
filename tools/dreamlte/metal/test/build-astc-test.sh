#!/bin/bash
# Build and run the host test of s8mtl_astc.cpp.
#   build-astc-test.sh MESA_SRC MESA_BUILD OUTDIR
set -euo pipefail
m=$(realpath "$1"); b=$(realpath "$2"); out=$(realpath -m "$3"); here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
f=(-w -O1 -I"$m/src" -I"$m/include" -I"$b/src" -I"$m/src/util" -I"$b/src/util/format" -I"$m/src/asahi/layout"
   -DHAVE_STRUCT_TIMESPEC -DHAVE_PTHREAD -DHAVE_ENDIAN_H -DHAVE_SECURE_GETENV -D_GNU_SOURCE -DUTIL_ARCH_LITTLE_ENDIAN=1)
gcc "${f[@]}" -c "$m/src/asahi/layout/layout.c" -o "$out/layout.o"
g++ "${f[@]}" -std=c++20 -c "$m/src/asahi/layout/tiling.cc" -o "$out/tiling.o"
g++ -w -O2 -fno-exceptions -fno-rtti -I"$m/src" "-DS8_ASTC_DECODER=\"$m/src/mesa/main/texcompress_astc.cpp\"" \
	-c "$here/../s8mtl_astc.cpp" -o "$out/astc.o"
g++ "${f[@]}" "$here/astc-test.cpp" "$out"/{layout,tiling,astc}.o "$b/src/util/libmesa_util.a" \
	"$b/src/util/libmesa_util_simd.a" -lm -lz -lzstd -lpthread -o "$out/astc-test"
"$out/astc-test"
