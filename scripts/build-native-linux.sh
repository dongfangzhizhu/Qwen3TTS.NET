#!/usr/bin/env bash
# 构建原生引擎动态库（Linux x64）。
#
# 产出：artifacts/native/Linux-x86_64/libQwen3TTSNative.so
# 用法：
#   bash scripts/build-native-linux.sh
#   bash scripts/build-native-linux.sh Release "89-real;90-virtual"
#   QTTS_WITH_CUDA=OFF bash scripts/build-native-linux.sh     # 不带 CUDA，仅验证 C ABI 链路
#
# 需要：CMake >= 3.20、gcc/clang、CUDA Toolkit 12.x/13.x（QTTS_WITH_CUDA=ON 时）。
# 备注：CUDA 侧需要与驱动匹配的 Toolkit；只跑本机可用 -DQTTS_CUDA_ARCH=native。
set -euo pipefail

CONFIG="${1:-Release}"
ARCH="${2:-80-real;86-real;89-real;90-virtual}"
WITH_CUDA="${QTTS_WITH_CUDA:-ON}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/native"
BUILD="$ROOT/build/native-linux-$(echo "$CONFIG" | tr '[:upper:]' '[:lower:]')"

echo "==> configure ($CONFIG, CUDA=$WITH_CUDA)"
cmake -S "$SRC" -B "$BUILD" \
      -DCMAKE_BUILD_TYPE="$CONFIG" \
      -DQTTS_WITH_CUDA="$WITH_CUDA" \
      -DQTTS_CUDA_ARCH="$ARCH"

echo "==> build"
cmake --build "$BUILD" -j "$(nproc)"

SO="$ROOT/artifacts/native/Linux-x86_64/libQwen3TTSNative.so"
if [[ ! -f "$SO" ]]; then
    echo "未找到产物: $SO" >&2
    exit 1
fi
echo "==> OK $SO ($(stat -c%s "$SO") bytes)"
