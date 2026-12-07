#!/usr/bin/env bash
# 用「GCC 14+ 的严格度」扫描所有 C 源文件（只做语法/语义检查，不链接、不需要 GPU）。
#
# 为什么需要它：GCC 14 起把 -Wimplicit-function-declaration / -Wimplicit-int /
# -Wint-conversion / -Wincompatible-pointer-types 从警告**升级为错误**。
# 结果是同一份代码 MSVC 与 GCC 12 都能过，CI 的 ubuntu-latest（GCC 15）却编译失败
# —— 0.2.0 的首次发布就栽在 qtts_pipeline.c 的隐式声明上。本脚本把这类问题
# 在本地几秒内暴露出来，不用等 CI 跑一轮。
#
# 用法：bash scripts/check-strict-c.sh            # 扫描全部
#       bash scripts/check-strict-c.sh engine/src/qtts_pipeline.c   # 只扫指定文件
#
# 注意用 gnu11（与 CMake 的 C_EXTENSIONS=ON 一致）：纯 -std=c11 会隐藏 setenv、
# clock_gettime 等 POSIX 声明，产生假阳性。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC="${CC:-gcc}"

FLAGS=(-std=gnu11 -fsyntax-only
       -I"$ROOT/engine/src" -I"$ROOT/native/include" -I"$ROOT/native/src"
       -Werror=implicit-function-declaration -Werror=implicit-int
       -Werror=int-conversion -Werror=incompatible-pointer-types)

if [ "$#" -gt 0 ]; then
    FILES=("$@")
else
    mapfile -t FILES < <(ls "$ROOT"/engine/src/*.c "$ROOT"/native/src/*.c "$ROOT"/native/tests/*.c 2>/dev/null)
fi

fail=0
for f in "${FILES[@]}"; do
    out=$("$CC" "${FLAGS[@]}" "$f" 2>&1)
    if [ -n "$out" ]; then
        echo "### ${f#"$ROOT"/}"
        # 只关心错误与本脚本关心的隐式声明警告，其余噪音（-Wformat-truncation 等）略过
        echo "$out" | grep -E 'error|implicit declaration' | head -5
        echo "$out" | grep -q 'error' && fail=1
    fi
done

if [ "$fail" -ne 0 ]; then
    echo "FAIL: 存在 GCC 14+ 会直接判错的写法（见上）"
    exit 1
fi
echo "OK: 全部 C 源在严格模式下通过（$((${#FILES[@]})) 个文件）"
