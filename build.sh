#!/usr/bin/env bash
# 编译 C 热路径内核 libfastsynth.so（失败也不影响运行：会退回纯 Python/NumPy 路径）
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fno-math-errno -fPIC -shared -o libfastsynth.so fastsynth.c -lm
echo "built: $(pwd)/libfastsynth.so"
