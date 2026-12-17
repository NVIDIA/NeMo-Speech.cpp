#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build SentencePiece as a static archive so its bundled protobuf runtime can
# remain local to the ASR library when ITN and word boosting are enabled. The
# revision and build settings are cmake/sentencepiece.cmake's.
#
#   [PREFIX=DIR] [JOBS=N] scripts/build_sentencepiece_static.sh [WORK_DIR]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${1:-$REPO/.deps/sentencepiece-build}"
PREFIX="${PREFIX:-$REPO/.deps/sentencepiece}"
JOBS="${JOBS:-8}"
JOBS="$(( JOBS < 4 ? JOBS : 4 ))"
# SentencePiece builds in one step of this build, with this parallelism.
export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"

cmake -G Ninja -S "$REPO/cmake/sentencepiece" -B "$WORK"
cmake --build "$WORK"
cmake --install "$WORK" --prefix "$PREFIX"
