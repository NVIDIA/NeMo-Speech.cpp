# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds the SentencePiece of ../sentencepiece.cmake on its own and installs it as
# a dependency prefix (NEMO_SPEECH_DEPENDENCY_PREFIX/sentencepiece): lib/, include/
# and the licenses. scripts/build_sentencepiece_static.sh runs it.
cmake_minimum_required(VERSION 3.26)
project(sentencepiece_static LANGUAGES C CXX)

set(NEMO_SPEECH_LICENSE_INSTALL_DIR share/licenses/nemo-speech)
include("${CMAKE_CURRENT_LIST_DIR}/../sentencepiece.cmake")
nemo_speech_build_sentencepiece(lib include)
install(FILES "${lib}" DESTINATION lib)
install(FILES "${include}/sentencepiece_processor.h" DESTINATION include)
