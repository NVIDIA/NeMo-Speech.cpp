# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
include_guard(GLOBAL)

# The pinned SentencePiece, built as a private static archive. This is the only
# recipe: source installs such as `pip install` turn on the option below to build
# it when no installed copy is found (other builds keep failing fast when
# SentencePiece is missing), and scripts/build_sentencepiece_static.sh builds it
# ahead of time for the release archives and images through cmake/sentencepiece/.
option(NEMO_SPEECH_FETCH_SENTENCEPIECE
    "Build the pinned SentencePiece from source when no installed static archive is found" OFF)
set(NEMO_SPEECH_SENTENCEPIECE_COMMIT 31646a467d2051eb904e0b45de3a73e91fe1c1e3)
set(NEMO_SPEECH_SENTENCEPIECE_SHA256
    b4eb17e6bea5c9380ddd79d04d01d6aa5e280be8f3e3cef1f745a80e6d9451ce)

# Defines the nemo_speech_sentencepiece build step once, installs its licenses
# under NEMO_SPEECH_LICENSE_INSTALL_DIR, and returns the archive and include
# paths it produces.
function(nemo_speech_build_sentencepiece out_lib out_include)
    set(prefix "${CMAKE_BINARY_DIR}/_deps/sentencepiece")
    set(source "${prefix}/src/nemo_speech_sentencepiece")
    set(lib "${prefix}/lib/libsentencepiece.a")
    # Only the public header: SentencePiece's source tree also holds a common.h
    # that would shadow llama.cpp's.
    set(include "${prefix}/include")
    if(NOT TARGET nemo_speech_sentencepiece)
        include(ExternalProject)
        set(args
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DSPM_BUILD_TEST=OFF
            -DSPM_ENABLE_SHARED=OFF
            -DSPM_ENABLE_TCMALLOC=OFF)
        if(APPLE)
            list(APPEND args
                "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}"
                "-DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
        endif()
        ExternalProject_Add(nemo_speech_sentencepiece
            URL "https://github.com/google/sentencepiece/archive/${NEMO_SPEECH_SENTENCEPIECE_COMMIT}.tar.gz"
            URL_HASH "SHA256=${NEMO_SPEECH_SENTENCEPIECE_SHA256}"
            DOWNLOAD_EXTRACT_TIMESTAMP ON
            PREFIX "${prefix}"
            CMAKE_ARGS ${args}
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target sentencepiece-static
            INSTALL_COMMAND
                ${CMAKE_COMMAND} -E copy <BINARY_DIR>/src/libsentencepiece.a "${lib}"
            COMMAND
                ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/src/sentencepiece_processor.h
                "${include}/sentencepiece_processor.h"
            BUILD_BYPRODUCTS "${lib}" "${include}/sentencepiece_processor.h"
            USES_TERMINAL_DOWNLOAD ON)
        # The archive also carries the abseil, darts-clone and protobuf-lite code
        # that SentencePiece bundles.
        set(licenses "${NEMO_SPEECH_LICENSE_INSTALL_DIR}/third_party/sentencepiece")
        install(FILES "${source}/LICENSE" DESTINATION "${licenses}")
        install(FILES "${source}/third_party/absl/LICENSE"
            DESTINATION "${licenses}" RENAME absl-LICENSE)
        install(FILES "${source}/third_party/darts_clone/LICENSE"
            DESTINATION "${licenses}" RENAME darts-clone-LICENSE)
        install(FILES "${source}/third_party/protobuf-lite/LICENSE"
            DESTINATION "${licenses}" RENAME protobuf-lite-LICENSE)
    endif()
    set(${out_lib} "${lib}" PARENT_SCOPE)
    set(${out_include} "${include}" PARENT_SCOPE)
endfunction()

function(nemo_speech_link_sentencepiece target)
    # SentencePiece is a core ASR dependency: the RNNT head tokenizes word-boosting
    # phrases with the model's embedded tokenizer (context biasing in
    # rnnt_greedy_decoder.cpp / RnntModel::encode_phrase); the flashlight decoder
    # also encodes OOV boost phrases with it. Prefer a static archive on ELF and
    # Apple platforms so its bundled protobuf symbols stay private.
    if(UNIX AND NOT APPLE)
        set(_NEMO_SPEECH_LIBRARY_SUFFIXES "${CMAKE_FIND_LIBRARY_SUFFIXES}")
        set(CMAKE_FIND_LIBRARY_SUFFIXES ".a")
        find_library(SENTENCEPIECE_STATIC_LIB sentencepiece
            HINTS "${NEMO_SPEECH_DEPENDENCY_PREFIX}/sentencepiece/lib")
        set(CMAKE_FIND_LIBRARY_SUFFIXES "${_NEMO_SPEECH_LIBRARY_SUFFIXES}")
        unset(_NEMO_SPEECH_LIBRARY_SUFFIXES)
    elseif(APPLE)
        # Only the project-built archive: Homebrew's libsentencepiece.a needs its
        # shared abseil, which release archives cannot carry.
        find_library(SENTENCEPIECE_STATIC_LIB libsentencepiece.a
            PATHS "${NEMO_SPEECH_DEPENDENCY_PREFIX}/sentencepiece/lib" NO_DEFAULT_PATH)
    endif()
    if(NOT SENTENCEPIECE_STATIC_LIB AND NEMO_SPEECH_FETCH_SENTENCEPIECE AND NOT WIN32)
        nemo_speech_build_sentencepiece(SENTENCEPIECE_STATIC_LIB SENTENCEPIECE_INCLUDE_DIR)
        add_dependencies(${target} nemo_speech_sentencepiece)
    endif()
    if(SENTENCEPIECE_STATIC_LIB)
        find_path(SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h
            HINTS "${NEMO_SPEECH_DEPENDENCY_PREFIX}/sentencepiece/include")
        if(NOT SENTENCEPIECE_INCLUDE_DIR)
            message(FATAL_ERROR "SentencePiece archive found without sentencepiece_processor.h")
        endif()
        target_include_directories(${target} PRIVATE ${SENTENCEPIECE_INCLUDE_DIR})
        if(APPLE)
            target_link_options(
                ${target} PRIVATE "LINKER:-load_hidden,${SENTENCEPIECE_STATIC_LIB}")
        else()
            target_link_libraries(${target} PRIVATE ${SENTENCEPIECE_STATIC_LIB})
            target_link_options(
                ${target} PRIVATE "LINKER:--exclude-libs,libsentencepiece.a")
        endif()
    elseif(NEMO_SPEECH_WITH_NORM AND UNIX AND NOT APPLE)
        message(FATAL_ERROR
            "normalization requires private static SentencePiece; "
            "run scripts/build_sentencepiece_static.sh")
    else()
        # vcpkg's imported target carries its platform-specific usage requirements.
        find_package(unofficial-sentencepiece CONFIG QUIET)
        if(TARGET unofficial::sentencepiece::sentencepiece)
            target_link_libraries(
                ${target} PRIVATE unofficial::sentencepiece::sentencepiece)
        else()
            find_library(SENTENCEPIECE_LIB sentencepiece REQUIRED)
            find_path(SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
            target_link_libraries(${target} PRIVATE ${SENTENCEPIECE_LIB})
            target_include_directories(${target} PRIVATE ${SENTENCEPIECE_INCLUDE_DIR})
            # When sentencepiece_processor.h includes abseil (upstream since 0.2.1),
            # our objects reference absl::Status directly. System packages (Homebrew)
            # do not propagate that link dependency; add it only when the header
            # needs it.
            file(STRINGS "${SENTENCEPIECE_INCLUDE_DIR}/sentencepiece_processor.h"
                _NEMO_SPEECH_SENTENCEPIECE_ABSL REGEX "#include [<\"](third_party/)?absl/")
            if(_NEMO_SPEECH_SENTENCEPIECE_ABSL)
                find_package(absl CONFIG QUIET)
                if(absl_FOUND)
                    target_link_libraries(${target} PRIVATE absl::status absl::strings)
                else()
                    message(WARNING
                        "sentencepiece_processor.h includes abseil but no abseil CMake package "
                        "was found; linking ${target} may fail")
                endif()
            endif()
            unset(_NEMO_SPEECH_SENTENCEPIECE_ABSL)
        endif()
    endif()
    # SentencePiece (vcpkg) uses absl::flat_hash_map + protobuf internally, but its
    # config target doesn't propagate those link deps. On Windows/vcpkg, add them
    # explicitly; elsewhere SentencePiece links its own deps (apt's -dev package).
    if(WIN32)
        find_package(absl CONFIG QUIET)
        if(absl_FOUND)
            target_link_libraries(${target} PRIVATE
                absl::flat_hash_map absl::flat_hash_set absl::strings absl::str_format absl::hash)
        endif()
        find_package(protobuf CONFIG QUIET)
        if(TARGET protobuf::libprotobuf)
            target_link_libraries(${target} PRIVATE protobuf::libprotobuf)
        endif()
    endif()
endfunction()
