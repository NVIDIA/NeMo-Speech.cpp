// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <string>

#include "model_store.h"

// The model store as the CLI uses it: the index installed next to the executable, notices per
// --quiet, --json and --verbose, and downloads through curl, or through the command that
// NEMO_SPEECH_MODEL_RESOLVER names.
//
// NEMO_SPEECH_MODEL_RESOLVER is a JSON array: a program and its first arguments (the Python
// package sets it to its huggingface_hub transport, nemo_speech_cpp._resolver). The CLI appends
//   fetch --result FILE --repo REPO --revision SHA --filename NAME --output PATH --size N
//         [--range START-END ...] [--progress]
//   resolve --result FILE --role ROLE [--no-encoder] [--progress] --reference=REFERENCE
// fetch downloads an indexed artifact, as curl would (nemo_speech::model_store::FetchRequest);
// resolve resolves a reference that is neither a local path nor in the index for ROLE (an index
// role, "file" or "directory"). FILE does not exist yet: it is in a new directory that only the
// user can use, which the CLI removes afterwards. The command creates FILE, writes the resolved
// path or its error message to it, and exits with 0, with 3 for a missing model, or with another
// code for other errors. A command that does not start leaves no FILE.
nemo_speech::model_store::Options cli_model_options();
std::filesystem::path cli_model_index();

// Whether NEMO_SPEECH_MODEL_RESOLVER is set, and the path its resolve operation returns.
bool model_resolver_configured();
std::filesystem::path resolve_with_model_resolver(
    const std::string& reference, const std::string& role, bool with_encoder = true);

// The program that downloads models: the resolver's, else curl from PATH; empty when neither.
std::filesystem::path model_downloader_executable();
