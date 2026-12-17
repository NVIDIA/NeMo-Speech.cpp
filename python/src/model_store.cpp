// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The native model store (src/model_store) for nemo_speech_cpp.hub: the index, model selection
// and the cache shared with the CLI. hub passes its huggingface_hub transport in as `fetch`.
// Private: the API is nemo_speech_cpp.hub.
#include "model_store.h"

#include <nanobind/stl/string.h>

#include <exception>
#include <filesystem>
#include <optional>
#include <string>

#include "common.h"
#include "gguf_header.h"

namespace nemo_speech_py {

namespace {
namespace fs = std::filesystem;
namespace store = nemo_speech::model_store;

// hub.ModelNotFoundError, looked up on use: hub imports this module.
[[noreturn]] void
raise_model_not_found(const char* message) {
    nb::object error = nb::module_::import_("nemo_speech_cpp.hub").attr("ModelNotFoundError");
    PyErr_SetString(error.ptr(), message);
    throw nb::python_error();
}

// Runs a model-store call without the GIL. Its errors become hub.ModelNotFoundError, an invalid
// index ValueError; an exception that `fetch` raised propagates unchanged.
template <class Call>
auto
unlocked(Call&& call) {
    try {
        nb::gil_scoped_release release;
        return call();
    }
    catch (nb::python_error&) {
        throw;
    }
    catch (const store::InvalidIndexError& error) {
        throw nb::value_error(error.what());
    }
    catch (const std::exception& error) {
        raise_model_not_found(error.what());
    }
}

// `fetch(repo, revision, filename, output, ranges, size)` as the store's Fetch; None: no
// downloads. `fetch` outlives the options: they live for one call that it is an argument of.
store::Options
options(const std::string& index, const nb::object& fetch, bool notices) {
    store::Options result;
    result.index = fs::u8path(index);
    result.notices = notices;
    if (!fetch.is_none())
        result.fetch = [&fetch](const store::FetchRequest& request) {
            nb::gil_scoped_acquire gil;
            nb::list ranges;
            for (const auto& range : request.ranges)
                ranges.append(nb::make_tuple(range.start, range.end));
            fetch(
                request.repo, request.revision, request.filename, request.output.u8string(), ranges,
                request.size);
        };
    return result;
}

}  // namespace

void
bind_model_store(nb::module_& m) {
    nb::dict roles;  // role -> whether it is a directory
    for (const char* role : store::kRoles) roles[role] = store::is_directory_role(role);
    m.attr("_model_roles") = roles;

    m.def("_model_index_path", [](const std::string& prefix) {
        return store::index_path(fs::u8path(prefix)).u8string();
    });
    m.def("_model_cache_root", [] {
        return unlocked([] { return store::cache_root().u8string(); });
    });
    m.def(
        "_model_resolve",
        [](const std::string& index, const std::string& reference, const std::string& role,
           bool with_encoder, const nb::object& fetch, bool notices) -> nb::object {
            const store::Options store_options = options(index, fetch, notices);
            const std::optional<fs::path> path = unlocked([&] {
                return store::resolve(
                    reference, role, store::is_directory_role(role), with_encoder, role + " model",
                    store_options);
            });
            return path ? nb::cast(path->u8string()) : nb::none();
        },
        nb::arg("index"), nb::arg("reference"), nb::arg("role"), nb::arg("with_encoder"),
        nb::arg("fetch").none(), nb::arg("notices"),
        "The path of a local or indexed model reference (installed), or None.");
    m.def(
        "_model_pull",
        [](const std::string& index, const std::string& reference, const nb::object& fetch,
           bool notices) {
            const store::Options store_options = options(index, fetch, notices);
            const auto artifacts = unlocked([&] { return store::pull(reference, store_options); });
            nb::list result;
            for (const auto& artifact : artifacts)
                result.append(nb::make_tuple(
                    artifact.repo, artifact.role, artifact.revision, artifact.path.u8string(),
                    artifact.cached));
            return result;
        },
        nb::arg("index"), nb::arg("reference"), nb::arg("fetch").none(), nb::arg("notices"),
        "(repo, role, revision, path, cached) of each artifact of an indexed model and its "
        "companions, installed.");
    m.def("_model_index_json", [](const std::string& index) {
        return unlocked([&] { return store::models_json(fs::u8path(index)); });
    });
    m.def("_salm_encoder_file", [](const std::string& decoder) {
        nb::gil_scoped_release release;
        return ggml_runtime::salm_encoder_file(ggml_runtime::GgufHeader(decoder));
    });
}

}  // namespace nemo_speech_py
