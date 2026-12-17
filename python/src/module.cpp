// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo_speech_cpp._core: the extension module. Each component is bound only when the library
// was built with it; `components` lists what is present.
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <atomic>

#include "common.h"
#include "device_name.h"
#include "nemo_speech/runtime.h"
#include "parameter_parser.h"

#ifndef NEMO_SPEECH_VERSION_STR
#define NEMO_SPEECH_VERSION_STR "0.0.0"
#endif

namespace nemo_speech_py {

namespace {
// The exception classes live in Python (nemo_speech_cpp/errors.py) so they can subclass the
// matching builtins. Looked up on first use, not at module init: stub generation imports _core
// outside its package. Threads of free-threaded Python can race to the first lookup; the first
// published reference wins and the others drop theirs. Kept for the process lifetime.
PyObject*
error_class(int status) {
    static std::atomic<PyObject*> classes[7] = {};
    const int index = (status >= kInvalidArgument && status <= kUnavailable) ? status : kRuntime;
    PyObject* cls = classes[index].load(std::memory_order_acquire);
    if (!cls) {
        static const char* const names[7] = {
            "NemoSpeechError", "InvalidArgumentError",   "OutOfMemoryError", "NemoSpeechError",
            "CancelledError",  "ResourceExhaustedError", "UnavailableError"};
        nb::object errors = nb::module_::import_("nemo_speech_cpp.errors");
        PyObject* found = nb::object(errors.attr(names[index])).release().ptr();
        if (classes[index].compare_exchange_strong(cls, found, std::memory_order_acq_rel)) {
            cls = found;
        } else {
            Py_DECREF(found);  // another thread published first; `cls` holds its class
        }
    }
    return cls;
}
}  // namespace

void
raise_status(int status, const std::string& message) {
    PyErr_SetString(error_class(status), message.empty() ? "nemo-speech error" : message.c_str());
    throw nb::python_error();
}

}  // namespace nemo_speech_py

NB_MODULE(_core, m) {
    using namespace nemo_speech_py;
    m.doc() = "Low-level bindings of the NeMo-Speech.cpp C ABI. Use the nemo_speech_cpp package.";
    m.attr("__version__") = NEMO_SPEECH_VERSION_STR;
    bind_model_store(m);
    std::vector<std::string> components;
#if defined(NEMO_SPEECH_PY_ASR)
    bind_audio(m);
    bind_asr(m);
    bind_diar(m);
    components.insert(components.end(), {"asr", "diarization", "audio"});
#endif
#if defined(NEMO_SPEECH_PY_TTS)
    bind_tts(m);
    components.push_back("tts");
#endif
#if defined(NEMO_SPEECH_PY_NMT)
    bind_nmt(m);
    components.push_back("nmt");
#endif
#if defined(NEMO_SPEECH_PY_S2S)
    bind_s2s(m);
    components.push_back("voicechat");
#endif
    m.attr("components") = components;

    // Process-wide runtime queries; every C library exports them.
    m.def(
        "build_info", [] { return std::string(nemo_speech_build_info()); },
        "JSON: version, components, ggml backends and optional features of this build.");
    m.def(
        "devices",
        [] {
            nb::list out;
            for (size_t i = 0, n = nemo_speech_device_count(); i < n; ++i) {
                nemo_speech_device_info info{};
                info.size = sizeof(info);
                if (!nemo_speech_device_get_info(i, &info))
                    continue;
                static const char* const types[] = {"cpu", "gpu", "igpu", "accel"};
                const int t = static_cast<int>(info.type);
                nb::dict d;
                d["name"] = str_or_empty(info.name);
                d["description"] = str_or_empty(info.description);
                d["type"] = (t >= 0 && t < 4) ? types[t] : "unknown";
                d["gpu_index"] = info.gpu_index;
                d["memory_free"] = info.memory_free;
                d["memory_total"] = info.memory_total;
                out.append(d);
            }
            return out;
        },
        "Compute devices; pass a device's gpu_index as the device to select it (-1 = CPU).");
    m.def(
        "_parse_device",
        [](const std::string& name) { return nemo_speech::runtime::parse_device(name, "device"); },
        nb::arg("name"), "The GPU index of a device name, as the CLI's --device (-1 = CPU).");
    m.def(
        "_config_file_values",
        [](const std::string& path, const std::string& section) {
            std::vector<nemo_speech::common::ConfigFileEntry> entries;
            try {
                entries = nemo_speech::common::ReadConfigFile(path, {section});
            }
            catch (const std::exception& error) {
                raise_status(kInvalidArgument, error.what());
            }
            nb::dict values;
            for (const auto& entry : entries) values[entry.key.c_str()] = entry.value;
            return values;
        },
        nb::arg("path"), nb::arg("section"),
        "The keys a CLI/server config file sets under `section` ({'asr.model.path': ...}), read "
        "as the C libraries read their config_file.");
}
