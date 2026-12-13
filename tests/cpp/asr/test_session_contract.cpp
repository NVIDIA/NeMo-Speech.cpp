// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <stdexcept>

#include "runtime.h"

using namespace ggml_runtime;

namespace {
struct Increment : Module {
    void define_tensors(Session* s) override {
        s->model_tensor_container->create_tensor_1d("value", GGML_TYPE_F32, 1);
        s->create_state_tensor_1d("state", GGML_TYPE_F32, 1);
    }
    void set_data(Session*) override {}
    TensorBag build_graph(Session* s, TensorBag inputs, TensorContainer* tc) override {
        auto input = inputs.get_tensor(0);
        auto ctx = tc->get_ctx_of_buffer_type(input.buft).ctx;
        auto state = s->state_tensor_container->get_tensor_by_name("state");
        TensorBag out;
        out.add_tensor({ggml_add(ctx, input.tensor, state.tensor), input.buft});
        return out;
    }
};

template <class F>
void
must_fail(F f) {
    try {
        f();
    }
    catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Session accepted an invalid binding");
}
}  // namespace

int
main() {
    Params params;
    params.n_threads = 1;
    BackendManager manager(params);
    Increment graph;
    Session session(manager, &graph, nullptr);
    session.setup();
    auto a = session.make_session_state();
    auto b = session.make_session_state();
    const float delta = 2;
    ggml_backend_tensor_set(
        b.container()->get_tensor_by_name("state").tensor, &delta, 0, sizeof(delta));
    float input = 3, output = -1;
    Session::Input value{"value", GGML_TYPE_F32, &input, {1}};
    std::vector<Session::Output> outputs(2);
    outputs[0].index = outputs[1].index = 0;
    outputs[0].host_buffer = outputs[1].host_buffer = &output;
    outputs[0].nbytes = sizeof(output);
    must_fail([&] { session.run({value}, outputs, &a); });
    if (output != -1)
        throw std::runtime_error("partial readback on validation failure");
    outputs.resize(1);
    DeviceTensor device;
    outputs[0].device_tensor = &device;
    session.run({value}, outputs, &a);
    if (output != 3 || !device.valid())
        throw std::runtime_error("first state failed");
    outputs[0].device_tensor = nullptr;
    input = 5;
    value.persistent = true;
    session.run({value}, outputs, &b);
    if (output != 7 || device.valid())
        throw std::runtime_error("stale graph binding");
    must_fail([&] { session.run({value}, outputs); });
    value.persistent = false;
    session.run({value}, outputs, &a);
    if (output != 5)
        throw std::runtime_error("state did not rebind");
    outputs.push_back(outputs[0]);
    outputs[1].nbytes = 0;
    output = -1;
    must_fail([&] { session.run({value}, outputs, &a); });
    if (output != -1)
        throw std::runtime_error("partial readback on cache hit");
}
