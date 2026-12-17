// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Shared helpers of the nanobind bindings over the C ABI.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nemo_speech_py {

namespace nb = nanobind;

// Every C ABI family uses the same values for the codes they share.
enum Status : int {
    kOk = 0,
    kInvalidArgument = 1,
    kOutOfMemory = 2,
    kRuntime = 3,
    kCancelled = 4,
    kResourceExhausted = 5,
    kUnavailable = 6,
};

// Raises the nemo_speech_cpp.errors exception for a failed status.
[[noreturn]] void raise_status(int status, const std::string& message);

// Raise when `status` is not OK; `last_error` is read only on failure (it is thread-local and
// must be read on the calling thread, before any other call of that family).
template <class S>
inline void
check(S status, const char* (*last_error)()) {
    if (static_cast<int>(status) != kOk)
        raise_status(static_cast<int>(status), last_error ? last_error() : "");
}

inline std::string
str_or_empty(const char* s) {
    return s ? std::string(s) : std::string();
}

// The status of a C call and, when it failed, the engine's error message.
struct Outcome {
    int status = kOk;
    std::string message;
    void raise_if_failed() const {
        if (status != kOk)
            raise_status(status, message);
    }
};

// Runs `f` (C calls returning a status) without the GIL. The error message is read right after
// the failing call, on this thread: `last_error` is thread-local.
template <class F>
Outcome
call_released(F&& f, const char* (*last_error)()) {
    Outcome outcome;
    nb::gil_scoped_release release;
    outcome.status = static_cast<int>(f());
    if (outcome.status != kOk)
        outcome.message = str_or_empty(last_error());
    return outcome;
}

// call_released(), raising on failure.
template <class F>
void
run(F&& f, const char* (*last_error)()) {
    call_released(std::forward<F>(f), last_error).raise_if_failed();
}

// A C handle released with `close`, owned from the moment its open call returns.
template <class T>
using Owned = std::unique_ptr<T, void (*)(T*)>;

// Runs `open(T**)` without the GIL and owns the handle it creates.
template <class T, class F>
Owned<T>
open_handle(F&& open, void (*close)(T*), const char* (*last_error)()) {
    T* handle = nullptr;
    run([&] { return open(&handle); }, last_error);
    return Owned<T>(handle, close);
}

// ---- Engine lifetime ----
//
// An engine (recognizer, synthesizer, translator, diarizer, VoiceChat) holds a model, often in
// GPU memory, that close() frees at once, whatever Python references remain. Each call on it runs
// as a Use, counted in flight. close() refuses new calls (they raise InvalidArgumentError
// "<engine> is closed", as calls on a closed stream do), waits for the calls in flight, closes
// what the engine opened (streams, diarization jobs, conversations), then destroys the engine.

class Lifetime;

// Marks this thread as running a Python callback (ASR on_text, the TTS PCM sink) of a call on an
// engine. That call waits for the callback, so the engine's close() from the callback would wait
// for itself: it raises instead.
class CallbackScope {
   public:
    explicit CallbackScope(const Lifetime* engine) : engine_(engine), outer_(top()) {
        top() = this;
    }
    ~CallbackScope() { top() = outer_; }
    CallbackScope(const CallbackScope&) = delete;
    CallbackScope& operator=(const CallbackScope&) = delete;

    static bool active(const Lifetime* engine) {
        for (const CallbackScope* scope = top(); scope; scope = scope->outer_)
            if (scope->engine_ == engine)
                return true;
        return false;
    }

   private:
    static const CallbackScope*& top() {
        thread_local const CallbackScope* scope = nullptr;
        return scope;
    }
    const Lifetime* engine_;
    const CallbackScope* outer_;
};

// What an engine opened that points into it: closed by the engine's close() before the engine.
class Dependent {
   public:
    // Without the GIL; waits for the dependent's own call in flight.
    virtual void close_released() = 0;

   protected:
    ~Dependent() = default;
};

// The state an engine shares with its dependents, which outlive it as Python objects.
class Lifetime {
   public:
    explicit Lifetime(const char* name) : name_(name), closed_message_(name_ + " is closed") {}
    Lifetime(const Lifetime&) = delete;
    Lifetime& operator=(const Lifetime&) = delete;

    const std::string& name() const { return name_; }
    const std::string& closed_message() const { return closed_message_; }

    // Counts a call in flight; false once close has begun. Takes the mutex only briefly, so
    // callers may hold the GIL.
    bool enter() {
        std::lock_guard<std::mutex> lock(mu_);
        if (state_ != State::kOpen)
            return false;
        ++calls_;
        return true;
    }
    void leave() {
        std::lock_guard<std::mutex> lock(mu_);
        if (--calls_ == 0)
            changed_.notify_all();
    }
    // True once close has begun.
    bool closed() const {
        std::lock_guard<std::mutex> lock(mu_);
        return state_ != State::kOpen;
    }

    // Called by an engine call in flight (the one that opened `d`): close_released() has not
    // passed its wait for the calls in flight, so it closes `d`.
    void add(Dependent* d) {
        std::lock_guard<std::mutex> lock(dependents_mu_);
        dependents_.push_back(d);
    }
    void remove(Dependent* d) {
        std::lock_guard<std::mutex> lock(dependents_mu_);
        dependents_.erase(
            std::remove(dependents_.begin(), dependents_.end(), d), dependents_.end());
    }

    // Without the GIL: refuse new calls, wait for those in flight, close the dependents, then
    // `destroy()` the engine. A second close returns once the first is done.
    template <class F>
    void close_released(F&& destroy) {
        std::unique_lock<std::mutex> lock(mu_);
        if (state_ != State::kOpen) {
            changed_.wait(lock, [&] { return state_ == State::kClosed; });
            return;
        }
        state_ = State::kClosing;
        changed_.wait(lock, [&] { return calls_ == 0; });
        lock.unlock();
        {
            // No call is in flight and none can start, so no dependent is added from here on. A
            // dependent being destroyed waits in remove() until this loop is done with it.
            std::lock_guard<std::mutex> dependents(dependents_mu_);
            for (Dependent* d : dependents_) d->close_released();
            dependents_.clear();
        }
        destroy();
        lock.lock();
        state_ = State::kClosed;
        changed_.notify_all();
    }

   private:
    enum class State { kOpen, kClosing, kClosed };

    const std::string name_;
    const std::string closed_message_;
    mutable std::mutex mu_;
    std::condition_variable changed_;  // calls_ reached 0, or state_ became kClosed
    State state_ = State::kOpen;
    size_t calls_ = 0;
    std::mutex dependents_mu_;
    std::vector<Dependent*> dependents_;
};

// A call in flight on an engine, or false once close has begun; never raises, so it can be made
// without the GIL.
class Entered {
   public:
    explicit Entered(Lifetime& engine) : engine_(engine.enter() ? &engine : nullptr) {}
    ~Entered() {
        if (engine_)
            engine_->leave();
    }
    Entered(const Entered&) = delete;
    Entered& operator=(const Entered&) = delete;
    explicit operator bool() const { return engine_ != nullptr; }

   private:
    Lifetime* engine_;
};

// A call in flight on an engine, from construction to destruction; raises the closed error
// (with the GIL) once close has begun.
class EngineCall {
   public:
    EngineCall(const EngineCall&) = delete;
    EngineCall& operator=(const EngineCall&) = delete;
    const std::shared_ptr<Lifetime>& lifetime() const { return lifetime_; }

   protected:
    explicit EngineCall(const std::shared_ptr<Lifetime>& lifetime) : lifetime_(lifetime) {
        if (!lifetime_->enter())
            raise_status(kInvalidArgument, lifetime_->closed_message());
    }
    ~EngineCall() { lifetime_->leave(); }

   private:
    const std::shared_ptr<Lifetime>& lifetime_;  // the engine's, which outlives its calls
};

// An engine's C handle (destroyed without the GIL: destroying joins backend threads) and its
// Lifetime. Every use of the handle goes through use(), run() or call().
template <class T>
class Engine {
   public:
    // `name` names the engine in errors: "recognizer" gives "recognizer is closed".
    Engine(const char* name, const char* (*last_error)())
        : lifetime_(std::make_shared<Lifetime>(name)), last_error_(last_error) {}
    ~Engine() {
        nb::gil_scoped_release release;
        close_released();
    }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Runs `create(T**)` without the GIL and owns the engine it makes; once, in the constructor.
    template <class F>
    void create(F&& create, void (*destroy)(T*)) {
        handle_ = open_handle(std::forward<F>(create), destroy, last_error_);
    }

    class Use : public EngineCall {
       public:
        explicit Use(const Engine& engine) : EngineCall(engine.lifetime_), engine_(engine) {}
        T* get() const { return engine_.handle_.get(); }

       private:
        const Engine& engine_;
    };
    // With the GIL: the engine stays open while the returned Use lives.
    Use use() const { return Use(*this); }

    // `f(T*)` returns a status; runs without the GIL. call() returns the outcome, run() raises.
    template <class F>
    Outcome call(F&& f) const {
        Use use(*this);
        return call_released([&] { return f(use.get()); }, last_error_);
    }
    template <class F>
    void run(F&& f) const {
        call(std::forward<F>(f)).raise_if_failed();
    }

    // For callbacks: CallbackScope marks a thread with this.
    const Lifetime* lifetime() const { return lifetime_.get(); }
    bool closed() const { return lifetime_->closed(); }
    // With the GIL; returns once the engine and its dependents are freed.
    void close() {
        if (CallbackScope::active(lifetime_.get()))
            raise_status(
                kRuntime, "cannot close the " + lifetime_->name() +
                              " in a callback of its own call, which waits for the callback; "
                              "close it once the call has returned");
        nb::gil_scoped_release release;
        close_released();
    }

   private:
    void close_released() {
        lifetime_->close_released([this] { handle_.reset(); });
    }

    const std::shared_ptr<Lifetime> lifetime_;
    const char* (*last_error_)();
    Owned<T> handle_{nullptr, nullptr};
};

// A stream, diarization job or conversation: an engine's dependent, which one thread drives at a
// time and which is closed once, by itself or by its engine's close(). Calls run without the GIL
// under a mutex, so concurrent calls from free-threaded Python serialize instead of racing, and
// fail once it or its engine is closed. Each call is also one of the engine's calls in flight.
template <class T>
class Exclusive final : public Dependent {
   public:
    // Within `opened_by`, the engine call that opened `handle`: the engine's close() then cannot
    // miss it.
    Exclusive(
        Owned<T> handle, const char* (*last_error)(), const char* closed_message,
        const EngineCall& opened_by)
        : engine_(opened_by.lifetime()), handle_(std::move(handle)), last_error_(last_error),
          closed_message_(closed_message) {
        engine_->add(this);
    }
    ~Exclusive() {
        // remove() waits while the engine's close() closes its dependents: not with the GIL.
        nb::gil_scoped_release release;
        close_released();
        engine_->remove(this);
    }
    Exclusive(const Exclusive&) = delete;
    Exclusive& operator=(const Exclusive&) = delete;

    // `f(T*)` returns a status; raises on failure.
    template <class F>
    void run(F&& f) {
        Outcome outcome;
        {
            nb::gil_scoped_release release;
            // Entered before mu_ and left after it: the engine's close() waits for this call and
            // then takes mu_ to close this dependent.
            const Entered call(*engine_);
            std::lock_guard<std::mutex> lock(mu_);
            if (!call || !handle_) {
                outcome = {kInvalidArgument, closed_message_};
            } else {
                outcome.status = static_cast<int>(f(handle_.get()));
                if (outcome.status != kOk)
                    outcome.message = str_or_empty(last_error_());
            }
        }
        outcome.raise_if_failed();
    }
    void close() {
        nb::gil_scoped_release release;
        close_released();
    }
    void close_released() override {
        std::lock_guard<std::mutex> lock(mu_);
        handle_.reset();
        closed_ = true;
    }
    // Without the lock: a call in flight holds it, and its callback may need the GIL.
    bool closed() const { return closed_ || engine_->closed(); }

   private:
    const std::shared_ptr<Lifetime> engine_;
    std::mutex mu_;
    Owned<T> handle_;
    std::atomic<bool> closed_{false};
    const char* (*last_error_)();
    const char* closed_message_;
};

// close(), `closed` and the context manager of a class owning native resources (an engine or a
// dependent): `with` calls close() on exit and lets exceptions through.
template <class C>
void
bind_closing(nb::class_<C>& cls, const char* close_doc) {
    cls.def("close", &C::close, close_doc)
        .def_prop_ro(
            "closed", &C::closed, "True once closed; every call then raises InvalidArgumentError.")
        .def(
            "__enter__", [](nb::handle self) { return nb::borrow(self); },
            nb::sig("def __enter__(self) -> typing.Self"))
        .def(
            "__exit__", [](C& self, nb::args) { self.close(); },
            nb::sig("def __exit__(self, *exc_info: object) -> None"), "Calls close().");
}

// The value of keyword option `name` as T; TypeError when it has another type.
template <class T>
T
option_value(nb::handle value, const std::string& name) {
    T out{};
    if (!nb::try_cast(value, out))
        throw nb::type_error(
            ("option '" + name + "' cannot be " + nb::type_name(value.type()).c_str()).c_str());
    return out;
}

// A keyword option's truth value, as bool() gives it.
inline bool
truthy(nb::handle value) {
    const int result = PyObject_IsTrue(value.ptr());
    if (result < 0)
        throw nb::python_error();
    return result != 0;
}

// Mono float32 audio from Python: a C-contiguous 1-D CPU array, no implicit conversion (the
// Python layer converts explicitly so a copy is never silent).
using AudioArray = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A NumPy array that owns a moved-in std::vector.
template <class T>
nb::ndarray<nb::numpy, T>
to_numpy(std::vector<T>&& values, std::initializer_list<size_t> shape) {
    auto* owned = new std::vector<T>(std::move(values));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape, owner);
}

// The model index and cache for nemo_speech_cpp.hub (private functions).
void bind_model_store(nb::module_& m);
#if defined(NEMO_SPEECH_PY_ASR)
void bind_audio(nb::module_& m);
void bind_asr(nb::module_& m);
void bind_diar(nb::module_& m);
#endif
#if defined(NEMO_SPEECH_PY_TTS)
void bind_tts(nb::module_& m);
#endif
#if defined(NEMO_SPEECH_PY_NMT)
void bind_nmt(nb::module_& m);
#endif
#if defined(NEMO_SPEECH_PY_S2S)
void bind_s2s(nb::module_& m);
#endif

}  // namespace nemo_speech_py
