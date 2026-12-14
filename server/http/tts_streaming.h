// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <httplib.h>

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "http_errors.h"
#include "json.h"

namespace nemo_speech::http {
namespace tts_streaming {

// Transport-only adapter. A prepared request owns its model and token data;
// the callback runs synchronously until generation completes or is cancelled.
using Pcm = std::function<bool(const std::string&)>;
struct Result {
    bool cancelled = false;
    uint64_t samples = 0;
};
struct Prepared {
    int sample_rate;
    std::function<Result(const Pcm&)> run;
};
using Prepare = std::function<Prepared(const json::Value&)>;

inline void
install_http(httplib::Response& response, Prepared prepared) {
    response.set_header("X-Sample-Rate", std::to_string(prepared.sample_rate));
    response.set_header("X-Audio-Format", "pcm_s16le");
    response.set_header("X-Audio-Channels", "1");
    response.set_header("Cache-Control", "no-store");
    response.set_header("X-Accel-Buffering", "no");
    response.set_chunked_content_provider(
        "audio/pcm",
        [prepared = std::move(prepared), invoked = false](size_t, httplib::DataSink& sink) mutable {
            // cpp-httplib calls the provider until done. Run inference once.
            if (invoked)
                return false;
            invoked = true;
            try {
                if (!sink.is_writable())
                    return false;
                const auto result = prepared.run([&](const std::string& pcm) {
                    return sink.is_writable() &&
                           (pcm.empty() || sink.write(pcm.data(), pcm.size()));
                });
                // No successful chunk terminator for cancelled/failed synthesis.
                if (result.cancelled || !sink.is_writable())
                    return false;
                sink.done();
                return true;
            }
            catch (const std::exception& e) {
                std::cerr << "[nemo_http] streaming TTS failed: " << e.what() << '\n';
                return false;
            }
            catch (...) {
                return false;
            }
        });
}

// Sequential requests on one persistent connection. No background reader or
// second inference worker: disconnect the transport to interrupt an utterance.
// A failed binary write propagates cancellation to the native PCM callback.
inline void
websocket(httplib::ws::WebSocket& socket, const Prepare& prepare, size_t max_request_bytes) {
    using json::Value;
    auto send = [&](Value event) { return socket.send(event.dump()); };
    auto send_error = [&](const RequestError& error) {
        Value event(Value::Object{}), details(Value::Object{});
        event["type"] = "error";
        details["message"] = error.message;
        details["type"] = error.type;
        details["code"] = error.code;
        event["error"] = std::move(details);
        return send(std::move(event));
    };
    Value created(Value::Object{});
    created["type"] = "session.created";
    if (!send(std::move(created)))
        return;
    uint64_t sequence = 0;
    std::string message;
    for (;;) {
        const auto kind = socket.read(message);
        if (kind == httplib::ws::ReadResult::Fail)
            return;
        if (kind == httplib::ws::ReadResult::Timeout)
            continue;
        bool transport_failed = false;
        try {
            if (kind != httplib::ws::ReadResult::Text)
                throw std::invalid_argument("TTS requests must be JSON text frames");
            if (message.size() > max_request_bytes)
                throw std::invalid_argument("TTS request exceeds the configured upload limit");
            const auto body = Value::parse(message);
            if (body.string_or("type") != "speech.create")
                throw std::invalid_argument("expected speech.create");
            if (body.string_or("response_format", "pcm") != "pcm")
                throw std::invalid_argument("WebSocket synthesis requires PCM");
            auto prepared = prepare(body);
            const auto id = std::to_string(++sequence);
            Value started(Value::Object{});
            started["type"] = "speech.started";
            started["request_id"] = id;
            started["sample_rate"] = prepared.sample_rate;
            started["channels"] = 1;
            started["format"] = "pcm_s16le";
            if (!send(std::move(started)))
                return;
            const auto result = prepared.run([&](const std::string& pcm) {
                if (transport_failed)
                    return false;
                transport_failed =
                    !socket.is_open() || (!pcm.empty() && !socket.send(pcm.data(), pcm.size()));
                return !transport_failed;
            });
            if (transport_failed || !socket.is_open())
                return;
            Value completed(Value::Object{});
            completed["type"] = result.cancelled ? "speech.cancelled" : "speech.completed";
            completed["request_id"] = id;
            completed["samples"] = static_cast<double>(result.samples);
            if (!send(std::move(completed)))
                return;
        }
        catch (...) {
            if (transport_failed || !socket.is_open() ||
                !send_error(request_error(std::current_exception())))
                return;
        }
    }
}

}  // namespace tts_streaming
}  // namespace nemo_speech::http
