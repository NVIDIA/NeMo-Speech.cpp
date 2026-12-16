// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#include "tts_streaming.h"

namespace stream = nemo_speech::http::tts_streaming;
using nemo_speech::json::Value;
using namespace std::chrono_literals;

// A real loopback server and real HTTP/WS clients, but no model assets.
// The producer will not finish until the client has received the first PCM.
// This detects a regression to buffered delivery deterministically.
int
main() {
    httplib::Server server;
    std::atomic<bool> received{false};
    const std::string first("\x01\0\x02\0", 4);
    const std::string second("\x03\0\x04\0", 4);
    auto prepare = [&](const Value& body) -> stream::Prepared {
        const auto text = body.string_or("input");
        if (text.empty())
            throw std::invalid_argument("input is required");
        return {16000, [&, text](const stream::Pcm& pcm) -> stream::Result {
                    if (!pcm(first))
                        return {true, 0};
                    if (text == "fail")
                        throw std::runtime_error("synthetic failure");
                    if (text == "cancel")
                        return {true, 2};
                    const auto deadline = std::chrono::steady_clock::now() + 3s;
                    while (!received && std::chrono::steady_clock::now() < deadline)
                        std::this_thread::sleep_for(1ms);
                    if (!received)
                        throw std::runtime_error("first PCM was buffered");
                    if (!pcm(second))
                        return {true, 2};
                    return {false, 4};
                }};
    };
    server.Post("/speech", [&](const httplib::Request& req, httplib::Response& res) {
        stream::install_http(res, prepare(Value::parse(req.body)));
    });
    server.WebSocket("/ws", [&](const httplib::Request&, httplib::ws::WebSocket& ws) {
        stream::websocket(ws, prepare, 1024);
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0)
        return 1;
    std::thread listener([&] { server.listen_after_bind(); });
    int failures = 0;
    auto check = [&](bool ok, const char* message) {
        if (!ok) {
            std::cerr << "FAIL: " << message << '\n';
            ++failures;
        }
    };
    try {
        httplib::Client http("127.0.0.1", port);
        http.set_read_timeout(5);
        std::string bytes;
        auto response = http.Post(
            "/speech", httplib::Headers{}, R"({"input":"ok"})", "application/json",
            [&](const char* data, size_t n) {
                bytes.append(data, n);
                received = true;
                return true;
            });
        check(response && response->status == 200, "HTTP success");
        check(
            response && response->get_header_value("Transfer-Encoding") == "chunked",
            "chunked framing");
        check(
            response && response->get_header_value("X-Sample-Rate") == "16000",
            "sample rate header");
        check(bytes == first + second, "HTTP PCM exact and incremental");
        auto failed = http.Post("/speech", R"({"input":"fail"})", "application/json");
        check(!failed, "HTTP inference failure must not end as successful audio");
        auto cancelled = http.Post("/speech", R"({"input":"cancel"})", "application/json");
        check(!cancelled, "HTTP cancellation must not end as successful audio");

        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/ws");
        ws.set_read_timeout(5);
        const auto connected = ws.connect();
        check(static_cast<bool>(connected), "WS connect");
        if (connected) {
            std::string message;
            auto event = [&](const std::string& type) {
                if (ws.read(message) != httplib::ws::ReadResult::Text)
                    return false;
                return Value::parse(message).string_or("type") == type;
            };
            check(event("session.created"), "session created");
            check(
                ws.send(R"({"type":"speech.create"})") && event("error"),
                "invalid request recovery");
            for (int i = 0; i < 2; ++i) {
                received = false;
                check(ws.send(R"({"type":"speech.create","input":"ok"})"), "WS request");
                check(event("speech.started"), "started");
                check(Value::parse(message).number_or("sample_rate") == 16000, "WS sample rate");
                check(
                    ws.read(message) == httplib::ws::ReadResult::Binary && message == first,
                    "first PCM");
                received = true;
                check(
                    ws.read(message) == httplib::ws::ReadResult::Binary && message == second,
                    "second PCM");
                check(event("speech.completed"), "completed");
                check(Value::parse(message).number_or("samples") == 4, "sample count");
            }
            check(
                ws.send(R"({"type":"speech.create","input":"cancel"})") && event("speech.started"),
                "cancel request");
            check(
                ws.read(message) == httplib::ws::ReadResult::Binary && message == first,
                "partial PCM");
            check(event("speech.cancelled"), "cancelled event");
            check(
                ws.send(R"({"type":"speech.create","input":"fail"})") && event("speech.started"),
                "failure request");
            check(
                ws.read(message) == httplib::ws::ReadResult::Binary && message == first,
                "partial PCM on failure");
            check(event("error"), "failure event");
            ws.close();
        }
    }
    catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        ++failures;
    }
    server.stop();
    listener.join();
    return failures ? 1 : 0;
}
