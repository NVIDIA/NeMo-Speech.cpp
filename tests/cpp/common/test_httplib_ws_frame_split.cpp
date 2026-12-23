// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// #72: a WebSocket frame header that arrives in pieces must not end the connection.
//
// RFC 6455 gives a frame no alignment on the transport, and Stream::read may return fewer bytes
// than it was asked for. cpp-httplib 0.50.1 reads each header field with a single read() and treats
// a short return as a malformed frame, so a header split across two reads kills the session. Two
// layers are covered here, because they fail for the same reason but prove different things:
//
//   1. impl::read_websocket_frame with a Stream that returns one byte at a chosen offset. That is
//      the tightest seam: it needs no sockets, and it names the exact byte that used to be fatal
//      (for both 6-byte short headers and 14-byte 8-byte-extended-length headers).
//   2. A ws::Server driven by a raw TCP client that splits a frame at each offset of its header,
//      which is what a real client on a busy server produces.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
using raw_socket_t = SOCKET;
static constexpr raw_socket_t kInvalidSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using raw_socket_t = int;
static constexpr raw_socket_t kInvalidSocket = -1;
#endif

#include "httplib.h"

namespace {

// ---------------------------------------------------------------------------------------------
// Layer 1: the frame parser against a Stream that returns short on purpose.
// ---------------------------------------------------------------------------------------------

// 0.50.1 returns bool; 0.63.0 returns impl::FrameRead, whose first enumerator (Ok) is 0. Comparing
// through this keeps the test compilable against both, so the same source is red before the bump
// and green after it.
[[maybe_unused]] inline bool
frame_ok(bool value) {
    return value;
}
template <class Enum>
inline bool
frame_ok(Enum value) {
    return static_cast<int>(value) == 0;
}

// Hands out the queued bytes but, at exactly `short_at`, only one byte: the case SocketStream
// produces when a field straddles the end of its 4 KiB read buffer.
class ShortReadStream final : public httplib::Stream {
   public:
    ShortReadStream(std::string bytes, size_t short_at)
        : bytes_(std::move(bytes)), short_at_(short_at) {}

    bool is_readable() const override { return true; }
    bool wait_readable() const override { return true; }
    bool wait_writable() const override { return true; }
    ssize_t read(char* ptr, size_t size) override {
        if (offset_ >= bytes_.size())
            return 0;
        size_t give = bytes_.size() - offset_;
        if (give > size)
            give = size;
        if (offset_ < short_at_ && offset_ + give > short_at_) {
            give = short_at_ - offset_;
        } else if (offset_ == short_at_) {
            give = 1;
        }
        if (give < size && offset_ + give < bytes_.size())
            short_read_exercised_ = true;
        std::memcpy(ptr, bytes_.data() + offset_, give);
        offset_ += give;
        return static_cast<ssize_t>(give);
    }
    bool short_read_exercised() const { return short_read_exercised_; }
    ssize_t write(const char*, size_t size) override { return static_cast<ssize_t>(size); }
    void get_remote_ip_and_port(std::string& ip, int& port) const override {
        ip = "127.0.0.1";
        port = 0;
    }
    void get_local_ip_and_port(std::string& ip, int& port) const override {
        ip = "127.0.0.1";
        port = 0;
    }
    socket_t socket() const override { return 0; }
    time_t duration() const override { return 0; }

   private:
    std::string bytes_;
    size_t short_at_;
    size_t offset_ = 0;
    bool short_read_exercised_ = false;
};

std::string
client_frame(uint8_t opcode, const std::string& payload) {
    std::string frame;
    frame.push_back(static_cast<char>(0x80 | opcode));  // FIN + opcode
    if (payload.size() < 126) {
        frame.push_back(static_cast<char>(0x80 | payload.size()));  // MASK + length
    } else if (payload.size() <= 65535) {
        frame.push_back(static_cast<char>(0x80 | 126));
        frame.push_back(static_cast<char>((payload.size() >> 8) & 0xFF));
        frame.push_back(static_cast<char>(payload.size() & 0xFF));
    } else {
        frame.push_back(static_cast<char>(0x80 | 127));
        const uint64_t len = static_cast<uint64_t>(payload.size());
        for (int shift = 56; shift >= 0; shift -= 8)
            frame.push_back(static_cast<char>((len >> shift) & 0xFF));
    }
    const char mask[4] = {0x12, 0x34, 0x56, 0x78};
    frame.append(mask, 4);
    for (size_t i = 0; i < payload.size(); ++i)
        frame.push_back(static_cast<char>(payload[i] ^ mask[i % 4]));
    return frame;
}

bool
frame_reads_with_short_at(
    const std::string& frame, const std::string& expected_payload, size_t short_at) {
    ShortReadStream stream(frame, short_at);
    httplib::ws::Opcode opcode = httplib::ws::Opcode::Text;
    std::string payload;
    bool fin = false;
    const auto result = httplib::ws::impl::read_websocket_frame(
        stream, opcode, payload, fin, /*expect_masked=*/true, 1u << 20);
    return frame_ok(result) && fin && payload == expected_payload && stream.short_read_exercised();
}

// ---------------------------------------------------------------------------------------------
// Layer 2: a real server, split by a raw client.
// ---------------------------------------------------------------------------------------------

void
close_raw(raw_socket_t fd) {
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
}

raw_socket_t
connect_local(int port, int timeout_ms) {
    const raw_socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kInvalidSocket)
        return kInvalidSocket;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#if defined(_WIN32)
    DWORD ms = static_cast<DWORD>(timeout_ms);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        close_raw(fd);
        return kInvalidSocket;
    }
    return fd;
}

bool
write_all(raw_socket_t fd, const std::string& bytes) {
    size_t sent = 0;
    while (sent < bytes.size()) {
        const auto n = ::send(fd, bytes.data() + sent, static_cast<int>(bytes.size() - sent), 0);
        if (n <= 0)
            return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string
read_some(raw_socket_t fd, size_t n) {
    std::string out;
    out.resize(n);
    const auto got = ::recv(fd, &out[0], static_cast<int>(n), 0);
    if (got <= 0)
        return {};
    out.resize(static_cast<size_t>(got));
    return out;
}

std::string
read_exactly(raw_socket_t fd, size_t n) {
    std::string out;
    while (out.size() < n) {
        auto chunk = read_some(fd, n - out.size());
        if (chunk.empty())
            return {};
        out += chunk;
    }
    return out;
}

// Server->client frames are unmasked: 2-byte header, optional 2-byte or 8-byte extended length.
std::string
read_server_text(raw_socket_t fd) {
    const auto header = read_exactly(fd, 2);
    if (header.size() != 2)
        return {};
    uint64_t length = static_cast<uint8_t>(header[1]) & 0x7F;
    if (length == 126) {
        const auto ext = read_exactly(fd, 2);
        if (ext.size() != 2)
            return {};
        length = (static_cast<uint64_t>(static_cast<uint8_t>(ext[0])) << 8) |
                 static_cast<uint8_t>(ext[1]);
    } else if (length == 127) {
        const auto ext = read_exactly(fd, 8);
        if (ext.size() != 8)
            return {};
        length = 0;
        for (int i = 0; i < 8; ++i) length = (length << 8) | static_cast<uint8_t>(ext[i]);
    }
    return read_exactly(fd, static_cast<size_t>(length));
}

bool
handshake(raw_socket_t fd) {
    const std::string request =
        "GET /ws HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n";
    if (!write_all(fd, request))
        return false;
    std::string response;
    while (response.find("\r\n\r\n") == std::string::npos) {
        auto chunk = read_some(fd, 1024);
        if (chunk.empty())
            return false;
        response += chunk;
    }
    return response.find(" 101 ") != std::string::npos;
}

struct CaseResult {
    std::string name;
    bool ok = false;
    std::string detail;
};

// Opens a connection, proves it works with a warm-up frame, then writes `frame` in pieces cut at
// `offsets` with a pause between them and asserts the echo still arrives.
CaseResult
split_case(
    int port, std::string name, const std::string& message, const std::string& frame,
    const std::size_t* offsets, std::size_t splits) {
    CaseResult result;
    result.name = std::move(name);
    const auto fd = connect_local(port, 2000);
    if (fd == kInvalidSocket) {
        result.detail = "connect failed";
        return result;
    }
    if (!handshake(fd)) {
        result.detail = "handshake failed";
        close_raw(fd);
        return result;
    }

    const std::string warmup = "warm";
    if (!write_all(fd, client_frame(0x1, warmup))) {
        result.detail = "could not write the warm-up frame";
        close_raw(fd);
        return result;
    }
    if (read_server_text(fd) != warmup) {
        result.detail = "warm-up frame was not echoed";
        close_raw(fd);
        return result;
    }

    std::size_t offset = 0;
    for (std::size_t i = 0; i <= splits; ++i) {
        const std::size_t end = i < splits ? offsets[i] : frame.size();
        if (!write_all(fd, frame.substr(offset, end - offset))) {
            result.detail = "connection closed while the frame was being split";
            close_raw(fd);
            return result;
        }
        offset = end;
        if (i < splits)
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }

    const auto reply = read_server_text(fd);
    close_raw(fd);
    if (reply != message) {
        result.detail = "split frame was not echoed (got " + std::to_string(reply.size()) +
                        " bytes, expected " + std::to_string(message.size()) + ")";
        return result;
    }
    result.ok = true;
    return result;
}

}  // namespace

int
main() {
#if defined(_WIN32)
    WSADATA data{};
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        std::fprintf(stderr, "FAIL: WSAStartup\n");
        return 1;
    }
#endif

    int failures = 0;

    // Layer 1a: short 6-byte header (2-byte header + 4-byte mask key, offsets 0..5).
    std::printf("cpp-httplib %s\n", CPPHTTPLIB_VERSION);
    const std::string hello_payload = "hello";
    const std::string hello_frame = client_frame(0x1, hello_payload);
    for (std::size_t at = 0; at <= 5; ++at) {
        if (frame_reads_with_short_at(hello_frame, hello_payload, at)) {
            std::printf("ok: parser tolerated a short read at 6-byte header offset %zu\n", at);
        } else {
            std::printf(
                "FAIL: parser rejected a 6-byte-header frame with short read at offset %zu\n", at);
            ++failures;
        }
    }

    // Layer 1b: 14-byte header (>65535 B payload: 2-byte header + 8-byte extended length +
    // 4-byte mask key, offsets 0..13).
    const std::string extlen8_payload(70000, 'z');
    const std::string extlen8_frame = client_frame(0x1, extlen8_payload);
    for (std::size_t at = 0; at <= 13; ++at) {
        if (frame_reads_with_short_at(extlen8_frame, extlen8_payload, at)) {
            std::printf("ok: parser tolerated a short read at 14-byte header offset %zu\n", at);
        } else {
            std::printf(
                "FAIL: parser rejected a 14-byte-header frame with short read at offset %zu\n", at);
            ++failures;
        }
    }

    // Layer 2: real ws::Server driven by a raw TCP client.
    httplib::Server server;
    server.WebSocket("/ws", [](const httplib::Request&, httplib::ws::WebSocket& socket) {
        std::string message;
        while (socket.read(message) == httplib::ws::ReadResult::Text) {
            if (!socket.send(message))
                break;
        }
    });

    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        std::fprintf(stderr, "FAIL: could not bind the test server\n");
        return 1;
    }
    std::thread listening([&server] { server.listen_after_bind(); });
    server.wait_until_ready();

    const std::string short_message = "the frame header must survive a split";
    const std::string short_frame = client_frame(0x1, short_message);
    const std::string long_message(300, 'x');
    const std::string long_frame = client_frame(0x1, long_message);

    const std::size_t header_split[] = {1};
    const std::size_t mask_start_split[] = {2, 4, 5};
    const std::size_t mask_middle_split[] = {2, 3, 6};
    const std::size_t mask_end_split[] = {5, 6, 7};
    const std::size_t extlen_start_split[] = {3, 4};
    const std::size_t extlen_middle_split[] = {2, 3};
    const std::size_t extlen8_middle_split[] = {3, 7, 11};

    const CaseResult cases[] = {
        split_case(
            port, "split inside the 2-byte header", short_message, short_frame, header_split, 1),
        split_case(
            port, "split at the start of the mask key", short_message, short_frame,
            mask_start_split, 3),
        split_case(
            port, "split inside the mask key", short_message, short_frame, mask_middle_split, 3),
        split_case(
            port, "split at the end of the mask key", short_message, short_frame, mask_end_split,
            3),
        split_case(
            port, "split inside the 2-byte extended length", long_message, long_frame,
            extlen_start_split, 2),
        split_case(
            port, "split across the 2-byte extended length", long_message, long_frame,
            extlen_middle_split, 2),
        split_case(
            port, "split inside the 8-byte extended length and mask key", extlen8_payload,
            extlen8_frame, extlen8_middle_split, 3),
    };

    for (const auto& result : cases) {
        if (result.ok) {
            std::printf("ok: %s\n", result.name.c_str());
        } else {
            std::printf("FAIL: %s: %s\n", result.name.c_str(), result.detail.c_str());
            ++failures;
        }
    }

    server.stop();
    listening.join();

    if (failures != 0) {
        std::printf("FAIL: %d split frame header(s) ended the connection\n", failures);
        return 1;
    }
    std::printf("PASS: every split frame header survived\n");
    return 0;
}
