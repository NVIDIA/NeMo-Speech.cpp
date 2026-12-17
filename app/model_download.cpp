// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "model_download.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_util.h"
#include "json.h"

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
namespace fs = std::filesystem;
namespace store = nemo_speech::model_store;

fs::path
executable_path() {
#if defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    const DWORD size =
        GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size == 0 || size == buffer.size())
        return {};
    buffer.resize(size);
    return fs::path(buffer);
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buffer(size, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        return {};
    buffer.resize(std::strlen(buffer.c_str()));
    return fs::weakly_canonical(buffer);
#else
    std::array<char, 4096> buffer{};
    const ssize_t size = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
    return size > 0 ? fs::path(std::string(buffer.data(), static_cast<size_t>(size))) : fs::path{};
#endif
}

// An environment variable as UTF-8 (Windows keeps the environment in UTF-16).
std::string
environment_utf8(const char* name) {
#if defined(_WIN32)
    const std::wstring wide_name(name, name + std::strlen(name));
    const wchar_t* value = _wgetenv(wide_name.c_str());
    return value ? fs::path(value).u8string() : std::string();
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

bool
stderr_is_terminal() {
#if defined(_WIN32)
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

#if defined(_WIN32)
std::wstring
widen_utf8(const std::string& value) {
    if (value.empty())
        return std::wstring();
    const int size = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), nullptr, 0);
    if (size <= 0)
        throw std::runtime_error("could not encode a command argument for Windows");
    std::wstring result(static_cast<size_t>(size), L'\0');
    if (MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
            result.data(), size) != size)
        throw std::runtime_error("could not encode a command argument for Windows");
    return result;
}

// _wspawnv joins its arguments with spaces: quote each as the C runtime parses it back.
std::wstring
quote_argument(const std::wstring& argument) {
    if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos)
        return argument;
    std::wstring result = L"\"";
    for (auto it = argument.begin();; ++it) {
        size_t backslashes = 0;
        while (it != argument.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == argument.end()) {
            result.append(backslashes * 2, L'\\');
            break;
        }
        result.append(*it == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        result.push_back(*it);
    }
    result.push_back(L'"');
    return result;
}
#endif

// Runs `executable` with `arguments` and waits: its exit code, 127 when it cannot start.
int
run_program(const fs::path& executable, const std::vector<std::string>& arguments) {
#if defined(_WIN32)
    std::vector<std::wstring> wide;
    wide.reserve(arguments.size() + 1);
    wide.emplace_back(quote_argument(executable.wstring()));
    for (const auto& argument : arguments) wide.emplace_back(quote_argument(widen_utf8(argument)));
    std::vector<const wchar_t*> argv;
    argv.reserve(wide.size() + 1);
    for (const auto& argument : wide) argv.push_back(argument.c_str());
    argv.push_back(nullptr);
    const intptr_t status = _wspawnv(_P_WAIT, executable.c_str(), argv.data());
    return status < 0 ? 127 : static_cast<int>(status);
#else
    const std::string executable_string = executable.string();
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 2);
    argv.push_back(const_cast<char*>(executable_string.c_str()));
    for (const auto& argument : arguments) argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    const pid_t child = fork();
    if (child < 0)
        throw std::runtime_error("could not start " + executable_string);
    if (child == 0) {
        execv(executable_string.c_str(), argv.data());
        _exit(127);
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child)
        throw std::runtime_error("could not wait for " + executable_string);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
#endif
}

fs::path
curl_executable() {
#if defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    const DWORD size = SearchPathW(
        nullptr, L"curl.exe", nullptr, static_cast<DWORD>(buffer.size()), buffer.data(), nullptr);
    if (size == 0 || size >= buffer.size())
        return {};
    buffer.resize(size);
    return fs::path(buffer);
#else
    std::istringstream paths(std::getenv("PATH") ? std::getenv("PATH") : "");
    std::string directory;
    while (std::getline(paths, directory, ':')) {
        const fs::path candidate = fs::path(directory.empty() ? "." : directory) / "curl";
        if (access(candidate.c_str(), X_OK) == 0)
            return fs::absolute(candidate);
    }
    return {};
#endif
}

std::string
base_url() {
    std::string result = "https://huggingface.co";
    if (const char* override_url = std::getenv("NEMO_SPEECH_HF_BASE_URL"))
        if (*override_url)
            result = override_url;
    while (!result.empty() && result.back() == '/') result.pop_back();
    const bool https = result.rfind("https://", 0) == 0;
    auto loopback_authority = [](const std::string& url) {
        if (url.rfind("http://", 0) != 0)
            return false;
        const size_t end = url.find_first_of("/?#", 7);
        const std::string authority = url.substr(7, end == std::string::npos ? end : end - 7);
        auto matches = [&](const std::string& host) {
            if (authority == host)
                return true;
            if (authority.rfind(host + ":", 0) != 0)
                return false;
            const std::string port = authority.substr(host.size() + 1);
            if (port.empty() || port.find_first_not_of("0123456789") != std::string::npos)
                return false;
            try {
                const unsigned long value = std::stoul(port);
                return value > 0 && value <= 65535;
            }
            catch (const std::exception&) {
                return false;
            }
        };
        return matches("127.0.0.1") || matches("localhost") || matches("[::1]");
    };
    const bool loopback = loopback_authority(result);
    if (!https && !loopback)
        throw std::runtime_error(
            "NEMO_SPEECH_HF_BASE_URL must use HTTPS (HTTP is allowed only for loopback tests)");
    return result;
}

std::string
curl_missing_message() {
    std::string message =
        "automatic model download requires the curl executable, but it was not found on PATH. "
        "Local model paths and models already in NEMO_SPEECH_MODEL_DIR still work. ";
#if defined(_WIN32)
    message +=
        "Windows 10 and 11 include curl.exe; ensure %SystemRoot%\\System32 is on PATH or repair "
        "the Windows curl installation.";
#elif defined(__APPLE__)
    message += "macOS includes /usr/bin/curl; ensure /usr/bin is on PATH.";
#else
    message +=
        "Install it with your package manager (for example, 'sudo apt install curl', "
        "'sudo dnf install curl', or 'sudo pacman -S curl').";
#endif
    return message;
}

bool
show_progress() {
    return !cli_quiet() && !cli_json() && stderr_is_terminal();
}

void
curl_fetch(const store::FetchRequest& request) {
    const std::string url = base_url() + "/" + request.repo + "/resolve/" + request.revision + "/" +
                            request.filename + "?download=true";
    const bool loopback = url.rfind("http://", 0) == 0;
    const std::string protocols = loopback ? "=http,https" : "=https";
    const fs::path& output = request.output;
    fs::path curl_errors = output;
    curl_errors += ".curl-errors";
    auto invoke = [&](bool resume, const fs::path& destination, const std::string& range) {
        std::error_code remove_error;
        fs::remove(curl_errors, remove_error);
        std::vector<std::string> arguments = {
            "--fail",
            "--location",
            "--max-redirs",
            "5",
            "--proto",
            protocols,
            "--proto-redir",
            protocols,
            "--retry",
            "3",
            "--retry-delay",
            "1",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1024",
            "--speed-time",
            "30",
            "--output",
            destination.u8string()};
        if (!range.empty()) {
            arguments.push_back("--range");
            arguments.push_back(range);
        } else if (resume && fs::exists(destination)) {
            arguments.push_back("--continue-at");
            arguments.push_back("-");
        }
        if (!show_progress()) {
            arguments.push_back("--silent");
            arguments.push_back("--show-error");
            arguments.push_back("--stderr");
            arguments.push_back(curl_errors.u8string());
        } else {
            arguments.push_back("--progress-bar");
        }
        arguments.push_back(url);
        const fs::path executable = curl_executable();
        return executable.empty() ? 127 : run_program(executable, arguments);
    };
    int status = 0;
    if (!request.ranges.empty()) {
        std::ofstream combined(output, std::ios::binary | std::ios::trunc);
        if (!combined)
            throw std::runtime_error("cannot create ranged artifact " + output.u8string());
        for (size_t i = 0; i < request.ranges.size(); ++i) {
            const auto& range = request.ranges[i];
            fs::path segment = output;
            segment += ".range-" + std::to_string(i);
            std::error_code error;
            fs::remove(segment, error);
            status = invoke(
                false, segment, std::to_string(range.start) + "-" + std::to_string(range.end));
            if (status != 0) {
                fs::remove(segment, error);
                break;
            }
            const uint64_t expected_size = range.end - range.start + 1;
            const uintmax_t actual_size = fs::file_size(segment, error);
            if (error || actual_size != expected_size) {
                fs::remove(segment, error);
                throw std::runtime_error("downloaded tokenizer archive range has the wrong size");
            }
            bool assembled = false;
            {
                std::ifstream input(segment, std::ios::binary);
                assembled = input && (combined << input.rdbuf());
            }
            // Close the segment before removing it; Windows cannot delete open files.
            fs::remove(segment, error);
            if (!assembled)
                throw std::runtime_error("cannot assemble ranged tokenizer artifact");
        }
        combined.close();
        if (!combined)
            throw std::runtime_error("cannot assemble ranged tokenizer artifact");
    } else {
        status = invoke(true, output, {});
        if (status == 33) {  // the server cannot continue the partial file
            std::error_code error;
            fs::remove(output, error);
            status = invoke(false, output, {});
        }
    }
    if (status == 127)
        throw std::runtime_error(curl_missing_message());
    if (status != 0) {
        std::string detail;
        if (fs::is_regular_file(curl_errors)) {
            detail = read_text_file(curl_errors);
            while (!detail.empty() && (detail.back() == '\n' || detail.back() == '\r'))
                detail.pop_back();
        }
        std::error_code error;
        fs::remove(curl_errors, error);
        throw std::runtime_error(
            "curl failed while downloading " + request.repo + " (exit code " +
            std::to_string(status) + ")" + (detail.empty() ? "" : ": " + detail));
    }
    std::error_code error;
    fs::remove(curl_errors, error);
}

// The command NEMO_SPEECH_MODEL_RESOLVER names; empty when it is not set.
std::vector<std::string>
model_resolver_command() {
    const std::string value = environment_utf8("NEMO_SPEECH_MODEL_RESOLVER");
    if (value.empty())
        return {};
    std::vector<std::string> command;
    try {
        const auto parsed = nemo_speech::json::Value::parse(value);
        for (const auto& item : parsed.array()) command.push_back(item.string());
    }
    catch (const std::exception&) {
        command.clear();
    }
    if (command.empty() || command.front().empty())
        throw std::runtime_error(
            "NEMO_SPEECH_MODEL_RESOLVER must be a JSON array of a program and its arguments");
    return command;
}

// A new, empty directory in the temporary directory that only this user can use, removed with
// its contents on destruction. POSIX: mkdtemp (mode 0700). Windows: an unpredictable name,
// created only if nothing exists there, in the user's own temporary directory, whose access
// list it inherits (as Python's tempfile.mkdtemp does).
class PrivateDirectory {
   public:
    PrivateDirectory() : path_(create()) {}
    ~PrivateDirectory() {
        std::error_code error;
        fs::remove_all(path_, error);
    }
    PrivateDirectory(const PrivateDirectory&) = delete;
    PrivateDirectory& operator=(const PrivateDirectory&) = delete;

    const fs::path& path() const { return path_; }

   private:
    static fs::path create() {
        const fs::path base = fs::temp_directory_path();
#if defined(_WIN32)
        std::random_device random;
        for (int attempt = 0; attempt < 100; ++attempt) {
            char name[64];
            std::snprintf(
                name, sizeof(name), "nemo-speech-model-resolver-%08x%08x",
                static_cast<unsigned>(random()), static_cast<unsigned>(random()));
            const fs::path path = base / name;
            if (CreateDirectoryW(path.c_str(), nullptr))
                return path;
            if (GetLastError() != ERROR_ALREADY_EXISTS)
                break;
        }
        throw std::runtime_error(
            "cannot create a temporary directory for the model resolver in " + base.u8string());
#else
        std::string path = (base / "nemo-speech-model-resolver-XXXXXX").string();
        if (!mkdtemp(path.data()))
            throw std::runtime_error(
                "cannot create a temporary directory for the model resolver in " + base.string() +
                ": " + std::strerror(errno));
        return path;
#endif
    }

    fs::path path_;
};

// Runs the resolver's `operation` with `arguments`; the text it writes to its result file.
std::string
run_model_resolver(const std::string& operation, const std::vector<std::string>& arguments) {
    const std::vector<std::string> command = model_resolver_command();
    // The result file is new in a directory of this call's own: nothing another user planted in
    // the shared temporary directory is written through or read, and a resolver that did not
    // start leaves no result to be taken for its answer.
    const PrivateDirectory directory;
    const fs::path result = directory.path() / "result.txt";
    std::vector<std::string> argv(command.begin() + 1, command.end());
    argv.insert(argv.end(), {operation, "--result", result.u8string()});
    if (show_progress())
        argv.push_back("--progress");
    argv.insert(argv.end(), arguments.begin(), arguments.end());
    const int status = run_program(fs::u8path(command.front()), argv);
    std::string text;
    std::error_code error;
    if (fs::is_regular_file(result, error))
        text = read_text_file(result);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    if (status == kCliExitMissingModel)
        throw MissingModelError(text);
    if (status != 0)
        throw std::runtime_error(
            text.empty() ? "the model resolver " + command.front() + " failed (exit code " +
                               std::to_string(status) + ")"
                         : text);
    return text;
}

void
resolver_fetch(const store::FetchRequest& request) {
    std::vector<std::string> arguments = {"--repo",     request.repo,
                                          "--revision", request.revision,
                                          "--filename", request.filename,
                                          "--output",   request.output.u8string(),
                                          "--size",     std::to_string(request.size)};
    for (const auto& range : request.ranges) {
        arguments.push_back("--range");
        arguments.push_back(std::to_string(range.start) + "-" + std::to_string(range.end));
    }
    run_model_resolver("fetch", arguments);
}

}  // namespace

fs::path
cli_model_index() {
    const fs::path executable = executable_path();
    return store::index_path(
        executable.empty() ? fs::path{} : executable.parent_path().parent_path());
}

store::Options
cli_model_options() {
    store::Options options;
    options.index = cli_model_index();
    if (model_resolver_configured())
        options.fetch = resolver_fetch;
    else
        options.fetch = curl_fetch;
    options.notices = !cli_quiet() && !cli_json();
    options.verbose = cli_verbose();
    return options;
}

bool
model_resolver_configured() {
    return !environment_utf8("NEMO_SPEECH_MODEL_RESOLVER").empty();
}

fs::path
resolve_with_model_resolver(
    const std::string& reference, const std::string& role, bool with_encoder) {
    std::vector<std::string> arguments = {"--role", role};
    if (!with_encoder)
        arguments.push_back("--no-encoder");
    arguments.push_back("--reference=" + reference);
    const std::string path = run_model_resolver("resolve", arguments);
    if (path.empty())
        throw std::runtime_error("the model resolver returned no path for " + reference);
    return fs::u8path(path);
}

fs::path
model_downloader_executable() {
    if (model_resolver_configured())
        return fs::u8path(model_resolver_command().front());
    return curl_executable();
}
