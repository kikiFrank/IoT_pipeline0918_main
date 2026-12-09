#include "QnnInferencer.hpp"
#include "aibox/face/AdaFaceProtocol.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include <dlfcn.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

using aibox::adaface::Hello;
using aibox::adaface::Request;
using aibox::adaface::Result;
using aibox::adaface::kSlotCount;
using aibox::adaface::kTensorBytes;
using arcface_infer::QnnInferencer;
using Clock = std::chrono::steady_clock;
using SlotFds = std::array<int, kSlotCount>;

constexpr auto kStatsInterval = std::chrono::seconds(10);
constexpr int kPollIntervalMs = 1000;
volatile std::sig_atomic_t stop_requested = 0;

void Stop(int) {
    stop_requested = 1;
}

[[noreturn]] void ThrowErrno(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

void InstallSignalHandlers() {
    struct sigaction action{};
    action.sa_handler = Stop;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) < 0 ||
        sigaction(SIGTERM, &action, nullptr) < 0) {
        ThrowErrno("install shutdown signal handlers");
    }
}

class Socket {
public:
    explicit Socket(int fd) : fd_(fd) {}
    ~Socket() {
        if (fd_ >= 0) close(fd_);
    }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    int Get() const { return fd_; }

private:
    int fd_;
};

bool IsSameSocket(const std::string& path, const struct stat& previous) {
    struct stat current{};
    return lstat(path.c_str(), &current) == 0 && S_ISSOCK(current.st_mode) &&
           current.st_dev == previous.st_dev && current.st_ino == previous.st_ino;
}

void RemoveStaleSocket(const std::string& path, const sockaddr_un& address,
                       socklen_t address_size) {
    struct stat original{};
    if (lstat(path.c_str(), &original) < 0) ThrowErrno("inspect existing socket path");
    if (!S_ISSOCK(original.st_mode)) {
        throw std::runtime_error("socket path is occupied by a non-socket file");
    }

    const Socket probe(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    if (probe.Get() < 0) ThrowErrno("create socket status probe");
    const auto* addr = reinterpret_cast<const sockaddr*>(&address);
    if (connect(probe.Get(), addr, address_size) == 0 || errno != ECONNREFUSED) {
        throw std::runtime_error("socket path already in use");
    }
    if (!IsSameSocket(path, original)) {
        throw std::runtime_error("socket path changed during stale socket check");
    }
    if (unlink(path.c_str()) < 0) ThrowErrno("remove stale socket");
}

class Listener {
public:
    explicit Listener(const std::string& path)
        : socket_(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0)),
          path_(path) {
        if (socket_.Get() < 0) ThrowErrno("create worker socket");
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (path_.size() >= sizeof(address.sun_path)) {
            throw std::runtime_error("worker socket path is too long");
        }
        std::memcpy(address.sun_path, path_.c_str(), path_.size() + 1);
        const auto size = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) +
                                                 path_.size() + 1);
        const auto* addr = reinterpret_cast<const sockaddr*>(&address);
        if (bind(socket_.Get(), addr, size) < 0) {
            if (errno != EADDRINUSE) ThrowErrno("bind worker socket");
            RemoveStaleSocket(path_, address, size);
            if (bind(socket_.Get(), addr, size) < 0) ThrowErrno("bind worker socket");
        }

        if (lstat(path_.c_str(), &identity_) < 0) ThrowErrno("stat bound worker socket");
        if (!S_ISSOCK(identity_.st_mode)) {
            throw std::runtime_error("worker socket path changed after bind");
        }
        if (listen(socket_.Get(), 1) < 0) {
            const int error = errno;
            Cleanup();
            throw std::system_error(error, std::generic_category(), "listen on worker socket");
        }
    }

    ~Listener() { Cleanup(); }
    int Get() const { return socket_.Get(); }

private:
    void Cleanup() const {
        if (IsSameSocket(path_, identity_)) unlink(path_.c_str());
    }

    Socket socket_;
    std::string path_;
    struct stat identity_{};
};

class RpcMemory {
public:
    RpcMemory() {
        library_ = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!library_) throw std::runtime_error(dlerror());
        alloc_ = reinterpret_cast<AllocFn>(dlsym(library_, "rpcmem_alloc"));
        to_fd_ = reinterpret_cast<ToFdFn>(dlsym(library_, "rpcmem_to_fd"));
        free_ = reinterpret_cast<FreeFn>(dlsym(library_, "rpcmem_free"));
        if (!alloc_ || !to_fd_ || !free_) {
            dlclose(library_);
            throw std::runtime_error("libcdsprpc.so lacks required rpcmem functions");
        }
    }

    ~RpcMemory() { dlclose(library_); }
    RpcMemory(const RpcMemory&) = delete;
    RpcMemory& operator=(const RpcMemory&) = delete;

    void* Allocate(int size) const {
        // QAIRT's rpcmem system heap with default allocation flags.
        constexpr int kSystemHeap = 25;
        constexpr unsigned kDefaultFlags = 1;
        return alloc_(kSystemHeap, kDefaultFlags, size);
    }
    int Fd(void* buffer) const { return to_fd_(buffer); }
    void Free(void* buffer) const { free_(buffer); }

private:
    using AllocFn = void* (*)(int, unsigned, int);
    using ToFdFn = int (*)(void*);
    using FreeFn = void (*)(void*);

    void* library_ = nullptr;
    AllocFn alloc_ = nullptr;
    ToFdFn to_fd_ = nullptr;
    FreeFn free_ = nullptr;
};

uint64_t NewSessionId() {
    uint64_t id = 0;
    const auto bytes = getrandom(&id, sizeof(id), 0);
    if (bytes < 0) ThrowErrno("generate worker session id");
    if (bytes != static_cast<ssize_t>(sizeof(id)) || id == 0) {
        throw std::runtime_error("could not generate worker session id");
    }
    return id;
}

uint32_t AllocationBytes() {
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || page_size > std::numeric_limits<int>::max() -
                                      static_cast<int>(kTensorBytes)) {
        throw std::runtime_error("invalid system page size");
    }
    const auto page = static_cast<uint32_t>(page_size);
    return (kTensorBytes + page - 1) / page * page;
}

class Session {
public:
    Session(const RpcMemory& rpc, QnnInferencer& qnn, uint32_t allocation_bytes)
        : rpc_(rpc), qnn_(qnn) {
        hello_.session_id = NewSessionId();
        hello_.allocation_bytes = allocation_bytes;
    }

    ~Session() {
        if (!qnn_.DeregisterSharedInputs()) qnn_.Destroy();
        for (void* buffer : buffers_) {
            if (buffer) rpc_.Free(buffer);
        }
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void Prepare() {
        for (std::size_t slot = 0; slot < buffers_.size(); ++slot) {
            buffers_[slot] = rpc_.Allocate(static_cast<int>(hello_.allocation_bytes));
            if (!buffers_[slot]) throw std::runtime_error("rpcmem_alloc failed");
            fds_[slot] = rpc_.Fd(buffers_[slot]);
            if (fds_[slot] < 0) throw std::runtime_error("rpcmem_to_fd failed");
        }
        if (!qnn_.RegisterSharedInputs(fds_.data(), fds_.size(), hello_.allocation_bytes)) {
            throw std::runtime_error("could not register session buffers with QNN");
        }
    }

    bool SendHello(int client) {
        iovec data{&hello_, sizeof(hello_)};
        alignas(cmsghdr) std::array<char, CMSG_SPACE(sizeof(int) * kSlotCount)> ancillary{};
        msghdr packet{};
        packet.msg_iov = &data;
        packet.msg_iovlen = 1;
        packet.msg_control = ancillary.data();
        packet.msg_controllen = ancillary.size();
        auto* rights = CMSG_FIRSTHDR(&packet);
        rights->cmsg_level = SOL_SOCKET;
        rights->cmsg_type = SCM_RIGHTS;
        rights->cmsg_len = CMSG_LEN(sizeof(int) * kSlotCount);
        std::memcpy(CMSG_DATA(rights), fds_.data(), sizeof(int) * kSlotCount);
        return sendmsg(client, &packet, MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof(hello_));
    }

    bool AcceptRequest(const Request& request) {
        if (request.session_id != hello_.session_id || request.slot_id >= kSlotCount ||
            request.generation <= generations_[request.slot_id]) {
            return false;
        }
        generations_[request.slot_id] = request.generation;
        return true;
    }

    bool ReleaseHandles() { return qnn_.DeregisterSharedInputs(); }

private:
    const RpcMemory& rpc_;
    QnnInferencer& qnn_;
    Hello hello_{};
    std::array<void*, kSlotCount> buffers_{};
    SlotFds fds_{};
    std::array<uint64_t, kSlotCount> generations_{};
};

struct Stats {
    unsigned long long sessions = 0;
    unsigned long long requests = 0;
    unsigned long long completed = 0;
    unsigned long long invalid_features = 0;
    unsigned long long protocol_errors = 0;
    unsigned long long execute_failures = 0;
    Clock::time_point next_report = Clock::now() + kStatsInterval;

    void Report(bool force = false) {
        const auto now = Clock::now();
        if (!force && now < next_report) return;
        std::printf("[ADAFACE_STATS] sessions=%llu requests=%llu completed=%llu "
                    "invalid_features=%llu protocol_errors=%llu execute_failures=%llu\n",
                    sessions, requests, completed, invalid_features, protocol_errors,
                    execute_failures);
        std::fflush(stdout);
        next_report = now + kStatsInterval;
    }
};

bool WaitReadable(int socket, Stats& stats) {
    while (!stop_requested) {
        stats.Report();
        pollfd event{socket, POLLIN, 0};
        const int ready = poll(&event, 1, kPollIntervalMs);
        if (ready > 0) return !stop_requested;
        if (ready < 0 && errno != EINTR) ThrowErrno("poll worker socket");
    }
    return false;
}

bool ReadEmbedding(const QnnInferencer& qnn, Result& result) {
    const auto* data = qnn.GetOutputData(0);
    double norm_squared = 0.0;
    for (std::size_t i = 0; i < result.embedding.size(); ++i) {
        const double value = data[i];
        if (!std::isfinite(value)) return false;
        norm_squared += value * value;
    }
    if (norm_squared <= 0.0) return false;
    const double inverse_norm = 1.0 / std::sqrt(norm_squared);
    std::transform(data, data + result.embedding.size(), result.embedding.begin(),
                   [inverse_norm](float value) { return static_cast<float>(value * inverse_norm); });
    return true;
}

void ServeRequests(int client, Session& session, QnnInferencer& qnn, Stats& stats) {
    while (WaitReadable(client, stats)) {
        Request request{};
        const auto received = recv(client, &request, sizeof(request), MSG_TRUNC);
        if (received < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (received <= 0) return;
        if (received != static_cast<ssize_t>(sizeof(request)) || !session.AcceptRequest(request)) {
            ++stats.protocol_errors;
            return;
        }

        ++stats.requests;
        if (!qnn.ExecuteSharedInput(request.slot_id)) {
            ++stats.execute_failures;
            stats.Report(true);
            throw std::runtime_error("QNN graph execution failed");
        }

        Result result{};
        result.request = request;
        if (!ReadEmbedding(qnn, result)) {
            result.status = 1;
            ++stats.invalid_features;
        }
        if (send(client, &result, sizeof(result), MSG_NOSIGNAL) !=
            static_cast<ssize_t>(sizeof(result))) {
            return;
        }
        ++stats.completed;
    }
}

struct Options {
    std::string socket_path;
    std::string model_path;
    uint32_t slots = kSlotCount;
    uint32_t device = 0;
};

uint32_t ParseNumber(std::string_view value) {
    uint32_t number = 0;
    const auto* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("expected an unsigned integer option value");
    }
    return number;
}

Options ParseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::runtime_error("missing option value");
        const std::string_view key = argv[i];
        const std::string_view value = argv[i + 1];
        if (key == "--socket") options.socket_path = value;
        else if (key == "--model") options.model_path = value;
        else if (key == "--slots") options.slots = ParseNumber(value);
        else if (key == "--device") options.device = ParseNumber(value);
        else throw std::runtime_error("unknown option " + std::string(key));
    }
    if (options.socket_path.empty() || options.model_path.empty() || options.slots != kSlotCount) {
        throw std::runtime_error("usage: aibox_adaface_worker --socket PATH --model PATH --slots 14 --device ID");
    }
    return options;
}

void Run(const Options& options) {
    InstallSignalHandlers();
    const auto allocation_bytes = AllocationBytes();
    const RpcMemory rpc;
    QnnInferencer qnn;
    if (!qnn.Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so",
                  options.model_path, options.device, true)) {
        throw std::runtime_error("could not initialize AdaFace on HTP");
    }
    const Listener listener(options.socket_path);
    std::printf("[ADAFACE_READY] socket=%s device=%u slots=%u tensor_bytes=%u allocation_bytes=%u "
                "input_memory=htp_shared_memhandle\n",
                options.socket_path.c_str(), options.device, kSlotCount, kTensorBytes,
                allocation_bytes);
    std::fflush(stdout);

    Stats stats;
    while (WaitReadable(listener.Get(), stats)) {
        const Socket client(accept4(listener.Get(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
        if (client.Get() < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
            ThrowErrno("accept AdaFace client");
        }
        Session session(rpc, qnn, allocation_bytes);
        session.Prepare();
        if (session.SendHello(client.Get())) {
            ++stats.sessions;
            ServeRequests(client.Get(), session, qnn, stats);
        }
        if (!session.ReleaseHandles()) {
            qnn.Destroy();
            throw std::runtime_error("could not release AdaFace shared input handles");
        }
    }
    stats.Report(true);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Run(ParseOptions(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[ADAFACE_ERROR] %s\n", error.what());
        return 1;
    }
}
