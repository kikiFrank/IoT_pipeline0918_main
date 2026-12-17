#include "AdaFaceClient.hpp"

#include <algorithm>
#include <numeric>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <time.h>
#include <unordered_map>
#include <unistd.h>

namespace aibox::adaface {
namespace {
constexpr unsigned kMaxInFlight = 2;
constexpr int64_t kReplyTimeoutUs = 3'000'000;

int64_t NowUs() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return int64_t{now.tv_sec} * 1'000'000 + now.tv_nsec / 1000;
}

enum class Phase { Free, Writing, Pending, InFlight, Poisoned };

struct Slot {
    Phase phase = Phase::Free;
    Request request;
    AdaFaceClient::ResultCallback callback;
    int64_t sent = 0;

    void Release() {
        phase = Phase::Free;
        callback = {};
    }
};

struct Session {
    Hello hello;
    std::array<int, kSlotCount> fds;
    std::array<Slot, kSlotCount> slots;
    uint64_t generation = 0;

    Session() { fds.fill(-1); }
    ~Session() {
        for (const int fd : fds) if (fd >= 0) close(fd);
    }
};

std::shared_ptr<Session> ReceivePool(int sock, Model model) {
    auto pool = std::make_shared<Session>();
    iovec payload{&pool->hello, sizeof(Hello)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int) * kSlotCount)]{};
    msghdr message{};
    message.msg_iov = &payload;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    const auto bytes = recvmsg(sock, &message, MSG_CMSG_CLOEXEC | MSG_TRUNC);
    if (bytes < 0) return {};

    unsigned count = 0;
    bool valid = true;
    for (auto* part = CMSG_FIRSTHDR(&message); part; part = CMSG_NXTHDR(&message, part)) {
        if (part->cmsg_level != SOL_SOCKET || part->cmsg_type != SCM_RIGHTS ||
            part->cmsg_len < CMSG_LEN(0)) {
            valid = false;
            continue;
        }
        const size_t size = part->cmsg_len - CMSG_LEN(0);
        for (size_t offset = 0; offset + sizeof(int) <= size; offset += sizeof(int)) {
            int fd;
            std::memcpy(&fd, CMSG_DATA(part) + offset, sizeof(fd));
            if (count < kSlotCount) pool->fds[count++] = fd;
            else { close(fd); valid = false; }
        }
    }
    const auto& hello = pool->hello;
    const auto magic = model == Model::OsNet ? kOsNetMagic : kMagic;
    const auto tensor_bytes = model == Model::OsNet ? kOsNetTensorBytes : kTensorBytes;
    if (!valid || bytes != sizeof(Hello) || message.msg_flags & (MSG_TRUNC | MSG_CTRUNC) ||
        count != kSlotCount || hello.magic != magic || hello.session_id == 0 ||
        hello.slot_count != kSlotCount || hello.tensor_bytes != tensor_bytes ||
        hello.allocation_bytes < tensor_bytes || hello.allocation_bytes > 1024 * 1024)
        return {};
    return pool;
}

bool IsEmbedding(const Result& result) {
    if (result.status != 0) return false;
    float norm_squared = 0;
    for (const float value : result.embedding) {
        if (!std::isfinite(value)) return false;
        norm_squared += value * value;
    }
    return norm_squared > 0.8f && norm_squared < 1.2f;
}
}  // namespace

struct AdaFaceClient::State {
    std::string path;
    const Model model;
    const char* const tag;
    int64_t interval_us;
    int wake;
    bool trace_results = false;
    std::atomic<bool> stop{false};
    std::thread thread;
    std::mutex mutex;
    std::shared_ptr<Session> active;
    std::unordered_map<std::string, int64_t> last_sample;
    std::atomic<uint64_t> contention{0};
    uint64_t accepted = 0, sent = 0, completed = 0, full = 0, replaced = 0;
    uint64_t gpu_errors = 0, failed = 0, mismatch = 0, disconnected = 0;
    unsigned peak = 0;
    std::array<int64_t, 512> latency{};
    unsigned latency_count = 0, latency_pos = 0;
    int64_t last_report = 0;

    State(const char* socket, int ms, Model selected)
        : path(socket), model(selected), tag(model == Model::OsNet ? "OSNET" : "ADAFACE"), interval_us(ms * 1000), wake(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
        const char* trace = std::getenv(model == Model::OsNet ? "AIBOX_OSNET_TRACE_RESULTS" : "AIBOX_ADAFACE_TRACE_RESULTS");
        trace_results = trace && std::strcmp(trace, "1") == 0;
        if (wake >= 0) thread = std::thread(&State::Run, this);
        else std::perror("embedding worker eventfd");
    }

    ~State() {
        stop = true;
        Wake();
        if (thread.joinable()) thread.join();
        if (wake >= 0) close(wake);
    }

    void Wake() const {
        const uint64_t one = 1;
        if (wake >= 0 && write(wake, &one, sizeof(one)) < 0 && errno != EAGAIN && errno != EINTR)
            std::perror("embedding worker wake");
    }

    void ReadWake() const {
        uint64_t value;
        if (read(wake, &value, sizeof(value)) < 0 && errno != EAGAIN && errno != EINTR)
            std::perror("embedding worker wake read");
    }

    bool Poll(int sock, short flags, int timeout_ms, short& out) const {
        pollfd fds[]{{wake, POLLIN, 0}, {sock, flags, 0}};
        const int n = poll(fds, 2, timeout_ms);
        if (fds[0].revents & POLLIN) ReadWake();
        out = fds[1].revents;
        return !stop && (n >= 0 || errno == EINTR);
    }

    bool HasPending(const Session& pool) const {
        unsigned in_flight = 0;
        bool pending = false;
        for (const auto& slot : pool.slots) {
            pending |= slot.phase == Phase::Pending;
            in_flight += slot.phase == Phase::InFlight;
        }
        return pending && in_flight < kMaxInFlight;
    }

    bool SendPending(int fd, Session& pool) {
        std::lock_guard lock(mutex);
        if (!HasPending(pool)) return true;
        Slot* next = nullptr;
        for (auto& slot : pool.slots) {
            if (slot.phase == Phase::Pending &&
                (!next || slot.request.generation < next->request.generation)) next = &slot;
        }
        const auto n = send(fd, &next->request, sizeof(Request), MSG_NOSIGNAL);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) return true;
        if (n != sizeof(Request)) return false;
        next->phase = Phase::InFlight;
        next->sent = NowUs();
        ++sent;
        return true;
    }

    bool ReceiveResult(int fd, Session& pool) {
        Result result{};
        const auto len = recv(fd, &result, sizeof(result), MSG_TRUNC);
        if (len < 0 && (errno == EAGAIN || errno == EINTR)) return true;
        if (len != sizeof(Result)) return false;
        ResultCallback callback;
        const auto now = NowUs();
        int64_t latency_us = -1;
        {
            std::lock_guard lock(mutex);
            const auto slot_id = result.request.slot_id;
            if (result.request.session_id != pool.hello.session_id || slot_id >= kSlotCount) {
                ++mismatch;
                return false;
            }
            auto& slot = pool.slots[slot_id];
            if (slot.phase != Phase::InFlight || std::memcmp(&slot.request, &result.request, sizeof(Request)) != 0) {
                ++mismatch;
                return false;
            }
            if (IsEmbedding(result)) {
                ++completed;
                latency_us = now - slot.request.sample_mono_us;
                latency[latency_pos] = latency_us;
                latency_pos = (latency_pos + 1) % latency.size();
                latency_count = std::min(latency_count + 1, static_cast<unsigned>(latency.size()));
                callback = std::move(slot.callback);
            } else {
                ++failed;
            }
            slot.Release();
        }
        if (trace_results && latency_us >= 0) {
            const auto& request = result.request;
            fprintf(stderr, "[%s_RESULT] mono_us=%lld latency_us=%lld camera=%s frame=%llu %s=%u "
                            "session=%llu slot=%u generation=%llu\n",
                    tag, static_cast<long long>(now), static_cast<long long>(latency_us), request.camera_id,
                    static_cast<unsigned long long>(request.frame_id),
                    model == Model::OsNet ? "track" : "face", request.face_index,
                    static_cast<unsigned long long>(request.session_id), request.slot_id,
                    static_cast<unsigned long long>(request.generation));
        }
        if (callback) callback(result);
        return true;
    }

    void Report(int64_t now) {
        if (now - last_report < 1'000'000) return;
        last_report = now;
        std::lock_guard lock(mutex);
        auto sorted = latency;
        std::sort(sorted.begin(), sorted.begin() + latency_count);
        const auto percentile = [&](unsigned percent) {
            return latency_count ? sorted[((latency_count * percent + 99) / 100) - 1] / 1000.0 : 0.0;
        };
        const auto mean = latency_count ?
            std::accumulate(sorted.begin(), sorted.begin() + latency_count, 0.0) / latency_count / 1000.0 : 0.0;
        fprintf(stderr, "[%s] mono_us=%lld accepted=%llu sent=%llu done=%llu pool_full=%llu "
                        "replaced=%llu contention=%llu gpu_errors=%llu failed=%llu mismatch=%llu "
                        "disconnects=%llu peak=%u mean_ms=%.2f p95_ms=%.2f p99_ms=%.2f max_ms=%.2f\n",
                tag, static_cast<long long>(now), static_cast<unsigned long long>(accepted),
                static_cast<unsigned long long>(sent), static_cast<unsigned long long>(completed),
                static_cast<unsigned long long>(full), static_cast<unsigned long long>(replaced),
                static_cast<unsigned long long>(contention.load()), static_cast<unsigned long long>(gpu_errors),
                static_cast<unsigned long long>(failed), static_cast<unsigned long long>(mismatch),
                static_cast<unsigned long long>(disconnected), peak, mean, percentile(95),
                percentile(99), percentile(100));
    }

    void Serve(int fd, const std::shared_ptr<Session>& pool) {
        {
            std::lock_guard lock(mutex);
            active = pool;
        }
        fprintf(stderr, "[%s_SESSION] connected session=%llu slots=%u\n", tag,
                static_cast<unsigned long long>(pool->hello.session_id), pool->hello.slot_count);
        for (;;) {
            bool pending;
            {
                std::lock_guard lock(mutex);
                pending = HasPending(*pool);
            }
            short events = 0;
            if (!Poll(fd, POLLIN | (pending ? POLLOUT : 0), 50, events) ||
                events & (POLLERR | POLLHUP | POLLNVAL)) break;
            if (events & POLLIN && !ReceiveResult(fd, *pool)) break;
            if (events & POLLOUT && !SendPending(fd, *pool)) break;
            const auto now = NowUs();
            bool expired;
            {
                std::lock_guard lock(mutex);
                expired = std::any_of(pool->slots.begin(), pool->slots.end(), [&](const Slot& slot) {
                    return slot.phase == Phase::InFlight && now - slot.sent > kReplyTimeoutUs;
                });
            }
            if (expired) {
                fprintf(stderr, "[%s_SESSION] result timeout; closing session\n", tag);
                break;
            }
            Report(now);
        }
        std::lock_guard lock(mutex);
        active.reset();
        ++disconnected;
    }

    void Run() {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (path.size() >= sizeof(address.sun_path)) {
            fprintf(stderr, "[%s_SESSION] socket path too long\n", tag);
            return;
        }
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        while (!stop) {
            const int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            if (fd >= 0) {
                if (connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0) {
                    const auto limit = NowUs() + 2'000'000;
                    short events = 0;
                    while (!stop && NowUs() < limit && Poll(fd, POLLIN, 100, events)) {
                        if (events & POLLIN) {
                            if (auto pool = ReceivePool(fd, model)) Serve(fd, pool);
                            break;
                        }
                        if (events & (POLLERR | POLLHUP | POLLNVAL)) break;
                    }
                }
                close(fd);
            }
            short ignored = 0;
            Poll(-1, 0, 200, ignored);
        }
    }
};

AdaFaceClient::AdaFaceClient(const char* socket, int interval_ms, Model model)
    : state_(std::make_unique<State>(socket, interval_ms, model)) {}
AdaFaceClient::~AdaFaceClient() = default;

AdaFaceClient* AdaFaceClient::Get(Model model) {
    const auto make = [](Model selected) -> std::unique_ptr<AdaFaceClient> {
        const bool osnet = selected == Model::OsNet;
        const char* socket = std::getenv(osnet ? "AIBOX_OSNET_SOCKET" : "AIBOX_ADAFACE_SOCKET");
        if (!socket || !*socket) return {};
        int interval = kSampleIntervalMs;
        if (const char* value = std::getenv(osnet ? "AIBOX_OSNET_SAMPLE_MS" : "AIBOX_ADAFACE_SAMPLE_MS")) {
            const auto parsed = std::strtol(value, nullptr, 10);
            if (parsed >= 1 && parsed <= 60'000) interval = static_cast<int>(parsed);
        }
        return std::unique_ptr<AdaFaceClient>(new AdaFaceClient(socket, interval, selected));
    };
    if (model == Model::OsNet) {
        static const auto osnet = make(Model::OsNet);
        return osnet.get();
    }
    static const auto adaface = make(Model::AdaFace);
    return adaface.get();
}

namespace {
bool HasAdaptiveCapacity(const Session& pool, std::string_view camera) {
    // Batch 1 can send two requests ahead. Keep a small backlog so submitted
    // crops can finish before tracks close and cameras don't replace each other.
    unsigned occupied = 0;
    for (const auto& slot : pool.slots) {
        if (slot.phase != Phase::Free) ++occupied;
        if ((slot.phase == Phase::Writing || slot.phase == Phase::Pending) &&
            camera == slot.request.camera_id) return false;
    }
    return occupied < 4;
}
}  // namespace

bool AdaFaceClient::CanSubmit(std::string_view camera) {
    auto& state = *state_;
    std::unique_lock lock(state.mutex, std::try_to_lock);
    return lock && state.active && HasAdaptiveCapacity(*state.active, camera);
}

bool AdaFaceClient::Submit(std::string_view camera, uint64_t frame, uint64_t pts,
                          int64_t sample_us, uint32_t face, Writer writer, ResultCallback result,
                          bool adaptive) {
    if (camera.empty() || camera.size() >= kCameraIdSize) return false;
    auto& state = *state_;
    Request request{};
    std::shared_ptr<Session> pool;
    {
        std::unique_lock lock(state.mutex, std::try_to_lock);
        if (!lock) { ++state.contention; return false; }
        if (!(pool = state.active)) return false;
        if (adaptive && !HasAdaptiveCapacity(*pool, camera)) return false;
        auto& last = state.last_sample[std::string(camera)];
        if (!adaptive && sample_us >= last && sample_us - last < state.interval_us) return false;
        const auto free = std::find_if(pool->slots.begin(), pool->slots.end(),
                                      [](const Slot& slot) { return slot.phase == Phase::Free; });
        if (free == pool->slots.end()) { ++state.full; return false; }
        last = sample_us;
        request.session_id = pool->hello.session_id;
        request.generation = ++pool->generation;
        request.frame_id = frame;
        request.pts_ns = pts;
        request.sample_mono_us = sample_us;
        request.slot_id = static_cast<uint32_t>(free - pool->slots.begin());
        request.face_index = face;
        std::memcpy(request.camera_id, camera.data(), camera.size());
        free->phase = Phase::Writing;
        free->request = request;
        const unsigned occupied = std::count_if(pool->slots.begin(), pool->slots.end(),
                                             [](const Slot& slot) { return slot.phase != Phase::Free; });
        state.peak = std::max(state.peak, occupied);
    }
    auto written = TensorWrite::Uncertain;
    try {
        written = writer(request.session_id, request.slot_id, pool->fds[request.slot_id],
                         pool->hello.allocation_bytes);
    } catch (const std::exception& error) {
        fprintf(stderr, "[%s_SESSION] tensor writer interrupted: %s\n", state.tag, error.what());
    }
    {
        std::lock_guard lock(state.mutex);
        auto& slot = pool->slots[request.slot_id];
        if (written != TensorWrite::Complete) {
            ++state.gpu_errors;
            if (written == TensorWrite::Uncertain) slot.phase = Phase::Poisoned;
            else slot.Release();
            return false;
        }
        if (pool != state.active) {
            slot.Release();
            return false;
        }
        for (auto& older : pool->slots) {
            if (!adaptive && older.phase == Phase::Pending &&
                std::strcmp(older.request.camera_id, request.camera_id) == 0) {
                older.Release();
                ++state.replaced;
            }
        }
        slot.callback = std::move(result);
        slot.phase = Phase::Pending;
        ++state.accepted;
    }
    state.Wake();
    return true;
}

}  // namespace aibox::adaface
