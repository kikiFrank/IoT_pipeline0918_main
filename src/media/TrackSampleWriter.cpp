#include "aibox/media/TrackSampleWriter.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <csetjmp>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <locale>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <jpeglib.h>
#include <sys/stat.h>

namespace aibox::media {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
constexpr size_t kQueueBytes = 6 * 1024 * 1024;
// Seven cameras can close dozens of tracks together. Keep the same RGB byte budget.
constexpr size_t kQueueItems = 128;
constexpr uintmax_t kDiskQuota = 64 * 1024 * 1024;
constexpr uintmax_t kFreeFloor = 256 * 1024 * 1024;

bool Identifier(const std::string& s) {
    return !s.empty() && s.size() < 96 && std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
               (c >= 'A' && c <= 'Z') || c == '_' || c == '-';
    });
}

bool PrivateDirectory(const fs::path& path) {
    std::error_code ec;
    if (fs::is_directory(fs::symlink_status(path, ec))) return true;
    return ::mkdir(path.c_str(), 0700) == 0;
}

bool Bytes(const fs::path& file, const char* data, size_t size) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(data, static_cast<std::streamsize>(size));
    out.close();
    return out.good() && ::chmod(file.c_str(), 0600) == 0;
}

bool Npy(const fs::path& file, const reid::BodyFeature& feature) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (512,), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header.push_back('\n');
    std::string data("\x93NUMPY\x01\x00", 8);
    data.push_back(static_cast<char>(header.size() & 255));
    data.push_back(static_cast<char>(header.size() >> 8));
    data += header;
    for (const float value : feature) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (unsigned shift = 0; shift < 32; shift += 8)
            data.push_back(static_cast<char>((bits >> shift) & 255));
    }
    return Bytes(file, data.data(), data.size());
}

struct JpegError {
    jpeg_error_mgr base;
    std::jmp_buf jump;
};

void JpegFailed(j_common_ptr info) {
    auto* error = reinterpret_cast<JpegError*>(info->err);
    std::longjmp(error->jump, 1);
}

bool EncodeJpeg(std::FILE* output, const SampleImage& image) {
    // libjpeg can invoke error_exit from any operation. No RAII object crosses
    // the jump. The error manager and codec live outside the setjmp frame.
    struct Codec {
        jpeg_compress_struct compressor{};
        JpegError error{};
    };
    auto codec = std::make_unique<Codec>();
    auto& jpeg = codec->compressor;
    jpeg.err = jpeg_std_error(&codec->error.base);
    codec->error.base.error_exit = JpegFailed;
    if (setjmp(codec->error.jump)) {
        jpeg_destroy_compress(&jpeg);
        return false;
    }
    jpeg_create_compress(&jpeg);
    jpeg_stdio_dest(&jpeg, output);
    jpeg.image_width = image.width;
    jpeg.image_height = image.height;
    jpeg.input_components = 3;
    jpeg.in_color_space = JCS_RGB;
    jpeg_set_defaults(&jpeg);
    jpeg_set_quality(&jpeg, 92, TRUE);
    jpeg_start_compress(&jpeg, TRUE);
    while (jpeg.next_scanline < image.height) {
        JSAMPROW row = const_cast<JSAMPROW>(image.rgb.data() + size_t{jpeg.next_scanline} * image.width * 3);
        jpeg_write_scanlines(&jpeg, &row, 1);
    }
    jpeg_finish_compress(&jpeg);
    jpeg_destroy_compress(&jpeg);
    return true;
}

bool Jpeg(const fs::path& path, const SampleImage& image) {
    std::FILE* output = std::fopen(path.c_str(), "wb");
    if (!output) return false;
    const bool ok = EncodeJpeg(output, image);
    return std::fclose(output) == 0 && ok && ::chmod(path.c_str(), 0600) == 0;
}

std::string Json(const TrackSample& s) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(9) << "{\"schema_version\":1,\"kind\":\"" << (s.face ? "face" : "body")
        << "\",\"camera_id\":\"" << s.camera << "\",\"session_id\":\"" << s.session
        << "\",\"track_id\":\"" << s.track << "\",\"box_run_id\":\"" << s.box_run << "\",\"box_person_id\":";
    if (s.person && !s.face) out << "\"P" << std::setfill('0') << std::setw(6) << s.person << '"';
    else out << "null";
    if (!s.face) {
        out << ",\"identity_status\":\"" << reid::StatusName(s.identity.status)
            << "\",\"identity_reason\":\"" << s.identity.reason << "\",\"temporary_reid_id\":";
        if (s.temporary) out << "\"T" << s.temporary << '"';
        else out << "null";
        out << ",\"similarity\":";
        if (s.identity.score > -1) out << s.identity.score;
        else out << "null";
        out << ",\"margin\":" << s.identity.margin << ",\"sample_count\":" << s.identity_samples;
    }
    out << ",\"frame_id\":" << s.frame << ",\"timestamp_ms\":" << s.timestamp_ms
        << ",\"frame_size\":[" << s.frame_width << ',' << s.frame_height << "],\"bbox\":["
        << s.bbox[0] << ',' << s.bbox[1] << ',' << s.bbox[2] << ',' << s.bbox[3]
        << "],\"crop_size\":[" << s.image->width << ',' << s.image->height << "],\"embedding_model\":\""
        << (s.face ? "adaface_ir50_w8a16_bgr112_v2" : "osnet_x1_0_w8a16_rgb_v1")
        << "\",\"quality\":{";
    if (s.face) out << "\"geometry\":" << s.geometry << ",\"fiqa_raw\":" << s.fiqa
                    << ",\"detection\":" << s.detection;
    else out << "\"body\":" << s.body.body << ",\"size\":" << s.body.size
             << ",\"aspect\":" << s.body.aspect << ",\"sharpness\":" << s.body.sharpness
             << ",\"detection\":" << s.body.detection << ",\"occlusion_iou\":" << s.body.occlusion_iou;
    out << "}}\n";
    return out.str();
}

struct Saved {
    fs::path path;
    fs::file_time_type time;
    uintmax_t bytes;
};

bool OwnGroup(const fs::path& dir, bool staging) {
    auto key = dir.filename().string();
    if (staging) key.erase(0, std::strlen(".track-sample-"));
    const auto last = key.rfind('_');
    if (last == std::string::npos || last == 0 || last + 1 == key.size() ||
        key.find_first_not_of("0123456789", last+1) != std::string::npos) return false;
    const auto first = key.find('_');
    if (first == last || !Identifier(key.substr(0, first)) ||
        !Identifier(key.substr(first+1, last-first-1))) return false;
    for (const auto& item : fs::directory_iterator(dir)) {
        const auto name = item.path().filename();
        if (!fs::is_regular_file(item.symlink_status()) ||
            (name != "sample.jpg" && name != "sample.json" && name != "sample.npy")) return false;
    }
    return true;
}

bool Complete(const fs::path& p) {
    return fs::is_regular_file(fs::symlink_status(p / "sample.jpg")) &&
           fs::is_regular_file(fs::symlink_status(p / "sample.npy")) &&
           fs::is_regular_file(fs::symlink_status(p / "sample.json"));
}

std::vector<Saved> Inventory(const fs::path& root, bool recover) {
    std::vector<Saved> result;
    if (!fs::is_directory(fs::symlink_status(root))) return result;
    for (const auto& camera : fs::directory_iterator(root)) {
        if (!fs::is_directory(camera.symlink_status()) || !Identifier(camera.path().filename().string())) continue;
        for (const auto& day : fs::directory_iterator(camera.path())) {
            const auto date = day.path().filename().string();
            if (!fs::is_directory(day.symlink_status()) || date.size() != 10 ||
                date[4] != '-' || date[7] != '-' || date.find_first_not_of("0123456789-") != std::string::npos)
                continue;
            for (const auto& group : fs::directory_iterator(day.path())) {
                if (!fs::is_directory(group.symlink_status())) continue;
                if (group.path().filename().string().rfind(".track-sample-", 0) == 0) {
                    if (recover && OwnGroup(group.path(), true)) fs::remove_all(group.path());
                } else if (Complete(group.path()) && OwnGroup(group.path(), false)) {
                    uintmax_t bytes = 0;
                    for (const auto* name : {"sample.jpg", "sample.npy", "sample.json"})
                        bytes += fs::file_size(group.path() / name);
                    result.push_back({group.path(), group.last_write_time(), bytes});
                }
            }
        }
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.time < b.time; });
    return result;
}

// Single writer owns this inventory. Rescan periodically, not twice per
// frame, so that queued work stays bounded as the directory fills.
struct InventoryCache {
    std::deque<Saved> saved;
    uintmax_t used = 0;
    bool initialized = false;

    void Refresh(const fs::path& root, bool recover) {
        const auto groups = Inventory(root, recover);
        saved.assign(groups.begin(), groups.end());
        used = 0;
        for (const auto& group : saved) used += group.bytes;
        initialized = true;
    }
};

bool MakeRoom(InventoryCache& cache, const fs::path& root, uintmax_t incoming) {
    if (!cache.initialized) cache.Refresh(root, false);
    auto& saved = cache.saved;
    auto& used = cache.used;
    const auto expiry = fs::file_time_type::clock::now() - 24h;
    auto free = fs::space(root).available;
    while (!saved.empty()) {
        const auto& group = saved.front();
        if (group.time >= expiry && used + incoming <= kDiskQuota && free >= kFreeFloor + incoming) break;
        // Revalidate the path after the last inventory scan.
        if (!fs::is_directory(fs::symlink_status(group.path.parent_path().parent_path())) ||
            !fs::is_directory(fs::symlink_status(group.path.parent_path())) ||
            !fs::is_directory(fs::symlink_status(group.path)) ||
            !Complete(group.path) || !OwnGroup(group.path, false)) {
            cache.initialized = false;
            return false;
        }
        fs::remove_all(group.path);
        used -= group.bytes;
        saved.pop_front();
        free = fs::space(root).available;
    }
    return used + incoming <= kDiskQuota && free >= kFreeFloor + incoming;
}

enum class SaveResult { Saved, Duplicate, NoSpace, Error };

SaveResult Save(InventoryCache& cache, const fs::path& root, const TrackSample& s) {
    const auto seconds = static_cast<std::time_t>(s.timestamp_ms / 1000);
    std::tm time{};
    char date[16]{};
    if (!Identifier(s.camera) || !Identifier(s.session) || !Identifier(s.track) || !Identifier(s.box_run) ||
        !gmtime_r(&seconds, &time) || !std::strftime(date, sizeof(date), "%Y-%m-%d", &time))
        return SaveResult::Error;
    const auto parent = root / s.camera / date;
    if (!PrivateDirectory(root) || !PrivateDirectory(root / s.camera) || !PrivateDirectory(parent))
        return SaveResult::Error;
    const auto key = s.session + "_" + s.track + "_" + std::to_string(s.frame);
    const auto target = parent / key;
    if (fs::exists(fs::symlink_status(target)))
        return fs::is_directory(fs::symlink_status(target)) && Complete(target) ?
            SaveResult::Duplicate : SaveResult::Error;
    const auto staging = parent / (".track-sample-" + key);
    // RGB byte count plus metadata is a conservative admission budget for
    // normal crops. Recheck the actual encoded count before committing.
    if (!MakeRoom(cache, root, s.image->rgb.size() + 8192)) return SaveResult::NoSpace;
    if (::mkdir(staging.c_str(), 0700) != 0) return SaveResult::Error;
    struct Staging {
        fs::path path;
        ~Staging() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{staging};
    const auto json = Json(s);
    if (!Jpeg(staging / "sample.jpg", *s.image) || !Npy(staging / "sample.npy", s.feature) ||
        !Bytes(staging / "sample.json", json.data(), json.size())) return SaveResult::Error;
    const auto bytes = fs::file_size(staging / "sample.jpg") + fs::file_size(staging / "sample.npy") + json.size();
    if (!MakeRoom(cache, root, bytes)) return SaveResult::NoSpace;
    fs::rename(staging, target);
    cache.saved.push_back({target, fs::last_write_time(target), bytes});
    cache.used += bytes;
    return SaveResult::Saved;
}

}  // namespace

struct TrackSampleWriter::State {
    explicit State(fs::path path) : media(std::move(path)), worker(&State::Run, this) {}

    fs::path media;
    InventoryCache face_cache, body_cache;
    std::mutex lock;
    std::condition_variable ready;
    std::deque<TrackSample> queue;
    size_t bytes = 0, peak = 0, peak_bytes = 0;
    bool stopping = false, in_progress = false;
    std::chrono::steady_clock::time_point deadline{};
    std::atomic_uint dropped{0};
    unsigned saved = 0, duplicate = 0, failed = 0, low_space = 0;
    std::thread worker;

    void Maintain(bool recover) {
        try {
            for (const auto* name : {"best_face", "best_body"}) {
                const auto path = media / name;
                if (!fs::is_directory(fs::symlink_status(path))) continue;
                auto& cache = std::strcmp(name, "best_face") == 0 ? face_cache : body_cache;
                cache.Refresh(path, recover);
                MakeRoom(cache, path, 0);
            }
        } catch (const fs::filesystem_error& e) {
            std::fprintf(stderr, "[TRACK_SAMPLE] quota check failed: %s\n", e.what());
        }
    }

    void Run() {
        Maintain(true);
        auto next_cleanup = std::chrono::steady_clock::now() + 60s;
        for (;;) {
            std::unique_lock guard(lock);
            ready.wait_until(guard, next_cleanup, [&] { return stopping || !queue.empty(); });
            const auto now = std::chrono::steady_clock::now();
            if (stopping && (queue.empty() || now >= deadline)) {
                dropped += static_cast<unsigned>(queue.size());
                queue.clear();
                break;
            }
            if (now >= next_cleanup && !stopping) {
                next_cleanup = now + 60s;
                guard.unlock();
                Maintain(false);
                continue;
            }
            if (queue.empty()) continue;
            auto sample = std::move(queue.front());
            queue.pop_front();
            in_progress = true;
            guard.unlock();
            const auto start = std::chrono::steady_clock::now();
            try {
                switch (Save(sample.face ? face_cache : body_cache,
                             media / (sample.face ? "best_face" : "best_body"), sample)) {
                case SaveResult::Saved: ++saved; break;
                case SaveResult::Duplicate: ++duplicate; break;
                case SaveResult::NoSpace: ++low_space; break;
                case SaveResult::Error: ++failed; break;
                }
            } catch (const std::exception& e) {
                if (failed++ == 0) std::fprintf(stderr, "[TRACK_SAMPLE] write failed: %s\n", e.what());
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            if (elapsed >= 50'000)
                std::fprintf(stderr, "[TRACK_SAMPLE] slow_write_us=%lld camera=%s frame=%llu\n",
                    static_cast<long long>(elapsed), sample.camera.c_str(),
                    static_cast<unsigned long long>(sample.frame));
            guard.lock();
            bytes -= sample.image->rgb.size();
            in_progress = false;
        }
    }
};

TrackSampleWriter::TrackSampleWriter(fs::path root) : state_(std::make_unique<State>(std::move(root))) {}
TrackSampleWriter::~TrackSampleWriter() { Stop(); }

bool TrackSampleWriter::TryEnqueue(TrackSample sample) {
    auto& s = *state_;
    if (!sample.image || !sample.image->width || !sample.image->height ||
        sample.image->width > 256 || sample.image->height > 256 ||
        sample.image->rgb.size() != size_t{sample.image->width} * sample.image->height * 3 ||
        !reid::Normalize(sample.feature) ||
        !std::all_of(sample.bbox.begin(), sample.bbox.end(), [](double v) { return std::isfinite(v); })) {
        ++s.dropped;
        return false;
    }
    const auto size = sample.image->rgb.size();
    // Only move queue entries under this mutex. Encoding, cleanup and all
    // filesystem calls run unlocked. A consumer pop must not lose a sibling.
    std::lock_guard guard(s.lock);
    if (s.stopping || s.queue.size() + s.in_progress >= kQueueItems || s.bytes + size > kQueueBytes) {
        ++s.dropped;
        return false;
    }
    s.queue.push_back(std::move(sample));
    s.bytes += size;
    s.peak = std::max(s.peak, s.queue.size() + s.in_progress);
    s.peak_bytes = std::max(s.peak_bytes, s.bytes);
    s.ready.notify_one();
    return true;
}

void TrackSampleWriter::Stop() {
    auto& s = *state_;
    {
        std::lock_guard guard(s.lock);
        if (s.stopping) return;
        s.stopping = true;
        s.deadline = std::chrono::steady_clock::now() + 2s;
    }
    s.ready.notify_one();
    s.worker.join();
    std::fprintf(stderr, "[TRACK_SAMPLE] saved=%u duplicate=%u failed=%u low_space=%u dropped=%u "
                         "queue_peak=%zu bytes_peak=%zu\n",
                 s.saved, s.duplicate, s.failed, s.low_space, s.dropped.load(), s.peak, s.peak_bytes);
}

}  // namespace aibox::media
