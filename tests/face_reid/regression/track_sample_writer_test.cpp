#include "aibox/media/TrackSampleWriter.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <unistd.h>

int main() {
    namespace fs = std::filesystem;
    using namespace aibox::media;
    std::string name = (fs::temp_directory_path() / "aibox-samples-XXXXXX").string();
    if (!mkdtemp(name.data())) return EXIT_FAILURE;
    const fs::path root(name);
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    auto image = std::make_shared<SampleImage>();
    image->width = 16;
    image->height = 24;
    image->rgb.resize(16*24*3, 65);
    TrackSample sample{};
    sample.camera = "cam-001";
    sample.session = "session";
    sample.track = "track";
    sample.box_run = "run";
    sample.person = 42;
    sample.frame = 17;
    sample.timestamp_ms = 1797225600123;
    sample.frame_width = 640;
    sample.frame_height = 360;
    sample.bbox = {100, 50, 180, 250};
    sample.feature[1] = 1;
    sample.image = image;
    {
        TrackSampleWriter writer(root);
        if (!writer.TryEnqueue(sample)) return EXIT_FAILURE;
        writer.Stop();
    }
    sample.feature[0] = 1;
    {
        TrackSampleWriter writer(root);
        if (!writer.TryEnqueue(sample)) return EXIT_FAILURE;
        writer.Stop();
    }
    const auto group = root/"best_body"/"cam-001"/"2026-12-14"/"session_track_17";
    std::ifstream npy(group/"sample.npy", std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(npy)), {});
    if (data.compare(0, 8, "\x93NUMPY\x01\x00", 8) != 0 || data.size() < 10) return EXIT_FAILURE;
    const auto offset = 10 + static_cast<unsigned char>(data[8]) +
                        256 * static_cast<unsigned char>(data[9]);
    if (data.size() != offset + 2048 || data.compare(offset, 8, "\0\0\0\0\0\0\x80\x3f", 8) != 0)
        return EXIT_FAILURE;
    std::ifstream json(group/"sample.json");
    const std::string meta((std::istreambuf_iterator<char>(json)), {});
    if (!fs::is_regular_file(group/"sample.jpg") || meta.find("\"P000042\"") == std::string::npos ||
        meta.find("\"frame_id\":17") == std::string::npos) return EXIT_FAILURE;
    const auto day = group.parent_path();
    const auto orphan = day/".track-sample-previous_track_88";
    const auto foreign = day/".track-sample-other";
    fs::create_directory(orphan);
    fs::create_directory(foreign);
    std::ofstream(orphan/"sample.npy") << "partial";
    std::ofstream(foreign/"unrelated") << "sentinel";
    const auto outside = root/"outside";
    fs::create_directory(outside);
    std::ofstream(outside/"keep") << "unmanaged";
    fs::create_directory_symlink(outside, day/".track-sample-old_track_5");
    fs::last_write_time(group, fs::file_time_type::clock::now() - std::chrono::hours(25));
    {
        TrackSampleWriter writer(root);
        auto invalid = sample;
        invalid.feature.fill(0);
        if (writer.TryEnqueue(invalid)) return EXIT_FAILURE;
        writer.Stop();
        writer.Stop();
    }
    return !fs::exists(group) && !fs::exists(orphan) && fs::exists(foreign/"unrelated") &&
           fs::exists(outside/"keep") ? EXIT_SUCCESS : EXIT_FAILURE;
}
