// Offline paired SCRFD test on the target. Each manifest row contains a path
// to one packed 1920x1080 NV12 frame, followed by zero or more x y w h tuples
// in source pixels. Relative paths resolve against the manifest directory.
// Example: cam006_01.nv12 110 240 355 660 1024 120 210 735
#include "../async/face_async_types.hpp"
#include "../FaceProcessor.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <linux/dma-buf.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t width = 1920, height = 1080;
constexpr uint32_t bytes = width * height * 3 / 2;

void syncWrite(int fd, uint64_t flag) {
    dma_buf_sync sync{DMA_BUF_SYNC_WRITE | flag};
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) < 0) {
        if (errno != EINTR && errno != EAGAIN)
            throw std::runtime_error("DMA buffer synchronization failed");
    }
}

void load(const std::filesystem::path& path, face_infer::DmaBuffer& dma) {
    std::ifstream in(path, std::ios::binary);
    if (!in || std::filesystem::file_size(path) != bytes)
        throw std::runtime_error("expected one 3110400-byte NV12 frame: " + path.string());
    syncWrite(dma.fd(), DMA_BUF_SYNC_START);
    in.read(static_cast<char*>(dma.data()), bytes);
    syncWrite(dma.fd(), DMA_BUF_SYNC_END);
    if (!in) throw std::runtime_error("NV12 read failed: " + path.string());
}

std::vector<face_async::PersonBox> peopleFrom(std::istringstream& row) {
    std::vector<face_async::PersonBox> people;
    while (!(row >> std::ws).eof()) {
        face_async::PersonBox box{};
        if (!(row >> box.x >> box.y >> box.w >> box.h) ||
            !box.w || !box.h || box.x >= width || box.y >= height ||
            box.w > width - box.x || box.h > height - box.y)
            throw std::runtime_error("malformed or out-of-bounds person ROI");
        box.track_id = static_cast<uint32_t>(people.size() + 1);
        people.push_back(box);
    }
    return people;
}

void boxes(std::ostream& out, const std::vector<face_infer::FaceResult>& results) {
    out << '[';
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& b = results[i].det;
        if (!std::isfinite(b.score) || !(b.x1 >= 0 && b.x2 <= width && b.x2 > b.x1 &&
                                        b.y1 >= 0 && b.y2 <= height && b.y2 > b.y1))
            throw std::runtime_error("invalid restored SCRFD detection");
        if (i) out << ',';
        out << '[' << b.x1 << ',' << b.y1 << ',' << b.x2 << ',' << b.y2 << ',' << b.score << ']';
    }
    out << ']';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5 || (argc == 5 && std::string(argv[4]) != "0" &&
                              std::string(argv[4]) != "1")) {
        std::fprintf(stderr, "usage: %s SCRFD.bin KERNEL_DIR MANIFEST [0|1]\n", argv[0]);
        return 2;
    }
    size_t lineNo = 0;
    try {
        // Reserve a clean JSONL stream even when vendor libraries print to stdout.
        std::unique_ptr<FILE, decltype(&std::fclose)> report(
            fdopen(dup(STDOUT_FILENO), "w"), std::fclose);
        if (!report || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot open report stream");
        const std::filesystem::path manifest(argv[3]);
        std::ifstream input(manifest);
        if (!input) throw std::runtime_error("cannot open manifest");
        if (setenv("AIBOX_SCRFD_MEMHANDLE", "1", 1) != 0)
            throw std::runtime_error("cannot enable MEMHANDLE");
        face_infer::FaceProcessorConfig config;
        config.scrfd_model = argv[1];
        config.opencl_kernel_path = argv[2];
        config.conf_threshold = 0.30f;
        config.nms_threshold = 0.40f;
        config.backend_device_id = argc == 5 ? std::stoi(argv[4]) : 0;
        face_infer::FaceProcessor processor;
        if (!processor.Init(config)) throw std::runtime_error("FaceProcessor init failed");

        // Bind once and retain the same memory object across both paths and all
        // frames. The queue must drain before unbinding, including on errors.
        auto cl = face_infer::OpenClLoader::Get();
        face_infer::DmaBuffer dma;
        if (!cl || !dma.Init(bytes) || !dma.BindOpenCl(processor.GetContext(), cl))
            throw std::runtime_error("NV12 DMA allocation or OpenCL import failed");
        struct Drain {
            face_infer::OpenClLoader& cl;
            cl_command_queue queue;
            ~Drain() { cl.Finish(queue); }
        } drain{*cl, processor.GetCommandQueue()};
        const face_infer::FramePlaneInfo plane{dma.fd(), bytes, 0, width * height,
                                              width, width, width, height};
        size_t count = 0;
        std::string line;
        while (std::getline(input, line)) {
            ++lineNo;
            std::istringstream row(line);
            std::string name;
            if (!(row >> name) || name.front() == '#') continue;
            for (unsigned char ch : name)
                if (ch < 32) throw std::runtime_error("control character in path");
            auto people = peopleFrom(row);
            load(manifest.parent_path() / name, dma);
            const auto start = Clock::now();
            const auto full = processor.ProcessFrame(dma.cl_mem_handle(), plane);
            const auto mid = Clock::now();
            const auto atlas = processor.ProcessAtlas(dma.cl_mem_handle(), plane, people);
            if (cl->Finish(drain.queue) != CL_SUCCESS)
                throw std::runtime_error("failed to finish OpenCL work");
            const auto end = Clock::now();
            using Micro = std::chrono::microseconds;
            std::ostringstream out;
            out << std::setprecision(9) << "{\"file\":" << std::quoted(name)
                << ",\"people\":" << people.size()
                << ",\"full_us\":" << std::chrono::duration_cast<Micro>(mid-start).count()
                << ",\"atlas_us\":" << std::chrono::duration_cast<Micro>(end-mid).count()
                << ",\"full\":";
            boxes(out, full);
            out << ",\"atlas\":";
            boxes(out, atlas);
            out << '}';
            if (std::fprintf(report.get(), "%s\n", out.str().c_str()) < 0 ||
                std::fflush(report.get()) != 0)
                throw std::runtime_error("cannot write report");
            ++count;
        }
        if (input.bad() || !count) throw std::runtime_error("empty or unreadable manifest");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "atlas_compare_board line %zu: %s\n", lineNo, e.what());
        return 1;
    }
}
