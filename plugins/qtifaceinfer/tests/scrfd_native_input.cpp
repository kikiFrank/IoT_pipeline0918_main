// Standalone board check. Build with scrfd_infer/QnnInferencer.cpp and -ldl.
// Run with the deployed model path and the same QNN environment as qtifaceinfer.
#include "../scrfd_infer/FaceTypes.hpp"
#include "../scrfd_infer/QnnInferencer.hpp"

#include <cstdio>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

struct SharedInput {
    int fd = -1;
    void* data = MAP_FAILED;
    size_t bytes = 0;
    bool Init(size_t size) {
        const int heap = open("/dev/dma_heap/qcom,system", O_RDONLY | O_CLOEXEC);
        if (heap < 0) return false;
        dma_heap_allocation_data alloc{};
        alloc.len = size;
        alloc.fd_flags = O_RDWR | O_CLOEXEC;
        const int rc = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc);
        close(heap);
        if (rc != 0) return false;
        fd = alloc.fd;
        bytes = size;
        data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        return data != MAP_FAILED;
    }
    bool Write(const void* src) {
        dma_buf_sync sync{DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
        if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0) return false;
        std::memcpy(data, src, bytes);
        sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0;
    }
    ~SharedInput() {
        if (data != MAP_FAILED) munmap(data, bytes);
        if (fd >= 0) close(fd);
    }
};

int main(int argc, char** argv) {
    const bool shared = argc == 3 && std::strcmp(argv[2], "--memhandle") == 0;
    if (argc != 2 && !shared) return 2;
    using namespace face_infer;
    SharedInput dma;  // Outlives the QNN context, including on errors.
    QnnInferencer qnn;
    std::vector<uint16_t> tensor(3 * kScrfdInputSize * kScrfdInputSize);
    const auto bytes = tensor.size() * sizeof(uint16_t);
    if (qnn.NativeU16Input(bytes) ||
        !qnn.Init("/usr/lib/libQnnHtp.so", "/usr/lib/libQnnSystem.so", argv[1]) ||
        qnn.GetNumOutputTensors() != 9 || qnn.NativeU16Input(bytes - 2)) return 3;
    if (shared && (!dma.Init(bytes) || !qnn.RegisterSharedInput(dma.fd, bytes) ||
                   qnn.ExecuteSharedInput(-1))) return 10;

    for (unsigned pattern = 1; pattern <= 3; ++pattern) {
        for (size_t i = 0; i < tensor.size(); ++i)
            tensor[i] = static_cast<uint16_t>(i * (131 * pattern) + i / 255);
        QnnInferencer::CopyStats copy;
        if (!qnn.Execute(tensor.data(), bytes, &copy) || copy.bytes != bytes) return 4;
        std::vector<std::vector<float>> expected;
        for (unsigned i = 0; i < 9; ++i) {
            const auto* out = qnn.GetOutputData(i);
            if (!out || !qnn.GetOutputTensorSize(i)) return 5;
            expected.emplace_back(out, out + qnn.GetOutputTensorSize(i));
        }

        void* dest = qnn.NativeU16Input(bytes);
        if (!dest) return 6;
        std::memcpy(dest, tensor.data(), bytes);
        if (!qnn.Execute(dest, bytes, &copy) || copy.bytes || copy.us) return 7;
        for (unsigned i = 0; i < 9; ++i) {
            if (std::memcmp(expected[i].data(), qnn.GetOutputData(i),
                            sizeof(float) * expected[i].size()) != 0) {
                std::fprintf(stderr, "mismatch pattern=%u output=%u\n", pattern, i);
                return 8;
            }
        }
        if (shared) {
            // Poison the RAW buffer to catch accidental submission of the old pointer.
            std::memset(dest, 0, bytes);
            if (!dma.Write(tensor.data()) || !qnn.ExecuteSharedInput(dma.fd)) return 11;
            for (unsigned i = 0; i < 9; ++i) {
                if (std::memcmp(expected[i].data(), qnn.GetOutputData(i),
                                sizeof(float) * expected[i].size()) != 0) {
                    std::fprintf(stderr, "MEMHANDLE mismatch pattern=%u output=%u\n", pattern, i);
                    return 12;
                }
            }
        }
    }
    qnn.Destroy();
    if (qnn.NativeU16Input(bytes) || qnn.ExecuteSharedInput(dma.fd)) return 9;
    std::puts("SCRFD native U16: 3 patterns, 27/27 outputs byte-identical");
    if (shared) std::puts("SCRFD MEMHANDLE: 3 patterns, 27/27 outputs byte-identical");
}
