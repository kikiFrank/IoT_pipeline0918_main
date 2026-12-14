// Standalone Adreno smoke test. No cameras, DMA imports, HTP or services.
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
#include <string>

#define CHECK(x) do { auto status_ = (x); if (status_ != CL_SUCCESS) { \
    std::fprintf(stderr, "OpenCL line %d status %d\n", __LINE__, int(status_)); return 1; } } while (0)

int main() {
    std::ifstream file("plugins/osnet/osnet_preprocess.cl");
    const std::string code((std::istreambuf_iterator<char>(file)), {});
    if (code.empty()) return 1;
    const auto* source = code.c_str();
    cl_platform_id platform;
    cl_device_id device;
    CHECK(clGetPlatformIDs(1, &platform, nullptr));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
    cl_int status;
    auto context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    CHECK(status);
    auto queue = clCreateCommandQueueWithProperties(context, device, nullptr, &status);
    CHECK(status);
    auto program = clCreateProgramWithSource(context, 1, &source, nullptr, &status);
    CHECK(status);
    status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (status != CL_SUCCESS) {
        char log[4096]{};
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
        std::fprintf(stderr, "%s\n", log);
        return 1;
    }
    cl_int4 planes{{32, 256, 32+256*384, 256}};
    cl_int4 box{{30, 48, 150, 300}};
    cl_float4 matrix{{1.402f, -.344136f, -.714136f, 1.772f}};
    cl_float2 gains{{0, 1}};
    std::vector<unsigned char> src(32+256*384*3/2, 128);
    for (int y = 0; y < 384; ++y)
        for (int x = 0; x < 256; ++x)
            src[32+y*256+x] = (x < 105 ? 30 : 120) + (y < 198 ? 0 : 90);
    auto input = clCreateBuffer(context, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, src.size(), src.data(), &status);
    CHECK(status);
    auto output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 256*256*3, nullptr, &status);
    CHECK(status);
    for (bool thumb : {false, true}) {
        const char* name = thumb ? "osnet_thumbnail" : "osnet_crop";
        auto kernel = clCreateKernel(program, name, &status);
        CHECK(status);
        unsigned index = 0;
        for (auto mem : {input, input, output}) CHECK(clSetKernelArg(kernel, index++, sizeof(mem), &mem));
        CHECK(clSetKernelArg(kernel, index++, sizeof(planes), &planes));
        CHECK(clSetKernelArg(kernel, index++, sizeof(box), &box));
        CHECK(clSetKernelArg(kernel, index++, sizeof(matrix), &matrix));
        CHECK(clSetKernelArg(kernel, index++, sizeof(gains), &gains));
        const size_t work[] = {thumb ? 127u : 128u, 256u};
        std::vector<unsigned short> dst(work[0]*work[1]*3);
        auto start = std::chrono::steady_clock::now();
        for (int n = 0; n <= 12; ++n) {
            if (n == 1) start = std::chrono::steady_clock::now();
            cl_event done;
            CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, work, nullptr, 0, nullptr, &done));
            CHECK(clWaitForEvents(1, &done));
            clReleaseEvent(done);
            CHECK(clEnqueueReadBuffer(queue, output, CL_TRUE, 0, dst.size()*(thumb ? 1 : 2),
                                      dst.data(), 0, nullptr, nullptr));
        }
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-start).count();
        for (int y : {2, 253}) for (int x : {2, 124}) for (int c = 0; c < 3; ++c) {
            const auto i = 3*(work[0]*y+x)+c;
            int expected = (x < 64 ? 30 : 120) + (y < 128 ? 0 : 90);
            if (thumb ? reinterpret_cast<unsigned char*>(dst.data())[i] != expected :
                        dst[i] != expected*257) return 2;
        }
        std::printf("%s synthetic quadrants OK, kernel+read mean_us=%lld\n", name, (long long)us/12);
        clReleaseKernel(kernel);
    }
    clReleaseMemObject(input);
    clReleaseMemObject(output);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
}
