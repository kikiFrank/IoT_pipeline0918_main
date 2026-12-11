#pragma once

#include <dlfcn.h>
#include <stdexcept>

namespace aibox::adaface {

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

}  // namespace aibox::adaface
