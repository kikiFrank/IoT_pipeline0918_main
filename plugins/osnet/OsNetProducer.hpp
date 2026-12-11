#pragma once

#include "PersonAssociation.hpp"

#include <gst/video/video.h>
#include <memory>

namespace aibox::reid {

class OsNetProducer {
public:
    static std::unique_ptr<OsNetProducer> Create();
    ~OsNetProducer();
    void Forget(const std::string& camera, uint64_t epoch);

    // Returns false only when downstream must drop this frame because GPU
    // completion is uncertain. The producer keeps that frame out of its pool.
    bool Process(GstBuffer* frame, GstCaps* caps, const std::string& camera,
                 uint64_t epoch, uint64_t frame_id, GstClockTime pts, std::vector<Person>& people);

private:
    struct Gpu;
    explicit OsNetProducer(std::unique_ptr<Gpu> gpu);
    std::unique_ptr<Gpu> gpu_;
    std::shared_ptr<PersonAssociation> association_;
};

}  // namespace aibox::reid
