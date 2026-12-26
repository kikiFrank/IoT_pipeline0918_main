#include "aibox/face/PrivacyMask.hpp"
#include <cassert>
#include <cstdio>
#include <limits>

using namespace aibox::face::privacy;

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  auto *frame = gst_buffer_new();
  GST_BUFFER_PTS(frame) = 1234;
  std::vector<Rect> masks(101, {50, 60, 70, 80}), read;
  assert(Write(frame, 1280, 720, masks));
  assert(!Write(frame, 1280, 720, masks));
  auto *copy = gst_buffer_copy(frame);
  gst_buffer_unref(frame);
  assert(Read(copy, 1280, 720, read));
  assert(read.size() == masks.size() && read.back().x2 == 70);
  assert(!Read(copy, 640, 360, read));
  GST_BUFFER_PTS(copy)++;
  assert(!Read(copy, 1280, 720, read));
  gst_buffer_unref(copy);

  frame = gst_buffer_new();
  assert(!Read(frame, 1280, 720, read));
  assert(Write(frame, 1280, 720, {}));
  assert(Read(frame, 1280, 720, read) && read.empty());
  gst_buffer_unref(frame);
  frame = gst_buffer_new();
  masks.back().x1 = std::numeric_limits<float>::quiet_NaN();
  assert(Write(frame, 1280, 720, masks));
  assert(!Read(frame, 1280, 720, read));
  gst_buffer_unref(frame);
  std::puts("privacy meta: PASS");
}
