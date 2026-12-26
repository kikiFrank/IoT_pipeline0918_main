#pragma once

#include <gst/gst.h>
#include <cmath>
#include <cstring>
#include <vector>

namespace aibox::face::privacy {

// Keep predicted and precautionary regions out of the detector/identity ABI.
// GstCustomMeta copies the GBytes reference with the buffer's metadata.
inline constexpr char kName[] = "AiboxFacePrivacyV1";
struct Rect { float x1, y1, x2, y2; };
inline bool Enabled() {
  static const bool enabled = g_strcmp0(g_getenv("AIBOX_FACE_ATLAS"), "1") == 0;
  return enabled;
}

inline bool Write(GstBuffer* buffer, guint w, guint h, const std::vector<Rect>& rects) {
  static const GstMetaInfo* info = []() {
    const gchar* tags[] = {nullptr};
    if (auto* old = gst_meta_get_info(kName)) return old;
    return gst_meta_register_custom(kName, tags, nullptr, nullptr, nullptr);
  }();
  if (!info || !gst_buffer_is_writable(buffer) || gst_buffer_get_custom_meta(buffer, kName))
    return false;
  auto* m = gst_buffer_add_custom_meta(buffer, kName);
  if (!m) return false;
  GBytes* bytes = g_bytes_new(rects.data(), rects.size() * sizeof(Rect));
  gst_structure_set(gst_custom_meta_get_structure(m),
                    "width", G_TYPE_UINT, w, "height", G_TYPE_UINT, h,
                    "pts", G_TYPE_UINT64, GST_BUFFER_PTS(buffer),
                    "boxes", G_TYPE_BYTES, bytes, nullptr);
  g_bytes_unref(bytes);
  return true;
}

// A valid empty list and a missing, stale or malformed list are distinct.
inline bool Read(GstBuffer* buffer, guint w, guint h, std::vector<Rect>& out) {
  out.clear();
  auto* meta = gst_buffer_get_custom_meta(buffer, kName);
  if (!meta) return false;
  auto* s = gst_custom_meta_get_structure(meta);
  guint width = 0, height = 0;
  guint64 pts = 0;
  if (!gst_structure_get_uint(s, "width", &width) || width != w ||
      !gst_structure_get_uint(s, "height", &height) || height != h ||
      !gst_structure_get_uint64(s, "pts", &pts) || pts != GST_BUFFER_PTS(buffer)) return false;
  const auto* field = gst_structure_get_value(s, "boxes");
  if (!field || !G_VALUE_HOLDS(field, G_TYPE_BYTES)) return false;
  auto* bytes = static_cast<GBytes*>(g_value_get_boxed(field));
  if (!bytes) return false;
  gsize size = 0;
  const void* data = g_bytes_get_data(bytes, &size);
  if (size % sizeof(Rect)) return false;
  out.resize(size / sizeof(Rect));
  if (size) std::memcpy(out.data(), data, size);
  for (const auto& b : out)
    if (!(b.x1 >= 0 && b.y1 >= 0 && b.x2 <= w && b.y2 <= h &&
          b.x2 > b.x1 && b.y2 > b.y1)) return false;
  return true;
}
} // namespace aibox::face::privacy
