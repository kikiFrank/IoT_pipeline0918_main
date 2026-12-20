#pragma once
#include <glib.h>
#include <sys/stat.h>
#include <map>
#include <mutex>
#include <utility>

namespace aibox::dma_trace {
// Host-side ownership intervals only. These are not GPU fence timestamps.
using Key = std::pair<dev_t, ino_t>;
struct Entry {
  unsigned ppe = 0, cl = 0;
  bool had_ppe = false, had_cl = false;
};
struct Counts {
  std::mutex lock;
  std::map<Key, Entry> entries;
  guint64 ppe = 0, released = 0, cl = 0, finished = 0, shared = 0, conflicts = 0, misses = 0;
};
inline Counts& State() { static Counts counts; return counts; }
inline bool Enabled() {
  static const bool enabled = g_strcmp0(g_getenv("AIBOX_DMA_TRACE"), "1") == 0;
  return enabled;
}
inline Key Enter(int fd, bool cl) {
  struct stat st{};
  if (!Enabled() || fstat(fd, &st) || !st.st_ino) return {};
  const Key key{st.st_dev, st.st_ino};
  auto& c = State();
  std::lock_guard<std::mutex> guard(c.lock);
  if (c.entries.size() >= 4096 && !c.entries.count(key)) {
    ++c.misses;
    return {};
  }
  auto& e = c.entries[key];
  if ((cl && e.ppe) || (!cl && e.cl)) {
    if (++c.conflicts <= 10)
      g_printerr("[DMA_OVERLAP] ino=%lu entering=%s us=%" G_GINT64_FORMAT "\n",
                 static_cast<unsigned long>(st.st_ino), cl ? "osnet" : "ppe", g_get_monotonic_time());
  }
  if (cl) { ++e.cl; ++c.cl; e.had_cl = true; }
  else { ++e.ppe; ++c.ppe; e.had_ppe = true; }
  if (e.had_cl && e.had_ppe) ++c.shared;
  if (!cl && c.ppe % 500 == 1)
    g_printerr("[DMA_LIFETIME] ppe=%lu released=%lu osnet=%lu released_cl=%lu shared_visits=%lu overlap=%lu ids=%zu skipped=%lu\n",
        c.ppe, c.released, c.cl, c.finished, c.shared, c.conflicts, c.entries.size(), c.misses);
  return key;
}
inline void Leave(Key key, bool cl) {
  if (!key.second) return;
  auto& c = State();
  std::lock_guard<std::mutex> guard(c.lock);
  auto& e = c.entries.at(key);
  if (cl) { --e.cl; ++c.finished; }
  else { --e.ppe; ++c.released; }
}
}  // namespace aibox::dma_trace
