// g++ -std=c++17 -pthread tests/borrowed_input_test.cpp -o borrowed_input_test
#include "../async/face_worker.hpp"

#include <cassert>
#include <memory>
#include <stdexcept>

int main() {
  using namespace face_async;
  const auto now = [] { return std::int64_t(10); };
  auto results = std::make_shared<ResultStore>(now);
  FaceWorker worker(2, results, now, 250000);
  worker.set_running(true);
  worker.set_processor_ready(true);
  worker.set_caps_compatible(true);
  int released = 0;
  auto make_task = [&] {
    Epoch epoch;
    TaskRecord task;
    task.camera_id = "cam-001";
    assert(worker.try_acquire_slot(task.slot_idx, task.camera_id, &epoch));
    task.caps_gen = epoch.caps_gen;
    task.stream_gen = epoch.stream_gen;
    task.sample_mono_us = now();
    task.immutable_input = std::shared_ptr<void>(new int(42), [&](void* ptr) {
      // Like returning a decoder buffer, the deleter may take another lock.
      // Re-enter the worker to detect release under its own state mutex.
      assert(worker.invariant_ok());
      delete static_cast<int*>(ptr);
      ++released;
    });
    return task;
  };

  assert(worker.commit_task(make_task()));
  assert(worker.commit_task(make_task()));
  assert(released == 1);  // overwritten by a newer sample for the same camera
  auto stale = make_task();
  const auto gen = worker.flush_start_bump();
  assert(released == 2);
  worker.flush_stop();
  assert(!worker.commit_task(std::move(stale)));
  assert(released == 3);
  assert(worker.commit_task(make_task()));
  worker.set_eos();
  assert(released == 4);
  const auto current = worker.stream_start_bump();
  assert(current.second > gen.second);
  results->reset_epoch(current.first, current.second);
  assert(worker.commit_task(make_task()));
  worker.worker_loop([&](const TaskRecord& task, void*) {
    assert(*static_cast<int*>(task.immutable_input.get()) == 42);
    worker.stop();
    assert(released == 4);
    return std::vector<FaceBox>{};
  }, nullptr);
  assert(released == 5 && worker.latest_result("cam-001"));
  worker.set_running(true);
  assert(worker.commit_task(make_task()));
  worker.worker_loop([&](const TaskRecord&, void*) -> std::vector<FaceBox> {
    worker.stop();
    throw std::runtime_error("simulated CL import failure");
  }, nullptr);
  assert(released == 6 && worker.counters().errors == 1);
  worker.set_running(true);
  assert(worker.commit_task(make_task()));
  worker.stop();
  assert(released == 7 && worker.verify_idle_and_reset());
}
