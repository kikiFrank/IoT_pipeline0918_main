// Included by track_manager_test.cpp to reuse its fake GStreamer face element.
void ActorReplay(GstElement* element, CaptureTimestampTracker& stamps, aibox::adapter::NatsAdapter& bus) {
  namespace fs = std::filesystem;
  std::string path = (fs::temp_directory_path() / "actors-XXXXXX").string();
  Check(mkdtemp(path.data()), "private actor replay output");
  const auto gallery = fs::path(path) / "gallery.tsv";
  {
    std::ofstream out(gallery);
    for (int i = 0; i < 3; ++i) {
      for (const auto* start : {"1\tH\t0.6 0.8 0 0", "2\tK\t0 0 1 0", "3\tT\t0 0 0 1"}) {
        out << start;
        for (unsigned j = 4; j < aibox::adaface::kFeatureSize; ++j) out << " 0";
        out << '\n';
      }
    }
    Check(bool(out), "write actor fixture");
  }
  g_setenv("AIBOX_ACTOR_GALLERY", gallery.c_str(), TRUE);
  const auto model = fs::path(path) / "crossing.txt";
  {
    std::ofstream out(model);
    for (unsigned axis : {0u, 2u, 3u}) {
      for (unsigned i = 0; i < aibox::adaface::kFeatureSize; ++i) out << (axis == i) << ' ';
      out << "0\n";
    }
  }
  g_setenv("AIBOX_ACTOR_BODY_GALLERY", gallery.c_str(), TRUE);
  g_setenv("AIBOX_ACTOR_BODY_CALIBRATION", model.c_str(), TRUE);
  g_setenv("AIBOX_TRACK_CONFIRM_OBSERVATIONS", "5", TRUE);
  g_setenv("AIBOX_TRACK_FACE_CAMERA_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_CAMERA_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_PENDING_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_UNCERTAIN_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_BOUND_SAMPLE_MS", "1", TRUE);
  g_setenv("AIBOX_OSNET_EMBEDDING_HISTORY", "3", TRUE);
  g_setenv("AIBOX_OSNET_CAMERA_PAIRS", "1", TRUE);
  g_setenv("AIBOX_OSNET_EVIDENCE_POLICY", "0", TRUE);
  TrackingRun run(bus, path);
  auto callback = TrackFrames();
  std::map<std::string, unsigned> frames;
  struct Labels { guint64 person = 0, temporary = 0; };
  const auto push = [&](const char* camera, bool two = false) {
    const auto n = ++frames[camera];
    const auto pts = n * GST_SECOND / 8;
    stamps.Record(camera, n, kBase + n * 125);
    std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> buffer(gst_buffer_new(), gst_buffer_unref);
    GST_BUFFER_PTS(buffer.get()) = pts;
    std::vector<PpeTrackedPerson> people{{11, 100, 50, 80, 200, .92f}};
    if (two) people.push_back({12, std::string(camera) == "D" ? 190u : 300u, 50, 80, 200, .92f});
    std::array<GstStructure*, 2> tracking{};
    for (size_t i = 0; i < people.size(); ++i) {
      const auto& p = people[i];
      auto* roi = gst_buffer_add_video_region_of_interest_meta(
          buffer.get(), i ? "gesture" : "human", p.x, p.y, p.width, p.height);
      tracking[i] = gst_structure_new(kPpeTrackRoiParam, kPpeTrackIdField, G_TYPE_UINT, p.track_id, nullptr);
      gst_video_region_of_interest_meta_add_param(roi, tracking[i]);
    }
    callback(camera, n, pts, kWidth, kHeight, people, buffer.get(), 1);
    std::array<Labels, 2> out{};
    for (size_t i = 0; i < people.size(); ++i)
      out[i] = {DisplayPersonId(tracking[i]), DisplayTemporaryId(tracking[i])};
    return out;
  };
  const auto submit = [&](const char* camera, unsigned axis, bool second = false) {
    const auto n = frames.at(camera);
    const guint offset = second ? 200 : 0, id = second ? 12 : 11;
    Check(Roi(element, camera, n, kWidth, offset) == id, "new actor track selected");
    face_seen = false;  // Each submission is the first face on this track.
    Face(element, camera, n, id, .90, axis, 1, 0, offset);
  };
  for (const auto* cam : {"F", "B"}) {
    Check(!push(cam)[0].person, "no ID before first face");
    submit(cam, *cam == 'F' ? 0 : 1);
    Check(push(cam)[0].person == 1, "P1 on second frame across cameras without body");
  }
  std::this_thread::sleep_for(5ms);
  push("F", true);
  submit("F", 1, true);  // Same H, similarity .80 vs .60 for first track.
  push("B", true);
  submit("B", 0, true);  // Reverse arrival order on another camera.
  for (int i = 0; i < 5; ++i) {
    const auto pair = push("F", true);
    Check(!pair[0].person && pair[0].temporary && pair[1].person == 1 && !pair[1].temporary,
          "stronger face wins same-camera conflict, weak track stays temporary");
    const auto reverse = push("B", true);
    Check(reverse[0].person == 1 && !reverse[1].person && reverse[1].temporary,
          "same-camera exclusion stays local and rejects a weaker late arrival");
  }
  push("C");
  submit("C", 4);
  for (int i = 0; i < 5; ++i) Check(!push("C")[0].person, "unknown face cannot claim actor");

  auto image = std::make_shared<aibox::media::SampleImage>();
  image->width = 80;
  image->height = 200;
  image->rgb.resize(80 * 200 * 3, 128);
  const auto body = [&](unsigned axis) {
    const auto n = frames.at("D");
    const auto pts = n * GST_SECOND / 8;
    uint64_t token = 0;
    for (int attempt = 0; attempt < 100 && !token; ++attempt) {
      if (SelectBody("D", 1, n, pts, &token)) break;
      std::this_thread::sleep_for(5ms);
    }
    Check(token != 0, "obtain body token on late-face track");
    aibox::adaface::Result result{};
    result.request.face_index = 11;
    result.request.frame_id = n;
    result.request.pts_ns = pts;
    g_strlcpy(result.request.camera_id, "D", sizeof(result.request.camera_id));
    result.embedding[axis] = 1;
    AcceptBody("D", 1, result, token, image);
  };
  for (int i = 0; i < 5; ++i) push("D");
  for (int i = 0; i < 3; ++i) {
    push("D");
    body(8);
  }
  guint64 person = 0;
  for (int i = 0; i < 100 && !person; ++i) {
    std::this_thread::sleep_for(5ms);
    person = push("D")[0].person;
  }
  Check(person > 3, "ordinary assignment skips all actor slots");
  submit("D", 2);
  for (int i = 0; i < 4; ++i) {
    Check(push("D")[0].person == 2, "late face corrects ordinary ID and survives contrary bodies");
    body(0);
  }
  push("D", true);
  push("D");
  body(0);
  std::this_thread::sleep_for(20ms);
  Check(push("D")[0].person == 2, "one contrary view after approach cannot break face lock");
  body(0);
  std::this_thread::sleep_for(20ms);
  Check(push("D")[0].person == 1, "two fresh consistent views correct a switched tracker");
  run.Stop();
  g_unsetenv("AIBOX_ACTOR_BODY_GALLERY");
  g_unsetenv("AIBOX_ACTOR_BODY_CALIBRATION");
  Check(!fs::exists(fs::path(path) / "best_face" / "C"), "unmatched face must not be persisted");
  Check(fs::exists(fs::path(path) / "best_body" / "D"), "sample writer active during privacy check");
  fs::remove_all(path);
}
