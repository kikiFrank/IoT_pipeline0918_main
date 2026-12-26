cmake_minimum_required(VERSION 3.16)
project(aibox_stream_pipeline_demo VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST       REQUIRED gstreamer-1.0>=1.16)
pkg_check_modules(GST_VIDEO REQUIRED gstreamer-video-1.0>=1.16)
pkg_check_modules(GST_APP   REQUIRED gstreamer-app-1.0>=1.16)
pkg_check_modules(UUID      REQUIRED uuid)

find_package(Threads REQUIRED)
option(BUILD_TESTING "Build development tests" OFF)
include(CTest)
if(BUILD_TESTING)
    add_executable(mot17_input_test tests/unit/mot17_input_test.cpp)
    target_include_directories(mot17_input_test PRIVATE include)
    add_test(NAME mot17_input_test COMMAND mot17_input_test)
endif()

# --- NATS / detection.frame / annotated RTSP data plane ---


pkg_check_modules(NATS REQUIRED libnats)

find_package(Protobuf REQUIRED)
set(IMSDK_CONTRACT_PROTO ${CMAKE_CURRENT_SOURCE_DIR}/contracts/imsdk/1.0/aibox_contracts.proto)
protobuf_generate_cpp(IMSDK_PROTO_SRCS IMSDK_PROTO_HDRS ${IMSDK_CONTRACT_PROTO})
add_library(imsdk_proto STATIC ${IMSDK_PROTO_SRCS} ${IMSDK_PROTO_HDRS})
target_include_directories(imsdk_proto PUBLIC
    ${CMAKE_CURRENT_BINARY_DIR}
    ${Protobuf_INCLUDE_DIRS})
target_link_libraries(imsdk_proto PUBLIC ${Protobuf_LIBRARIES})

pkg_check_modules(GST_RTSP_SERVER REQUIRED gstreamer-rtsp-server-1.0>=1.16)

# --- main executable ---
set(MAIN_SOURCES
    main.cpp
    src/config/IniParser.cpp
    src/config/TxtSnapshotLoader.cpp
    src/orchestrator/PipelineOrchestrator.cpp
    src/orchestrator/PlanExporter.cpp
    src/pipeline/PipelineStructureDumper.cpp
    src/pipeline/FaceOcOverlay.cpp
    src/pipeline/PpeTracking.cpp
    src/pipeline/TrackManager.cpp
    src/pipeline/GstElementHelper.cpp
    src/pipeline/GstLinkHelper.cpp
    src/pipeline/GstPipelineBuilder.cpp
    src/pipeline/MixedPreprocess.cpp
    src/pipeline/RtspReconnect.cpp
    src/pipeline/GstDotDumper.cpp
    src/pipeline/AppSinkCallbacks.cpp
    src/aggregator/ResultAggregator.cpp
)

list(APPEND MAIN_SOURCES
    src/adapter/NatsAdapter.cpp
    src/detection/Uuid.cpp
    src/detection/CaptureTimestampTracker.cpp
    src/detection/FrameEventBuilder.cpp
    src/detection/FrameEventPublisher.cpp
    src/detection/NatsFrameTransport.cpp
    src/media/SnapshotEncoder.cpp
    src/media/FaceCropWriter.cpp
    src/media/ThumbnailEncoder.cpp
    src/media/MediaFileWriter.cpp
    src/media/NatsMediaReadyTransport.cpp
    src/media/SnapshotTriggerPolicy.cpp
    src/media/AnomalySnapshotService.cpp
    src/media/SnapshotZoneOverlay.cpp
    src/media/SnapshotRequestSubscriber.cpp
    src/control/PipelineControlServer.cpp)

list(APPEND MAIN_SOURCES src/media/AnnotatedRtspServer.cpp)

add_library(aibox_frame_cache STATIC src/media/FrameSnapshotCache.cpp)
target_include_directories(aibox_frame_cache PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aibox_frame_cache PUBLIC Threads::Threads)

add_executable(aibox_stream_pipeline_demo ${MAIN_SOURCES})
target_sources(aibox_stream_pipeline_demo PRIVATE src/pipeline/QnnHtpPerformance.cpp)

find_library(AIBOX_QTI_UTILS_LIBRARY NAMES gstqtiutilsbase libgstqtiutilsbase.so.1)
if(AIBOX_QTI_UTILS_LIBRARY)
    add_subdirectory(plugins/aiboxppetracker)
    add_dependencies(aibox_stream_pipeline_demo aibox_ppetracker)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    pkg_check_modules(OVERLAY_ALLOCATORS REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
    target_sources(aibox_stream_pipeline_demo PRIVATE src/pipeline/PpeGlesInput.cpp)
    target_link_libraries(aibox_stream_pipeline_demo PkgConfig::OVERLAY_ALLOCATORS)
    add_subdirectory(plugins/trackidoverlay)
    add_dependencies(aibox_stream_pipeline_demo aibox_trackid_overlay)
endif()
find_package(OpenCL QUIET)
find_path(QCOM_OPENCL_INCLUDE_DIR CL/cl_ext_qcom.h HINTS ${OpenCL_INCLUDE_DIRS})
if(OpenCL_FOUND AND QCOM_OPENCL_INCLUDE_DIR)
    add_subdirectory(plugins/faceblur)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_property(SOURCE src/pipeline/PpeGlesInput.cpp APPEND PROPERTY COMPILE_DEFINITIONS AIBOX_RENDER_CL=1)
        target_link_libraries(aibox_stream_pipeline_demo OpenCL::OpenCL)
        add_subdirectory(plugins/osnet)
        target_compile_definitions(aibox_stream_pipeline_demo PRIVATE AIBOX_OSNET_PRODUCER=1)
        target_link_libraries(aibox_stream_pipeline_demo aibox_osnet_producer)
    endif()
    add_dependencies(aibox_stream_pipeline_demo aibox_faceblur)
endif()

target_include_directories(aibox_stream_pipeline_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${GST_INCLUDE_DIRS}
    ${GST_VIDEO_INCLUDE_DIRS}
    ${GST_APP_INCLUDE_DIRS}
    ${UUID_INCLUDE_DIRS}
)

set(MAIN_LIBS
    aibox_frame_cache
    ${GST_LIBRARIES}
    ${GST_VIDEO_LIBRARIES}
    ${GST_APP_LIBRARIES}
    ${UUID_LIBRARIES}
    Threads::Threads
    dl
)

list(APPEND MAIN_LIBS ${NATS_LIBRARIES} imsdk_proto)
target_include_directories(aibox_stream_pipeline_demo PRIVATE
    ${NATS_INCLUDE_DIRS}
    ${Protobuf_INCLUDE_DIRS}
    ${CMAKE_CURRENT_BINARY_DIR})

list(APPEND MAIN_LIBS ${GST_RTSP_SERVER_LIBRARIES})
target_include_directories(aibox_stream_pipeline_demo PRIVATE ${GST_RTSP_SERVER_INCLUDE_DIRS})

target_link_libraries(aibox_stream_pipeline_demo ${MAIN_LIBS})

if(QTI_SOURCE_ROOT)
    target_include_directories(aibox_stream_pipeline_demo PRIVATE ${QTI_SOURCE_ROOT})
    target_compile_definitions(aibox_stream_pipeline_demo PRIVATE HAVE_QTI_CLASSIFICATION_META=1)
    target_link_libraries(aibox_stream_pipeline_demo /usr/lib/aarch64-linux-gnu/libgstqtivideobase.so.1)
endif()

pkg_check_modules(JSONGLIB REQUIRED json-glib-1.0)
pkg_check_modules(CAIRO REQUIRED IMPORTED_TARGET cairo)
target_include_directories(aibox_stream_pipeline_demo PRIVATE ${JSONGLIB_INCLUDE_DIRS})
target_link_libraries(aibox_stream_pipeline_demo ${JSONGLIB_LIBRARIES} PkgConfig::CAIRO)
pkg_check_modules(JPEG REQUIRED libjpeg)
target_include_directories(aibox_stream_pipeline_demo PRIVATE ${JPEG_INCLUDE_DIRS})
target_link_libraries(aibox_stream_pipeline_demo ${JPEG_LIBRARIES})
find_package(OpenSSL REQUIRED)
add_library(aibox_track_samples STATIC
    src/reid/BodyIdentityManager.cpp
    src/reid/ActorGallery.cpp
    src/reid/GroundAssociation.cpp
    src/reid/BodyQuality.cpp
    src/media/TrackSampleWriter.cpp)
target_include_directories(aibox_track_samples PUBLIC include PRIVATE ${JPEG_INCLUDE_DIRS})
target_include_directories(aibox_track_samples PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aibox_track_samples PUBLIC ${JPEG_LIBRARIES} Threads::Threads PRIVATE ${OpenCV_LIBS})
target_link_libraries(aibox_stream_pipeline_demo aibox_track_samples)
add_library(aibox_siglip_core STATIC
    src/config/IniParser.cpp
    src/siglip_worker/SiglipConfigLoader.cpp
    src/siglip_worker/JsonUtil.cpp
    src/siglip_worker/EmbeddingJson.cpp
    src/siglip_worker/ImagePreprocess.cpp
    src/siglip_worker/EmbeddingOutbox.cpp)
target_include_directories(aibox_siglip_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${JSONGLIB_INCLUDE_DIRS}
    ${JPEG_INCLUDE_DIRS})
target_link_libraries(aibox_siglip_core PUBLIC
    ${JSONGLIB_LIBRARIES} ${JPEG_LIBRARIES} OpenSSL::Crypto
    PkgConfig::OVERLAY_ALLOCATORS ${GST_VIDEO_LIBRARIES})
add_executable(aibox_siglip_worker
    src/siglip_worker/main.cpp
    src/siglip_worker/SiglipWorker.cpp
    src/siglip_worker/SiglipNatsClient.cpp
    src/siglip_worker/AlarmTaskConsumer.cpp
    src/siglip_worker/SiglipPipelineBuilder.cpp
    src/pipeline/GstElementHelper.cpp)
target_include_directories(aibox_siglip_worker PRIVATE
    ${GST_INCLUDE_DIRS} ${GST_APP_INCLUDE_DIRS} ${NATS_INCLUDE_DIRS})
target_link_libraries(aibox_siglip_worker PRIVATE
    aibox_siglip_core ${GST_LIBRARIES} ${GST_APP_LIBRARIES}
    ${NATS_LIBRARIES} Threads::Threads)

# The AdaFace worker reuses the cached-context loader without linking GStreamer.
find_path(AIBOX_QNN_INCLUDE_DIR NAMES QnnInterface.h PATHS /usr/include /usr/include/QNN)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND AIBOX_QNN_INCLUDE_DIR AND
   EXISTS "${AIBOX_QNN_INCLUDE_DIR}/HTP/QnnHtpDevice.h")
    target_compile_definitions(aibox_stream_pipeline_demo PRIVATE AIBOX_HAVE_QNN_HTP_PERFORMANCE=1)
    target_include_directories(aibox_stream_pipeline_demo PRIVATE ${AIBOX_QNN_INCLUDE_DIR})
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND AIBOX_QNN_INCLUDE_DIR AND
   EXISTS "${AIBOX_QNN_INCLUDE_DIR}/HTP/QnnHtpMem.h")
    foreach(worker IN ITEMS aibox_adaface_worker aibox_osnet_worker)
        add_executable(${worker} src/adaface_worker/main.cpp
            plugins/qtifaceinfer/arcface_infer/QnnInferencer.cpp)
        target_compile_definitions(${worker} PRIVATE AIBOX_ADAFACE_HTP_SHARED_INPUT=1)
        target_include_directories(${worker} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/plugins/qtifaceinfer/arcface_infer
            ${AIBOX_QNN_INCLUDE_DIR})
        target_link_libraries(${worker} PRIVATE ${CMAKE_DL_LIBS})
        install(TARGETS ${worker} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endforeach()
    target_compile_definitions(aibox_osnet_worker PRIVATE AIBOX_OSNET_WORKER=1)
endif()

add_executable(aibox_siglip_scene
    src/siglip_worker/SceneMain.cpp
    src/siglip_worker/SiglipPipelineBuilder.cpp
    src/pipeline/GstElementHelper.cpp
    src/adapter/NatsAdapter.cpp
    src/detection/Uuid.cpp
    src/media/SnapshotEncoder.cpp
    src/media/ThumbnailEncoder.cpp
    src/media/MediaFileWriter.cpp
    src/media/NatsMediaReadyTransport.cpp
    src/media/SnapshotTriggerPolicy.cpp
    src/media/AnomalySnapshotService.cpp
    src/media/SnapshotZoneOverlay.cpp
    src/media/SnapshotRequestSubscriber.cpp)
target_include_directories(aibox_siglip_scene PRIVATE
    ${GST_INCLUDE_DIRS} ${GST_APP_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS}
    ${NATS_INCLUDE_DIRS} ${UUID_INCLUDE_DIRS})
target_link_libraries(aibox_siglip_scene PRIVATE
    aibox_siglip_core aibox_frame_cache ${GST_LIBRARIES} ${GST_APP_LIBRARIES}
    ${GST_VIDEO_LIBRARIES} ${NATS_LIBRARIES} ${UUID_LIBRARIES} Threads::Threads PkgConfig::CAIRO)
if(QTI_SOURCE_ROOT)
    target_include_directories(aibox_siglip_scene PRIVATE ${QTI_SOURCE_ROOT})
    target_compile_definitions(aibox_siglip_scene PRIVATE AIBOX_SIGLIP_QTI_METADATA=1)
    target_link_libraries(aibox_siglip_scene PRIVATE
        /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/libgstqtimlbase.so.1)
endif()
if(BUILD_TESTING)
    target_compile_definitions(aibox_siglip_worker PRIVATE SIGLIP_TEST_HOOKS=1)
    pkg_check_modules(SIGLIP_CHECK REQUIRED IMPORTED_TARGET gstreamer-check-1.0)
    add_executable(siglip_preprocess_probe tests/siglip_worker/prepare_image_probe.cpp
        src/siglip_worker/SiglipPipelineBuilder.cpp src/pipeline/GstElementHelper.cpp)
    target_link_libraries(siglip_preprocess_probe PRIVATE aibox_siglip_core
        PkgConfig::SIGLIP_CHECK ${GST_APP_LIBRARIES} Threads::Threads)
    add_executable(siglip_isolated_harness tests/siglip_worker/nats_worker_test_harness.cpp)
    target_include_directories(siglip_isolated_harness PRIVATE ${NATS_INCLUDE_DIRS})
    target_link_libraries(siglip_isolated_harness PRIVATE aibox_siglip_core ${NATS_LIBRARIES})
    add_executable(siglip_hardware_benchmark
        tests/siglip_worker/benchmark_image_encoder.cpp
        src/siglip_worker/SiglipPipelineBuilder.cpp
        src/pipeline/GstElementHelper.cpp)
    target_include_directories(siglip_hardware_benchmark PRIVATE ${GST_INCLUDE_DIRS} ${GST_APP_INCLUDE_DIRS})
    target_link_libraries(siglip_hardware_benchmark PRIVATE
        aibox_siglip_core ${GST_LIBRARIES} ${GST_APP_LIBRARIES} Threads::Threads)
endif()

# --- frame cache unit test ---
if(BUILD_TESTING)
    if(TARGET aibox_trackid_overlay AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        pkg_check_modules(GST_CHECK REQUIRED IMPORTED_TARGET gstreamer-check-1.0 gstreamer-allocators-1.0)
        add_executable(ppe_gles_input_test tests/unit/ppe_gles_input_test.cpp src/pipeline/PpeGlesInput.cpp)
        target_include_directories(ppe_gles_input_test PRIVATE include ${GST_VIDEO_INCLUDE_DIRS})
        target_link_libraries(ppe_gles_input_test PRIVATE PkgConfig::GST_CHECK ${GST_VIDEO_LIBRARIES})
        # PpeGlesInput.cpp shares the production AIBOX_RENDER_CL definition.
        if(OpenCL_FOUND AND QCOM_OPENCL_INCLUDE_DIR AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_link_libraries(ppe_gles_input_test PRIVATE OpenCL::OpenCL)
        endif()
        add_test(NAME ppe_gles_input_test COMMAND ppe_gles_input_test)
        set_tests_properties(ppe_gles_input_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
        add_executable(nv12_overlay_test tests/unit/nv12_overlay_test.cpp)
        target_include_directories(nv12_overlay_test PRIVATE include ${GST_VIDEO_INCLUDE_DIRS})
        target_link_libraries(nv12_overlay_test PRIVATE PkgConfig::GST_CHECK ${GST_VIDEO_LIBRARIES})
        add_dependencies(nv12_overlay_test aibox_trackid_overlay)
        add_test(NAME nv12_overlay_test COMMAND nv12_overlay_test $<TARGET_FILE:aibox_trackid_overlay>)
        set_tests_properties(nv12_overlay_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 45)
    endif()
    add_executable(yolox_input_test tests/unit/yolox_input_test.cpp)
    target_include_directories(yolox_input_test PRIVATE include)
    add_test(NAME yolox_input_test COMMAND yolox_input_test)
    add_executable(adaface_precheck_test tests/unit/adaface_precheck_test.cpp)
    target_include_directories(adaface_precheck_test PRIVATE plugins/adaface)
    add_test(NAME adaface_precheck_test COMMAND adaface_precheck_test)
    add_executable(track_manager_test tests/unit/track_manager_test.cpp
        src/pipeline/TrackManager.cpp src/detection/CaptureTimestampTracker.cpp)
    target_include_directories(track_manager_test PRIVATE include ${GST_VIDEO_INCLUDE_DIRS}
        ${GST_INCLUDE_DIRS} ${NATS_INCLUDE_DIRS} ${JSONGLIB_INCLUDE_DIRS} ${JPEG_INCLUDE_DIRS})
    target_link_libraries(track_manager_test PRIVATE ${GST_LIBRARIES} ${GST_VIDEO_LIBRARIES}
        ${JSONGLIB_LIBRARIES} ${JPEG_LIBRARIES} Threads::Threads aibox_track_samples)
    foreach(target body_quality_test body_identity_manager_test track_sample_writer_test)
        add_executable(${target} tests/face_reid/regression/${target}.cpp)
        target_link_libraries(${target} PRIVATE aibox_track_samples)
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES TIMEOUT 20)
    endforeach()
    add_test(NAME track_manager_test COMMAND track_manager_test)
    foreach(kind face body)
        add_executable(actor_${kind}_test tests/face_reid/20261220_actor_slots/${kind}_test.cpp)
        target_link_libraries(actor_${kind}_test PRIVATE aibox_track_samples)
        add_test(NAME actor_${kind}_test COMMAND actor_${kind}_test)
    endforeach()
    add_test(NAME actor_replay_test COMMAND track_manager_test --actors)
    set_tests_properties(actor_replay_test PROPERTIES TIMEOUT 20)
    add_test(NAME track_replay_test COMMAND track_manager_test --replay)
    add_test(NAME track_uplink_16dec_test COMMAND track_manager_test --uplink)
    set_tests_properties(track_manager_test track_replay_test track_uplink_16dec_test PROPERTIES TIMEOUT 20)
    add_executable(person_association_test tests/unit/person_association_test.cpp
        plugins/osnet/PersonAssociation.cpp)
    target_include_directories(person_association_test PRIVATE include plugins/osnet)
    target_link_libraries(person_association_test PRIVATE Threads::Threads)
    add_test(NAME person_association_test COMMAND person_association_test)
    add_executable(frame_cache_policy_test tests/unit/frame_cache_policy_test.cpp)
    target_link_libraries(frame_cache_policy_test PRIVATE aibox_frame_cache)
    add_test(NAME frame_cache_policy_test COMMAND frame_cache_policy_test)
    add_executable(snapshot_service_test
        tests/unit/snapshot_service_test.cpp
        src/media/AnomalySnapshotService.cpp
        src/media/MediaFileWriter.cpp
        src/media/SnapshotTriggerPolicy.cpp)
    target_include_directories(snapshot_service_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
    target_link_libraries(snapshot_service_test PRIVATE
        aibox_frame_cache ${GST_LIBRARIES} ${GST_VIDEO_LIBRARIES} Threads::Threads)
    add_test(NAME snapshot_service_test COMMAND snapshot_service_test)
    add_executable(siglip_worker_core_test tests/siglip_worker/embedding_outbox_test.cpp)
    target_link_libraries(siglip_worker_core_test PRIVATE aibox_siglip_core)
    add_test(NAME siglip_worker_core_test COMMAND siglip_worker_core_test)
endif()

# --- pipeline control contract test (dummy GStreamer pipeline + real NATS) ---
if(BUILD_TESTING)
    add_executable(keyframe_policy_test tests/unit/keyframe_policy_test.cpp)
    target_include_directories(keyframe_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME keyframe_policy_test COMMAND keyframe_policy_test)
    add_executable(preview_pacer_test tests/face_reid/20261220_actor_slots/preview_pacer_test.cpp)
    target_include_directories(preview_pacer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME preview_pacer_test COMMAND preview_pacer_test)

    add_executable(disabled_cameras_test tests/unit/disabled_cameras_test.cpp)
    target_include_directories(disabled_cameras_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME disabled_cameras_test COMMAND disabled_cameras_test
        ${CMAKE_CURRENT_BINARY_DIR}/disabled-cameras-test.txt)
    add_executable(pipeline_control_test
        tests/unit/pipeline_control_test.cpp
        src/control/PipelineControlServer.cpp
        src/adapter/NatsAdapter.cpp)
    target_include_directories(pipeline_control_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${GST_INCLUDE_DIRS}
        ${NATS_INCLUDE_DIRS}
        ${Protobuf_INCLUDE_DIRS}
        ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(pipeline_control_test PRIVATE
        ${GST_LIBRARIES} ${NATS_LIBRARIES} imsdk_proto Threads::Threads)
    add_test(NAME pipeline_control_test COMMAND pipeline_control_test)
    set_tests_properties(pipeline_control_test PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP:")
endif()

# --- deterministic model postprocess regression tests ---
if(BUILD_TESTING)
    add_executable(ppe_gesture_postprocess_test tests/postprocess/ppe_gesture_postprocess_test.cpp)
    target_compile_definitions(ppe_gesture_postprocess_test PRIVATE AIBOX_YOLOX_PPE_GESTURE1121=1)
    add_executable(ppe_head_postprocess_test tests/postprocess/ppe_head_postprocess_test.cpp)
    target_compile_definitions(ppe_head_postprocess_test PRIVATE AIBOX_YOLOX_PPE_HEAD1210=1)
    add_executable(light_postprocess_test tests/postprocess/light_postprocess_test.cpp)
    target_compile_definitions(light_postprocess_test PRIVATE AIBOX_YOLOX_LIGHT1121=1)
    add_executable(yolox_s_tracker_mot17_postprocess_test
        tests/postprocess/yolox_s_tracker_mot17_postprocess_test.cpp
        plugins/mlpostprocess_roi/modules/object-detection/ml-postprocess-yolox-s-tracker-mot17.cc)
    foreach(test_target ppe_gesture_postprocess_test ppe_head_postprocess_test light_postprocess_test
            yolox_s_tracker_mot17_postprocess_test)
        target_include_directories(${test_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/plugins/mlpostprocess_roi/modules)
    endforeach()
    add_test(NAME ppe_gesture_postprocess_test COMMAND ppe_gesture_postprocess_test
        ${CMAKE_CURRENT_SOURCE_DIR}/config_snapshots/unified_rtsp/labels/ppe.txt)
    add_test(NAME ppe_head_postprocess_test COMMAND ppe_head_postprocess_test
        ${CMAKE_CURRENT_SOURCE_DIR}/config_snapshots/unified_rtsp/labels/ppe_head1210.txt)
    add_test(NAME light_postprocess_test COMMAND light_postprocess_test
        ${CMAKE_CURRENT_SOURCE_DIR}/config_snapshots/light1121/labels/classes.json)
    add_test(NAME yolox_s_tracker_mot17_postprocess_test COMMAND yolox_s_tracker_mot17_postprocess_test
        ${CMAKE_CURRENT_SOURCE_DIR}/config_snapshots/unified_rtsp/labels/human.txt)
endif()

# --- install ---
install(TARGETS aibox_stream_pipeline_demo
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
