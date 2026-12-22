pkg_check_modules(PPE_GST_BASE REQUIRED IMPORTED_TARGET gstreamer-base-1.0)
pkg_check_modules(PPE_GST_ALLOCATORS REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
find_path(AIBOX_EIGEN_INCLUDE_DIR NAMES Eigen/Core PATH_SUFFIXES eigen3)
if(NOT AIBOX_EIGEN_INCLUDE_DIR)
    message(FATAL_ERROR "PPE ByteTrack requires Eigen 3 headers (libeigen3-dev or AIBOX_EIGEN_INCLUDE_DIR)")
endif()

set(upstream "${CMAKE_CURRENT_SOURCE_DIR}/upstream")
set(bytetrack "${upstream}/algorithm/bytetrack")
set(tracker_output "${CMAKE_BINARY_DIR}/aiboxppetracker")

add_library(aibox_objtracker_bytetrack SHARED
    "${bytetrack}/bytetrack-objtracker.cc"
    "${bytetrack}/BYTETracker.cpp"
    "${bytetrack}/utils.cpp"
    "${bytetrack}/lapjv.cpp"
    "${bytetrack}/STrack.cpp"
    "${bytetrack}/kalmanFilter.cpp")
target_include_directories(aibox_objtracker_bytetrack PRIVATE
    "${upstream}" "${AIBOX_EIGEN_INCLUDE_DIR}" ${GST_INCLUDE_DIRS})
target_link_libraries(aibox_objtracker_bytetrack PRIVATE ${GST_LIBRARIES})
set_target_properties(aibox_objtracker_bytetrack PROPERTIES
    OUTPUT_NAME aibox-objtracker-bytetrack LIBRARY_OUTPUT_DIRECTORY "${tracker_output}")

configure_file("${upstream}/config.h.in" config.h @ONLY)
add_library(aibox_ppetracker SHARED "${upstream}/objtracker.c" "${upstream}/objtracker-algo.cc")
target_compile_definitions(aibox_ppetracker PRIVATE HAVE_CONFIG_H)
target_include_directories(aibox_ppetracker PRIVATE
    "${upstream}" "${CMAKE_CURRENT_BINARY_DIR}" ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
target_link_libraries(aibox_ppetracker PRIVATE
    PkgConfig::PPE_GST_BASE PkgConfig::PPE_GST_ALLOCATORS
    ${GST_VIDEO_LIBRARIES} ${AIBOX_QTI_UTILS_LIBRARY} ${CMAKE_DL_LIBS})
set_target_properties(aibox_ppetracker PROPERTIES
    OUTPUT_NAME gstaiboxppetracker LIBRARY_OUTPUT_DIRECTORY "${tracker_output}")
add_dependencies(aibox_ppetracker aibox_objtracker_bytetrack)

if(BUILD_TESTING)
    add_executable(ppe_tracking_test
        tests/ppe_tracking_test.cpp
        ../../src/pipeline/PpeTracking.cpp
        ../aiboxframemeta_common/gstaiboxframemeta.cpp)
    target_compile_definitions(ppe_tracking_test PRIVATE PACKAGE="aibox-tracking-test")
    target_include_directories(ppe_tracking_test PRIVATE
        ../../include ../aiboxframemeta_common ../mlpostprocess_roi/modules
        ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
    target_link_libraries(ppe_tracking_test PRIVATE ${GST_VIDEO_LIBRARIES} ${GST_LIBRARIES})
    add_dependencies(ppe_tracking_test aibox_ppetracker)
    add_test(NAME ppe_tracking_test COMMAND ppe_tracking_test $<TARGET_FILE:aibox_ppetracker>)
    set(AIBOX_OFFICIAL_TRACKER_PLUGIN "" CACHE FILEPATH "Optional SDK plugin for the tracker coexistence test")
    if(AIBOX_OFFICIAL_TRACKER_PLUGIN)
        add_test(NAME ppe_tracker_coexistence_test COMMAND ppe_tracking_test
            $<TARGET_FILE:aibox_ppetracker> "${AIBOX_OFFICIAL_TRACKER_PLUGIN}")
    endif()
endif()
