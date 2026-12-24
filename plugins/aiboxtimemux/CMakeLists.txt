cmake_minimum_required(VERSION 3.16)
project(gstaiboxtimemux VERSION 1.0.0 LANGUAGES CXX)

find_package(PkgConfig REQUIRED)

pkg_check_modules(GST       REQUIRED gstreamer-1.0>=1.16)
pkg_check_modules(GST_VIDEO REQUIRED gstreamer-video-1.0>=1.16)

include(${CMAKE_CURRENT_SOURCE_DIR}/../aiboxframemeta_common/FindAiboxFrameMetaLib.cmake)

add_library(gstaiboxtimemux SHARED
    gstaiboxtimemux.cpp
)

target_compile_definitions(gstaiboxtimemux PRIVATE
    PACKAGE="gstaiboxtimemux"
)

target_include_directories(gstaiboxtimemux PRIVATE
    ${GST_INCLUDE_DIRS}
    ${GST_VIDEO_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../aiboxframemeta_common
)

target_link_directories(gstaiboxtimemux PRIVATE ${GST_AIBOX_FRAME_META_DIR})
target_link_libraries(gstaiboxtimemux
    ${GST_LIBRARIES}
    ${GST_VIDEO_LIBRARIES}
    gstaiboxframemeta
)

set_target_properties(gstaiboxtimemux PROPERTIES
    INSTALL_RPATH "$ORIGIN"
    BUILD_RPATH "$ORIGIN"
)

install(TARGETS gstaiboxtimemux
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/gstreamer-1.0
)

option(BUILD_TESTING "Build TimeMux tests" OFF)
if(BUILD_TESTING)
    enable_testing()
    pkg_check_modules(GST_APP REQUIRED IMPORTED_TARGET gstreamer-app-1.0)
    add_executable(timemux_mixed_test tests/mixed_raw.cpp)
    target_compile_features(timemux_mixed_test PRIVATE cxx_std_17)
    target_include_directories(timemux_mixed_test PRIVATE ../aiboxframemeta_common)
    target_link_directories(timemux_mixed_test PRIVATE ${GST_AIBOX_FRAME_META_DIR})
    target_link_libraries(timemux_mixed_test PRIVATE PkgConfig::GST_APP gstaiboxframemeta)
    add_test(NAME timemux_mixed_test COMMAND timemux_mixed_test $<TARGET_FILE:gstaiboxtimemux>)
endif()
