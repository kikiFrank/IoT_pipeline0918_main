cmake_minimum_required(VERSION 3.16)
project(aiboxmot17converter VERSION 1.0.0 LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
find_package(OpenCL REQUIRED)
include(GNUInstallDirs)
include(${CMAKE_CURRENT_SOURCE_DIR}/../aiboxframemeta_common/FindAiboxFrameMetaLib.cmake)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0 gstreamer-base-1.0
                  gstreamer-video-1.0 gstreamer-allocators-1.0)

find_path(AIBOX_QTI_HEADERS gst/video/video-converter-engine.h HINTS "${QTI_SOURCE_ROOT}" REQUIRED)
find_library(AIBOX_QTI_VIDEO NAMES gstqtivideobase libgstqtivideobase.so.1 REQUIRED)
find_library(AIBOX_QTI_ML NAMES gstqtimlbase libgstqtimlbase.so.1 REQUIRED)
find_library(AIBOX_QTI_UTILS NAMES gstqtiutilsbase libgstqtiutilsbase.so.1 REQUIRED)
find_library(AIBOX_QTI_ALLOC NAMES gstqtiallocatorsbase libgstqtiallocatorsbase.so.1 REQUIRED)

add_library(gstaiboxmot17converter SHARED converter.cpp)
target_compile_features(gstaiboxmot17converter PRIVATE cxx_std_17)
target_compile_definitions(gstaiboxmot17converter PRIVATE CL_TARGET_OPENCL_VERSION=200
                           PACKAGE="aiboxmot17converter")
target_include_directories(gstaiboxmot17converter PRIVATE ../../include "${AIBOX_QTI_HEADERS}")
target_link_directories(gstaiboxmot17converter PRIVATE "${GST_AIBOX_FRAME_META_DIR}")
set_target_properties(gstaiboxmot17converter PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
target_link_libraries(gstaiboxmot17converter PRIVATE PkgConfig::GST OpenCL::OpenCL gstaiboxframemeta
    "${AIBOX_QTI_VIDEO}" "${AIBOX_QTI_ML}" "${AIBOX_QTI_UTILS}" "${AIBOX_QTI_ALLOC}")
install(TARGETS gstaiboxmot17converter LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/gstreamer-1.0)

option(AIBOX_MOT17_BOARD_CHECK "Build the board-only tensor comparison tool" OFF)
if(AIBOX_MOT17_BOARD_CHECK)
    pkg_check_modules(GST_APP REQUIRED IMPORTED_TARGET gstreamer-app-1.0)
    add_executable(aiboxmot17_compare compare.cpp)
    target_compile_features(aiboxmot17_compare PRIVATE cxx_std_17)
    target_include_directories(aiboxmot17_compare PRIVATE ../../include "${AIBOX_QTI_HEADERS}")
    target_link_libraries(aiboxmot17_compare PRIVATE PkgConfig::GST PkgConfig::GST_APP "${AIBOX_QTI_ALLOC}")
endif()
