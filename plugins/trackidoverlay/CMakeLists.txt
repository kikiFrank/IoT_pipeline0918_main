set(kernel "${CMAKE_CURRENT_SOURCE_DIR}/track_id_kernel.cl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernel}")
file(READ "${kernel}" kernel_source)
configure_file(kernel_source.hpp.in kernel_source.hpp @ONLY)

pkg_check_modules(GST_ALLOCATORS REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
add_library(aibox_trackid_overlay SHARED track_id_overlay.cpp)
target_compile_definitions(aibox_trackid_overlay PRIVATE
    CL_TARGET_OPENCL_VERSION=200 CL_USE_DEPRECATED_OPENCL_1_2_APIS)
target_include_directories(aibox_trackid_overlay PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/include" ${QCOM_OPENCL_INCLUDE_DIR}
    ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
target_link_libraries(aibox_trackid_overlay PRIVATE
    PkgConfig::GST_ALLOCATORS OpenCL::OpenCL ${GST_VIDEO_LIBRARIES} ${GST_LIBRARIES})
set_target_properties(aibox_trackid_overlay PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
