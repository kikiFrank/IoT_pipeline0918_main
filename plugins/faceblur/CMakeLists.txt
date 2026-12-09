set(kernel "${CMAKE_CURRENT_SOURCE_DIR}/faceblur_kernel.cl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernel}")
file(READ "${kernel}" kernel_source)
configure_file(kernel_source.hpp.in kernel_source.hpp @ONLY)

pkg_check_modules(GST_ALLOCATORS REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
add_library(aibox_faceblur SHARED faceblur.cpp)
target_compile_definitions(aibox_faceblur PRIVATE CL_TARGET_OPENCL_VERSION=200 CL_USE_DEPRECATED_OPENCL_1_2_APIS)
target_include_directories(aibox_faceblur PRIVATE
    "${PROJECT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}"
    ${QCOM_OPENCL_INCLUDE_DIR} ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
target_link_libraries(aibox_faceblur PRIVATE PkgConfig::GST_ALLOCATORS OpenCL::OpenCL ${GST_VIDEO_LIBRARIES} ${GST_LIBRARIES})
set_target_properties(aibox_faceblur PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
