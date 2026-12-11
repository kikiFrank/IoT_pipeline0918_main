set(kernel "${CMAKE_CURRENT_SOURCE_DIR}/osnet_preprocess.cl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernel}")
file(READ "${kernel}" OSNET_KERNEL_SOURCE)
configure_file(kernel_source.hpp.in osnet_kernel_source.hpp @ONLY)

pkg_check_modules(OSNET_ALLOCATORS REQUIRED IMPORTED_TARGET gstreamer-allocators-1.0)
add_library(aibox_osnet_producer STATIC
    OsNetProducer.cpp PersonAssociation.cpp ../adaface/AdaFaceClient.cpp)
target_include_directories(aibox_osnet_producer PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../adaface" ${QCOM_OPENCL_INCLUDE_DIR}
    ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
target_compile_definitions(aibox_osnet_producer PRIVATE CL_TARGET_OPENCL_VERSION=200)
target_link_libraries(aibox_osnet_producer PRIVATE PkgConfig::OSNET_ALLOCATORS
    OpenCL::OpenCL Threads::Threads ${GST_LIBRARIES} ${GST_VIDEO_LIBRARIES})
target_compile_options(aibox_osnet_producer PRIVATE -Wall -Wextra)
