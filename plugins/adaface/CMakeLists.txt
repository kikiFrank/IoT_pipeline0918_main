find_package(OpenCL REQUIRED)
find_package(Threads REQUIRED)

set(ADAFACE_KERNEL "${CMAKE_CURRENT_SOURCE_DIR}/adaface_preprocess.cl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ADAFACE_KERNEL}")
file(READ "${ADAFACE_KERNEL}" ADAFACE_KERNEL_SOURCE)
configure_file(kernel_source.hpp.in adaface_kernel_source.hpp @ONLY)

add_library(aibox_adaface_producer STATIC AdaFaceProducer.cpp AdaFaceClient.cpp)
set_target_properties(aibox_adaface_producer PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(aibox_adaface_producer PUBLIC cxx_std_17)
target_compile_definitions(aibox_adaface_producer PUBLIC CL_TARGET_OPENCL_VERSION=200)
target_include_directories(aibox_adaface_producer
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(aibox_adaface_producer PUBLIC OpenCL::OpenCL PRIVATE Threads::Threads)
target_compile_options(aibox_adaface_producer PRIVATE -Wall -Wextra)
