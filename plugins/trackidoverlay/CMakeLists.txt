add_library(aibox_trackid_overlay SHARED track_id_overlay.cpp)
target_include_directories(aibox_trackid_overlay PRIVATE
    "${PROJECT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS} ${GST_INCLUDE_DIRS} ${GST_VIDEO_INCLUDE_DIRS})
target_link_libraries(aibox_trackid_overlay PRIVATE
    PkgConfig::OVERLAY_ALLOCATORS ${OpenCV_LIBS} ${GST_VIDEO_LIBRARIES} ${GST_LIBRARIES})
target_compile_options(aibox_trackid_overlay PRIVATE -Wall -Wextra)
set_target_properties(aibox_trackid_overlay PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
