#!/bin/sh
# Native build on a Qualcomm target with the same headers as qtifaceinfer.
# sh plugins/qtifaceinfer/tests/atlas_compare_board.sh /tmp/atlas_compare
# /tmp/atlas_compare MODEL.bin plugins/qtifaceinfer/face_preprocess/kernels manifest.txt 0 > detections.jsonl
set -eu
out=${1:-atlas_compare_board}
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
cd "$(dirname "$0")/.."
exec "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I. -I../../include -I/usr/include/QNN \
    tests/atlas_compare_board.cpp FaceProcessor.cpp face_preprocess/FacePreprocess.cpp \
    scrfd_infer/QnnInferencer.cpp scrfd_infer/ScrfdDecode.cpp \
    arcface_infer/ArcFaceInfer.cpp arcface_infer/QnnInferencer.cpp \
    mem_management/dma_buffer.cpp mem_management/opencl_loader.cpp \
    -pthread -ldl -o "$out"
