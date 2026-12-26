#!/bin/sh
# Run on the board. The optional argument is the directory containing the
# faceblur library built from this checkout. The first four tests need no HTP.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/../../.." && pwd)
lib=${1:-"$root/build_unified/lib"}
lib=$(CDPATH= cd -- "$lib" && pwd)
tmp=$(mktemp -d)
trap 'rm -f "$tmp/person_atlas_test" "$tmp/measured_masks_test" "$tmp/borrowed_input_test" "$tmp/privacy_meta_test" "$tmp/privacy_gpu_test" "$tmp/atlas_scheduler_test"; rmdir "$tmp"' EXIT
cd "$root"
for name in person_atlas_test measured_masks_test borrowed_input_test privacy_meta_test atlas_scheduler_test; do
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 -pthread -Iinclude \
      "plugins/qtifaceinfer/tests/$name.cpp" $(pkg-config --cflags --libs gstreamer-1.0) \
      -o "$tmp/$name"
    "$tmp/$name"
    echo "$name PASS"
done
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude \
  plugins/faceblur/privacy_gpu_test.cpp \
  $(pkg-config --cflags --libs gstreamer-allocators-1.0 gstreamer-video-1.0) \
  -L"$lib" -laibox_faceblur -Wl,-rpath,"$lib" -o "$tmp/privacy_gpu_test"
LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" "$tmp/privacy_gpu_test"
if [ "${2:-}" = --flow ]; then
    LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" "$tmp/privacy_gpu_test" --flow
fi
