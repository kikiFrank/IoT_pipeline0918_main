# AIBox PPE tracker

The pipeline defaults to the custom GStreamer element `aiboxppetracker`.
Build target `aibox_ppetracker` produces `aiboxppetracker/libgstaiboxppetracker.so`
and its sibling `libaibox-objtracker-bytetrack.so`. Ship both together.
To select the official implementation, set `AIBOX_PPE_TRACKER_PLUGIN` to
the absolute path of the SDK's `libgstqtiobjtracker.so`. Its factory remains
`qtiobjtracker`. A failed load stops tracker setup without switching backends.

The source in `upstream/` comes from Qualcomm's
[`gst-plugins-imsdk@72e02aee`](https://github.com/qualcomm/gst-plugins-imsdk/tree/72e02aeedfb51c0fa220974bd4b5b074a140223b/gst-plugin-objtracker).
That revision handles unmatched ByteTrack assignment indices as signed values.
The license and source notices are included in `upstream/`.

The build uses Eigen 3 headers and the SDK's GStreamer utility library.
The local changes load the algorithm library relative to the private plugin,
use the Eigen include root supplied by CMake, create the ByteTrack object
directly for each instance, and serialize allocation of IDs shared by concurrent
instances. The build places the plugin and its algorithm library in
`build_unified/aiboxppetracker/`.

The local ByteTrack fork penalizes height and bottom-edge discrepancies
when multiple tracks compete, adds a lost-track age penalty against strong
live matches, and resets height velocity on loss. The synthetic competition
in `tests/ppe_tracking_test.cpp` covers this custom behavior.
