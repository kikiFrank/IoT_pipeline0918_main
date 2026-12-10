# Qualcomm QIM SDK object tracker

The source in `upstream/` comes from Qualcomm's
[`gst-plugins-imsdk@72e02aee`](https://github.com/qualcomm/gst-plugins-imsdk/tree/72e02aeedfb51c0fa220974bd4b5b074a140223b/gst-plugin-objtracker).
That revision handles unmatched ByteTrack assignment indices as signed values.
The license and source notices are included in `upstream/`.

The build uses Eigen 3 headers and the SDK's GStreamer utility library.
The local changes load the algorithm library relative to the private plugin,
use the Eigen include root supplied by CMake, create the ByteTrack object
directly for each instance, and serialize allocation of IDs shared by concurrent
instances. The build places the plugin and its algorithm library in
`build_unified/ppe_tracking/`.
