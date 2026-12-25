#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
echo "logs $d"
# Use installed target headers and the same project include roots as the demo.
inc=$(sed -n 's/^CXX_INCLUDES = //p' build_unified/CMakeFiles/aibox_stream_pipeline_demo.dir/flags.make)
g++ -std=c++17 -ffunction-sections -fdata-sections -Wl,--gc-sections $inc tests/unit/rtsp_clients_board.cpp -o "$d/server" $(pkg-config --cflags --libs gstreamer-rtsp-server-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
cd "$d"
ffmpeg -nostdin -v error -f lavfi -i color=size=160x90:rate=10 -frames:v 1 -c:v libx264 -preset ultrafast -f h264 idr.h264 2>generate.log
./server idr.h264 >log 2>&1 &
server=$!
sleep 1
kill -0 "$server"
read_stream(){
  timeout 30 ffmpeg -nostdin -loglevel error -rtsp_transport tcp -timeout 17000000 -probesize 4096 -analyzeduration 300000 -i rtsp://127.0.0.1:19875/health -map 0:v:0 -c:v copy -f framecrc -flush_packets 1 - >"$1" 2>"$1.err" || true
}
read_stream normal &
normal=$!
sleep 1
read_stream fault
count=$(grep -c '^0,' fault || true)
echo "fault frames=$count"
read_stream retry &
retry=$!
rc=0; wait "$server" || rc=$?
wait "$normal";wait "$retry"
cat log |grep -E 'action=(closed|skip|resync|disconnect)|CRITICAL|WARNING'|tail -10
a=$(grep -c '^0,' normal || true); b=$(grep -c '^0,' retry || true)
echo "server=$rc normal=$a retry=$b"
test "$rc" = 0 && test "$a" -gt 195 && test "$b" -gt 20 && test "$count" -gt 15 && grep -q 'action=closed' log && ! grep -q 'CRITICAL' log
