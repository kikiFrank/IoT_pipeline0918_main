// Standalone board regression. Pass the built libaibox_faceblur.so via -l.
#include "aibox/face/PrivacyMask.hpp"
#include <gst/allocators/gstfdmemory.h>
#include <gst/video/video.h>
#include <linux/dma-heap.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cassert>
#include <cstdio>

extern "C" {
void* custom_create_handle(void*, void*);
void custom_delete_handle(void*);
void custom_set_cfg(void*, const GstVideoInfo*, const GstVideoInfo*);
int custom_process_buffer_inplace(void*, GstBuffer*);
}

int main(int argc, char** argv) {
  using namespace aibox::face::privacy;
  g_setenv("AIBOX_FACE_ATLAS","1",TRUE);
  gst_init(&argc, &argv);
  const bool flow = argc==2 && std::strcmp(argv[1],"--flow")==0;
  if (flow) {
    g_setenv("AIBOX_FLOW_MS","350",TRUE);
    g_setenv("AIBOX_FACE_ATLAS_AUDIT","1",TRUE);
  }
  constexpr int w = 640, h = 480, bytes = w*h*3/2;
  auto heap = open("/dev/dma_heap/system", O_RDWR|O_CLOEXEC);
  assert(heap >= 0);
  dma_heap_allocation_data data{};
  data.len = bytes;
  data.fd_flags = O_RDWR|O_CLOEXEC;
  assert(ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &data) == 0);
  close(heap);
  auto* mem = static_cast<unsigned char*>(mmap(nullptr, bytes, PROT_READ|PROT_WRITE,
                                              MAP_SHARED, data.fd, 0));
  assert(mem != MAP_FAILED);
  auto sync = [&](unsigned flags) {
    dma_buf_sync op{};
    op.flags = flags;
    assert(ioctl(data.fd,DMA_BUF_IOCTL_SYNC,&op) == 0);
  };
  GstVideoInfo info{};
  assert(gst_video_info_set_format(&info, GST_VIDEO_FORMAT_NV12, w, h));
  auto* allocator = gst_fd_allocator_new();
  auto* buf = gst_buffer_new();
  gst_buffer_append_memory(buf, gst_fd_allocator_alloc(allocator, data.fd, bytes,
                                                       GST_FD_MEMORY_FLAG_NONE));
  gst_object_unref(allocator);
  int dummy = 1;
  auto* plugin = custom_create_handle(&dummy, nullptr);
  assert(plugin);
  custom_set_cfg(plugin,&info,&info);
  // 60 disjoint odd-coordinate regions, an overlap and a box on the border.
  std::vector<Rect> boxes;
  for (int i=0; i<60; ++i) {
    float x=64*(i%10)+5, y=64*(i/10)+5;
    boxes.push_back({x,y,x+30,y+30});
  }
  boxes.push_back({20,20,60,60});
  boxes.push_back({580,400,640,480});
  assert(Write(buf,w,h,boxes));
  auto pattern=[](int x,int row) { return ((x/3 + row/3)%2) ? 220 : 20; };
  sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
  for (int i=0; i<bytes; ++i) mem[i]=pattern(i%w,i/w);
  sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
  assert(custom_process_buffer_inplace(plugin,buf)==0);
  sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);
  int changed=0;
  for (int i=0; i<bytes; ++i) {
    int x=i%w, row=i/w;
    int y=row<h ? row : 2*(row-h);
    bool inside=false;
    for (auto b:boxes) {
      if (x>=(int(b.x1)&~1) && x<((int(b.x2)+1)&~1) &&
          y>=(int(b.y1)&~1) && y<((int(b.y2)+1)&~1)) {inside=true;break;}
    }
    if (inside) {
      assert(mem[i]>40 && mem[i]<200);
      ++changed;
    } else assert(mem[i]==pattern(x,row));
  }
  sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
  assert(changed>60*30*30);
  if (flow) {
    // A deterministic moving texture. First mask arrives one frame late;
    // the third frame has no detection. Verify both actual rendered regions,
    // then verify reset on a stream change and expiry on an empty result.
    auto draw = [&](int step,guint64 epoch,guint64 source,gint64 age,
                    bool measurement,bool expect) {
      auto* old=gst_buffer_get_custom_meta(buf,kName);
      assert(old && gst_buffer_remove_meta(buf,&old->meta));
      GST_BUFFER_PTS(buf)=step*100*GST_MSECOND;
      const int origin=112+(step-1)*16;
      std::vector<Rect> m;
      if(measurement) m.push_back({float(origin),112,float(origin+112),224});
      assert(Write(buf,w,h,m));
      auto* meta=gst_buffer_get_custom_meta(buf,kName);
      gst_structure_set(gst_custom_meta_get_structure(meta),
          "flow-cam",G_TYPE_STRING,"synthetic",
          "flow-frame",G_TYPE_UINT64,guint64(step),
          "flow-epoch",G_TYPE_UINT64,epoch,
          "flow-src",G_TYPE_UINT64,source,
          "flow-age",G_TYPE_INT64,age,nullptr);
      auto texture=[&](int x,int y) {
        guint32 hash=guint32(x+512-16*step)/3u+2048u*(guint32(y)/3u);
        hash=(hash^(hash>>16))*0x7feb352du;
        hash=(hash^(hash>>15))*0x846ca68bu;
        return static_cast<unsigned char>(20+(hash>>24)%210);
      };
      sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE);
      for(int i=0;i<w*h;++i) mem[i]=texture(i%w,i/w);
      sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE);
      assert(custom_process_buffer_inplace(plugin,buf)==0);
      sync(DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ);
      int touched=0,wrong=0;
      for(int i=0;i<w*h;++i) {
        int x=i%w,y=i/w;
        if(mem[i]==texture(x,y)) continue;
        ++touched;
        if(x<origin+16-2 || x>=origin+16+112+2 || y<110 || y>=226) ++wrong;
      }
      sync(DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ);
      std::printf("flow step=%d touched=%d outside=%d\n",step,touched,wrong);
      assert(wrong==0);
      assert(expect ? touched>11500 : touched==0);
    };
    draw(1,0,G_MAXUINT64,-1,false,false);
    draw(2,0,1,100000,true,true);
    draw(3,0,2,100000,false,true);
    draw(4,1,G_MAXUINT64,-1,false,false);
    draw(5,1,4,100000,true,true);
    g_usleep(360000);
    draw(6,1,5,100000,false,false);
    std::puts("sparse GPU flow translation / empty / epoch / expiry PASS");
  }
  custom_delete_handle(plugin);
  munmap(mem,bytes);
  gst_buffer_unref(buf);
  std::printf("privacy GPU: PASS, %zu masks, %d filtered NV12 bytes, outside unchanged\n",
              boxes.size(),changed);
}
