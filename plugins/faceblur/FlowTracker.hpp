#pragma once
// Included by faceblur.cpp after the OpenCL helpers. The plugin has one
// in-place instance per render stream; never attach predictions to detector
// metadata or retain a borrowed DMA-BUF after returning to GStreamer.
class FlowTracker {
  using Box = aibox::face::IntBox;
  struct Track {
    Box box;
    gint64 sample;
    bool moved;
    bool anchored;
  };
  struct Job {
    Track t;
    int origin;
    bool fresh;
  };
  struct Packet { cl_float4 rect[8]; cl_int origin[8]; };
  static_assert(sizeof(Packet)==160);
  static constexpr int kRing=6;
  struct Frame {
    guint64 id=G_MAXUINT64;
    gint64 time=0;
  };
  std::array<Frame,kRing> frames_{};
  int latest_=-1, sx_=0, sy_=0, size_=0;
  guint64 epoch_=0;
  std::string cam_;
  std::vector<Track> tracks_;
  cl_context context_=nullptr;
  cl_command_queue queue_=nullptr;
  cl_mem ring_=nullptr, result_=nullptr;
  cl_kernel pyramid_=nullptr, lk_=nullptr;
  gint64 ttl_=0;
  bool audit_=false;
  // Per-stream health counters. No coordinate logging or extra GPU reads.
  struct Window {
    unsigned frames=0, moved=0, rejected=0, no_source=0;
    gint64 total_us=0, peak_us=0;
  } window_;

  template<class T>
  static void Arg(cl_kernel k, cl_uint n, const T& value) {
    Check(clSetKernelArg(k,n,sizeof(value),&value));
  }

  int Origin(guint64 id) const {
    if (id!=G_MAXUINT64)
      for(int i=0;i<kRing;++i) if(frames_[i].id==id) return i;
    return -1;
  }

  void Capture(Plane y,int w,int h,int slot) {
    if (!ring_) {
      sx_=(w+7)/8; sy_=(h+7)/8;
      if (gint64(sx_)*sy_*21*kRing>G_MAXINT) throw cl_int(CL_INVALID_BUFFER_SIZE);
      size_=sx_*sy_*21;
      cl_int err=0;
      ring_=clCreateBuffer(context_,CL_MEM_READ_WRITE,size_t(kRing)*size_,nullptr,&err);
      Check(err);
    }
    cl_int4 plane={{y.offset,y.stride,w,h}};
    Arg(pyramid_,0,y.gpu);
    Arg(pyramid_,1,plane);
    Arg(pyramid_,2,ring_);
    Arg(pyramid_,3,slot*size_);
    const size_t grid[]={size_t(sx_),size_t(sy_)};
    Check(clEnqueueNDRangeKernel(queue_,pyramid_,2,nullptr,grid,nullptr,0,nullptr,nullptr));
  }

  static float Median(float* a,int n) {
    std::nth_element(a,a+n/2,a+n);
    return a[n/2];
  }

  // Reject isolated motion and shape changes inconsistent with the face.
  static bool Update(Box& b,const cl_float2* motion,int w,int h) {
    float x[25],y[25],scale[25];
    int count=0;
    for(int i=0;i<25;++i) {
      const auto& d=motion[i].s;
      if (std::abs(d[0])<=90 && std::abs(d[1])<=90) {
        x[count]=d[0]; y[count++]=d[1];
      }
    }
    if (count<5) return false;
    float dx=Median(x,count),dy=Median(y,count);
    float tolerance=std::clamp(0.09f*std::min(b.w,b.h),2.5f,10.f);
    int inliers=0, ns=0;
    for(int i=0;i<25;++i) {
      const auto& d=motion[i].s;
      if (!(std::abs(d[0]-dx)<=tolerance && std::abs(d[1]-dy)<=tolerance)) continue;
      x[inliers]=d[0]; y[inliers++]=d[1];
      float px=(i%5-2)*.16f*b.w,py=(i/5-2)*.16f*b.h;
      float dist=px*px+py*py;
      if(dist>64.f) scale[ns++]=((d[0]-dx)*px+(d[1]-dy)*py)/dist;
    }
    if (inliers<5 || inliers*2<count) return false;
    dx=Median(x,inliers); dy=Median(y,inliers);
    if (std::hypot(dx,dy)>std::max(24.f,1.4f*std::max(b.w,b.h))) return false;
    float dz=ns>=8 ? std::clamp(Median(scale,ns),-.07f,.1f) : 0.f;
    const int l=std::max(0,int(std::round(b.x+dx-dz*b.w*.5f)));
    const int t=std::max(0,int(std::round(b.y+dy-dz*b.h*.5f)));
    const int r=std::min(w,int(std::round(b.x+b.w+dx+dz*b.w*.5f)));
    const int bot=std::min(h,int(std::round(b.y+b.h+dy+dz*b.h*.5f)));
    if (r-l<4 || bot-t<4) return false;
    b={l,t,r-l,bot-t};
    return true;
  }

  static bool Same(const Box& a,const Box& b) {
    float cross=std::max(0,std::min(a.x+a.w,b.x+b.w)-std::max(a.x,b.x))*
          float(std::max(0,std::min(a.y+a.h,b.y+b.h)-std::max(a.y,b.y)));
    return cross>.45f*std::min(float(a.w)*a.h,float(b.w)*b.h);
  }

  void Advance(const std::vector<Job>& jobs, int w,int h,int& rejected) {
    tracks_.clear();
    cl_int2 shape={{sx_,sy_}};
    for(size_t i=0;i<jobs.size();i+=8) {
      Packet packet{};
      size_t n=std::min<size_t>(8,jobs.size()-i);
      for(size_t j=0;j<n;++j) {
        const Job& job=jobs[i+j];
        const Box& b=job.t.box;
        packet.rect[j]={{float(b.x),float(b.y),float(b.w),float(b.h)}};
        packet.origin[j]=job.origin*size_;
      }
      Arg(lk_,0,ring_);
      Arg(lk_,1,shape);
      Arg(lk_,2,latest_*size_);
      Arg(lk_,3,packet);
      Arg(lk_,4,result_);
      size_t local=256,global=n*local;
      Check(clEnqueueNDRangeKernel(queue_,lk_,1,nullptr,&global,&local,0,nullptr,nullptr));
      cl_float2 flow[8*25];
      Check(clEnqueueReadBuffer(queue_,result_,CL_TRUE,0,n*25*sizeof(cl_float2),flow,0,nullptr,nullptr));
      for(size_t j=0;j<n;++j) {
        const Job& job=jobs[i+j];
        auto candidate=job.t;
        if (job.origin!=latest_) {
          candidate.moved=Update(candidate.box,flow+25*j,w,h);
          if (!candidate.moved) {
            ++rejected;
            if (!job.fresh) continue;
            // Keep the normal measured mask for this frame only. After a
            // failed warp it is not a valid seed for the current pyramid.
            candidate.anchored=false;
          }
        }
        // Prefer measured boxes. Do not suppress adjacent true detections.
        if (!job.fresh && std::any_of(tracks_.begin(),tracks_.end(),
            [&](const Track& other){return Same(candidate.box,other.box);})) continue;
        tracks_.push_back(candidate);
      }
    }
  }

 public:
  ~FlowTracker() {
    Reset();
    if (result_) clReleaseMemObject(result_);
    if (lk_) clReleaseKernel(lk_);
    if (pyramid_) clReleaseKernel(pyramid_);
  }

  void Init(cl_context context,cl_command_queue queue,cl_program program) {
    audit_=g_strcmp0(g_getenv("AIBOX_FACE_ATLAS_AUDIT"),"1")==0;
    auto value=g_getenv("AIBOX_FLOW_MS");
    if (!value || !*value) return;
    char* end=nullptr;
    auto ms=g_ascii_strtoll(value,&end,10);
    if (!end || *end || ms<0 || ms>500) throw cl_int(CL_INVALID_VALUE);
    ttl_=ms*1000;
    if (!ttl_) return;
    context_=context; queue_=queue;
    cl_int err=0;
    pyramid_=clCreateKernel(program,"flow_pyramid",&err);
    Check(err);
    lk_=clCreateKernel(program,"flow_sparse",&err);
    Check(err);
    result_=clCreateBuffer(context_,CL_MEM_WRITE_ONLY,8*25*sizeof(cl_float2),nullptr,&err);
    Check(err);
    g_printerr("[FLOW_READY] ttl_ms=%lld levels=3\n",(long long)ms);
  }

  void Reset() {
    tracks_.clear();
    frames_={};
    latest_=-1;
    if (ring_) clReleaseMemObject(ring_);
    ring_=nullptr;
  }

  bool Enabled() const {return ttl_>0;}
  bool Audit() const {return audit_;}

  void Run(GstBuffer* buffer,int w,int h,Plane y,std::vector<Box>& boxes) {
    gint64 now=g_get_monotonic_time();
    auto* meta=gst_buffer_get_custom_meta(buffer,aibox::face::privacy::kName);
    auto* s=meta ? gst_custom_meta_get_structure(meta) : nullptr;
    const char* cam=s ? gst_structure_get_string(s,"flow-cam") : nullptr;
    guint64 frame,epoch,src;
    gint64 age;
    if (!cam || !*cam || !gst_structure_get_uint64(s,"flow-frame",&frame) ||
        !gst_structure_get_uint64(s,"flow-src",&src) ||
        !gst_structure_get_uint64(s,"flow-epoch",&epoch) ||
        !gst_structure_get_int64(s,"flow-age",&age)) {
      Reset();
      return;
    }
    int rejected=0;
    if (Enabled()) {
      if (cam_!=cam || epoch!=epoch_) window_={};
      if (latest_>=0 && (cam_!=cam || epoch!=epoch_ || frames_[latest_].id>=frame ||
                         now-frames_[latest_].time>500000 ||
                         GST_BUFFER_FLAG_IS_SET(buffer,GST_BUFFER_FLAG_DISCONT))) Reset();
      epoch_=epoch; cam_=cam;
      const int prev=latest_;
      latest_=(latest_+1)%kRing;
      frames_[latest_]={frame,now};
      Capture(y,w,h,latest_);
      int origin=Origin(src);
      std::vector<Job> jobs;
      // Unknown source: preserve the measured mask only, never invent a
      // displacement from a different camera, generation or source frame.
      const bool can_move=origin>=0 && age>=0 && age<=ttl_;
      for (const auto& b:boxes)
        jobs.push_back({{b,now-age,false,can_move},can_move?origin:latest_,true});
      for (const auto& t:tracks_) {
        if (!t.anchored || prev<0 || now-t.sample>ttl_ || t.sample>now) continue;
        if (origin==prev && std::any_of(boxes.begin(),boxes.end(),
            [&](const Box& b){return Same(b,t.box);})) continue;
        jobs.push_back({t,prev,false});
      }
      Advance(jobs,w,h,rejected);
      if (jobs.empty()) Check(clFinish(queue_));
      boxes.clear();
      for (const auto& t:tracks_) {
        boxes.push_back(t.box);
        window_.moved+=t.moved;
      }
      const auto elapsed=g_get_monotonic_time()-now;
      window_.rejected+=rejected;
      window_.no_source+=(age<0 || src==G_MAXUINT64);
      window_.total_us+=elapsed;
      window_.peak_us=std::max(window_.peak_us,elapsed);
      if (++window_.frames==500) {
        g_printerr("[FLOW_STATS] %s frames=%u moved=%u rejected=%u no_source=%u "
                   "mean_us=%" G_GINT64_FORMAT " peak_us=%" G_GINT64_FORMAT "\n",
                   cam,window_.frames,window_.moved,window_.rejected,window_.no_source,
                   window_.total_us/window_.frames,window_.peak_us);
        window_={};
      }
    }
    if (audit_) {
      int moved=0;
      std::string details;
      gint64 elapsed=g_get_monotonic_time()-now;
      for(size_t i=0;i<boxes.size();++i) {
        const auto& b=boxes[i];
        bool supported=Enabled() && tracks_[i].moved;
        moved+=supported;
        char item[128];
        std::snprintf(item,sizeof(item)," %d,%d,%d,%d,%lld,%d",b.x&~1,b.y&~1,
            (b.x+b.w+1)&~1,(b.y+b.h+1)&~1,
            (long long)(Enabled()?now-tracks_[i].sample:age),int(supported));
        details+=item;
      }
      g_printerr("[FLOW] %s %llu %lld %lld %lld %d %d%s\n",cam,
         (unsigned long long)frame,(long long)src,(long long)age,(long long)elapsed,
         moved,rejected,details.c_str());
    }
  }
};
