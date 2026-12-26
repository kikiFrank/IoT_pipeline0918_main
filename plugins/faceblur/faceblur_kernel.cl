// Horizontal passes read the imported NV12 surface and write device scratch.
// Vertical passes write the filtered samples directly back into the same plane.
kernel void blur_lines(global uchar* luma, global uchar* chroma, global uchar* scratch,
                       int4 y_layout, int4 uv_layout, int radius_y, int vertical) {
    const int uv = get_global_id(1);
    const int channels = uv ? 2 : 1;
    const int radius = uv ? max(2, radius_y / 2) : radius_y;
    const int4 layout = uv ? uv_layout : y_layout;
    const int width = layout.z, height = layout.w;
    const int packed_pitch = width * channels;
    const int line = get_global_id(0);
    if (line >= (vertical ? packed_pitch : height * channels)) return;
    global uchar* frame = (uv ? chroma : luma) + layout.x;
    global uchar* temp = scratch + (uv ? y_layout.z * y_layout.w : 0);
    const int row = line / channels, component = line % channels;
    global const uchar* input = vertical ? temp + line : frame + row * layout.y + component;
    global uchar* output = vertical ? frame + line : temp + row * packed_pitch + component;
    const int length = vertical ? height : width;
    const int in_step = vertical ? packed_pitch : channels;
    const int out_step = vertical ? layout.y : channels;
    int sum = radius * input[0];
    for (int i = 0; i <= radius; ++i)
        sum += input[min(i, length - 1) * in_step];
    for (int i = 0; i < length; ++i) {
        output[i * out_step] = (sum + radius) / (2 * radius + 1);
        sum += input[min(i + radius + 1, length - 1) * in_step] -
               input[max(i - radius, 0) * in_step];
    }
}

// Atlas mode. Each work group reduces a single channel of one ROI to a
// low-frequency surface. The output has no contribution from the original
// unfiltered pixel. Source rectangles in one batch are disjoint in Y and UV.
typedef struct { int4 rects[8]; } MaskBatch;

kernel void privacy_reduce(global const uchar* y, global const uchar* uv,
                           global float* low, int4 layout, MaskBatch batch) {
    const int col = get_local_id(0), row = get_local_id(1);
    const int k = get_group_id(2), channel = k % 3;
    const int4 b = batch.rects[k / 3];
    const int2 dim = b.zw / (channel ? 2 : 1);
    const int pitch = channel ? layout.w : layout.y;
    const int offset = channel ? layout.z + (b.y/2)*pitch + b.x + channel-1
                               : layout.x + b.y*pitch + b.x;
    global const uchar* src = (channel ? uv : y) + offset;
    int sum = 0;
    // Stratified samples bound the cost even for a full-frame emergency mask.
    for (int j = 0; j < 4; ++j) {
        const int iy = ((8*row + 2*j + 1)*dim.y) >> 7;
        for (int i = 0; i < 4; ++i) {
            const int ix = ((8*col + 2*i + 1)*dim.x) >> 7;
            sum += src[iy*pitch + ix*(channel ? 2 : 1)];
        }
    }
    local float a[256], temp[256];
    const int index = 16*row + col;
    a[index] = sum * (1.f/16.f);
    barrier(CLK_LOCAL_MEM_FENCE);
    float h = 0;
    for (int i = -3; i <= 3; ++i) h += a[16*row + clamp(col+i,0,15)];
    temp[index] = h;
    barrier(CLK_LOCAL_MEM_FENCE);
    float v = 0;
    for (int j = -3; j <= 3; ++j) v += temp[16*clamp(row+j,0,15) + col];
    low[k*256 + index] = v * (1.f/49.f);
}

inline uchar reconstruct(global const float* src, float2 pos) {
    const float2 q = clamp(pos, (float2)(0.f), (float2)(15.f));
    const int2 p = convert_int2(q), r = min(p+1, (int2)(15));
    const float2 f = q - convert_float2(p);
    return convert_uchar_sat_rte(mix(mix(src[p.y*16+p.x], src[p.y*16+r.x], f.x),
                                     mix(src[r.y*16+p.x], src[r.y*16+r.x], f.x), f.y));
}

kernel void privacy_expand(global uchar* y, global uchar* uv,
                           global const float* low, int4 layout, MaskBatch batch) {
    const int k = get_global_id(2);
    const int4 b = batch.rects[k];
    const int x = get_global_id(0)*2, row = get_global_id(1)*2;
    if (x >= b.z || row >= b.w) return;
    global const float* grid = low + k*768;
    const float2 step = 16.f/convert_float2(b.zw);
    const float2 q = (convert_float2((int2)(x,row)) + 1.f)*step - .5f;
    const float2 d = step*.5f;
    global uchar* out = y + layout.x + (b.y+row)*layout.y + b.x+x;
    out[0] = reconstruct(grid,q-d);
    out[1] = reconstruct(grid,q+(float2)(d.x,-d.y));
    out[layout.y] = reconstruct(grid,q+(float2)(-d.x,d.y));
    out[layout.y+1] = reconstruct(grid,q+d);
    global uchar* chroma = uv + layout.z + ((b.y+row)/2)*layout.w + b.x+x;
    chroma[0] = reconstruct(grid+256,q);
    chroma[1] = reconstruct(grid+512,q);
}

// Build packed Y/2, Y/4, Y/8 directly from the imported, pre-blur NV12 Y.
// Padding is replicated at the input edge. No CPU pixel mapping/readback.
kernel void flow_pyramid(global const uchar *src, int4 plane,
                         global uchar *dst, int offset) {
    int bx = (int)get_global_id(0), by = (int)get_global_id(1);
    int w = (int)get_global_size(0), h = (int)get_global_size(1);
    global uchar *fine = dst + offset;
    global uchar *mid = fine + 16*w*h;
    global uchar *low = mid + 4*w*h;
    int sum = 0;
    for (int j = 0; j < 2; ++j) {
        int4 block = (int4)(0);
        for (int i = 0; i < 2; ++i) {
            int4 rows = (int4)(0);
            for (int v=0; v<2; ++v) {
                int y=min(8*by + j*4 + i*2 + v, plane.w-1);
                global const uchar* p=src + plane.x + plane.y*y;
                int x=8*bx;
                if (x+8 <= plane.z) {
                    uchar8 r=vload8(0,p+x);
                    rows+=convert_int4(r.even)+convert_int4(r.odd);
                } else {
                    // Adreno's compiler rejects vector subscripts.
                    int end=plane.z-1;
                    rows+=(int4)(p[min(x,end)]+p[min(x+1,end)],
                                 p[min(x+2,end)]+p[min(x+3,end)],
                                 p[min(x+4,end)]+p[min(x+5,end)],
                                 p[min(x+6,end)]+p[min(x+7,end)]);
                }
            }
            vstore4(convert_uchar4((rows+2)/4),0,fine + (4*by+2*j+i)*4*w+4*bx);
            block+=rows;
        }
        int2 m=block.even + block.odd;
        vstore2(convert_uchar2((m+8)/16),0,mid + (2*by+j)*2*w+2*bx);
        sum+=m.x+m.y;
    }
    low[by*w+bx]=(uchar)((sum+32)/64);
}

inline float flow_sample(global const uchar *im, int w, float2 f) {
    int2 p=convert_int2(f);
    uchar2 a=vload2(0,im+p.y*w+p.x), b=vload2(0,im+(p.y+1)*w+p.x);
    float2 t=f-convert_float2(p), u=mix(convert_float2(a),convert_float2(b),t.y);
    return mix(u.x,u.y,t.x);
}

// Inverse-compositional 5x5 Lucas-Kanade. Reject aperture/low-texture
// patches and poor matches; a coarser displacement initializes each level.
inline int flow_lk(global const uchar *a, global const uchar *b,
                   int2 shape,float2 pt, float2 *d) {
    int2 p=convert_int2_rte(pt);
    if (any(p<3) || any(p>=shape-3)) return 0;
    int w=shape.x;
    float xx=0,xy=0,yy=0;
    float2 pos=convert_float2(p);
    global const uchar *base=a+p.y*w+p.x;
    for (int i=-2;i<=2;++i) for (int j=-2;j<=2;++j) {
        global const uchar *q=base+i*w+j;
        float x=0.5f*(q[1]-q[-1]), y=0.5f*(q[w]-q[-w]);
        xx+=x*x; xy+=x*y; yy+=y*y;
    }
    float det=xx*yy-xy*xy;
    if (!(det>100.f*(xx+yy))) return 0;
    float cost=0.f;
    for(int it=0;it<4;++it) {
        float2 target=pos+*d;
        if (any(target<2.f)||any(target>=convert_float2(shape-3))) return 0;
        float2 e=(float2)(0.f);
        cost=0.f;
        for (int i=-2;i<=2;++i) for(int j=-2;j<=2;++j) {
            global const uchar *q=base+i*w+j;
            float err=q[0]-flow_sample(b,w,target+(float2)(j,i));
            e+=err*0.5f*(float2)(q[1]-q[-1],q[w]-q[-w]);
            cost+=fabs(err);
        }
        float2 step=(float2)(yy*e.x-xy*e.y,xx*e.y-xy*e.x)/det;
        *d+=clamp(step,-1.5f,1.5f);
        if(dot(step,step)<.004f) break;
    }
    return cost<25.f*20.f;
}

typedef struct { float4 rect[8]; int origin[8]; } FlowPacket;
// One group per measured or recently tracked face. Search a 16x16 coarse
// displacement window at 1/8 resolution; refine a sparse 5x5 grid at 1/4
// and 1/2 resolution, then check each point against the reverse flow.
kernel void flow_sparse(global const uchar *ring,int2 low,int current,
                        FlowPacket packet,global float2 *offsets) {
    int l=(int)get_local_id(0), k=(int)get_group_id(0);
    float4 rect=packet.rect[k];
    int n=low.x*low.y;
    global const uchar *a=ring+packet.origin[k], *b=ring+current;
    global const uchar *a8=a+20*n, *b8=b+20*n;
    int2 coarse=(int2)(l%16-8,l/16-8);
    float2 center=(rect.xy+.5f*rect.zw-3.5f)/8.f;
    float2 spacing=fmax((float2)(1.f),rect.zw/88.f);
    float score=.5f*convert_float(coarse.x*coarse.x+coarse.y*coarse.y);
    for(int row=-3;row<=3;++row) for(int col=-3;col<=3;++col) {
        int2 p=convert_int2_rte(center+spacing*(float2)(col,row));
        int2 q=clamp(p+coarse,(int2)(0),low-1);
        p=clamp(p,(int2)(0),low-1);
        score+=fabs((float)(a8[p.y*low.x+p.x]-b8[q.y*low.x+q.x]));
    }
    local float scores[256];
    local int ids[256];
    scores[l]=score;
    ids[l]=l;
    for(int s=128;s>0;s/=2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(l<s && scores[l+s]<scores[l]) {
            scores[l]=scores[l+s]; ids[l]=ids[l+s];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(l>=25) return;
    float2 delta=convert_float2((int2)(ids[0]%16-8,ids[0]/16-8))*2.f;
    float2 pt=rect.xy+rect.zw*(.5f+.16f*(float2)(l%5-2,l/5-2));
    float2 refinement=delta;
    if(flow_lk(a+16*n,b+16*n,low*2,(pt-1.5f)/4.f,&refinement)) delta=refinement;
    delta*=2.f;
    float2 f=(pt-.5f)/2.f;
    int ok=flow_lk(a,b,low*4,f,&delta);
    float2 reverse=-delta;
    if(ok) ok=flow_lk(b,a,low*4,f+delta,&reverse);
    if(ok) ok=length(delta+reverse)<1.5f;
    offsets[k*25+l]=ok ? delta*2.f : (float2)(9999.f);
}
