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
