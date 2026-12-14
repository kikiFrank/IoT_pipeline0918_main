static float3 rgb_at(__global const uchar* y, __global const uchar* uv, int4 planes,
                     int x, int row, float4 matrix, float2 gains) {
    const int uv_index = planes.z + (row / 2) * planes.w + (x & ~1);
    const float luma = ((float)y[planes.x + row * planes.y + x] - gains.x) * gains.y;
    const float cb = (float)uv[uv_index] - 128.0f;
    const float cr = (float)uv[uv_index + 1] - 128.0f;
    return rint(clamp((float3)(luma + matrix.x * cr,
                              luma + matrix.y * cb + matrix.z * cr,
                              luma + matrix.w * cb), 0.0f, 255.0f));
}

static float3 crop_rgb(__global const uchar* y, __global const uchar* uv,
                       int4 planes, int4 box, float4 matrix, float2 gains) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    const float x = box.x + clamp((col + 0.5f) * box.z / (float)get_global_size(0) - 0.5f, 0.0f, box.z - 1.0f);
    const float y_coord = box.y + clamp((row + 0.5f) * box.w / (float)get_global_size(1) - 0.5f, 0.0f, box.w - 1.0f);
    const int x0 = (int)x, y0 = (int)y_coord;
    const int x1 = min(x0 + 1, box.x + box.z - 1), y1 = min(y0 + 1, box.y + box.w - 1);
    const float fx = x - x0, fy = y_coord - y0;
    const float3 top = mix(rgb_at(y, uv, planes, x0, y0, matrix, gains),
                           rgb_at(y, uv, planes, x1, y0, matrix, gains), fx);
    const float3 bottom = mix(rgb_at(y, uv, planes, x0, y1, matrix, gains),
                              rgb_at(y, uv, planes, x1, y1, matrix, gains), fx);
    return mix(top, bottom, fy);
}

__kernel void osnet_crop(__global const uchar* y, __global const uchar* uv,
                         __global ushort* tensor, int4 planes, int4 box,
                         float4 matrix, float2 gains) {
    const float3 rgb = crop_rgb(y, uv, planes, box, matrix, gains);
    vstore3(convert_ushort3_sat_rte(rgb * 257.0f), get_global_id(1) * 128 + get_global_id(0), tensor);
}

__kernel void osnet_thumbnail(__global const uchar* y, __global const uchar* uv,
                              __global uchar* pixels, int4 planes, int4 box,
                              float4 matrix, float2 gains) {
    const float3 rgb = crop_rgb(y, uv, planes, box, matrix, gains);
    vstore3(convert_uchar3_sat_rte(rgb), get_global_id(1) * get_global_size(0) + get_global_id(0), pixels);
}
