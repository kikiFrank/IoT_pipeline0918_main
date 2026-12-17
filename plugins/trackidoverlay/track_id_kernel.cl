// Each row uses five bits, with the leftmost pixel in the highest bit.
constant uchar digit_rows[11][7] = {
    {14, 17, 19, 21, 25, 17, 14},
    { 4, 12,  4,  4,  4,  4, 14},
    {14, 17,  1,  2,  4,  8, 31},
    {30,  1,  1, 14,  1,  1, 30},
    { 2,  6, 10, 18, 31,  2,  2},
    {31, 16, 16, 30,  1,  1, 30},
    {14, 16, 16, 30, 17, 17, 14},
    {31,  1,  2,  4,  8,  8,  8},
    {14, 17, 17, 14, 17, 17, 14},
    {14, 17, 17, 15,  1,  1, 14},
    {31,  4,  4,  4,  4,  4,  4},
};

static bool glyph_pixel(int x, int y, int scale, int count, ulong digits) {
    if (x < 0 || y < 0) return false;
    const int row = y / scale;
    const int column = x / scale;
    const int index = column / 6;
    const int bit = column % 6;
    if (row >= 7 || index >= count || bit >= 5) return false;
    const uint digit = (digits >> (4 * index)) & 15;
    return (digit_rows[digit][row] & (1 << (4 - bit))) != 0;
}

kernel void draw_track_id(global uchar* luma, int2 layout, int4 label, ulong digits) {
    const int local_x = get_global_id(0);
    const int local_y = get_global_id(1);
    const int x = local_x - 1;
    const int y = local_y - 1;
    const int scale = label.z;
    const int count = label.w;
    global uchar* pixel = luma + layout.x +
        (label.y + local_y) * layout.y + label.x + local_x;
    if (glyph_pixel(x, y, scale, count, digits)) {
        *pixel = 235;
        return;
    }
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (glyph_pixel(x + dx, y + dy, scale, count, digits)) {
                *pixel = 16;
                return;
            }
        }
    }
}
