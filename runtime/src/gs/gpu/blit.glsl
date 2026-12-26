// OpenGL version of blit.wgsl: draws the display buffer over the viewport. The host prepends
// the #version line and VERTEX for the vertex stage.
layout(std140, binding = 2) uniform Blit {
    uint width, height, current, previous, blend, out_width, out_height, options;
    float crop_top, crop_height;
    uint text, pad1; // text: the bars that are cut off hold some
};

#ifdef BARS
// Counts the lit pixels in the bars above and below the 16:9 view and, from bit 19 on, the black ones in four rows
// just inside the view: a menu has a taller bar at the bottom.
layout(local_size_x = 64) in;
layout(std430, binding = 5) readonly buffer Pixels { uint pixels[]; };
layout(std430, binding = 4) buffer Lit { uint lit; };
void main() {
    uint x = gl_GlobalInvocationID.x, bar = height * 23u / 200u, n = 0u;
    if (x >= width) return;
    for (uint y = 0u; y < bar; ++y) {
        vec3 a = unpackUnorm4x8(pixels[current + y * width + x]).rgb, b = unpackUnorm4x8(pixels[current + (height - 1u - y) * width + x]).rgb;
        if (max(max(a.r, a.g), a.b) > 0.15) ++n;
        if (max(max(b.r, b.g), b.b) > 0.15) ++n;
    }
    for (uint i = 0u; i < 4u; ++i) {
        uint y = height * (820u + i * 15u) / 1000u;
        if ((pixels[current + y * width + x] & 0xFCFCFCu) == 0u) n += 1u << 19u;
    }
    if (n != 0u) atomicAdd(lit, n);
}
#elif defined(VERTEX)
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    uv = vec2(p.x, crop_top + (1.0 - p.y) * crop_height);
}
#else
layout(std430, binding = 5) readonly buffer Pixels { uint pixels[]; };
in vec2 uv;
out vec4 color;

vec3 texel(uint base, ivec2 at) {
    at = clamp(at, ivec2(0), ivec2(int(width), int(height)) - 1);
    return unpackUnorm4x8(pixels[base + uint(at.y) * width + uint(at.x)]).rgb;
}

vec3 sample_at(uint base, vec2 at) {
    vec2 size = vec2(float(width), float(height));
    vec2 scale = max(floor(vec2(float(out_width), float(out_height) / crop_height) / size), vec2(1.0));
    vec2 t = at * size, d = fract(t) - 0.5, region = 0.5 - 0.5 / scale;
    vec2 p = floor(t) + (d - clamp(d, -region, region)) * scale, origin = floor(p), f = p - origin;
    ivec2 o = ivec2(origin);
    return mix(mix(texel(base, o), texel(base, o + ivec2(1, 0)), f.x), mix(texel(base, o + ivec2(0, 1)), texel(base, o + ivec2(1, 1)), f.x), f.y);
}

void main() {
    vec3 c = sample_at(current, uv);
    if (blend != 0u) c = (c + sample_at(previous, uv)) * 0.5;
    // Menus and subtitles are drawn in the bars: they move onto the edge of the view, with a dark rim to stay readable.
    if (text != 0u) {
        float bar = crop_top, bottom = crop_top + crop_height;
        float shift = uv.y > bottom - bar ? bar : uv.y < crop_top + bar ? -bar : 0.0;
        if (shift != 0.0) {
            vec2 at = vec2(uv.x, uv.y + shift), reach = 1.25 / vec2(float(width), float(height));
            vec3 over = sample_at(current, at);
            if (blend != 0u) over = (over + sample_at(previous, at)) * 0.5;
            float rim = 0.0;
            for (int i = 0; i < 8; ++i) {
                vec2 step_to = vec2(ivec2(i % 3, i / 3) - 1);
                if (i == 4) step_to = vec2(1.0, 1.0);
                vec2 near = at + step_to * reach;
                // The edge of the view itself is no text.
                if (shift > 0.0 ? near.y < bottom + 0.006 : near.y > crop_top - 0.006) continue;
                vec3 n = texel(current, ivec2(near * vec2(float(width), float(height))));
                rim = max(rim, max(max(n.r, n.g), n.b));
            }
            float lit = smoothstep(0.08, 0.4, max(max(over.r, over.g), over.b));
            if (shift > 0.0 ? at.y < bottom + 0.006 : at.y > crop_top - 0.006) lit = 0.0;
            c = mix(c * (1.0 - 0.85 * smoothstep(0.1, 0.4, rim)), over, lit);
        }
    }
    color = vec4(c, 1.0);
}
#endif
