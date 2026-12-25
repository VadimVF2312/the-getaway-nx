// OpenGL version of blit.wgsl: draws the display buffer over the viewport. The host prepends
// the #version line and VERTEX for the vertex stage.
layout(std140, binding = 2) uniform Blit {
    uint width, height, current, previous, blend, out_width, out_height, options;
    float crop_top, crop_height, pad0, pad1;
};

#ifdef BARS
// Counts the lit pixels in the bars above and below the 16:9 view.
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
    color = vec4(c, 1.0);
}
#endif
