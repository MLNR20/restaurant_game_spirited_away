// Smooths the occlusion noise without bleeding across edges.
in vec2 uv;

uniform sampler2D ao_tex;
uniform sampler2D depth_tex;
uniform vec4 lens;

out vec4 frag_color;

float linear_depth(vec2 at) {
    float d = texture(depth_tex, at).r;
    return 2.0 * lens.x * lens.y / (lens.y + lens.x - (2.0 * d - 1.0) * (lens.y - lens.x));
}

void main() {
    vec2 px = 1.0 / vec2(textureSize(ao_tex, 0));
    float centre = linear_depth(uv);
    float total = 0.0, weight = 0.0;
    for (int x = -2; x < 2; ++x) {
        for (int y = -2; y < 2; ++y) {
            vec2 at = uv + (vec2(x, y) + 0.5) * px;
            float w = 1.0 / (1.0 + abs(linear_depth(at) - centre) * 30.0);
            total += texture(ao_tex, at).r * w;
            weight += w;
        }
    }
    frag_color = vec4(vec3(total / weight), 1.0);
}
