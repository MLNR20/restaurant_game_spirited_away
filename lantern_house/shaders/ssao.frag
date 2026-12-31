// Screen-space ambient occlusion: darkens creases and contact points.
in vec2 uv;

uniform sampler2D depth_tex;
uniform vec4 lens;          // near, far, tan(half fov x), tan(half fov y)

out vec4 frag_color;

const float RADIUS = 0.42;

float linear_depth(vec2 at) {
    float d = texture(depth_tex, at).r;
    return 2.0 * lens.x * lens.y / (lens.y + lens.x - (2.0 * d - 1.0) * (lens.y - lens.x));
}

// View space used here: x right, y up, z away from the camera.
vec3 position(vec2 at) {
    float z = linear_depth(at);
    return vec3((at * 2.0 - 1.0) * lens.zw * z, z);
}

float hash(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    if (texture(depth_tex, uv).r >= 0.99999) { frag_color = vec4(1.0); return; }
    vec2 px = 1.0 / vec2(textureSize(depth_tex, 0));
    vec3 P = position(uv);
    vec3 right = position(uv + vec2(px.x, 0.0)) - P, left = P - position(uv - vec2(px.x, 0.0));
    vec3 up = position(uv + vec2(0.0, px.y)) - P, down = P - position(uv - vec2(0.0, px.y));
    vec3 dx = abs(right.z) < abs(left.z) ? right : left;
    vec3 dy = abs(up.z) < abs(down.z) ? up : down;
    vec3 N = cross(dy, dx);
    N = dot(N, N) > 1e-20 ? normalize(N) : vec3(0.0, 0.0, -1.0);   // edges can collapse

    vec3 T = normalize(cross(N, abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 B = cross(N, T);
    float spin = hash(gl_FragCoord.xy) * 6.2831853;

    float occlusion = 0.0;
    const int SAMPLES = 32;
    for (int i = 0; i < SAMPLES; ++i) {
        float t = (float(i) + 0.5) / float(SAMPLES);
        float angle = float(i) * 2.399963 + spin;
        float z = 1.0 - t * 0.92;
        float side = sqrt(1.0 - z * z);
        float reach = RADIUS * mix(0.12, 1.0, fract(t * 7.0 + hash(gl_FragCoord.yx)));
        vec3 Q = P + (T * cos(angle) * side + B * sin(angle) * side + N * z) * reach;
        vec2 at = Q.xy / (Q.z * lens.zw) * 0.5 + 0.5;
        float scene_z = linear_depth(at);
        float inside = smoothstep(0.0, 1.0, RADIUS / max(abs(P.z - scene_z), 1e-4));
        occlusion += step(scene_z, Q.z - 0.025) * inside;
    }
    float ao = 1.0 - occlusion / float(SAMPLES);
    frag_color = vec4(vec3(pow(clamp(ao, 0.0, 1.0), 1.5)), 1.0);
}
