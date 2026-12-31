// Shared lighting: one soft key light, many warm point lights, soft shadows.
uniform vec3 camera_pos;
uniform vec3 sun_dir;
uniform vec3 sun_color;
uniform vec3 sun_origin;
uniform vec3 sun_right;
uniform vec3 sun_up;
uniform vec3 sun_forward;
uniform vec3 sun_extent;            // film width, film height, depth range
uniform sampler2DShadow sun_shadow;
uniform vec3 sky_ambient;
uniform vec3 ground_ambient;
uniform vec4 light_pos[MAX_LIGHTS];     // xyz, radius
uniform vec4 light_color[MAX_LIGHTS];   // rgb, shadow atlas slot or -1
uniform float light_count;
uniform sampler2D shadow_atlas;

const float PI = 3.14159265;
const vec2 POISSON[16] = vec2[](
    vec2(-0.942, -0.399), vec2(0.946, -0.769), vec2(-0.094, -0.929), vec2(0.345, 0.294),
    vec2(-0.916, 0.458), vec2(-0.815, -0.879), vec2(-0.383, 0.277), vec2(0.975, 0.756),
    vec2(0.443, -0.975), vec2(0.537, -0.474), vec2(-0.265, -0.419), vec2(0.792, 0.191),
    vec2(-0.242, 0.997), vec2(-0.814, 0.914), vec2(0.200, 0.786), vec2(0.144, -0.141));

float noise_at(vec2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

mat2 spin(float angle) {
    return mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
}

float sun_visibility(vec3 p, mat2 turn) {
    vec3 q = p - sun_origin;
    vec2 uv = vec2(dot(q, sun_right) / sun_extent.x, dot(q, sun_up) / sun_extent.y) + 0.5;
    if (uv.x <= 0.0 || uv.y <= 0.0 || uv.x >= 1.0 || uv.y >= 1.0) return 1.0;
    float reference = (dot(q, sun_forward) - 1.0) / sun_extent.z - 0.0012;
    float lit = 0.0;
    for (int i = 0; i < 16; ++i)
        lit += texture(sun_shadow, vec3(uv + turn * POISSON[i] * 0.0028, reference));
    return lit / 16.0;
}

// The atlas holds six faces (distance / radius) for every shadowed lamp.
float atlas_distance(int slot, vec3 v) {
    vec3 a = abs(v);
    int face;
    vec3 f, u;
    if (a.x >= a.y && a.x >= a.z) {
        face = v.x > 0.0 ? 0 : 1; f = vec3(sign(v.x), 0.0, 0.0); u = vec3(0.0, 0.0, 1.0);
    } else if (a.y >= a.z) {
        face = v.y > 0.0 ? 2 : 3; f = vec3(0.0, sign(v.y), 0.0); u = vec3(0.0, 0.0, 1.0);
    } else {
        face = v.z > 0.0 ? 4 : 5; f = vec3(0.0, 0.0, sign(v.z)); u = vec3(0.0, 1.0, 0.0);
    }
    vec3 r = cross(f, u);
    vec2 uv = vec2(dot(v, r), dot(v, u)) / dot(v, f) * 0.5 + 0.5;
    uv = clamp(uv, vec2(0.5 / TILE_SIZE), vec2(1.0 - 0.5 / TILE_SIZE));
    int index = slot * 6 + face;
    vec2 cell = vec2(float(index % ATLAS_COLS), float(index / ATLAS_COLS));
    return texture(shadow_atlas, (cell + uv) / vec2(ATLAS_COLS, ATLAS_ROWS)).r;
}

float point_visibility(int slot, vec3 p, vec3 light, float radius, mat2 turn) {
    vec3 v = p - light;
    float d = length(v);
    vec3 n = v / d;
    vec3 t = normalize(cross(n, abs(n.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0)));
    vec3 b = cross(n, t);
    float reference = (d - 0.045) / radius;
    float spread = 0.022 + 0.014 * d;
    float lit = 0.0;
    for (int i = 0; i < 12; ++i) {
        vec2 o = turn * POISSON[i] * spread;
        lit += step(reference, atlas_distance(slot, v + t * o.x + b * o.y));
    }
    return lit / 12.0;
}

vec3 brdf(vec3 albedo, vec3 N, vec3 V, vec3 L, float rough, float metal) {
    float NdL = max(dot(N, L), 0.0);
    if (NdL <= 0.0) return vec3(0.0);
    vec3 H = normalize(V + L + vec3(0.0, 0.0, 1e-5));
    float NdV = max(dot(N, V), 1e-4);
    float NdH = max(dot(N, H), 0.0);
    float VdH = max(dot(V, H), 0.0);
    float a2 = rough * rough * rough * rough;
    float denom = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = (NdL / (NdL * (1.0 - k) + k)) * (NdV / (NdV * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - VdH, 0.0, 1.0), 5.0);
    vec3 specular = min(D * G * F / (4.0 * NdL * NdV + 1e-4), vec3(12.0));
    vec3 diffuse = (1.0 - F) * (1.0 - metal) * albedo;
    return (diffuse + specular * PI) * NdL;
}
