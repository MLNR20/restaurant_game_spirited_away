// Composite: depth of field, occlusion, glow, film tone curve and backdrop.
in vec2 uv;

uniform sampler2D scene_tex;
uniform sampler2D depth_tex;
uniform sampler2D half_tex;
uniform sampler2D quarter_tex;
uniform sampler2D soft_tex;      // heavily blurred scene, used for the drop shadow
uniform sampler2D bloom_tex;
uniform sampler2D ao_tex;
uniform vec4 lens;               // near, far, tan(half fov x), tan(half fov y)
uniform vec4 focus;              // distance, sharp range, blur range, strength
uniform vec4 look;               // exposure, bloom, aspect, unused
uniform vec3 backdrop_inner;     // behind the model: centre and edge colours
uniform vec3 backdrop_outer;

out vec4 frag_color;

float linear_depth(float d) {
    return 2.0 * lens.x * lens.y / (lens.y + lens.x - (2.0 * d - 1.0) * (lens.y - lens.x));
}

vec3 filmic(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 backdrop() {
    vec2 p = (uv - vec2(0.5, 0.58)) * vec2(look.z, 1.0);
    float d = length(p);
    vec3 color = mix(backdrop_inner, backdrop_outer, smoothstep(0.05, 1.15, d));
    // soft shadow under the floating model
    float cover = texture(soft_tex, uv + vec2(-0.004, 0.05)).a;
    return color * (1.0 - 0.42 * smoothstep(0.0, 0.85, cover));
}

void main() {
    float depth = texture(depth_tex, uv).r;
    float blur = 0.0;
    if (depth < 0.99999) {
        float away = abs(linear_depth(depth) - focus.x) - focus.y;
        blur = clamp(away / focus.z, 0.0, 1.0) * focus.w;
    }
    vec4 pixel = texture(scene_tex, uv);
    pixel = mix(pixel, texture(half_tex, uv), smoothstep(0.0, 0.5, blur));
    pixel = mix(pixel, texture(quarter_tex, uv), smoothstep(0.5, 1.0, blur));

    float alpha = clamp(pixel.a, 0.0, 1.0);
    vec3 color = alpha > 0.001 ? pixel.rgb / alpha : vec3(0.0);
    float brightness = max(max(color.r, color.g), color.b);
    color *= mix(texture(ao_tex, uv).r, 1.0, smoothstep(0.7, 1.5, brightness));
    vec3 glow = texture(bloom_tex, uv).rgb * look.y;

    vec3 model = pow(filmic((color + glow) * look.x), vec3(1.0 / 2.2));
    vec3 result = mix(backdrop(), model, alpha);
    result += (1.0 - alpha) * pow(filmic(glow * look.x * 0.45), vec3(1.0 / 2.2)) * 0.6;

    // warm grade, gentle contrast, vignette
    float grey = dot(result, vec3(0.299, 0.587, 0.114));
    result = mix(vec3(grey), result, 0.97);
    result = (result - 0.5) * 1.05 + 0.5;
    result *= mix(vec3(0.97, 0.99, 1.04), vec3(1.02, 1.0, 0.965), smoothstep(0.1, 0.8, grey));
    float edge = length((uv - 0.5) * vec2(1.05, 1.0));
    result *= 1.0 - 0.26 * smoothstep(0.42, 0.82, edge);

    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    frag_color = vec4(clamp(result + (dither - 0.5) / 255.0, 0.0, 1.0), 1.0);
}
