in vec3 v_world;
in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;

uniform float time;
uniform sampler2D reflection_tex;
uniform vec2 screen_size;

out vec4 frag_color;

float wave(vec2 p) {
    float h = sin(p.x * 7.0 + p.y * 3.0 + time * 1.7) * 0.5;
    h += sin(p.x * -4.0 + p.y * 9.0 + time * 2.3) * 0.3;
    h += sin(p.x * 17.0 - p.y * 13.0 + time * 3.1) * 0.12;
    // rings where something has just touched the surface
    float r = length(p - vec2(-2.6, -6.75));
    h += sin(r * 34.0 - time * 5.0) * 0.25 * exp(-r * 2.6);
    return h * 0.008;
}

void main() {
    vec2 p = v_world.xy;
    float e = 0.012;
    vec3 N = normalize(vec3(-(wave(p + vec2(e, 0.0)) - wave(p - vec2(e, 0.0))) / (2.0 * e),
                            -(wave(p + vec2(0.0, e)) - wave(p - vec2(0.0, e))) / (2.0 * e), 1.0));
    vec3 V = normalize(camera_pos - v_world);
    float fresnel = 0.03 + 0.97 * pow(clamp(1.0 - dot(N, V), 0.0, 1.0), 5.0);
    vec3 R = reflect(-V, N);
    vec3 reflection = mix(vec3(0.03, 0.035, 0.03), vec3(0.20, 0.24, 0.34), smoothstep(0.0, 1.0, R.z));

    // Lantern reflections dancing on the ripples
    vec3 sparkle = vec3(0.0);
    int count = int(light_count + 0.5);
    for (int i = 0; i < count; ++i) {
        vec3 to_light = light_pos[i].xyz - v_world;
        float d = length(to_light);
        float radius = light_pos[i].w;
        if (d >= radius) continue;
        float spec = pow(max(dot(R, to_light / d), 0.0), 600.0);
        sparkle += light_color[i].rgb * spec * (1.0 - d / radius) * 0.45;
    }

    vec2 at = gl_FragCoord.xy / screen_size;
    vec3 mirrored = texture(reflection_tex, vec2(at.x, 1.0 - at.y) + N.xy * 0.09).rgb;
    reflection += min(mirrored, vec3(4.0)) * 1.6;

    vec3 deep = vec3(0.004, 0.022, 0.022);
    vec3 color = mix(deep, reflection, clamp(fresnel * 3.0, 0.0, 1.0)) + sparkle;
    float alpha = clamp(0.42 + fresnel * 2.0 + dot(sparkle, vec3(0.3)), 0.0, 1.0);
    frag_color = vec4(color, alpha);
}
