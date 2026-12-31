in vec3 v_world;
in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;

uniform sampler2D albedo_map;
uniform sampler2D normal_map;
uniform vec4 surface_params;    // roughness, metallic, emission, bump
uniform vec4 surface_flags;     // translucency, two sided, mirror
uniform sampler2D reflection_tex;
uniform vec2 screen_size;
uniform float clip_height;      // the mirrored pass skips what lies under the floor

out vec4 frag_color;

mat3 tangent_frame(vec3 N, vec3 p, vec2 uv) {
    vec3 dp1 = dFdx(p), dp2 = dFdy(p);
    vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float scale = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-12));
    return mat3(T * scale, B * scale, N);
}

void main() {
    if (v_world.z < clip_height) discard;
    vec3 albedo = pow(texture(albedo_map, v_uv).rgb * v_color.rgb, vec3(2.2));
    float translucency = surface_flags.x;

    vec3 Ng = normalize(v_normal);
    // Leaves keep their soft "volume" normals; other sheets face the viewer.
    if (!gl_FrontFacing && surface_flags.y > 0.5 && translucency == 0.0) Ng = -Ng;
    vec3 V = normalize(camera_pos - v_world);

    vec4 surface = texture(normal_map, v_uv);
    vec3 bump = surface.xyz * 2.0 - 1.0;
    bump.xy *= surface_params.w;
    vec3 N = translucency > 0.0 ? Ng : normalize(tangent_frame(Ng, v_world, v_uv) * bump);
    float rough = clamp(surface.a * surface_params.x, 0.07, 1.0);
    float metal = surface_params.y;

    mat2 turn = spin(noise_at(gl_FragCoord.xy) * 6.2831853);
    vec3 color = vec3(0.0);

    // Soft key light
    float toward = dot(Ng, sun_dir);
    if (toward > -0.05 || translucency > 0.0) {
        float lit = sun_visibility(v_world + Ng * 0.035, turn);
        color += brdf(albedo, N, V, sun_dir, rough, metal) * sun_color * lit;
        color += albedo * sun_color * lit * translucency * max(-dot(N, sun_dir), 0.0);
    }

    // Lamps
    int count = int(light_count + 0.5);
    for (int i = 0; i < count; ++i) {
        vec3 to_light = light_pos[i].xyz - v_world;
        float d2 = dot(to_light, to_light);
        float radius = light_pos[i].w;
        if (d2 >= radius * radius) continue;
        float d = sqrt(d2);
        vec3 L = to_light / d;
        float facing = dot(Ng, L);
        if (facing < -0.1 && translucency == 0.0) continue;

        float q = d2 / (radius * radius);
        float window = clamp(1.0 - q * q, 0.0, 1.0);
        float falloff = window * window / (1.0 + d2 * 0.75);
        vec3 radiance = light_color[i].rgb * falloff;
        if (max(max(radiance.r, radiance.g), radiance.b) < 0.002) continue;

        int slot = int(floor(light_color[i].w + 0.5));
        float lit = 1.0;
        if (slot >= 0)
            lit = point_visibility(slot, v_world + Ng * 0.025, light_pos[i].xyz, radius, turn);
        color += brdf(albedo, N, V, L, rough, metal) * radiance * lit;
        color += albedo * radiance * lit * translucency * (0.35 + max(-dot(N, L), 0.0));
    }

    // Ambient and a gentle environment reflection
    vec3 ambient = mix(ground_ambient, sky_ambient, N.z * 0.5 + 0.5);
    vec3 F0 = mix(vec3(0.04), albedo, metal);
    float NdV = max(dot(N, V), 0.0);
    vec3 fresnel = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - NdV, 0.0, 1.0), 5.0);
    vec3 R = reflect(-V, N);
    vec3 environment = mix(ground_ambient * 1.4, sky_ambient * 2.2 + vec3(0.16, 0.09, 0.04),
                           smoothstep(-0.25, 0.65, R.z));
    color += albedo * (1.0 - metal) * ambient;
    color += fresnel * environment * (1.0 - rough * 0.8) * (0.55 + metal);

    // Soft mirror image on polished floors
    if (surface_flags.z > 0.0 && Ng.z > 0.9 && abs(v_world.z) < 0.03 && clip_height < -10.0) {
        vec2 at = gl_FragCoord.xy / screen_size;
        at = vec2(at.x, 1.0 - at.y) + (N.xy - Ng.xy) * 0.018;
        float spread = 0.0035 + rough * 0.012;
        vec3 image = vec3(0.0);
        for (int i = 0; i < 16; ++i)
            image += texture(reflection_tex, at + turn * POISSON[i] * spread * vec2(1.0, 1.7)).rgb;
        float strength = 0.125 + 0.875 * pow(clamp(1.0 - NdV, 0.0, 1.0), 4.0);
        color += min(image / 16.0, vec3(4.0)) * strength * surface_flags.z * (1.0 - rough);
    }

    // Glow
    if (surface_params.z > 0.0) color = color * 0.25 + albedo * surface_params.z;

    frag_color = vec4(color, 1.0);
}
