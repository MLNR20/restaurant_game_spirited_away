// One puff of a cartoon smoke cloud: a soft-edged ball, lit from above.
in vec2 uv;

uniform vec4 p3d_ColorScale;

out vec4 frag_color;

void main() {
    vec2 p = uv * 2.0 - 1.0;
    float d = length(p);
    float body = smoothstep(1.0, 0.6, d);
    float shade = 0.74 + 0.34 * smoothstep(-0.9, 0.8, p.y - d * 0.3);
    frag_color = vec4(p3d_ColorScale.rgb * shade, p3d_ColorScale.a * body);
}
