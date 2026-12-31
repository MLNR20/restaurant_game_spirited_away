// A glowing circle with a faint fill, for the welcome spot and the landing flash.
in vec2 uv;

uniform vec4 p3d_ColorScale;

out vec4 frag_color;

void main() {
    float d = length(uv - 0.5) * 2.0;
    float band = smoothstep(0.66, 0.85, d) * smoothstep(1.0, 0.88, d);
    float inner = smoothstep(0.035, 0.0, abs(d - 0.56)) * 0.55;
    float fill = 0.12 * smoothstep(1.0, 0.0, d);
    frag_color = vec4(p3d_ColorScale.rgb, p3d_ColorScale.a * (band + inner + fill));
}
