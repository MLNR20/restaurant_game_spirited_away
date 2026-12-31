// A soft round puff; used for steam and fireflies.
in vec2 uv;

uniform vec4 p3d_ColorScale;

out vec4 frag_color;

void main() {
    float d = length(uv - 0.5) * 2.0;
    float soft = smoothstep(1.0, 0.0, d);
    frag_color = vec4(p3d_ColorScale.rgb, p3d_ColorScale.a * soft * soft);
}
