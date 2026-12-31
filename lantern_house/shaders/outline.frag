uniform vec4 p3d_ColorScale;

out vec4 frag_color;

void main() {
    frag_color = vec4(p3d_ColorScale.rgb, 1.0);
}
