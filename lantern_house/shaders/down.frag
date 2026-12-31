// Dual-filter downsample: halves the image and softens it.
in vec2 uv;

uniform sampler2D source;

out vec4 frag_color;

void main() {
    vec2 px = 1.0 / vec2(textureSize(source, 0));
    vec4 sum = texture(source, uv) * 4.0;
    sum += texture(source, uv + vec2(-px.x, -px.y));
    sum += texture(source, uv + vec2(px.x, -px.y));
    sum += texture(source, uv + vec2(-px.x, px.y));
    sum += texture(source, uv + vec2(px.x, px.y));
    frag_color = sum / 8.0;
}
