// Keeps only what is bright enough to glow.
in vec2 uv;

uniform sampler2D source;

out vec4 frag_color;

void main() {
    vec3 c = texture(source, uv).rgb;
    float brightness = max(max(c.r, c.g), c.b);
    float threshold = 1.05, knee = 0.5;
    float soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float weight = max(soft, brightness - threshold) / max(brightness, 1e-4);
    frag_color = vec4(min(c * weight, vec3(8.0)), 1.0);
}
