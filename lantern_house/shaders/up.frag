// Tent upsample of the smaller level, added to the current one.
in vec2 uv;

uniform sampler2D source;
uniform sampler2D base;

out vec4 frag_color;

void main() {
    vec2 px = 1.0 / vec2(textureSize(source, 0));
    vec3 sum = texture(source, uv + vec2(-px.x, 0.0)).rgb * 2.0;
    sum += texture(source, uv + vec2(px.x, 0.0)).rgb * 2.0;
    sum += texture(source, uv + vec2(0.0, -px.y)).rgb * 2.0;
    sum += texture(source, uv + vec2(0.0, px.y)).rgb * 2.0;
    sum += texture(source, uv).rgb * 4.0;
    sum += texture(source, uv + vec2(-px.x, -px.y)).rgb;
    sum += texture(source, uv + vec2(px.x, -px.y)).rgb;
    sum += texture(source, uv + vec2(-px.x, px.y)).rgb;
    sum += texture(source, uv + vec2(px.x, px.y)).rgb;
    frag_color = vec4(sum / 16.0 + texture(base, uv).rgb, 1.0);
}
