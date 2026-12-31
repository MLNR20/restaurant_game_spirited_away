in vec3 v_world;

uniform vec4 light_origin;   // xyz, radius

out vec4 frag_color;

void main() {
    frag_color = vec4(length(v_world - light_origin.xyz) / light_origin.w, 0.0, 0.0, 1.0);
}
