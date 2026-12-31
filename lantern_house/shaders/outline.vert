// Pushes a copy of a model outwards by a fixed number of pixels. With the front
// faces culled and the model drawn on top, what is left is its outline.
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec2 screen_size;
uniform float outline_width;

in vec4 p3d_Vertex;
in vec3 p3d_Normal;

void main() {
    vec4 clip = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    vec2 away = (p3d_ModelViewProjectionMatrix * vec4(p3d_Normal, 0.0)).xy * screen_size;
    away /= max(length(away), 1e-6);
    clip.xy += away * outline_width * 2.0 / screen_size * clip.w;
    gl_Position = clip;
}
