// Rain over the title picture: three sheets of falling streaks, splashes where it
// lands, and a soft shade under the menu.
in vec2 uv;

const int MAX_SPLASHES = 64;            // as in title.py

uniform float time;
uniform vec2 size;                      // window size in pixels
uniform vec4 splash[MAX_SPLASHES];      // window uv of the spot, size, phase
uniform float splash_count;

out vec4 frag_color;

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// One sheet of rain. p counts 900 to the window height, y upwards.
float sheet(vec2 p, float column, float speed, float drop, float width, float seed) {
    p.x += p.y * 0.16;                  // the wind slants it
    float col = floor(p.x / column);
    float y = p.y + time * speed * (0.85 + 0.3 * hash(vec2(col, seed))) + hash(vec2(seed, col)) * 997.0;
    float gap = drop * 3.2;
    float cell = floor(y / gap);
    float along = fract(y / gap) * gap; // 0 at the head of a streak
    float x = fract(p.x / column) * column - (0.2 + 0.6 * hash(vec2(col + seed, cell))) * column;
    float present = step(hash(vec2(cell, col + seed * 7.0)), 0.7);
    float across = 1.0 - smoothstep(width * 0.4, width, abs(x));
    float tail = smoothstep(0.0, 3.0, along) * max(0.0, 1.0 - along / drop);
    return across * tail * present;
}

// A small flat ripple opening where a drop lands.
float splashes(vec2 p) {
    float light = 0.0;
    for (int i = 0; i < int(splash_count); i++) {
        vec4 s = splash[i];
        float beat = time * (1.3 + 0.5 * fract(s.w * 7.31)) + s.w;
        float age = fract(beat) / 0.45;
        if (age > 1.0) continue;
        vec2 jitter = vec2(hash(vec2(i, floor(beat))), hash(vec2(floor(beat), i))) - 0.5;
        vec2 d = p - s.xy * size * (900.0 / size.y) - jitter * vec2(26.0, 7.0);
        if (abs(d.x) > 24.0 || abs(d.y) > 24.0) continue;
        float r = (2.0 + 9.0 * age) * s.z;
        float ring = 1.0 - smoothstep(0.3, 1.2, abs(length(d * vec2(1.0, 2.8)) - r));
        light = max(light, ring * (1.0 - age) * (1.0 - age));
    }
    return light;
}

void main() {
    vec2 p = uv * size * (900.0 / size.y);
    float back = sheet(p, 13.0, 620.0, 26.0, 0.9, 1.0) * 0.22;
    float middle = sheet(p, 31.0, 1000.0, 54.0, 1.2, 2.0) * 0.34;
    float front = sheet(p, 97.0, 1500.0, 120.0, 2.0, 3.0) * 0.30;
    float wet = splashes(p) * 0.62;
    float rain = 1.0 - (1.0 - back) * (1.0 - middle) * (1.0 - front) * (1.0 - wet);

    float shade = 0.55 * (1.0 - smoothstep(0.08, 0.5, uv.x));
    float alpha = rain + shade * (1.0 - rain);
    frag_color = vec4(vec3(0.72, 0.81, 0.96) * rain / max(alpha, 0.0001), alpha);
}
