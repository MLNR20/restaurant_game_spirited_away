"""Procedural textures.

Every surface is painted in code with NumPy and Pillow, so the project needs no
downloaded art. Each generator returns two uint8 arrays of the same size:

    albedo  (h, w, 3)  colour
    normal  (h, w, 4)  tangent-space normal in RGB, roughness in A

Row 0 is the bottom of the texture (v = 0), the order Panda3D expects.
"""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TAU = np.pi * 2.0


# --------------------------------------------------------------------- noise --
def noise(size, cells_x, cells_y, seed):
    """Seamlessly tiling value noise in 0..1."""
    lattice = np.random.default_rng(seed).random((cells_y, cells_x))

    def axis(cells):
        t = np.arange(size) * cells / size
        i0 = np.floor(t).astype(int)
        f = t - i0
        return i0 % cells, (i0 + 1) % cells, f * f * (3 - 2 * f)

    x0, x1, fx = axis(cells_x)
    y0, y1, fy = axis(cells_y)
    low = lattice[np.ix_(y0, x0)] * (1 - fx) + lattice[np.ix_(y0, x1)] * fx
    high = lattice[np.ix_(y1, x0)] * (1 - fx) + lattice[np.ix_(y1, x1)] * fx
    return low * (1 - fy[:, None]) + high * fy[:, None]


def fbm(size, cells_x, cells_y, octaves, seed, gain=0.55):
    total = np.zeros((size, size))
    amplitude, norm = 1.0, 0.0
    for octave in range(octaves):
        total += amplitude * noise(size, min(cells_x << octave, size),
                                   min(cells_y << octave, size), seed + octave * 101)
        norm += amplitude
        amplitude *= gain
    return total / norm


def grid(size):
    v, u = np.mgrid[0:size, 0:size] / size
    return u, v


def ramp(t, stops):
    """Map values in 0..1 through (position, (r, g, b)) colour stops."""
    t = np.clip(t, 0.0, 1.0)
    positions = [p for p, _ in stops]
    return np.stack([np.interp(t, positions, [c[i] for _, c in stops]) for i in range(3)], axis=-1)


# ------------------------------------------------------------------- packing --
def to_bytes(array):
    return np.clip(array + 0.5, 0, 255).astype(np.uint8)


def normal_map(height, strength, roughness):
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    length = np.sqrt(dx * dx + dy * dy + 1.0)
    rough = np.broadcast_to(np.clip(roughness, 0.04, 1.0), height.shape)
    packed = np.stack([-dx / length * 0.5 + 0.5, -dy / length * 0.5 + 0.5,
                       1.0 / length * 0.5 + 0.5, rough], axis=-1)
    return to_bytes(packed * 255.0)


def flat_normal(size, roughness):
    out = np.zeros((size, size, 4), np.uint8)
    out[:] = (128, 128, 255, int(np.clip(roughness, 0.04, 1.0) * 255))
    return out


# ---------------------------------------------------------------------- wood --
def planks(size=1024):
    u, v = grid(size)
    rows = 9
    rng = np.random.default_rng(3)
    row = np.floor(v * rows).astype(int) % rows
    in_row = (v * rows) % 1.0
    along = (u + rng.random(rows)[row]) % 1.0
    board = row * 2 + np.floor(along * 2).astype(int)
    in_board = (along * 2) % 1.0
    tone = rng.random(rows * 2)[board]
    shift = rng.random(rows * 2)[board]

    warp = fbm(size, 3, 9, 4, 11)
    streak = fbm(size, 6, 256, 3, 23)
    rings = np.sin((v * rows * 2.3 + warp * 4.5 + shift * 7.0) * TAU) * 0.5 + 0.5
    grain = np.clip(rings ** 4 * 0.55 + (streak - 0.5) * 1.3 + 0.3, 0, 1)

    colour = ramp(grain, [(0.0, (168, 128, 92)), (0.45, (142, 103, 72)), (1.0, (92, 63, 43))])
    colour *= (0.80 + 0.38 * tone)[..., None]

    edge = np.minimum(np.minimum(in_row, 1 - in_row) * size / rows,
                      np.minimum(in_board, 1 - in_board) * size / 2)
    gap = np.clip(1.0 - edge / 2.6, 0, 1)
    colour *= (1.0 - 0.68 * gap)[..., None]

    height = 1.0 - gap + (streak - 0.5) * 0.18 - rings ** 4 * 0.04
    rough = 0.30 + 0.20 * streak + 0.35 * gap + 0.10 * (tone - 0.5)
    return to_bytes(colour), normal_map(height, 3.2, rough)


def _solid_wood(size, stops, seed, base_rough):
    u, v = grid(size)
    warp = fbm(size, 2, 6, 5, seed)
    streak = fbm(size, 4, 200, 4, seed + 7)
    pores = noise(size, 96, 512, seed + 13)
    rings = np.sin((v * 11 + warp * 5.5) * TAU) * 0.5 + 0.5
    grain = np.clip(rings ** 3 * 0.5 + (streak - 0.5) * 1.5 + 0.32, 0, 1)
    colour = ramp(grain, stops) * (0.9 + 0.2 * fbm(size, 3, 3, 4, seed + 19))[..., None]
    colour *= (1.0 - 0.18 * (pores > 0.72))[..., None]
    height = (streak - 0.5) * 0.5 - (pores > 0.72) * 0.25
    rough = base_rough + 0.18 * streak
    return to_bytes(colour), normal_map(height, 2.0, rough)


def walnut(size=512):
    return _solid_wood(size, [(0.0, (112, 70, 45)), (0.5, (82, 50, 32)), (1.0, (45, 27, 18))], 31, 0.30)


def hinoki(size=512):
    return _solid_wood(size, [(0.0, (222, 184, 132)), (0.55, (200, 158, 106)), (1.0, (162, 118, 74))], 47, 0.28)


def lacquer(size=512):
    streak = fbm(size, 3, 96, 4, 61)
    blotch = fbm(size, 4, 4, 4, 67)
    colour = ramp(streak * 0.65 + blotch * 0.35,
                  [(0.0, (128, 30, 18)), (0.55, (172, 46, 27)), (1.0, (196, 66, 36))])
    return to_bytes(colour), normal_map(streak, 0.7, 0.20 + 0.14 * blotch)


# -------------------------------------------------------------------- floors --
def tatami(size=1024):
    u, v = grid(size)
    strands = 150
    rng = np.random.default_rng(5)
    s = v * strands
    index = np.floor(s).astype(int) % strands
    round_reed = np.sin(np.pi * (s % 1.0))
    tone = rng.random(strands)[index]
    fibre = fbm(size, 40, 320, 3, 71)
    thread = np.abs((u * 14 + (index % 2) * 0.04) % 1.0 - 0.5) < 0.035
    colour = ramp(fibre * 0.65 + tone * 0.35,
                  [(0.0, (140, 122, 74)), (0.5, (174, 155, 100)), (1.0, (204, 186, 130))])
    colour *= (0.74 + 0.26 * round_reed)[..., None]
    colour *= (1.0 - 0.22 * thread)[..., None]
    colour *= (0.92 + 0.16 * fbm(size, 3, 3, 4, 73))[..., None]
    height = round_reed * 0.6 - thread * 0.5 + fibre * 0.25
    return to_bytes(colour), normal_map(height, 2.4, 0.62 + 0.2 * fibre)


def slate(size=512):
    u, v = grid(size)
    n = 3
    tx, ty = np.floor(u * n).astype(int) % n, np.floor(v * n).astype(int) % n
    fx, fy = (u * n) % 1.0, (v * n) % 1.0
    tone = np.random.default_rng(9).random((n, n))[ty, tx]
    cloud = fbm(size, 5, 5, 6, 83)
    speck = noise(size, 320, 320, 89)
    colour = ramp(cloud * 0.8 + speck * 0.2,
                  [(0.0, (48, 49, 52)), (0.5, (86, 82, 79)), (1.0, (128, 118, 106))])
    colour *= (0.78 + 0.44 * tone)[..., None]
    edge = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)) * size / n
    edge = edge + (fbm(size, 48, 48, 3, 97) - 0.5) * 7.0
    grout = np.clip((5.5 - edge) / 3.0, 0, 1)
    colour = colour * (1 - grout[..., None]) + np.array([34.0, 30, 27]) * grout[..., None]
    height = (1.0 - grout) + (cloud - 0.5) * 1.3 + (speck - 0.5) * 0.1
    rough = 0.36 + 0.30 * cloud + 0.35 * grout
    return to_bytes(colour), normal_map(height, 3.0, rough)


def plaster(size=512):
    broad = fbm(size, 3, 3, 6, 101)
    fine = fbm(size, 90, 90, 3, 103)
    colour = ramp(broad, [(0.0, (188, 164, 130)), (0.55, (212, 190, 156)), (1.0, (226, 208, 176))])
    colour *= (0.95 + 0.10 * fine)[..., None]
    height = fine * 0.6 + fbm(size, 10, 10, 4, 107) * 1.6
    return to_bytes(colour), normal_map(height, 1.6, 0.90)


def granite(size=512):
    cloud = fbm(size, 6, 6, 5, 111)
    speck = noise(size, 220, 220, 113)
    colour = ramp(cloud * 0.6 + speck * 0.4,
                  [(0.0, (62, 60, 58)), (0.5, (122, 116, 108)), (1.0, (182, 174, 160))])
    height = fbm(size, 16, 16, 5, 117) * 2.2 + speck * 0.35
    return to_bytes(colour), normal_map(height, 3.0, 0.72)


def rooftile(size=512):
    u, v = grid(size)
    wave = np.cos(u * 8 * TAU) * 0.5 + 0.5
    step = (v * 3) % 1.0
    cloud = fbm(size, 6, 6, 5, 121)
    colour = ramp(cloud, [(0.0, (40, 43, 50)), (1.0, (82, 86, 94))])
    colour *= (0.75 + 0.35 * wave * (0.5 + 0.5 * step))[..., None]
    height = wave * 1.2 + step * 0.8 + cloud * 0.3
    return to_bytes(colour), normal_map(height, 7.0, 0.34 + 0.2 * cloud)


# -------------------------------------------------------------------- garden --
def moss(size=512):
    broad = fbm(size, 6, 6, 5, 131)
    clump = fbm(size, 40, 40, 4, 137)
    dots = noise(size, 320, 320, 139)
    colour = ramp(broad * 0.45 + clump * 0.55,
                  [(0.18, (20, 32, 10)), (0.45, (48, 70, 20)), (0.62, (84, 108, 32)), (0.82, (138, 148, 54))])
    colour *= (0.6 + 0.8 * dots)[..., None]
    height = clump * 2.6 + dots * 0.9
    return to_bytes(colour), normal_map(height, 3.4, 0.95)


def gravel(size=512):
    u, v = grid(size)
    cells = 30
    rng = np.random.default_rng(15)
    jitter = rng.random((cells, cells, 2)) * 0.8 + 0.1
    tones = rng.random(cells * cells)
    px, py = u * cells, v * cells
    cx, cy = np.floor(px).astype(int), np.floor(py).astype(int)
    best = np.full((size, size), 9.0)
    second = np.full((size, size), 9.0)
    nearest = np.zeros((size, size), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            gx, gy = cx + dx, cy + dy
            wx, wy = gx % cells, gy % cells
            d = np.hypot(px - (gx + jitter[wy, wx, 0]), py - (gy + jitter[wy, wx, 1]))
            closer = d < best
            second = np.where(closer, best, np.minimum(second, d))
            nearest = np.where(closer, wy * cells + wx, nearest)
            best = np.minimum(best, d)
    dome = np.sqrt(np.clip((second - best) * 1.7, 0, 1))
    tone = tones[nearest]
    colour = ramp(tone, [(0.0, (80, 72, 64)), (0.55, (142, 130, 112)), (1.0, (204, 192, 170))])
    colour *= (0.30 + 0.70 * dome)[..., None] * (0.9 + 0.2 * noise(size, 300, 300, 141))[..., None]
    return to_bytes(colour), normal_map(dome, 7.0, 0.70)


def soil(size=512):
    clump = fbm(size, 24, 24, 5, 143)
    colour = ramp(clump, [(0.2, (26, 18, 12)), (0.8, (82, 60, 40))])
    return to_bytes(colour), normal_map(clump, 9.0, 0.95)


def leaf(size=256):
    u, v = grid(size)
    mottling = fbm(size, 6, 6, 4, 147)
    colour = ramp(mottling, [(0.2, (190, 190, 190)), (0.8, (255, 255, 255))])
    vein = np.clip(1.0 - np.abs(u - 0.5) * 30, 0, 1)
    colour *= (1.0 - 0.12 * vein)[..., None]
    return to_bytes(colour), normal_map(mottling + vein * 0.5, 2.0, 0.55)


def bamboo(size=512):
    stripes = fbm(size, 48, 2, 3, 149)
    blotch = fbm(size, 4, 4, 5, 151)
    colour = ramp(stripes * 0.6 + blotch * 0.4,
                  [(0.2, (112, 122, 52)), (0.55, (158, 158, 76)), (0.85, (196, 182, 104))])
    return to_bytes(colour), normal_map(stripes, 1.4, 0.32)


# ----------------------------------------------------------------- household --
def fabric(size=512):
    u, v = grid(size)
    threads = 56
    over = (np.floor(u * threads) + np.floor(v * threads)) % 2
    round_u = np.sin(np.pi * ((u * threads) % 1.0))
    round_v = np.sin(np.pi * ((v * threads) % 1.0))
    weave = np.where(over > 0, round_u, round_v)
    slub = fbm(size, 8, 160, 3, 157) * 0.5 + fbm(size, 160, 8, 3, 163) * 0.5
    grey = 208 + 34 * weave + 56 * (slub - 0.5)
    colour = np.repeat(grey[..., None], 3, axis=2)
    return to_bytes(colour), normal_map(weave + slub * 0.6, 1.5, 0.90)


def ceramic(size=256):
    cloud = fbm(size, 4, 4, 5, 167)
    speck = noise(size, 128, 128, 169)
    grey = 236 + 26 * (cloud - 0.5) - 40 * (speck > 0.86)
    colour = np.repeat(grey[..., None], 3, axis=2)
    return to_bytes(colour), normal_map(cloud, 1.0, 0.14 + 0.08 * cloud)


def metal(size=512):
    brushed = fbm(size, 4, 256, 4, 173)
    tarnish = fbm(size, 5, 5, 5, 179)
    grey = 206 + 70 * (brushed - 0.5) + 40 * (tarnish - 0.5)
    colour = np.repeat(grey[..., None], 3, axis=2)
    return to_bytes(colour), normal_map(brushed, 0.8, 0.26 + 0.2 * tarnish)


def washi(size=512):
    cloud = fbm(size, 8, 8, 5, 181)
    fibres = fbm(size, 12, 200, 3, 191) * 0.5 + fbm(size, 200, 12, 3, 193) * 0.5
    colour = ramp(cloud * 0.5 + fibres * 0.5,
                  [(0.25, (224, 205, 170)), (0.5, (246, 231, 198)), (0.75, (255, 246, 224))])
    return to_bytes(colour), normal_map(fibres, 1.2, 0.85)


def lantern_red(size=512):
    u, v = grid(size)
    fibres = fbm(size, 12, 160, 3, 197) * 0.5 + fbm(size, 160, 12, 3, 199) * 0.5
    colour = ramp(fibres, [(0.25, (168, 38, 22)), (0.5, (214, 66, 34)), (0.75, (238, 106, 52))])
    rib = np.abs((v * 9) % 1.0 - 0.5) < 0.045
    colour *= (1.0 - 0.35 * rib)[..., None]
    return to_bytes(colour), normal_map(fibres - rib * 0.6, 1.5, 0.75)


# ----------------------------------------------------------------------- art --
def _art(image, roughness=0.72, grain_seed=211):
    """Turn a Pillow image (top row first) into a textured surface."""
    colour = np.asarray(image.convert("RGB"), float)[::-1]
    size = colour.shape[0]
    fibres = fbm(size, 16, 220, 3, grain_seed) * 0.5 + fbm(size, 220, 16, 3, grain_seed + 2) * 0.5
    colour = colour * (0.90 + 0.20 * fibres)[..., None]
    return to_bytes(colour), normal_map(fibres, 0.8, roughness)


def _vertical_gradient(size, top, bottom):
    t = np.linspace(0, 1, size)[:, None, None]
    pixels = np.array(top, float) * (1 - t) + np.array(bottom, float) * t
    return Image.fromarray(to_bytes(np.repeat(pixels, size, axis=1))).convert("RGBA")


def _bamboo_stalk(draw, rng, x, base, top, width, ink, leaves):
    height = base - top
    segments = 5
    lean = rng.uniform(-0.04, 0.04) * height
    for i in range(segments):
        y0 = base - height * i / segments
        y1 = base - height * (i + 1) / segments + 8
        x0 = x + lean * i / segments
        x1 = x + lean * (i + 1) / segments
        draw.line([(x0, y0), (x1, y1)], fill=ink, width=width)
        draw.line([(x1 - width, y1 - 4), (x1 + width, y1 - 4)], fill=ink, width=max(2, width // 3))
        if i >= 1:
            for _ in range(leaves):
                angle = rng.uniform(0.15, 1.1) * rng.choice([-1, 1])
                length = rng.uniform(50, 120)
                sx, sy = x1 + rng.uniform(-30, 30), y1 + rng.uniform(-30, 30)
                ex, ey = sx + np.sin(angle) * length, sy + np.cos(angle) * length * 0.7
                nx, ny = -(ey - sy) / length * 9, (ex - sx) / length * 9
                mx, my = (sx + ex) / 2, (sy + ey) / 2
                draw.polygon([(sx, sy), (mx + nx, my + ny), (ex, ey), (mx - nx, my - ny)], fill=ink)


def shoji_art(size=1024):
    """Window paper lit from outside, with soft bamboo shadows."""
    image = _vertical_gradient(size, (255, 218, 160), (246, 196, 128))
    shadows = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadows)
    rng = np.random.default_rng(21)
    for x, top, width in ((size * 0.16, size * 0.22, 15), (size * 0.27, size * 0.45, 10),
                          (size * 0.84, size * 0.34, 13)):
        _bamboo_stalk(draw, rng, x, size + 20, top, width, (112, 74, 34, 92), 5)
    image.alpha_composite(shadows.filter(ImageFilter.GaussianBlur(6)))
    return _art(image, 0.8)


def moon_art(size=1024):
    """The round window: warm paper, a low moon and a pine bough."""
    image = _vertical_gradient(size, (244, 192, 130), (222, 158, 94))
    halo = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([size * 0.52, size * 0.16, size * 0.80, size * 0.44], fill=(255, 244, 214, 235))
    image.alpha_composite(halo.filter(ImageFilter.GaussianBlur(14)))
    bough = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(bough)
    rng = np.random.default_rng(33)
    ink = (60, 34, 18, 225)
    branch = [(-20, 620), (180, 560), (330, 570), (470, 500), (600, 505), (700, 450)]
    draw.line(branch, fill=ink, width=26, joint="curve")
    draw.line([(330, 570), (400, 660), (520, 690)], fill=ink, width=14, joint="curve")
    for cx, cy, spread in ((200, 510, 110), (470, 440, 120), (690, 420, 90), (530, 680, 80), (90, 640, 90)):
        for _ in range(240):
            x, y = cx + rng.normal(0, spread * 0.45), cy + rng.normal(0, spread * 0.16)
            angle = rng.uniform(-2.6, -0.5)
            draw.line([(x, y), (x + np.cos(angle) * 34, y + np.sin(angle) * 34)], fill=(58, 46, 22, 190), width=4)
    image.alpha_composite(bough.filter(ImageFilter.GaussianBlur(3)))
    return _art(image, 0.8)


def _paper(size, seed):
    cloud = fbm(size, 4, 4, 6, seed)
    colour = ramp(cloud, [(0.2, (214, 196, 160)), (0.8, (238, 224, 192))])
    return Image.fromarray(to_bytes(colour)).convert("RGBA")


def scroll(size=1024):
    """Hanging scroll: ink mountains in mist."""
    image = _paper(size, 223)
    rng = np.random.default_rng(41)
    for base, peak, ink, blur in ((0.55, 0.30, (112, 108, 104, 140), 5), (0.68, 0.46, (74, 70, 68, 180), 3),
                                  (0.84, 0.64, (38, 34, 34, 225), 2)):
        layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        points = [(0, size * base)]
        for i in range(1, 24):
            x = size * i / 24
            swell = np.exp(-((i / 24 - rng.uniform(0.3, 0.7)) ** 2) * 14)
            points.append((x, size * (base - (base - peak) * swell) + rng.uniform(-14, 14)))
        points += [(size, size * base), (size, size * (base + 0.12)), (0, size * (base + 0.12))]
        ImageDraw.Draw(layer).polygon(points, fill=ink)
        alpha = np.asarray(layer.getchannel("A"), float)
        fade = np.clip((size * (base + 0.12) - np.arange(size)) / (size * 0.14), 0, 1)[:, None]
        layer.putalpha(Image.fromarray(to_bytes(alpha * fade)))
        image.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))
    draw = ImageDraw.Draw(image)
    draw.ellipse([size * 0.66, size * 0.12, size * 0.80, size * 0.26], fill=(178, 52, 34, 255))
    draw.rectangle([size * 0.12, size * 0.82, size * 0.19, size * 0.89], fill=(160, 40, 28, 255))
    draw.rectangle([size * 0.14, size * 0.84, size * 0.17, size * 0.87], outline=(236, 214, 180, 255), width=5)
    return _art(image)


def print_sun(size=1024):
    """Framed print: a red sun over patterned waves."""
    image = _paper(size, 227)
    draw = ImageDraw.Draw(image)
    draw.ellipse([size * 0.27, size * 0.12, size * 0.73, size * 0.58], fill=(186, 56, 36, 255))
    radius = size // 9
    for row in range(8):
        cy = int(size * 0.56) + row * radius // 2
        for col in range(-1, 11):
            cx = col * radius * 2 // 2 + (radius // 2 if row % 2 else 0)
            for k, tone in enumerate(((36, 58, 90), (222, 210, 182), (52, 82, 116), (222, 210, 182), (30, 46, 74))):
                r = radius // 2 + 10 - k * (radius // 10)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tone + (255,))
    return _art(image)


def print_bamboo(size=1024):
    image = _paper(size, 229)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(51)
    _bamboo_stalk(draw, rng, size * 0.36, size * 0.98, size * 0.06, 34, (34, 40, 30, 255), 4)
    _bamboo_stalk(draw, rng, size * 0.62, size * 0.98, size * 0.30, 22, (78, 84, 68, 230), 3)
    draw.rectangle([size * 0.80, size * 0.78, size * 0.88, size * 0.86], fill=(160, 40, 28, 255))
    return _art(image)


def noren(size=1024):
    """Indigo curtain cloth with a plum-blossom crest."""
    base, normal = fabric(512)
    weave = np.asarray(Image.fromarray(base).resize((size, size)), float) / 235.0
    image = Image.new("RGB", (size, size), (34, 52, 86))
    draw = ImageDraw.Draw(image)
    cream = (226, 212, 180)
    cx, cy, ring = size / 2, size / 2, size * 0.24
    draw.ellipse([cx - ring, cy - ring, cx + ring, cy + ring], outline=cream, width=20)
    for i in range(5):
        angle = TAU * i / 5 - TAU / 4
        px, py, r = cx + np.cos(angle) * ring * 0.45, cy + np.sin(angle) * ring * 0.45, ring * 0.29
        draw.ellipse([px - r, py - r, px + r, py + r], fill=cream)
    draw.ellipse([cx - ring * 0.2, cy - ring * 0.2, cx + ring * 0.2, cy + ring * 0.2], fill=(34, 52, 86))
    draw.rectangle([0, size * 0.90, size, size * 0.93], fill=cream)
    colour = np.asarray(image, float)[::-1] * weave
    big = np.asarray(Image.fromarray(normal).resize((size, size)))
    return to_bytes(colour), big


GENERATORS = {
    "planks": planks, "walnut": walnut, "hinoki": hinoki, "lacquer": lacquer,
    "tatami": tatami, "slate": slate, "plaster": plaster, "granite": granite, "rooftile": rooftile,
    "moss": moss, "gravel": gravel, "soil": soil, "leaf": leaf, "bamboo": bamboo,
    "fabric": fabric, "noren": noren, "ceramic": ceramic, "metal": metal,
    "washi": washi, "lantern_red": lantern_red,
    "shoji_art": shoji_art, "moon_art": moon_art, "scroll": scroll,
    "print_sun": print_sun, "print_bamboo": print_bamboo,
}


@lru_cache(maxsize=None)
def generate(name):
    return GENERATORS[name]()
