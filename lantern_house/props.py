"""Furniture, tableware, lanterns and plants. Each function adds one object."""

import numpy as np

from .mesh import rot_x, rot_y, rot_z

# Warm light colours (linear RGB).
WARM = (1.0, 0.63, 0.34)
SOFT = (1.0, 0.75, 0.52)
RED = (1.0, 0.34, 0.16)


def frame(x, y, z, yaw):
    """Local-to-world helper. Local +y is "forward"; yaw turns it about z."""
    turn = rot_z(yaw)
    origin = np.array([x, y, z], float)

    def at(px, py, pz):
        return origin + turn @ np.array([px, py, pz], float)

    return at, turn


def facing(direction):
    """Yaw that turns local +y to face the ground direction (dx, dy)."""
    return np.degrees(np.arctan2(-direction[0], direction[1]))


# ----------------------------------------------------------------- furniture --
def chair(b, x, y, yaw, cushion=(156, 58, 44), z=0.0):
    at, turn = frame(x, y, z, yaw)
    b.box("walnut", at(0, 0, 0.45), (0.47, 0.45, 0.055), bevel=0.014, rot=turn)
    b.box("fabric", at(0, 0.004, 0.50), (0.41, 0.39, 0.06), cushion, bevel=0.029, rot=turn)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.tube("walnut", [at(sx * 0.21, sy * 0.20, 0.0), at(sx * 0.185, sy * 0.175, 0.44)],
                   [0.019, 0.027], segments=8)
        b.tube("walnut", [at(sx * 0.19, -0.19, 0.45), at(sx * 0.19, -0.22, 0.74), at(sx * 0.195, -0.255, 0.97)],
               [0.024, 0.022, 0.02], segments=8)
        b.tube("walnut", [at(sx * 0.198, -0.185, 0.19), at(sx * 0.198, 0.185, 0.19)], 0.012, segments=6)
    rail = [at(px, -0.245 - 0.03 * (1 - (px / 0.22) ** 2), 0.95) for px in np.linspace(-0.22, 0.22, 9)]
    b.tube("walnut", rail, 0.034, segments=10)
    for px in (-0.075, 0.0, 0.075):
        b.box("walnut", at(px, -0.228, 0.72), (0.036, 0.018, 0.44), bevel=0.005, rot=turn)


def stool(b, x, y, cushion=(150, 52, 40)):
    b.lathe("walnut", [(0, 0.66), (0.19, 0.66), (0.205, 0.68), (0.205, 0.71), (0.19, 0.72), (0, 0.72)], (x, y, 0))
    b.sphere("fabric", (x, y, 0.725), (0.18, 0.18, 0.05), cushion, segments=24, rings=8)
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2
        b.tube("walnut", [(x + np.cos(a) * 0.20, y + np.sin(a) * 0.20, 0.0),
                          (x + np.cos(a) * 0.11, y + np.sin(a) * 0.11, 0.66)], [0.018, 0.024], segments=8)
    b.torus("brass", (x, y, 0.22), 0.162, 0.011, (235, 200, 130))


def table(b, x, y, width=1.2, depth=0.86, z=0.0):
    b.box("walnut", (x, y, z + 0.755), (width, depth, 0.055), (255, 238, 225), bevel=0.02)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box("walnut", (x + sx * (width / 2 - 0.085), y + sy * (depth / 2 - 0.085), z + 0.365),
                  (0.07, 0.07, 0.73), bevel=0.012)
        b.box("walnut", (x + sx * (width / 2 - 0.085), y, z + 0.685), (0.032, depth - 0.2, 0.085), bevel=0.006)
        b.box("walnut", (x, y + sx * (depth / 2 - 0.085), z + 0.685), (width - 0.2, 0.032, 0.085), bevel=0.006)


def round_table(b, x, y, radius=0.62):
    b.lathe("walnut", [(0, 0.725), (radius - 0.04, 0.725), (radius, 0.75), (radius, 0.775),
                       (radius - 0.015, 0.785), (0, 0.785)], (x, y, 0), (255, 238, 225), segments=48)
    b.lathe("walnut", [(0, 0), (0.32, 0), (0.33, 0.035), (0.09, 0.09), (0.065, 0.2), (0.08, 0.66),
                       (0.2, 0.725), (0, 0.725)], (x, y, 0), segments=32)


def cushion(b, x, y, z, yaw, colour):
    at, turn = frame(x, y, z, yaw)
    b.box("fabric", at(0, 0, 0.055), (0.56, 0.56, 0.11), colour, bevel=0.052, rot=turn)
    b.sphere("fabric", at(0, 0, 0.108), (0.025, 0.025, 0.012), (60, 40, 34), segments=10, rings=6)


# ----------------------------------------------------------------- tableware --
def bowl(b, x, y, z, colour=(72, 96, 134), filling=None, size=1.0):
    s = size
    b.lathe("ceramic", [(0, 0), (0.035 * s, 0), (0.038 * s, 0.012 * s), (0.068 * s, 0.033 * s),
                        (0.082 * s, 0.066 * s), (0.074 * s, 0.068 * s), (0.06 * s, 0.04 * s),
                        (0.03 * s, 0.022 * s), (0, 0.02 * s)], (x, y, z), colour, segments=24)
    if filling is not None:
        b.sphere("fabric", (x, y, z + 0.046 * s), (0.063 * s, 0.063 * s, 0.03 * s), filling,
                 segments=16, rings=8, lumps=0.12)


def plate(b, x, y, z, radius=0.11, colour=(232, 226, 214)):
    r = radius
    b.lathe("ceramic", [(0, 0), (r * 0.72, 0), (r, 0.018), (r * 0.95, 0.024), (r * 0.7, 0.012), (0, 0.011)],
            (x, y, z), colour, segments=28)


def cup(b, x, y, z, colour=(120, 140, 108), tea=True):
    b.lathe("ceramic", [(0, 0), (0.026, 0), (0.036, 0.074), (0.030, 0.076), (0.025, 0.016), (0, 0.014)],
            (x, y, z), colour, segments=18)
    if tea:
        b.cylinder("ceramic", (x, y, z + 0.052), 0.029, 0.006, (112, 120, 40), segments=18, bevel=0)


def sushi(b, x, y, z, yaw, topping=(236, 116, 66)):
    at, turn = frame(x, y, z, yaw)
    b.sphere("fabric", at(0, 0, 0.022), (0.026, 0.047, 0.022), (246, 240, 224), segments=12, rings=8,
             rot=turn, lumps=0.1)
    b.box("ceramic", at(0, 0, 0.047), (0.052, 0.1, 0.018), topping, bevel=0.009, rot=turn)


def chopsticks(b, x, y, z, yaw):
    at, _ = frame(x, y, z, yaw)
    for off in (-0.011, 0.011):
        b.tube("walnut", [at(-0.11, off, 0.006), at(0.11, off * 0.55, 0.005)], [0.0048, 0.0026],
               (255, 225, 200), segments=6)
    b.box("ceramic", at(0.085, 0, 0.004), (0.022, 0.06, 0.008), (64, 88, 120), bevel=0.003, rot=rot_z(yaw))


def tokkuri(b, x, y, z, colour=(226, 218, 200), size=1.0):
    profile = [(0, 0), (0.048, 0), (0.064, 0.05), (0.06, 0.11), (0.026, 0.165), (0.021, 0.21),
               (0.031, 0.228), (0.018, 0.232), (0, 0.232)]
    b.lathe("ceramic", [(r * size, h * size) for r, h in profile], (x, y, z), colour, segments=18)


def big_bottle(b, x, y, z, colour=(52, 92, 62), label=(228, 214, 182)):
    b.lathe("ceramic", [(0, 0), (0.052, 0), (0.06, 0.015), (0.06, 0.22), (0.022, 0.29), (0.018, 0.36),
                        (0.023, 0.37), (0.022, 0.385), (0, 0.385)], (x, y, z), colour, segments=18)
    b.lathe("fabric", [(0.0615, 0.07), (0.0615, 0.17)], (x, y, z), label, segments=18)


def jar(b, x, y, z, colour=(148, 92, 52), size=1.0):
    s = size
    b.lathe("ceramic", [(0, 0), (0.06 * s, 0), (0.09 * s, 0.05 * s), (0.085 * s, 0.13 * s),
                        (0.052 * s, 0.165 * s), (0, 0.165 * s)], (x, y, z), colour, segments=20)
    b.cylinder("walnut", (x, y, z + 0.162 * s), 0.056 * s, 0.028 * s, segments=20)


def teapot(b, x, y, z, yaw=0.0, colour=(58, 62, 66)):
    at, _ = frame(x, y, z, yaw)
    b.sphere("ceramic", at(0, 0, 0.066), (0.095, 0.095, 0.066), colour, segments=22, rings=12)
    b.cylinder("ceramic", at(0, 0, 0.122), 0.042, 0.014, colour, segments=18)
    b.sphere("ceramic", at(0, 0, 0.146), 0.015, colour, segments=10, rings=8)
    b.tube("ceramic", [at(0.07, 0, 0.055), at(0.13, 0, 0.085), at(0.16, 0, 0.13)], [0.022, 0.015, 0.01],
           colour, segments=10)
    handle = [at(-0.085 - 0.06 * np.sin(t), 0, 0.066 + 0.042 * np.cos(t)) for t in np.linspace(0, np.pi, 9)]
    b.tube("ceramic", handle, 0.011, colour, segments=8)


def place_setting(b, x, y, z, yaw, mat=(96, 40, 36), dish=(72, 96, 134)):
    """One diner's setting. Local +y points away from the diner."""
    at, turn = frame(x, y, z, yaw)
    b.box("fabric", at(0, 0, 0.003), (0.44, 0.30, 0.006), mat, bevel=0.002, rot=turn)
    bx, by, _ = at(-0.11, 0.02, 0)
    bowl(b, bx, by, z + 0.006, dish, filling=(244, 238, 222))
    px, py, _ = at(0.08, 0.03, 0)
    plate(b, px, py, z + 0.006, 0.088)
    for offset, topping in ((-0.031, (236, 116, 66)), (0.031, (176, 42, 46))):
        sx, sy, _ = at(0.08 + offset, 0.03, 0)
        sushi(b, sx, sy, z + 0.018, yaw, topping)
    cx, cy, _ = at(0.175, 0.105, 0)
    cup(b, cx, cy, z + 0.006)
    chx, chy, _ = at(0.0, -0.105, 0)
    chopsticks(b, chx, chy, z + 0.006, yaw)


# -------------------------------------------------------------------- lights --
def candle_lamp(b, x, y, z):
    b.cylinder("walnut_frame", (x, y, z), 0.07, 0.018, segments=18)
    b.cylinder("paper_glow", (x, y, z + 0.018), 0.055, 0.12, (255, 208, 140), segments=18, bevel=0.012)
    b.torus("walnut_frame", (x, y, z + 0.138), 0.052, 0.007, segments=18, sides=6)
    b.light((x, y, z + 0.2), SOFT, 0.42, 1.5, flicker=0.10)


def chochin(b, x, y, z, radius=0.19, height=0.46, colour="red", hang_from=None, intensity=1.3):
    """A ribbed paper lantern centred at (x, y, z)."""
    half = height / 2
    levels = np.linspace(-half, half, 37)
    r = radius * np.sqrt(1 - 0.62 * (levels / half) ** 2) * (1 + 0.022 * np.cos(levels / height * 18 * np.pi))
    material = "red_glow" if colour == "red" else "paper_glow"
    base = np.array((255, 232, 214) if colour == "red" else (255, 214, 150), float)

    def glow(local_z):
        return base * (0.55 + 0.55 * (1 - (np.abs(local_z) / half) ** 1.6))[:, None]

    b.lathe(material, np.stack([r, levels], 1), (x, y, z), glow, segments=28)
    for end, sign in ((half, 1), (-half, -1)):
        b.cylinder("black_lacquer", (x, y, z + end - (0.0 if sign > 0 else 0.045)), radius * 0.62, 0.045,
                   (34, 26, 22), segments=20)
    top = z + half + 0.045
    if hang_from is not None:
        b.tube("black_lacquer", [(x, y, top), (x, y, hang_from)], 0.008, (30, 24, 20), segments=6, caps=False)
    b.cylinder("fabric", (x, y, z - half - 0.17), 0.022, 0.12, (178, 46, 34), top_radius=0.008, segments=10)
    b.light((x, y, z), RED if colour == "red" else WARM, intensity, 3.2, flicker=0.06)


def andon(b, x, y, z=0.0, width=0.34, height=0.66, intensity=1.5, shadow=False, radius=3.6):
    """A square floor lantern with a wooden frame."""
    w = width / 2
    b.box("walnut_frame", (x, y, z + 0.04), (width + 0.06, width + 0.06, 0.08), bevel=0.012)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box("walnut_frame", (x + sx * w, y + sy * w, z + 0.08 + height / 2), (0.036, 0.036, height), bevel=0.006)
    low, high = z + 0.09, z + 0.07 + height
    inset = w - 0.006
    faces = [((-1, -1), (1, -1), (0, -1)), ((1, -1), (1, 1), (1, 0)),
             ((1, 1), (-1, 1), (0, 1)), ((-1, 1), (-1, -1), (-1, 0))]
    for (ax, ay), (bx, by), (nx, ny) in faces:
        p0 = (x + ax * inset, y + ay * inset, low)
        p1 = (x + bx * inset, y + by * inset, low)
        b.quad("paper_glow", [p0, p1, (p1[0], p1[1], high), (p0[0], p0[1], high)], (255, 214, 148))
        for level in (z + 0.09 + height * 0.3, z + 0.09 + height * 0.72):
            length = (width if ny else 0.012, width if nx else 0.012, 0.014)
            b.box("walnut_frame", (x + nx * w, y + ny * w, level), length, bevel=0.003)
    b.box("walnut_frame", (x, y, high + 0.025), (width + 0.1, width + 0.1, 0.05), bevel=0.012)
    b.box("walnut_frame", (x, y, high + 0.07), (width * 0.6, width * 0.6, 0.045), bevel=0.012)
    b.light((x, y, z + 0.08 + height * 0.55), WARM, intensity, radius, shadow=shadow, flicker=0.05)


def pendant(b, x, y, z, radius=0.40, intensity=6.0, reach=7.5, shadow=True, cord_top=4.35):
    """A large round paper pendant lamp."""
    squash = 0.76
    angles = np.linspace(-np.pi / 2, np.pi / 2, 25)
    profile = np.stack([radius * np.cos(angles).clip(0), radius * squash * np.sin(angles)], 1)

    def glow(local_z):
        k = np.abs(local_z) / (radius * squash)
        return np.array((255.0, 196, 126)) * (1.12 - 0.55 * k ** 1.7)[:, None].clip(0, 1.0)

    b.lathe("paper_soft", profile, (x, y, z), glow, segments=40)
    for t in np.linspace(-0.66, 0.66, 5):
        ring = radius * np.sqrt(1 - t * t)
        b.torus("walnut_frame", (x, y, z + t * radius * squash), ring + 0.001, 0.0034, (214, 168, 118),
                segments=36, sides=5)
    top = z + radius * squash
    b.cylinder("walnut_frame", (x, y, top - 0.02), radius * 0.34, 0.07, segments=24)
    b.cylinder("walnut_frame", (x, y, z - radius * squash - 0.035), radius * 0.28, 0.055, segments=24)
    b.tube("black_lacquer", [(x, y, top + 0.04), (x, y, cord_top)], 0.009, (30, 24, 20), segments=6)
    b.light((x, y, z), WARM, intensity, reach, shadow=shadow, flicker=0.02)


def sconce(b, x, y, z, out):
    """Small wall lantern; `out` is the ground direction away from the wall."""
    ox, oy = out
    b.box("brass", (x + ox * 0.02, y + oy * 0.02, z - 0.16), (0.05 + abs(oy) * 0.08, 0.05 + abs(ox) * 0.08, 0.07),
          (200, 160, 96))
    b.tube("brass", [(x, y, z - 0.18), (x + ox * 0.14, y + oy * 0.14, z - 0.17)], 0.014, (200, 160, 96))
    cx, cy = x + ox * 0.16, y + oy * 0.16
    b.cylinder("paper_glow", (cx, cy, z - 0.14), 0.095, 0.30, (255, 206, 136), segments=22, bevel=0.03)
    for level in (z - 0.165, z + 0.155):
        b.cylinder("black_lacquer", (cx, cy, level), 0.072, 0.03, (36, 28, 22), segments=18)
    b.light((cx + ox * 0.06, cy + oy * 0.06, z), WARM, 1.5, 3.2, flicker=0.05)


def string_lights(b, start, end, sag=0.16, spacing=0.27, glow=0.55):
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.linalg.norm(end - start)

    def point(t):
        p = start + (end - start) * t
        return p - (0, 0, sag * 4 * t * (1 - t))

    b.tube("black_lacquer", [point(t) for t in np.linspace(0, 1, 16)], 0.006, (30, 24, 18), segments=5)
    count = max(2, int(length / spacing))
    for i in range(count):
        p = point((i + 0.5) / count)
        b.sphere("flame", p - (0, 0, 0.035), (0.022, 0.022, 0.03), (255, 196, 118), segments=8, rings=6)
    mid = point(0.5)
    b.light((mid[0], mid[1], mid[2] - 0.1), WARM, glow, 2.4, flicker=0.04)


# -------------------------------------------------------------------- plants --
def bush(b, x, y, z, radius=0.3, colour=(92, 134, 58), count=420):
    b.sphere("moss", (x, y, z + radius * 0.6), (radius * 0.62, radius * 0.62, radius * 0.55), (150, 160, 120),
             segments=16, rings=10, lumps=0.2)
    b.leaves((x, y, z + radius * 0.7), (radius, radius, radius * 0.82), count, radius * 0.17, colour)


def potted_plant(b, x, y, z=0.0, size=1.0, pot=(48, 62, 74), leaf_colour=(84, 140, 66)):
    s = size
    b.lathe("ceramic", [(0, 0), (0.17 * s, 0), (0.27 * s, 0.14 * s), (0.25 * s, 0.34 * s), (0.20 * s, 0.42 * s),
                        (0.23 * s, 0.46 * s), (0.19 * s, 0.47 * s), (0.17 * s, 0.43 * s), (0, 0.42 * s)],
            (x, y, z), pot, segments=30)
    b.cylinder("soil", (x, y, z + 0.40 * s), 0.18 * s, 0.035 * s, segments=24)
    for k in range(5):
        a = k * 2.4
        top = (x + np.cos(a) * 0.13 * s, y + np.sin(a) * 0.13 * s, z + (0.95 + 0.11 * k) * s)
        b.tube("bamboo", [(x, y, z + 0.42 * s), ((x + top[0]) / 2, (y + top[1]) / 2, z + 0.75 * s), top],
               0.012 * s, (150, 170, 110), segments=6)
    b.leaves((x, y, z + 1.08 * s), (0.34 * s, 0.34 * s, 0.42 * s), 190, 0.11 * s, leaf_colour,
             droop=0.5, slender=0.36)


def bonsai(b, x, y, z, size=1.0, leaf_colour=(70, 112, 52)):
    s = size
    b.box("ceramic", (x, y, z + 0.055 * s), (0.46 * s, 0.30 * s, 0.11 * s), (56, 78, 96), bevel=0.025 * s)
    b.box("soil", (x, y, z + 0.112 * s), (0.40 * s, 0.24 * s, 0.02 * s), bevel=0.005)
    trunk = [(x - 0.04 * s, y, z + 0.11 * s), (x + 0.05 * s, y, z + 0.22 * s), (x - 0.03 * s, y + 0.02, z + 0.34 * s),
             (x + 0.04 * s, y, z + 0.45 * s)]
    b.tube("walnut", trunk, [0.04 * s, 0.03 * s, 0.022 * s, 0.012 * s], (190, 160, 140))
    for dx, dy, dz, r in ((0.05, 0.0, 0.50, 0.17), (-0.17, 0.03, 0.36, 0.14), (0.19, -0.02, 0.31, 0.12)):
        pad = (x + dx * s, y + dy * s, z + dz * s)
        b.tube("walnut", [(x, y, z + (dz - 0.09) * s), pad], [0.014 * s, 0.007 * s], (190, 160, 140))
        b.leaves(pad, (r * s, r * s * 0.85, r * s * 0.42), 230, 0.028 * s, leaf_colour)


def bamboo_cluster(b, x, y, z=0.0, stalks=8, height=3.2, spread=0.42):
    rng = b.rng
    for _ in range(stalks):
        px, py = x + rng.uniform(-spread, spread), y + rng.uniform(-spread, spread)
        tall = height * rng.uniform(0.65, 1.1)
        lean = rng.uniform(-0.16, 0.16, 2)
        radius = rng.uniform(0.022, 0.038)
        path = [(px + lean[0] * t * t, py + lean[1] * t * t, z + tall * t) for t in np.linspace(0, 1, 7)]
        b.tube("bamboo", path, np.linspace(radius, radius * 0.6, 7), segments=10)
        for level in np.arange(0.35, tall, 0.42):
            t = level / tall
            b.torus("bamboo", (px + lean[0] * t * t, py + lean[1] * t * t, z + level), radius * (1 - 0.4 * t),
                    0.006, (190, 190, 140), segments=12, sides=5)
        for t in (0.68, 0.82, 0.96):
            centre = (px + lean[0] * t * t + rng.uniform(-0.12, 0.12),
                      py + lean[1] * t * t + rng.uniform(-0.12, 0.12), z + tall * t)
            b.leaves(centre, (0.22, 0.22, 0.16), 46, 0.11, (122, 164, 70), droop=0.8, slender=0.17)


def maple(b, x, y, z=0.0, size=1.0):
    s = size
    trunk = [(x, y, z), (x + 0.07 * s, y + 0.02, z + 0.45 * s), (x - 0.03 * s, y, z + 0.9 * s),
             (x + 0.02 * s, y, z + 1.25 * s)]
    b.tube("walnut", trunk, [0.085 * s, 0.065 * s, 0.045 * s, 0.025 * s], (170, 140, 125))
    pads = [(0.02, 0.0, 1.55, 0.50, (196, 66, 38)), (-0.45, 0.08, 1.18, 0.34, (214, 96, 40)),
            (0.46, -0.06, 1.24, 0.36, (170, 46, 34)), (0.1, 0.3, 1.35, 0.32, (222, 122, 46))]
    for dx, dy, dz, r, colour in pads:
        pad = (x + dx * s, y + dy * s, z + dz * s)
        b.tube("walnut", [(x, y, z + (dz - 0.45) * s), pad], [0.035 * s, 0.01 * s], (170, 140, 125))
        b.leaves(pad, (r * s, r * s * 0.8, r * s * 0.55), int(700 * r), 0.05 * s, colour, slender=0.55)


def rock(b, x, y, z, radii, colour=(196, 188, 176)):
    b.sphere("granite", (x, y, z), radii, colour, segments=18, rings=12, lumps=0.28)


def moss_mound(b, x, y, z, radii):
    b.sphere("moss", (x, y, z), radii, (235, 245, 215), segments=20, rings=12, lumps=0.22)


def flower_sprig(b, x, y, z, blossom=(240, 168, 178)):
    b.lathe("ceramic", [(0, 0), (0.035, 0), (0.05, 0.045), (0.022, 0.1), (0.026, 0.125), (0.016, 0.126),
                        (0, 0.12)], (x, y, z), (206, 196, 178), segments=18)
    rng = b.rng
    for _ in range(3):
        end = np.array([x, y, z]) + (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.22, 0.34))
        b.tube("walnut", [(x, y, z + 0.11), (np.array([x, y, z + 0.2]) + end) / 2, end], 0.004, (150, 120, 100),
               segments=5)
        for _ in range(5):
            b.sphere("fabric", end + rng.normal(0, 0.022, 3), 0.014, blossom, segments=7, rings=5)


def fairy_curtain(b, x, y0, y1, top, shortest=0.3, longest=1.1, spacing=0.17):
    """Strands of tiny bulbs hanging down a wall that runs along y."""
    rng = b.rng
    for y in np.arange(y0, y1, spacing):
        length = rng.uniform(shortest, longest)
        sway = rng.uniform(-0.02, 0.02)
        b.tube("black_lacquer", [(x, y, top), (x, y + sway, top - length)], 0.0035, (60, 46, 30), segments=4,
               caps=False)
        for z in np.arange(top - rng.uniform(0.06, 0.14), top - length - 0.01, -0.135):
            b.sphere("flame", (x - 0.008, y + sway * (top - z) / length, z), 0.014, (255, 202, 128),
                     segments=6, rings=4)


def vine(b, x, y, z, length=0.9, colour=(92, 138, 58)):
    """A trailing plant spilling from a beam."""
    rng = b.rng
    for _ in range(4):
        px, py = x + rng.uniform(-0.14, 0.14), y + rng.uniform(-0.14, 0.14)
        drop = length * rng.uniform(0.4, 1.0)
        path = [(px + 0.05 * np.sin(t * 7 + px), py + 0.05 * np.cos(t * 6 + py), z - drop * t)
                for t in np.linspace(0, 1, 9)]
        b.tube("walnut", path, 0.005, (110, 130, 70), segments=4, caps=False)
        for point in path[1:]:
            b.leaves(point, 0.06, 9, 0.038, colour, droop=0.6, slender=0.6)
    b.leaves((x, y, z), (0.24, 0.24, 0.12), 110, 0.055, colour, droop=0.3, slender=0.55)
