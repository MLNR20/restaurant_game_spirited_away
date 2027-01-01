"""The spirit guests: small original characters, made with the same kit as the room.

Each one sits on z = 0 (the top of its seat) and looks along +y. The eyes are a
separate piece built around z = 0, so that they can blink.
"""

from dataclasses import dataclass

import numpy as np

from .mesh import Builder, rot_x, rot_y

INK = (30, 22, 20)


@dataclass
class Spirit:
    name: str
    kind: str
    body: Builder
    eyes: Builder
    eye_height: float
    height: float
    accent: tuple          # tints its smoke and sparkles, 0..1
    hover: float = 0.0     # floats this far above the seat
    setback: float = 0.0   # sits this much further back, to make room for a big belly


def _front(x, z, middle, radii):
    """How far forward the surface of an ellipsoid centred at z = `middle` is at (x, z)."""
    rx, ry, rz = radii
    return ry * np.sqrt(max(1.0 - (x / rx) ** 2 - ((z - middle) / rz) ** 2, 0.0))


def _turned(profile, x, z, depth=1.0):
    """The same for a lathed body."""
    radius = np.interp(z, [p[1] for p in profile], [p[0] for p in profile])
    return depth * np.sqrt(max(radius ** 2 - x ** 2, 0.0))


def _eyes(spread, y, size=0.03, colour=INK, tall=1.25):
    b = Builder(seed=5)
    for x in ((-spread, spread) if spread else (0.0,)):
        b.sphere("black_lacquer", (x, y, 0), (size, size * 0.6, size * tall), colour, segments=14, rings=10)
        b.sphere("ceramic", (x - size * 0.3, y + size * 0.58, size * tall * 0.36), size * 0.3, (255, 255, 255),
                 segments=8, rings=6)
    return b


def _cheeks(b, spread, y, z, colour=(246, 128, 128)):
    for side in (-1, 1):
        b.sphere("fabric", (side * spread, y, z), (0.034, 0.013, 0.021), colour, segments=12, rings=6)


def _smile(b, y, z, width=0.028):
    points = [(t * width, y - 0.003 * t * t, z + 0.013 * t * t - 0.006) for t in np.linspace(-1, 1, 7)]
    b.tube("black_lacquer", points, 0.0058, INK, segments=6)


def momo():
    """A peach that learned to sit up."""
    b = Builder(seed=11)
    profile = [(0, 0), (0.14, 0.008), (0.225, 0.072), (0.262, 0.2), (0.236, 0.332), (0.168, 0.43),
               (0.075, 0.49), (0.026, 0.524), (0, 0.534)]
    cream, blush = np.array((255.0, 208, 158)), np.array((244.0, 122, 122))

    def tint(z):
        k = np.clip((z - 0.1) / 0.38, 0, 1)[:, None]
        return cream * (1 - k) + blush * k

    b.lathe("fabric", profile, colour=tint, segments=40)
    b.tube("walnut", [(0, 0, 0.52), (0.006, -0.004, 0.565), (0.022, -0.008, 0.6)], [0.013, 0.011, 0.008], segments=8)
    b.sphere("leaf", (0.082, 0, 0.568), (0.092, 0.046, 0.011), (100, 164, 66), segments=16, rings=6, rot=rot_y(-18))
    b.sphere("leaf", (-0.062, 0.012, 0.548), (0.066, 0.034, 0.009), (128, 176, 70), segments=14, rings=6,
             rot=rot_y(24))
    for side in (-1, 1):
        b.sphere("fabric", (side * 0.248, 0.055, 0.17), (0.052, 0.046, 0.078), (250, 176, 146), segments=14,
                 rings=10, rot=rot_y(-25 * side))
        b.sphere("fabric", (side * 0.1, 0.205, 0.038), (0.062, 0.072, 0.04), (238, 148, 126), segments=14, rings=8)
    _cheeks(b, 0.14, _turned(profile, 0.14, 0.222) - 0.002, 0.222)
    _smile(b, _turned(profile, 0, 0.222) + 0.003, 0.222)
    eyes = _eyes(0.085, _turned(profile, 0.085, 0.278) - 0.002)
    return Spirit("Momo", "peach sprite", b, eyes, 0.278, 0.6, (1.0, 0.55, 0.55))


def yuki():
    """A snow hare: one white mound, two leaves for ears, berry-red eyes."""
    b = Builder(seed=12)
    radii, middle = (0.22, 0.232, 0.208), 0.205
    b.sphere("fabric", (0, 0, middle), radii, (244, 248, 255), segments=36, rings=22)
    for side in (-1, 1):
        b.sphere("leaf", (side * 0.092, -0.012, 0.475), (0.046, 0.017, 0.148), (80, 146, 76), segments=16,
                 rings=12, rot=rot_y(17 * side) @ rot_x(22))
        b.sphere("fabric", (side * 0.095, 0.19, 0.05), (0.055, 0.068, 0.038), (232, 236, 250), segments=12, rings=8)
    b.sphere("fabric", (0, -0.235, 0.17), 0.066, (255, 255, 255), segments=14, rings=10)
    b.torus("fabric", (0, 0, 0.125), 0.21, 0.03, (196, 44, 40), segments=36, sides=8)
    b.tube("fabric", [(0.09, 0.19, 0.125), (0.115, 0.232, 0.07), (0.12, 0.245, 0.025)], [0.028, 0.032, 0.03],
           (196, 44, 40), segments=8)
    _cheeks(b, 0.138, _front(0.138, 0.212, middle, radii) - 0.002, 0.212, (250, 160, 176))
    b.sphere("fabric", (0, _front(0, 0.228, middle, radii) + 0.004, 0.228), (0.018, 0.012, 0.013), (240, 130, 150),
             segments=10, rings=6)
    _smile(b, _front(0, 0.2, middle, radii) + 0.004, 0.198, 0.02)
    eyes = _eyes(0.083, _front(0.083, 0.265, middle, radii) - 0.002, colour=(206, 26, 34), tall=1.0)
    return Spirit("Yuki", "snow hare", b, eyes, 0.265, 0.62, (0.62, 0.8, 1.0))


def akari():
    """An old paper lantern that woke up."""
    b = Builder(seed=13)
    profile = [(0, 0.085), (0.125, 0.09), (0.2, 0.14), (0.243, 0.232), (0.247, 0.33), (0.208, 0.44),
               (0.128, 0.497), (0, 0.5)]
    b.lathe("red_glow", profile, segments=40)
    for z in (0.14, 0.445):
        b.torus("black_lacquer", (0, 0, z), _turned(profile, 0, z) + 0.001, 0.006, (60, 34, 28), segments=40, sides=6)
    b.cylinder("black_lacquer", (0, 0, 0.05), 0.128, 0.05, (44, 32, 28), segments=32)
    b.cylinder("black_lacquer", (0, 0, 0.492), 0.132, 0.052, (44, 32, 28), segments=32)
    b.torus("brass", (0, 0, 0.578), 0.048, 0.01, (236, 192, 112), segments=24, rot=rot_x(90))
    face = _turned(profile, 0, 0.352)
    b.sphere("ceramic", (0, face - 0.012, 0.352), (0.082, 0.032, 0.086), (255, 250, 240), segments=22, rings=14)
    mouth = _turned(profile, 0, 0.218)
    b.sphere("black_lacquer", (0, mouth - 0.008, 0.218), (0.078, 0.022, 0.028), (44, 14, 12), segments=18, rings=8)
    b.sphere("fabric", (0.008, mouth + 0.022, 0.168), (0.044, 0.017, 0.064), (250, 130, 140), segments=16,
             rings=10, rot=rot_x(22))
    for side in (-1, 1):
        b.sphere("black_lacquer", (side * 0.09, 0.075, 0.035), (0.045, 0.06, 0.036), (50, 36, 30), segments=12, rings=8)
    eyes = _eyes(0, face + 0.018, size=0.038)
    return Spirit("Akari", "lantern spirit", b, eyes, 0.352, 0.63, (1.0, 0.45, 0.2))


def ponta():
    """A tanuki with a lucky leaf."""
    b = Builder(seed=14)
    brown, dark, cream = (150, 104, 70), (82, 54, 40), (242, 220, 182)
    b.sphere("fabric", (0, 0, 0.19), (0.225, 0.2, 0.192), brown, segments=30, rings=18)
    b.sphere("fabric", (0, 0.085, 0.168), (0.152, 0.132, 0.148), cream, segments=26, rings=16)
    head, lift = (0.192, 0.165, 0.152), 0.455
    b.sphere("fabric", (0, 0.015, lift), head, brown, segments=30, rings=18)

    def face(x, z):
        return 0.015 + _front(x, z, lift, head)

    for side in (-1, 1):
        b.sphere("fabric", (side * 0.08, face(0.08, 0.477) - 0.008, 0.477), (0.064, 0.02, 0.05), dark,
                 segments=16, rings=8, rot=rot_y(22 * side))
        b.sphere("fabric", (side * 0.135, 0.0, 0.592), (0.062, 0.036, 0.064), brown, segments=14, rings=10)
        b.sphere("fabric", (side * 0.135, 0.028, 0.59), (0.033, 0.014, 0.036), dark, segments=10, rings=8)
        b.sphere("fabric", (side * 0.098, 0.205, 0.19), (0.046, 0.036, 0.04), dark, segments=12, rings=8)
        b.sphere("fabric", (side * 0.125, 0.165, 0.038), (0.066, 0.082, 0.04), dark, segments=12, rings=8)
    b.sphere("fabric", (0, 0.158, 0.418), (0.08, 0.052, 0.055), cream, segments=18, rings=10)
    b.sphere("black_lacquer", (0, 0.208, 0.437), (0.029, 0.018, 0.021), INK, segments=12, rings=8)
    _smile(b, 0.209, 0.398, 0.024)
    b.sphere("leaf", (0.012, 0.02, 0.622), (0.108, 0.06, 0.013), (110, 166, 62), segments=18, rings=6,
             rot=rot_y(-15))
    b.tube("leaf", [(-0.085, 0.02, 0.6), (0.1, 0.02, 0.648)], 0.006, (176, 196, 90), segments=6)
    for k, (x, y, z, r) in enumerate(((0.0, -0.2, 0.13, 0.072), (0.07, -0.27, 0.18, 0.084),
                                      (0.14, -0.29, 0.265, 0.08), (0.185, -0.265, 0.355, 0.064))):
        b.sphere("fabric", (x, y, z), r, brown if k % 2 == 0 else dark, segments=16, rings=10)
    eyes = _eyes(0.08, face(0.08, 0.478) + 0.01, size=0.025)
    return Spirit("Ponta", "tanuki", b, eyes, 0.478, 0.66, (0.8, 0.95, 0.45))


def kon():
    """A little fox spirit with red festival markings."""
    b = Builder(seed=15)
    orange, white, red = (238, 128, 48), (255, 246, 232), (204, 44, 34)
    b.sphere("fabric", (0, -0.012, 0.172), (0.166, 0.16, 0.188), orange, segments=28, rings=18)
    b.sphere("fabric", (0, 0.078, 0.2), (0.1, 0.098, 0.132), white, segments=20, rings=14)
    head, lift = (0.188, 0.152, 0.138), 0.438
    b.sphere("fabric", (0, 0.02, lift), head, orange, segments=30, rings=18)

    def face(x, z):
        return 0.02 + _front(x, z, lift, head)

    for side in (-1, 1):
        b.sphere("fabric", (side * 0.098, 0.102, 0.4), (0.088, 0.058, 0.062), white, segments=16, rings=10)
        b.cylinder("fabric", (side * 0.108, 0.0, 0.53), 0.072, 0.158, orange, top_radius=0.004, segments=18,
                   rot=rot_y(17 * side))
        b.cylinder("fabric", (side * 0.11, 0.036, 0.545), 0.038, 0.104, (86, 40, 32), top_radius=0.003,
                   segments=14, rot=rot_y(17 * side))
        for k in (0, 1):
            z = 0.452 - k * 0.028
            b.tube("fabric", [(side * 0.122, face(0.122, z) + 0.001, z),
                              (side * 0.168, face(0.168, z + 0.014) + 0.001, z + 0.014)], [0.008, 0.002], red,
                   segments=6)
        b.sphere("fabric", (side * 0.085, 0.14, 0.036), (0.052, 0.078, 0.036), white, segments=12, rings=8)
    b.cylinder("fabric", (0, 0.13, 0.405), 0.062, 0.086, white, top_radius=0.02, segments=18, rot=rot_x(-90))
    b.sphere("black_lacquer", (0, 0.222, 0.41), 0.022, INK, segments=12, rings=8)
    _smile(b, 0.204, 0.378, 0.022)
    b.sphere("fabric", (0, face(0, 0.512) - 0.002, 0.512), (0.019, 0.01, 0.044), red, segments=12, rings=8)
    b.tube("fabric", [(0, -0.15, 0.09), (0.1, -0.265, 0.15), (0.19, -0.268, 0.31), (0.19, -0.2, 0.465)],
           [0.046, 0.092, 0.086, 0.048], orange, segments=18)
    b.sphere("fabric", (0.188, -0.19, 0.496), (0.052, 0.052, 0.076), white, segments=16, rings=10, rot=rot_x(-24))
    eyes = _eyes(0.074, face(0.074, 0.462) - 0.001, size=0.025)
    return Spirit("Kon", "little fox", b, eyes, 0.462, 0.68, (1.0, 0.68, 0.25))


def moko():
    """A sleepy cloud that will not quite sit down."""
    b = Builder(seed=16)
    pale = (224, 234, 255)
    for x, y, z, r in ((0, 0, 0.245, 0.2), (-0.175, 0.008, 0.19, 0.128), (0.175, 0.008, 0.19, 0.128),
                       (0.045, -0.012, 0.402, 0.132), (-0.105, -0.025, 0.355, 0.112), (0, -0.142, 0.225, 0.14),
                       (-0.095, 0.072, 0.108, 0.102), (0.102, 0.072, 0.108, 0.102)):
        b.sphere("fabric", (x, y, z), r, pale, segments=24, rings=16)
    turns = np.linspace(0, 2.7 * np.pi, 30)
    reach = np.linspace(0.008, 0.058, 30)
    swirl = np.stack([0.045 + np.cos(turns) * reach, np.zeros(30), 0.575 + np.sin(turns) * reach], 1)
    b.tube("fabric", swirl, np.linspace(0.009, 0.017, 30), (178, 196, 250), segments=8)

    def face(x, z):
        return _front(x, z, 0.245, (0.2, 0.2, 0.2))

    _cheeks(b, 0.118, face(0.118, 0.232) + 0.001, 0.232, (240, 142, 196))
    b.sphere("black_lacquer", (0, face(0, 0.222) + 0.002, 0.222), (0.017, 0.01, 0.02), (70, 40, 60),
             segments=10, rings=8)
    eyes = _eyes(0.072, face(0.072, 0.275) - 0.001, size=0.027, tall=0.75)
    return Spirit("Moko", "cloud puff", b, eyes, 0.275, 0.64, (0.72, 0.7, 1.0), hover=0.09)


def musubi():
    """A rice ball with a neat band of seaweed."""
    b = Builder(seed=17)
    profile = [(0, 0), (0.2, 0.006), (0.258, 0.062), (0.25, 0.162), (0.188, 0.33), (0.115, 0.452),
               (0.055, 0.505), (0, 0.516)]
    deep = 0.72
    b.lathe("fabric", profile, colour=(253, 250, 240), segments=40, scale=(1.0, deep))
    radius = lambda z: np.interp(z, [p[1] for p in profile], [p[0] for p in profile])

    def nori(u, v):
        angle = np.radians(52 + u * 76)
        z = 0.012 + v * 0.158
        r = radius(z) + 0.006
        return np.stack([np.cos(angle) * r, np.sin(angle) * r * deep + 0.002, z], 1)

    b.surface("cloth_sheet", nori, 14, 8, (44, 66, 50))
    b.sphere("ceramic", (0, 0, 0.534), 0.038, (200, 40, 56), segments=16, rings=10, lumps=0.08)
    for side in (-1, 1):
        b.sphere("fabric", (side * 0.25, 0.02, 0.165), (0.048, 0.042, 0.07), (250, 244, 232), segments=14,
                 rings=10, rot=rot_y(-22 * side))
    _cheeks(b, 0.125, _turned(profile, 0.125, 0.232, deep) + 0.001, 0.232)
    _smile(b, _turned(profile, 0, 0.228, deep) + 0.004, 0.226)
    eyes = _eyes(0.076, _turned(profile, 0.076, 0.286, deep) - 0.001)
    return Spirit("Musubi", "rice-ball imp", b, eyes, 0.286, 0.57, (0.95, 0.95, 0.8))


def koke():
    """A tuft of garden moss with a mushroom for a hat."""
    b = Builder(seed=18)
    radii, middle = (0.236, 0.216, 0.192), 0.186
    b.sphere("moss", (0, 0, middle), radii, (226, 255, 160), segments=34, rings=20, lumps=0.09)
    b.leaves((0, -0.07, 0.235), (0.205, 0.15, 0.17), 300, 0.024, (118, 170, 66))
    b.cylinder("ceramic", (0.062, 0.0, 0.355), 0.031, 0.11, (246, 238, 216), segments=16)
    b.lathe("ceramic", [(0, 0), (0.096, 0), (0.104, 0.022), (0.078, 0.068), (0.038, 0.09), (0, 0.094)],
            (0.062, 0.0, 0.452), (206, 50, 38), segments=28)
    for x, y, z in ((0.062, 0.035, 0.537), (0.11, 0.045, 0.505), (0.012, 0.05, 0.5), (0.07, 0.092, 0.474)):
        b.sphere("fabric", (x, y, z), (0.017, 0.017, 0.009), (255, 250, 238), segments=8, rings=6)
    for k in range(5):
        a = k * 2 * np.pi / 5
        b.sphere("fabric", (-0.105 + np.cos(a) * 0.03, 0.07, 0.352 + np.sin(a) * 0.03), (0.022, 0.012, 0.022),
                 (250, 172, 196), segments=10, rings=6)
    b.sphere("fabric", (-0.105, 0.082, 0.352), 0.013, (250, 214, 90), segments=8, rings=6)
    _cheeks(b, 0.135, _front(0.135, 0.176, middle, radii) + 0.008, 0.176, (250, 150, 110))
    _smile(b, _front(0, 0.174, middle, radii) + 0.013, 0.174)
    eyes = _eyes(0.078, _front(0.078, 0.228, middle, radii) + 0.008, size=0.032)
    return Spirit("Koke", "moss keeper", b, eyes, 0.228, 0.56, (0.55, 0.95, 0.45))


def daichi():
    """A gentle mountain giant: river stone and moss, with a young maple rooted on its head."""
    b = Builder(seed=19)
    stone, chest, dark, ivory = (112, 134, 160), (176, 190, 202), (70, 86, 110), (240, 228, 198)
    body = [(0, 0), (0.3, 0.015), (0.42, 0.14), (0.455, 0.4), (0.42, 0.68), (0.33, 0.9), (0.2, 1.02), (0, 1.06)]
    b.lathe("fabric", body, colour=stone, segments=44, scale=(1.0, 0.84))
    b.sphere("fabric", (0, 0.19, 0.4), (0.3, 0.2, 0.34), chest, segments=30, rings=18)

    head, lift = (0.27, 0.23, 0.23), 1.17
    b.sphere("fabric", (0, 0.05, lift), head, stone, segments=34, rings=22)

    def face(x, z):
        return 0.05 + _front(x, z, lift, head)

    for side in (-1, 1):
        brow = [(side * x, face(x, z) + out, z) for x, z, out in
                ((0.03, 1.238, 0.004), (0.1, 1.264, 0.014), (0.18, 1.236, 0.004))]
        b.tube("moss", brow, [0.022, 0.032, 0.016], (168, 208, 118), segments=8)
        b.sphere("fabric", (side * 0.268, 0.03, 1.15), (0.045, 0.028, 0.065), dark, segments=12, rings=8)
        b.tube("ceramic", [(side * 0.15, 0.02, 1.34), (side * 0.25, 0.0, 1.42), (side * 0.29, 0.02, 1.52),
                           (side * 0.275, 0.05, 1.61)], [0.058, 0.045, 0.028, 0.006], ivory, segments=14)
        b.cylinder("ceramic", (side * 0.082, face(0.082, 1.072) - 0.002, 1.066), 0.022, 0.062, ivory,
                   top_radius=0.003, segments=10)                                   # little tusks
    b.sphere("fabric", (0, face(0, 1.145) + 0.004, 1.143), (0.068, 0.042, 0.048), dark, segments=16, rings=10)
    mouth = [(t * 0.125, face(t * 0.125, 1.064 + 0.032 * t * t) + 0.004, 1.064 + 0.032 * t * t)
             for t in np.linspace(-1, 1, 11)]
    b.tube("black_lacquer", mouth, 0.009, INK, segments=6)
    _cheeks(b, 0.175, face(0.175, 1.12) - 0.002, 1.12, (228, 142, 148))

    b.tube("walnut", [(0, -0.02, 1.38), (0.012, -0.03, 1.48), (0.034, -0.03, 1.56)], [0.022, 0.016, 0.009],
           segments=8)
    b.leaves((0.032, -0.03, 1.6), (0.14, 0.13, 0.085), 190, 0.032, (210, 68, 40))
    for side in (-1, 1):
        b.sphere("moss", (side * 0.3, -0.04, 0.86), (0.19, 0.2, 0.12), (190, 236, 136), segments=24, rings=14,
                 lumps=0.14)
        b.leaves((side * 0.31, -0.04, 0.91), (0.17, 0.17, 0.09), 130, 0.026, (112, 166, 66))
        b.tube("fabric", [(side * 0.36, 0.0, 0.8), (side * 0.47, 0.08, 0.58), (side * 0.44, 0.22, 0.34),
                          (side * 0.3, 0.35, 0.17)], [0.1, 0.108, 0.098, 0.088], stone, segments=18)
        b.sphere("fabric", (side * 0.27, 0.38, 0.13), (0.118, 0.115, 0.1), stone, segments=20, rings=12)
        for k in (-1, 0, 1):
            b.sphere("fabric", (side * 0.27 + k * 0.056, 0.478 - 0.008 * k * k, 0.1), 0.036, dark,
                     segments=10, rings=8)
        b.sphere("fabric", (side * 0.22, 0.31, 0.05), (0.13, 0.17, 0.08), dark, segments=16, rings=10)

    angles = np.linspace(0.0, 2 * np.pi, 241)                                       # a twisted straw rope
    for phase in (0.0, np.pi):
        twist = angles * 24 + phase
        points = np.stack([(0.452 + 0.018 * np.cos(twist)) * np.cos(angles),
                           (0.4 + 0.018 * np.cos(twist)) * np.sin(angles), 0.56 + 0.022 * np.sin(twist)], 1)
        b.tube("straw", points, 0.026, (244, 216, 146), segments=8, caps=False)
    for degrees in (60, 90, 120):                                                   # folded paper streamers
        a = np.radians(degrees)
        for k in range(4):
            b.box("ceramic", (0.466 * np.cos(a) + 0.012 * (-1) ** k, 0.422 * np.sin(a) + 0.008, 0.512 - k * 0.04),
                  (0.042, 0.007, 0.044), (252, 250, 242), bevel=0.002)
    eyes = _eyes(0.095, face(0.095, 1.19) - 0.001, size=0.029, colour=(150, 86, 14), tall=1.05)
    return Spirit("Daichi", "mountain giant", b, eyes, 1.19, 1.66, (0.55, 0.85, 0.6), setback=0.24)


def kawazu():
    """A frog who has come a long way, in a travelling coat, with a lily pad for a hat."""
    b = Builder(seed=20)
    green, spot, cream, indigo = (104, 160, 62), (60, 106, 42), (238, 232, 170), (54, 68, 132)
    body = [(0, 0), (0.17, 0.012), (0.225, 0.09), (0.215, 0.24), (0.165, 0.4), (0.11, 0.49), (0, 0.51)]
    deep = 0.84
    b.lathe("fabric", body, colour=green, segments=40, scale=(1.0, deep))
    b.sphere("fabric", (0, 0.085, 0.22), (0.145, 0.125, 0.18), cream, segments=24, rings=16)

    head, lift = (0.235, 0.185, 0.148), 0.575
    b.sphere("fabric", (0, 0.025, lift), head, green, segments=34, rings=22)
    b.sphere("fabric", (0, 0.085, 0.522), (0.165, 0.112, 0.082), cream, segments=24, rings=14)

    def face(x, z):
        return 0.025 + _front(x, z, lift, head)

    mouth = [(t * 0.175, face(t * 0.175, 0.568 + 0.028 * t * t) + 0.004, 0.568 + 0.028 * t * t)
             for t in np.linspace(-1, 1, 15)]
    b.tube("black_lacquer", mouth, 0.0068, (38, 52, 22), segments=6)
    _cheeks(b, 0.172, face(0.172, 0.615) - 0.002, 0.615, (240, 140, 118))
    for side in (-1, 1):
        b.sphere("black_lacquer", (side * 0.028, face(0.028, 0.628) + 0.001, 0.628), 0.008, (38, 52, 22),
                 segments=8, rings=6)
        b.sphere("fabric", (side * 0.122, 0.035, 0.7), 0.092, green, segments=24, rings=16)
        b.sphere("ceramic", (side * 0.124, 0.084, 0.716), (0.064, 0.056, 0.064), (250, 198, 46),
                 segments=22, rings=16)
    for x, z, r in ((0.02, 0.69, 0.038), (-0.1, 0.63, 0.03), (0.13, 0.62, 0.034), (0.0, 0.56, 0.026)):
        b.sphere("fabric", (x, 0.025 - _front(x, z, lift, head) - 0.002, z), (r, r * 0.45, r * 0.7), spot,
                 segments=12, rings=8)

    def radius(z):
        return np.interp(z, [p[1] for p in body], [p[0] for p in body])

    def coat(u, v):                                     # right round the back, open at the front
        angle = np.radians(118 + u * 304)
        z = 0.04 + v * 0.39
        r = radius(z) + 0.014
        return np.stack([np.cos(angle) * r, np.sin(angle) * r * deep, z], 1)

    b.surface("cloth_sheet", coat, 44, 10, indigo)
    for degrees in (62, 118):
        a = np.radians(degrees)
        edge = [((radius(z) + 0.02) * np.cos(a), (radius(z) + 0.02) * np.sin(a) * deep, z)
                for z in np.linspace(0.44, 0.045, 9)]
        b.tube("fabric", edge, 0.018, (244, 240, 226), segments=8)
    around = np.linspace(0.0, 2 * np.pi, 49)
    waist = radius(0.165) + 0.028
    b.tube("fabric", np.stack([np.cos(around) * waist, np.sin(around) * waist * deep, np.full_like(around, 0.165)], 1),
           0.026, (200, 52, 40), segments=8, caps=False)
    b.sphere("fabric", (0, waist * deep + 0.012, 0.165), (0.042, 0.026, 0.034), (200, 52, 40),
             segments=12, rings=8)
    for side in (-1, 1):
        b.tube("fabric", [(side * 0.012, waist * deep + 0.02, 0.155), (side * 0.045, waist * deep + 0.04, 0.085)],
               [0.018, 0.008], (200, 52, 40), segments=8)
        b.tube("cloth_sheet", [(side * 0.15, 0.02, 0.415), (side * 0.238, 0.05, 0.31)], [0.05, 0.064], indigo,
               segments=14)
        b.tube("fabric", [(side * 0.232, 0.05, 0.312), (side * 0.245, 0.15, 0.2), (side * 0.15, 0.225, 0.14)],
               [0.034, 0.028, 0.026], green, segments=10)
        b.sphere("fabric", (side * 0.22, 0.015, 0.095), (0.09, 0.168, 0.09), green, segments=20, rings=12)
        b.tube("fabric", [(side * 0.225, 0.14, 0.075), (side * 0.205, 0.2, 0.03)], [0.044, 0.028], green,
               segments=10)
        for k in (-1, 0, 1):
            tip = (side * 0.205 + k * 0.052, 0.278 - abs(k) * 0.016, 0.018)
            b.tube("fabric", [(side * 0.205, 0.195, 0.022), tip], [0.02, 0.012], green, segments=8)
            b.sphere("fabric", tip, 0.018, (156, 200, 92), segments=8, rings=6)
            b.sphere("fabric", (side * 0.142 + k * 0.028, 0.248 - abs(k) * 0.006, 0.126), (0.015, 0.026, 0.014),
                     (156, 200, 92), segments=8, rings=6)

    tilt = rot_x(13)

    def pad(u, v):                                      # a lily pad with its notch at the back
        angle = np.radians(286 + u * 328)
        r = 0.012 + v * 0.198
        local = np.stack([np.cos(angle) * r, np.sin(angle) * r, 0.02 - 0.05 * v ** 2
                          + 0.004 * np.sin(angle * 7) * v], 1)
        return local @ tilt.T + (0.0, -0.05, 0.815)

    b.surface("cloth_sheet", pad, 40, 6, (74, 140, 58))
    b.tube("leaf", [(0, -0.05, 0.832), (0.012, -0.058, 0.875)], [0.011, 0.007], (96, 150, 66), segments=8)
    b.sphere("fabric", (0.085, -0.02, 0.862), (0.026, 0.026, 0.038), (250, 168, 190), segments=12, rings=10)

    eyes = Builder(seed=5)                              # wide pupils on the golden eyes
    for side in (-1, 1):
        eyes.sphere("black_lacquer", (side * 0.124, 0.136, 0), (0.039, 0.012, 0.022), INK, segments=16, rings=10)
        eyes.sphere("ceramic", (side * 0.124 - 0.015, 0.148, 0.011), 0.008, (255, 255, 255), segments=8, rings=6)
    return Spirit("Kawazu", "travelling frog", b, eyes, 0.716, 0.9, (0.55, 0.95, 0.4))


DESIGNS = (momo, yuki, akari, ponta, kon, moko, musubi, koke, daichi, kawazu)
NEWCOMERS = (8, 9)          # places in DESIGNS that are sure to visit early
