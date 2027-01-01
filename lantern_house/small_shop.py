"""The starter shop: the sushi bar and three tables, in the style of the full restaurant.

Plan view (metres). The back walls stand where they do in the full restaurant, so
its windows, roof tiles and prints fit; the floor is simply smaller.

        y=+6  +-------------- kitchen and sushi bar -------------+
              |                                                  |  shoji
              |                                                  |
         gate |        table                                     |  round window
              |                                table             |
        y=-1.6|      table                                       |
              +--------------- garden and koi pond --------------+
             x=-0.6                                             x=+7
"""

import numpy as np

from . import props
from .mesh import Builder, rot_y
from .props import SOFT, WARM
from .scene import (WALL_TOP, add_seat, chef_station, eave, fence, framed_print, maneki_neko, new_extras,
                    noren_curtain, round_window, sake_barrel, shoji, slab, stone_lantern, torii_gate, welcome_bell)

X0, X1, Y0, Y1 = -0.6, 7.0, -1.6, 6.0          # indoor floor
BASE = (-2.15, 7.35, -3.15, 6.35)              # x0, x1, y0, y1 of the plinth
POND = (0.7, 3.5, -2.92, -1.9)

VIEWS = {
    "Overview": dict(target=(2.5, 1.55, 0.75), yaw=45.0, pitch=34.0, distance=40.0),
    "Kitchen": dict(target=(3.0, 4.1, 1.3), yaw=28.0, pitch=29.0, distance=21.0),
    "Tables": dict(target=(3.3, 0.6, 0.6), yaw=45.0, pitch=42.0, distance=23.0),
    "Garden": dict(target=(1.9, -2.0, 0.2), yaw=36.0, pitch=38.0, distance=21.0),
}

TABLES = ((2.75, 1.70), (5.05, 0.05), (2.3, -0.22))    # red, blue, green


def shell(b):
    """Plinth, floor, the two back walls and the roof edge."""
    x0, x1, y0, y1 = BASE
    slab(b, "walnut", x0, x1, y0, y1, -0.98, -0.40, (150, 122, 108), bevel=0.06, grain=False)
    slab(b, "black_lacquer", x0 + 0.3, x1 - 0.3, y0 + 0.3, y1 - 0.3, -1.16, -0.97, (30, 24, 22), bevel=0.05)
    b.tube("brass", [(x0 - 0.008, y1, -0.62), (x0 - 0.008, y0 - 0.008, -0.62), (x1, y0 - 0.008, -0.62)],
           0.016, (214, 172, 104), segments=8, caps=False)

    slab(b, "oak", X0, X1, Y0, 3.2, -0.40, 0.0, (232, 226, 220), bevel=0.004, grain=False)
    slab(b, "slate", X0, X1, 3.2, Y1, -0.40, 0.0, bevel=0.004)
    trim = (200, 170, 150)
    slab(b, "walnut", X0 - 0.08, X1, Y0 - 0.08, Y0 + 0.04, -0.40, 0.022, trim)
    slab(b, "walnut", X0 - 0.08, X0 + 0.04, Y0, Y1, -0.40, 0.022, trim)
    slab(b, "walnut", X0, X1, 3.15, 3.23, -0.1, 0.012, trim, bevel=0.005)

    slab(b, "plaster", X0 - 0.06, 7.25, 6.0, 6.25, -0.40, WALL_TOP, grain=False)
    slab(b, "plaster", 7.0, 7.25, Y0 - 0.06, 6.0, -0.40, WALL_TOP, grain=False)
    for x in (X0 + 0.04, 2.85, 6.93):
        slab(b, "walnut", x - 0.085, x + 0.085, 5.90, 6.04, 0.0, 3.86, bevel=0.02)
    for y in (Y0 + 0.04, 3.1):
        slab(b, "walnut", 6.90, 7.04, y - 0.085, y + 0.085, 0.0, 3.86, bevel=0.02)
    slab(b, "walnut", X0 - 0.08, 7.04, 5.86, 6.06, 3.72, 3.92, bevel=0.025)
    slab(b, "walnut", 6.86, 7.06, Y0 - 0.08, 5.86, 3.72, 3.92, bevel=0.025)
    slab(b, "walnut", X0, 6.95, 5.90, 6.02, 3.08, 3.19, bevel=0.014)
    slab(b, "walnut", 6.90, 7.02, Y0, 5.90, 3.08, 3.19, bevel=0.014)

    slab(b, "walnut", 6.975, 7.02, Y0, 3.0, 0.0, 1.0, (190, 160, 145))          # wainscot
    for y in np.arange(Y0 + 0.2, 2.95, 0.19):
        slab(b, "walnut", 6.945, 6.985, y - 0.05, y + 0.05, 0.02, 0.98, bevel=0.012)
    slab(b, "walnut", 6.92, 7.02, Y0, 3.0, 0.98, 1.07, bevel=0.018)

    eave(b, "x", X0 - 0.1, 7.15)
    eave(b, "y", Y0 - 0.15, 6.0)
    for a, c in ((-0.45, 2.75), (2.95, 6.85)):
        props.string_lights(b, (a, 5.83, 3.07), (c, 5.83, 3.07))
    for a, c in ((-1.45, 0.8), (0.85, 3.0), (3.15, 5.8)):
        props.string_lights(b, (6.83, a, 3.07), (6.83, c, 3.07))
    props.fairy_curtain(b, 6.83, -1.45, -0.55, 3.70, 0.22, 0.9)
    props.fairy_curtain(b, 6.83, 0.1, 1.7, 3.70, 0.22, 0.4)
    for x, y, z, length in ((6.82, 5.82, 3.78, 1.1), (-0.45, 5.8, 3.75, 1.2), (6.8, Y0 + 0.1, 3.75, 1.15),
                            (6.8, 3.12, 3.75, 0.7)):
        props.vine(b, x, y, z, length)


def side_wall(b, extras):
    """Round moon window, prints and a paper window along the right-hand wall."""
    round_window(b, 0.9, 1.98, 1.08)
    b.light((6.35, 0.9, 1.98), (1.0, 0.64, 0.34), 2.9, 5.0, shadow=True)
    framed_print(b, "y", -0.95, 1.95, 0.66, 0.9, "print_bamboo")
    framed_print(b, "y", 2.55, 2.0, 0.66, 0.72, "print_sun")
    shoji(b, "y", 3.55, 5.15, 1.4, 2.9, 3, 5)
    b.light((6.4, 4.4, 2.0), SOFT, 1.0, 3.0)
    props.potted_plant(b, 6.45, -1.1, 0.0, 0.95)
    props.andon(b, 6.5, 2.2, 0.0, 0.28, 0.55, 1.1, radius=3.0)
    sake_barrel(b, 6.48, 2.9, 0.0, (160, 44, 34))


def sushi_bar(b, extras):
    """The counter, the kitchen behind it and the chef's three stations."""
    rng = b.rng
    x0, x1, top = 0.35, 5.85, 1.13
    slab(b, "walnut", x0, x1, 3.37, 3.87, 0.0, 1.05, (180, 150, 135), bevel=0.02)
    for x in np.arange(x0 + 0.09, x1, 0.163):
        slab(b, "walnut", x - 0.036, x + 0.036, 3.33, 3.38, 0.07, 1.02, bevel=0.015)
    slab(b, "walnut", x0 - 0.02, x1 + 0.02, 3.31, 3.40, 0.0, 0.09, bevel=0.012)
    slab(b, "hinoki", x0 - 0.12, x1 + 0.12, 3.14, 3.98, 1.05, top, bevel=0.028)
    b.tube("brass", [(x0 + 0.05, 3.19, 0.21), (x1 - 0.05, 3.19, 0.21)], 0.024, (222, 180, 110))
    for x in np.arange(x0 + 0.2, x1, 1.55):
        b.tube("brass", [(x, 3.33, 0.21), (x, 3.19, 0.21)], 0.016, (222, 180, 110))
    for x in (x0 - 0.08, x1 + 0.08):
        slab(b, "walnut", x - 0.075, x + 0.075, 3.50, 3.65, 0.0, 3.2, bevel=0.022)
    slab(b, "walnut", x0 - 0.3, x1 + 0.3, 3.49, 3.66, 3.12, 3.30, bevel=0.025)
    # The curtain and lanterns hang between the chef's three stations, never in front of him
    noren_curtain(b, "x", 3.50, 4.5, 5.42, 3.10, 0.52, 3, "cloth_sheet", (146, 46, 34))
    for x in (0.38, 1.75, 5.72):
        props.chochin(b, x, 3.55, 2.68, radius=0.2, height=0.48, hang_from=3.14, intensity=1.15)
    maneki_neko(b, 0.45, 3.62, top)
    for x in (0.95, 3.72, 5.86):
        props.candle_lamp(b, x, 3.90, top)

    for kind, x, waiting in (("sushi", 1.7, (1.7, 2.15, 1.25)),
                             ("miso", 3.1, (3.05, 2.6, 3.5)),
                             ("drink", 4.5, (4.85, 4.4, 5.3, 3.95))):
        chef_station(b, kind, x, top=top)
        extras["stations"][kind] = (x, 4.36)
        extras["counter"][kind] = [(at, 3.37, top) for at in waiting]
        if kind == "miso":
            extras["steam"].append((x, 3.85, top + 0.25))

    # Back bench with cupboard doors, stove and copper hood
    slab(b, "walnut", -0.45, 6.75, 5.32, 6.0, 0.0, 0.90, (185, 155, 138), bevel=0.02)
    slab(b, "granite", -0.52, 6.8, 5.24, 6.0, 0.90, 0.98, (170, 165, 160), bevel=0.022)
    for x in np.arange(-0.06, 6.5, 0.76):
        slab(b, "walnut", x - 0.33, x + 0.33, 5.29, 5.33, 0.09, 0.82, bevel=0.012)
        b.sphere("brass", (x + 0.24, 5.27, 0.55), 0.022, (222, 180, 110), segments=10, rings=8)

    bench, middle = 0.98, 1.6
    slab(b, "black_lacquer", middle - 0.95, middle + 0.95, 5.32, 5.90, bench, bench + 0.045, (40, 36, 34))
    for x in (middle - 0.45, middle + 0.45):
        b.torus("metal", (x, 5.6, bench + 0.06), 0.2, 0.018, (90, 86, 82))
        b.lathe("metal", [(0, 0), (0.2, 0), (0.225, 0.02), (0.232, 0.25), (0.248, 0.265), (0.215, 0.27),
                          (0.21, 0.05), (0, 0.05)], (x, 5.6, bench + 0.07), (150, 140, 128), segments=32)
        b.cylinder("metal", (x, 5.6, bench + 0.27), 0.212, 0.008, (196, 150, 92), segments=32, bevel=0)
        extras["steam"].append((x, 5.6, bench + 0.34))
        b.light((x, 5.36, bench + 0.03), (1.0, 0.42, 0.12), 0.35, 1.0, flicker=0.25)
    copper, low, high = (206, 128, 82), 2.12, 2.74
    b.quad("metal", [(middle - 1, 5.14, low), (middle + 1, 5.14, low), (middle + 0.5, 5.62, high),
                     (middle - 0.5, 5.62, high)], copper)
    b.quad("metal", [(middle - 1, 6.0, low), (middle - 1, 5.14, low), (middle - 0.5, 5.62, high),
                     (middle - 0.5, 6.0, high)], copper)
    b.quad("metal", [(middle + 1, 5.14, low), (middle + 1, 6.0, low), (middle + 0.5, 6.0, high),
                     (middle + 0.5, 5.62, high)], copper)
    slab(b, "brass", middle - 1.04, middle + 1.04, 5.10, 6.0, low - 0.09, low, (214, 160, 100))
    slab(b, "metal", middle - 0.5, middle + 0.5, 5.62, 6.0, high, 3.1, copper)
    b.light((middle, 5.45, 1.98), SOFT, 1.1, 2.6)

    slab(b, "hinoki", 2.95, 3.7, 5.38, 5.78, bench, bench + 0.045, bevel=0.012)
    for _ in range(9):
        colour = ((92, 142, 56), (196, 68, 40), (232, 190, 70), (140, 84, 130))[int(rng.integers(4))]
        b.sphere("ceramic", (rng.uniform(3.05, 3.6), rng.uniform(5.45, 5.7), bench + 0.09),
                 rng.uniform(0.035, 0.06), colour, segments=12, rings=8, lumps=0.08)
    for k in range(5):
        props.bowl(b, 4.1, 5.62, bench + k * 0.028, (222, 214, 196))
    for k in range(3):
        props.bowl(b, 4.42, 5.55, bench + k * 0.028, (72, 96, 134))
    props.tokkuri(b, 4.8, 5.7, bench, (120, 86, 60), 1.3)
    props.jar(b, 5.4, 5.6, bench, (86, 108, 96), 1.6)
    props.jar(b, 5.85, 5.68, bench, size=1.25)
    for k, x in enumerate((0.0, 0.15, 0.28)):
        props.big_bottle(b, x - 0.25, 5.72 - 0.05 * (k % 2), bench, ((52, 92, 62), (118, 74, 38), (56, 80, 108))[k])

    for a0, a1 in ((3.05, 6.65), (-0.4, 0.45)):                                 # shelves
        for z in (1.62, 2.20):
            slab(b, "walnut", a0, a1, 5.72, 6.0, z, z + 0.045, bevel=0.01)
            x = a0 + 0.13
            while x < a1 - 0.1:
                kind = int(rng.integers(4))
                colour = ((52, 92, 62), (118, 74, 38), (56, 80, 108), (222, 212, 192),
                          (150, 50, 40))[int(rng.integers(5))]
                if kind == 0:
                    props.big_bottle(b, x, 5.86, z + 0.045, colour)
                elif kind == 1:
                    props.jar(b, x, 5.85, z + 0.045, colour)
                elif kind == 2:
                    for k in range(int(rng.integers(2, 5))):
                        props.bowl(b, x, 5.85, z + 0.045 + k * 0.028, colour)
                else:
                    props.tokkuri(b, x, 5.85, z + 0.045, colour, rng.uniform(0.9, 1.25))
                x += rng.uniform(0.19, 0.27)
        b.light(((a0 + a1) / 2, 5.55, 2.1), SOFT, 0.55, 2.2)

    for x in np.arange(3.25, 6.4, 0.34):                                        # menu boards
        slab(b, "hinoki", x - 0.115, x + 0.115, 5.955, 6.0, 2.52, 3.03, bevel=0.01)
        b.sphere("brass", (x, 5.945, 2.99), 0.012, (222, 180, 110), segments=8, rings=6)
        z = 2.93
        for _ in range(int(rng.integers(4, 7))):
            if z < 2.6:
                break
            w, tilt = rng.uniform(0.04, 0.075), rng.uniform(-14, 14)
            b.box("black_lacquer", (x + rng.uniform(-0.015, 0.015), 5.953, z), (w * 1.5, 0.004, 0.014),
                  (36, 24, 18), bevel=0.001, rot=rot_y(tilt))
            b.box("black_lacquer", (x + rng.uniform(-0.035, 0.035), 5.953, z - 0.028), (0.014, 0.004, w * 0.7),
                  (36, 24, 18), bevel=0.001, rot=rot_y(-tilt))
            z -= rng.uniform(0.065, 0.085)

    b.light((2.9, 4.5, 2.95), SOFT, 4.0, 6.0, shadow=True)


def dining(b, extras):
    """Three tables for two and their rugs."""
    mats = ((96, 40, 36), (52, 66, 96), (80, 96, 70))
    cushions = ((156, 58, 44), (54, 72, 106), (172, 126, 54))
    top = 0.783
    for i, (x, y) in enumerate(TABLES):
        props.table(b, x, y)
        slab(b, "fabric", x - 0.15, x + 0.15, y - 0.45, y + 0.45, top - 0.002, top + 0.003, (170, 140, 96),
             bevel=0.001)
        for side in (-1, 1):
            chair_x = x + side * 0.9 + b.rng.uniform(-0.03, 0.03)
            chair_y = y + b.rng.uniform(-0.04, 0.04)
            yaw = side * 90 + b.rng.uniform(-6, 6)
            props.chair(b, chair_x, chair_y, yaw, cushions[i])
            # a mat and chopsticks, leaving room for what is served
            slab(b, "fabric", x + side * 0.36 - 0.19, x + side * 0.36 + 0.19, y - 0.23, y + 0.23, top, top + 0.006,
                 mats[i], bevel=0.002)
            props.chopsticks(b, x + side * 0.52, y, top + 0.006, 90)
            add_seat(extras, (chair_x, chair_y, 0.53, yaw), (x + side * 0.34, y, top + 0.008))
        props.candle_lamp(b, x, y + 0.17, top + 0.004)
        props.flower_sprig(b, x + 0.02, y - 0.2, top + 0.003, ((240, 168, 178), (248, 226, 140))[i % 2])
        props.tokkuri(b, x - 0.03, y + 0.34, top + 0.003, (206, 196, 178), 0.8)

    for (x, y), colour in zip(TABLES, ((120, 44, 36), (46, 60, 92), (80, 96, 70))):
        w, d = 2.3, 1.45
        slab(b, "fabric", x - w / 2, x + w / 2, y - d / 2, y + d / 2, 0.0, 0.008 + 0.001 * (x > 4), colour,
             bevel=0.003, grain=False)

    # No lamps hang over the tables, as they hid the guests: bare lights keep them lit
    for (x, y), power, reach in zip(TABLES, (3.4, 3.2, 3.2), (5.5, 5.0, 5.0)):
        b.light((x, y, 2.9), WARM, power, reach, shadow=True)
    props.andon(b, 0.15, -1.2, 0.0, 0.28, 0.56, 0.9, radius=2.6)
    props.andon(b, 4.1, 2.6, 0.0, 0.26, 0.52, 0.8, radius=2.4)


def entrance(b, extras):
    torii_gate(b, -0.28, -0.8, 1.55)
    slab(b, "straw", 0.15, 1.15, -0.3, 1.1, 0.0, 0.02, (220, 196, 140), bevel=0.008)
    slab(b, "fabric", 0.09, 1.21, -0.36, 1.16, 0.0, 0.012, (70, 40, 30), bevel=0.004)
    welcome_bell(b, extras, x=1.0, y=1.85, door=(0.65, 0.4, 0.02))
    props.potted_plant(b, -0.1, 2.9, 0.0, 0.85, (60, 48, 44))

    fence(b, "x", Y0 + 0.07, X0 + 0.05, 6.95)
    fence(b, "y", X0 + 0.07, Y0 + 0.07, -1.1)
    fence(b, "y", X0 + 0.07, 1.9, 3.15)
    slab(b, "walnut", X0 + 0.01, X0 + 0.13, 3.2, 6.0, 0.0, 0.92, (175, 146, 132), bevel=0.018)
    slab(b, "hinoki", X0 - 0.02, X0 + 0.16, 3.18, 6.0, 0.92, 0.98, bevel=0.018)


def garden(b, extras):
    rng = b.rng
    bx0, bx1, by0, by1 = BASE
    px0, px1, py0, py1 = POND
    edge = Y0 - 0.06
    soil = (178, 190, 150)
    slab(b, "moss", bx0 + 0.1, X0 - 0.06, by0 + 0.1, by1 - 0.05, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", X0 - 0.06, px0, by0 + 0.1, edge, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px1, bx1 - 0.1, by0 + 0.1, edge, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px0, px1, by0 + 0.1, py0, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px0, px1, py1, edge, -0.40, -0.045, soil, grain=False)

    for y in np.arange(by0 + 0.34, by1 - 0.2, 0.56):                            # stone kerb
        shade = rng.uniform(150, 205)
        slab(b, "granite", bx0 + 0.005, bx0 + 0.2, y - 0.272, y + 0.272, -0.40, 0.035, (shade,) * 3, bevel=0.03)
    for x in np.arange(bx0 + 0.48, bx1 - 0.2, 0.56):
        shade = rng.uniform(150, 205)
        slab(b, "granite", x - 0.272, x + 0.272, by0 + 0.005, by0 + 0.2, -0.40, 0.035, (shade,) * 3, bevel=0.03)

    slab(b, "gravel", px0, px1, py0, py1, -0.40, -0.34, (92, 100, 96), bevel=0.003, grain=False)
    water = -0.10
    b.surface("water", lambda u, v: np.stack([px0 + u * (px1 - px0), py0 + v * (py1 - py0),
                                              np.full_like(u, water)], 1), 36, 14)
    for t in np.linspace(0, 1, 13):
        x = px0 + t * (px1 - px0)
        for y in (py0 - 0.01, py1 + 0.01):
            props.rock(b, x + rng.uniform(-0.06, 0.06), y, -0.08,
                       (rng.uniform(0.11, 0.17), rng.uniform(0.09, 0.14), rng.uniform(0.08, 0.14)))
    for t in np.linspace(0.14, 0.86, 3):
        for x in (px0, px1):
            props.rock(b, x, py0 + t * (py1 - py0), -0.07, (0.14, 0.17, rng.uniform(0.09, 0.16)))
    for cx, cy, r in ((3.0, -2.2, 0.13), (2.8, -2.55, 0.09), (1.2, -2.65, 0.11)):
        b.sphere("leaf", (cx, cy, water + 0.008), (r, r, 0.006), (70, 120, 52), segments=16, rings=4)
    b.sphere("fabric", (3.0, -2.2, water + 0.045), (0.05, 0.05, 0.038), (248, 186, 200), segments=12, rings=8)
    extras["pond"] = POND
    b.light((2.0, -2.4, 0.55), (0.45, 0.75, 1.0), 0.6, 2.4)

    props.maple(b, 6.3, -2.4, -0.05, 0.9)
    stone_lantern(b, 4.35, -2.35, -0.05, 0.85)
    for x, y, r, colour in ((-1.5, -2.4, 0.3, (92, 134, 58)), (0.0, -2.55, 0.24, (120, 150, 60)),
                            (3.95, -2.75, 0.26, (80, 124, 56)), (5.15, -2.45, 0.33, (92, 134, 58)),
                            (5.6, -2.7, 0.2, (178, 110, 52)), (-1.55, -1.0, 0.3, (80, 124, 56)),
                            (-1.6, 3.0, 0.34, (92, 134, 58)), (-1.5, 4.0, 0.26, (138, 158, 66))):
        props.bush(b, x, y, -0.09, r, colour, int(1400 * r))
    props.bamboo_cluster(b, -1.45, 5.25, -0.05, 8, 3.3, 0.36)
    for _ in range(70):
        if rng.random() < 0.5:
            x, y = rng.uniform(bx0 + 0.3, X0 - 0.2), rng.uniform(by0 + 0.3, by1 - 0.3)
        else:
            x, y = rng.uniform(X0 - 0.2, bx1 - 0.3), rng.uniform(by0 + 0.3, edge - 0.1)
        if (px0 - 0.15 < x < px1 + 0.15 and y < edge) or (x < X0 and -0.1 < y < 1.0):
            continue
        b.grass((x, y, -0.05), 0.09, int(rng.integers(7, 16)), rng.uniform(0.08, 0.2))
    for x, y, r in ((-1.75, -1.75, 0.2), (-1.0, -2.75, 0.14), (5.95, -2.95, 0.15), (-1.65, 2.3, 0.17)):
        props.rock(b, x, y, 0.0, (r, r * 0.85, r * 0.7))
    for x, y in ((-1.75, 0.25), (-1.2, 0.55), (-0.8, 0.1)):                     # stepping stones to the gate
        b.sphere("granite", (x, y, -0.035), (0.29, 0.25, 0.055), (206, 200, 186), segments=22, rings=8, lumps=0.2)

    for x, y in ((-1.55, -2.55), (6.75, -2.75)):
        props.andon(b, x, y, -0.05, 0.38, 0.78, 2.2, shadow=True, radius=4.4)
    for x, y in ((-1.55, -0.95), (-1.55, 2.0), (-1.55, 6.0), (1.9, -2.75)):
        props.andon(b, x, y, -0.05, 0.28, 0.58, 1.3, radius=3.0)

    extras["fireflies"] = [((bx0 + 0.3, X0 - 0.2), (by0 + 0.5, 4.5), (0.15, 1.3), 7),
                           ((X0, 6.6), (by0 + 0.3, edge - 0.2), (0.15, 1.2), 9)]
    extras["leaves"] = ((5.7, 6.9), (-2.9, -2.0), (1.1, 1.7))


def build():
    """Return (builder, extras) describing the starter shop."""
    b = Builder(seed=7)
    extras = new_extras(VIEWS)
    shell(b)
    side_wall(b, extras)
    sushi_bar(b, extras)
    dining(b, extras)
    entrance(b, extras)
    garden(b, extras)
    return b, extras
