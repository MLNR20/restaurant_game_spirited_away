"""The restaurant itself: floor, walls, rooms, furniture, garden and lights.

Plan view (metres). The camera looks in from the lower-left corner, so the walls
along y = +6 and x = +7 are the two back walls.

        y=+6  +----------------- kitchen ----+---- tatami room ----+
              |   counter and stools         |   low tables        |  x=+7
              |                              +---------------------+
         gate |        dining tables                  window seat  |  round window
              |                                                    |
        y=-6  +----------------------------------------------------+
                      garden, koi pond and lanterns
"""

import numpy as np

from . import props
from .mesh import Builder, rot_y, rot_z
from .props import SOFT, WARM

X0, X1, Y0, Y1 = -7.0, 7.0, -6.0, 6.0          # indoor floor
BASE = (-8.55, 7.35, -7.55, 6.35)              # x0, x1, y0, y1 of the plinth
TATAMI = (1.3, 7.0, 1.5, 6.0, 0.32)            # x0, x1, y0, y1, height
POND = (-4.5, -1.0, -7.3, -6.22)               # x0, x1, y0, y1
WALL_TOP = 3.9


def slab(b, material, x0, x1, y0, y1, z0, z1, colour=(255, 255, 255), bevel=0.012, **kw):
    """A box given by its extents."""
    b.box(material, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0),
          colour, bevel=bevel, **kw)


# -------------------------------------------------------- what the game needs --
def new_extras(views):
    """What a shop tells the game about itself, besides its shape."""
    return {"views": views, "seats": [], "places": [], "stools": set(), "counter": {},
            "stations": {}, "steam": [], "fireflies": [], "pond": None, "leaves": None, "door": None, "bell": None}


def add_seat(extras, seat, place, stool=False):
    """A seat (x, y, z, yaw) and the spot where that guest's food is set down."""
    if stool:
        extras["stools"].add(len(extras["seats"]))
    extras["seats"].append(tuple(float(v) for v in seat))
    extras["places"].append(tuple(float(v) for v in place))


def chef_station(b, kind, x, y=3.83, top=1.13):
    """The chef's things at the back of the counter: a sushi board, a soup pot or the makings of a drink."""
    if kind == "miso":
        cy, hob = y + 0.02, top + 0.058                     # the middle of the stovetop, and its plate
        slab(b, "metal", x - 0.19, x + 0.19, cy - 0.13, cy + 0.13, top, top + 0.05, (178, 176, 180), bevel=0.012)
        slab(b, "black_lacquer", x - 0.172, x + 0.172, cy - 0.112, cy + 0.112, top + 0.048, hob, (28, 24, 24),
             bevel=0.003)
        for dx in (-0.1, 0.0, 0.1):                                             # knobs on the front
            b.sphere("black_lacquer", (x + dx, cy - 0.134, top + 0.025), (0.019, 0.014, 0.019), (26, 22, 22),
                     segments=12, rings=8)
            b.sphere("brass", (x + dx, cy - 0.148, top + 0.031), 0.005, (240, 198, 118), segments=8, rings=6)
        b.torus("metal", (x, cy, hob + 0.006), 0.118, 0.008, (96, 90, 86), segments=32, sides=6)
        for k in range(4):                                                      # the grate
            a = (k + 0.5) * np.pi / 2
            b.tube("black_lacquer", [(x + np.cos(a) * r, cy + np.sin(a) * r, z) for r, z in
                                     ((0.128, hob), (0.12, hob + 0.027), (0.06, hob + 0.027))], 0.009,
                   (34, 30, 30), segments=6)
        for k in range(14):                                                     # a low gas flame
            a = k * 2 * np.pi / 14
            b.cylinder("flame", (x + np.cos(a) * 0.104, cy + np.sin(a) * 0.104, hob), 0.011, 0.028,
                       (255, 128, 34) if k % 2 else (96, 150, 255), top_radius=0.001, segments=8, bevel=0)
        b.light((x, cy - 0.17, hob + 0.03), (1.0, 0.46, 0.14), 0.35, 0.8, flicker=0.25)
        pot = hob + 0.027                                                       # standing on the grate
        b.lathe("metal", [(0, 0), (0.095, 0), (0.125, 0.03), (0.13, 0.115), (0.142, 0.128), (0.118, 0.132),
                          (0.112, 0.08), (0, 0.08)], (x, cy, pot), (196, 124, 80), segments=32)
        b.cylinder("ceramic", (x, cy, pot + 0.106), 0.114, 0.006, (214, 150, 64), segments=28, bevel=0.002)
        for dx, dy in ((-0.04, 0.02), (0.03, -0.035), (0.045, 0.04)):
            b.box("fabric", (x + dx, cy + dy, pot + 0.114), (0.03, 0.03, 0.016), (250, 244, 222), bevel=0.006)
        for side in (-1, 1):
            b.torus("metal", (x + side * 0.15, cy, pot + 0.11), 0.024, 0.006, (140, 96, 64), segments=12, sides=6)
        for k in range(4):                                                  # empty bowls, stacked
            b.lathe("ceramic", [(0, 0), (0.03, 0), (0.058, 0.03), (0.062, 0.042), (0.05, 0.04), (0, 0.02)],
                    (x + 0.29, y + 0.06, top + k * 0.018), (130, 30, 24), segments=22)
    elif kind == "sushi":
        slab(b, "hinoki", x - 0.23, x + 0.23, y - 0.11, y + 0.14, top, top + 0.032, (255, 232, 194), bevel=0.01)
        b.box("metal", (x + 0.08, y - 0.055, top + 0.04), (0.2, 0.045, 0.006), (210, 214, 222), bevel=0.002)
        b.box("walnut", (x - 0.075, y - 0.055, top + 0.044), (0.11, 0.03, 0.022), bevel=0.006)
        b.lathe("hinoki", [(0, 0), (0.07, 0), (0.082, 0.062), (0.07, 0.064), (0.064, 0.03), (0, 0.03)],
                (x - 0.11, y + 0.055, top + 0.032), segments=20)
        b.sphere("fabric", (x - 0.11, y + 0.055, top + 0.08), (0.06, 0.06, 0.028), (252, 248, 236),
                 segments=16, rings=8, lumps=0.06)
        for k, colour in enumerate(((240, 118, 62), (188, 36, 48))):
            b.box("ceramic", (x + 0.06 + k * 0.085, y + 0.06, top + 0.05), (0.07, 0.1, 0.028), colour, bevel=0.012)
    else:
        props.big_bottle(b, x + 0.44, y + 0.08, top, (118, 74, 38))
        props.big_bottle(b, x + 0.56, y + 0.1, top, (52, 92, 62))
        props.bowl(b, x + 0.27, y + 0.06, top, (222, 214, 196))
        for dx, dy in ((-0.02, 0.0), (0.025, 0.012), (0.0, -0.022)):
            b.sphere("ceramic", (x + 0.27 + dx, y + 0.06 + dy, top + 0.05), 0.027, (250, 206, 56),
                     segments=12, rings=8)


# ---------------------------------------------------------------------- base --
def plinth(b):
    x0, x1, y0, y1 = BASE
    slab(b, "walnut", x0, x1, y0, y1, -0.98, -0.40, (150, 122, 108), bevel=0.06, grain=False)
    slab(b, "black_lacquer", x0 + 0.3, x1 - 0.3, y0 + 0.3, y1 - 0.3, -1.16, -0.97, (30, 24, 22), bevel=0.05)
    b.tube("brass", [(x0 - 0.008, y1, -0.62), (x0 - 0.008, y0 - 0.008, -0.62), (x1, y0 - 0.008, -0.62)],
           0.016, (214, 172, 104), segments=8, caps=False)


def floors(b):
    plank = (232, 226, 220)
    for x0, x1, y0, y1 in ((-7.0, -4.5, -6.0, -4.6), (-7.0, -4.5, -1.0, 3.2), (-4.5, 0.9, -6.0, 3.2),
                           (0.9, 7.0, -6.0, 1.5), (0.9, 1.3, 1.5, 3.2)):
        slab(b, "oak", x0, x1, y0, y1, -0.40, 0.0, plank, bevel=0.004, grain=False)
    slab(b, "slate", -7.0, 0.9, 3.2, 6.0, -0.40, 0.0, bevel=0.004)          # kitchen
    slab(b, "slate", -7.0, -4.5, -4.6, -1.0, -0.40, 0.0, bevel=0.004)       # entrance
    slab(b, "walnut", 0.9, 1.3, 3.2, 6.0, -0.40, 0.004)

    for x0, x1, y0, y1 in ((-4.2, 6.6, -5.55, -5.47), (-4.2, 6.6, 1.1, 1.18), (-4.2, -4.12, -5.47, 1.1),
                           (6.52, 6.6, -5.47, 1.1)):
        slab(b, "walnut", x0, x1, y0, y1, -0.05, 0.004, (150, 120, 105), bevel=0.002)

    trim = (200, 170, 150)
    slab(b, "walnut", -7.08, 7.0, -6.08, -5.96, -0.40, 0.022, trim)         # front edge
    slab(b, "walnut", -7.08, -6.96, -6.0, 6.0, -0.40, 0.022, trim)          # left edge
    for x0, x1, y0, y1 in ((-4.56, -4.46, -4.6, -1.0), (-7.0, -4.5, -4.65, -4.55), (-7.0, -4.5, -1.05, -0.95),
                           (-7.0, 0.9, 3.15, 3.23)):
        slab(b, "walnut", x0, x1, y0, y1, -0.1, 0.012, trim, bevel=0.005)


# --------------------------------------------------------------------- walls --
def eave(b, axis, start, end):
    """A short run of curved roof tiles along the top of a wall."""
    shift = 0.0 if axis == "x" else 1.0        # the y wall stands at 7, not 6

    def point(along, out, z):
        out += shift
        return (along, out, z) if axis == "x" else (out, along, z)

    high, low = (6.36, 4.30), (5.66, 3.99)
    count = int((end - start) / 0.21)
    for i in range(count):
        a = start + (end - start) * (i + 0.5) / count
        b.tube("rooftile", [point(a, *high), point(a, *low)], 0.078, (210, 215, 225), segments=10)
        b.sphere("rooftile", point(a, low[0] - 0.012, low[1] - 0.004), 0.085, (150, 155, 165),
                 segments=10, rings=8)
    b.tube("rooftile", [point(start, 6.36, 4.33), point(end, 6.36, 4.33)], 0.105, (190, 195, 208), segments=12)
    inner, outer = 5.72 + shift, 6.34 + shift
    lo, hi = 3.90, 4.19
    if axis == "x":
        b.quad("walnut", [(start, inner, lo), (end, inner, lo), (end, outer, hi), (start, outer, hi)],
               (170, 140, 125), ((0, 0), (10, 0), (10, 0.4), (0, 0.4)))
    else:
        b.quad("walnut", [(inner, end, lo), (inner, start, lo), (outer, start, hi), (outer, end, hi)],
               (170, 140, 125), ((0, 0), (10, 0), (10, 0.4), (0, 0.4)))


def walls(b):
    slab(b, "plaster", -7.06, 7.25, 6.0, 6.25, -0.40, WALL_TOP, grain=False)
    slab(b, "plaster", 7.0, 7.25, -6.06, 6.0, -0.40, WALL_TOP, grain=False)

    # Posts and beams
    for x in (-6.97, -5.15, -2.45, 1.1, 4.1, 6.93):
        slab(b, "walnut", x - 0.085, x + 0.085, 5.90, 6.04, 0.0, 3.86, bevel=0.02)
    for y in (-5.97, -4.35, -0.35, 1.55):
        slab(b, "walnut", 6.90, 7.04, y - 0.085, y + 0.085, 0.0, 3.86, bevel=0.02)
    slab(b, "walnut", -7.08, 7.04, 5.86, 6.06, 3.72, 3.92, bevel=0.025)
    slab(b, "walnut", 6.86, 7.06, -6.08, 5.86, 3.72, 3.92, bevel=0.025)
    slab(b, "walnut", -7.0, 6.95, 5.90, 6.02, 3.08, 3.19, bevel=0.014)
    slab(b, "walnut", 6.90, 7.02, -6.0, 5.90, 3.08, 3.19, bevel=0.014)

    # Wainscot panelling on the dining side
    slab(b, "walnut", 6.975, 7.02, -6.0, 1.5, 0.0, 1.0, (190, 160, 145))
    for y in np.arange(-5.86, 1.45, 0.19):
        if abs(y - (-4.35)) < 0.15 or abs(y + 0.35) < 0.15:
            continue
        slab(b, "walnut", 6.945, 6.985, y - 0.05, y + 0.05, 0.02, 0.98, bevel=0.012)
    slab(b, "walnut", 6.92, 7.02, -6.0, 1.5, 0.98, 1.07, bevel=0.018)

    eave(b, "x", -7.1, 7.15)
    eave(b, "y", -6.15, 6.0)

    for a, c in ((-6.9, -5.2), (-5.1, -2.5), (-2.4, 1.05), (1.15, 4.05), (4.15, 6.85)):
        props.string_lights(b, (a, 5.83, 3.07), (c, 5.83, 3.07))
    for a, c in ((-5.9, -4.4), (-4.3, -2.35), (-2.35, -0.4), (-0.3, 1.5), (1.6, 3.7), (3.7, 5.85)):
        props.string_lights(b, (6.83, a, 3.07), (6.83, c, 3.07))

    # A curtain of fairy lights and a little greenery on the beams
    for y0, y1, longest in ((-5.85, -4.55, 1.15), (-0.15, 1.4, 1.1), (-3.75, -1.15, 0.45)):
        props.fairy_curtain(b, 6.83, y0, y1, 3.70, 0.22, longest)
    b.light((6.4, -5.2, 3.0), WARM, 0.8, 2.6, flicker=0.05)
    b.light((6.4, 0.6, 3.0), WARM, 0.8, 2.6, flicker=0.05)
    for x, y, z, length in ((6.82, 5.82, 3.78, 1.25), (3.95, 5.86, 3.75, 0.8), (-6.8, 5.8, 3.75, 1.35),
                            (6.8, 1.52, 3.75, 0.85), (6.8, -5.85, 3.75, 1.3), (-2.5, 5.84, 3.75, 0.45)):
        props.vine(b, x, y, z, length)


# ------------------------------------------------------------------- windows --
def shoji(b, wall, a0, a1, z0, z1, columns=3, rows=5, span=(0.0, 1.0)):
    """A paper window in a wooden lattice. `wall` is "x" (y = 6) or "y" (x = 7)."""
    face = 5.975 if wall == "x" else 6.975
    u0, u1 = span
    uvs = ((u0, 0), (u1, 0), (u1, 1), (u0, 1))
    if wall == "x":
        b.quad("shoji_glow", [(a0, face, z0), (a1, face, z0), (a1, face, z1), (a0, face, z1)], uvs=uvs)
    else:
        b.quad("shoji_glow", [(face, a1, z0), (face, a0, z0), (face, a0, z1), (face, a1, z1)], uvs=uvs)

    def bar(a_from, a_to, z_from, z_to, depth, colour=(235, 220, 205)):
        if wall == "x":
            slab(b, "walnut_frame", a_from, a_to, face - depth, face, z_from, z_to, colour, bevel=0.006)
        else:
            slab(b, "walnut_frame", face - depth, face, a_from, a_to, z_from, z_to, colour, bevel=0.006)

    for a in (a0, a1):
        bar(a - 0.05, a + 0.05, z0 - 0.05, z1 + 0.05, 0.085)
    for z in (z0, z1):
        bar(a0, a1, z - 0.05, z + 0.05, 0.085)
    for i in range(1, columns):
        a = a0 + (a1 - a0) * i / columns
        bar(a - 0.012, a + 0.012, z0, z1, 0.038)
    for j in range(1, rows):
        z = z0 + (z1 - z0) * j / rows
        bar(a0, a1, z - 0.012, z + 0.012, 0.03)


def round_window(b, cy, cz, radius):
    face = 6.975
    theta = np.linspace(0, 2 * np.pi, 73)
    ring = np.stack([np.full_like(theta, face), cy + radius * np.cos(theta), cz + radius * np.sin(theta)], 1)
    points = np.concatenate([[(face, cy, cz)], ring])
    u = 0.5 - (points[:, 1] - cy) / (2 * radius)
    v = 0.5 + (points[:, 2] - cz) / (2 * radius)
    tris = [(0, i + 1, i + 2) for i in range(len(ring) - 1)]
    b.add("moon_glow", points, np.tile((-1.0, 0, 0), (len(points), 1)), np.stack([u, v], 1), tris)

    r = radius
    b.lathe("walnut_frame", [(r - 0.02, -0.01), (r - 0.02, -0.13), (r + 0.15, -0.13), (r + 0.17, -0.11),
                             (r + 0.17, 0.0), (r - 0.02, -0.01)], (face, cy, cz), segments=72, rot=rot_y(90))
    b.torus("brass", (face - 0.135, cy, cz), r + 0.07, 0.012, (214, 172, 104), segments=72, rot=rot_y(90))

    # Lattice bars clipped to the circle. Offsets and ends are fractions of the radius / chord.
    for offset, start, end in ((-0.62, -1.0, 1.0), (0.62, -1.0, 1.0), (0.05, 0.42, 1.0)):
        chord = r * np.sqrt(1 - offset ** 2)
        y = cy + offset * r
        slab(b, "walnut_frame", face - 0.05, face - 0.015, y - 0.014, y + 0.014,
             cz + chord * start, cz + chord * end, bevel=0.004)
    for offset, start, end in ((0.42, -1.0, 1.0), (-0.55, -1.0, 1.0), (-0.02, -1.0, -0.55)):
        chord = r * np.sqrt(1 - offset ** 2)
        z = cz + offset * r
        y_from, y_to = sorted((cy - chord * start, cy - chord * end))
        slab(b, "walnut_frame", face - 0.05, face - 0.015, y_from, y_to, z - 0.014, z + 0.014, bevel=0.004)


def framed_print(b, wall, a, z, width, height, art):
    face = 5.95 if wall == "x" else 6.93
    w, h = width / 2, height / 2
    if wall == "x":
        slab(b, "walnut", a - w - 0.07, a + w + 0.07, face, 6.0, z - h - 0.07, z + h + 0.07, bevel=0.015)
        y = face - 0.004
        b.quad(art, [(a - w, y, z - h), (a + w, y, z - h), (a + w, y, z + h), (a - w, y, z + h)])
    else:
        slab(b, "walnut", face, 7.0, a - w - 0.07, a + w + 0.07, z - h - 0.07, z + h + 0.07, bevel=0.015)
        x = face - 0.004
        b.quad(art, [(x, a + w, z - h), (x, a - w, z - h), (x, a - w, z + h), (x, a + w, z + h)])


def noren_curtain(b, axis, fixed, a0, a1, top, drop, flaps, material="noren", colour=(255, 255, 255)):
    """Split fabric curtain hanging along x (axis="x") or along y."""
    width = (a1 - a0) / flaps
    for i in range(flaps):
        start = a0 + i * width + 0.012
        phase = i * 1.7

        def sheet(u, v, start=start, phase=phase):
            along = start + u * (width - 0.024)
            ripple = 0.035 * np.sin(u * np.pi * 2 + phase) * (1 - v) + 0.012 * np.sin(v * 7 + phase) * (1 - v)
            z = top - drop + v * drop
            if axis == "x":
                return np.stack([along, fixed + ripple, z], 1)
            return np.stack([fixed + ripple, along, z], 1)

        if axis == "x":
            u_offset, u_scale = i / flaps, 1.0 / flaps
        else:
            u_offset, u_scale = 1 - i / flaps, -1.0 / flaps
        b.surface(material, sheet, 8, 8, colour, (u_scale, 1.0), (u_offset, 0.0))


# ------------------------------------------------------------------- kitchen --
def kitchen(b, extras):
    rng = b.rng
    x0, x1 = -6.0, 0.5
    # Counter
    slab(b, "walnut", x0, x1, 3.37, 3.87, 0.0, 1.05, (180, 150, 135), bevel=0.02)
    for x in np.arange(x0 + 0.09, x1, 0.163):
        slab(b, "walnut", x - 0.036, x + 0.036, 3.33, 3.38, 0.07, 1.02, bevel=0.015)
    slab(b, "walnut", x0 - 0.02, x1 + 0.02, 3.31, 3.40, 0.0, 0.09, bevel=0.012)
    slab(b, "hinoki", x0 - 0.12, x1 + 0.12, 3.14, 3.98, 1.05, 1.13, bevel=0.028)
    b.tube("brass", [(x0 + 0.05, 3.19, 0.21), (x1 - 0.05, 3.19, 0.21)], 0.024, (222, 180, 110))
    for x in np.arange(x0 + 0.2, x1, 1.55):
        b.tube("brass", [(x, 3.33, 0.21), (x, 3.19, 0.21)], 0.016, (222, 180, 110))

    for x in (x0 - 0.08, x1 + 0.08):
        slab(b, "walnut", x - 0.075, x + 0.075, 3.50, 3.65, 0.0, 3.2, bevel=0.022)
    slab(b, "walnut", x0 - 0.3, x1 + 0.3, 3.49, 3.66, 3.12, 3.30, bevel=0.025)
    noren_curtain(b, "x", 3.50, -2.35, 0.40, 3.10, 0.52, 5, "cloth_sheet", (146, 46, 34))
    for x in (-5.35, -4.25, -3.15):
        props.chochin(b, x, 3.55, 2.68, radius=0.2, height=0.48, hang_from=3.14, intensity=1.15)

    for i, x in enumerate((-5.2, -3.95, -2.7, -1.45, -0.2)):
        y = 2.74 + 0.04 * (i % 2)
        props.stool(b, x, y, ((146, 46, 36), (52, 66, 96))[i % 2])
        add_seat(extras, (x, y, 0.765, 0.0), (x + 0.2, 3.27, 1.132), stool=True)

    # On the counter
    top = 1.13
    for x, colour in ((-5.2, (96, 40, 36)), (-3.95, (52, 66, 96)), (-2.7, (96, 40, 36)), (-1.45, (52, 66, 96))):
        props.place_setting(b, x, 3.40, top, 0, colour)
    maneki_neko(b, -5.78, 3.62, top)
    for x in (-4.9, -1.9, 0.25):
        props.candle_lamp(b, x, 3.90, top)

    # The chef's two stations, and where finished dishes wait along the counter
    for kind, x, waiting in (("sushi", -3.9, (-3.5, -4.45, -4.8, -5.15)),
                             ("miso", -2.8, (-2.35, -3.16, -2.02)),
                             ("drink", -1.7, (-1.15, -0.75, -0.38, -0.02, 0.34))):
        chef_station(b, kind, x, top=top)
        extras["stations"][kind] = (x, 4.36)
        extras["counter"][kind] = [(at, 3.70, top) for at in waiting]
        if kind == "miso":
            extras["steam"].append((x, 3.85, top + 0.25))

    # Back bench with cupboard doors
    slab(b, "walnut", -6.75, 0.85, 5.32, 6.0, 0.0, 0.90, (185, 155, 138), bevel=0.02)
    slab(b, "granite", -6.82, 0.9, 5.24, 6.0, 0.90, 0.98, (170, 165, 160), bevel=0.022)
    for x in np.arange(-6.36, 0.6, 0.76):
        slab(b, "walnut", x - 0.33, x + 0.33, 5.29, 5.33, 0.09, 0.82, bevel=0.012)
        b.sphere("brass", (x + 0.24, 5.27, 0.55), 0.022, (222, 180, 110), segments=10, rings=8)

    # Stove, pots and copper hood
    top = 0.98
    slab(b, "black_lacquer", -4.95, -3.05, 5.32, 5.90, top, top + 0.045, (40, 36, 34))
    for x in (-4.45, -3.55):
        b.torus("metal", (x, 5.6, top + 0.06), 0.2, 0.018, (90, 86, 82))
        b.lathe("metal", [(0, 0), (0.2, 0), (0.225, 0.02), (0.232, 0.25), (0.248, 0.265), (0.215, 0.27),
                          (0.21, 0.05), (0, 0.05)], (x, 5.6, top + 0.07), (150, 140, 128), segments=32)
        b.cylinder("metal", (x, 5.6, top + 0.27), 0.212, 0.008, (196, 150, 92), segments=32, bevel=0)
        for side in (-1, 1):
            b.torus("metal", (x + side * 0.255, 5.6, top + 0.27), 0.04, 0.009, (90, 86, 82),
                    segments=14, sides=6)
        extras["steam"].append((x, 5.6, top + 0.34))
        b.light((x, 5.36, top + 0.03), (1.0, 0.42, 0.12), 0.35, 1.0, flicker=0.25)

    copper = (206, 128, 82)
    low, high = 2.12, 2.74
    b.quad("metal", [(-5.0, 5.14, low), (-3.0, 5.14, low), (-3.5, 5.62, high), (-4.5, 5.62, high)], copper)
    b.quad("metal", [(-5.0, 6.0, low), (-5.0, 5.14, low), (-4.5, 5.62, high), (-4.5, 6.0, high)], copper)
    b.quad("metal", [(-3.0, 5.14, low), (-3.0, 6.0, low), (-3.5, 6.0, high), (-3.5, 5.62, high)], copper)
    slab(b, "brass", -5.04, -2.96, 5.10, 6.0, low - 0.09, low, (214, 160, 100))
    slab(b, "metal", -4.5, -3.5, 5.62, 6.0, high, 3.1, copper)
    b.light((-4.0, 5.45, 1.98), SOFT, 1.1, 2.6)

    b.lathe("black_lacquer", [(0, 0), (0.17, 0), (0.22, 0.06), (0.22, 0.22), (0.17, 0.29), (0, 0.31)],
            (-2.55, 5.58, top), (44, 38, 36), segments=28)
    b.sphere("brass", (-2.55, 5.58, top + 0.32), 0.028, (222, 180, 110), segments=12, rings=8)
    slab(b, "hinoki", -1.95, -1.2, 5.38, 5.78, top, top + 0.045, bevel=0.012)
    for _ in range(9):
        colour = ((92, 142, 56), (196, 68, 40), (232, 190, 70), (140, 84, 130))[int(rng.integers(4))]
        b.sphere("ceramic", (rng.uniform(-1.85, -1.3), rng.uniform(5.45, 5.7), top + 0.09),
                 rng.uniform(0.035, 0.06), colour, segments=12, rings=8, lumps=0.08)
    b.tube("ceramic", [(-1.05, 5.45, top + 0.04), (-0.65, 5.66, top + 0.04)], [0.05, 0.018], (238, 232, 214), segments=10)
    for k in range(5):
        props.bowl(b, -0.3, 5.62, top + k * 0.028, (222, 214, 196))
    for k in range(3):
        props.bowl(b, 0.02, 5.55, top + k * 0.028, (72, 96, 134))
    props.tokkuri(b, 0.42, 5.7, top, (120, 86, 60), 1.3)
    props.jar(b, -6.3, 5.6, top, (86, 108, 96), 1.6)
    props.jar(b, -5.85, 5.68, top, size=1.25)
    for k, x in enumerate((-5.45, -5.3, -5.17)):
        props.big_bottle(b, x, 5.72 - 0.05 * (k % 2), top, ((52, 92, 62), (118, 74, 38), (56, 80, 108))[k])

    # Shelves
    for a0, a1 in ((-6.85, -5.35), (-2.28, 0.9)):
        for z in (1.62, 2.20):
            slab(b, "walnut", a0, a1, 5.72, 6.0, z, z + 0.045, bevel=0.01)
            for x in (a0 + 0.08, a1 - 0.08):
                b.tube("walnut", [(x, 5.98, z - 0.18), (x, 5.76, z + 0.005)], 0.016, segments=6)
            x = a0 + 0.13
            while x < a1 - 0.1:
                kind = int(rng.integers(5))
                colour = ((52, 92, 62), (118, 74, 38), (56, 80, 108), (222, 212, 192), (150, 50, 40))[int(rng.integers(5))]
                if kind == 0:
                    props.big_bottle(b, x, 5.86, z + 0.045, colour)
                elif kind == 1:
                    props.jar(b, x, 5.85, z + 0.045, colour)
                elif kind == 2:
                    for k in range(int(rng.integers(2, 5))):
                        props.bowl(b, x, 5.85, z + 0.045 + k * 0.028, colour)
                elif kind == 3:
                    props.tokkuri(b, x, 5.85, z + 0.045, colour, rng.uniform(0.9, 1.25))
                else:
                    slab(b, "straw", x - 0.07, x + 0.07, 5.79, 5.93, z + 0.045, z + 0.2, (240, 225, 190), bevel=0.03)
                x += rng.uniform(0.19, 0.27)
        b.light(((a0 + a1) / 2, 5.55, 2.1), SOFT, 0.55, 2.2)

    # Utensil rail
    b.tube("brass", [(-2.95, 5.93, 1.86), (-2.55, 5.93, 1.86)], 0.012, (222, 180, 110))
    for x in (-2.86, -2.74, -2.62):
        b.tube("metal", [(x, 5.91, 1.85), (x, 5.91, 1.52)], 0.01, (170, 165, 158))
        b.sphere("metal", (x, 5.89, 1.48), (0.045, 0.035, 0.045), (170, 165, 158), segments=12, rings=8)

    # Hanging wooden menu boards with brush strokes
    for i, x in enumerate(np.arange(-2.05, 0.8, 0.34)):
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

    b.light((-2.6, 4.5, 2.95), SOFT, 4.2, 6.0, shadow=True)


def maneki_neko(b, x, y, z):
    """The lucky cat by the till."""
    white, red, gold = (245, 240, 230), (180, 42, 34), (238, 190, 74)
    b.box("fabric", (x, y, z + 0.022), (0.3, 0.26, 0.045), red, bevel=0.02)
    b.sphere("ceramic", (x, y, z + 0.16), (0.11, 0.095, 0.12), white, segments=24, rings=14)
    b.sphere("ceramic", (x, y, z + 0.335), (0.102, 0.09, 0.088), white, segments=24, rings=14)
    for side in (-1, 1):
        b.cylinder("ceramic", (x + side * 0.062, y, z + 0.385), 0.038, 0.07, white, top_radius=0.004, segments=12)
        b.cylinder("ceramic", (x + side * 0.062, y - 0.014, z + 0.395), 0.022, 0.045, (232, 130, 130),
                   top_radius=0.003, segments=10)
        b.sphere("black_lacquer", (x + side * 0.036, y - 0.083, z + 0.352), (0.012, 0.008, 0.014), (20, 16, 14),
                 segments=10, rings=8)
        b.sphere("ceramic", (x + side * 0.05, y - 0.075, z + 0.06), (0.042, 0.05, 0.028), white, segments=12, rings=8)
    b.sphere("ceramic", (x, y - 0.089, z + 0.325), 0.008, (222, 100, 100), segments=8, rings=6)
    b.tube("ceramic", [(x + 0.09, y, z + 0.2), (x + 0.135, y - 0.03, z + 0.31), (x + 0.125, y - 0.045, z + 0.41)],
           [0.033, 0.03, 0.028], white, segments=10)
    b.sphere("ceramic", (x + 0.125, y - 0.048, z + 0.425), 0.033, white, segments=12, rings=8)
    b.torus("fabric", (x, y, z + 0.262), 0.072, 0.014, red, segments=24)
    b.sphere("brass", (x, y - 0.09, z + 0.245), 0.022, gold, segments=12, rings=10)
    b.sphere("brass", (x - 0.02, y - 0.098, z + 0.14), (0.042, 0.012, 0.062), gold, segments=16, rings=10)


# --------------------------------------------------------------- tatami room --
def tatami_room(b, extras):
    x0, x1, y0, y1, h = TATAMI
    slab(b, "walnut", x0, x1, y0, y1, 0.0, h - 0.03, (170, 142, 128))
    slab(b, "hinoki", x0 - 0.06, x1, y0 - 0.06, y0 + 0.1, h - 0.09, h + 0.012, bevel=0.022)
    slab(b, "hinoki", x0 - 0.06, x0 + 0.1, y0 + 0.1, y1, h - 0.09, h + 0.012, bevel=0.022)
    for x in np.arange(x0 + 0.3, x1 - 0.1, 0.29):
        slab(b, "walnut", x - 0.04, x + 0.04, y0 - 0.025, y0 + 0.02, 0.03, h - 0.1, bevel=0.01)

    mat_x, mat_y = (x1 - x0 - 0.1) / 3, (y1 - y0 - 0.1) / 5
    for i in range(3):
        for j in range(5):
            mx0, my0 = x0 + 0.1 + i * mat_x, y0 + 0.1 + j * mat_y
            tint = (255, 255, 255) if (i + j) % 2 == 0 else (232, 228, 214)
            slab(b, "tatami", mx0 + 0.004, mx0 + mat_x - 0.004, my0 + 0.004, my0 + mat_y - 0.004,
                 h - 0.04, h, tint, bevel=0.012, grain=False)
            for edge in (my0 + 0.004, my0 + mat_y - 0.054):
                slab(b, "fabric", mx0 + 0.004, mx0 + mat_x - 0.004, edge, edge + 0.05, h - 0.01, h + 0.004,
                     (48, 58, 52), bevel=0.003)

    slab(b, "hinoki", 3.7, 4.9, y0 - 0.42, y0 - 0.08, 0.0, 0.16, bevel=0.03)   # step

    colours = ((150, 52, 40), (52, 68, 100), (172, 128, 58), (88, 106, 72))
    for t, (cx, cy) in enumerate(((2.95, 2.95), (5.35, 3.85))):
        top = h + 0.34
        b.lathe("walnut", [(0, top - 0.055), (0.55, top - 0.055), (0.6, top - 0.03), (0.6, top), (0.58, top + 0.008),
                           (0, top + 0.008)], (cx, cy, 0), (255, 235, 220), segments=48)
        for k in range(3):
            a = k * 2 * np.pi / 3 + 0.4
            b.tube("walnut", [(cx + np.cos(a) * 0.42, cy + np.sin(a) * 0.42, h),
                              (cx + np.cos(a) * 0.33, cy + np.sin(a) * 0.33, top - 0.04)], [0.035, 0.05], segments=10)
        for k in range(4):
            a = k * np.pi / 2
            px, py = cx + np.cos(a) * 0.96, cy + np.sin(a) * 0.96
            props.cushion(b, px, py, h, np.degrees(a) + b.rng.uniform(-9, 9), colours[(t + k) % 4])
            add_seat(extras, (px, py, h + 0.11, props.facing((cx - px, cy - py))),
                     (cx + np.cos(a - 0.45) * 0.45, cy + np.sin(a - 0.45) * 0.45, top + 0.012))
            qx, qy = cx + np.cos(a) * 0.4, cy + np.sin(a) * 0.4
            props.cup(b, qx, qy, top + 0.008, (214, 204, 184))
            props.plate(b, cx + np.cos(a + 0.5) * 0.37, cy + np.sin(a + 0.5) * 0.37, top + 0.008, 0.075, (64, 84, 110))
            props.sushi(b, cx + np.cos(a + 0.5) * 0.37, cy + np.sin(a + 0.5) * 0.37, top + 0.02, np.degrees(a) + 40)
        props.teapot(b, cx - 0.08, cy + 0.06, top + 0.008, 0.7 + t * 2)
        props.plate(b, cx + 0.14, cy - 0.1, top + 0.008, 0.11, (44, 36, 34))
        for k, colour in enumerate(((244, 170, 180), (246, 242, 226), (150, 184, 104))):
            b.sphere("fabric", (cx + 0.085 + k * 0.055, cy - 0.1, top + 0.05), (0.034, 0.034, 0.028), colour,
                     segments=12, rings=8)
        extras["steam"].append((cx - 0.08, cy + 0.06, top + 0.2))
        props.candle_lamp(b, cx + 0.12, cy + 0.17, top + 0.008)

    # Alcove with hanging scroll and flower arrangement
    slab(b, "walnut", 1.3, 3.95, 5.955, 6.0, h, 3.08, (140, 112, 100))
    slab(b, "hinoki", 1.45, 3.85, 5.5, 6.0, h, h + 0.13, bevel=0.022)
    face = 5.945
    b.quad("scroll", [(2.05, face, 1.0), (3.05, face, 1.0), (3.05, face, 2.62), (2.05, face, 2.62)],
           uvs=((0.14, 0), (0.86, 0), (0.86, 1), (0.14, 1)))
    slab(b, "fabric", 1.99, 3.11, 5.95, 5.96, 0.88, 2.76, (132, 100, 74), bevel=0.002)
    for z in (0.875, 2.765):
        b.tube("walnut", [(1.95, 5.93, z), (3.15, 5.93, z)], 0.028, segments=10)
    b.tube("black_lacquer", [(2.2, 5.94, 2.78), (2.55, 5.95, 3.0), (2.9, 5.94, 2.78)], 0.006, (30, 22, 18))
    base = h + 0.13
    b.lathe("ceramic", [(0, 0), (0.09, 0), (0.15, 0.12), (0.12, 0.28), (0.055, 0.36), (0.075, 0.42),
                        (0.06, 0.425), (0.045, 0.37), (0, 0.36)], (3.45, 5.72, base), (60, 82, 92), segments=26)
    for end in ((3.15, 5.75, base + 1.15), (3.68, 5.7, base + 0.95), (3.5, 5.8, base + 1.35)):
        b.tube("walnut", [(3.45, 5.72, base + 0.38), ((3.45 + end[0]) / 2 + 0.08, 5.72, (base + 0.4 + end[2]) / 2),
                          end], [0.014, 0.008, 0.004], (130, 100, 86))
        for _ in range(12):
            p = np.array(end) + b.rng.normal(0, 0.075, 3) * (1, 0.5, 1)
            b.sphere("fabric", p, b.rng.uniform(0.018, 0.03), (244, 176, 186), segments=8, rings=6)
    props.bonsai(b, 1.82, 5.73, base, 0.95)
    b.light((2.55, 5.25, 3.0), SOFT, 1.0, 2.8)

    # Windows
    shoji(b, "x", 4.4, 6.7, 1.05, 2.86, 6, 5)
    b.light((5.55, 5.3, 1.9), SOFT, 1.3, 3.6)
    for k, (a0, a1) in enumerate(((1.75, 3.05), (3.12, 4.42), (4.49, 5.79))):
        shoji(b, "y", a0, a1, 0.62, 2.9, 3, 6, (k / 3, (k + 1) / 3))
    b.light((6.4, 2.6, 1.7), SOFT, 1.2, 3.4)
    b.light((6.4, 4.9, 1.7), SOFT, 1.2, 3.4)

    props.andon(b, 6.5, 5.45, h, 0.3, 0.55, 1.2, radius=3.0)
    props.andon(b, 1.68, 1.9, h, 0.28, 0.5, 1.2, radius=3.0)
    props.pendant(b, 4.15, 3.4, 2.72, radius=0.36, intensity=4.2, reach=6.0)


# -------------------------------------------------------------------- dining --
def dining(b, extras):
    two_top = ((-2.35, 0.15), (4.75, -0.75), (-1.55, -3.7), (2.45, -3.75))
    mats = ((96, 40, 36), (52, 66, 96), (80, 96, 70), (96, 40, 36))
    cushions = ((156, 58, 44), (54, 72, 106), (172, 126, 54), (156, 58, 44))
    for i, (x, y) in enumerate(two_top):
        props.table(b, x, y)
        top = 0.783
        slab(b, "fabric", x - 0.15, x + 0.15, y - 0.45, y + 0.45, top - 0.002, top + 0.003, (170, 140, 96), bevel=0.001)
        for side in (-1, 1):
            chair_x = x + side * 0.9 + b.rng.uniform(-0.03, 0.03)
            chair_y = y + b.rng.uniform(-0.04, 0.04)
            yaw = side * 90 + b.rng.uniform(-6, 6)
            props.chair(b, chair_x, chair_y, yaw, cushions[i])
            add_seat(extras, (chair_x, chair_y, 0.53, yaw), (x + side * 0.36, y + 0.27, top + 0.006))
            props.place_setting(b, x + side * 0.36, y, top + 0.003, side * 90, mats[i])
        props.candle_lamp(b, x, y + 0.17, top + 0.004)
        props.flower_sprig(b, x + 0.03, y - 0.2, top + 0.003,
                           ((240, 168, 178), (248, 226, 140))[i % 2])
        props.tokkuri(b, x - 0.08, y + 0.33, top + 0.003, (206, 196, 178), 0.8)

    x, y = 1.2, -0.55
    props.round_table(b, x, y)
    for dx, dy in ((0, -0.93), (-0.93, 0), (0.93, 0)):
        props.chair(b, x + dx, y + dy, props.facing((-dx, -dy)), (54, 72, 106))
        ux, uy = np.sign(dx), np.sign(dy)             # out towards the chair, then a step aside
        add_seat(extras, (x + dx, y + dy, 0.53, props.facing((-dx, -dy))),
                 (x + ux * 0.42 - uy * 0.27, y + uy * 0.42 + ux * 0.27, 0.788))
        props.place_setting(b, x + dx * 0.42, y + dy * 0.42, 0.785, props.facing((-dx, -dy)), (96, 40, 36))
    props.teapot(b, x + 0.1, y + 0.22, 0.785, 2.0, (130, 60, 44))
    props.candle_lamp(b, x - 0.04, y + 0.02, 0.785)
    extras["steam"].append((x + 0.22, y + 0.3, 0.93))

    # Rugs under the tables
    for cx, cy, w, d, colour in ((1.2, -0.55, 2.6, 2.3, (120, 44, 36)), (-2.35, 0.15, 2.75, 1.7, (46, 60, 92))):
        slab(b, "fabric", cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2, 0.0, 0.008, colour, bevel=0.003, grain=False)
        slab(b, "fabric", cx - w / 2 + 0.12, cx + w / 2 - 0.12, cy - d / 2 + 0.12, cy + d / 2 - 0.12, 0.002, 0.011,
             (196, 166, 116), bevel=0.002, grain=False)
        slab(b, "fabric", cx - w / 2 + 0.17, cx + w / 2 - 0.17, cy - d / 2 + 0.17, cy + d / 2 - 0.17, 0.004, 0.013,
             colour, bevel=0.002, grain=False)

    props.pendant(b, -0.55, -0.35, 3.02, radius=0.42, intensity=6.2, reach=7.5)
    props.pendant(b, 0.45, -3.75, 3.02, radius=0.40, intensity=6.0, reach=7.5)
    props.pendant(b, 4.75, -0.75, 2.82, radius=0.32, intensity=3.6, reach=5.5)


# ------------------------------------------------------------- window corner --
def window_corner(b, extras):
    cy, cz, radius = -2.45, 1.98, 1.28
    round_window(b, cy, cz, radius)
    b.light((6.35, cy, cz), (1.0, 0.64, 0.34), 3.4, 5.2, shadow=True)

    # Window seat
    slab(b, "walnut", 6.35, 6.93, cy - 1.3, cy + 1.3, 0.0, 0.40, (190, 160, 145), bevel=0.022)
    slab(b, "hinoki", 6.28, 6.95, cy - 1.36, cy + 1.36, 0.40, 0.46, bevel=0.022)
    for k, (dy, colour) in enumerate(((-0.85, (150, 52, 40)), (-0.15, (52, 68, 100)), (0.55, (172, 128, 58)))):
        b.box("fabric", (6.62, cy + dy, 0.515), (0.5, 0.62, 0.11), colour, bevel=0.05)
        b.box("fabric", (6.82, cy + dy + 0.02, 0.73), (0.16, 0.46, 0.36), colour, bevel=0.075, rot=rot_y(12))
        add_seat(extras, (6.56, cy + dy, 0.57, 90.0), (6.33, cy + dy, 0.463))
    props.bonsai(b, 6.6, cy + 1.05, 0.46, 0.7, (88, 128, 56))
    props.teapot(b, 6.55, cy - 0.5, 0.575, 1.5)

    framed_print(b, "y", -5.2, 1.95, 0.85, 1.05, "print_bamboo")
    framed_print(b, "y", 0.6, 2.05, 0.95, 0.95, "print_sun")
    props.sconce(b, 6.9, -4.35, 2.35, (-1, 0))
    props.sconce(b, 6.9, -0.35, 2.35, (-1, 0))

    props.potted_plant(b, 6.45, 0.75, 0.0, 1.15)
    props.potted_plant(b, 6.4, -5.35, 0.0, 1.0, (130, 70, 48), (96, 150, 70))
    props.andon(b, 6.5, -4.3, 0.0, 0.3, 0.6, 1.3, radius=3.0)


# ------------------------------------------------------------------ entrance --
def torii_gate(b, x, y0, y1):
    """The red gate over the door, with its curtain and two lanterns."""
    middle = (y0 + y1) / 2
    for y in (y0, y1):
        b.cylinder("granite", (x, y, 0.0), 0.2, 0.2, segments=24, bevel=0.035)
        b.cylinder("lacquer", (x, y, 0.19), 0.125, 2.9, top_radius=0.11, segments=28)
        b.cylinder("black_lacquer", (x, y, 0.19), 0.135, 0.2, (36, 28, 24), segments=28)
    slab(b, "lacquer", x - 0.06, x + 0.06, y0 - 0.28, y1 + 0.28, 2.46, 2.64, bevel=0.016)

    def beam(lift, t):
        along = (y0 - 0.55) + (y1 - y0 + 1.1) * t
        return (x, along, lift + 0.2 * np.abs(2 * t - 1) ** 3.0)

    steps = np.linspace(0, 1, 25)
    b.tube("lacquer", [beam(3.02, t) for t in steps], 0.108, segments=14)
    b.tube("black_lacquer", [beam(3.14, t) for t in steps], 0.072, (34, 26, 22), segments=12)
    slab(b, "walnut", x - 0.09, x + 0.09, middle - 0.2, middle + 0.2, 2.62, 2.94, bevel=0.02)

    noren_curtain(b, "y", x, y0 + 0.16, y1 - 0.16, 2.46, 0.62, 4)
    props.chochin(b, x - 0.24, y0 - 0.02, 2.02, radius=0.17, height=0.44, hang_from=2.48, intensity=1.3)
    props.chochin(b, x - 0.24, y1 + 0.02, 2.02, radius=0.17, height=0.44, hang_from=2.48, intensity=1.3)


def entrance(b):
    torii_gate(b, -6.62, -4.2, -1.4)

    # Door mat, bench and umbrella stand
    slab(b, "straw", -6.25, -5.2, -3.5, -2.1, 0.0, 0.02, (220, 196, 140), bevel=0.008)
    slab(b, "fabric", -6.31, -5.14, -3.56, -2.04, 0.0, 0.012, (70, 40, 30), bevel=0.004)
    slab(b, "hinoki", -6.78, -6.22, -5.62, -4.72, 0.40, 0.47, bevel=0.022)
    for y in (-5.54, -4.8):
        slab(b, "walnut", -6.72, -6.28, y - 0.04, y + 0.04, 0.0, 0.40, bevel=0.012)
    b.box("fabric", (-6.5, -5.17, 0.51), (0.46, 0.5, 0.08), (52, 68, 100), bevel=0.038)

    b.cylinder("ceramic", (-6.55, -0.7, 0.0), 0.17, 0.55, (50, 70, 98), top_radius=0.19, segments=26)
    for dx, dy, colour in ((0.05, 0.02, (150, 46, 36)), (-0.06, 0.05, (48, 60, 52)), (0.0, -0.07, (52, 62, 96))):
        b.tube("fabric", [(-6.55 + dx * 0.4, -0.7 + dy * 0.4, 0.25), (-6.55 + dx * 1.8, -0.7 + dy * 1.8, 1.0)],
               [0.02, 0.045], colour, segments=8)
        b.tube("walnut", [(-6.55 + dx * 1.8, -0.7 + dy * 1.8, 1.0), (-6.55 + dx * 2.2, -0.7 + dy * 2.2, 1.14)],
               0.012, segments=6)

    for k, (bx, by, bz) in enumerate(((-6.42, 0.15, 0.0), (-6.42, 1.05, 0.0), (-6.42, 0.6, 0.72))):
        sake_barrel(b, bx, by, bz, ((160, 44, 34), (44, 62, 100), (60, 92, 62))[k])
    props.potted_plant(b, -6.5, 2.55, 0.0, 1.05, (60, 48, 44))
    props.andon(b, -4.95, -5.45, 0.0, 0.3, 0.62, 1.2, radius=3.0)

    # Low fences along the two open edges
    fence(b, "x", -5.93, -6.95, 6.95)
    fence(b, "y", -6.93, -5.93, -4.55)
    fence(b, "y", -6.93, -1.05, 3.15)
    slab(b, "walnut", -6.99, -6.87, 3.2, 6.0, 0.0, 0.92, (175, 146, 132), bevel=0.018)
    slab(b, "hinoki", -7.02, -6.84, 3.18, 6.0, 0.92, 0.98, bevel=0.018)


def welcome_bell(b, extras, x=-5.08, y=-1.72, door=(-5.72, -2.8, 0.02)):
    """A brass bell on a stand beside the door mat: ring it to call a guest in."""
    b.lathe("walnut", [(0, 0), (0.17, 0), (0.17, 0.035), (0.055, 0.09), (0.042, 0.62), (0.175, 0.66),
                       (0.175, 0.71), (0, 0.71)], (x, y, 0), segments=28)
    b.lathe("fabric", [(0, 0.705), (0.15, 0.705), (0.145, 0.73), (0, 0.732)], (x, y, 0), (150, 44, 36), segments=28)
    b.lathe("brass", [(0.128, 0.0), (0.118, 0.022), (0.094, 0.07), (0.082, 0.14), (0.056, 0.182), (0, 0.196)],
            (x, y, 0.732), (236, 194, 112), segments=32)
    b.sphere("brass", (x, y, 0.95), 0.03, (236, 194, 112), segments=14, rings=10)
    b.light((x - 0.1, y - 0.25, 1.25), WARM, 0.6, 1.5)
    extras["bell"] = (x, y, 0.82)
    extras["door"] = door                       # the welcome ring, on the mat


def sake_barrel(b, x, y, z, emblem):
    b.lathe("straw", [(0, 0), (0.37, 0), (0.41, 0.09), (0.445, 0.36), (0.41, 0.62), (0.37, 0.71), (0, 0.71)],
            (x, y, z), (236, 228, 205), segments=36)
    for level, r in ((0.1, 0.415), (0.61, 0.415), (0.17, 0.432), (0.54, 0.432)):
        b.torus("fabric", (x, y, z + level), r, 0.017, (116, 82, 46), segments=36, sides=6)
    b.cylinder("hinoki", (x, y, z + 0.70), 0.355, 0.035, segments=36)
    turn = rot_z(props.facing((-1.0, -1.0)))
    out = turn @ np.array([0.0, 1.0, 0.0])
    centre = np.array([x, y, z + 0.36])
    for r, colour, depth in ((0.19, emblem, 0.442), (0.12, (238, 228, 205), 0.449), (0.065, emblem, 0.456)):
        b.sphere("fabric", centre + out * (depth - 0.012), (r, 0.022, r), colour, segments=28, rings=12, rot=turn)


def fence(b, axis, fixed, a0, a1, height=0.62):
    def box(a_from, a_to, d, z0, z1, material="walnut", colour=(215, 190, 170)):
        if axis == "x":
            slab(b, material, a_from, a_to, fixed - d / 2, fixed + d / 2, z0, z1, colour, bevel=0.01)
        else:
            slab(b, material, fixed - d / 2, fixed + d / 2, a_from, a_to, z0, z1, colour, bevel=0.01)

    posts = max(2, int(round((a1 - a0) / 1.6)) + 1)
    for a in np.linspace(a0, a1, posts):
        box(a - 0.052, a + 0.052, 0.104, 0.0, height + 0.06)
        box(a - 0.068, a + 0.068, 0.136, height + 0.06, height + 0.095, colour=(150, 120, 105))
    box(a0, a1, 0.064, height - 0.08, height - 0.01)
    box(a0, a1, 0.05, 0.13, 0.19)
    for a in np.arange(a0 + 0.2, a1 - 0.1, 0.2):
        box(a - 0.013, a + 0.013, 0.026, 0.19, height - 0.08)


# -------------------------------------------------------------------- garden --
def stone_lantern(b, x, y, z=0.0, s=1.0):
    grey = (200, 194, 180)
    b.cylinder("granite", (x, y, z), 0.24 * s, 0.11 * s, grey, segments=24, bevel=0.03)
    b.cylinder("granite", (x, y, z + 0.1 * s), 0.11 * s, 0.56 * s, grey, top_radius=0.085 * s, segments=20)
    b.cylinder("granite", (x, y, z + 0.66 * s), 0.21 * s, 0.085 * s, grey, segments=24, bevel=0.025)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box("granite", (x + sx * 0.1 * s, y + sy * 0.1 * s, z + 0.86 * s), (0.055 * s, 0.055 * s, 0.23 * s),
                  grey, bevel=0.012)
    b.box("paper_glow", (x, y, z + 0.855 * s), (0.19 * s, 0.19 * s, 0.2 * s), (255, 190, 100), bevel=0.01)
    b.lathe("granite", [(0, 0.97), (0.33, 0.97), (0.36, 1.0), (0.3, 1.04), (0.12, 1.15), (0.05, 1.17), (0, 1.17)],
            (x, y, z), (176, 172, 160), segments=8)
    b.sphere("granite", (x, y, z + 1.22 * s), 0.065 * s, grey, segments=14, rings=10)
    b.light((x, y - 0.22 * s, z + 0.86 * s), WARM, 1.0, 2.4, flicker=0.1)


def garden(b, extras):
    rng = b.rng
    bx0, bx1, by0, by1 = BASE
    px0, px1, py0, py1 = POND

    soil = (178, 190, 150)
    slab(b, "moss", bx0 + 0.1, -7.06, by0 + 0.1, by1 - 0.05, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", -7.06, px0, by0 + 0.1, -6.06, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px1, bx1 - 0.1, by0 + 0.1, -6.06, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px0, px1, by0 + 0.1, py0, -0.40, -0.045, soil, grain=False)
    slab(b, "moss", px0, px1, py1, -6.06, -0.40, -0.045, soil, grain=False)

    # Stone kerb around the diorama
    for y in np.arange(by0 + 0.34, by1 - 0.2, 0.56):
        shade = rng.uniform(150, 205)
        slab(b, "granite", bx0 + 0.005, bx0 + 0.2, y - 0.272, y + 0.272, -0.40, 0.035, (shade,) * 3, bevel=0.03)
    for x in np.arange(bx0 + 0.48, bx1 - 0.2, 0.56):
        shade = rng.uniform(150, 205)
        slab(b, "granite", x - 0.272, x + 0.272, by0 + 0.005, by0 + 0.2, -0.40, 0.035, (shade,) * 3, bevel=0.03)

    # Koi pond
    slab(b, "gravel", px0, px1, py0, py1, -0.40, -0.34, (92, 100, 96), bevel=0.003, grain=False)
    water_z = -0.10
    b.surface("water", lambda u, v: np.stack([px0 + u * (px1 - px0), py0 + v * (py1 - py0),
                                              np.full_like(u, water_z)], 1), 40, 14)
    for t in np.linspace(0, 1, 16):
        x = px0 + t * (px1 - px0)
        for y in (py0 - 0.01, py1 + 0.01):
            props.rock(b, x + rng.uniform(-0.06, 0.06), y, -0.08,
                       (rng.uniform(0.11, 0.17), rng.uniform(0.09, 0.14), rng.uniform(0.08, 0.14)))
    for t in np.linspace(0.12, 0.88, 4):
        y = py0 + t * (py1 - py0)
        for x in (px0, px1):
            props.rock(b, x, y, -0.07, (0.14, 0.17, rng.uniform(0.09, 0.16)))
    for cx, cy, r in ((-1.55, -6.55, 0.14), (-1.75, -6.82, 0.1), (-3.9, -7.0, 0.12)):
        b.sphere("leaf", (cx, cy, water_z + 0.008), (r, r, 0.006), (70, 120, 52), segments=16, rings=4)
    b.sphere("fabric", (-1.55, -6.55, water_z + 0.045), (0.05, 0.05, 0.038), (248, 186, 200), segments=12, rings=8)
    extras["pond"] = POND
    extras["leaves"] = ((4.9, 6.7), (-7.2, -6.3), (1.2, 1.9))
    b.light((-2.8, -6.75, 0.55), (0.45, 0.75, 1.0), 0.6, 2.4)

    # Planting
    front = -6.72
    props.maple(b, 5.75, front, -0.05, 1.05)
    stone_lantern(b, 0.05, -6.72, -0.05, 0.92)
    for x, y, r, colour in ((-6.3, -6.75, 0.34, (92, 134, 58)), (-5.55, -6.95, 0.24, (120, 150, 60)),
                            (1.05, -6.9, 0.3, (80, 124, 56)), (1.65, -6.6, 0.2, (138, 158, 66)),
                            (3.35, -6.8, 0.36, (92, 134, 58)), (4.1, -6.6, 0.22, (178, 110, 52)),
                            (7.0, -6.75, 0.25, (80, 124, 56)), (-7.75, -5.75, 0.36, (80, 124, 56)),
                            (-7.8, -4.8, 0.26, (138, 158, 66)), (-7.7, -0.75, 0.33, (92, 134, 58)),
                            (-7.85, 0.6, 0.42, (80, 124, 56)), (-7.7, 1.75, 0.28, (178, 110, 52)),
                            (-7.8, 3.6, 0.34, (92, 134, 58))):
        props.bush(b, x, y, -0.09, r, colour, int(1400 * r))
    props.bamboo_cluster(b, -7.75, 5.05, -0.05, 9, 3.6, 0.4)
    props.bamboo_cluster(b, 7.0 - 0.05, -7.05, -0.05, 4, 2.0, 0.2)
    for _ in range(26):
        x, y = rng.uniform(bx0 + 0.35, -7.25), rng.uniform(by0 + 0.3, by1 - 0.3)
        if -4.4 < y < -1.3:
            continue
        props.moss_mound(b, x, y, -0.07, (rng.uniform(0.14, 0.34), rng.uniform(0.14, 0.3), rng.uniform(0.05, 0.11)))
    for _ in range(30):
        x, y = rng.uniform(-7.2, bx1 - 0.35), rng.uniform(by0 + 0.3, -6.22)
        if px0 - 0.2 < x < px1 + 0.2:
            continue
        props.moss_mound(b, x, y, -0.07, (rng.uniform(0.14, 0.3), rng.uniform(0.1, 0.2), rng.uniform(0.04, 0.1)))
    for _ in range(170):
        if rng.random() < 0.5:
            x, y = rng.uniform(bx0 + 0.3, -7.2), rng.uniform(by0 + 0.3, by1 - 0.3)
        else:
            x, y = rng.uniform(-7.2, bx1 - 0.3), rng.uniform(by0 + 0.3, -6.2)
        if px0 - 0.15 < x < px1 + 0.15 and y < -6.0 or (x < -7 and -3.6 < y < -2.0):
            continue
        b.grass((x, y, -0.05), 0.09, int(rng.integers(7, 16)), rng.uniform(0.08, 0.2))
    for x, y, r in ((-7.45, -6.95, 0.22), (-6.85, -7.15, 0.13), (2.6, -7.1, 0.24), (2.95, -6.9, 0.13),
                    (4.7, -7.0, 0.2), (-7.6, 2.55, 0.25), (-7.35, 2.9, 0.14), (-7.6, -1.35, 0.17)):
        props.rock(b, x, y, 0.0, (r, r * 0.85, r * 0.7))
    for x, y in ((-7.45, -2.5), (-8.1, -2.95), (-7.55, -3.3), (-8.2, -2.15)):
        b.sphere("granite", (x, y, -0.035), (0.31, 0.27, 0.055), (206, 200, 186), segments=22, rings=8, lumps=0.2)

    # Square lanterns, as in a night garden
    for x, y, strong in ((-7.82, -6.82, True), (6.62, -6.82, True)):
        props.andon(b, x, y, -0.05, 0.42, 0.86, 2.6, shadow=strong, radius=4.6)
    for x, y in ((-7.78, -4.35), (-7.78, -1.6), (-7.78, 2.9), (-7.78, 6.02), (-5.0, -6.85), (2.2, -6.72)):
        props.andon(b, x, y, -0.05, 0.3, 0.62, 1.4, radius=3.0)

    extras["fireflies"] = [((bx0 + 0.3, -7.1), (by0 + 0.5, 4.5), (0.15, 1.3), 10),
                           ((-6.8, 6.8), (by0 + 0.3, -6.2), (0.15, 1.2), 12)]


# ------------------------------------------------------------------ assembly --
VIEWS = {
    "Overview": dict(target=(-0.55, -0.55, 0.75), yaw=45.0, pitch=34.0, distance=58.0),
    "Kitchen": dict(target=(-2.7, 4.0, 1.35), yaw=30.0, pitch=30.0, distance=26.0),
    "Tatami room": dict(target=(3.9, 3.2, 1.0), yaw=48.0, pitch=33.0, distance=25.0),
    "Window seat": dict(target=(4.6, -1.6, 1.2), yaw=66.0, pitch=24.0, distance=25.0),
    "Garden": dict(target=(-3.6, -5.4, 0.3), yaw=36.0, pitch=38.0, distance=24.0),
}


def dining_details(b):
    """Floor lanterns, a tea sideboard and a raked rock garden."""
    for x, y in ((-0.1, -2.05), (3.35, 0.95), (-3.95, -1.25)):
        props.andon(b, x, y, 0.0, 0.28, 0.56, 0.85, radius=2.6)

    # Tea sideboard by the front rail
    slab(b, "walnut", -3.35, -1.85, -5.76, -5.32, 0.08, 0.62, (175, 146, 132), bevel=0.018)
    slab(b, "hinoki", -3.42, -1.78, -5.80, -5.28, 0.62, 0.68, bevel=0.018)
    for x in (-3.27, -1.93):
        for y in (-5.7, -5.38):
            b.box("walnut", (x, y, 0.04), (0.07, 0.07, 0.08), bevel=0.01)
    for x in (-2.98, -2.22):
        slab(b, "walnut", x - 0.33, x + 0.33, -5.33, -5.29, 0.15, 0.55, (200, 170, 150), bevel=0.01)
        b.sphere("brass", (x, -5.27, 0.36), 0.02, (222, 180, 110), segments=10, rings=8)
    props.teapot(b, -3.0, -5.54, 0.68, 0.6, (130, 60, 44))
    for k, x in enumerate((-2.72, -2.6, -2.66)):
        props.cup(b, x, -5.56 + 0.09 * (k % 2), 0.68, (214, 204, 184), tea=False)
    props.bonsai(b, -2.1, -5.54, 0.68, 0.62, (78, 120, 54))

    # Raked sand garden in the front corner
    x0, x1, y0, y1 = 3.75, 5.95, -5.72, -4.72
    slab(b, "plaster", x0, x1, y0, y1, 0.0, 0.045, (240, 226, 196), bevel=0.004, grain=False)
    for a0, a1, c0, c1 in ((x0 - 0.08, x1 + 0.08, y0 - 0.08, y0), (x0 - 0.08, x1 + 0.08, y1, y1 + 0.08),
                           (x0 - 0.08, x0, y0, y1), (x1, x1 + 0.08, y0, y1)):
        slab(b, "walnut", a0, a1, c0, c1, 0.0, 0.11, (170, 142, 128), bevel=0.016)
    stones = ((4.35, -5.2, 0.17), (4.68, -5.36, 0.09), (5.45, -5.12, 0.12))
    for offset in np.arange(y0 + 0.07, y1 - 0.02, 0.085):
        points = []
        for x in np.linspace(x0 + 0.02, x1 - 0.02, 60):
            y = offset + 0.018 * np.sin(x * 5.2)
            for sx, sy, r in stones:          # lines bend around the stones
                reach = r * 2.1
                d = np.hypot(x - sx, y - sy)
                if d < reach:
                    y += np.sign(y - sy + 1e-6) * (reach - d) * 0.55
            points.append((x, float(np.clip(y, y0 + 0.02, y1 - 0.02)), 0.045))
        b.tube("plaster", points, 0.016, (246, 234, 204), segments=6, caps=False)
    for sx, sy, r in stones:
        props.moss_mound(b, sx, sy, 0.04, (r * 1.45, r * 1.3, r * 0.35))
        props.rock(b, sx, sy, 0.04 + r * 0.45, (r, r * 0.82, r * 0.78), (150, 146, 138))


def build():
    """Return (builder, extras) describing the whole restaurant."""
    b = Builder(seed=7)
    extras = new_extras(VIEWS)
    plinth(b)
    floors(b)
    walls(b)
    kitchen(b, extras)
    tatami_room(b, extras)
    dining(b, extras)
    dining_details(b)
    window_corner(b, extras)
    entrance(b)
    welcome_bell(b, extras)
    garden(b, extras)
    return b, extras
