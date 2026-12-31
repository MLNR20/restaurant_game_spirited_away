"""What a guest can order. Each dish stands on z = 0, the top of the counter."""

from .mesh import Builder, rot_x, rot_z

DRINK_COLOURS = ((132, 180, 66), (240, 156, 44), (86, 158, 226), (214, 70, 100))


def sushi():
    """Three pieces of nigiri on a wooden stand."""
    b = Builder(seed=21)
    b.box("hinoki", (0, 0, 0.036), (0.32, 0.17, 0.022), bevel=0.007)
    for x in (-0.11, 0.11):
        b.box("walnut", (x, 0, 0.013), (0.03, 0.15, 0.025), bevel=0.005)
    for x, topping in ((-0.082, (240, 118, 62)), (0.002, (188, 36, 48)), (0.086, (250, 208, 88))):
        b.sphere("fabric", (x, 0, 0.068), (0.033, 0.058, 0.027), (252, 247, 232), segments=16, rings=8, lumps=0.07)
        b.box("ceramic", (x, 0.002, 0.098), (0.064, 0.126, 0.024), topping, bevel=0.012)
    for y in (-0.034, 0.002, 0.038):          # the pale lines on the salmon
        b.box("ceramic", (-0.082, y, 0.1105), (0.05, 0.007, 0.002), (255, 202, 168), bevel=0.001, rot=rot_z(24))
    b.sphere("fabric", (0.138, -0.052, 0.058), (0.018, 0.019, 0.014), (136, 196, 72), segments=10, rings=6,
             lumps=0.2)
    b.sphere("fabric", (0.138, 0.044, 0.055), (0.019, 0.027, 0.012), (250, 172, 172), segments=10, rings=6,
             lumps=0.2)
    return b


def drink(colour):
    """A tall cold glass with ice, a straw and a slice of yuzu."""
    b = Builder(seed=22)
    b.cylinder("walnut", (0, 0, 0), 0.098, 0.016, (196, 156, 124), segments=28)
    b.lathe("ceramic", [(0, 0.016), (0.052, 0.016), (0.062, 0.036), (0.077, 0.21)], colour=colour, segments=28)
    b.lathe("ceramic", [(0.077, 0.21), (0.087, 0.248), (0.081, 0.251), (0.072, 0.222), (0, 0.22)],
            colour=(232, 246, 250), segments=28)
    for x, y, turn in ((-0.022, 0.012, 20), (0.026, -0.018, 52), (0.012, 0.034, -15)):
        b.box("ceramic", (x, y, 0.232), (0.036, 0.036, 0.026), (236, 250, 255), bevel=0.008, rot=rot_z(turn))
    b.tube("fabric", [(0.004, 0.0, 0.19), (0.04, -0.018, 0.345), (0.092, -0.036, 0.366)], 0.0115,
           (220, 44, 46), segments=10)
    b.torus("ceramic", (-0.078, 0.008, 0.256), 0.027, 0.01, (252, 214, 56), segments=20, rot=rot_x(90))
    return b
