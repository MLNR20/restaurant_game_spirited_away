"""Chef Kitsu, the fox behind the sushi bar: the model and his work.

He stands at one of three stations. When an order needs another one he vanishes in
a puff of smoke and reappears there. Sushi is chopped, soup is ladled, drinks are
shaken.
"""

import numpy as np
from panda3d.core import NodePath

from .mesh import Builder, rot_x, rot_y
from .spirits import INK, _eyes, _front

COOK_TIME = {"sushi": 2.4, "miso": 2.1, "drink": 1.8}
WARP_TIME = 0.3
CLINKS = (0.12, 0.5, 0.82, 1.2, 1.62)   # when the glasses chink while he makes a drink (seconds)
FACING = 180.0                          # towards his customers (-y)
SHOULDER = (0.2, 0.0, 1.38)
PAW = (-0.025, 0.39, -0.17)             # from the right shoulder
EYE_HEIGHT = 1.79
HEIGHT = 2.26
FUR, DARK_FUR, CREAM = (214, 96, 34), (96, 46, 26), (255, 243, 226)
WHITE_CLOTH, INDIGO, RED = (248, 244, 234), (40, 58, 116), (202, 46, 38)


def body_model():
    """Everything that does not move by itself."""
    b = Builder(seed=31)
    for side in (-1, 1):
        b.tube("fabric", [(side * 0.1, -0.01, 0.06), (side * 0.105, 0.0, 0.45), (side * 0.095, 0.0, 0.78)],
               [0.07, 0.084, 0.102], (48, 54, 82), segments=14)
        b.sphere("fabric", (side * 0.108, 0.05, 0.045), (0.085, 0.132, 0.05), DARK_FUR, segments=16, rings=8)

    profile = [(0, 0.7), (0.165, 0.72), (0.2, 0.86), (0.19, 1.02), (0.215, 1.2), (0.228, 1.34), (0.188, 1.45),
               (0.095, 1.52), (0, 1.53)]
    deep = 0.8
    b.lathe("fabric", profile, colour=WHITE_CLOTH, segments=40, scale=(1.0, deep))

    def radius(z):
        return np.interp(z, [p[1] for p in profile], [p[0] for p in profile])

    def on_coat(degrees, z, out=0.0):
        a = np.radians(degrees)
        return ((radius(z) + out) * np.cos(a), (radius(z) + out) * np.sin(a) * deep, z)

    for degrees in (68, 112):                                               # the double-breasted front
        b.tube("fabric", [on_coat(degrees, z, 0.006) for z in np.linspace(1.44, 1.06, 8)], 0.0085, INDIGO,
               segments=6)
    for degrees in (78, 102):
        for z in (1.34, 1.23, 1.12):
            b.sphere("brass", on_coat(degrees, z, 0.01), 0.018, (240, 198, 118), segments=10, rings=8)

    around = np.linspace(0.0, 2 * np.pi, 41)                                # neckerchief
    b.tube("fabric", np.stack([np.cos(around) * 0.11, np.sin(around) * 0.095, np.full_like(around, 1.51)], 1),
           0.042, RED, segments=10, caps=False)
    b.sphere("fabric", (0, 0.125, 1.475), (0.046, 0.036, 0.04), RED, segments=12, rings=8)
    for side in (-1, 1):
        b.tube("fabric", [(side * 0.01, 0.14, 1.46), (side * 0.055, 0.185, 1.35)], [0.028, 0.01], RED, segments=8)

    def apron(u, v):
        angle = np.radians(32 + u * 116)
        z = 0.42 + v * 0.62
        r = np.maximum(radius(z), 0.205 + 0.04 * np.maximum(0.0, 0.86 - z) / 0.44) + 0.022
        return np.stack([np.cos(angle) * r, np.sin(angle) * r * max(deep, 0.86), np.full_like(angle, z)], 1)

    b.surface("cloth_sheet", apron, 20, 14, INDIGO)
    waist = radius(1.04) + 0.028
    b.tube("fabric", np.stack([np.cos(around) * waist, np.sin(around) * waist * 0.86, np.full_like(around, 1.04)], 1),
           0.022, (28, 40, 84), segments=8, caps=False)
    b.torus("fabric", (0, 0.213, 0.82), 0.052, 0.008, (240, 236, 224), segments=28, rot=rot_x(90))  # his crest
    b.sphere("fabric", (0, 0.213, 0.82), (0.026, 0.008, 0.014), (240, 236, 224), segments=10, rings=6)

    head, lift = (0.235, 0.2, 0.19), 1.76
    b.sphere("fabric", (0, 0.02, lift), head, FUR, segments=36, rings=24)

    def face(x, z):
        return 0.02 + _front(x, z, lift, head)

    for side in (-1, 1):
        b.sphere("fabric", (side * 0.128, 0.1, 1.69), (0.115, 0.078, 0.078), CREAM, segments=18, rings=12)
        b.cylinder("fabric", (side * 0.2, 0.05, 1.685), 0.052, 0.11, CREAM, top_radius=0.003, segments=12,
                   rot=rot_y(105 * side))                                   # cheek tufts
        b.cylinder("fabric", (side * 0.162, -0.005, 1.872), 0.096, 0.235, FUR, top_radius=0.01, segments=20,
                   rot=rot_y(24 * side))                                    # ears
        b.cylinder("fabric", (side * 0.165, 0.04, 1.89), 0.055, 0.165, (126, 56, 46), top_radius=0.004,
                   segments=14, rot=rot_y(24 * side))
        b.cylinder("fabric", (side * 0.232, -0.005, 2.028), 0.037, 0.072, DARK_FUR, top_radius=0.004,
                   segments=14, rot=rot_y(24 * side))
        brow = [(side * x, face(x, z) + 0.005, z) for x, z in ((0.048, 1.866), (0.092, 1.876), (0.136, 1.853))]
        b.tube("fabric", brow, 0.0075, (146, 66, 28), segments=6)
        for k in (-1, 0, 1):
            b.tube("ceramic", [(side * 0.045, 0.272, 1.712 + k * 0.012), (side * 0.215, 0.25, 1.716 + k * 0.048)],
                   [0.0038, 0.0012], (255, 250, 240), segments=5)
    b.cylinder("fabric", (0, 0.14, 1.715), 0.092, 0.17, CREAM, top_radius=0.032, segments=22, rot=rot_x(-90))
    b.cylinder("fabric", (0, 0.135, 1.746), 0.062, 0.165, FUR, top_radius=0.02, segments=18, rot=rot_x(-86))
    b.sphere("black_lacquer", (0, 0.314, 1.722), (0.031, 0.022, 0.025), INK, segments=14, rings=10)
    b.tube("black_lacquer", [(t * 0.032, 0.296 - 0.012 * t * t, 1.678 + 0.016 * t * t)
                             for t in np.linspace(-1, 1, 7)], 0.0055, INK, segments=6)

    b.cylinder("cloth_sheet", (0, -0.008, 1.915), 0.13, 0.105, (252, 250, 244), segments=32)    # his tall hat
    b.lathe("fabric", [(0, 2.012), (0.126, 2.014), (0.17, 2.065), (0.192, 2.13), (0.178, 2.19), (0.128, 2.235),
                       (0.058, 2.255), (0, 2.258)], (0, -0.008, 0), (252, 250, 244), segments=36)
    for k in range(7):
        a = k * 2 * np.pi / 7
        b.sphere("fabric", (np.cos(a) * 0.112, -0.008 + np.sin(a) * 0.112, 2.158), 0.082, (252, 250, 244),
                 segments=16, rings=10)
    return b


def eyes_model():
    head, lift = (0.235, 0.2, 0.19), 1.76
    return _eyes(0.086, 0.02 + _front(0.086, EYE_HEIGHT, lift, head) - 0.001, size=0.029, tall=1.2)


def tail_model():
    """Built from its root, so that it can sway."""
    b = Builder(seed=32)
    b.tube("fabric", [(0, 0, 0), (0.05, -0.2, -0.04), (0.17, -0.35, 0.1), (0.29, -0.38, 0.34), (0.32, -0.32, 0.56)],
           [0.06, 0.132, 0.17, 0.142, 0.072], FUR, segments=20)
    b.sphere("fabric", (0.323, -0.303, 0.615), (0.076, 0.076, 0.115), CREAM, segments=18, rings=12, rot=rot_x(-22))
    return b


def arm_model(side):
    """Built from the shoulder; `side` is -1 for his left arm and 1 for his right."""
    b = Builder(seed=33)
    b.tube("fabric", [(0, 0, 0), (side * 0.1, 0.1, -0.15), (side * 0.06, 0.21, -0.19)], [0.086, 0.072, 0.064],
           WHITE_CLOTH, segments=14)
    b.tube("fabric", [(side * 0.062, 0.2, -0.19), (side * 0.04, 0.25, -0.19)], [0.07, 0.07], INDIGO, segments=14)
    b.tube("fabric", [(side * 0.042, 0.245, -0.19), (side * PAW[0], 0.37, -0.17)], [0.05, 0.042], FUR, segments=12)
    paw = (side * PAW[0], PAW[1], PAW[2])
    b.sphere("fabric", paw, (0.056, 0.066, 0.046), DARK_FUR, segments=14, rings=10)
    for k in (-1, 0, 1):
        b.sphere("fabric", (paw[0] + k * 0.028, paw[1] + 0.056, paw[2] - 0.006), 0.019, DARK_FUR,
                 segments=8, rings=6)
    return b


def knife_model():
    """Held in the right paw while he makes sushi."""
    b = Builder(seed=34)
    x, y, z = PAW
    b.box("metal", (x, y + 0.14, z - 0.008), (0.012, 0.2, 0.05), (222, 228, 238), bevel=0.004)
    b.box("walnut", (x, y + 0.02, z), (0.026, 0.1, 0.032), bevel=0.008)
    return b


def ladle_model():
    """In the right paw while he serves soup."""
    b = Builder(seed=36)
    x, y, z = PAW
    b.tube("walnut", [(x, y - 0.06, z + 0.07), (x, y + 0.02, z + 0.01), (x - 0.02, y + 0.085, z - 0.075)],
           [0.012, 0.012, 0.01], segments=8)
    b.sphere("metal", (x - 0.022, y + 0.092, z - 0.092), (0.042, 0.042, 0.028), (196, 124, 80), segments=16,
             rings=8)
    return b


def shaker_model():
    """Held between both paws while he makes a drink."""
    b = Builder(seed=35)
    b.lathe("metal", [(0, -0.12), (0.048, -0.12), (0.066, 0.05), (0.052, 0.085), (0.03, 0.125), (0, 0.125)],
            colour=(226, 230, 238), segments=24)
    b.torus("brass", (0, 0, 0.05), 0.067, 0.008, (240, 198, 118), segments=24)
    return b


class Chef:
    def __init__(self, stations, parent, build, poof, sound):
        """`build(builder, node)` puts a model on screen; `poof(point, size)` makes smoke;
        `sound(name)` plays an effect."""
        self.stations = stations                    # kind -> (x, y)
        self.poof, self.sound = poof, sound
        self.clinked = 0
        self.root = parent.attach_new_node("chef")
        build(body_model(), self.root)
        self.eyes = self.root.attach_new_node("eyes")
        self.eyes.set_z(EYE_HEIGHT)
        build(eyes_model(), self.eyes)
        self.tail = self.root.attach_new_node("tail")
        self.tail.set_pos(0.0, -0.15, 0.86)
        build(tail_model(), self.tail)
        self.arms = {}
        for side in (-1, 1):
            arm = self.root.attach_new_node("arm")
            arm.set_pos(side * SHOULDER[0], SHOULDER[1], SHOULDER[2])
            build(arm_model(side), arm)
            self.arms[side] = arm
        self.knife = self.arms[1].attach_new_node("knife")
        build(knife_model(), self.knife)
        self.knife.hide()
        self.ladle = self.arms[1].attach_new_node("ladle")
        build(ladle_model(), self.ladle)
        self.ladle.hide()
        self.shaker = self.root.attach_new_node("shaker")
        build(shaker_model(), self.shaker)
        self.shaker.hide()

        self.at = "sushi"                           # the station he is at
        self.kind = None                            # what he is making
        self.state = "idle"
        self.since = 0.0
        self.progress = 0.0
        self.arrived = -10.0
        self.next_blink = 2.0
        self.root.set_pos(*self.stations[self.at], 0.0)
        self.root.set_h(FACING)

    @property
    def position(self):
        x, y = self.stations[self.at]
        return x, y, 0.0

    @property
    def done(self):
        """How far through the current dish he is (0 to 1), or None when he is not cooking."""
        return None if self.state != "cooking" else self.progress

    def start(self, kind, now):
        """Make one `kind`, teleporting to its station first if need be."""
        self.kind = kind
        self.since = now
        self.clinked = 0
        if kind == self.at:
            self.state = "cooking"
        else:
            self.state = "leaving"
            self.poof(self._middle(), 1.1)

    def stop(self):
        self.state, self.kind = "idle", None
        self._rest()

    def reset(self):
        """Back at the sushi board with nothing to do."""
        self.stop()
        self.at, self.arrived = "sushi", -10.0
        self.root.set_pos(*self.stations[self.at], 0.0)

    def _middle(self):
        x, y = self.stations[self.at]
        return x, y, 1.6

    def update(self, now, viewer_yaw):
        """Advance. Returns the kind of dish he has just finished, or None."""
        finished = None
        squash = 1.0 - 0.3 * np.exp(-7.0 * (now - self.arrived)) * np.cos(18.0 * (now - self.arrived))
        size = (1.0 / np.sqrt(squash), 1.0 / np.sqrt(squash), squash * (1.0 + 0.008 * np.sin(2.1 * now)))
        self.progress = 0.0

        if self.state == "leaving":                 # shrinking away in the smoke
            k = min(1.0, (now - self.since) / (WARP_TIME * 0.45))
            size = (1.0 - 0.9 * k, 1.0 - 0.9 * k, 1.0 + 0.35 * k)
            if now - self.since >= WARP_TIME:
                self.at, self.state = self.kind, "cooking"
                self.since = self.arrived = now
                self.root.set_pos(*self.stations[self.at], 0.0)
                self.poof(self._middle(), 1.1)
                size = (0.1, 0.1, 1.3)

        swing = 16.0
        if self.state == "cooking":
            swing = 6.0
            age = now - self.since
            self.progress = min(1.0, age / COOK_TIME[self.kind])
            self._cook(age)
            if age >= COOK_TIME[self.kind]:
                finished = self.kind
                self.stop()
        elif self.state == "idle":
            self._rest()

        turn = (viewer_yaw - FACING + 180.0) % 360.0 - 180.0
        most = 14.0 if self.state == "cooking" else 34.0
        self.root.set_h(FACING + float(np.clip(turn, -most, most)))
        self.root.set_scale(*size)
        self.tail.set_h(swing * np.sin(1.4 * now))
        if now > self.next_blink + 0.14:
            self.next_blink = now + 2.0 + 3.0 * abs(np.sin(now * 7.3))
        self.eyes.set_sz(0.14 if now > self.next_blink else 1.0)
        return finished

    def _rest(self):
        self.knife.hide()
        self.ladle.hide()
        self.shaker.hide()
        for arm in self.arms.values():
            arm.set_hpr(0.0, 0.0, 0.0)

    def _cook(self, age):
        for tool, kind in ((self.knife, "sushi"), (self.ladle, "miso"), (self.shaker, "drink")):
            tool.show() if self.kind == kind else tool.hide()
        if self.kind == "sushi":                    # quick strokes with the knife, a steadying left paw
            self.arms[1].set_hpr(8.0, 17.0 * max(0.0, np.sin(age * 15.0)), 0.0)
            self.arms[-1].set_hpr(-13.0, 3.0 * np.sin(age * 7.5), 0.0)
        elif self.kind == "miso":                   # round and round the pot with the ladle
            self.arms[1].set_hpr(20.0 + 9.0 * np.cos(age * 7.0), 17.0 + 5.0 * np.sin(age * 7.0), 0.0)
            self.arms[-1].set_hpr(-16.0, 8.0, 0.0)
        else:                                       # both paws round the shaker
            while self.clinked < len(CLINKS) and age >= CLINKS[self.clinked]:
                self.sound(f"clink{self.clinked % 3}")
                self.clinked += 1
            pitch = 20.0 + 9.0 * np.sin(age * 21.0)
            for side, arm in self.arms.items():
                arm.set_hpr(23.0 * side, pitch, 0.0)
            a = np.radians(pitch)
            reach, drop = PAW[1], PAW[2]
            self.shaker.set_pos(0.0, reach * np.cos(a) - drop * np.sin(a) - 0.015,
                                SHOULDER[2] + reach * np.sin(a) + drop * np.cos(a))
            self.shaker.set_r(10.0 * np.sin(age * 10.5))
