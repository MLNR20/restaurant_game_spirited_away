"""The things that move: steam, fireflies, koi and falling maple leaves."""

import numpy as np
from panda3d.core import CardMaker, ColorBlendAttrib, LColor, TransparencyAttrib

from .mesh import Builder
from .renderer import MASK_LAMP, MASK_SUN, make_geom_node, make_shader

STEAM_PUFFS = 12
STEAM_LIFE = 2.6

# Ordinary blending for colour but "over" for alpha, so that a soft sprite does not
# leave a see-through patch: the last pass reads alpha to show the backdrop.
OVER = ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha,
                             ColorBlendAttrib.O_one_minus_incoming_alpha, ColorBlendAttrib.M_add,
                             ColorBlendAttrib.O_one, ColorBlendAttrib.O_one_minus_incoming_alpha, LColor(0, 0, 0, 0))


class Effects:
    def __init__(self, renderer, extras):
        self.renderer = renderer
        self.root = renderer.base.render.attach_new_node("effects")
        self.root.hide(MASK_SUN | MASK_LAMP)
        self.rng = np.random.default_rng(99)
        self._card = CardMaker("puff")
        self._card.set_frame(-0.5, 0.5, -0.5, 0.5)
        self._sprite_shader = make_shader("quad.vert", "particle.frag")

        self.steam = [(origin, (i + self.rng.random()) / STEAM_PUFFS, self.rng.uniform(0, 6.28), self._sprite())
                      for origin in extras["steam"] for i in range(STEAM_PUFFS)]

        self.fireflies = []
        for (x0, x1), (y0, y1), (z0, z1), count in extras["fireflies"]:
            for _ in range(count):
                home = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1), self.rng.uniform(z0, z1)])
                self.fireflies.append((home, self.rng.uniform(0, 6.28, 4), self._sprite(glow=True)))

        self.koi = self._make_koi(extras["pond"]) if extras["pond"] else []
        self.leaves = self._make_leaves(extras["leaves"]) if extras["leaves"] else []
        self.update(0.0)

    def destroy(self):
        self.root.remove_node()

    def _sprite(self, glow=False):
        node = self.root.attach_new_node(self._card.generate())
        node.set_shader(self._sprite_shader)
        node.set_billboard_point_eye()
        node.set_depth_write(False)
        node.set_bin("transparent", 10)
        node.set_transparency(TransparencyAttrib.M_alpha)
        if glow:
            node.set_attrib(ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha,
                                                  ColorBlendAttrib.O_one))
        else:
            node.set_attrib(OVER)
        return node

    def _model(self, builder, name):
        holder = self.root.attach_new_node(name)
        for (material, _), group in builder.groups.items():
            part = holder.attach_new_node(make_geom_node(name, group))
            self.renderer.apply_material(part, material)
        return holder

    def _make_koi(self, pond):
        x0, x1, y0, y1 = pond
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) / 2 - 0.35, (y1 - y0) / 2 - 0.22
        koi = []
        colours = [((246, 238, 224), (232, 92, 30)), ((240, 130, 40), (250, 240, 226)),
                   ((250, 244, 232), (196, 40, 28)), ((236, 172, 60), (60, 44, 38)),
                   ((248, 242, 232), (232, 92, 30))]
        for i, (body, spot) in enumerate(colours):
            b = Builder(seed=100 + i)
            b.sphere("ceramic", (0, 0, 0), (0.15, 0.047, 0.036), body, segments=18, rings=10)
            b.sphere("ceramic", (0.05, 0.0, 0.016), (0.055, 0.034, 0.024), spot, segments=12, rings=8)
            b.sphere("ceramic", (-0.045, 0.006, 0.017), (0.045, 0.03, 0.022), spot, segments=12, rings=8)
            for side in (-1, 1):
                b.sphere("black_lacquer", (0.112, side * 0.03, 0.012), 0.008, (16, 14, 12), segments=8, rings=6)
                b.sphere("cloth_sheet", (0.04, side * 0.055, -0.01), (0.035, 0.028, 0.004), body,
                         segments=10, rings=4)
            fish = self._model(b, f"koi{i}")
            tail_builder = Builder(seed=200 + i)
            tail_builder.add("cloth_sheet", [(0, 0, 0), (-0.11, 0.05, 0), (-0.075, 0, 0), (-0.11, -0.05, 0)],
                             np.tile((0, 0, 1.0), (4, 1)), [(0, 0), (1, 1), (1, 0.5), (1, 0)],
                             [(0, 1, 2), (0, 2, 3)], spot, fix_winding=False)
            tail = self._model(tail_builder, f"koi-tail{i}")
            tail.reparent_to(fish)
            tail.set_pos(-0.135, 0, 0)
            path = (cx, cy, rx * self.rng.uniform(0.45, 1.0), ry * self.rng.uniform(0.4, 1.0),
                    self.rng.uniform(0.22, 0.4) * (1 if i % 2 else -1), self.rng.uniform(0, 6.28),
                    -0.17 - 0.025 * i)
            koi.append((fish, tail, path))
        return koi

    def _make_leaves(self, area):
        leaves = []
        for i in range(18):
            b = Builder(seed=300 + i)
            colour = ((204, 70, 40), (224, 120, 44), (176, 44, 34))[i % 3]
            b.add("leaf", [(-0.04, 0, 0), (0, 0.022, 0.004), (0.04, 0, 0), (0, -0.022, 0.004)],
                  np.tile((0, 0, 1.0), (4, 1)), [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)],
                  [(0, 1, 2), (0, 2, 3)], colour, fix_winding=False)
            node = self._model(b, f"leaf{i}")
            start = tuple(self.rng.uniform(low, high) for low, high in area)     # under the maple
            leaves.append((node, start, self.rng.random(), self.rng.uniform(0, 6.28)))
        return leaves

    def update(self, time):
        for origin, offset, phase, node in self.steam:
            age = (time / STEAM_LIFE + offset) % 1.0
            sway = 0.09 * age
            node.set_pos(origin[0] + np.sin(phase + time * 1.3 + age * 4) * sway,
                         origin[1] + np.cos(phase + time * 1.1 + age * 3) * sway,
                         origin[2] + age * 0.62)
            node.set_scale(0.09 + age * 0.26)
            alpha = np.sin(np.pi * min(1.0, age * 1.15)) * (1 - age) * 0.42
            node.set_color_scale(LColor(0.95, 0.90, 0.84, max(0.0, alpha)))

        for home, (p0, p1, p2, p3), node in self.fireflies:
            node.set_pos(home[0] + np.sin(time * 0.43 + p0) * 0.35 + np.sin(time * 1.1 + p1) * 0.08,
                         home[1] + np.cos(time * 0.37 + p1) * 0.35,
                         home[2] + np.sin(time * 0.61 + p2) * 0.16)
            blink = max(0.0, np.sin(time * 1.4 + p3)) ** 2
            node.set_scale(0.085)
            node.set_color_scale(LColor(3.2, 2.7, 0.8, blink))

        for fish, tail, (cx, cy, rx, ry, speed, phase, depth) in self.koi:
            a = time * speed + phase
            fish.set_pos(cx + np.cos(a) * rx, cy + np.sin(a) * ry, depth)
            dx, dy = -np.sin(a) * rx * speed, np.cos(a) * ry * speed
            wag = np.sin(time * 6.0 + phase * 3)
            fish.set_h(np.degrees(np.arctan2(dy, dx)) + wag * 5)
            tail.set_h(wag * 24)

        for node, (x, y, z), offset, phase in self.leaves:
            fall = (time * 0.11 + offset) % 1.0
            node.set_pos(x - fall * 0.45 + np.sin(time * 1.7 + phase) * 0.12,
                         y + np.cos(time * 1.3 + phase) * 0.1,
                         z - fall * (z + 0.02))
            node.set_hpr(time * 40 + phase * 57, np.sin(time * 2.2 + phase) * 45, np.cos(time * 1.8 + phase) * 35)
