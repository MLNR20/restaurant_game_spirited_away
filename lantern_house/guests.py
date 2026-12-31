"""Spirit guests: called in at the door, poofed into a seat, then ordering.

Ring for a guest (the button, the bell by the door, or G). It pops up on the
welcome ring, vanishes in a puff of smoke, lands in a free seat and orders sushi
or a drink. The dish poofs onto the counter with a white outline, which turns
green when you click the dish. A thought cloud over the guest shows the order.
"""

import numpy as np
from direct.gui.DirectGui import DGG, DirectButton
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.DirectObject import DirectObject
from panda3d.core import (CardMaker, ColorBlendAttrib, CullFaceAttrib, LColor, NodePath, Point2, Point3, TextNode,
                          TransparencyAttrib)
from PIL import Image, ImageDraw

from . import dishes, spirits
from .effects import OVER
from .mesh import Group
from .renderer import MASK_LAMP, MASK_MIRROR, MASK_SUN, make_geom_node, make_shader, make_texture

WARP = 0.65             # seconds after ringing: gone from the door, landed in a seat
ORDER = 1.6             # seconds after ringing: says what it would like
MAX_TURN = 70.0         # how far a guest twists round from its table to look at you
DISH_SCALE = 1.1
OUTLINE_IDLE = LColor(1.8, 1.8, 1.75, 1.0)
OUTLINE_PICKED = LColor(0.015, 1.15, 0.07, 1.0)
INK = (0.20, 0.13, 0.09, 1.0)
FADED = (0.17, 0.11, 0.075, 1.0)
ADD = ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha, ColorBlendAttrib.O_one)
WANTS = {"sushi": "sushi", "drink": "a drink"}


def ease_out_back(k):
    """0 to 1 with a little overshoot, for things that pop into being."""
    k = min(max(k, 0.0), 1.0) - 1.0
    return 1.0 + 2.7 * k ** 3 + 1.7 * k ** 2


def wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def outline_mesh(builder):
    """A whole model as one group, with normals averaged so that hard edges leave no gaps."""
    positions, normals, triangles, count = [], [], [], 0
    for group in builder.groups.values():
        p, n, _, _, t = group.arrays()
        positions.append(p)
        normals.append(n)
        triangles.append(t + count)
        count += len(p)
    positions, normals, triangles = map(np.concatenate, (positions, normals, triangles))
    same = np.unique(np.round(positions, 4), axis=0, return_inverse=True)[1].reshape(-1)
    total = np.zeros((same.max() + 1, 3))
    np.add.at(total, same, normals)
    smooth = total[same]
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-9)
    merged = Group()
    merged.parts.append((positions, smooth, np.zeros((count, 2)), np.ones((count, 4)), triangles))
    merged.count = count
    return merged


def cloud_picture(order, picked, leaning=False):
    """A thought cloud with a drawing of the order in it (256 x 224).

    A leaning cloud has its trail at the lower right, so it can sit to the left of a head.
    """
    s = 3                                   # drawn large, then scaled down to smooth the edges
    image = Image.new("RGBA", (256 * s, 224 * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def box(x0, y0, x1, y1):
        return [x0 * s, y0 * s, x1 * s, y1 * s]

    puffs = ((74, 94, 46), (108, 62, 48), (162, 62, 46), (196, 94, 42), (178, 128, 40), (128, 134, 46),
             (80, 130, 38), (130, 96, 70))
    puffs += ((180, 186, 16), (204, 208, 9)) if leaning else ((112, 192, 16), (127, 214, 9))
    edge = (38, 178, 72, 255) if picked else (112, 78, 56, 255)
    thick = 11 if picked else 6
    for grow, colour in ((thick, edge), (0, (255, 251, 242, 250))):
        for x, y, r in puffs:
            draw.ellipse(box(x - r - grow, y - r - grow, x + r + grow, y + r + grow), fill=colour)

    if order == "sushi":
        draw.rounded_rectangle(box(66, 112, 196, 128), radius=6 * s, fill=(168, 118, 76, 255))
        for x, topping, stripe in ((99, (240, 118, 62, 255), (255, 200, 166, 255)),
                                   (163, (188, 36, 48, 255), (226, 96, 100, 255))):
            draw.ellipse(box(x - 29, 84, x + 29, 115), fill=(252, 248, 236, 255), outline=(150, 128, 106, 255),
                         width=2 * s)
            draw.rounded_rectangle(box(x - 33, 68, x + 33, 96), radius=13 * s, fill=topping)
            for k in (-16, 0, 16):
                draw.line(box(x + k - 6, 71, x + k + 6, 93), fill=stripe, width=3 * s)
    else:
        glass = [(94, 66), (164, 66), (152, 146), (106, 146)]
        liquid = [(99, 86), (159, 86), (149, 141), (109, 141)]
        draw.polygon([(x * s, y * s) for x, y in glass], fill=(220, 242, 250, 255))
        draw.polygon([(x * s, y * s) for x, y in liquid], fill=(244, 158, 44, 255))
        for x, y in ((107, 90), (133, 96)):
            draw.rounded_rectangle(box(x, y, x + 20, y + 19), radius=4 * s, fill=(255, 236, 196, 235))
        draw.line([(x * s, y * s) for x, y in glass + glass[:1]], fill=(92, 124, 142, 255), width=4 * s)
        draw.line(box(136, 100, 166, 36), fill=(218, 46, 46, 255), width=9 * s)
        draw.ellipse(box(76, 50, 112, 86), fill=(252, 214, 56, 255), outline=(206, 150, 20, 255), width=4 * s)
        for dx, dy in ((14, 0), (0, 14), (10, 10), (10, -10)):
            draw.line(box(94 - dx, 68 - dy, 94 + dx, 68 + dy), fill=(255, 244, 180, 255), width=2 * s)
    return image.resize((256, 224), Image.LANCZOS)


class Guest:
    def __init__(self, spirit, node, seat, born, phase):
        self.spirit, self.node, self.seat, self.born, self.phase = spirit, node, seat, born, phase
        self.eyes = node.find("eyes")
        self.landed = False
        self.order = None               # "sushi" or "drink"
        self.ordered_at = 0.0
        self.slot = self.dish = self.cloud = None
        self.leaving = None
        self.yaw = 0.0
        self.next_blink = born + 2.5


class Particle:
    def __init__(self, node, born, life, origin, velocity, colour, start, end, alpha=1.0, drag=0.0, rise=0.0,
                 shape=(1.0, 1.0), twinkle=None):
        self.node, self.born, self.life = node, born, life
        self.origin, self.velocity, self.colour = origin, velocity, colour
        self.start, self.end, self.alpha = start, end, alpha
        self.drag, self.rise, self.shape, self.twinkle = drag, rise, shape, twinkle


class Guests(DirectObject):
    def __init__(self, base, renderer, extras, title_font, body_font, panel):
        super().__init__()
        self.base, self.renderer = base, renderer
        self.seats = extras["seats"]            # (x, y, z, yaw)
        self.slots = extras["slots"]            # (x, y, z) places on the counter
        self.door, self.bell = extras["door"], extras["bell"]
        self.rng = np.random.default_rng()
        self.now = 0.0
        self.guests = []
        self.taken = {}                         # seat -> guest
        self.used = {}                          # counter place -> guest
        self.picked = None                      # the guest whose dish is marked
        self.particles = []
        self.deck = []
        self.rung_at = -100.0
        self.pressed = {}

        self.root = base.render.attach_new_node("guests")
        self.root.hide(MASK_SUN | MASK_LAMP)
        self._card = CardMaker("sprite")
        self._card.set_frame(-0.5, 0.5, -0.5, 0.5)
        self._shaders = {name: make_shader("quad.vert", name + ".frag") for name in ("poof", "particle", "ring")}
        self._outline_shader = make_shader("outline.vert", "outline.frag")

        self.spirits = [design() for design in spirits.DESIGNS]
        self.prototypes = {spirit.name: self._spirit_model(spirit) for spirit in self.spirits}
        self.dish_models = {"sushi": [self._dish_model(dishes.sushi())],
                            "drink": [self._dish_model(dishes.drink(c)) for c in dishes.DRINK_COLOURS]}
        self.cloud_textures = {
            key: make_texture("cloud", np.asarray(cloud_picture(*key))[::-1].copy())
            for key in ((order, picked, leaning) for order in WANTS for picked in (False, True)
                        for leaning in (False, True))}

        self.welcome_ring = self._ring()
        self.welcome_ring.set_pos(self.door[0], self.door[1], self.door[2] + 0.015)
        self._setup_hud(title_font, body_font, panel)

        self.accept("g", self.summon)
        self.accept("enter", self.summon)
        for button in ("mouse1", "mouse3"):
            self.accept(button, self._press, [button])
            self.accept(button + "-up", self._release, [button])

    # --------------------------------------------------------------- models --
    def _build(self, builder, parent):
        for (material, _), group in builder.groups.items():
            self.renderer.apply_material(parent.attach_new_node(make_geom_node(material, group)), material)

    def _spirit_model(self, spirit):
        model = NodePath(spirit.name)
        self._build(spirit.body, model)
        eyes = model.attach_new_node("eyes")
        eyes.set_z(spirit.eye_height)
        self._build(spirit.eyes, eyes)
        return model

    def _dish_model(self, builder):
        model = NodePath("dish")
        food = model.attach_new_node("food")
        self._build(builder, food)
        food.set_bin("fixed", 31)
        outline = model.attach_new_node(make_geom_node("outline", outline_mesh(builder)))
        outline.set_shader(self._outline_shader, 10)
        outline.set_attrib(CullFaceAttrib.make_reverse(), 10)
        outline.set_depth_test(False)           # drawn first, so the food covers its middle
        outline.set_depth_write(False)
        outline.set_bin("fixed", 30)
        outline.set_color_scale(OUTLINE_IDLE)
        outline.hide(MASK_MIRROR)
        return model

    # ------------------------------------------------------------------ hud --
    def _setup_hud(self, title_font, body_font, panel):
        self.hud = self.base.aspect2d.attach_new_node("orders", -1)     # under the panels

        self.button_card = self.base.a2dBottomRight.attach_new_node("welcome")
        frame = (-0.68, -0.05, 0.2, 0.36)
        face = panel(self.button_card, *frame)
        OnscreenText("Welcome a guest", parent=self.button_card, pos=(-0.365, 0.285), scale=0.056, fg=INK,
                     font=title_font, align=TextNode.A_center)
        self.seat_line = OnscreenText("", parent=self.button_card, pos=(-0.365, 0.232), scale=0.033, fg=FADED,
                                      font=body_font, align=TextNode.A_center, mayChange=True)
        button = DirectButton(parent=self.button_card, frameSize=frame, frameColor=(1, 1, 1, 0), relief=DGG.FLAT,
                              command=self.summon)
        button.set_transparency(TransparencyAttrib.M_alpha)
        button.bind(DGG.ENTER, lambda event: face.set_color_scale(1.14, 1.11, 1.04, 1.0))
        button.bind(DGG.EXIT, lambda event: face.clear_color_scale())
        self.button = button

        self.toast_holder = self.base.a2dBottomCenter.attach_new_node("toast-holder")
        self.toast = self.toast_holder.attach_new_node("toast")
        panel(self.toast, -0.56, 0.56, 0.23, 0.32)
        self.toast_text = OnscreenText("", parent=self.toast, pos=(0, 0.262), scale=0.042, fg=INK, font=body_font,
                                       align=TextNode.A_center, mayChange=True)
        self.toast.set_transparency(TransparencyAttrib.M_alpha)
        self.toast.hide()
        self.toast_until = 0.0

    def show_ui(self, visible):
        for node in (self.hud, self.button_card, self.toast_holder):
            node.show() if visible else node.hide()

    def _say(self, text, seconds=3.2):
        self.toast_text.setText(text)
        self.toast.show()
        self.toast.set_alpha_scale(1.0)
        self.toast_until = self.now + seconds

    def _cloud(self, order, leaning):
        node = self.hud.attach_new_node("cloud")
        card = CardMaker("cloud")
        tip = 208 / 256 if leaning else 0.5             # where the trail ends, across the picture
        card.set_frame(-0.14 * tip, 0.14 * (1 - tip), 0.0, 0.1225)
        face = node.attach_new_node(card.generate())
        face.set_name("face")
        face.set_texture(self.cloud_textures[order, False, leaning])
        face.set_transparency(TransparencyAttrib.M_alpha)
        return node

    # --------------------------------------------------------------- guests --
    def summon(self):
        """Call one guest in at the door. Returns it, or None if the house is full."""
        free = [i for i in range(len(self.seats)) if i not in self.taken]
        self.rung_at = self.now
        if not free:
            self._say("Every seat is taken.")
            return None
        seat = int(self.rng.choice(free))
        if not self.deck:                       # everyone visits once before anyone repeats
            self.deck = [int(i) for i in self.rng.permutation(len(self.spirits))]
        spirit = self.spirits[self.deck.pop()]
        node = self.prototypes[spirit.name].copy_to(self.root)
        node.set_pos(*self.door)
        node.set_scale(0.001)
        guest = Guest(spirit, node, seat, self.now, self.rng.uniform(0, 6.28))
        self.taken[seat] = guest
        self.guests.append(guest)
        self._poof(self.door, spirit.accent, 0.6, smoke=False)
        return guest

    def send_home(self, guest):
        if guest.leaving is not None or not guest.landed:
            return
        x, y, z, _ = self.seats[guest.seat]
        self._poof((x, y, z + 0.25), guest.spirit.accent, 0.9)
        self.taken.pop(guest.seat, None)
        if guest.dish is not None:
            px, py, pz = self.slots[guest.slot]
            self._poof((px, py, pz + 0.1), guest.spirit.accent, 0.45)
            guest.dish.remove_node()
            guest.dish = None
            self.used.pop(guest.slot, None)
        if guest.cloud is not None:
            guest.cloud.remove_node()
            guest.cloud = None
        if self.picked is guest:
            self.picked = None
        guest.leaving = self.now

    def _viewer_yaw(self, x, y):
        """The heading that faces the camera from (x, y)."""
        camera = self.base.camera.get_pos(self.base.render)
        return float(np.degrees(np.arctan2(x - camera.x, camera.y - y)))

    def _looking_yaw(self, seat):
        x, y, z, yaw = self.seats[seat]
        most = 112.0 if z > 0.7 else MAX_TURN           # a round stool lets them swivel further
        return yaw + float(np.clip(wrap(self._viewer_yaw(x, y) - yaw), -most, most))

    def _animate(self, guest, dt):
        spirit, age = guest.spirit, self.now - guest.born
        if guest.leaving is not None:
            k = (self.now - guest.leaving) / 0.16
            if k >= 1.0:
                guest.node.remove_node()
                self.guests.remove(guest)
            else:
                guest.node.set_scale(1 + 0.35 * k, 1 + 0.35 * k, max(0.02, 1 - k))
            return
        if age < WARP:                          # popping up at the door
            turn = min(age / 0.45, 1.0)
            guest.node.set_pos(self.door[0], self.door[1], self.door[2] + 0.22 * np.sin(np.pi * turn))
            guest.node.set_scale(max(0.001, ease_out_back(age / 0.32)))
            guest.node.set_h(self._viewer_yaw(self.door[0], self.door[1]) + 360.0 * (1 - turn) ** 2)
            return

        x, y, z, _ = self.seats[guest.seat]
        if not guest.landed:                    # poof: here one moment, seated the next
            guest.landed = True
            guest.yaw = self._looking_yaw(guest.seat)
            self._poof((self.door[0], self.door[1], self.door[2] + 0.25), spirit.accent, 0.8)
            self._poof((x, y, z + 0.22), spirit.accent, 1.0)
        since = age - WARP
        squash = 1.0 - 0.42 * np.exp(-6.5 * since) * np.cos(19.0 * since)
        breathe = 1.0 + 0.018 * np.sin(2.3 * self.now + guest.phase)
        hop = 0.0
        if guest.order and self.now - guest.ordered_at < 0.34:
            hop = 0.09 * np.sin(np.pi * (self.now - guest.ordered_at) / 0.34)
        float_by = spirit.hover + (0.022 * np.sin(1.7 * self.now + guest.phase) if spirit.hover else 0.0)
        wide = 1.0 / np.sqrt(squash)
        guest.node.set_pos(x, y, z + float_by + hop)
        guest.node.set_scale(wide, wide, squash * breathe)
        guest.yaw += wrap(self._looking_yaw(guest.seat) - guest.yaw) * (1.0 - np.exp(-5.0 * dt))
        guest.node.set_h(guest.yaw)

        if self.now > guest.next_blink + 0.14:
            guest.next_blink = self.now + self.rng.uniform(2.0, 5.0)
        guest.eyes.set_sz(0.14 if self.now > guest.next_blink else 1.0)

        if guest.order is None and age >= ORDER:
            self._place_order(guest)

    def _place_order(self, guest):
        guest.order = "sushi" if self.rng.random() < 0.5 else "drink"
        guest.ordered_at = self.now
        slot = self._free_place(guest.seat)
        if slot is not None:
            guest.slot = slot
            self.used[slot] = guest
            models = self.dish_models[guest.order]
            guest.dish = models[int(self.rng.integers(len(models)))].copy_to(self.root)
            x, y, z = self.slots[guest.slot]
            guest.dish.set_pos(x, y, z)
            guest.dish.set_h(self.rng.uniform(-8, 8))
            guest.dish.set_scale(0.001)
            self._poof((x, y, z + 0.1), guest.spirit.accent, 0.5)
        guest.cloud = self._cloud(guest.order, self.at_counter(guest.seat))
        self._say(f"{guest.spirit.name} the {guest.spirit.kind} would like {WANTS[guest.order]}.")

    def at_counter(self, seat):
        """True for the stools, which face the counter."""
        x, y = self.seats[seat][:2]
        return y > 2.0 and x < 0.7

    def _free_place(self, seat):
        """Stool guests get their dish just to their right; other dishes are spread out."""
        free = [i for i in range(len(self.slots)) if i not in self.used]
        if not free:
            return None
        if self.at_counter(seat):               # beside their cloud, not behind it
            x = self.seats[seat][0] + 0.45
            return min(free, key=lambda i: abs(self.slots[i][0] - x) + 0.1 * abs(self.slots[i][1] - 3.37))

        stools = [self.seats[s][0] for s in range(len(self.seats)) if self.at_counter(s)]

        def room(i):
            here = self.slots[i]
            score = min([1.2] + [np.hypot(here[0] - self.slots[j][0], here[1] - self.slots[j][1])
                                 for j in self.used])
            if any(-0.6 < here[0] - x < 0.1 for x in stools):
                score -= 2.0                    # would hide behind a stool guest's cloud
            elif here[1] < 3.5 and any(abs(here[0] - x - 0.45) < 0.15 for x in stools):
                score -= 1.0                    # keep for that stool guest
            return score

        return max(free, key=lambda i: room(i) + 0.2 * self.rng.random())

    def pick(self, guest):
        """Mark one dish: its outline turns green and the others stay white."""
        self.picked = None if self.picked is guest else guest
        for other in self.guests:
            if other.dish is None:
                continue
            marked = other is self.picked
            other.dish.find("outline").set_color_scale(OUTLINE_PICKED if marked else OUTLINE_IDLE)
            key = other.order, marked, self.at_counter(other.seat)
            other.cloud.find("face").set_texture(self.cloud_textures[key], 1)
        if self.picked:
            self._say(f"{guest.spirit.name}'s {'sushi' if guest.order == 'sushi' else 'drink'}")

    # -------------------------------------------------------------- clicking --
    def _project(self, point):
        """Where a point in the room appears on screen (render2d), or None."""
        local = self.base.cam.get_relative_point(self.base.render, Point3(*point))
        spot = Point2()
        return spot if self.base.camLens.project(local, spot) else None

    def _pixels(self, a, b):
        win = self.base.win
        return float(np.hypot((a[0] - b[0]) * win.get_x_size() / 2, (a[1] - b[1]) * win.get_y_size() / 2))

    def _nearest(self, mouse, targets):
        """targets: (thing, centre, top, smallest reach in pixels). The closest one under the mouse."""
        best = None
        for thing, centre, top, least in targets:
            middle, upper = self._project(centre), self._project(top)
            if middle is None or upper is None:
                continue
            distance = self._pixels(middle, mouse)
            if distance <= max(least, 1.3 * self._pixels(middle, upper)) and (best is None or distance < best[0]):
                best = (distance, thing)
        return best[1] if best else None

    def dish_at(self, mouse):
        targets = []
        for guest in self.guests:
            if guest.dish is not None:
                x, y, z = self.slots[guest.slot]
                targets.append((guest, (x, y, z + 0.11), (x, y, z + 0.29), 20.0))
        return self._nearest(mouse, targets)

    def guest_at(self, mouse):
        targets = []
        for guest in self.guests:
            if guest.landed and guest.leaving is None:
                x, y, z, _ = self.seats[guest.seat]
                middle = z + guest.spirit.height / 2
                targets.append((guest, (x, y, middle), (x, y, middle + guest.spirit.height * 0.45), 18.0))
        return self._nearest(mouse, targets)

    def door_at(self, mouse):
        dx, dy, dz = self.door
        bx, by, bz = self.bell
        return self._nearest(mouse, [("door", (dx, dy, dz), (dx, dy, dz + 0.4), 22.0),
                                     ("bell", (bx, by, bz), (bx, by, bz + 0.2), 18.0)])

    def click(self, mouse, button="mouse1"):
        if button == "mouse1":
            guest = self.dish_at(mouse)
            if guest:
                self.pick(guest)
            elif self.door_at(mouse):
                self.summon()
        else:
            guest = self.guest_at(mouse)
            if guest:
                self.send_home(guest)

    def _press(self, button):
        watcher = self.base.mouseWatcherNode
        if watcher.has_mouse() and not watcher.is_over_region():
            self.pressed[button] = Point2(watcher.get_mouse())
        else:
            self.pressed.pop(button, None)

    def _release(self, button):
        start = self.pressed.pop(button, None)
        watcher = self.base.mouseWatcherNode
        if start is None or not watcher.has_mouse():
            return
        end = Point2(watcher.get_mouse())
        if self._pixels(start, end) <= 6:       # a click, not a drag
            self.click(end, button)

    # ------------------------------------------------------------- particles --
    def _sprite(self, shader, blend):
        node = self.root.attach_new_node(self._card.generate())
        node.set_shader(self._shaders[shader])
        node.set_depth_write(False)
        node.set_bin("fixed", 40)
        node.set_transparency(TransparencyAttrib.M_alpha)
        node.set_attrib(blend)
        return node

    def _ring(self):
        """A flat glowing circle lying on a surface."""
        node = self._sprite("ring", ADD)
        node.set_p(-90)
        node.set_two_sided(True)
        node.set_bin("fixed", 35)
        return node

    def _poof(self, point, accent, size=1.0, smoke=True):
        """A ball of smoke, a spray of sparkles and a flash of a ring."""
        rng, point, accent = self.rng, np.array(point, float), np.array(accent, float)

        def fling():
            angle, up = rng.uniform(0, 2 * np.pi), rng.uniform(-0.2, 0.85)
            flat = np.sqrt(1 - up * up)
            return np.array((np.cos(angle) * flat, np.sin(angle) * flat, up))

        if smoke:
            colour = np.array((1.2, 1.16, 1.12)) * (0.72 + 0.28 * accent)
            for _ in range(int(7 + 9 * size)):
                way = fling()
                node = self._sprite("poof", OVER)
                node.set_billboard_point_eye()
                self.particles.append(Particle(
                    node, self.now, rng.uniform(0.5, 0.85), point + way * 0.08 * size,
                    way * rng.uniform(0.8, 1.6) * size, colour, 0.15 * size, rng.uniform(0.28, 0.46) * size,
                    alpha=0.96, drag=5.0, rise=0.22))
        gold = np.array((3.4, 2.7, 1.2)) * 0.55 + accent * 1.6
        for _ in range(int(8 * size) + 3):
            way, speed = fling(), rng.uniform(1.4, 2.8) * size
            start, origin, twinkle = rng.uniform(0.13, 0.21) * size, point + way * 0.1, rng.uniform(0, 6.3)
            life = rng.uniform(0.45, 0.9)
            for shape in ((1.0, 0.2), (0.2, 1.0)):      # two slivers make a star
                node = self._sprite("particle", ADD)
                node.set_billboard_point_eye()
                self.particles.append(Particle(node, self.now, life, origin, way * speed, gold, start, start * 0.4,
                                               drag=4.0, rise=-0.15, shape=shape, twinkle=twinkle))
        ring = self._ring()
        self.particles.append(Particle(ring, self.now, 0.45, point - (0, 0, 0.16 * size), np.zeros(3),
                                       0.6 + accent * 1.5, 0.2 * size, 1.25 * size, alpha=0.9))
        self._update_particles()

    def _update_particles(self):
        alive = []
        for p in self.particles:
            age = self.now - p.born
            k = age / p.life
            if k >= 1.0:
                p.node.remove_node()
                continue
            travel = p.velocity * ((1.0 - np.exp(-p.drag * age)) / p.drag if p.drag else age)
            position = p.origin + travel
            size = p.start + (p.end - p.start) * (1.0 - (1.0 - k) ** 3)
            p.node.set_pos(position[0], position[1], position[2] + p.rise * age)
            p.node.set_scale(size * p.shape[0], 1.0, size * p.shape[1])      # the card lies in x, z
            fade = (1.0 - k) ** 1.2
            if p.twinkle is not None:
                fade *= 0.65 + 0.35 * np.sin(26.0 * age + p.twinkle)
            p.node.set_color_scale(LColor(p.colour[0], p.colour[1], p.colour[2], p.alpha * fade))
            alive.append(p)
        self.particles = alive

    # ---------------------------------------------------------------- frame --
    def update(self, now, dt):
        self.now = now
        self.root.set_shader_input("outline_width", max(2.0, self.base.win.get_y_size() / 330.0))
        for guest in list(self.guests):
            self._animate(guest, dt)
        for guest in self.guests:
            if guest.dish is not None:
                guest.dish.set_scale(max(0.001, ease_out_back((now - guest.ordered_at) / 0.3)) * DISH_SCALE)
        self._update_particles()

        flare = np.exp(-4.0 * max(0.0, now - self.rung_at))
        self.welcome_ring.set_scale(0.98 + 0.12 * flare)
        self.welcome_ring.set_color_scale(LColor(2.3, 1.5, 0.55, 0.45 + 0.18 * np.sin(2.4 * now) + 0.9 * flare))
        self._update_hud()

    def _update_hud(self):
        taken = len(self.taken)
        line = ("Every seat is taken" if taken == len(self.seats)
                else f"press G  ·  {taken} of {len(self.seats)} seats taken")
        if line != self.seat_line.getText():
            self.seat_line.setText(line)

        if self.toast_until:
            left = self.toast_until - self.now
            if left <= 0:
                self.toast.hide()
                self.toast_until = 0.0
            else:
                self.toast.set_alpha_scale(min(1.0, left / 0.5))

        camera = self.base.camera.get_pos(self.base.render)
        clouds = [g for g in self.guests if g.cloud is not None]
        clouds.sort(key=lambda g: -(Point3(*self.seats[g.seat][:3]) - camera).length())
        for depth, guest in enumerate(clouds):          # nearer clouds lie on top
            x, y, z, _ = self.seats[guest.seat]
            aside = 0.24 if self.at_counter(guest.seat) else 0.0     # clear of the dish behind
            spot = self._project((x - aside, y, z + guest.spirit.height + guest.spirit.hover + 0.06 - aside / 3))
            if spot is None:
                guest.cloud.hide()
                continue
            guest.cloud.show()
            guest.cloud.reparent_to(self.hud, depth)
            guest.cloud.set_pos(self.base.aspect2d.get_relative_point(self.base.render2d, Point3(spot.x, 0, spot.y)))
            away = (Point3(x, y, z) - camera).length()
            size = float(np.clip((28.0 / away) ** 0.4, 0.72, 1.04))        # smaller when far off
            guest.cloud.set_scale(size * max(0.001, ease_out_back((self.now - guest.ordered_at) / 0.3)))
