"""The game: guests, the chef's orders, serving and money.

Ring for a guest (the button, the bell by the door, or G). It pops up on the
welcome ring, vanishes in a puff of smoke, lands in a free seat and orders sushi,
miso soup or a drink, shown in a thought cloud. Chef Kitsu makes it, and it poofs onto the
counter with a white outline. Click the dish (the outline turns green), then
click the guest who wants it: the food poofs to their place, they pay, eat and
go home happy.

In a level the guests also come in by themselves, and one kept waiting too long
leaves without paying.
"""

import numpy as np
from direct.gui.DirectGui import DGG, DirectButton
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.DirectObject import DirectObject
from panda3d.core import (CardMaker, ColorBlendAttrib, CullFaceAttrib, LColor, NodePath, Point2, Point3, TextNode,
                          TransparencyAttrib)
from PIL import Image, ImageDraw

from . import dishes, spirits
from .chef import Chef
from .effects import OVER
from .mesh import Group
from .renderer import MASK_LAMP, MASK_MIRROR, MASK_SUN, make_geom_node, make_shader, make_texture

WARP = 0.65             # seconds after ringing: gone from the door, landed in a seat
ORDER = 1.6             # seconds after ringing: says what it would like
EAT_TIME = 3.2          # seconds spent over the food before heading home
MAX_TURN = 70.0         # how far a guest twists round from its table to look at you
DISH_SCALE = 1.1
OUTLINE_IDLE = LColor(1.8, 1.8, 1.75, 1.0)
OUTLINE_PICKED = LColor(0.015, 1.15, 0.07, 1.0)
INK = (0.20, 0.13, 0.09, 1.0)
FADED = (0.17, 0.11, 0.075, 1.0)
ADD = ColorBlendAttrib.make(ColorBlendAttrib.M_add, ColorBlendAttrib.O_incoming_alpha, ColorBlendAttrib.O_one)
MENU = ("sushi", "miso", "drink")
WANTS = {"sushi": "sushi", "miso": "miso soup", "drink": "a drink"}
NAMES = {"sushi": "sushi", "miso": "miso soup", "drink": "drink"}
PRICES = {"sushi": 10, "miso": 10, "drink": 10}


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
    """A thought cloud with a drawing of the order in it (256 x 224). "happy" draws a heart.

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

    if order == "happy":
        heart = (226, 58, 76, 255)
        draw.ellipse(box(75, 58, 133, 116), fill=heart)
        draw.ellipse(box(123, 58, 181, 116), fill=heart)
        draw.polygon([(x * s, y * s) for x, y in ((80, 102), (176, 102), (128, 158))], fill=heart)
        draw.ellipse(box(89, 70, 108, 85), fill=(255, 190, 196, 255))
    elif order == "miso":
        for x in (106, 130, 154):                   # steam
            points = [(x + 7 * np.sin(t * 2 * np.pi), 88 - 38 * t) for t in np.linspace(0, 1, 12)]
            draw.line([(px * s, py * s) for px, py in points], fill=(176, 150, 130, 255), width=5 * s)
        draw.pieslice(box(66, 44, 190, 160), 0, 180, fill=(122, 30, 22, 255))       # the bowl
        draw.ellipse(box(66, 88, 190, 118), fill=(176, 40, 30, 255), outline=(240, 198, 110, 255), width=3 * s)
        draw.ellipse(box(75, 93, 181, 114), fill=(218, 156, 70, 255))
        for x, y in ((98, 99), (130, 103), (152, 97)):
            draw.rounded_rectangle(box(x, y, x + 13, y + 10), radius=2 * s, fill=(252, 246, 226, 255))
        for x, y in ((118, 97), (143, 108), (88, 105)):
            draw.ellipse(box(x, y, x + 9, y + 6), outline=(96, 150, 56, 255), width=2 * s)
        draw.rounded_rectangle(box(106, 154, 150, 165), radius=4 * s, fill=(122, 30, 22, 255))
    elif order == "sushi":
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


def coin_picture():
    """An old gold coin with a square hole (96 x 96)."""
    s = 4
    image = Image.new("RGBA", (96 * s, 96 * s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse([4 * s, 4 * s, 92 * s, 92 * s], fill=(234, 178, 54, 255), outline=(132, 88, 18, 255), width=5 * s)
    draw.ellipse([16 * s, 16 * s, 80 * s, 80 * s], outline=(255, 228, 138, 255), width=4 * s)
    draw.rectangle([35 * s, 35 * s, 61 * s, 61 * s], fill=(96, 62, 20, 255), outline=(255, 228, 138, 255),
                   width=4 * s)
    return image.resize((96, 96), Image.LANCZOS)


class Guest:
    def __init__(self, spirit, node, seat, born, phase):
        self.spirit, self.node, self.seat, self.born, self.phase = spirit, node, seat, born, phase
        self.eyes = node.find("eyes")
        self.landed = False
        self.order = None               # "sushi", "miso" or "drink"
        self.ordered_at = 0.0
        self.served_at = None           # when the food arrived
        self.meal = self.cloud = None
        self.popped_at = 0.0            # when the cloud last changed, for its little bounce
        self.leaving = None
        self.yaw = 0.0
        self.next_blink = born + 2.5


class Item:
    """One finished dish waiting on the counter."""

    def __init__(self, kind, node, slot, born):
        self.kind, self.node, self.slot, self.born = kind, node, slot, born


class Particle:
    def __init__(self, node, born, life, origin, velocity, colour, start, end, alpha=1.0, drag=0.0, rise=0.0,
                 shape=(1.0, 1.0), twinkle=None):
        self.node, self.born, self.life = node, born, life
        self.origin, self.velocity, self.colour = origin, velocity, colour
        self.start, self.end, self.alpha = start, end, alpha
        self.drag, self.rise, self.shape, self.twinkle = drag, rise, shape, twinkle


class Guests(DirectObject):
    def __init__(self, base, renderer, extras, title_font, body_font, panel, sounds):
        super().__init__()
        self.base, self.renderer, self.sounds = base, renderer, sounds
        self.seats = extras["seats"]            # (x, y, z, yaw)
        self.places = extras["places"]          # (x, y, z) where each seat's food is set down
        self.stools = extras["stools"]          # seats that face the counter
        self.counter = extras["counter"]        # kind -> (x, y, z) places for finished dishes
        self.door, self.bell = extras["door"], extras["bell"]
        self.title_font = title_font
        self.rng = np.random.default_rng()
        self.now = 0.0
        self.enabled = True                     # False while the game is paused
        self.guests = []
        self.taken = {}                         # seat -> guest
        self.items = []                         # dishes on the counter
        self.used = {}                          # (kind, index) -> dish
        self.picked = None                      # the dish in hand
        self.coins = self.served = 0
        self.paid_at = -100.0
        self.particles = []
        self.floaters = []                      # "+10" rising from a guest
        self.deck = []
        self.first_deal = True
        self.rung_at = -100.0
        self.pressed = {}
        self.level = None                       # the Level being played; None is free play
        self.arrived = self.lost = 0            # guests who came, and those who left unfed
        self.next_arrival = 0.0

        self.root = base.render.attach_new_node("guests")
        self.root.hide(MASK_SUN | MASK_LAMP)
        self._card = CardMaker("sprite")
        self._card.set_frame(-0.5, 0.5, -0.5, 0.5)
        self._shaders = {name: make_shader("quad.vert", name + ".frag") for name in ("poof", "particle", "ring")}
        self._outline_shader = make_shader("outline.vert", "outline.frag")

        self.spirits = [design() for design in spirits.DESIGNS]
        self.prototypes = {spirit.name: self._spirit_model(spirit) for spirit in self.spirits}
        self.dish_models = {"sushi": [self._dish_model(dishes.sushi())],
                            "miso": [self._dish_model(dishes.miso())],
                            "drink": [self._dish_model(dishes.drink(c)) for c in dishes.DRINK_COLOURS]}
        keys = [(order, picked, leaning) for order in WANTS for picked in (False, True) for leaning in (False, True)]
        keys += [("happy", False, leaning) for leaning in (False, True)]
        self.cloud_textures = {key: make_texture("cloud", np.asarray(cloud_picture(*key))[::-1].copy())
                               for key in keys}
        self.chef = Chef(extras["stations"], self.root, self._build,
                         lambda point, size: self._poof(point, (1.0, 0.62, 0.25), size), sounds.play)

        self.welcome_ring = self._ring()
        self.welcome_ring.set_pos(self.door[0], self.door[1], self.door[2] + 0.015)
        self._setup_hud(title_font, body_font, panel)

        self.accept("g", self.summon)
        for button in ("mouse1", "mouse3"):
            self.accept(button, self._press, [button])
            self.accept(button + "-up", self._release, [button])

    # --------------------------------------------------------------- levels --
    def clear(self):
        """Empty the room and the till."""
        for guest in self.guests:
            for node in (guest.node, guest.meal, guest.cloud):
                if node is not None:
                    node.remove_node()
        for thing in self.items + self.particles:
            thing.node.remove_node()
        for node, _, _ in self.floaters:
            node.remove_node()
        self.guests, self.items, self.particles, self.floaters = [], [], [], []
        self.taken, self.used, self.pressed = {}, {}, {}
        self.picked = None
        self.coins = self.served = self.arrived = self.lost = 0
        self.paid_at = -100.0
        self.chef.reset()
        self.toast.hide()
        self.toast_until = 0.0
        self.progress.hide()

    def begin(self, level):
        """Open the doors for a level's guests."""
        self.clear()
        self.level = level
        self.next_arrival = self.now + 1.5

    @property
    def finished(self):
        """Every guest of the level has come and gone."""
        return self.level is not None and self.arrived >= self.level.guests and not self.guests

    def _arrivals(self):
        """In a level, guests come in by themselves."""
        level = self.level
        if level is None or not self.enabled or self.arrived >= level.guests or len(self.taken) >= len(self.seats):
            return
        if not self.guests:                         # an empty room: don't keep the player waiting
            self.next_arrival = min(self.next_arrival, self.now + 2.0)
        if self.now >= self.next_arrival:
            self.summon()

    def destroy(self):
        self.ignore_all()
        self.button.destroy()
        for node in (self.root, self.hud, self.button_card, self.wallet, self.toast_holder):
            node.remove_node()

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
        outline.set_name("outline")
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

        # the takings, under the pause and exit buttons
        self.wallet = self.base.a2dTopRight.attach_new_node("wallet")
        panel(self.wallet, -0.60, -0.05, -0.345, -0.185, sort=-1)
        coin = CardMaker("coin")
        coin.set_frame(-0.056, 0.056, -0.056, 0.056)
        icon = self.wallet.attach_new_node(coin.generate())
        icon.set_texture(make_texture("coin", np.asarray(coin_picture())[::-1].copy()))
        icon.set_transparency(TransparencyAttrib.M_alpha)
        icon.set_pos(-0.512, 0, -0.265)
        self.coin_text = OnscreenText("0", parent=self.wallet, pos=(-0.43, -0.276), scale=0.085, fg=INK,
                                      font=title_font, align=TextNode.A_left, mayChange=True)
        self.tally_text = OnscreenText("coins", parent=self.wallet, pos=(-0.43, -0.322), scale=0.032, fg=FADED,
                                       font=body_font, align=TextNode.A_left, mayChange=True)

        # how far the chef has got, above his head
        self.progress = self.hud.attach_new_node("progress")
        for name, colour, frame, sort in (("back", (0.16, 0.09, 0.05, 0.86), (-0.082, 0.082, -0.015, 0.015), 0),
                                          ("fill", (1.0, 0.76, 0.24, 1.0), (0.0, 0.152, -0.008, 0.008), 1)):
            card = CardMaker(name)
            card.set_frame(*frame)
            bar = self.progress.attach_new_node(card.generate(), sort)
            bar.set_color(*colour)
            bar.set_transparency(TransparencyAttrib.M_alpha)
            if name == "fill":
                bar.set_x(-0.076)
                self.progress_fill = bar
        self.progress.hide()

        self.toast_holder = self.base.a2dBottomCenter.attach_new_node("toast-holder")
        self.toast = self.toast_holder.attach_new_node("toast")
        panel(self.toast, -0.66, 0.66, 0.23, 0.32)
        self.toast_text = OnscreenText("", parent=self.toast, pos=(0, 0.262), scale=0.042, fg=INK, font=body_font,
                                       align=TextNode.A_center, mayChange=True)
        self.toast.set_transparency(TransparencyAttrib.M_alpha)
        self.toast.hide()
        self.toast_until = 0.0

    def show_ui(self, visible):
        for node in (self.hud, self.button_card, self.toast_holder, self.wallet):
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

    def _patience_bar(self, cloud, leaning):
        """A thin bar over a thought cloud that runs down while the guest waits."""
        holder = cloud.attach_new_node("patience")
        holder.set_pos(0.14 * (0.5 - (208 / 256 if leaning else 0.5)), 0, 0.132)
        for name, frame, sort in (("back", (-0.048, 0.048, -0.01, 0.01), 0), ("fill", (0.0, 0.086, -0.005, 0.005), 1)):
            card = CardMaker(name)
            card.set_frame(*frame)
            bar = holder.attach_new_node(card.generate(), sort)
            bar.set_name(name)
            bar.set_color(0.16, 0.09, 0.05, 0.86)
            bar.set_transparency(TransparencyAttrib.M_alpha)
        holder.find("fill").set_x(-0.043)

    def _show_patience(self, guest):
        left = max(0.0, 1.0 - (self.now - guest.ordered_at) / self.level.patience)
        colour = (0.5, 0.84, 0.3) if left > 0.5 else (1.0, 0.72, 0.18) if left > 0.25 else (0.95, 0.25, 0.16)
        fill = guest.cloud.find("patience/fill")
        fill.set_sx(max(0.02, left))
        fill.set_color(*colour, 1.0)

    def _refresh_clouds(self):
        """A green rim on the clouds of everyone who wants the dish in hand."""
        for guest in self.guests:
            if guest.cloud is None or guest.served_at is not None:
                continue
            marked = self.picked is not None and self.picked.kind == guest.order
            key = guest.order, marked, guest.seat in self.stools
            guest.cloud.find("face").set_texture(self.cloud_textures[key], 1)

    # --------------------------------------------------------------- guests --
    def summon(self):
        """Call one guest in at the door. Returns it, or None if nobody can come."""
        if not self.enabled:
            return None
        if self.level is not None and self.arrived >= self.level.guests:
            self._say("That was the last guest tonight.")
            return None
        free = [i for i in range(len(self.seats)) if i not in self.taken]
        self.rung_at = self.now
        if not free:
            self._say("Every seat is taken.")
            return None
        seat = int(self.rng.choice(free))
        if not self.deck:                       # everyone visits once before anyone repeats
            order = [int(i) for i in self.rng.permutation(len(self.spirits))]
            if self.first_deal:                 # the newest faces are among the first through the door
                others = [i for i in order if i not in spirits.NEWCOMERS]
                order = others[:-1] + list(spirits.NEWCOMERS) + others[-1:]
                self.first_deal = False
            self.deck = order                   # dealt from the end
        spirit = self.spirits[self.deck.pop()]
        node = self.prototypes[spirit.name].copy_to(self.root)
        node.set_pos(*self.door)
        node.set_scale(0.001)
        guest = Guest(spirit, node, seat, self.now, self.rng.uniform(0, 6.28))
        self.taken[seat] = guest
        self.guests.append(guest)
        self.arrived += 1
        if self.level is not None:
            self.next_arrival = self.now + self.level.every
        self._poof(self.door, spirit.accent, 0.6, smoke=False)
        return guest

    def seat_position(self, guest):
        """Where the guest sits: big ones keep back from the table."""
        x, y, z, yaw = self.seats[guest.seat]
        back = guest.spirit.setback
        if back:
            turn = np.radians(yaw)
            x = min(x + back * np.sin(turn), 6.55)
            y = min(y - back * np.cos(turn), 5.6)
        return float(x), float(y), z

    def send_home(self, guest):
        if not self.enabled or guest.leaving is not None or not guest.landed:
            return
        x, y, z = self.seat_position(guest)
        self._poof((x, y, z + 0.25), guest.spirit.accent, 0.9)
        self.taken.pop(guest.seat, None)
        if guest.meal is not None:
            guest.meal.remove_node()
            guest.meal = None
        if guest.cloud is not None:
            guest.cloud.remove_node()
            guest.cloud = None
        guest.leaving = self.now
        self.lost += guest.served_at is None
        if guest.order and guest.served_at is None:
            self._clear_surplus(guest.order)

    def _viewer_yaw(self, x, y):
        """The heading that faces the camera from (x, y)."""
        camera = self.base.camera.get_pos(self.base.render)
        return float(np.degrees(np.arctan2(x - camera.x, camera.y - y)))

    def _looking_yaw(self, seat):
        x, y, _, yaw = self.seats[seat]
        most = 112.0 if seat in self.stools else MAX_TURN       # a round stool lets them swivel further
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

        x, y, z = self.seat_position(guest)
        if not guest.landed:                    # poof: here one moment, seated the next
            guest.landed = True
            guest.yaw = self._looking_yaw(guest.seat)
            self._poof((self.door[0], self.door[1], self.door[2] + 0.25), spirit.accent, 0.8)
            self._poof((x, y, z + 0.22), spirit.accent, 1.0)
        since = age - WARP
        squash = 1.0 - 0.42 * np.exp(-6.5 * since) * np.cos(19.0 * since)
        breathe = 1.0 + 0.018 * np.sin(2.3 * self.now + guest.phase)
        hop = 0.0
        if guest.order and self.now - guest.popped_at < 0.34:
            hop = 0.09 * np.sin(np.pi * (self.now - guest.popped_at) / 0.34)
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
        if guest.served_at is not None:
            self._eat(guest)
        elif self.level is not None and guest.order and self.now - guest.ordered_at > self.level.patience:
            name = guest.spirit.name
            self.send_home(guest)
            self._say(f"{name} got tired of waiting and left.")

    def _place_order(self, guest):
        guest.order = MENU[int(self.rng.integers(len(MENU)))]
        guest.ordered_at = guest.popped_at = self.now
        guest.cloud = self._cloud(guest.order, guest.seat in self.stools)
        if self.level is not None:
            self._patience_bar(guest.cloud, guest.seat in self.stools)
        self._refresh_clouds()
        self._say(f"{guest.spirit.name} the {guest.spirit.kind} would like {WANTS[guest.order]}.")

    def _eat(self, guest):
        """Nod over the food, then leave happy."""
        since = self.now - guest.served_at
        if since >= EAT_TIME:
            x, y, z = self.places[guest.seat]
            self._poof((x, y, z + 0.1), guest.spirit.accent, 0.45)
            self.send_home(guest)
            return
        nod = max(0.0, np.sin(9.0 * since))
        guest.node.set_p(-7.0 * nod)
        guest.eyes.set_sz(0.16 if nod > 0.45 else 1.0)          # eyes closing with pleasure
        guest.meal.set_scale(DISH_SCALE * (1.0 - 0.4 * since / EAT_TIME))

    # -------------------------------------------------------------- kitchen --
    def waiting(self):
        """Guests whose order has not arrived yet, longest waiting first."""
        return sorted((g for g in self.guests if g.order and g.served_at is None and g.leaving is None),
                      key=lambda g: g.ordered_at)

    def _wanted(self, kind):
        """More guests are waiting for `kind` than there are on the counter."""
        return sum(g.order == kind for g in self.waiting()) > sum(item.kind == kind for item in self.items)

    def _free_slot(self, kind):
        """The first free place for a dish of this kind, in the open if there is one."""
        free = [i for i in range(len(self.counter[kind])) if (kind, i) not in self.used]
        # The thought cloud of a guest on a stool hangs over the counter behind, a little to the left.
        stools = [self.seats[seat][0] for seat in self.taken if seat in self.stools]
        return min(free, key=lambda i: any(-0.6 < self.counter[kind][i][0] - x < 0.1 for x in stools),
                   default=None)

    def next_job(self):
        """The kind the chef should make next: for whoever has waited longest with nothing coming."""
        spare = {kind: sum(item.kind == kind for item in self.items) for kind in WANTS}
        for guest in self.waiting():
            if spare[guest.order]:
                spare[guest.order] -= 1
            elif self._free_slot(guest.order) is not None:
                return guest.order
        return None

    def _run_kitchen(self):
        chef = self.chef
        if chef.kind and not self._wanted(chef.kind):   # whoever wanted it has gone
            chef.stop()
        if chef.state == "idle":
            kind = self.next_job()
            if kind:
                chef.start(kind, self.now)
        x, y, _ = chef.position
        made = chef.update(self.now, self._viewer_yaw(x, y))
        if made and self._wanted(made):
            self._put_on_counter(made)

    def _put_on_counter(self, kind):
        index = self._free_slot(kind)
        if index is None:
            return
        models = self.dish_models[kind]
        node = models[int(self.rng.integers(len(models)))].copy_to(self.root)
        x, y, z = self.counter[kind][index]
        node.set_pos(x, y, z)
        node.set_h(self.rng.uniform(-8, 8))
        node.set_scale(0.001)
        item = Item(kind, node, (kind, index), self.now)
        self.items.append(item)
        self.used[item.slot] = item
        self._poof((x, y, z + 0.1), (1.0, 0.85, 0.5), 0.5)
        hint = " Click it, then the guest." if not self.served else ""
        self._say(f"Chef Kitsu: {NAMES[kind]} is up!{hint}")

    def _take_off_counter(self, item):
        self.items.remove(item)
        self.used.pop(item.slot, None)
        if self.picked is item:
            self.picked = None

    def _clear_surplus(self, kind):
        """A guest left unserved: clear away a dish that nobody is waiting for now."""
        wanted = sum(g.order == kind for g in self.waiting())
        spare = [item for item in self.items if item.kind == kind]
        while len(spare) > wanted:
            item = next((i for i in reversed(spare) if i is not self.picked), spare[-1])
            spare.remove(item)
            self._take_off_counter(item)
            x, y, z = item.node.get_pos()
            self._poof((x, y, z + 0.1), (0.9, 0.9, 0.9), 0.4)
            item.node.remove_node()
        self._refresh_clouds()

    # -------------------------------------------------------------- serving --
    def pick(self, item):
        """Take hold of one dish: its outline turns green and the others stay white."""
        if not self.enabled:
            return
        self.picked = None if self.picked is item else item
        for other in self.items:
            other.node.find("outline").set_color_scale(OUTLINE_PICKED if other is self.picked else OUTLINE_IDLE)
        self._refresh_clouds()
        if self.picked:
            self._say(f"Now click a guest who wants {WANTS[item.kind]}.")

    def serve(self, guest):
        """Take the dish in hand to `guest`, who pays for it. Returns True if it was served."""
        if not self.enabled or guest.order is None or guest.served_at is not None or guest.leaving is not None:
            return False
        item, name = self.picked, guest.spirit.name
        if item is None:
            if any(i.kind == guest.order for i in self.items):
                self._say(f"{name} would like {WANTS[guest.order]}: click it on the counter first.")
            else:
                self._say(f"Chef Kitsu is still making {name}'s {NAMES[guest.order]}.")
            return False
        if item.kind != guest.order:
            self._say(f"{name} asked for {WANTS[guest.order]}, not {WANTS[item.kind]}.")
            return False

        self._take_off_counter(item)
        x, y, z = item.node.get_pos()
        self._poof((x, y, z + 0.1), guest.spirit.accent, 0.45)
        node = item.node
        node.find("outline").remove_node()
        x, y, z = self.places[guest.seat]
        node.set_pos(x, y, z)
        node.set_scale(DISH_SCALE)
        self._poof((x, y, z + 0.1), guest.spirit.accent, 0.55)

        guest.meal, guest.served_at = node, self.now
        price = PRICES[item.kind]
        self.coins += price
        self.served += 1
        self.paid_at = self.now
        self._float_coins(guest, price)
        guest.popped_at = self.now
        guest.cloud.find("face").set_texture(self.cloud_textures["happy", False, guest.seat in self.stools], 1)
        bar = guest.cloud.find("patience")
        if not bar.is_empty():
            bar.remove_node()
        self._refresh_clouds()
        reached = self.level is not None and self.coins - price < self.level.goal <= self.coins
        self._say(f"{name} pays {price} coins. " + ("That's tonight's goal!" if reached else "Thank you!"))
        return True

    def _float_coins(self, guest, amount):
        text = TextNode("coins")
        text.set_text(f"+{amount}")
        text.set_font(self.title_font)
        text.set_align(TextNode.A_center)
        text.set_text_color(1.0, 0.83, 0.22, 1.0)
        text.set_shadow(0.07, 0.07)
        text.set_shadow_color(0.22, 0.10, 0.01, 1.0)
        node = self.hud.attach_new_node(text, 50)
        node.set_scale(0.095)
        x, y, z = self.seat_position(guest)
        self.floaters.append((node, (x, y, z + guest.spirit.height + guest.spirit.hover), self.now))

    # -------------------------------------------------------------- clicking --
    def _project(self, point):
        """Where a point in the room appears on screen (render2d), or None."""
        local = self.base.cam.get_relative_point(self.base.render, Point3(*point))
        spot = Point2()
        return spot if self.base.camLens.project(local, spot) else None

    def _on_screen(self, spot):
        """A render2d position in aspect2d's units."""
        return self.base.aspect2d.get_relative_point(self.base.render2d, Point3(spot[0], 0, spot[1]))

    def _pixels(self, a, b):
        win = self.base.win
        return float(np.hypot((a[0] - b[0]) * win.get_x_size() / 2, (a[1] - b[1]) * win.get_y_size() / 2))

    def _nearest(self, mouse, targets):
        """targets: (thing, centre, top, smallest reach in pixels). (distance, thing) under the mouse."""
        best = None
        for thing, centre, top, least in targets:
            middle, upper = self._project(centre), self._project(top)
            if middle is None or upper is None:
                continue
            distance = self._pixels(middle, mouse)
            if distance <= max(least, 1.3 * self._pixels(middle, upper)) and (best is None or distance < best[0]):
                best = (distance, thing)
        return best

    def _item_near(self, mouse):
        targets = []
        for item in self.items:
            x, y, z = item.node.get_pos()
            targets.append((item, (x, y, z + 0.11), (x, y, z + 0.29), 22.0))
        return self._nearest(mouse, targets)

    def _guest_near(self, mouse, waiting_only=False):
        """(distance, guest) under the mouse. A click on a thought cloud counts as its guest.

        `waiting_only` looks past guests who have their food, so their clouds take no clicks.
        """
        present = [g for g in self.guests if g.landed and g.leaving is None
                   and not (waiting_only and (g.order is None or g.served_at is not None))]
        camera = self.base.camera.get_pos(self.base.render)
        point = self._on_screen(mouse)
        for guest in sorted(present, key=lambda g: (Point3(*self.seats[g.seat][:3]) - camera).length()):
            if guest.cloud is None or guest.cloud.is_hidden():
                continue
            bounds = guest.cloud.get_tight_bounds(self.base.aspect2d)
            if bounds and bounds[0].x <= point.x <= bounds[1].x and bounds[0].z <= point.z <= bounds[1].z:
                return 0.0, guest
        targets = []
        for guest in present:
            x, y, z = self.seat_position(guest)
            middle = z + guest.spirit.height / 2
            targets.append((guest, (x, y, middle), (x, y, middle + guest.spirit.height * 0.45), 18.0))
        return self._nearest(mouse, targets)

    def item_at(self, mouse):
        found = self._item_near(mouse)
        return found[1] if found else None

    def guest_at(self, mouse):
        found = self._guest_near(mouse)
        return found[1] if found else None

    def door_at(self, mouse):
        dx, dy, dz = self.door
        bx, by, bz = self.bell
        found = self._nearest(mouse, [("door", (dx, dy, dz), (dx, dy, dz + 0.4), 22.0),
                                      ("bell", (bx, by, bz), (bx, by, bz + 0.2), 18.0)])
        return found[1] if found else None

    def click(self, mouse, button="mouse1"):
        if not self.enabled:
            return
        if button != "mouse1":
            guest = self.guest_at(mouse)
            if guest:
                self.send_home(guest)
            return
        item, guest = self._item_near(mouse), self._guest_near(mouse, waiting_only=True)
        # Empty-handed, a dish comes first. With one in hand, a guest wins over a dish further off.
        if item and (self.picked is None or not guest or item[0] < guest[0]):
            self.pick(item[1])
        elif guest:
            self.serve(guest[1])
        else:
            at = self.door_at(mouse)
            if at == "bell":
                self.sounds.play("bell")        # it rings even when there is no seat free
            if at:
                self.summon()

    def _press(self, button):
        watcher = self.base.mouseWatcherNode
        if self.enabled and watcher.has_mouse() and not watcher.is_over_region():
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
        self._arrivals()
        for guest in list(self.guests):
            self._animate(guest, dt)
        self._run_kitchen()
        for item in self.items:
            item.node.set_scale(max(0.001, ease_out_back((now - item.born) / 0.3)) * DISH_SCALE)
        self._update_particles()

        flare = np.exp(-4.0 * max(0.0, now - self.rung_at))
        self.welcome_ring.set_scale(0.98 + 0.12 * flare)
        self.welcome_ring.set_color_scale(LColor(2.3, 1.5, 0.55, 0.45 + 0.18 * np.sin(2.4 * now) + 0.9 * flare))
        self._update_hud()

    def _update_hud(self):
        taken, level = len(self.taken), self.level
        if level is None:
            line = ("Every seat is taken" if taken == len(self.seats)
                    else f"press G  ·  {taken} of {len(self.seats)} seats taken")
            tally = f"coins  ·  {self.served} served"
        else:
            left = level.guests - self.arrived
            line = f"press G  ·  {left} more to come" if left else "The last guest is here"
            tally = f"goal {level.goal}  ·  {self.served} served"
        if line != self.seat_line.getText():
            self.seat_line.setText(line)
        if tally != self.tally_text.getText():
            self.tally_text.setText(tally)
        if str(self.coins) != self.coin_text.getText():
            self.coin_text.setText(str(self.coins))
        self.coin_text.setScale(0.085 * (1.0 + 0.3 * np.exp(-7.0 * max(0.0, self.now - self.paid_at))))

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
            x, y, z = self.seat_position(guest)
            aside = 0.24 if guest.seat in self.stools else 0.0       # clear of the counter behind
            spot = self._project((x - aside, y, z + guest.spirit.height + guest.spirit.hover + 0.06 - aside / 3))
            if spot is None:
                guest.cloud.hide()
                continue
            guest.cloud.show()
            if self.level is not None and guest.served_at is None:
                self._show_patience(guest)
            guest.cloud.reparent_to(self.hud, depth)
            guest.cloud.set_pos(self._on_screen(spot))
            away = (Point3(x, y, z) - camera).length()
            size = float(np.clip((28.0 / away) ** 0.4, 0.72, 1.04))        # smaller when far off
            guest.cloud.set_scale(size * max(0.001, ease_out_back((self.now - guest.popped_at) / 0.3)))

        for floater in list(self.floaters):
            node, point, born = floater
            age = self.now - born
            spot = self._project(point)
            if age > 1.5 or spot is None:
                node.remove_node()
                self.floaters.remove(floater)
                continue
            rise = 0.1 + 0.16 * (1.0 - (1.0 - min(1.0, age / 1.5)) ** 2)
            where = self._on_screen(spot)
            node.set_pos(where.x, 0, where.z + rise)
            node.set_alpha_scale(min(1.0, (1.5 - age) / 0.5))

        chef = self.chef
        spot = self._project((*chef.position[:2], 2.42)) if chef.state == "cooking" else None
        if spot is None:
            self.progress.hide()
        else:
            self.progress.show()
            self.progress.set_pos(self._on_screen(spot))
            self.progress_fill.set_sx(max(0.02, chef.progress))
