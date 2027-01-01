"""The title screen over a rainy-night picture of the diner, the loading screen and the menus in the game."""

import json
import time
from pathlib import Path

import numpy as np
from direct.gui.DirectGui import DGG, DirectButton, DirectFrame
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.DirectObject import DirectObject
from panda3d.core import CardMaker, LVecBase2f, LVecBase4f, PTA_LVecBase4f, TextNode, TransparencyAttrib
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .renderer import make_shader, make_texture

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FONTS = Path("C:/Windows/Fonts")
JAPANESE = ("YuGothB.ttc", "meiryob.ttc", "msgothic.ttc")
SERIF = ("georgia.ttf", "times.ttf")

CREAM = (255, 238, 210, 255)
GOLD = (224, 182, 112, 255)
PX = 450.0                  # picture pixels per screen unit, in a 900 pixel high window
MARGIN = 0.16               # menu distance from the left edge
MAX_SPLASHES = 64           # as in rain.frag
FOCUS = 0.66                # where the diner sits across the picture
FOCUS_ON_SCREEN = 0.64      # and where it should stay when the window crops the picture


# -------------------------------------------------------------------- pictures --
def font(names, size):
    """The first of these system fonts that exists, or None."""
    for name in names:
        if (FONTS / name).exists():
            return ImageFont.truetype(str(FONTS / name), size)
    return None


def lettering(text, face, fill, tracking=0, glow=None):
    """Text on a clear background with a soft shadow, and optionally a glow.

    Returns the picture and the margin around the letters.
    """
    widths = [face.getlength(letter) for letter in text]
    ascent, descent = face.getmetrics()
    pad = int(face.size * 0.45)
    size = (int(sum(widths) + tracking * (len(text) - 1)) + pad * 2, ascent + descent + pad * 2)
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    x = pad
    for letter, width in zip(text, widths):
        draw.text((x, pad), letter, font=face, fill=255)
        x += width + tracking

    def tinted(colour, shape):
        layer = Image.new("RGBA", size, colour[:3] + (0,))
        layer.putalpha(shape.point(lambda a: a * colour[3] // 255))
        return layer

    image = Image.new("RGBA", size, (0, 0, 0, 0))
    if glow:
        halo = mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(face.size * 0.13))
        image.alpha_composite(tinted(glow, halo))
    shadow = Image.new("L", size, 0)
    shadow.paste(mask, (0, int(face.size * 0.06)))
    image.alpha_composite(tinted((0, 0, 0, 190), shadow.filter(ImageFilter.GaussianBlur(face.size * 0.05))))
    image.alpha_composite(tinted(fill, mask))
    return image, pad


def title_picture():
    """The name of the diner in Japanese and English, at twice screen size."""
    canvas = Image.new("RGBA", (1240, 640), (0, 0, 0, 0))
    left = 80                                       # every line's letters start here

    def place(text, face, top, fill=CREAM, **style):
        image, pad = lettering(text, face, fill, **style)
        canvas.alpha_composite(image, (max(0, left - pad), max(0, top - pad)))

    japanese = font(JAPANESE, 196)
    glow = (236, 84, 40, 200)
    if japanese:
        place("魂ダイナー", japanese, 40, glow=glow)
        place("TAMASHII DINER", font(SERIF, 72), 318, tracking=15)
    else:
        place("Tamashii Diner", font(SERIF, 140), 120, glow=glow)

    draw = ImageDraw.Draw(canvas)
    draw.line([(left, 456), (left + 800, 456)], fill=GOLD[:3] + (210,), width=4)
    if japanese:                                    # a red seal with the character for soul
        draw.rounded_rectangle([left + 830, 414, left + 914, 498], radius=12, fill=(178, 40, 30, 255))
        draw.text((left + 872, 456), "魂", font=font(JAPANESE, 62), fill=CREAM, anchor="mm")
        place("精霊たちの食堂", font(JAPANESE, 46), 500, fill=GOLD)
        place("a restaurant for spirits", font(SERIF, 40), 502 + 68, fill=(226, 216, 206, 255))
    else:
        place("a restaurant for spirits", font(SERIF, 52), 500, fill=GOLD)
    return canvas


def button_picture(label, kana, state):
    width, height = 680, 176
    fill, edge = {"idle": ((22, 16, 22, 214), (190, 150, 94, 235)),
                  "hover": ((160, 46, 32, 242), (255, 216, 144, 255)),
                  "down": ((108, 28, 20, 248), (255, 216, 144, 255))}[state]
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle([6, 6, width - 6, height - 6], radius=36, fill=fill, outline=edge, width=4)
    draw.rounded_rectangle([20, 20, width - 20, height - 20], radius=24, outline=edge[:3] + (90,), width=2)
    draw.text((62, height // 2), label, font=font(SERIF, 70), fill=CREAM, anchor="lm")
    small = font(JAPANESE, 36)
    if small:
        draw.text((width - 62, height // 2), kana, font=small, fill=GOLD, anchor="rm")
    return image


def spinner_picture():
    """A ring that fades away behind its bright head."""
    image = Image.new("RGBA", (384, 384), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for k in range(60):
        draw.arc([30, 30, 354, 354], k * 5, k * 5 + 7, fill=GOLD[:3] + (int(255 * ((k + 1) / 60) ** 1.6),), width=34)
    draw.ellipse([239, 41, 289, 91], fill=CREAM)          # the head, where the ring is brightest
    return image.rotate(60, Image.BICUBIC).resize((128, 128), Image.LANCZOS)


def texture_of(name, image):
    return make_texture(name, np.asarray(image.convert("RGBA"))[::-1].copy())


def card(parent, texture, left, right, bottom, top):
    maker = CardMaker("card")
    maker.set_frame(left, right, bottom, top)
    node = parent.attach_new_node(maker.generate())
    if texture is not None:
        node.set_texture(texture)
    node.set_transparency(TransparencyAttrib.M_alpha)
    return node


def picture_button(parent, label, kana, x, z, command):
    """A large menu button, centred at (x, z)."""
    idle, down, hover = (texture_of("button", button_picture(label, kana, state))
                         for state in ("idle", "down", "hover"))
    half_w, half_h = 340 / PX / 2, 88 / PX / 2
    button = DirectButton(parent=parent, pos=(x, 0, z), frameSize=(-half_w, half_w, -half_h, half_h),
                          relief=DGG.FLAT, frameColor=(1, 1, 1, 1), frameTexture=(idle, down, hover, idle),
                          command=command)
    button.set_transparency(TransparencyAttrib.M_alpha)
    return button


def blackout(base, order):
    """A black sheet over the whole window."""
    node = card(base.render2d, None, -1, 1, -1, 1)
    node.set_color(0, 0, 0, 1)
    node.set_bin("gui-popup", order)
    return node


# ------------------------------------------------------------------ the screens --
class TitleScreen(DirectObject):
    def __init__(self, base, on_start):
        super().__init__()
        self.base, self.on_start = base, on_start
        self.born = time.perf_counter()
        self.pressed_at = None
        self.window_size = None

        art = ASSETS / "title.jpg"
        if art.exists():
            picture = Image.open(art)
            self.spots = json.loads((ASSETS / "title.json").read_text(encoding="utf-8"))["splashes"]
        else:                                       # no painting yet: a plain night sky
            picture, self.spots = Image.new("RGB", (16, 9), (14, 18, 30)), []
        self.shape = picture.width / picture.height
        self.picture = card(base.render2d, texture_of("title-art", picture), 0, 1, 0, 1)

        self.rain = card(base.render2d, None, -1, 1, -1, 1)
        self.rain.set_shader(make_shader("quad.vert", "rain.frag"))
        self.splashes = PTA_LVecBase4f()
        for _ in range(MAX_SPLASHES):
            self.splashes.push_back(LVecBase4f(0, 0, 0, 0))
        self.rain.set_shader_input("splash", self.splashes)
        self.rain.set_shader_input("splash_count", float(min(len(self.spots), MAX_SPLASHES)))

        self.menu = base.a2dLeftCenter.attach_new_node("title-menu")
        words = title_picture()
        wide, tall = words.width / (2 * PX), words.height / (2 * PX)
        start_x = MARGIN - 80 / (2 * PX)            # line the letters up with the buttons
        card(self.menu, texture_of("title-words", words), start_x, start_x + wide, 0.8 - tall, 0.8)
        self.start_button = self._button("Start", "はじめる", -0.29, self.start)
        self.exit_button = self._button("Exit Game", "おわる", -0.52, base.userExit)

        self.veil = blackout(base, 40)
        self.accept("enter", self.start)
        self._update()
        base.task_mgr.add(self._update, "title")

    def _button(self, label, kana, height, command):
        return picture_button(self.menu, label, kana, MARGIN + 340 / PX / 2, height, command)

    def start(self):
        if self.pressed_at is None:
            self.pressed_at = time.perf_counter()

    def _fit(self, size):
        """Fill the window with the picture, cropping what does not fit."""
        aspect = size[0] / size[1]
        wide, tall = max(1.0, self.shape / aspect), max(1.0, aspect / self.shape)
        left = min(0.0, max(1.0 - wide, FOCUS_ON_SCREEN - FOCUS * wide))
        bottom = (1.0 - tall) / 2
        self.picture.set_pos(2 * left - 1, 0, 2 * bottom - 1)
        self.picture.set_scale(2 * wide, 1, 2 * tall)
        for i, (u, v, scale) in enumerate(self.spots[:MAX_SPLASHES]):
            self.splashes[i] = LVecBase4f(left + u * wide, bottom + v * tall, scale * tall, (i * 0.618034) % 1.0)
        self.rain.set_shader_input("size", LVecBase2f(*size))

    def _update(self, task=None):
        now = time.perf_counter()
        size = (self.base.win.get_x_size(), self.base.win.get_y_size())
        if size != self.window_size and size[1]:
            self.window_size = size
            self._fit(size)
        self.rain.set_shader_input("time", (now - self.born) % 600.0)
        if self.pressed_at is None:                 # fade up from black
            self.veil.set_alpha_scale(max(0.0, 1.0 - (now - self.born) / 0.8))
        else:                                       # and back down once Start is pressed
            gone = (now - self.pressed_at) / 0.45
            self.veil.set_alpha_scale(min(1.0, gone))
            if gone >= 1.0:
                self.on_start()
                return None
        return task.cont if task else None

    def destroy(self):
        self.ignore_all()
        self.base.task_mgr.remove("title")
        self.start_button.destroy()
        self.exit_button.destroy()
        for node in (self.picture, self.rain, self.menu, self.veil):
            node.remove_node()


class PauseMenu:
    """The room dimmed behind "Paused", with a way back and a way out."""

    def __init__(self, base, on_resume, on_exit):
        self.root = base.aspect2d.attach_new_node("pause", 60)     # over everything else on screen
        # A sheet that takes the clicks, so nothing underneath can be pressed.
        shade = DirectFrame(parent=self.root, frameSize=(-4, 4, -2, 2), frameColor=(0.035, 0.02, 0.03, 0.66),
                            state=DGG.NORMAL, sortOrder=0)
        menu = self.root.attach_new_node("menu", 1)
        japanese = font(JAPANESE, 62)
        for words, face, height in (("Paused", font(SERIF, 128), 0.34),) + (
                (("一時停止", japanese, 0.19),) if japanese else ()):
            image, _ = lettering(words, face, CREAM)
            wide, tall = image.width / (2 * PX), image.height / (2 * PX)
            card(menu, texture_of("paused", image), -wide / 2, wide / 2, height - tall / 2, height + tall / 2)
        self.widgets = [shade, picture_button(menu, "Resume", "つづける", 0.0, -0.03, on_resume),
                        picture_button(menu, "Exit Game", "おわる", 0.0, -0.27, on_exit)]
        self.root.hide()

    def show(self, visible):
        self.root.show() if visible else self.root.hide()

    def destroy(self):
        for widget in self.widgets:
            widget.destroy()
        self.root.remove_node()


class LevelCard:
    """The room dimmed behind what a level asks for, or how it went."""

    def __init__(self, base):
        self.base = base
        self.root = base.aspect2d.attach_new_node("level-card", 55)
        # Like the pause menu, a sheet that takes the clicks
        self.shade = DirectFrame(parent=self.root, frameSize=(-4, 4, -2, 2), frameColor=(0.035, 0.02, 0.03, 0.58),
                                 state=DGG.NORMAL, sortOrder=0)
        self.body = None
        self.buttons = []
        self.primary = None                             # what the Enter key does
        self.root.hide()

    def show(self, heading, kana, lines, buttons):
        """`buttons` are (label, kana, command); Enter presses the first."""
        self.hide()
        self.body = self.root.attach_new_node("body", 1)
        for words, names, size, height in ((heading, SERIF, 112, 0.45), (kana, JAPANESE, 54, 0.28)):
            face = font(names, size)
            if face:
                image, _ = lettering(words, face, CREAM)
                wide, tall = image.width / (2 * PX), image.height / (2 * PX)
                card(self.body, texture_of("level-words", image), -wide / 2, wide / 2, height - tall / 2,
                     height + tall / 2)
        for row, words in enumerate(lines):
            OnscreenText(words, parent=self.body, pos=(0, 0.14 - row * 0.072), scale=0.047,
                         fg=(1.0, 0.93, 0.82, 1.0), font=self.base.body_font, align=TextNode.A_center)
        self.buttons = [picture_button(self.body, label, small, 0.0, -0.2 - row * 0.235, command)
                        for row, (label, small, command) in enumerate(buttons)]
        self.primary = buttons[0][2]
        self.root.show()

    def hide(self):
        for button in self.buttons:
            button.destroy()
        self.buttons = []
        if self.body is not None:
            self.body.remove_node()
            self.body = None
        self.root.hide()

    @property
    def visible(self):
        return not self.root.is_hidden()

    def destroy(self):
        self.hide()
        self.shade.destroy()
        self.root.remove_node()


class LoadingScreen:
    """Black, with progress in the lower right corner; fades away when finished."""

    def __init__(self, base):
        self.base = base
        self.progress = self.shown = 0.0
        self.done_at = None
        self.waited = 0
        self.born = time.perf_counter()

        # One branch for the sheet and what is on it: this bin draws in the order attached.
        self.root = base.render2d.attach_new_node("loading", 100)
        self.root.set_bin("gui-popup", 0)
        sheet = card(self.root, None, -1, 1, -1, 1)
        sheet.set_color(0, 0, 0, 1)
        self.corner = self.root.attach_new_node("corner")
        self._place()
        self.spinner = card(self.corner, texture_of("spinner", spinner_picture()), -0.065, 0.065, -0.065, 0.065)
        self.spinner.set_pos(-0.16, 0, 0.165)
        japanese = font(JAPANESE, 76)
        if japanese:
            words, pad = lettering("読み込み中", japanese, CREAM)
            wide, tall = words.width / (2 * PX), words.height / (2 * PX)
            right = -0.28 + pad / (2 * PX)
            card(self.corner, texture_of("loading-words", words), right - wide, right, 0.19 - tall / 2,
                 0.19 + tall / 2)
        self.percent = OnscreenText("Loading  0%", parent=self.corner, pos=(-0.28, 0.108), scale=0.04,
                                    fg=(0.78, 0.72, 0.64, 1), font=base.body_font, align=TextNode.A_right,
                                    mayChange=True)
        for name, colour in (("track", (0.22, 0.18, 0.15, 1)), ("fill", (0.88, 0.71, 0.44, 1))):
            bar = card(self.corner, None, 0.0, 0.40, 0.0, 0.007)
            bar.set_pos(-0.68, 0, 0.082)
            bar.set_color(*colour)
            setattr(self, name, bar)
        self.fill.set_sx(0.001)
        base.task_mgr.add(self._update, "loading-screen", sort=5)

    def _place(self):
        """Keep the indicator in the lower right corner, in the same units as the rest of the screen."""
        self.corner.set_pos(1, 0, -1)
        self.corner.set_scale(self.base.aspect2d.get_scale())

    def finish(self):
        self.progress = self.shown = 1.0
        self.done_at = 0.0

    def _update(self, task):
        now = time.perf_counter()
        self._place()
        self.shown += (self.progress - self.shown) * 0.12
        self.spinner.set_r((now - self.born) * 320.0)
        self.percent.setText(f"Loading  {round(self.shown * 100)}%")
        self.fill.set_sx(max(0.001, self.shown))
        if self.done_at is not None:
            self.waited += 1                        # let the first real frames settle behind the black
            if self.waited == 5:
                self.done_at = now
            elif self.waited > 5:
                left = 1.0 - (now - self.done_at) / 0.8
                if left <= 0.0:
                    self.percent.destroy()
                    self.root.remove_node()
                    return task.done
                self.root.set_alpha_scale(left)
        return task.cont
