"""The viewer window."""

import sys
import time
from pathlib import Path

import numpy as np
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import CardMaker, Filename, TextNode, TransparencyAttrib
from PIL import Image, ImageDraw

from . import scene
from .camera import OrbitCamera
from .effects import Effects
from .guests import Guests
from .renderer import Renderer, make_texture

INK = (0.20, 0.13, 0.09, 1.0)
FADED = (0.17, 0.11, 0.075, 1.0)
FONTS = Path("C:/Windows/Fonts")


class LanternHouse(ShowBase):
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.disable_mouse()
        self.set_background_color(0.62, 0.56, 0.49, 1)

        title_font = self._font("georgia.ttf")
        body_font = self._font("segoeui.ttf")
        loading = OnscreenText("Lighting the lanterns...", pos=(0, 0), scale=0.07, fg=INK, font=title_font)
        for _ in range(2):
            self.graphicsEngine.render_frame()

        started = time.perf_counter()
        builder, extras = scene.build()
        self.renderer = Renderer(self, builder)
        self.effects = Effects(self.renderer, extras)
        self.orbit = OrbitCamera(self, extras["views"], options.view)
        self.guests = Guests(self, self.renderer, extras, title_font, body_font, self._panel)
        print(f"Built {builder.triangle_count():,} triangles and {len(builder.lights)} lights "
              f"in {time.perf_counter() - started:.1f} s")
        loading.destroy()

        self.text = self.a2dTopLeft.attach_new_node("title")
        self._panel(self.text, 0.05, 0.69, -0.235, -0.04)
        OnscreenText("Lantern House", parent=self.text, pos=(0.09, -0.135), scale=0.078, fg=INK,
                     font=title_font, align=TextNode.A_left)
        OnscreenText("a restaurant for spirits", parent=self.text, pos=(0.093, -0.198), scale=0.038,
                     fg=FADED, font=body_font, align=TextNode.A_left)

        self.help = self.a2dBottomLeft.attach_new_node("help")
        keys = ("Drag to orbit  ·  Right-drag to pan  ·  Scroll to zoom  ·  "
                f"1-{len(extras['views'])} views  ·  Space turntable  ·  H hide text  ·  F2 photo")
        play = ("G or ring the bell: new guest  ·  Click a dish: green outline  ·  "
                "Right-click a guest: say goodbye")
        widths = []
        for row, words in ((0.116, keys), (0.066, play)):
            line = OnscreenText(words, parent=self.help, pos=(0.09, row), scale=0.034, fg=FADED, font=body_font,
                                align=TextNode.A_left, mayChange=True)
            widths.append(line.textNode.get_width() * 0.034)
        self._panel(self.help, 0.05, 0.13 + max(widths), 0.034, 0.168, sort=-1)

        self.badge = self.a2dTopRight.attach_new_node("view")
        self._panel(self.badge, -0.47, -0.05, -0.165, -0.065, sort=-1)
        self.caption = OnscreenText("", parent=self.badge, pos=(-0.26, -0.129), scale=0.045, fg=INK,
                                    font=title_font, align=TextNode.A_center, mayChange=True)

        self.accept("escape", sys.exit)
        self.accept("h", self.toggle_text)
        self.accept("f2", self.take_photo)
        self.text_visible = True
        self.clock_start = time.perf_counter()
        self.frames = 0
        self.task_mgr.add(self.tick, "tick")

    def _font(self, name):
        path = FONTS / name
        if not path.exists():
            return TextNode.get_default_font()
        font = self.loader.load_font(Filename.from_os_specific(str(path)).get_fullpath())
        font.set_pixels_per_unit(96)
        return font

    def _panel(self, parent, left, right, bottom, top, sort=0):
        """A frosted rounded card behind on-screen text."""
        scale = 4
        height = 128
        width = max(height, int(height * (right - left) / (top - bottom)))
        image = Image.new("RGBA", (width * scale, height * scale), (250, 240, 224, 0))
        ImageDraw.Draw(image).rounded_rectangle(
            [2 * scale, 2 * scale, width * scale - 2 * scale, height * scale - 2 * scale], radius=30 * scale,
            fill=(248, 236, 216, 176), outline=(255, 252, 244, 225), width=2 * scale)
        image = image.resize((width, height), Image.LANCZOS)
        texture = make_texture("panel", np.asarray(image)[::-1].copy())
        card = CardMaker("panel")
        card.set_frame(left, right, bottom, top)
        node = parent.attach_new_node(card.generate(), sort)
        node.set_texture(texture)
        node.set_transparency(TransparencyAttrib.M_alpha)
        return node

    def toggle_text(self):
        self.text_visible = not self.text_visible
        for node in (self.text, self.help, self.badge):
            node.show() if self.text_visible else node.hide()
        self.guests.show_ui(self.text_visible)

    def take_photo(self):
        folder = Path(__file__).resolve().parent.parent / "photos"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("lantern-house-%Y%m%d-%H%M%S.png")
        self.win.save_screenshot(Filename.from_os_specific(str(path)))
        print("Saved", path)

    def tick(self, task):
        dt = min(0.05, self.clock.get_dt())
        self.frames += 1
        now = time.perf_counter() - self.clock_start
        if self.options.shot:
            now = 3.0 + self.frames / 60.0
        self.orbit.update(dt)
        self.guests.update(now, dt)
        self.effects.update(now)
        self.renderer.update(now, self.orbit.distance)
        if self.orbit.name != self.caption.getText():
            self.caption.setText(self.orbit.name)
        if self.options.shot and self.frames == 8:
            self.graphicsEngine.render_frame()
            target = Path(self.options.shot).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            self.win.save_screenshot(Filename.from_os_specific(str(target)))
            print("Saved", target)
            sys.exit(0)
        return task.cont
