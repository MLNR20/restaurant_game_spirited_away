"""The game window: the title screen, the loading screen, then the game."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from direct.gui.DirectGui import DGG, DirectButton
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import CardMaker, Filename, TextNode, TransparencyAttrib
from PIL import Image, ImageDraw

from . import scene, small_shop, textures
from .camera import OrbitCamera
from .effects import Effects
from .guests import Guests
from .renderer import Renderer, make_texture
from .title import LoadingScreen, PauseMenu, TitleScreen

INK = (0.20, 0.13, 0.09, 1.0)
FADED = (0.17, 0.11, 0.075, 1.0)
FONTS = Path("C:/Windows/Fonts")


class LanternHouse(ShowBase):
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.disable_mouse()
        self.set_background_color(0, 0, 0, 1)
        self.title_font = self._font("georgia.ttf")
        self.body_font = self._font("segoeui.ttf")
        self.title_screen = self.loading_screen = self.pause_menu = None
        self.paused = False
        self.accept("escape", sys.exit)                 # pauses instead, once the game is running

        if options.shot or getattr(options, "skip_title", False):
            for _ in self._build():
                time.sleep(0.005)
        else:
            self.title_screen = TitleScreen(self, on_start=self._start)

    # ------------------------------------------------------------- starting up --
    def _start(self):
        """The title has faded to black: build the shop behind the loading screen."""
        self.loading_screen = LoadingScreen(self)
        self.title_screen.destroy()
        self.title_screen = None
        self._steps = self._build()
        self.task_mgr.add(self._load, "load")

    def _load(self, task):
        progress = next(self._steps, None)
        if progress is None:
            self.loading_screen.finish()
            return task.done
        self.loading_screen.progress = progress
        time.sleep(0.012)                       # leave the worker threads room to run
        return task.cont

    def _build(self):
        """Put the shop together, yielding the fraction done between the slow parts."""
        started = time.perf_counter()
        pool = ThreadPoolExecutor(8)
        # Modelling and painting are plain Python and NumPy, so they run off the main
        # thread and the loading screen keeps moving.
        # The game starts in the small shop; the full restaurant is kept for later levels.
        shop = scene if getattr(self.options, "shop", "small") == "full" else small_shop
        room = pool.submit(shop.build)
        while not room.done():
            yield min(0.3, 0.02 + (time.perf_counter() - started) * 0.12)
        builder, extras = room.result()
        paints = {name: pool.submit(textures.generate, name) for name in Renderer.textures_for(builder)}
        while not all(job.done() for job in paints.values()):
            yield 0.3 + 0.5 * sum(job.done() for job in paints.values()) / len(paints)
        painted = {name: job.result() for name, job in paints.items()}
        pool.shutdown()
        yield 0.82

        self.renderer = Renderer(self, builder, painted=painted)
        yield 0.92
        self.effects = Effects(self.renderer, extras)
        self.orbit = OrbitCamera(self, extras["views"], self.options.view)
        self.guests = Guests(self, self.renderer, extras, self.title_font, self.body_font, self._panel)
        print(f"Built {builder.triangle_count():,} triangles and {len(builder.lights)} lights "
              f"in {time.perf_counter() - started:.1f} s")
        self._build_hud(extras)
        self.pause_menu = PauseMenu(self, on_resume=self.toggle_pause, on_exit=self.userExit)
        self.accept("escape", self.toggle_pause)
        self.accept("p", self.toggle_pause)
        self.game_time = 0.0                    # stands still while paused
        self.frames = 0
        self.task_mgr.add(self.tick, "tick")
        yield 1.0

    def _build_hud(self, extras):
        self.text = self.a2dTopLeft.attach_new_node("title")
        name = OnscreenText("Tamashii Diner", parent=self.text, pos=(0.09, -0.135), scale=0.078, fg=INK,
                            font=self.title_font, align=TextNode.A_left, mayChange=True)
        OnscreenText("a restaurant for spirits", parent=self.text, pos=(0.093, -0.198), scale=0.038,
                     fg=FADED, font=self.body_font, align=TextNode.A_left)
        self._panel(self.text, 0.05, 0.13 + name.textNode.get_width() * 0.078, -0.235, -0.04, sort=-1)

        self.help = self.a2dBottomLeft.attach_new_node("help")
        keys = ("Drag to orbit  ·  Right-drag to pan  ·  Scroll to zoom  ·  "
                f"1-{len(extras['views'])} views  ·  H hide text  ·  F2 photo  ·  Esc pause")
        play = ("G or ring the bell: new guest  ·  Click a dish, then the guest who wants it  ·  "
                "Right-click: say goodbye")
        widths = []
        for row, words in ((0.116, keys), (0.066, play)):
            line = OnscreenText(words, parent=self.help, pos=(0.09, row), scale=0.034, fg=FADED, font=self.body_font,
                                align=TextNode.A_left, mayChange=True)
            widths.append(line.textNode.get_width() * 0.034)
        self._panel(self.help, 0.05, 0.13 + max(widths), 0.034, 0.168, sort=-1)

        self.badge = self.a2dTopCenter.attach_new_node("view")
        self._panel(self.badge, -0.21, 0.21, -0.145, -0.055, sort=-1)
        self.caption = OnscreenText("", parent=self.badge, pos=(0, -0.114), scale=0.042, fg=INK,
                                    font=self.title_font, align=TextNode.A_center, mayChange=True)

        self.buttons = self.a2dTopRight.attach_new_node("buttons")
        self._button(self.buttons, (-0.60, -0.335, -0.155, -0.05), "Pause", self.toggle_pause)
        self._button(self.buttons, (-0.315, -0.05, -0.155, -0.05), "Exit", self.userExit)

        self.accept("h", self.toggle_text)
        self.accept("f2", self.take_photo)
        self.text_visible = True

    # ----------------------------------------------------------------- helpers --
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

    def _button(self, parent, frame, label, command):
        """A small card that can be pressed."""
        holder = parent.attach_new_node(label)
        face = self._panel(holder, *frame)
        OnscreenText(label, parent=holder, pos=((frame[0] + frame[1]) / 2, (frame[2] + frame[3]) / 2 - 0.018),
                     scale=0.052, fg=INK, font=self.title_font, align=TextNode.A_center)
        button = DirectButton(parent=holder, frameSize=frame, frameColor=(1, 1, 1, 0), relief=DGG.FLAT,
                              command=command)
        button.set_transparency(TransparencyAttrib.M_alpha)
        button.bind(DGG.ENTER, lambda event: face.set_color_scale(1.14, 1.11, 1.04, 1.0))
        button.bind(DGG.EXIT, lambda event: face.clear_color_scale())
        return button

    # ----------------------------------------------------------------- playing --
    def toggle_pause(self):
        self.paused = not self.paused
        self.guests.enabled = self.orbit.enabled = not self.paused
        self.orbit.dragging = None
        self.guests.pressed.clear()
        self.pause_menu.show(self.paused)

    def toggle_text(self):
        self.text_visible = not self.text_visible
        for node in (self.text, self.help, self.badge, self.buttons):
            node.show() if self.text_visible else node.hide()
        self.guests.show_ui(self.text_visible)

    def take_photo(self):
        folder = Path(__file__).resolve().parent.parent / "photos"
        folder.mkdir(exist_ok=True)
        path = folder / time.strftime("tamashii-diner-%Y%m%d-%H%M%S.png")
        self.win.save_screenshot(Filename.from_os_specific(str(path)))
        print("Saved", path)

    def tick(self, task):
        dt = 0.0 if self.paused else min(0.05, self.clock.get_dt())
        self.frames += 1
        self.game_time += dt
        now = self.game_time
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
