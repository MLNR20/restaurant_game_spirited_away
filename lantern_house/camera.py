"""Orbit camera: drag to look around, scroll to zoom, number keys for views."""

from math import atan, cos, degrees, exp, radians, sin, tan

from direct.showbase.DirectObject import DirectObject
from panda3d.core import Point3

YAW_LIMITS = (6.0, 84.0)        # keeps the two back walls behind the room
PITCH_LIMITS = (14.0, 72.0)
DISTANCE_LIMITS = (12.0, 80.0)
LENS_FOV = 18.0                 # narrow, so the room reads like a scale model


def clamp(value, low, high):
    return max(low, min(high, value))


class OrbitCamera(DirectObject):
    def __init__(self, base, views, start="Overview"):
        super().__init__()
        self.base = base
        self.views = views
        self.names = list(views)
        self.name = start if start in views else self.names[0]
        self.goal = self._copy(views[self.name])
        self.now = self._copy(self.goal)
        self.enabled = True                 # False while the game is paused
        self.turntable = False
        self.turn_time = 0.0
        self.dragging = None
        self.last_mouse = None
        self.window_size = None
        base.camLens.set_near_far(1.0, 160.0)

        for button, mode in (("mouse1", "orbit"), ("mouse3", "pan"), ("mouse2", "pan")):
            self.accept(button, self._press, [mode])
            self.accept(button + "-up", self._release)
        self.accept("wheel_up", self._input, [self.zoom, 0.89])
        self.accept("wheel_down", self._input, [self.zoom, 1.0 / 0.89])
        for number, name in enumerate(self.names, start=1):
            self.accept(str(number), self._input, [self.show, name])
        self.accept("r", self._input, [self.show, "Overview"])
        self.accept("space", self._input, [self.toggle_turntable])
        self.fit_lens()
        self.place()

    @staticmethod
    def _copy(view):
        return {"target": list(view["target"]), "yaw": view["yaw"], "pitch": view["pitch"],
                "distance": view["distance"]}

    def _input(self, action, *args):
        if self.enabled:
            action(*args)

    def show(self, name):
        self.name = name
        self.goal = self._copy(self.views[name])
        self.turntable = False

    def toggle_turntable(self):
        self.turntable = not self.turntable
        self.turn_time = 0.0

    def zoom(self, factor):
        self.goal["distance"] = clamp(self.goal["distance"] * factor, *DISTANCE_LIMITS)

    def _press(self, mode):
        if not self.enabled:
            return
        self.dragging, self.last_mouse = mode, None
        self.turntable = False

    def _release(self):
        self.dragging = None

    def fit_lens(self):
        """Keep the whole model in view whatever the window shape."""
        win = self.base.win
        size = (win.get_x_size(), win.get_y_size())
        if size == self.window_size or not size[1]:
            return
        self.window_size = size
        aspect = size[0] / size[1]
        vertical = LENS_FOV * max(1.0, 1.55 / aspect)
        horizontal = 2 * degrees(atan(tan(radians(vertical) / 2) * aspect))
        self.base.camLens.set_fov(horizontal, vertical)

    def update(self, dt):
        self.fit_lens()
        watcher = self.base.mouseWatcherNode
        if self.dragging and watcher.has_mouse():
            mouse = watcher.get_mouse()
            current = (mouse.x, mouse.y)
            if self.last_mouse is not None:
                dx, dy = current[0] - self.last_mouse[0], current[1] - self.last_mouse[1]
                if self.dragging == "orbit":
                    self.goal["yaw"] = clamp(self.goal["yaw"] - dx * 55, *YAW_LIMITS)
                    self.goal["pitch"] = clamp(self.goal["pitch"] - dy * 40, *PITCH_LIMITS)
                else:
                    self._pan(dx, dy)
            self.last_mouse = current

        if self.turntable:
            self.turn_time += dt
            self.goal["yaw"] = 45 + 26 * sin(self.turn_time * 0.24)

        blend = 1.0 - exp(-dt * 7.0)
        for key in ("yaw", "pitch", "distance"):
            self.now[key] += (self.goal[key] - self.now[key]) * blend
        self.now["target"] = [a + (b - a) * blend for a, b in zip(self.now["target"], self.goal["target"])]
        self.place()

    def _pan(self, dx, dy):
        yaw = radians(self.goal["yaw"])
        reach = self.goal["distance"] * tan(radians(LENS_FOV) / 2)
        x, y, z = self.goal["target"]
        x -= (cos(yaw) * dx * 1.6 + sin(yaw) * dy * 1.6) * reach
        y -= (-sin(yaw) * dx * 1.6 + cos(yaw) * dy * 1.6) * reach
        self.goal["target"] = [clamp(x, -7.5, 7.0), clamp(y, -7.0, 6.0), z]

    def place(self):
        yaw, pitch = radians(self.now["yaw"]), radians(self.now["pitch"])
        distance = self.now["distance"]
        tx, ty, tz = self.now["target"]
        self.base.camera.set_pos(tx - distance * cos(pitch) * sin(yaw),
                                 ty - distance * cos(pitch) * cos(yaw),
                                 tz + distance * sin(pitch))
        self.base.camera.look_at(Point3(tx, ty, tz))

    @property
    def distance(self):
        return self.now["distance"]
