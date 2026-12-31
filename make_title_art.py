"""Paint the title screen's background: the diner on a rainy night.

    python make_title_art.py

Writes assets/title.jpg and assets/title.json (where raindrops splash on it).
"""

import json
from math import cos, radians, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from panda3d.core import Filename, LVecBase3f, Point2, Point3, load_prc_file_data
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"
SIZE = (1920, 1080)


def splash_points(rng):
    """Spots out in the open where rain lands: garden, pond and roof tiles."""
    def scatter(count, x, y, z, scale):
        return [((rng.uniform(*x), rng.uniform(*y), z), scale) for _ in range(count)]

    return (scatter(16, (-8.3, 7.1), (-7.4, -6.3), 0.03, 1.0)         # front garden
            + scatter(12, (-8.4, -7.2), (-6.0, 6.0), 0.03, 1.0)       # side garden
            + scatter(8, (-4.3, -1.2), (-7.1, -6.4), 0.0, 1.5)        # pond
            + scatter(14, (-6.8, 7.0), (6.1, 6.35), 4.38, 0.8)        # back roof
            + scatter(14, (7.05, 7.3), (-5.8, 6.0), 4.38, 0.8))       # side roof


def main():
    load_prc_file_data("", f"""
        window-type offscreen
        win-size {SIZE[0]} {SIZE[1]}
        textures-power-2 none
        audio-library-name null
    """)
    from lantern_house.app import LanternHouse

    app = LanternHouse(SimpleNamespace(view="Overview", shot=None, skip_title=True))
    app.task_mgr.remove("tick")
    app.guests.rng = np.random.default_rng(12)
    clock = [3.0]

    def run(seconds, dt=1 / 30):
        for _ in range(max(1, round(seconds / dt))):
            clock[0] += dt
            app.orbit.update(dt)
            app.guests.update(clock[0], dt)
            app.effects.update(clock[0])
            app.renderer.update(clock[0], app.orbit.distance)
            app.graphicsEngine.render_frame()

    # Stand the camera so the diner is to the right, leaving room for the menu.
    goal = app.orbit.goal
    goal["distance"] *= 1.04
    yaw = radians(goal["yaw"])
    shift = 0.155 * goal["distance"] * 0.563              # a fraction of the width in view
    x, y, z = goal["target"]
    goal["target"] = [x - shift * cos(yaw), y + shift * sin(yaw), z]
    app.orbit.now = app.orbit._copy(goal)

    # A rainy night: moonlight, cool shade, a dark sky, the lamps left warm.
    app.render.set_shader_input("sun_color", LVecBase3f(0.17, 0.22, 0.37))
    app.render.set_shader_input("sky_ambient", LVecBase3f(0.078, 0.098, 0.17))
    app.render.set_shader_input("ground_ambient", LVecBase3f(0.046, 0.043, 0.052))
    app.renderer.exposure, app.renderer.bloom = 1.08, 0.25
    app.renderer.final.set_shader_input("backdrop_inner", LVecBase3f(0.165, 0.205, 0.29))
    app.renderer.final.set_shader_input("backdrop_outer", LVecBase3f(0.028, 0.038, 0.068))

    for _ in range(14):                                   # a few spirits sheltering inside
        app.guests.summon()
        run(0.1)
    run(3.5)
    app.guests.show_ui(False)
    for node in (app.text, app.help, app.badge):
        node.hide()
    for guest in app.guests.guests:
        if guest.dish is not None:
            guest.dish.hide()
    run(0.2)

    ASSETS.mkdir(exist_ok=True)
    shot = ASSETS / "title.png"
    app.win.save_screenshot(Filename.from_os_specific(str(shot)))
    Image.open(shot).convert("RGB").save(ASSETS / "title.jpg", quality=90, optimize=True, progressive=True)
    shot.unlink()

    spots = []
    for point, scale in splash_points(np.random.default_rng(4)):
        seen = Point2()
        if app.camLens.project(app.camera.get_relative_point(app.render, Point3(*point)), seen):
            spots.append([round((seen.x + 1) / 2, 4), round((seen.y + 1) / 2, 4), scale])
    (ASSETS / "title.json").write_text(json.dumps({"splashes": spots}), encoding="utf-8")
    print(f"Saved {ASSETS / 'title.jpg'} with {len(spots)} splash spots")


if __name__ == "__main__":
    main()
