"""Paint the 2D sprites: the fox chef, the cloud spirit and the dialog box.

    python make_sprites.py

Writes transparent PNGs to assets/sprites/. The characters are rendered from the
game's own 3D models, so the sprites always match them.
"""

from math import atan, cos, degrees, radians, sin, tan
from pathlib import Path

import numpy as np
from panda3d.core import Point3, Shader, load_prc_file_data
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
SPRITES = ROOT / "assets" / "sprites"
CANVAS = (1200, 1500)
MOODS = ("neutral", "happy", "surprised")
EYES = {"neutral": 1.0, "happy": 0.16, "surprised": 1.45}      # how far open, from shut to wide
OUTLINE = (255, 244, 224)

# The scene without its backdrop: either the colours, or (coverage = 1) what is covered.
FRAGMENT = """#version 330
in vec2 uv;
uniform sampler2D scene_tex;
uniform sampler2D ao_tex;
uniform float coverage;
out vec4 frag_color;

vec3 filmic(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec4 pixel = texture(scene_tex, uv);
    float alpha = clamp(pixel.a, 0.0, 1.0);
    if (coverage > 0.5) {
        frag_color = vec4(vec3(alpha), 1.0);
        return;
    }
    vec3 color = alpha > 0.001 ? pixel.rgb / alpha : vec3(0.0);
    color *= mix(texture(ao_tex, uv).r, 1.0, smoothstep(0.7, 1.5, max(max(color.r, color.g), color.b)));
    frag_color = vec4(pow(filmic(color * 1.22), vec3(1.0 / 2.2)), 1.0);
}
"""


# ----------------------------------------------------------------- characters --
class Studio:
    """An empty room with portrait lights, and a camera that fits what stands in it."""

    def __init__(self):
        load_prc_file_data("", f"""
            window-type offscreen
            win-size {CANVAS[0]} {CANVAS[1]}
            textures-power-2 none
            audio-library-name null
        """)
        from direct.showbase.ShowBase import ShowBase
        from lantern_house.mesh import Builder
        from lantern_house.renderer import MASK_LAMP, MASK_SUN, SHADERS, Renderer, make_geom_node

        self.base = ShowBase()
        self.base.disable_mouse()
        self.make_geom_node = make_geom_node

        room = Builder(seed=1)
        room.light((-1.9, -2.6, 2.9), (1.0, 0.85, 0.66), 2.6, 9.0)         # warm key
        room.light((2.6, -2.3, 1.3), (0.72, 0.82, 1.0), 1.1, 9.0)          # cool fill
        room.light((1.7, 1.7, 2.9), (1.0, 0.68, 0.4), 4.5, 7.0)            # rims from behind
        room.light((-1.9, 1.5, 1.5), (0.5, 0.68, 1.0), 2.4, 6.0)
        self.renderer = Renderer(self.base, room)

        vertex = "#version 330\n" + (SHADERS / "quad.vert").read_text(encoding="utf-8")
        self.renderer.final.set_shader(Shader.make(Shader.SL_GLSL, vertex, FRAGMENT))
        self.stage = self.base.render.attach_new_node("stage")
        self.stage.hide(MASK_SUN | MASK_LAMP)       # the room's shadows were made without them
        self.distance = 10.0

    def build(self, builder, parent):
        for (material, _), group in builder.groups.items():
            self.renderer.apply_material(parent.attach_new_node(self.make_geom_node(material, group)), material)

    def frame(self, low, high, pitch=5.0, fov=14.0, margin=1.08):
        """Stand the camera so that the box from `low` to `high` fills the picture."""
        aspect = CANVAS[0] / CANVAS[1]
        centre = (low + high) / 2
        size = high - low
        tall = max(size.z, size.x / aspect) * margin
        self.distance = tall / 2 / tan(radians(fov) / 2) + size.y / 2
        lens = self.base.camLens
        lens.set_fov(2 * degrees(atan(tan(radians(fov) / 2) * aspect)), fov)
        lens.set_near_far(0.5, 100.0)
        self.base.camera.set_pos(centre.x, centre.y - self.distance * cos(radians(pitch)),
                                 centre.z + self.distance * sin(radians(pitch)))
        self.base.camera.look_at(Point3(centre))

    def _grab(self, coverage):
        self.renderer.final.set_shader_input("coverage", float(coverage))
        self.renderer.update(0.0, self.distance)
        for _ in range(3):
            self.base.graphicsEngine.render_frame()
        shot = self.base.win.get_screenshot()
        pixels = np.frombuffer(bytes(shot.get_ram_image_as("RGB")), np.uint8)
        return pixels.reshape(shot.get_y_size(), shot.get_x_size(), 3)[::-1]

    def picture(self):
        """What stands on the stage, as an RGBA array on a clear background."""
        colour, cover = self._grab(0), self._grab(1)
        return np.dstack([colour, cover[:, :, 0]])


def outlined(image, width=9):
    """A cream edge round a cut-out, so that it stands clear of whatever is behind it."""
    padded = Image.new("RGBA", (image.width + 4 * width, image.height + 4 * width), (0, 0, 0, 0))
    padded.paste(image, (2 * width, 2 * width))
    grown = padded.getchannel("A").filter(ImageFilter.MaxFilter(2 * width + 1)).filter(ImageFilter.GaussianBlur(1.2))
    edge = Image.new("RGBA", padded.size, OUTLINE + (0,))
    edge.putalpha(grown)
    edge.alpha_composite(padded)
    return edge


def save_set(studio, name, pose):
    """One sprite per mood, all cut to the same box so that they swap without jumping."""
    pictures = {}
    for mood in MOODS:
        pose(mood)
        pictures[mood] = Image.fromarray(studio.picture(), "RGBA")
    boxes = [picture.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox() for picture in pictures.values()]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    for mood, picture in pictures.items():
        outlined(picture.crop(box)).save(SPRITES / f"{name}_{mood}.png", optimize=True)
        print(f"Saved {name}_{mood}.png")


def bounds_over_moods(node, pose):
    boxes = []
    for mood in MOODS:
        pose(mood)
        boxes.append(node.get_tight_bounds())
    low = Point3(*(min(b[0][i] for b in boxes) for i in range(3)))
    high = Point3(*(max(b[1][i] for b in boxes) for i in range(3)))
    return low, high


def paint_chef(studio):
    from lantern_house.chef import Chef

    chef = Chef({"sushi": (0.0, 0.0)}, studio.stage, studio.build, lambda *a: None, lambda name: None)
    chef.root.set_h(180.0 - 14.0)                   # turned a little, for a three-quarter view

    def pose(mood):
        chef.eyes.set_sz(EYES[mood])
        left, right = chef.arms[-1], chef.arms[1]
        left.set_hpr(0, 0, 0)
        right.set_hpr(0, 0, 0)
        if mood == "happy":                         # a wave
            right.set_hpr(-42, 84, 0)
        elif mood == "surprised":                   # paws up
            left.set_hpr(28, 52, 0)
            right.set_hpr(-28, 52, 0)

    studio.frame(*bounds_over_moods(chef.root, pose))
    save_set(studio, "chef_kitsu", pose)
    chef.root.remove_node()


def paint_cloud(studio):
    from lantern_house import spirits

    spirit = spirits.moko()
    node = studio.stage.attach_new_node("moko")
    studio.build(spirit.body, node)
    eyes = node.attach_new_node("eyes")
    eyes.set_z(spirit.eye_height)
    studio.build(spirit.eyes, eyes)
    node.set_h(180.0 - 12.0)
    node.set_scale(3.2)                             # about the chef's height, to suit the same lights

    def pose(mood):
        eyes.set_sz({"neutral": 1.0, "happy": 0.2, "surprised": 2.0}[mood])

    studio.frame(*bounds_over_moods(node, pose), margin=1.16)
    save_set(studio, "cloud_spirit", pose)
    node.remove_node()


# ------------------------------------------------------------------ dialog box --
def rounded_mask(size, box, radius):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius=radius, fill=255)
    return mask


def washi(size, seed=4):
    """Handmade paper: soft blotches and short fibres."""
    rng = np.random.default_rng(seed)
    width, height = size
    blotch = Image.fromarray(rng.integers(0, 256, (height // 24, width // 24), np.uint8))
    blotch = np.asarray(blotch.resize(size, Image.BICUBIC), float) - 128
    grain = rng.normal(0, 2.2, (height, width))
    base = np.array((247, 236, 213), float)
    paper = Image.fromarray(np.clip(base + (blotch * 0.05 + grain)[:, :, None], 0, 255).astype(np.uint8))
    fibres = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(fibres)
    for _ in range(width * height // 2600):
        x, y, angle, length = rng.uniform(0, width), rng.uniform(0, height), rng.uniform(0, 6.28), rng.uniform(6, 26)
        tone = (150, 118, 80, 44) if rng.random() < 0.6 else (255, 252, 240, 120)
        draw.line([(x, y), (x + length * cos(angle), y + length * sin(angle))], fill=tone, width=2)
    paper = paper.convert("RGBA")
    paper.alpha_composite(fibres)
    return paper


def wood(size):
    from lantern_house import textures

    albedo, _ = textures.generate("walnut")
    tile = Image.fromarray(np.ascontiguousarray(albedo[::-1])).convert("RGB")
    sheet = Image.new("RGB", size)
    for x in range(0, size[0], tile.width):
        for y in range(0, size[1], tile.height):
            sheet.paste(tile, (x, y))
    return sheet.point(lambda v: int(v * 0.82)).convert("RGBA")


def framed(size, radius, border, fill, frame_picture, shadow=True):
    """A panel of `fill` in a frame cut from `frame_picture`, with a gold line and a soft shadow."""
    width, height = size
    margin = 40                                     # room for the shadow
    outer = (margin, margin, width - margin, height - margin)
    inner = (outer[0] + border, outer[1] + border, outer[2] - border, outer[3] - border)
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    if shadow:
        soft = rounded_mask(size, (outer[0], outer[1] + 14, outer[2], outer[3] + 14), radius)
        dark = Image.new("RGBA", size, (20, 8, 4, 0))
        dark.putalpha(soft.filter(ImageFilter.GaussianBlur(14)).point(lambda a: a * 150 // 255))
        image.alpha_composite(dark)
    image.paste(frame_picture, (0, 0), rounded_mask(size, outer, radius))
    image.paste(fill, (0, 0), rounded_mask(size, inner, max(4, radius - border)))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(outer, radius=radius, outline=(38, 16, 8, 255), width=4)
    draw.rounded_rectangle((outer[0] + 5, outer[1] + 5, outer[2] - 5, outer[3] - 5), radius=radius - 5,
                           outline=(214, 160, 104, 120), width=3)
    draw.rounded_rectangle(inner, radius=max(4, radius - border), outline=(52, 22, 10, 255), width=5)
    draw.rounded_rectangle((inner[0] + 12, inner[1] + 12, inner[2] - 12, inner[3] - 12),
                           radius=max(4, radius - border - 10), outline=(196, 152, 84, 255), width=3)
    return image


def brackets(image, border, margin=40, reach=88):
    """Brass corners on a frame."""
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for x, sx in ((margin, 1), (width - margin, -1)):
        for y, sy in ((margin, 1), (height - margin, -1)):
            points = [(x + sx * a, y + sy * b) for a, b in
                      ((3, 14), (14, 3), (reach, 3), (reach, border - 5), (border - 5, border - 5), (border - 5, reach),
                       (3, reach))]
            draw.polygon(points, fill=(206, 160, 92, 255), outline=(92, 58, 24, 255))
            cx, cy = x + sx * border * 0.52, y + sy * border * 0.52
            draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(246, 214, 146, 255), outline=(92, 58, 24, 255),
                         width=2)
    return image


def dialog_box():
    size, border = (1600, 440), 34
    return brackets(framed(size, 46, border, washi(size), wood(size)), border)


def name_tag():
    """A red lacquer plate for the speaker's name; it sits across the box's top edge."""
    size = (520, 176)
    lacquer = np.zeros((size[1], size[0], 4), np.uint8)
    shade = np.linspace(1.18, 0.82, size[1])[:, None, None]
    lacquer[:] = 255
    lacquer[:, :, :3] = np.clip(np.array((170, 36, 28)) * shade, 0, 255)
    return framed(size, 30, 10, Image.fromarray(lacquer, "RGBA"), wood(size))


def next_arrow():
    """The little marker that says there is more to read."""
    scale = 4
    image = Image.new("RGBA", (96 * scale, 96 * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    points = [(x * scale, y * scale) for x, y in ((18, 28), (78, 28), (48, 70))]
    draw.polygon(points, fill=(178, 40, 30, 255))
    draw.line(points + points[:2], fill=(232, 190, 110, 255), width=5 * scale, joint="curve")
    return image.resize((96, 96), Image.LANCZOS)


def main():
    SPRITES.mkdir(parents=True, exist_ok=True)
    studio = Studio()
    paint_chef(studio)
    paint_cloud(studio)
    for name, image in (("dialog_box", dialog_box()), ("name_tag", name_tag()), ("dialog_next", next_arrow())):
        image.save(SPRITES / f"{name}.png", optimize=True)
        print(f"Saved {name}.png")


if __name__ == "__main__":
    main()
