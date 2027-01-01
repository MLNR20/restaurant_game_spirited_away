"""The render pipeline on top of Panda3D.

Per frame:  key-light shadow map -> HDR scene (4x MSAA) -> ambient occlusion,
bloom and blur chains -> composite to the window.
Once at start: six shadow views for each of the main lamps, packed in an atlas.
"""

from concurrent.futures import ThreadPoolExecutor
from math import radians, tan
from pathlib import Path

import numpy as np
from direct.filter.FilterManager import FilterManager
from panda3d.core import (BitMask32, Camera, FrameBufferProperties, Geom, GeomNode, GeomTriangles,
                          GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat, GraphicsOutput,
                          GraphicsPipe, InternalName, LColor, LVecBase2f, LVecBase3f, LVecBase4f, NodePath,
                          OrthographicLens, PerspectiveLens, Point3, PTA_LVecBase4f, SamplerState,
                          Shader, ShaderAttrib, Texture, TransparencyAttrib, Vec3, WindowProperties)

from . import textures
from .materials import MATERIALS

SHADERS = Path(__file__).parent / "shaders"

MASK_VIEW = BitMask32.bit(0)
MASK_SUN = BitMask32.bit(1)
MASK_LAMP = BitMask32.bit(2)
MASK_MIRROR = BitMask32.bit(3)

MAX_LIGHTS = 80
ATLAS_COLS, ATLAS_ROWS, TILE_SIZE = 8, 6, 512
SHADOW_SLOTS = ATLAS_COLS * ATLAS_ROWS // 6

SUN_DIRECTION = Vec3(-0.42, -0.62, 0.66).normalized()
SUN_COLOUR = (0.56, 0.52, 0.52)
SKY_AMBIENT = (0.155, 0.165, 0.215)
GROUND_AMBIENT = (0.085, 0.068, 0.056)


def source(name):
    return (SHADERS / name).read_text(encoding="utf-8")


def make_shader(vertex, fragment, lit=False):
    header = (f"#version 330\n#define MAX_LIGHTS {MAX_LIGHTS}\n#define ATLAS_COLS {ATLAS_COLS}\n"
              f"#define ATLAS_ROWS {ATLAS_ROWS}\n#define TILE_SIZE {TILE_SIZE}.0\n")
    shared = source("lighting.glsl") if lit else ""
    shader = Shader.make(Shader.SL_GLSL, header + source(vertex), header + shared + source(fragment))
    if shader is None:
        raise RuntimeError(f"Could not compile {vertex} + {fragment}")
    return shader


# ------------------------------------------------------------------ geometry --
def _vertex_format():
    columns = GeomVertexArrayFormat()
    columns.add_column(InternalName.get_vertex(), 3, Geom.NT_float32, Geom.C_point)
    columns.add_column(InternalName.get_normal(), 3, Geom.NT_float32, Geom.C_normal)
    columns.add_column(InternalName.get_color(), 4, Geom.NT_float32, Geom.C_color)
    columns.add_column(InternalName.get_texcoord(), 2, Geom.NT_float32, Geom.C_texcoord)
    return GeomVertexFormat.register_format(GeomVertexFormat(columns))


def make_geom_node(name, group):
    positions, normals, uvs, colours, triangles = group.arrays()
    packed = np.concatenate([positions, normals, colours, uvs], axis=1).astype(np.float32)
    data = GeomVertexData(name, _vertex_format(), Geom.UH_static)
    data.unclean_set_num_rows(len(packed))
    memoryview(data.modify_array(0)).cast("B")[:] = packed.tobytes()

    indices = triangles.astype(np.uint32).ravel()
    primitive = GeomTriangles(Geom.UH_static)
    primitive.set_index_type(Geom.NT_uint32)
    handle = primitive.modify_vertices()
    handle.unclean_set_num_rows(len(indices))
    memoryview(handle).cast("B")[:] = indices.tobytes()

    geom = Geom(data)
    geom.add_primitive(primitive)
    node = GeomNode(name)
    node.add_geom(geom)
    return node


def make_texture(name, pixels):
    height, width, channels = pixels.shape
    texture = Texture(name)
    texture.setup_2d_texture(width, height, Texture.T_unsigned_byte,
                             Texture.F_rgba8 if channels == 4 else Texture.F_rgb8)
    texture.set_ram_image_as(pixels.tobytes(), "RGBA" if channels == 4 else "RGB")
    texture.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    texture.set_magfilter(SamplerState.FT_linear)
    texture.set_anisotropic_degree(8)
    return texture


class Renderer:
    def __init__(self, base, builder, samples=4, painted=None):
        self.base = base
        self.samples = samples
        base.cam.node().set_camera_mask(MASK_VIEW)

        self.scene_shader = make_shader("scene.vert", "scene.frag", lit=True)
        self.water_shader = make_shader("scene.vert", "water.frag", lit=True)
        self.textures = self._load_textures(builder, painted)

        self.cameras = []
        self._setup_reflection()
        self.root = base.render.attach_new_node("restaurant")
        for (material, casts), group in builder.groups.items():
            node = self.root.attach_new_node(make_geom_node(material, group))
            self.apply_material(node, material)
            if not casts:
                node.hide(MASK_SUN | MASK_LAMP)

        self._setup_lights(builder.lights)
        self._setup_sun()
        self._setup_lamp_shadows()
        self._setup_post()
        self.update(0.0)

    # -------------------------------------------------------------- content --
    @staticmethod
    def textures_for(builder):
        """Names of the textures this building (and its guests) will need."""
        return sorted({MATERIALS[material].texture for material, _ in builder.groups} | {"ceramic", "fabric"})

    def _load_textures(self, builder, painted):
        if painted is None:
            needed = self.textures_for(builder)
            with ThreadPoolExecutor(8) as pool:
                painted = dict(zip(needed, pool.map(textures.generate, needed)))
        return {name: (make_texture(name, albedo), make_texture(name + "_normal", normal))
                for name, (albedo, normal) in painted.items()}

    def apply_material(self, node, name):
        spec = MATERIALS[name]
        if spec.texture not in self.textures:          # only a character uses it: paint it now
            albedo, normal = textures.generate(spec.texture)
            self.textures[spec.texture] = (make_texture(spec.texture, albedo),
                                           make_texture(spec.texture + "_normal", normal))
        albedo, normal = self.textures[spec.texture]
        if name == "water":
            node.set_shader(self.water_shader)
            node.set_transparency(TransparencyAttrib.M_alpha)
            node.set_depth_write(False)
            node.set_bin("transparent", 0)
            node.hide(MASK_MIRROR)
            return
        node.set_shader(self.scene_shader)
        node.set_shader_input("albedo_map", albedo)
        node.set_shader_input("normal_map", normal)
        node.set_shader_input("surface_params", LVecBase4f(spec.roughness, spec.metallic, spec.emission, spec.bump))
        node.set_shader_input("surface_flags", LVecBase4f(spec.translucency, 1.0 if spec.two_sided else 0.0,
                                                          spec.mirror, 0))
        if spec.two_sided:
            node.set_two_sided(True)

    # ----------------------------------------------------------- reflection --
    def _setup_reflection(self):
        """A half-size render from below the floor, used as its mirror image."""
        base = self.base
        properties = FrameBufferProperties()
        properties.set_float_color(True)
        properties.set_rgba_bits(16, 16, 16, 16)
        properties.set_depth_bits(24)
        width, height = max(2, base.win.get_x_size() // 2), max(2, base.win.get_y_size() // 2)
        buffer = self._offscreen("mirror", width, height, -2800, properties)
        texture = Texture("mirror")
        texture.set_wrap_u(SamplerState.WM_clamp)
        texture.set_wrap_v(SamplerState.WM_clamp)
        texture.set_minfilter(SamplerState.FT_linear)
        texture.set_magfilter(SamplerState.FT_linear)
        buffer.add_render_texture(texture, GraphicsOutput.RTM_bind_or_copy, GraphicsOutput.RTP_color)
        buffer.set_clear_color_active(True)
        buffer.set_clear_color(LColor(0, 0, 0, 0))

        black = Texture("black")
        black.setup_2d_texture(1, 1, Texture.T_unsigned_byte, Texture.F_rgba8)
        black.set_ram_image(bytes(4))

        camera = Camera("mirror", base.camLens)
        camera.set_camera_mask(MASK_MIRROR)
        state = NodePath("mirror-state")
        state.set_shader_input("clip_height", 0.004, priority=10)
        state.set_shader_input("reflection_tex", black, priority=10)
        camera.set_initial_state(state.get_state())
        self.mirror_camera = base.render.attach_new_node(camera)
        self.cameras.append(self.mirror_camera)
        buffer.make_display_region().set_camera(self.mirror_camera)
        self.mirror_buffer = buffer

        base.render.set_shader_input("clip_height", -1000.0)
        base.render.set_shader_input("reflection_tex", texture)
        base.render.set_shader_input("screen_size", LVecBase2f(width * 2, height * 2))

    def _update_reflection(self):
        base = self.base
        position = base.camera.get_pos(base.render)
        forward = base.render.get_relative_vector(base.camera, Vec3(0, 1, 0))
        self.mirror_camera.set_pos(position.x, position.y, -position.z)
        self.mirror_camera.look_at(Point3(position.x + forward.x, position.y + forward.y, -position.z - forward.z),
                                   Vec3(0, 0, 1))
        width, height = base.win.get_x_size(), base.win.get_y_size()
        half = (max(2, width // 2), max(2, height // 2))
        if (self.mirror_buffer.get_x_size(), self.mirror_buffer.get_y_size()) != half:
            self.mirror_buffer.set_size(*half)
        base.render.set_shader_input("screen_size", LVecBase2f(width, height))

    # ------------------------------------------------------------- lighting --
    def _setup_lights(self, lights):
        if len(lights) > MAX_LIGHTS:
            raise ValueError(f"{len(lights)} lights; the shader holds {MAX_LIGHTS}")
        self.lights = sorted(lights, key=lambda light: not light.shadow)
        self.slots = [i if light.shadow and i < SHADOW_SLOTS else -1 for i, light in enumerate(self.lights)]
        self.light_pos = PTA_LVecBase4f()
        self.light_color = PTA_LVecBase4f()
        for i in range(MAX_LIGHTS):
            if i < len(self.lights):
                light = self.lights[i]
                self.light_pos.push_back(LVecBase4f(*light.position, light.radius))
                rgb = [c * light.intensity for c in light.colour]
                self.light_color.push_back(LVecBase4f(*rgb, self.slots[i]))
            else:
                self.light_pos.push_back(LVecBase4f(0, 0, -100, 0.001))
                self.light_color.push_back(LVecBase4f(0, 0, 0, -1))
        render = self.base.render
        render.set_shader_input("light_pos", self.light_pos)
        render.set_shader_input("light_color", self.light_color)
        render.set_shader_input("light_count", float(len(self.lights)))
        render.set_shader_input("sun_color", LVecBase3f(*SUN_COLOUR))
        render.set_shader_input("sky_ambient", LVecBase3f(*SKY_AMBIENT))
        render.set_shader_input("ground_ambient", LVecBase3f(*GROUND_AMBIENT))
        render.set_shader_input("time", 0.0)
        render.set_shader_input("camera_pos", LVecBase3f(0, -10, 10))

    def _offscreen(self, name, width, height, sort, properties):
        flags = GraphicsPipe.BF_refuse_window | (GraphicsPipe.BF_resizeable if name == "mirror" else 0)
        buffer = self.base.graphicsEngine.make_output(
            self.base.pipe, name, sort, properties, WindowProperties.size(width, height),
            flags, self.base.win.get_gsg(), self.base.win)
        if buffer is None:
            raise RuntimeError(f"Could not create the {name} buffer")
        return buffer

    def _caster_camera(self, name, lens, mask, shader, **inputs):
        camera = Camera(name, lens)
        camera.set_camera_mask(mask)
        state = NodePath("caster-state")
        state.set_shader(shader, 100)
        for key, value in inputs.items():
            state.set_shader_input(key, value)
        camera.set_initial_state(state.get_state())
        node = self.base.render.attach_new_node(camera)
        self.cameras.append(node)
        return node

    def _setup_sun(self):
        centre = Point3(-0.5, -0.4, 0.8)
        forward = -SUN_DIRECTION
        right = forward.cross(Vec3(0, 0, 1)).normalized()
        up = right.cross(forward).normalized()
        origin = centre + SUN_DIRECTION * 30.0
        width, height, reach = 25.0, 22.0, 60.0

        properties = FrameBufferProperties()
        properties.set_depth_bits(24)
        buffer = self._offscreen("sun-shadow", 4096, 4096, -3000, properties)
        depth = Texture("sun-depth")
        depth.set_format(Texture.F_depth_component24)
        depth.set_minfilter(SamplerState.FT_shadow)
        depth.set_magfilter(SamplerState.FT_shadow)
        depth.set_wrap_u(SamplerState.WM_clamp)
        depth.set_wrap_v(SamplerState.WM_clamp)
        buffer.add_render_texture(depth, GraphicsOutput.RTM_bind_or_copy, GraphicsOutput.RTP_depth)
        buffer.set_clear_depth_active(True)
        buffer.set_clear_color_active(False)

        lens = OrthographicLens()
        lens.set_film_size(width, height)
        lens.set_near_far(1.0, 1.0 + reach)
        camera = self._caster_camera("sun", lens, MASK_SUN, make_shader("caster.vert", "depth.frag"))
        camera.set_pos(origin)
        camera.look_at(centre, up)
        region = buffer.make_display_region()
        region.set_camera(camera)
        buffer.set_one_shot(True)          # nothing in the room moves
        self.sun_buffer = buffer

        render = self.base.render
        render.set_shader_input("sun_shadow", depth)
        render.set_shader_input("sun_dir", LVecBase3f(SUN_DIRECTION))
        render.set_shader_input("sun_origin", LVecBase3f(origin))
        render.set_shader_input("sun_right", LVecBase3f(right))
        render.set_shader_input("sun_up", LVecBase3f(up))
        render.set_shader_input("sun_forward", LVecBase3f(forward))
        render.set_shader_input("sun_extent", LVecBase3f(width, height, reach))

    def _setup_lamp_shadows(self):
        properties = FrameBufferProperties()
        properties.set_rgba_bits(32, 0, 0, 0)
        properties.set_float_color(True)
        properties.set_depth_bits(24)
        buffer = self._offscreen("lamp-atlas", ATLAS_COLS * TILE_SIZE, ATLAS_ROWS * TILE_SIZE, -2900, properties)
        atlas = Texture("lamp-atlas")
        atlas.set_minfilter(SamplerState.FT_nearest)
        atlas.set_magfilter(SamplerState.FT_nearest)
        atlas.set_wrap_u(SamplerState.WM_clamp)
        atlas.set_wrap_v(SamplerState.WM_clamp)
        buffer.add_render_texture(atlas, GraphicsOutput.RTM_bind_or_copy, GraphicsOutput.RTP_color)
        buffer.disable_clears()

        shader = make_shader("caster.vert", "distance.frag")
        faces = [(Vec3(1, 0, 0), Vec3(0, 0, 1)), (Vec3(-1, 0, 0), Vec3(0, 0, 1)),
                 (Vec3(0, 1, 0), Vec3(0, 0, 1)), (Vec3(0, -1, 0), Vec3(0, 0, 1)),
                 (Vec3(0, 0, 1), Vec3(0, 1, 0)), (Vec3(0, 0, -1), Vec3(0, 1, 0))]
        for light, slot in zip(self.lights, self.slots):
            if slot < 0:
                continue
            position = Point3(*light.position)
            for face, (forward, up) in enumerate(faces):
                lens = PerspectiveLens()
                lens.set_fov(90, 90)
                lens.set_near_far(0.04, light.radius * 1.2)
                origin = LVecBase4f(*light.position, light.radius)
                camera = self._caster_camera(f"lamp{slot}-{face}", lens, MASK_LAMP, shader, light_origin=origin)
                camera.set_pos(position)
                camera.look_at(position + forward, up)
                index = slot * 6 + face
                col, row = index % ATLAS_COLS, index // ATLAS_COLS
                region = buffer.make_display_region(col / ATLAS_COLS, (col + 1) / ATLAS_COLS,
                                                    row / ATLAS_ROWS, (row + 1) / ATLAS_ROWS)
                region.set_clear_color_active(True)
                region.set_clear_color(LColor(1, 1, 1, 1))
                region.set_clear_depth_active(True)
                region.set_camera(camera)
        buffer.set_one_shot(True)
        self.atlas_buffer = buffer
        self.base.render.set_shader_input("shadow_atlas", atlas)

    # ---------------------------------------------------------- post-process --
    def _setup_post(self):
        base = self.base
        base.set_background_color(0, 0, 0, 0)
        self.manager = FilterManager(base.win, base.cam)

        def half_float(name):
            texture = Texture(name)
            texture.set_wrap_u(SamplerState.WM_clamp)
            texture.set_wrap_v(SamplerState.WM_clamp)
            texture.set_minfilter(SamplerState.FT_linear)
            texture.set_magfilter(SamplerState.FT_linear)
            return texture

        hdr = FrameBufferProperties()
        hdr.set_float_color(True)
        hdr.set_rgba_bits(16, 16, 16, 16)
        scene_properties = FrameBufferProperties(hdr)
        scene_properties.set_depth_bits(24)
        scene_properties.set_multisamples(self.samples)

        scene, depth = half_float("scene"), Texture("scene-depth")
        depth.set_wrap_u(SamplerState.WM_clamp)
        depth.set_wrap_v(SamplerState.WM_clamp)
        depth.set_minfilter(SamplerState.FT_nearest)
        depth.set_magfilter(SamplerState.FT_nearest)
        self.final = self.manager.render_scene_into(colortex=scene, depthtex=depth, fbprops=scene_properties)
        if self.final is None:
            raise RuntimeError("Could not create the scene buffer")

        self.lens_quads = []

        def stage(shader_name, divide, name, needs_lens=False, **inputs):
            target = half_float(name)
            quad = self.manager.render_quad_into(name, div=divide, colortex=target, fbprops=hdr)
            quad.set_shader(make_shader("quad.vert", shader_name))
            for key, value in inputs.items():
                quad.set_shader_input(key, value)
            if needs_lens:
                quad.set_shader_input("lens", LVecBase4f(1, 100, 0.3, 0.2))
                self.lens_quads.append(quad)
            return target

        half = stage("down.frag", 2, "half", source=scene)
        quarter = stage("down.frag", 4, "quarter", source=half)
        eighth = stage("down.frag", 8, "eighth", source=quarter)
        soft = stage("down.frag", 16, "soft", source=eighth)

        bright = stage("bright.frag", 2, "bright", source=half)
        b4 = stage("down.frag", 4, "bloom4", source=bright)
        b8 = stage("down.frag", 8, "bloom8", source=b4)
        b16 = stage("down.frag", 16, "bloom16", source=b8)
        b32 = stage("down.frag", 32, "bloom32", source=b16)
        u16 = stage("up.frag", 16, "up16", source=b32, base=b16)
        u8 = stage("up.frag", 8, "up8", source=u16, base=b8)
        u4 = stage("up.frag", 4, "up4", source=u8, base=b4)
        bloom = stage("up.frag", 2, "up2", source=u4, base=bright)

        raw_ao = stage("ssao.frag", 2, "ssao", needs_lens=True, depth_tex=depth)
        ao = stage("ssao_blur.frag", 2, "ssao-blur", needs_lens=True, ao_tex=raw_ao, depth_tex=depth)

        self.final.set_shader(make_shader("quad.vert", "final.frag"))
        for key, value in dict(scene_tex=scene, depth_tex=depth, half_tex=half, quarter_tex=quarter,
                               soft_tex=soft, bloom_tex=bloom, ao_tex=ao).items():
            self.final.set_shader_input(key, value)
        self.final.set_shader_input("backdrop_inner", LVecBase3f(0.80, 0.745, 0.665))
        self.final.set_shader_input("backdrop_outer", LVecBase3f(0.40, 0.345, 0.295))
        self.lens_quads.append(self.final)
        self.focus = LVecBase4f(55.0, 2.5, 14.0, 0.85)
        self.exposure, self.bloom = 1.0, 0.16
        for buffer in self.manager.buffers:
            buffer.set_clear_color(LColor(0, 0, 0, 0))

    def destroy(self):
        """Give back the buffers, cameras and models, so that another room can be built."""
        self.manager.ignore_all()
        self.manager.cleanup()
        for buffer in (self.mirror_buffer, self.sun_buffer, self.atlas_buffer):
            self.base.graphicsEngine.remove_window(buffer)
        for node in self.cameras + [self.root]:
            node.remove_node()

    # ---------------------------------------------------------------- frame --
    def update(self, time, focus_distance=None):
        base = self.base
        lens = base.camLens
        fov = lens.get_fov()
        params = LVecBase4f(lens.get_near(), lens.get_far(), tan(radians(fov[0]) / 2), tan(radians(fov[1]) / 2))
        for quad in self.lens_quads:
            quad.set_shader_input("lens", params)
        if focus_distance is not None:
            self.focus[0] = focus_distance
            self.focus[1] = focus_distance * 0.07
            self.focus[2] = focus_distance * 0.28
        self.final.set_shader_input("focus", self.focus)
        aspect = base.win.get_x_size() / max(1, base.win.get_y_size())
        self.final.set_shader_input("look", LVecBase4f(self.exposure, self.bloom, aspect, 0))

        self._update_reflection()
        render = base.render
        render.set_shader_input("time", float(time))
        render.set_shader_input("camera_pos", LVecBase3f(base.camera.get_pos(render)))

        for i, light in enumerate(self.lights):
            if not light.flicker:
                continue
            wobble = (np.sin(time * 7.3 + i * 2.1) * 0.5 + np.sin(time * 13.1 + i * 5.7) * 0.3
                      + np.sin(time * 2.9 + i) * 0.4)
            power = light.intensity * (1.0 + light.flicker * wobble)
            self.light_color[i] = LVecBase4f(*[c * power for c in light.colour], self.slots[i])
