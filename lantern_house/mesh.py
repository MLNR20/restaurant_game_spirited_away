"""A small modelling kit: rounded boxes, turned shapes, tubes, leaves.

Pure NumPy (no graphics library), so the same model can be rendered or exported.
The world is Z-up and measured in metres. Geometry is merged by material, which
keeps the whole restaurant down to a few dozen draw calls.
"""

import numpy as np

from .materials import MATERIALS

WHITE = (255, 255, 255)


def rot_x(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(length, 1e-12)


def _grid_triangles(rows, cols):
    """Two triangles per cell of a rows x cols vertex grid."""
    index = np.arange(rows * cols).reshape(rows, cols)
    a, b = index[:-1, :-1].ravel(), index[1:, :-1].ravel()
    c, d = index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


class Light:
    def __init__(self, position, colour, intensity, radius, shadow=False, flicker=0.0):
        self.position = tuple(float(c) for c in position)
        self.colour = colour
        self.intensity = intensity
        self.radius = radius
        self.shadow = shadow
        self.flicker = flicker


class Group:
    """All geometry that shares one material."""

    def __init__(self):
        self.parts = []
        self.count = 0

    def arrays(self):
        positions, normals, uvs, colours, triangles = zip(*self.parts)
        return (np.concatenate(positions), np.concatenate(normals), np.concatenate(uvs),
                np.concatenate(colours), np.concatenate(triangles))


class Builder:
    def __init__(self, seed=7):
        self.groups = {}      # (material, casts_shadow) -> Group
        self.lights = []
        self.rng = np.random.default_rng(seed)

    def light(self, position, colour, intensity, radius, shadow=False, flicker=0.0):
        self.lights.append(Light(position, colour, intensity, radius, shadow, flicker))

    # ------------------------------------------------------------------ core --
    def add(self, material, positions, normals, uvs, triangles, colour=WHITE,
            cast=None, fix_winding=True):
        spec = MATERIALS[material]
        positions = np.asarray(positions, float)
        normals = np.asarray(normals, float)
        uvs = np.asarray(uvs, float)
        triangles = np.asarray(triangles, np.int64).reshape(-1, 3).copy()
        if fix_winding and len(triangles):
            p0, p1, p2 = (positions[triangles[:, i]] for i in range(3))
            face = np.cross(p1 - p0, p2 - p0)
            wanted = normals[triangles].sum(axis=1)
            flip = (face * wanted).sum(axis=1) < 0
            triangles[flip] = triangles[flip][:, [0, 2, 1]]
        colour = np.asarray(colour, float) / 255.0
        if colour.ndim == 1:
            colour = np.tile(colour, (len(positions), 1))
        if colour.shape[1] == 3:
            colour = np.concatenate([colour, np.ones((len(colour), 1))], axis=1)
        key = (material, spec.casts_shadow if cast is None else cast)
        group = self.groups.setdefault(key, Group())
        group.parts.append((positions, normals, uvs, colour, triangles + group.count))
        group.count += len(positions)

    def triangle_count(self):
        return sum(len(t[4]) for g in self.groups.values() for t in g.parts)

    # ----------------------------------------------------------------- shapes --
    def box(self, material, center, size, colour=WHITE, bevel=0.015, rot=None,
            cast=None, grain=True):
        """A box with rounded edges. Rounded edges catch the light like real ones."""
        center = np.asarray(center, float)
        size = np.asarray(size, float)
        half = size / 2.0
        b = max(0.0, min(bevel, half.min() * 0.95))
        tile = MATERIALS[material].tile

        def samples(h):
            if b <= 0:
                return np.array([-h, h])
            return np.array([-h, -h + b * 0.45, -h + b, h - b, h - b * 0.45, h])

        for axis in range(3):
            a1, a2 = ((1, 2), (0, 2), (0, 1))[axis]
            for sign in (-1.0, 1.0):
                s1, s2 = samples(half[a1]), samples(half[a2])
                g1, g2 = np.meshgrid(s1, s2, indexing="ij")
                p = np.zeros((g1.size, 3))
                p[:, axis] = sign * half[axis]
                p[:, a1] = g1.ravel()
                p[:, a2] = g2.ravel()
                inner = np.clip(p, -(half - b), half - b)
                offset = p - inner
                length = np.linalg.norm(offset, axis=1, keepdims=True)
                face = np.zeros(3)
                face[axis] = sign
                normal = np.where(length > 1e-9, offset / np.maximum(length, 1e-9), face)
                q = inner + normal * b

                world = q + center
                if axis == 0:
                    u, v, du, dv = sign * world[:, 1], world[:, 2], size[1], size[2]
                elif axis == 1:
                    u, v, du, dv = -sign * world[:, 0], world[:, 2], size[0], size[2]
                else:
                    u, v, du, dv = world[:, 0], sign * world[:, 1], size[0], size[1]
                if grain and dv > du:
                    u, v = v, u
                if rot is not None:
                    q = q @ rot.T
                    normal = normal @ rot.T
                self.add(material, q + center, normal, np.stack([u, v], 1) / tile,
                         _grid_triangles(len(s1), len(s2)), colour, cast)

    def lathe(self, material, profile, center=(0, 0, 0), colour=WHITE, segments=28,
              rot=None, cast=None, scale=(1.0, 1.0)):
        """Revolve a list of (radius, height) points around the vertical axis.

        `colour` may be a function of the local z values, for glow gradients.
        `scale` squashes the circle into an ellipse.
        """
        profile = np.asarray(profile, float)
        center = np.asarray(center, float)
        tile = MATERIALS[material].tile
        step = np.diff(profile, axis=0)
        length = np.linalg.norm(step, axis=1)
        keep = length > 1e-9
        starts, ends = profile[:-1][keep], profile[1:][keep]
        step, length = step[keep], length[keep]
        seg_normal = np.stack([step[:, 1], -step[:, 0]], 1) / length[:, None]
        travelled = np.concatenate([[0.0], np.cumsum(length)])

        theta = np.linspace(0.0, 2 * np.pi, segments + 1)
        cos, sin = np.cos(theta), np.sin(theta)
        around = theta / (2 * np.pi) * max(1, round(2 * np.pi * profile[:, 0].max() / tile))

        def smoothed(i, j):
            if 0 <= j < len(seg_normal) and seg_normal[i] @ seg_normal[j] > np.cos(np.radians(48)):
                return _unit(seg_normal[i] + seg_normal[j])
            return seg_normal[i]

        for i in range(len(starts)):
            positions, normals, uvs = [], [], []
            for point, normal, along in ((starts[i], smoothed(i, i - 1), travelled[i]),
                                         (ends[i], smoothed(i, i + 1), travelled[i + 1])):
                r, z = point
                positions.append(np.stack([r * cos * scale[0], r * sin * scale[1], np.full_like(cos, z)], 1))
                normals.append(np.stack([normal[0] * cos / scale[0], normal[0] * sin / scale[1],
                                         np.full_like(cos, normal[1])], 1))
                uvs.append(np.stack([around, np.full_like(cos, along / tile)], 1))
            positions = np.concatenate(positions)
            normals = _unit(np.concatenate(normals))
            tint = colour(positions[:, 2]) if callable(colour) else colour
            if rot is not None:
                positions = positions @ rot.T
                normals = normals @ rot.T
            self.add(material, positions + center, normals, np.concatenate(uvs),
                     _grid_triangles(2, segments + 1), tint, cast)

    def cylinder(self, material, base, radius, height, colour=WHITE, segments=20,
                 bevel=0.008, top_radius=None, rot=None, cast=None):
        top = radius if top_radius is None else top_radius
        b = max(0.0, min(bevel, radius * 0.4, top * 0.4, height * 0.4))
        profile = [(0, 0), (radius - b, 0), (radius, b), (top, height - b), (top - b, height), (0, height)]
        self.lathe(material, profile, base, colour, segments, rot, cast)

    def torus(self, material, center, radius, thickness, colour=WHITE, segments=32,
              sides=8, rot=None, cast=None):
        t = np.linspace(0.0, 2 * np.pi, sides + 1)
        profile = np.stack([radius + thickness * np.cos(t), thickness * np.sin(t)], 1)
        self.lathe(material, profile, center, colour, segments, rot, cast)

    def tube(self, material, points, radius, colour=WHITE, segments=8, caps=True, cast=None):
        """Sweep a circle along a path. `radius` may vary per point."""
        points = np.asarray(points, float)
        count = len(points)
        radius = np.broadcast_to(np.asarray(radius, float), (count,))
        tile = MATERIALS[material].tile
        tangent = _unit(np.gradient(points, axis=0))
        helper = np.array([0.0, 0, 1]) if abs(tangent[0, 2]) < 0.9 else np.array([1.0, 0, 0])
        normal = _unit(np.cross(tangent[0], helper))
        theta = np.linspace(0.0, 2 * np.pi, segments + 1)
        positions, normals, uvs = [], [], []
        travelled = 0.0
        for i in range(count):
            normal = _unit(normal - tangent[i] * (normal @ tangent[i]))
            side = np.cross(tangent[i], normal)
            ring = np.cos(theta)[:, None] * normal + np.sin(theta)[:, None] * side
            if i:
                travelled += np.linalg.norm(points[i] - points[i - 1])
            positions.append(points[i] + ring * radius[i])
            normals.append(ring)
            uvs.append(np.stack([theta / (2 * np.pi), np.full_like(theta, travelled / tile)], 1))
        self.add(material, np.concatenate(positions), np.concatenate(normals), np.concatenate(uvs),
                 _grid_triangles(count, segments + 1), colour, cast)
        if caps:
            for end, direction in ((0, -tangent[0]), (count - 1, tangent[-1])):
                if radius[end] <= 1e-4:
                    continue
                ring = positions[end]
                cap = np.concatenate([points[end][None], ring])
                n = len(ring)
                tris = [(0, i + 1, i + 2) for i in range(n - 1)]
                self.add(material, cap, np.tile(direction, (len(cap), 1)), cap[:, :2] / tile,
                         tris, colour, cast)

    def sphere(self, material, center, radii, colour=WHITE, segments=18, rings=12,
               rot=None, lumps=0.0, cast=None):
        """An ellipsoid; `lumps` roughens it into a rock or a moss mound."""
        radii = np.broadcast_to(np.asarray(radii, float), (3,))
        theta = np.linspace(0.0, 2 * np.pi, segments + 1)
        phi = np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
        p, t = np.meshgrid(phi, theta, indexing="ij")
        direction = np.stack([np.cos(p) * np.cos(t), np.cos(p) * np.sin(t), np.sin(p)], -1).reshape(-1, 3)
        stretch = np.ones(len(direction))
        if lumps:
            for _ in range(5):
                axis = _unit(self.rng.normal(size=3))
                stretch += lumps * np.sin(direction @ axis * self.rng.uniform(2.5, 6.5)
                                          + self.rng.uniform(0, 6.3)) * 0.45
        positions = direction * stretch[:, None] * radii
        normals = _unit(direction / radii)
        if lumps:
            shaped = positions.reshape(rings + 1, segments + 1, 3)
            du = np.roll(shaped, -1, 1) - np.roll(shaped, 1, 1)
            dv = np.gradient(shaped, axis=0)
            bent = _unit(np.cross(du, dv)).reshape(-1, 3)
            flip = np.where((bent * normals).sum(1) < 0, -1.0, 1.0)[:, None]
            bent = bent * flip
            weak = np.abs(direction[:, 2]) > 0.95
            normals = np.where(weak[:, None], normals, bent)
        if rot is not None:
            positions = positions @ rot.T
            normals = normals @ rot.T
        tile = MATERIALS[material].tile
        world = positions + np.asarray(center, float)
        around = t.reshape(-1) * radii[:2].mean() / tile
        up = p.reshape(-1) * radii[2] / tile
        self.add(material, world, normals, np.stack([around, up], 1),
                 _grid_triangles(rings + 1, segments + 1), colour, cast)

    def quad(self, material, corners, colour=WHITE, uvs=((0, 0), (1, 0), (1, 1), (0, 1)), cast=None):
        """Corners run anticlockwise as seen from the front."""
        corners = np.asarray(corners, float)
        normal = _unit(np.cross(corners[1] - corners[0], corners[3] - corners[0]))
        self.add(material, corners, np.tile(normal, (4, 1)), uvs, [(0, 1, 2), (0, 2, 3)],
                 colour, cast, fix_winding=False)

    def surface(self, material, function, nu, nv, colour=WHITE, uv_scale=(1.0, 1.0),
                uv_offset=(0.0, 0.0), cast=None):
        """A bendable sheet: `function(u, v)` returns points for u, v in 0..1."""
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
        positions = np.asarray(function(u.ravel(), v.ravel()), float)
        shaped = positions.reshape(nu + 1, nv + 1, 3)
        normals = _unit(np.cross(np.gradient(shaped, axis=0), np.gradient(shaped, axis=1))).reshape(-1, 3)
        uvs = np.stack([u.ravel() * uv_scale[0] + uv_offset[0], v.ravel() * uv_scale[1] + uv_offset[1]], 1)
        self.add(material, positions, normals, uvs, _grid_triangles(nu + 1, nv + 1), colour, cast)

    # --------------------------------------------------------------- foliage --
    def leaves(self, center, radii, count, size, colour, jitter=0.22, material="leaf",
               droop=0.0, slender=0.45):
        """A cloud of small leaves, lit as one soft volume."""
        rng = self.rng
        center = np.asarray(center, float)
        radii = np.broadcast_to(np.asarray(radii, float), (3,))
        direction = _unit(rng.normal(size=(count, 3)))
        depth = rng.uniform(0.35, 1.0, (count, 1)) ** 0.45
        base = center + direction * radii * depth
        along = _unit(rng.normal(size=(count, 3)) + direction * 0.7 - np.array([0, 0, droop]))
        side = _unit(np.cross(along, rng.normal(size=(count, 3))))
        length = size * rng.uniform(0.7, 1.3, (count, 1))
        points = np.stack([base - along * length, base + side * length * slender,
                           base + along * length, base - side * length * slender], 1).reshape(-1, 3)
        normal = _unit(direction + np.array([0, 0, 0.6]))
        shade = (0.55 + 0.45 * depth) * rng.uniform(1 - jitter, 1 + jitter, (count, 1))
        tint = np.clip(np.asarray(colour, float) * shade, 0, 255)
        offsets = np.arange(count)[:, None, None] * 4
        tris = (np.array([(0, 1, 2), (0, 2, 3)]) + offsets).reshape(-1, 3)
        uvs = np.tile([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)], (count, 1))
        self.add(material, points, np.repeat(normal, 4, axis=0), uvs, tris,
                 np.repeat(tint, 4, axis=0), fix_winding=False)

    def grass(self, center, radius, count, height, colour=(120, 148, 62)):
        rng = self.rng
        for _ in range(count):
            angle = rng.uniform(0, 2 * np.pi)
            spread = radius * np.sqrt(rng.random())
            root = np.asarray(center, float) + (np.cos(angle) * spread, np.sin(angle) * spread, 0)
            lean = np.array([np.cos(angle), np.sin(angle), 0.0]) * rng.uniform(0.2, 0.9)
            tall = height * rng.uniform(0.6, 1.35)
            side = np.array([-np.sin(angle), np.cos(angle), 0.0]) * 0.012
            middle = root + lean * tall * 0.3 + (0, 0, tall * 0.7)
            tip = root + lean * tall * 0.85 + (0, 0, tall)
            points = [root - side, root + side, middle - side * 0.6, middle + side * 0.6, tip]
            normal = _unit(lean * 0.3 + np.array([0, 0, 1.0]))
            tint = np.clip(np.asarray(colour, float) * rng.uniform(0.7, 1.25), 0, 255)
            tints = [tint * 0.55, tint * 0.55, tint, tint, tint * 1.15]
            self.add("leaf", points, np.tile(normal, (5, 1)), [(0, 0), (1, 0), (0, 0.6), (1, 0.6), (0.5, 1)],
                     [(0, 1, 3), (0, 3, 2), (2, 3, 4)], np.clip(tints, 0, 255), fix_winding=False)
