"""Export the restaurant as a single .glb file (Blender, Unity, Godot, 3D Viewer).

    python export_model.py                      -> model/lantern_house.glb
    python export_model.py some/other/file.glb

The model carries geometry, textures, normal maps, vertex tints and glowing
materials. The viewer's lamps, soft shadows and reflections are render effects
and are not part of the file.
"""

import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lantern_house import scene, textures
from lantern_house.materials import MATERIALS

TEXTURE_SIZE = 512
FLOAT, UINT32 = 5126, 5125
ARRAY_BUFFER, ELEMENT_BUFFER = 34962, 34963


class GlbWriter:
    def __init__(self):
        self.blob = bytearray()
        self.views, self.accessors, self.images, self.textures, self.materials = [], [], [], [], []
        self.image_ids = {}

    def view(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        entry = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            entry["target"] = target
        self.blob += data
        self.views.append(entry)
        return len(self.views) - 1

    def accessor(self, array, component, kind, target, bounds=False):
        entry = {"bufferView": self.view(array.tobytes(), target), "componentType": component,
                 "count": len(array), "type": kind}
        if bounds:
            entry["min"], entry["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def texture(self, key, pixels):
        if key not in self.image_ids:
            image = Image.fromarray(pixels[::-1])       # glTF images start at the top row
            image = image.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "PNG", optimize=True)
            self.images.append({"bufferView": self.view(buffer.getvalue()), "mimeType": "image/png", "name": key})
            self.textures.append({"source": len(self.images) - 1, "sampler": 0})
            self.image_ids[key] = len(self.textures) - 1
        return self.image_ids[key]

    def material(self, name):
        spec = MATERIALS[name]
        albedo, normal = textures.generate(spec.texture)
        base = self.texture(spec.texture, albedo)
        roughness = float(np.clip(normal[..., 3].mean() / 255.0 * spec.roughness, 0.05, 1.0))
        entry = {
            "name": name,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": base}, "roughnessFactor": round(roughness, 3),
                                     "metallicFactor": spec.metallic},
            "normalTexture": {"index": self.texture(spec.texture + "_normal", normal[..., :3])},
            "doubleSided": spec.two_sided,
        }
        if spec.emission:
            entry["emissiveTexture"] = {"index": base}
            entry["emissiveFactor"] = [1.0, 0.82, 0.58]
            strength = min(spec.emission, 4.0)
            entry["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        if name == "water":
            entry["alphaMode"] = "BLEND"
            entry["pbrMetallicRoughness"] = {"baseColorFactor": [0.02, 0.08, 0.08, 0.6], "roughnessFactor": 0.05,
                                             "metallicFactor": 0.0}
            entry.pop("normalTexture")
        self.materials.append(entry)
        return len(self.materials) - 1


def export(path):
    builder, _ = scene.build()
    writer = GlbWriter()
    meshes, nodes = [], []
    material_ids = {}
    for (name, _casts), group in sorted(builder.groups.items()):
        positions, normals, uvs, colours, triangles = group.arrays()
        # Z-up (viewer) to Y-up (glTF); flip v; vertex tints must be linear.
        positions = np.stack([positions[:, 0], positions[:, 2], -positions[:, 1]], 1).astype(np.float32)
        normals = np.stack([normals[:, 0], normals[:, 2], -normals[:, 1]], 1)
        normals = (normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)).astype(np.float32)
        uvs = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], 1).astype(np.float32)
        linear = colours.astype(np.float32)
        linear[:, :3] = linear[:, :3] ** 2.2
        if name not in material_ids:
            material_ids[name] = writer.material(name)
        primitive = {
            "attributes": {
                "POSITION": writer.accessor(positions, FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
                "NORMAL": writer.accessor(normals, FLOAT, "VEC3", ARRAY_BUFFER),
                "TEXCOORD_0": writer.accessor(uvs, FLOAT, "VEC2", ARRAY_BUFFER),
                "COLOR_0": writer.accessor(linear, FLOAT, "VEC4", ARRAY_BUFFER),
            },
            "indices": writer.accessor(triangles.astype(np.uint32).reshape(-1), UINT32, "SCALAR", ELEMENT_BUFFER),
            "material": material_ids[name],
        }
        meshes.append({"name": name, "primitives": [primitive]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})

    document = {
        "asset": {"version": "2.0", "generator": "Lantern House"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0, "scenes": [{"name": "Lantern House", "nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": writer.materials, "textures": writer.textures,
        "images": writer.images, "samplers": [{"wrapS": 10497, "wrapT": 10497, "magFilter": 9729, "minFilter": 9987}],
        "accessors": writer.accessors, "bufferViews": writer.views,
        "buffers": [{"byteLength": len(writer.blob)}],
    }
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    body = bytes(writer.blob) + b"\0" * (-len(writer.blob) % 4)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(header) + 8 + len(body)))
        file.write(struct.pack("<I4s", len(header), b"JSON") + header)
        file.write(struct.pack("<I4s", len(body), b"BIN\0") + body)
    print(f"Wrote {path}  ({path.stat().st_size / 1e6:.1f} MB, {builder.triangle_count():,} triangles)")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent / "model" / "lantern_house.glb"
    export(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default)
