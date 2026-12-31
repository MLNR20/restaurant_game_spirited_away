"""Surface materials used by the models.

`tile` is how many metres one repeat of the texture covers. `emission` makes a
surface glow (lantern paper, windows, bulbs).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    texture: str
    tile: float = 1.0
    roughness: float = 1.0      # multiplies the roughness stored in the texture
    metallic: float = 0.0
    emission: float = 0.0
    bump: float = 1.0           # normal map strength
    two_sided: bool = False
    casts_shadow: bool = True
    translucency: float = 0.0   # light passing through (leaves)
    mirror: float = 0.0         # sharpness of reflections on polished floors


MATERIALS = {
    # Wood
    "oak": Material("planks", tile=2.4, roughness=0.92, mirror=1.0),
    "walnut": Material("walnut", tile=1.4),
    "walnut_frame": Material("walnut", tile=1.4, casts_shadow=False),
    "hinoki": Material("hinoki", tile=1.4),
    "lacquer": Material("lacquer", tile=1.2),
    "black_lacquer": Material("ceramic", tile=0.8, roughness=1.5),
    # Floors and walls
    "tatami": Material("tatami", tile=1.0),
    "slate": Material("slate", tile=1.8, mirror=0.6),
    "plaster": Material("plaster", tile=2.2),
    "granite": Material("granite", tile=1.0),
    "rooftile": Material("rooftile", tile=1.0),
    # Garden
    "moss": Material("moss", tile=1.3),
    "gravel": Material("gravel", tile=1.1),
    "soil": Material("soil", tile=0.6),
    "leaf": Material("leaf", tile=0.2, two_sided=True, translucency=0.45),
    "bamboo": Material("bamboo", tile=0.8),
    # Household
    "fabric": Material("fabric", tile=0.32),
    "cloth_sheet": Material("fabric", tile=0.32, two_sided=True),
    "noren": Material("noren", two_sided=True),
    "ceramic": Material("ceramic", tile=0.5),
    "metal": Material("metal", tile=0.5, metallic=1.0),
    "brass": Material("metal", tile=0.5, metallic=1.0, roughness=0.75),
    "straw": Material("tatami", tile=0.45),
    # Art
    "scroll": Material("scroll"),
    "print_sun": Material("print_sun"),
    "print_bamboo": Material("print_bamboo"),
    # Light sources
    "paper_glow": Material("washi", tile=0.6, emission=1.9, casts_shadow=False),
    "paper_soft": Material("washi", tile=0.6, emission=0.92, casts_shadow=False),
    "paper_dim": Material("washi", tile=0.6, emission=0.55, casts_shadow=False),
    "shoji_glow": Material("shoji_art", emission=0.78, casts_shadow=False),
    "moon_glow": Material("moon_art", emission=0.74, casts_shadow=False),
    "red_glow": Material("lantern_red", tile=0.5, emission=1.35, casts_shadow=False),
    "flame": Material("ceramic", tile=0.2, emission=6.0, casts_shadow=False),
    # Drawn with its own shader
    "water": Material("ceramic", casts_shadow=False),
}
