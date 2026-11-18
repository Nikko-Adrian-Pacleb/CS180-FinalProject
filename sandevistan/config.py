"""All tunable parameters, in two dataclasses: the trail and the look.

Every ablation in docs/EVALUATION.md is one field flipped here, e.g.
`--set look.linear=false` or `--set trail.spawn=time` on the command line.

Pixel-sized look parameters are given for 1080p footage and are scaled by
(frame height / 1080) at render time, so a preset looks the same at any size.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TrailConfig:
    spawn: str = "distance"    # "distance" (ours) | "time" (baseline)
    interval: int = 4          # time mode: frames between copies
    spacing: float = 0.38      # distance mode: gap between copies, in subject heights,
    #                            measured on the world canvas (so pans never trigger copies)
    min_speed: float = 0.0     # activation: only spawn above this speed (subject heights / second)
    lifetime: float = 0.9      # seconds an afterimage lives
    max_count: int = 14        # hard cap on live afterimages
    opacity: float = 0.9       # opacity at birth
    fade_gamma: float = 1.4    # opacity = opacity * (1 - age/lifetime) ** fade_gamma
    hue_mode: str = "age"      # "age": hue slides as a copy ages | "index": fixed hue per copy
    hue_start: float = 0.36    # hue of the newest copy (0=red, 0.33=green, 0.5=cyan, 0.66=blue)
    hue_range: float = 0.55    # age mode: hue travelled over a lifetime
    hue_step: float = 0.07     # index mode: hue change per copy
    min_area: float = 0.001    # ignore frames where the subject covers less than this fraction


@dataclass
class LookConfig:
    linear: bool = True            # composite in linear light (False = naive sRGB math, ablation)
    blend: str = "over"            # "over" (Porter-Duff) | "add" (light adds up)
    hard_mask: bool = False        # ablation: binarize the matte
    # --- afterimage tint ---
    tint_strength: float = 0.9     # 0 = original colors, 1 = pure hue-tinted luminance
    tint_gain: float = 1.7         # brightness of the tinted copy
    tint_lift: float = 0.04        # floor so dark clothing still glows
    # --- neon rim: band-pass (Laplacian) of the matte ---
    rim_strength: float = 1.4
    rim_sigma: float = 2.0         # px at 1080p
    # --- bloom: Gaussian pyramid of the afterimage layer added back in ---
    bloom_strength: float = 0.7
    bloom_levels: int = 5
    # --- chromatic fringing: R and B pushed apart (inverse of Prokudin-Gorskii alignment) ---
    fringe_px: float = 3.0         # px at 1080p
    # --- world grade (the matte lets us grade the world and subject separately) ---
    world_exposure: float = 0.5
    world_tint: tuple = (0.72, 1.0, 0.92)   # teal-green multiplier
    world_saturation: float = 0.75
    grade_follow_activity: bool = True      # fade the grade in only while a trail is alive
    # --- live subject ---
    subject_gain: float = 1.05
    subject_blend: str = "over"    # "over" | "laplacian" (multiresolution seams; for ungraded clone shots)
    blend_levels: int = 4


@dataclass
class Config:
    trail: TrailConfig = field(default_factory=TrailConfig)
    look: LookConfig = field(default_factory=LookConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        for section, values in d.items():
            sub = getattr(cfg, section)
            for key, value in values.items():
                if not hasattr(sub, key):
                    raise KeyError(f"unknown config field {section}.{key}")
                setattr(sub, key, _coerce(getattr(sub, key), value))
        return cfg

    @classmethod
    def load(cls, name_or_path: str = "sandevistan") -> "Config":
        """Load a named preset (see PRESETS) or a JSON file with the same shape."""
        if name_or_path in PRESETS:
            return cls.from_dict(PRESETS[name_or_path])
        return cls.from_dict(json.loads(Path(name_or_path).read_text()))

    def override(self, assignments) -> "Config":
        """Apply `section.field=value` strings (the CLI's --set flag)."""
        for item in assignments or []:
            path, _, raw = item.partition("=")
            section, _, key = path.strip().partition(".")
            sub = getattr(self, section)
            if not hasattr(sub, key):
                raise KeyError(f"unknown config field {path}")
            setattr(sub, key, _coerce(getattr(sub, key), raw.strip()))
        return self


def _coerce(current, value):
    """Convert `value` (possibly a CLI string) to the type of the current default."""
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, (tuple, list)):
        if isinstance(value, str):
            value = [float(v) for v in value.strip("()[]").split(",")]
        return tuple(value)
    return str(value)


# Named presets. Each is a partial dict layered over the defaults above.
PRESETS = {
    # The full look: the default.
    "sandevistan": {},
    # A lighter version for bright scenes.
    "subtle": {
        "look": {"world_exposure": 0.8, "bloom_strength": 0.4, "rim_strength": 0.8, "fringe_px": 1.5},
        "trail": {"opacity": 0.7},
    },
    # Plain untinted echo of the cut-out subject: what masking alone buys you.
    "echo_plain": {
        "look": {"tint_strength": 0.0, "rim_strength": 0.0, "bloom_strength": 0.0, "fringe_px": 0.0,
                 "world_exposure": 1.0, "world_tint": (1.0, 1.0, 1.0), "world_saturation": 1.0},
        "trail": {"spawn": "time"},
    },
    # Realistic clone shot: no trail, no grade, multiresolution seams.
    "clones_real": {
        "look": {"world_exposure": 1.0, "world_tint": (1.0, 1.0, 1.0), "world_saturation": 1.0,
                 "subject_gain": 1.0, "subject_blend": "laplacian", "bloom_strength": 0.0},
        "trail": {"max_count": 0},
    },
}
