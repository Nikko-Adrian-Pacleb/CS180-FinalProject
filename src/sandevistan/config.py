"""Tunable parameters for the Sandevistan effect."""

from __future__ import annotations

from dataclasses import dataclass

MOTION_MODES = ("homography", "dense", "none")


@dataclass
class EffectConfig:
    # Trail
    trail_half_life: float = 0.30
    """Seconds for the afterimage trail's opacity to halve. Larger = longer trail."""
    stamp_opacity: float = 0.75
    """Opacity of each afterimage as it is laid down."""
    rim_strength: float = 0.35
    """Brightness of the colored outline around each afterimage."""
    tint_strength: float = 0.9
    """0 = grayscale afterimages, 1 = fully tinted by the palette."""
    echo_brightness: float = 0.75
    """Brightness of the afterimages' colors (1 = full neon)."""
    glow_strength: float = 0.3
    """Bloom added around the trail."""

    # Color
    palette: str = "edgerunners"
    hue_speed: float = 0.9
    """Palette cycles per second. Color is a continuous function of time."""

    # Background
    green_strength: float = 1.0
    """How fully the background is graded green while the effect is active."""
    bg_brightness: float = 0.7
    """Brightness of the green background (1 = full neon)."""

    # Toggle
    transition: float = 0.45
    """Seconds to fade the effect in or out."""

    # Motion
    motion_mode: str = "homography"
    """How the trail follows the camera: 'homography' (perspective warp from
    sparse optical flow), 'dense' (homography plus a smoothed dense-flow
    residual for parallax), or 'none'."""
    feature_width: int = 640
    """Working width for sparse feature tracking."""
    flow_width: int = 320
    """Working width for dense optical flow."""

    # Gap filling between frames
    interpolate: bool = True
    """Synthesize in-between afterimages along the person's optical flow so fast
    motion leaves a continuous trail instead of separate copies."""
    inbetween_spacing: float = 7.0
    """Target pixel distance between consecutive afterimages."""
    max_inbetweens: int = 6
    echo_every: float = 0.0
    """Seconds between afterimages. 0 = a continuous, fading ribbon (a copy every
    frame, plus in-betweens). >0 = anime style: separate copies that don't
    fade, of which only the newest ``echo_count`` are kept."""
    echo_count: int = 8
    trail_right: float = 0.0
    """Afterimages drift right at this speed, in frame widths per second
    (negative = left): the look of a camera travelling along with the person,
    with the afterimages left behind in the world rushing past."""
    """How many afterimages to keep when they are spaced out (``echo_every``)."""

    # Mask
    mask_dilate: int = 2
    """Pixels to grow the person mask so no green fringe shows on their edges."""
