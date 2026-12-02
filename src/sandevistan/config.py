"""Tunable parameters for the Sandevistan effect."""

from __future__ import annotations

from dataclasses import dataclass

MOTION_MODES = ("homography", "dense", "none")
TIME_INTERP = ("flow", "blend", "nearest")


@dataclass
class EffectConfig:
    # Trail
    trail_half_life: float = 0.30
    """Seconds for the afterimage trail's opacity to halve. Larger = longer trail."""
    stamp_opacity: float = 0.75
    """Opacity of each afterimage as it is laid down."""
    rim_strength: float = 0.55
    """Brightness of the colored outline around each afterimage."""
    tint_strength: float = 0.9
    """0 = grayscale afterimages, 1 = fully tinted by the palette."""
    glow_strength: float = 0.55
    """Bloom added around the trail."""

    # Color
    palette: str = "edgerunners"
    hue_speed: float = 0.9
    """Palette cycles per second. Color is a continuous function of time."""

    # Background
    green_strength: float = 1.0
    """How fully the background is graded green while the effect is active."""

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

    # Mask
    mask_dilate: int = 2
    """Pixels to grow the person mask so no green fringe shows on their edges."""

    # Time dilation
    time_scale: float = 0.25
    """World speed while the effect is on: 1 = normal speed, 0 = frozen. The
    person always moves in real time."""
    max_lag: float = 4.0
    """Longest the world may fall behind real time, in seconds. Reaching it
    overheats the effect. Memory: about W x H x 4 bytes per buffered frame."""
    time_interp: str = "flow"
    """How the slowed world is filled in between real frames: 'flow'
    (motion-compensated), 'blend' (cross-fade) or 'nearest' (stepped)."""
