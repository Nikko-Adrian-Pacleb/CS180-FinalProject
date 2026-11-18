"""Person mattes.

Ours (the classic baseline we built):
    bgsub.py     clean plate from a temporal median + background subtraction
    temporal.py  optical-flow smoothing of any matte over time
Off the shelf (credit clearly in every write-up):
    learned.py   Robust Video Matting, MediaPipe

A "matter" is any callable `matter(rgb_uint8) -> alpha float32 (H, W)` with an
optional `reset()`; `get_matter(name)` builds one.
"""
from .bgsub import BgSubConfig, BgSubMatter, bgsub_alpha, median_plate   # noqa: F401
from .temporal import TemporalSmoother                                    # noqa: F401


def get_matter(name: str, **kwargs):
    """Build a learned matter by name: "rvm" or "mediapipe". (bgsub needs a plate: use BgSubMatter.)"""
    from . import learned
    if name == "rvm":
        return learned.RVMMatter(**kwargs)
    if name == "mediapipe":
        return learned.MediaPipeMatter(**kwargs)
    raise ValueError(f"unknown matting method {name!r}")
