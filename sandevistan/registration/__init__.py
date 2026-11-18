"""Camera registration: every frame gets a homography to the shared world canvas.

    homography.py      our DLT fit and our RANSAC
    features.py        SIFT detection with the person masked out + our descriptor matching
    register.py        sequence registration: none | chained | keyframe re-anchoring
    canvas.py          canvas layout and the panorama background (mosaic)
    virtual_camera.py  pick a new, smoother camera path after filming
"""
from .homography import apply_h, corner_error, fit_homography, ransac_homography   # noqa: F401
