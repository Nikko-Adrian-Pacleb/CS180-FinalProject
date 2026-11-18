"""Sandevistan: world-anchored afterimage trails from ordinary video.

Organizing idea: afterimages belong to the *world*, not the screen. Every
afterimage is stored with a homography to a shared world canvas and is
re-projected into the current view each frame. A static camera is the special
case where every homography is the identity.

Conventions used everywhere in this package:
  * Images are RGB (not OpenCV's BGR). `sandevistan.io` converts at the edges.
  * uint8 images are sRGB encoded; float32 images are linear light in [0, 1].
  * Alpha mattes are float32 (H, W) in [0, 1].
  * A homography `H` maps frame pixels -> canvas pixels (homogeneous 3x3).
    The canvas uses the coordinates of the reference frame (frame 0).

See docs/ARCHITECTURE.md for the full picture.
"""

__version__ = "0.1.0"
