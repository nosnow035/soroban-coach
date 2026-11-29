"""珠算システムv3 (Python版) - the AR abacus coach of 珠算システムv3, without TouchDesigner.

Modules
  config        settings (config.json; the parameters of the TouchDesigner components)
  camera        the webcam, read on its own thread
  hands         MediaPipe Hands -> 21 landmarks per hand (normalised, y down)
  abacus_lib    board geometry: AR markers, homography, ROI, marker-free tracking
  bead_reader   rule-based board reader (colour), kept as the CNN's cross-check
  slot_reader   CNN board reader (models/slot_cnn.onnx) and layout calibration
  detector      board tracking + operation-completion detection + board reading
  coach_plan    the coaching plan (pure functions, unchanged from TouchDesigner)
  coach         the coaching session: steps, guard, log, texts for the screen
  fingers       finger marks and their legend (assets/finger_*.png)
  render        the 1280 x 720 screen (drawn abacus, camera + AR, texts, stamp)
  text          Japanese text with Pillow (Meiryo), cached
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts):
    """A path relative to the folder of the Python version (where main.py is)."""
    p = os.path.join(*parts)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))
