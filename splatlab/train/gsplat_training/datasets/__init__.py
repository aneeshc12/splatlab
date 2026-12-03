"""COLMAP dataset loading for the owned gsplat trainers.

`colmap.py` provides the `Parser` (reads a COLMAP `sparse/0` model) and `Dataset`
(per-view images + poses). `normalize.py` / `traj.py` are the scene-normalization and
camera-trajectory helpers used by the trainers.
"""
