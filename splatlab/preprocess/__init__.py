"""Preprocessing: video -> frames, optional deblur, and COLMAP/glomap SfM.

Static-scene assumption: there is NO dynamic-object masking here (the legacy Vid2Sim
SAM2 masking stage is intentionally dropped). See docs/WORKFLOW.md.
"""
