"""OAEF: Object-Aware Epipolar Fusion for multi-view consistent object segmentation.

CAD-template-conditioned multi-object segmentation over a calibrated camera rig.
Views exchange evidence along epipolar lines and the objects compete in one
per-pixel softmax, so the labelling is consistent across views.

Entry points live in ``scripts/`` (train_epi.py, infer_multiobj.py, ...).
"""
