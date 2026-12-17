"""Backbone input normalisation (ImageNet stats)."""
import numpy as np

NORM_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], np.float32)
