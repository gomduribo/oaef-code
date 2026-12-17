# coding=utf-8
"""Read a scene's objects.yaml.

The canonical form, which infer_epi_real.py and CNOS's render_templates_mv.py
both expect, nests the objects and resolves meshes against a model_dir:

    model_dir: ../../models
    objects:
      1: {name: 002_master_chef_can, mesh: 002_master_chef_can/textured.obj}

Older scene dirs were written as a flat {id: {...}} mapping with absolute mesh
paths. Both are accepted here so one reader serves every scene on disk.
"""
import os

import yaml


def load_objects(scene):
    """{label id (int) -> object dict} for a scene directory."""
    meta = yaml.safe_load(open(os.path.join(scene, 'objects.yaml')))
    objs = meta['objects'] if isinstance(meta, dict) and 'objects' in meta else meta
    return {int(k): v for k, v in objs.items()}


def object_ids(scene):
    return sorted(load_objects(scene))


def mesh_path(scene, obj, meta=None):
    """Absolute mesh path, whether it is stored relative to model_dir or not."""
    if meta is None:
        meta = yaml.safe_load(open(os.path.join(scene, 'objects.yaml')))
    m = obj['mesh']
    if os.path.isabs(m):
        return m
    root = meta.get('model_dir', '.') if isinstance(meta, dict) else '.'
    return os.path.normpath(os.path.join(scene, root, m))
