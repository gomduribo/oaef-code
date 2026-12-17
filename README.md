# OAEF: Object-Aware Epipolar Fusion for Multi-View Consistent Object Segmentation

**Youngbo Song, Byeonggyeol Choi, Jongwoo Lim** — Seoul National University

[Project page](https://gomduribo.github.io/oaef/) · Paper (TODO: arXiv link)

Given calibrated RGB views and the CAD model of each object, OAEF segments every
object in every view. Views exchange evidence along epipolar lines, and the objects
compete in one per-pixel softmax, so the masks agree across cameras and two look-alike
objects stay apart.

This repository contains the model, the inference and evaluation code behind Table 1
(DexYCB, HO-Cap), and the two-stage training code.

## Installation

```bash
conda create -n oaef python=3.10 -y && conda activate oaef
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118   # we used torch 2.7.1 + cu118
pip install -e .                     # model package (src/mv_consistent_mask)
pip install -e ".[render,train]"     # optional: nvdiffrast/trimesh for rendering, wandb for training logs
```

All scripts run from `scripts/` (they import each other by file name):

```bash
cd scripts
```

## Checkpoints

Download the files below into `ckpts/` at the repository root (TODO: add the links).

| File | Size | What it is |
|---|---|---|
| `ccmp_base.pth` | 6.2 GB | Frozen base segmentation model (DINOv3 encoders + mask head). Loaded with `--ckpt_path`. |
| `oaef_final.pth` | 98 MB | **Final model (Table 1)**: OAEF, template pooling, cross-object decoder, background logit. Loaded with `--fusion_ckpt`. |
| `oaef_stage1_avg.pth` | — | (optional) Stage-1 weights averaged over epochs 2–13, the starting point of stage 2. |

The templates used for Table 1 (16 CAD renders per object) can be downloaded as well
(TODO: link): `cad_src_dexycb_cnosall/` and `cad_src_hocap_cnos/`.

## Inference on your own scene

A scene directory looks like this:

```
<scene>/
  rgb/<camera>/<frame>.png
  calibration.yaml     # resolution: [W, H]; cameras: {<camera>: {K: 3x3, T: 4x4 world->camera, metres}}
  objects.yaml         # model_dir: <dir>; objects: {1: {name, mesh}, 2: ...}
```

Render 16 templates for each object once (needs `nvdiffrast` and a GPU):

```bash
python -m mv_consistent_mask.onboarding.build_shape_prior \
    --mesh /path/to/obj.obj --out ../data/cad_src/<obj>/shape_prior \
    --ckpt_path ../ckpts/ccmp_base.pth --image_size 512 --save_images
```

Then run (object directories in the order of `objects.yaml`):

```bash
python infer_multiobj.py --scene <scene> \
    --ckpt_path ../ckpts/ccmp_base.pth --fusion_ckpt ../ckpts/oaef_final.pth \
    --cad_src_dirs ../data/cad_src/<obj1>/shape_prior ../data/cad_src/<obj2>/shape_prior \
    --n_templates 16 --image_size 768 --no_prior \
    --out_dir ../outputs/<scene_name>
```

The output `masks/<camera>/<frame>.png` is a label map whose pixel values are the
object ids in `objects.yaml` (0 = background).

## Evaluation (Table 1)

### 1. Convert the datasets to scene directories

```bash
# DexYCB, s0 test split, every third frame (160 scenes)
python gen_data/dexycb_to_scene.py --root $DEXYCB --index <s0_test_index.json> \
    --stride 3 --out_root ../data/dexycb_scenes

# HO-Cap, object-detection test split (16 scenes)
python gen_data/hocap_to_scene.py --hocap_root $HOCAP --out_root ../data/hocap_scenes
```

### 2. Run the model

```bash
python run_dexycb_scenes.py --scene_root ../data/dexycb_scenes \
    --cad_src_root ../data/cad_src_dexycb_cnosall \
    --base_ckpt ../ckpts/ccmp_base.pth --fusion_ckpt ../ckpts/oaef_final.pth \
    --image_size 768 --n_templates 16 --no_prior --no_vis \
    --out_root ../outputs/dexycb [--shard i --n_shards N]
```

The same command with `hocap_scenes` and `cad_src_hocap_cnos` runs HO-Cap.

### 3. Score

```bash
# mIoU, AR@tau
python score_scenes.py --scene_root ../data/dexycb_scenes --pred Ours=../outputs/dexycb \
    --out ../outputs/dexycb_scores.json
# AV-R@50, O-IoU (each object scored jointly over the views where it is visible)
python score_allview.py --scene_root ../data/dexycb_scenes --pred Ours=../outputs/dexycb \
    --out ../outputs/dexycb_allview.json
```

## Training

The encoders and the mask head of the base model stay frozen throughout.
Each step uses 6 views of one scene and 16 random templates per object.
Training ran on a single NVIDIA A100 (80 GB): about 70 h for stage 1 and 10 h for stage 2.

### Data

- **GSO multi-view scenes.** `gen_data/rerender_gso.py` renders multi-object Google
  Scanned Objects scenes from 8 cameras with nvdiffrast (TODO: source of the scene
  layouts `states.json`). Then build the index:
  ```bash
  python gen_data/rerender_gso.py --gso_root $GSO --out_root ../data/gso_nvdr8 --n_views 8 --max_scenes 6000
  python gso_dataset.py build_mo --root ../data/gso_nvdr8 --out_prefix gso_nvdr8_mo
  ```
- **HouseCat6D** (stage 2 only):
  ```bash
  python housecat6d_prep.py --help    # raw train zips + BOP test split -> one layout
  ```

### Stage 1: OAEF and template pooling, synthetic scenes, cross-entropy only

```bash
python train_epi.py --dataset gso --multiobj \
    --root ../data/gso_nvdr8 --index gso_nvdr8_mo_train.json --val_index gso_nvdr8_mo_val.json \
    --ckpt_path ../ckpts/ccmp_base.pth --out_dir ../runs/stage1 \
    --image_size 512 --n_templates 16 --rand_templates --max_views 6 \
    --epi_template 256 --lr 1e-4 --epochs 14 --grad_accum 4 --save_steps 500

python avg_ckpts.py --out ../runs/stage1/epi_avg_ep002-013.pth ../runs/stage1/epi_ep0{02..13}.pth
```

### Stage 2: + cross-object decoder and background logit, GSO + 20% HouseCat6D

```bash
python train_epi.py --dataset gso --multiobj \
    --root ../data/gso_nvdr8 --index gso_nvdr8_mo_train.json \
    --hc_root ../data/housecat6d_proc --hc_frac 0.2 --hc_views 6 --hc_min_angle 20 \
    --ckpt_path ../ckpts/ccmp_base.pth --init_ckpt ../runs/stage1/epi_avg_ep002-013.pth \
    --out_dir ../runs/stage2 \
    --image_size 512 --n_templates 16 --rand_templates --max_views 6 \
    --epi_template 256 --obj_mixer 2 --mo_dice_w 1.0 --boundary_w 1.0 --fusion_grad_ckpt \
    --lr 3e-5 --epochs 2 --grad_accum 4 --save_steps 500
```

The final model is `runs/stage2/epi_ep001.pth`. Add `--wandb` to either stage to log
to Weights & Biases.

## Acknowledgements

The DINOv3 layers in `src/mv_consistent_mask/nets/backbones/dinov3_layers` are from
[DINOv3](https://github.com/facebookresearch/dinov3) and are covered by its license.
Training data comes from [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
and [HouseCat6D](https://sites.google.com/view/housecat6d).

## Citation

```bibtex
TODO
```

## License

TODO
