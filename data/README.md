# OccTHuman Training Data Preparation

Build the PHAC training and test HDF5 files locally from THuman2.0, Places, and COCO. Start each command block from the project root in the PHAC environment described in [Installation](../docs/INSTALLATION.md). The scripts below render the scans once, estimate poses, and synthesize occlusions.

## 1. Prepare the Source Datasets

Obtain [THuman2.0](https://github.com/ytrock/THuman2.0-Dataset), [Places](http://places2.csail.mit.edu/), and [COCO 2017](https://cocodataset.org/#download) from their providers under the applicable terms. Source datasets and generated HDF5 files are not distributed with this repository.

### CVPR Version and SMPL Registrations

The CVPR data preparation used SMPL meshes obtained from THuman2.0's ground-truth SMPL-X registrations through a SMPLify-X-based conversion workflow. For conversion, refer to the official [SMPL-X model transfer project](https://github.com/vchoutas/smplx/tree/main/transfer_model#smpl-x-to-smpl); alternatives include [SMPLFitter](https://github.com/isarandi/smplfitter).

The released preprocessing pipeline renders RGB and foreground masks directly from aligned textured scans. SMPL conversion, body-model files, and a SMPL UV template are not required. PHAC uses pose and bounding-box prompts; the DensePose UV maps discussed in [Section S7.4 of the paper](https://arxiv.org/html/2603.14741v1) belong to the MCLD baseline comparison.

### Input Structure

Prepare all 526 aligned textured scans (`0000` through `0525`) and the background and occluder datasets:

```text
/path/to/aligned_thuman/
├── 0000/
│   ├── 0000.obj                 # aligned textured scan, not the fitted body mesh
│   ├── material.mtl
│   └── material_0.jpeg          # use filenames referenced by the OBJ/MTL
└── ... 0525/

/path/to/places/
└── ...                         # background images, searched recursively

/path/to/coco2017/
├── train2017/
└── annotations_trainval2017/
    └── annotations/
        └── instances_train2017.json
```

`annotations_trainval2017/instances_train2017.json` is also accepted for COCO.

Set absolute paths in the current terminal:

```bash
export THUMAN_ROOT=/path/to/aligned_thuman
export OPENPOSE_ROOT=/path/to/openpose
export PLACES_ROOT=/path/to/places
export COCO_ROOT=/path/to/coco2017
export WORK_DIR="$PWD/data"
```

Install and build [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose), including its BODY_25 model weights, before the pose stage. `PYTHON_BIN` can select another PHAC Python executable; otherwise the scripts use `python` from the active environment. Keep these environment variables set when running later stages.

## 2. Render RGB Images

```bash
bash data/prepare_data.sh render
```

This runs `0_build_orig_dataset.py` with `--size 512 --nviews 10`, then exports the RGB views with `render_orig_images.py` for pose estimation. Rendering requires the CUDA/Kaolin/nvdiffrast environment.

```text
WORK_DIR/
├── THuman2_r512_v10.h5
└── THuman2_r512_v10_rgb/
    ├── 0000_000.jpg
    ├── ...
    └── 0525_009.jpg
```

The HDF5 stores `rgb_img` (RGBA PNG bytes with the foreground mask in alpha) and camera fields `cam_eva`, `cam_azh`, `cam_rad`, `cam_pos` per subject. There is no augmentation at this stage. RGB export composites the scan onto white and uses JPEG quality 100.

## 3. Estimate Poses and Add Them to the HDF5

```bash
bash data/prepare_data.sh pose
```

The stage performs three operations:

1. Run OpenPose BODY_25 on the rendered RGB images and save pixel-coordinate JSON results.
2. Convert BODY_25 to COCO-18 and draw pose images with `--overlay 0 --conf 0.05 --bg 0 0 0`.
3. Copy the RGB and camera fields from the original HDF5 and add `pose_img`.

```text
WORK_DIR/
├── THuman2_r512_v10_pose/
│   ├── 0000_000_keypoints.json
│   └── ...
├── THuman2_r512_v10_pose_rgb/
│   ├── 0000/
│   │   ├── 000.jpg
│   │   └── ... 009.jpg
│   └── ... 0525/
└── THuman2_r512_v10_pose.h5
```

Pose attachment reuses the rendered HDF5 data and does not require mesh rendering or a GPU. Each subject must have exactly `000.jpg` through `009.jpg`, at the same resolution as the original RGB views. Missing detections, missing frames, or mismatched resolutions must be resolved before proceeding.

If OpenPose JSONs already exist, run only drawing and attachment:

```bash
python data/pose25_to_coco18_draw.py \
    --in_dir "$WORK_DIR/THuman2_r512_v10_pose" \
    --out_dir "$WORK_DIR/THuman2_r512_v10_pose_rgb" \
    --img_dir "$WORK_DIR/THuman2_r512_v10_rgb" \
    --overlay 0 --conf 0.05 --bg 0 0 0

python data/1_build_pose_dataset.py \
    --src-h5 "$WORK_DIR/THuman2_r512_v10.h5" \
    --pose-path "$WORK_DIR/THuman2_r512_v10_pose_rgb" \
    -o "$WORK_DIR/THuman2_r512_v10_pose.h5"
```

If the pose JPGs already exist, run only the second command. To render directly from aligned scans and attach existing pose images in one step, `1_build_pose_dataset.py` also accepts `-i` in place of `--src-h5`.

## 4. Generate Occluded Training and Test Data

```bash
bash data/prepare_data.sh build
```

This runs `2_build_occ_dataset.py` with the pose-enabled HDF5, Places backgrounds, COCO occluders, `--img_size 512`, and `--seed 42`. The builder applies matching spatial augmentations to RGB and pose, composites backgrounds and occlusions, and writes:

```text
WORK_DIR/occ_thuman/
├── occ_THuman2_r512_v10_pose_train.h5   # subjects 0000–0521: 5,220 views
└── occ_THuman2_r512_v10_pose_test.h5    # subjects 0522–0525: 40 views
```

Each subject contains:

| Field | Content |
| --- | --- |
| `occ_src_img` | Composite RGB with visible mask in alpha |
| `deocc_tgt_img` | Complete person RGB on white with amodal mask in alpha |
| `occ_src_pose` | Augmented pose image |
| `occlusion_ratio` | Measured occlusion fraction per view |
| `cam_eva`, `cam_azh`, `cam_rad`, `cam_pos` | Original rendering camera metadata |

The camera fields describe the original 3D render, not the later 2D augmentation. The builder requires 526 subjects, 10 views each, and 512-pixel output. It temporarily creates `occ_THuman2_r512_v10_pose_all.h5` and removes it after writing both splits. Output filenames are derived from the source HDF5 stem.

With `WORK_DIR` set to the repository's `data/`, these files match the paths in `diffusion/config.yaml`. For another output directory, set `dataset.train_data_dir` and `dataset.validation_data_dir` to the corresponding files when configuring training. See [Training](../docs/TRAINING.md).

## 5. Export Images and Masks

Coarse training reads HDF5 files directly. The other stages use the following inputs:

| Stage | Image-folder requirement |
| --- | --- |
| Coarse inference | Accepts either HDF5 data or exported image folders |
| INV U-Net training | Training images and masks, plus coarse predictions |
| INV U-Net inference | Input images, visible masks, and coarse predictions |
| SDXL refinement | Input images, visible masks, coarse predictions, and predicted invisible masks |
| Evaluation | Ground-truth RGB, visible masks, and amodal masks, alongside model predictions |

Export the required split when starting from HDF5 data. Existing image folders can be reused. To export the test split:

```bash
bash data/prepare_data.sh export
```

```text
WORK_DIR/occ_THuman2_r512_v10_pose_test_rgb/
├── occ_src_img/0522_000.png      # composite RGB
├── deocc_tgt_img/0522_000.png    # GT complete RGB
├── occ_src_pose/0522_000.png
├── modal_mask/0522_000.png
└── amodal_mask/0522_000.png
```

All folders use matching `<subject>_<view:03d>.png` filenames. RGB export preserves the composite background and occluder pixels; masks are exported separately from alpha. Use `deocc_tgt_img/` as `--gt_rgb_root` for evaluation.

For INV U-Net training, export the training split:

```bash
python data/render_occ_images.py \
    -i "$WORK_DIR/occ_thuman/occ_THuman2_r512_v10_pose_train.h5" \
    -o "$WORK_DIR/occ_THuman2_r512_v10_pose_train_rgb"
```

For INV U-Net training, use the exported `occ_src_img/`, `modal_mask/`, and `amodal_mask/` as `occ_image/`, `visible_mask/`, and `amodal_mask/` in a separate training root. Generate coarse predictions with the trained coarse model and place them in `deocc_image/<stem>_<variant:03d>.png`. These predictions are generated after coarse training; the exported GT images are not a substitute for them. See [Invisible-Mask Training](../invis_mask/README.md#training-data).

For inference, arrange the exported input images and visible masks according to the [INV U-Net and SDXL refinement layouts](../docs/INFERENCE.md). Both stages can reuse the same input images and visible masks; the required predictions are produced by the preceding modules.

## 6. Run All Generation Stages

After setting the paths in Section 1, a fresh run can use:

```bash
bash data/prepare_data.sh all
```

This runs Sections 2–4 to generate the training and test HDF5 files. Run Section 5 separately to prepare image folders for the subsequent stages. Existing outputs are rejected to prevent overwriting data or mixing runs. Use the next stage when its inputs already exist. After a failed stage, inspect its partial outputs and use fresh output paths or remove only those incomplete outputs before retrying.

## 7. Generated Files and Their Uses

| Files | Use after preparation |
| --- | --- |
| Train HDF5 | Coarse training and generation of training predictions for INV U-Net |
| Test HDF5 | Testing and optional coarse training visualization |
| RGB HDF5, OpenPose JSONs, pose JPGs, pose-enabled HDF5 | Intermediate data; retain to reproduce or resume preprocessing |
| Exported image folders | INV U-Net training, inference, refinement, and evaluation inputs; also supported by coarse inference |

Generation entry points and export utilities are under `data/`. Shared rendering helpers remain under `tools/` and use `recon/models/ops/mesh/`. Source datasets and generated outputs remain excluded from Git; only preparation code, the shell script, and this guide are included in the release.
