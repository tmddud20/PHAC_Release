# Preprocessing

Build OccTHuman locally using the [training-data preparation guide](../data/README.md). It covers required datasets, RGB rendering, OpenPose estimation, pose attachment, occlusion generation, and image export for training, inference, and evaluation.

## 1. Prepare Training Data

Complete [installation](INSTALLATION.md), then follow [data/README.md](../data/README.md). Set the dataset and OpenPose paths as described there. From the project root:

```bash
bash data/prepare_data.sh all
```

The default outputs match `diffusion/config.yaml`:

```text
data/occ_thuman/
├── occ_THuman2_r512_v10_pose_train.h5
└── occ_THuman2_r512_v10_pose_test.h5
```

Intermediate files and stage-specific commands are documented in the data guide. Source datasets must be obtained from their providers under the applicable terms.

## 2. Export Images and Masks

Coarse training reads HDF5 files directly, and coarse inference supports either HDF5 files or image folders. INV U-Net training and inference, SDXL refinement, and evaluation use image folders. Export the required split when preparing these stages from HDF5 data; existing image folders can be reused.

Export the test split:

```bash
bash data/prepare_data.sh export
```

The result includes `occ_src_img/`, `modal_mask/`, `amodal_mask/`, and `occ_src_pose/` for coarse folder inference, plus `deocc_tgt_img/`. Filenames match across folders. INV U-Net and refinement use different folder layouts and also require coarse predictions. Follow [Image and Mask Export](../data/README.md#5-export-images-and-masks) to export the training split and prepare the downstream inputs. See [Inference](INFERENCE.md) and [Training](TRAINING.md) for module-specific requirements.
