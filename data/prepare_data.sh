#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash data/prepare_data.sh {render|pose|build|export|all}

Set absolute paths through environment variables:
  THUMAN_ROOT   Aligned textured scans with materials and textures (render/all).
  OPENPOSE_ROOT Built OpenPose checkout with BODY_25 weights (pose/all).
  PLACES_ROOT   Places background images (build/all).
  COCO_ROOT     COCO train2017 and annotations (build/all).
  WORK_DIR      Intermediate output directory (default: this data directory).
  PYTHON_BIN    PHAC environment Python (default: python).

render: Render RGB once and export JPEGs for OpenPose.
pose:   Run OpenPose, draw COCO-18 images, and add poses to the original HDF5.
build:  Synthesize occlusions and write train/test HDF5 files under occ_thuman/.
export: Export the test split as RGB/GT/pose/mask PNG folders.
all:    Run render, pose, and build. Run export separately for image folders.

Existing stage outputs are rejected; use the next stage for existing results.
EOF
}

STAGE="${1:-all}"
if [[ "$STAGE" == "--help" || "$STAGE" == "-h" ]]; then
    usage
    exit 0
fi
case "$STAGE" in
    render|pose|build|export|all) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null

require_dir() {
    if [[ "$2" != /* || ! -d "$2" ]]; then
        echo "$1 must point to an existing absolute directory: $2" >&2
        exit 2
    fi
}
require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Required file not found: $1" >&2
        exit 2
    fi
}
require_absent() {
    if [[ -e "$1" || -L "$1" ]]; then
        echo "Output already exists: $1. Use the next stage or a fresh WORK_DIR." >&2
        exit 2
    fi
}

if [[ "$WORK_DIR" != /* ]]; then
    echo 'WORK_DIR must be an absolute path.' >&2
    exit 2
fi
# Check external prerequisites before starting an expensive stage.
if [[ "$STAGE" == render || "$STAGE" == all ]]; then
    require_dir THUMAN_ROOT "${THUMAN_ROOT:-}"
fi
if [[ "$STAGE" == pose || "$STAGE" == all ]]; then
    require_dir OPENPOSE_ROOT "${OPENPOSE_ROOT:-}"
    if [[ ! -x "$OPENPOSE_ROOT/build/examples/openpose/openpose.bin" ]]; then
        echo 'OpenPose binary is missing or not executable.' >&2
        exit 2
    fi
    require_file "$OPENPOSE_ROOT/models/pose/body_25/pose_iter_584000.caffemodel"
fi
if [[ "$STAGE" == build || "$STAGE" == all ]]; then
    require_dir PLACES_ROOT "${PLACES_ROOT:-}"
    require_dir COCO_ROOT "${COCO_ROOT:-}"
    require_dir COCO_train2017 "$COCO_ROOT/train2017"
    if [[ ! -f "$COCO_ROOT/annotations_trainval2017/annotations/instances_train2017.json" ]]; then
        require_file "$COCO_ROOT/annotations_trainval2017/instances_train2017.json"
    fi
fi

mkdir -p "$WORK_DIR"
ORIG_H5="$WORK_DIR/THuman2_r512_v10.h5"
RGB_DIR="$WORK_DIR/THuman2_r512_v10_rgb"
JSON_DIR="$WORK_DIR/THuman2_r512_v10_pose"
POSE_DIR="$WORK_DIR/THuman2_r512_v10_pose_rgb"
POSE_H5="$WORK_DIR/THuman2_r512_v10_pose.h5"
OCC_DIR="$WORK_DIR/occ_thuman"
TEST_H5="$OCC_DIR/occ_THuman2_r512_v10_pose_test.h5"

render() {
    require_absent "$ORIG_H5"
    require_absent "$RGB_DIR"
    "$PYTHON_BIN" "$SCRIPT_DIR/0_build_orig_dataset.py" \
        -i "$THUMAN_ROOT" -o "$ORIG_H5" --size 512 --nviews 10
    "$PYTHON_BIN" "$SCRIPT_DIR/render_orig_images.py" -i "$ORIG_H5" -o "$RGB_DIR"
}

pose() {
    require_file "$ORIG_H5"
    require_dir RGB_DIR "$RGB_DIR"
    require_absent "$JSON_DIR"
    require_absent "$POSE_DIR"
    require_absent "$POSE_H5"
    (
        cd "$OPENPOSE_ROOT"
        ./build/examples/openpose/openpose.bin \
            --image_dir "$RGB_DIR" --write_json "$JSON_DIR" \
            --model_pose BODY_25 --keypoint_scale 0 --display 0 --render_pose 0
    )
    "$PYTHON_BIN" "$SCRIPT_DIR/pose25_to_coco18_draw.py" \
        --in_dir "$JSON_DIR" --out_dir "$POSE_DIR" --img_dir "$RGB_DIR" \
        --overlay 0 --conf 0.05 --bg 0 0 0
    "$PYTHON_BIN" "$SCRIPT_DIR/1_build_pose_dataset.py" \
        --src-h5 "$ORIG_H5" --pose-path "$POSE_DIR" -o "$POSE_H5"
}

build() {
    require_file "$POSE_H5"
    "$PYTHON_BIN" "$SCRIPT_DIR/2_build_occ_dataset.py" \
        --src_h5 "$POSE_H5" --out_dir "$OCC_DIR" \
        --places_dir "$PLACES_ROOT" --coco_dir "$COCO_ROOT" --img_size 512 --seed 42
}

export_test() {
    require_file "$TEST_H5"
    "$PYTHON_BIN" "$SCRIPT_DIR/render_occ_images.py" \
        -i "$TEST_H5" -o "$WORK_DIR/occ_THuman2_r512_v10_pose_test_rgb"
}

case "$STAGE" in
    render) render ;;
    pose) pose ;;
    build) build ;;
    export) export_test ;;
    all) render; pose; build ;;
esac
