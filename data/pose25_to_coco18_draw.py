"""
OpenPose-25 JSON -> COCO-18 -> draw skeletons (customized output layout & size).

Changes from v1:
- Output path: out_dir/<subject>/<frame>.jpg  (e.g., 0000/000.jpg)
- If --img_dir is given, use the resolution of the matching image <subject>_<frame>.jpg
  to size the canvas. Optionally overlay skeleton directly on that image (--overlay 1).
- tqdm progress bar over all JSONs; summary at the end.

Assumptions:
- JSON filename includes subject(4 digits) and frame(3 digits), e.g. 0000_000_keypoints.json
- Matching image name in --img_dir is 0000_000.jpg (PNG fallback supported).

Usage:
  python pose25_to_coco18_draw.py \
    --in_dir /path/to/jsons \
    --out_dir /path/to/out \
    --img_dir /path/to/images \
    --overlay 0 \
    --conf 0.05 \
    --margin 50 \
    --bg 0 0 0

Dependencies:
  pip install opencv-python numpy tqdm
"""

import os
import re
import json
import math
import argparse
import glob
from typing import List, Tuple, Optional
import numpy as np
import cv2
from tqdm import tqdm

# ========= draw_bodypose (as provided) =========
def draw_bodypose(canvas, candidate, subset):
    import math
    import numpy as np
    import cv2
    stickwidth = 4
    limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
               [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
               [1, 16], [16, 18], [3, 17], [6, 18]]

    colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
              [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
              [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]
    for i in range(18):
        for n in range(len(subset)):
            index = int(subset[n][i])
            if index == -1:
                continue
            x, y = candidate[index][0:2]
            cv2.circle(canvas, (int(x), int(y)), 4, colors[i], thickness=-1)
    for i in range(17):
        for n in range(len(subset)):
            index = subset[n][np.array(limbSeq[i]) - 1]
            if -1 in index:
                continue
            cur_canvas = canvas.copy()
            Y = candidate[index.astype(int), 0]
            X = candidate[index.astype(int), 1]
            mX = np.mean(X)
            mY = np.mean(Y)
            length = ((X[0] - X[1]) ** 2 + (Y[0] - Y[1]) ** 2) ** 0.5
            angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
            polygon = cv2.ellipse2Poly((int(mY), int(mX)), (int(length / 2), stickwidth), int(angle), 0, 360, 1)
            cv2.fillConvexPoly(cur_canvas, polygon, colors[i])
            canvas = cv2.addWeighted(canvas, 0.4, cur_canvas, 0.6, 0)
    return canvas
# ==============================================

# Keep order after dropping feet(19..24) and MidHip(8): map to COCO-18
KEEP_ORDER_25_TO_18 = [0, 1, 2, 3, 4, 5, 6, 7, 9,10,11,12,13,14,15,16,17,18]

def parse_pose25_to_coco18(kpts25: List[float], conf_thresh: float = 0.05):
    """
    Convert 25x3 flattened list to candidate(<=18x2) and subset(1x18) for draw_bodypose.
    Missing/low-confidence joints are marked as -1 in subset.
    """
    pts = np.array(kpts25, dtype=np.float32).reshape(-1, 3)  # (25, 3)
    cand_xy: List[Tuple[float, float]] = []
    subset = np.full((1, 18), -1, dtype=np.int32)

    for new_idx, old_idx in enumerate(KEEP_ORDER_25_TO_18):
        x, y, c = pts[old_idx]
        if c >= conf_thresh and x > 0 and y > 0:
            subset[0, new_idx] = len(cand_xy)
            cand_xy.append((float(x), float(y)))
        else:
            subset[0, new_idx] = -1

    candidate = np.array(cand_xy, dtype=np.float32)  # (K,2)
    return candidate, subset

def auto_canvas_size(persons_18: List[np.ndarray], margin: int, min_w: int=0, min_h: int=0) -> Tuple[int,int]:
    max_x = 0.0
    max_y = 0.0
    for cand in persons_18:
        if cand.size == 0:
            continue
        xs = cand[:,0]
        ys = cand[:,1]
        if xs.size > 0: max_x = max(max_x, float(xs.max()))
        if ys.size > 0: max_y = max(max_y, float(ys.max()))
    W = int(max_x) + margin
    H = int(max_y) + margin
    W = max(W, min_w)
    H = max(H, min_h)
    if W <= 0: W = max(256, min_w)
    if H <= 0: H = max(256, min_h)
    return W, H

def parse_subject_frame(name: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract subject(4 digits) and frame(3 digits) from a basename like '0000_000_keypoints'.
    Returns (subject, frame) or (None, None) if not matched.
    """
    import re
    m = re.search(r'(\d{4})[_-](\d{3})', name)
    # m = re.search(r'(\d{5})[_-](\d{1})', name)
    if not m:
        return None, None
    return m.group(1), m.group(2)

def find_matching_image(img_dir: str, subject: str, frame: str) -> Optional[str]:
    # import pdb
    # pdb.set_trace()
    base = f"{subject}_{frame}"
    cand_jpg = os.path.join(img_dir, base + ".jpg")
    cand_png = os.path.join(img_dir, base + ".png")
    if os.path.exists(cand_jpg):
        return cand_jpg
    if os.path.exists(cand_png):
        return cand_png
    return None

def read_json_keypoints(json_path: str) -> List[List[float]]:
    with open(json_path, "r") as f:
        data = json.load(f)
    people = data.get("people", [])
    klist = []
    for p in people:
        k = p.get("pose_keypoints_2d", [])
        if k and len(k) >= 25*3:
            klist.append(k[:25*3])
    return klist

def draw_json_file(json_path: str, out_dir: str, img_dir: Optional[str], overlay: bool,
                   conf: float, margin: int, bg_bgr: Tuple[int,int,int]) -> int:
    base = os.path.splitext(os.path.basename(json_path))[0]
    # import pdb
    # pdb.set_trace()
    subject, frame = parse_subject_frame(base)
    if subject is None or frame is None:
        raise ValueError(f"Expected <subject:04d>_<view:03d>_keypoints.json: {json_path}")

    subj_dir = os.path.join(out_dir, subject)
    os.makedirs(subj_dir, exist_ok=True)
    out_path = os.path.join(subj_dir, f"{frame}.jpg")
    if os.path.exists(out_path):
        raise FileExistsError(f"Output already exists: {out_path}")

    klist = read_json_keypoints(json_path)
    if not klist:
        raise ValueError(f"No BODY_25 detections in {json_path}; inspect or regenerate the pose JSON")

    persons_cands: List[np.ndarray] = []
    persons_subs: List[np.ndarray] = []
    for k in klist:
        cand, sub = parse_pose25_to_coco18(k, conf_thresh=conf)
        persons_cands.append(cand)
        persons_subs.append(sub)

    W = H = 0
    src_img = None
    if img_dir is not None:
        match_img = find_matching_image(img_dir, subject, frame)
        if match_img is None:
            raise FileNotFoundError(f"No matching source image for {json_path}")
        src_img = cv2.imread(match_img, cv2.IMREAD_COLOR)
        if src_img is None:
            raise ValueError(f"Cannot read image: {match_img}")
        H, W = src_img.shape[:2]

    if W <= 0 or H <= 0:
        W, H = auto_canvas_size(persons_cands, margin=margin)

    if overlay and src_img is not None:
        canvas = src_img.copy()
    else:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:] = bg_bgr

    for cand, sub in zip(persons_cands, persons_subs):
        canvas = draw_bodypose(canvas, cand, sub)

    if not cv2.imwrite(out_path, canvas):
        raise OSError(f"Could not save {out_path}")
    return 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Directory containing OpenPose JSON files")
    ap.add_argument("--out_dir", required=True, help="Directory to save skeleton images (subject/frame.jpg)")
    ap.add_argument("--img_dir", default=None, help="Directory that contains source images like 0000_000.jpg")
    ap.add_argument("--overlay", type=int, default=0, help="If 1 and --img_dir available, draw on the image")
    ap.add_argument("--conf", type=float, default=0.05, help="Confidence threshold to keep a joint")
    ap.add_argument("--margin", type=int, default=50, help="Margin pixels for auto-sized canvas (when no --img_dir)")
    ap.add_argument("--bg", nargs=3, type=int, default=[0,0,0], help="Background BGR color")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.in_dir, "*.json")))

    if not paths:
        raise FileNotFoundError(f"No JSON files found in {args.in_dir}")

    total_written = 0
    failures = 0
    for jp in tqdm(paths, desc="Drawing skeletons"):
        try:
            total_written += draw_json_file(
                json_path=jp,
                out_dir=args.out_dir,
                img_dir=args.img_dir,
                overlay=bool(args.overlay),
                conf=args.conf,
                margin=args.margin,
                bg_bgr=tuple(args.bg),
            )
        except Exception as e:
            failures += 1
            print(f"[WARN] Failed {jp}: {e}")

    print(f"Done. Wrote {total_written} image(s) under {args.out_dir}")
    if failures:
        raise RuntimeError(f"{failures} pose files failed; fix the inputs before proceeding")

if __name__ == "__main__":
    main()
