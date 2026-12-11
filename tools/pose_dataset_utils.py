"""
1) Copyright (C) 2024  ETH Zurich, Hsuan-I Ho
2) KWU CVLAB, SY Noh
"""
import io
import os
import re

import numpy as np
import torch
from PIL import Image

from .dataset_utils import dt, generate_data as generate_rgb_data

_FRAME_RE = re.compile(r"^(?P<frame>\d{3})\.(jpg|jpeg)$", re.IGNORECASE)


def generate_data(local_path, args, sub_group):
    subject = os.path.basename(local_path)
    pose_img = load_subject_stack(os.path.join(args.pose_path, subject))
    if tuple(pose_img.shape) != (args.nviews, args.size, args.size, 3):
        raise ValueError(f'{subject}: pose images must match the rendered view count and size')

    generate_rgb_data(local_path, args, sub_group)
    dataset_pose_img = sub_group.create_dataset(
        'pose_img', shape=(args.nviews,), chunks=True, dtype=dt,
    )
    for i in range(args.nviews):
        pose = Image.fromarray((255 * pose_img[i]).numpy().astype(np.uint8), mode='RGB')
        buffer = io.BytesIO()
        pose.save(buffer, format='PNG')
        dataset_pose_img[i] = np.frombuffer(buffer.getvalue(), dtype='uint8')


def _gather_subject_jpgs(subject_dir):
    files = []
    for f in os.listdir(subject_dir):
        if not f.lower().endswith((".jpg")):
            continue
        m = _FRAME_RE.match(f)
        if m:
            files.append((int(m.group("frame")), f))

    files.sort(key=lambda x: (x[0], x[1]))
    return [os.path.join(subject_dir, f) for _, f in files]

def load_subject_stack(subject_dir, dtype=torch.float32):
    paths = _gather_subject_jpgs(subject_dir)
    imgs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8).astype(np.float32) / 255.0
        imgs.append(torch.from_numpy(arr))

    stack = torch.stack(imgs, dim=0)
    stack = stack.to(dtype=dtype)
    return stack
