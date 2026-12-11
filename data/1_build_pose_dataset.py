"""
1) Copyright (C) 2024  ETH Zurich, Hsuan-I Ho
2) KWU CVLAB, SY Noh
"""
import os
import argparse
import h5py
import io
import tempfile
import numpy as np
from PIL import Image
from tqdm import tqdm

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

def attach_poses(source, pose_root, output):
    """Copy rendered RGB/camera data and add pose PNGs without re-rendering."""
    source, pose_root, output = map(Path, (source, pose_root, output))
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    required = ('cam_eva', 'cam_azh', 'cam_rad', 'cam_pos', 'rgb_img')
    with h5py.File(source, 'r') as dataset:
        if not dataset.keys():
            raise ValueError(f"No subject groups in {source}")
        for subject in dataset:
            group = dataset[subject]
            missing = [key for key in required if key not in group]
            if missing:
                raise ValueError(f"{subject}: missing fields {missing}")
            if 'pose_img' in group:
                raise ValueError(f"{subject}: source already contains pose_img")
            count = len(group['rgb_img'])
            if not count or any(len(group[key]) != count for key in required):
                raise ValueError(f"{subject}: inconsistent view counts")
            expected = {f'{view:03d}.jpg' for view in range(count)}
            folder = pose_root / subject
            actual = {p.name for p in folder.glob('*.jpg')}
            if expected != actual:
                raise ValueError(
                    f"{folder}: missing={sorted(expected - actual)}, "
                    f"unexpected={sorted(actual - expected)}"
                )
            for view in range(count):
                with Image.open(io.BytesIO(group['rgb_img'][view].tobytes())) as rgb:
                    size = rgb.size
                with Image.open(folder / f'{view:03d}.jpg') as pose:
                    if pose.size != size:
                        raise ValueError(f"{subject}/{view:03d}: pose size {pose.size} != RGB {size}")
                    pose.verify()

    output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=output.name + '.', suffix='.tmp', dir=output.parent)
    os.close(handle)
    try:
        with h5py.File(source, 'r') as original, h5py.File(temporary, 'w') as dataset:
            dataset.attrs.update(original.attrs)
            for subject in tqdm(sorted(original), desc='Adding pose images'):
                group = dataset.create_group(subject)
                group.attrs.update(original[subject].attrs)
                for key in required:
                    original.copy(original[subject][key], group, name=key)
                poses = group.create_dataset(
                    'pose_img', shape=(len(group['rgb_img']),), chunks=True,
                    dtype=h5py.special_dtype(vlen=np.uint8),
                )
                for view in range(len(poses)):
                    with Image.open(pose_root / subject / f'{view:03d}.jpg') as image:
                        # Match the legacy float32 -> uint8 encoding path.
                        pixels = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
                    buffer = io.BytesIO()
                    Image.fromarray((pixels * 255).astype(np.uint8)).save(buffer, format='PNG')
                    poses[view] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f'Pose-enabled HDF5: {output}')

def main(args):

    if args.src_h5:
        attach_poses(args.src_h5, args.pose_path, args.output_path)
        return

    # Retain the original mesh-rendering CLI for existing workflows.
    from tools.pose_dataset_utils import generate_data

    if Path(args.output_path).exists():
        raise FileExistsError(f'Output already exists: {args.output_path}')
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)

    obj_list = [os.path.join(args.input_path, x) for x in sorted(os.listdir(args.input_path)) if os.path.isdir(os.path.join(args.input_path, x))]

    with h5py.File(args.output_path, 'w') as h5f:

        for local_path in tqdm(obj_list):

            object_folder = local_path.split('/')[-1]
            sub_group = h5f.create_group(object_folder)
            generate_data(local_path, args, sub_group)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Add poses to a rendered HDF5, or render meshes with poses.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--src-h5', help='Existing RGB HDF5; copies RGB/camera fields and adds pose_img without GPU rendering')
    source.add_argument("-i", "--input-path", type=str, help="Aligned THuman2.0 folder (legacy re-rendering mode)")
    parser.add_argument("-o", "--output-path", required=True, type=str, help="New output HDF5 path")
    parser.add_argument("--size", default=1024, type=int, help="Image size")

    parser.add_argument("--nviews", default=36, type=int, help="Number of views to render")
    parser.add_argument("--camera-mode", default='orth', type=str, help="Camera mode: orth | persp")
    parser.add_argument("--camera-sampling", default='uniform', type=str, help="Camera sampling: uniform | random")

    parser.add_argument("--pose-path", required=True, type=str, help="Pose images: <root>/<subject>/<view:03d>.jpg")

    main(parser.parse_args())
