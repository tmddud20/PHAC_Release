"""Export composite RGB, GT RGB, pose, and masks from an OccTHuman HDF5."""

import argparse
import io
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


IMAGE_FIELDS = ('occ_src_img', 'deocc_tgt_img', 'occ_src_pose')
OUTPUT_FOLDERS = IMAGE_FIELDS + ('modal_mask', 'amodal_mask')


def decode(encoded):
    with Image.open(io.BytesIO(np.asarray(encoded, dtype=np.uint8).tobytes())) as image:
        return image.copy()


def export_images(source, output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Output must be empty or absent: {output}')
    with h5py.File(source, 'r') as dataset:
        if not dataset.keys():
            raise ValueError('HDF5 contains no subjects')
        for subject in dataset:
            if Path(subject).name != subject or subject in ('.', '..'):
                raise ValueError(f'Unsafe subject name: {subject}')
            group = dataset[subject]
            missing = [key for key in IMAGE_FIELDS if key not in group]
            if missing:
                raise ValueError(f'{subject}: missing fields {missing}')
            count = len(group['occ_src_img'])
            if not count or any(len(group[key]) != count for key in IMAGE_FIELDS):
                raise ValueError(f'{subject}: inconsistent view counts')
        for folder in OUTPUT_FOLDERS:
            (output / folder).mkdir(parents=True, exist_ok=True)
        total = 0
        for subject in tqdm(sorted(dataset), desc='Exporting OccTHuman'):
            group = dataset[subject]
            for view in range(len(group['occ_src_img'])):
                name = f'{subject}_{view:03d}.png'
                images = {key: decode(group[key][view]) for key in IMAGE_FIELDS}
                for key in ('occ_src_img', 'deocc_tgt_img'):
                    if images[key].mode != 'RGBA':
                        raise ValueError(f'{subject}/{key}/{view}: expected RGBA with mask alpha')
                # Source alpha is visibility, not opacity of the composite scene.
                # Drop alpha without compositing so backgrounds/occluders survive.
                for key, image in images.items():
                    image.convert('RGB').save(output / key / name)
                images['occ_src_img'].getchannel('A').save(output / 'modal_mask' / name)
                images['deocc_tgt_img'].getchannel('A').save(output / 'amodal_mask' / name)
                total += 1
    print(f'Exported {total} views into {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input', required=True)
    parser.add_argument('-o', '--outdir', required=True)
    args = parser.parse_args()
    export_images(args.input, args.outdir)
