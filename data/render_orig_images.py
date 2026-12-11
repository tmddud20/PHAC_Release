import io
import os
import re
import sys
import h5py
import argparse
import numpy as np
from time import perf_counter
from typing import Tuple, List
from PIL import Image
from tqdm import tqdm

def parse_bg(bg: str) -> Tuple[int, int, int]:
    bg = bg.strip().lower()
    if bg in ("white", "w"):
        return (255, 255, 255)
    if bg in ("black", "k"):
        return (0, 0, 0)
    if bg.startswith("#") and len(bg) in (4, 7):
        # #rgb or #rrggbb
        if len(bg) == 4:
            r = int(bg[1]*2, 16)
            g = int(bg[2]*2, 16)
            b = int(bg[3]*2, 16)
            return (r, g, b)
        return (int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16))
    # Try comma-separated "r,g,b"
    try:
        parts = [int(x) for x in bg.split(",")]
        if len(parts) == 3 and all(0 <= v <= 255 for v in parts):
            return tuple(parts)  # type: ignore[return-value]
    except Exception:
        pass
    raise ValueError(f"Invalid --bg value: {bg} (use 'white', 'black', '#rrggbb', or 'r,g,b')")

def rgba_to_rgb_jpg(im: Image.Image, bg_color=(255, 255, 255)) -> Image.Image:
    if im.mode == "RGB":
        return im
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    background = Image.new("RGB", im.size, bg_color)
    background.paste(im, mask=im.split()[3])  # alpha as mask
    return background

def decode_item_to_image(item, bg_color=(255, 255, 255)) -> Image.Image:
    """
    Decode one HDF5 item to PIL Image.
    Supports:
      - vlen uint8 (1-D) containing encoded PNG bytes
      - uint8 array HxWx3 or HxWx4
      - bytes-like
    """
    if isinstance(item, np.ndarray):
        if item.ndim == 1:
            bio = io.BytesIO(item.tobytes())
            im = Image.open(bio)
            return rgba_to_rgb_jpg(im, bg_color=bg_color)
        if item.ndim == 3 and item.shape[-1] in (3, 4):
            if item.dtype != np.uint8:
                item = item.astype(np.uint8)
            im = Image.fromarray(item)
            return rgba_to_rgb_jpg(im, bg_color=bg_color)
        # Fallback try-bytes
        bio = io.BytesIO(item.tobytes())
        im = Image.open(bio)
        return rgba_to_rgb_jpg(im, bg_color=bg_color)
    if isinstance(item, (bytes, bytearray)):
        bio = io.BytesIO(item)
        im = Image.open(bio)
        return rgba_to_rgb_jpg(im, bg_color=bg_color)
    # Last resort
    bio = io.BytesIO(bytes(item))
    im = Image.open(bio)
    return rgba_to_rgb_jpg(im, bg_color=bg_color)

def collect_rgb_datasets(h5: h5py.File) -> List[str]:
    paths: List[str] = []
    def _collector(name, obj):
        if isinstance(obj, h5py.Dataset) and name.endswith("/rgb_img"):
            paths.append(obj.name)
    h5.visititems(_collector)
    return paths

def count_total_items(h5: h5py.File, ds_paths: List[str]) -> int:
    total = 0
    for p in ds_paths:
        ds = h5[p]
        if ds.ndim == 0:
            continue
        total += int(ds.shape[0])
    return total

def safe_subject(name: str) -> str:
    """
    Make a filesystem-safe subject token from an HDF5 group name.
    Keeps digits/letters/_-., replaces others with underscore.
    """
    name = name.strip("/")
    if not name:
        name = "root"
    name = name.replace("/", "_").replace(os.sep, "_")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to HDF5 file (e.g., data/dataset.h5)")
    parser.add_argument("-o", "--outdir", required=True, help="Directory to write JPGs (FLAT)")
    parser.add_argument("--bg", default="white", help="Background for alpha: white|black|#rrggbb|r,g,b (default: white)")
    parser.add_argument("--quality", type=int, default=100, help="JPEG quality (1-100, default: 100)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip if target JPG already exists")
    parser.add_argument("--prefix", default="", help="Optional filename prefix before <subject> (e.g., 'train_')")
    parser.add_argument("--suffix", default="", help="Optional filename suffix after index (without extension)")
    args = parser.parse_args()

    if os.path.isdir(args.outdir) and os.listdir(args.outdir) and not args.skip_existing:
        raise FileExistsError(f"Output must be empty or absent: {args.outdir}")

    os.makedirs(args.outdir, exist_ok=True)
    bg_rgb = parse_bg(args.bg)

    t0 = perf_counter()

    with h5py.File(args.input, "r") as f:
        ds_paths = collect_rgb_datasets(f)
        total_imgs = count_total_items(f, ds_paths)
        if not total_imgs:
            raise ValueError(f"No rgb_img views found in {args.input}")

        saved = 0
        skipped_existing = 0
        skipped_empty = 0
        failed = 0
        seen_conflicts = 0

        pbar = tqdm(total=total_imgs, unit="img", desc="Exporting rgb_img (flat)")

        for p in ds_paths:
            ds = f[p]
            subject_raw = ds.parent.name  # e.g., "/0000"
            subject = safe_subject(subject_raw)

            n = int(ds.shape[0])
            # tqdm.write(f"[{subject}] {p} -> {n} items")

            for i in range(n):
                # Filename: <prefix><subject>_<index><suffix>.jpg
                base = f"{args.prefix}{subject}_{i:03d}{args.suffix}.jpg"
                out_path = os.path.join(args.outdir, base)
                try:
                    if args.skip_existing and os.path.exists(out_path):
                        skipped_existing += 1
                        continue

                    item = ds[i]
                    if item is None or (hasattr(item, "size") and item.size == 0):
                        skipped_empty += 1
                        continue

                    im = decode_item_to_image(item, bg_color=bg_rgb)

                    if os.path.exists(out_path) and not args.skip_existing:
                        seen_conflicts += 1
                        raise FileExistsError(f"Duplicate output name: {out_path}")

                    im.save(out_path, format="JPEG", quality=args.quality, optimize=True)
                    saved += 1
                except Exception as e:
                    failed += 1
                    tqdm.write(f"  ! [{subject}] item {i:03d} failed: {e}")
                finally:
                    pbar.set_postfix_str(f"{subject}")
                    pbar.update(1)

        pbar.close()

    elapsed = perf_counter() - t0
    # Final summary
    print("\n=== Summary ===")
    print(f"Total datasets: {len(ds_paths)}")
    print(f"Total images seen: {total_imgs}")
    print(f"Saved: {saved}")
    print(f"Skipped (existing): {skipped_existing}")
    print(f"Skipped (empty): {skipped_empty}")
    print(f"Failed: {failed}")
    print(f"Filename conflicts resolved: {seen_conflicts}")
    print(f"Elapsed: {elapsed:.2f} seconds (~{elapsed/60:.2f} minutes)")
    if failed or skipped_empty:
        raise RuntimeError(f"Incomplete RGB export: {failed} failures, {skipped_empty} empty images")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
