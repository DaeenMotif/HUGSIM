#!/usr/bin/env python3
"""Ego-hood overlay for rendered images.

The ego car's hood is a static occluder present in every GT frame of the side cameras
(cam_2/3/4/5; front/rear have none). The reconstruction doesn't model it, so the hood
region of a *rendered* image is garbage/floaters. This composites the REAL hood (from the
GT image, which is identical every frame since the hood is ego-fixed) back onto the render,
with feathered edges, so the hood shows no artifact.

Reusable two ways:
  - import composite_hood(render_rgb, gt_rgb, alpha) -> blended rgb   (inline in a render loop)
  - CLI post-process over a dir of render pngs named '...cam_{c}_{frame}.png':
      python apply_hood_overlay.py --render-dir <dir> --scene /home/daeen/HUGSIM/datasets/000
Hood masks come from the SOURCE ego_masks (authoritative, static per cam):
  ego_masks/{c-1}.png  (nonzero = hood)  <->  HUGSIM cam_{c}.
GT hood pixels come from images/cam_{c}/{frame}.png (eval views are at GT poses, so the
hood maps exactly). Front-cam-only novel renders have no hood -> this is a no-op there.
"""
import argparse, glob, os, re
import numpy as np
from PIL import Image, ImageFilter

_MASK_CACHE = {}


def hood_alpha(scene_dir, cam, hw, feather=6.0, ego_masks_dir=None):
    """Return a float32 (H,W) alpha in [0,1]: 1 inside hood, feathered to 0 at the edge.
    cam is the HUGSIM 1-based camera index; ego mask is ego_masks/{cam-1}.png."""
    key = (scene_dir, cam, hw, feather)
    if key in _MASK_CACHE:
        return _MASK_CACHE[key]
    base = ego_masks_dir or os.path.join(scene_dir, 'ego_masks')
    # dataset-local layout is cam_<c>.png (1-based); fall back to the source 0-based {c-1}.png
    cand = [os.path.join(base, f'cam_{cam}.png'), os.path.join(base, f'{cam-1}.png'), os.path.join(base, f'{cam}.png')]
    mpath = next((p for p in cand if os.path.exists(p)), None)
    if mpath is None:
        a = np.zeros(hw, np.float32); _MASK_CACHE[key] = a; return a
    m = np.array(Image.open(mpath).convert('L'))
    if m.shape != hw:
        m = np.array(Image.fromarray(m).resize((hw[1], hw[0]), Image.NEAREST))
    binary = (m > 0).astype(np.uint8) * 255
    if binary.max() == 0:
        a = np.zeros(hw, np.float32); _MASK_CACHE[key] = a; return a
    # feather: blur the binary mask, then keep only blur of the *interior* so the hood
    # never grows outward past its true edge (alpha = min(blurred, binary)).
    blurred = np.array(Image.fromarray(binary).filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255.0
    a = np.minimum(blurred, binary.astype(np.float32) / 255.0)
    _MASK_CACHE[key] = a
    return a


def composite_hood(render_rgb, gt_rgb, alpha):
    """render_rgb,gt_rgb: (H,W,3) uint8; alpha: (H,W) float in [0,1]. -> blended (H,W,3) uint8."""
    a = alpha[..., None]
    out = render_rgb.astype(np.float32) * (1 - a) + gt_rgb.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--render-dir', required=True, help='dir of rendered pngs (recursed)')
    ap.add_argument('--scene', default='/home/daeen/HUGSIM/datasets/000', help='converted scene (images/, ego_masks/ resolved here)')
    ap.add_argument('--ego-masks', default=None,
                    help='ego-mask dir (cam_<c>.png, nonzero=hood); default = <scene>/ego_masks (dataset-local)')
    ap.add_argument('--feather', type=float, default=6.0)
    ap.add_argument('--out-dir', default=None, help='write here instead of in-place')
    ap.add_argument('--glob', default='**/*cam_*.png')
    args = ap.parse_args()

    pngs = sorted(glob.glob(os.path.join(args.render_dir, args.glob), recursive=True))
    pat = re.compile(r'cam_(\d+)_(\d+)\.png$')
    done = skip = nohood = 0
    for p in pngs:
        m = pat.search(os.path.basename(p))
        if not m:
            skip += 1; continue
        cam, frame = int(m.group(1)), m.group(2)
        render = np.array(Image.open(p).convert('RGB'))
        alpha = hood_alpha(args.scene, cam, render.shape[:2], args.feather, args.ego_masks)
        outp = p if args.out_dir is None else os.path.join(args.out_dir, os.path.relpath(p, args.render_dir))
        if alpha.max() <= 0:  # front/rear: no hood, just copy if writing elsewhere
            nohood += 1
            if args.out_dir is not None:
                os.makedirs(os.path.dirname(outp), exist_ok=True); Image.fromarray(render).save(outp)
            continue
        gtp = os.path.join(args.scene, 'images', f'cam_{cam}', f'{frame}.png')
        if not os.path.exists(gtp):
            skip += 1; continue
        gt = np.array(Image.open(gtp).convert('RGB'))
        if gt.shape != render.shape:
            gt = np.array(Image.fromarray(gt).resize((render.shape[1], render.shape[0]), Image.BILINEAR))
        out = composite_hood(render, gt, alpha)
        if args.out_dir is not None:
            os.makedirs(os.path.dirname(outp), exist_ok=True)
        Image.fromarray(out).save(outp)
        done += 1
    print(f"hood overlay: composited={done}  no-hood(front/rear)={nohood}  skipped={skip}  total={len(pngs)}")


if __name__ == '__main__':
    main()
