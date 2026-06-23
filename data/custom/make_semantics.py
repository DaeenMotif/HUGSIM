#!/usr/bin/env python3
"""
Synthesize semantics/*.npy for the HUGSIM ground model from OUR data (no InverseForm needed).

train_ground.py uses `valid_mask = (gt_semantic <= 1)` to supervise the ground model on ROAD
pixels only, and validation masks out `semantic > 1`. We don't need a full 19-class Cityscapes
map for that — only road(<=1) vs not(>1), plus sky(10) is harmless. We derive:
  - ROAD (trainId 0): LiDAR ground points (col10==1) projected into each camera, then dilated
    into a contiguous road region. Our ground labels are Patchwork++ + vehicle-OBB override.
  - SKY  (trainId 10): from our sky_masks (255=sky).
  - everything else (trainId 13).

Projection uses ego-frame LiDAR (cols 3:6) and inv(extrinsics[c]) (extrinsics = OpenCV cam->ego),
which is identical to the validated QC projection chain.

Output: <out>/semantics/cam_{c+1}/{i:06d}.npy  (uint8 HxW), matching the loader's path derivation
(rgb_path: images->semantics, .png->.npy).  Keep cfg.semantic=False (train.py ignores these; only
train_ground consumes them).
"""
import os, argparse
import numpy as np
import cv2

def load_mat(p): return np.loadtxt(p).reshape(4, 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000')
    ap.add_argument('--out', required=True, help='converted HUGSIM scene dir (must already have images/)')
    ap.add_argument('--cams', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--frames', default=None, help='"0-30" or "0,60,..."; default = all frames in out/images/cam_1')
    ap.add_argument('--dilate', type=int, default=31, help='kernel to densify projected ground rings into a road region')
    args = ap.parse_args()

    extr = {c: load_mat(os.path.join(args.src, 'extrinsics', f'{c}.txt')) for c in args.cams}
    K3 = {}
    for c in args.cams:
        fx, fy, cx, cy = np.loadtxt(os.path.join(args.src, 'intrinsics', f'{c}.txt'))[:4]
        K3[c] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    sizes = {}
    for c in args.cams:
        im0 = cv2.imread(os.path.join(args.out, 'images', f'cam_{c+1}',
                         sorted(os.listdir(os.path.join(args.out, 'images', f'cam_{c+1}')))[0]))
        sizes[c] = im0.shape[:2]
        os.makedirs(os.path.join(args.out, 'semantics', f'cam_{c+1}'), exist_ok=True)

    if args.frames is None:
        frame_ids = sorted(int(f.split('.')[0]) for f in os.listdir(os.path.join(args.out, 'images', 'cam_1')))
    elif '-' in args.frames:
        a, b = args.frames.split('-'); frame_ids = list(range(int(a), int(b) + 1))
    else:
        frame_ids = [int(x) for x in args.frames.split(',')]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.dilate, args.dilate))
    print(f"[cfg] {len(frame_ids)} frames x {len(args.cams)} cams; dilate={args.dilate}")
    for n, i in enumerate(frame_ids):
        b = np.fromfile(os.path.join(args.src, 'lidar', f'{i:03d}.bin'), np.float32).reshape(-1, 14)
        gpts = b[b[:, 10] > 0.5, 3:6]                       # ground points, ego frame
        for c in args.cams:
            H, W = sizes[c]
            sem = np.full((H, W), 13, np.uint8)
            # project ground points into camera c
            pc = (np.linalg.inv(extr[c])[:3, :3] @ gpts.T).T + np.linalg.inv(extr[c])[:3, 3]
            z = pc[:, 2]
            uv = (K3[c] @ pc.T).T
            uv = uv[:, :2] / np.where(uv[:, 2:3] == 0, 1e-9, uv[:, 2:3])
            ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            gmask = np.zeros((H, W), np.uint8)
            ui, vi = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
            gmask[vi, ui] = 1
            gmask = cv2.dilate(gmask, kernel, iterations=1)
            gmask = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, kernel)
            sem[gmask > 0] = 0                              # road (trainId 0, <=1)
            # sky from our sky masks
            sky = cv2.imread(os.path.join(args.src, 'sky_masks', f'{i:03d}_{c}.png'), cv2.IMREAD_GRAYSCALE)
            if sky is not None:
                if sky.shape[:2] != (H, W):
                    sky = cv2.resize(sky, (W, H), interpolation=cv2.INTER_NEAREST)
                sem[sky > 127] = 10                         # sky (trainId 10, >1) — harmless for ground model
            np.save(os.path.join(args.out, 'semantics', f'cam_{c+1}', f'{i:06d}.npy'), sem)
        if n % 25 == 0:
            print(f"  frame {i} done")
    print(f"DONE -> {args.out}/semantics")

if __name__ == '__main__':
    main()
