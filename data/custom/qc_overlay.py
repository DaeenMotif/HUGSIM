#!/usr/bin/env python3
"""
Visual checkpoint #1: reproject LiDAR + 3D boxes onto the CONVERTED HUGSIM scene images.
This is the definitive end-to-end check of the coordinate conventions:
  - LiDAR dots must land on scene structure (road/buildings/cars), NOT float in sky  -> pose/intrinsic/extrinsic chain correct
  - 3D boxes must tightly enclose vehicles/pedestrians                               -> box verts + RT convention correct
A 90-degree rotation or half-box offset means the box (or opengl2waymo) handling is wrong.

Reads: --out (converted scene: meta_data.json, images) and --src (lidar/ego_pose for the raw points).
Writes overlays to --viz (default /home/daeen/HUGSIM/viz/format/).
"""
import os, json, argparse
import numpy as np
import cv2

def load_mat(p): return np.loadtxt(p).reshape(4, 4)

def box_edges(verts):
    """12 edges of an axis-structured 8-vertex box: connect corners differing in exactly one coord."""
    e = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.isclose(verts[i], verts[j], atol=1e-6)) == 2:
                e.append((i, j))
    return e

def project(P_N, c2w, K3):
    w2c = np.linalg.inv(c2w)
    pc = (w2c[:3, :3] @ P_N.T).T + w2c[:3, 3]
    z = pc[:, 2]
    uv = (K3 @ pc.T).T
    uv = uv[:, :2] / np.where(uv[:, 2:3] == 0, 1e-9, uv[:, 2:3])
    return uv, z

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000')
    ap.add_argument('--viz', default='/home/daeen/HUGSIM/viz/format')
    ap.add_argument('--frames', type=int, nargs='+', default=[0, 60, 125, 200, 249])
    ap.add_argument('--cams', type=int, nargs='+', default=[0, 1, 5])   # front, front-left, rear
    args = ap.parse_args()
    os.makedirs(args.viz, exist_ok=True)

    meta = json.load(open(os.path.join(args.out, 'meta_data.json')))
    inv_pose = np.array(meta['inv_pose'])
    verts = {k: np.array(v) for k, v in meta['verts'].items()}
    # index frames by (i,c) using rgb_path
    fmap = {}
    for fr in meta['frames']:
        rp = fr['rgb_path']                      # ./images/cam_{c+1}/{i:06d}.png
        cam = int(rp.split('cam_')[1].split('/')[0]) - 1
        i = int(os.path.basename(rp).split('.')[0])
        fmap[(i, cam)] = fr

    for i in args.frames:
        # lidar for this frame -> normalized world
        lp = os.path.join(args.src, 'lidar', f'{i:03d}.bin')
        ego = load_mat(os.path.join(args.src, 'ego_pose', f'{i:03d}.txt'))
        b = np.fromfile(lp, np.float32).reshape(-1, 14)
        xyz_e = b[:, 3:6]
        pw = (ego @ np.c_[xyz_e, np.ones(len(xyz_e))].T).T[:, :3]
        pN = (inv_pose @ np.c_[pw, np.ones(len(pw))].T).T[:, :3]
        for c in args.cams:
            fr = fmap.get((i, c))
            if fr is None:
                continue
            img = cv2.imread(os.path.join(args.out, fr['rgb_path'].lstrip('./').replace('/', os.sep)
                                          if False else os.path.join(args.out, *fr['rgb_path'].split('/'))))
            if img is None:
                print(f"  skip {i},{c}: image missing"); continue
            H, W = img.shape[:2]
            c2w = np.array(fr['camtoworld'])
            K3 = np.array(fr['intrinsics'])[:3, :3]
            # --- LiDAR overlay, colored by depth ---
            uv, z = project(pN, c2w, K3)
            ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            uvk, zk = uv[ok], z[ok]
            if len(zk):
                d = np.clip(zk, 0, 60) / 60.0
                col = (cv2.applyColorMap((d * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
                       .reshape(-1, 3))
                for (u, v), cc in zip(uvk.astype(int), col):
                    cv2.circle(img, (u, v), 1, tuple(int(x) for x in cc), -1)
            # --- 3D boxes ---
            nb = 0
            for did, RT in fr['dynamics'].items():
                RT = np.array(RT)
                Vl = verts[did]
                Vn = (RT[:3, :3] @ Vl.T).T + RT[:3, 3]
                buv, bz = project(Vn, c2w, K3)
                if np.mean(bz > 0) < 0.5:
                    continue
                pts = buv.astype(int)
                for (a, bb) in box_edges(Vl):
                    if bz[a] > 0 and bz[bb] > 0:
                        cv2.line(img, tuple(pts[a]), tuple(pts[bb]), (0, 255, 0), 2)
                nb += 1
            cv2.putText(img, f"frame {i} cam_{c+1}  lidar={int(ok.sum())}  boxes={nb}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            outp = os.path.join(args.viz, f'qc_{i:06d}_cam{c+1}.png')
            cv2.imwrite(outp, img)
            print(f"  wrote {outp}  (lidar_in_view={int(ok.sum())}, boxes={nb})")

if __name__ == '__main__':
    main()
