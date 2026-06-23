#!/usr/bin/env python3
"""
Render a 25s (250-frame @ 10fps) LiDAR + 3D-box reprojection VIDEO from the CONVERTED HUGSIM scene.
Validates the converted meta_data.json over the whole trajectory (poses/intrinsics/dynamics).

Encodes with H.264 / yuv420p via imageio-ffmpeg (universally playable; odd dims handled).
Produces, under --viz:
  qc_video_grid.mp4     2x3 grid of all requested cams (downscaled) -- the "does it all work" artifact
  qc_video_cam{N}.mp4   per requested camera (full res), if --per-cam-videos
"""
import os, json, argparse
import numpy as np
import cv2
import imageio

def load_mat(p): return np.loadtxt(p).reshape(4, 4)

def box_edges(verts):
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

def render_frame(img, pN, c2w, K3, verts, dynamics, label):
    H, W = img.shape[:2]
    uv, z = project(pN, c2w, K3)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    uvk, zk = uv[ok].astype(int), z[ok]
    if len(zk):
        d = (np.clip(zk, 0, 60) / 60.0 * 255).astype(np.uint8)
        col = cv2.applyColorMap(d.reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
        for (u, v), cc in zip(uvk, col):
            cv2.circle(img, (int(u), int(v)), 1, (int(cc[0]), int(cc[1]), int(cc[2])), -1)
    nb = 0
    for did, RT in dynamics.items():
        if did not in verts:
            continue
        RT = np.array(RT); Vl = np.array(verts[did])
        Vn = (RT[:3, :3] @ Vl.T).T + RT[:3, 3]
        buv, bz = project(Vn, c2w, K3)
        if np.mean(bz > 0) < 0.5:
            continue
        pts = buv.astype(int)
        for (a, b) in box_edges(Vl):
            if bz[a] > 0 and bz[b] > 0:
                cv2.line(img, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
        nb += 1
    cv2.putText(img, f"{label}  lidar={int(ok.sum())} boxes={nb}", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return img

def writer(path, fps):
    # libx264 + yuv420p = maximally compatible; macro_block_size=16 auto-pads odd dims to a multiple of 16.
    return imageio.get_writer(path, format='FFMPEG', mode='I', fps=fps, codec='libx264',
                              quality=8, macro_block_size=16, pixelformat='yuv420p')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000')
    ap.add_argument('--viz', default='/home/daeen/HUGSIM/viz/format')
    ap.add_argument('--cams', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--grid-w', type=int, default=640, help='per-tile width in the grid video')
    ap.add_argument('--per-cam-videos', action='store_true', help='also write full-res per-camera mp4s')
    args = ap.parse_args()
    os.makedirs(args.viz, exist_ok=True)

    meta = json.load(open(os.path.join(args.out, 'meta_data.json')))
    inv_pose = np.array(meta['inv_pose'])
    verts = {k: np.array(v) for k, v in meta['verts'].items()}
    fmap, frame_set = {}, set()
    for fr in meta['frames']:
        rp = fr['rgb_path']
        c = int(rp.split('cam_')[1].split('/')[0]) - 1
        i = int(os.path.basename(rp).split('.')[0])
        fmap[(i, c)] = fr; frame_set.add(i)
    frames = sorted(frame_set)
    print(f"[cfg] {len(frames)} frames, cams={args.cams}, fps={args.fps} -> {len(frames)/args.fps:.1f}s", flush=True)

    def pN_of(i):
        b = np.fromfile(os.path.join(args.src, 'lidar', f'{i:03d}.bin'), np.float32).reshape(-1, 14)
        xyz_e = b[:, 3:6]
        ego = load_mat(os.path.join(args.src, 'ego_pose', f'{i:03d}.txt'))
        pw = (ego @ np.c_[xyz_e, np.ones(len(xyz_e))].T).T[:, :3]
        return (inv_pose @ np.c_[pw, np.ones(len(pw))].T).T[:, :3]

    grid_order = args.cams[:6]
    gh = (len(grid_order) + 2) // 3
    grid_writer = None
    cam_writers = {}
    try:
        for fi in frames:
            pN = pN_of(fi)
            tiles = {}
            for c in args.cams:
                fr = fmap.get((fi, c))
                if fr is None:
                    continue
                img = cv2.imread(os.path.join(args.out, *fr['rgb_path'].split('/')))
                if img is None:
                    continue
                img = render_frame(img, pN, np.array(fr['camtoworld']), np.array(fr['intrinsics'])[:3, :3],
                                   verts, fr['dynamics'], f"f{fi} cam_{c+1}")
                tiles[c] = img
                if args.per_cam_videos:
                    if c not in cam_writers:
                        cam_writers[c] = writer(os.path.join(args.viz, f'qc_video_cam{c+1}.mp4'), args.fps)
                    cam_writers[c].append_data(img[:, :, ::-1])      # BGR->RGB
            if tiles:
                tw = args.grid_w
                cell_h = max(int(im.shape[0] * tw / im.shape[1]) for im in tiles.values())
                canvas = np.zeros((gh * cell_h, 3 * tw, 3), np.uint8)
                for k, c in enumerate(grid_order):
                    if c not in tiles:
                        continue
                    r, cc = divmod(k, 3)
                    t = cv2.resize(tiles[c], (tw, int(tiles[c].shape[0] * tw / tiles[c].shape[1])))
                    canvas[r * cell_h:r * cell_h + t.shape[0], cc * tw:cc * tw + t.shape[1]] = t
                if grid_writer is None:
                    grid_writer = writer(os.path.join(args.viz, 'qc_video_grid.mp4'), args.fps)
                grid_writer.append_data(canvas[:, :, ::-1])          # BGR->RGB
            if fi % 25 == 0:
                print(f"  frame {fi} done", flush=True)
    finally:
        if grid_writer: grid_writer.close()
        for w in cam_writers.values():
            w.close()
    print(f"DONE -> {args.viz}", flush=True)

if __name__ == '__main__':
    main()
