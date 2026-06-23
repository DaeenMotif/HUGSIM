#!/usr/bin/env python3
"""Build per-dynamic-object init point clouds from REAL in-box LiDAR (using our GT boxes + flow),
so HUGSIM seeds each ObjModel from actual vehicle geometry instead of the generic benz template.

For each dynamic id, for each frame it appears in:
  - take that frame's LiDAR (cols 3:6 = ego xyz), drop ground (col10), lift to normalized world
    (inv_pose @ ego_pose @ p), then into the object's canonical (HUGSIM-vert) frame via inv(RT),
    where RT is meta_data frames[*].dynamics[did] (the same transform the renderer uses).
  - keep points inside the box extent (from verts), accumulate across frames.
Writes <out>/dynamic_points/dynamic_<id>.ply (xyz + gray rgb). Objects with too few points are
skipped so scene/__init__ falls back to the template for those.
"""
import os, json, argparse
import numpy as np

def load_mat(p): return np.loadtxt(p).reshape(4, 4)
def homog(p): return np.c_[p, np.ones(len(p))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000')
    ap.add_argument('--out', required=True, help='converted HUGSIM scene dir (has meta_data.json)')
    ap.add_argument('--min-pts', type=int, default=40, help='below this -> skip (scene uses template)')
    ap.add_argument('--max-pts', type=int, default=40000)
    ap.add_argument('--margin', type=float, default=1.05, help='box extent margin for gating')
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.out, 'meta_data.json')))
    inv_pose = np.array(meta['inv_pose'])
    verts = {k: np.array(v) for k, v in meta['verts'].items()}
    # frame index -> {did: RT}; recorded once per timestep (dynamics identical across that frame's cams)
    fr_dyn = {}
    for f in meta['frames']:
        rp = f['rgb_path']; c = int(rp.split('cam_')[1].split('/')[0]) - 1
        i = int(os.path.basename(rp).split('.')[0])
        if c == 0:
            fr_dyn[i] = {did: np.array(rt) for did, rt in f.get('dynamics', {}).items()}

    acc = {}  # did -> list of point arrays (in object/HUGSIM-vert frame)
    for i in sorted(fr_dyn):
        dyn = fr_dyn[i]
        if not dyn:
            continue
        b = np.fromfile(os.path.join(args.src, 'lidar', f'{i:03d}.bin'), np.float32).reshape(-1, 14)
        xyz_e = b[b[:, 10] < 0.5, 3:6]                      # drop ground points
        ego = load_mat(os.path.join(args.src, 'ego_pose', f'{i:03d}.txt'))
        pN = (inv_pose @ (ego @ homog(xyz_e).T)).T[:, :3]    # normalized world
        for did, RT in dyn.items():
            V = verts[did]
            l = V[:, 0].max() - V[:, 0].min()                # x extent
            ymin, ymax = V[:, 1].min(), V[:, 1].max()        # y in [-h, 0] (bottom-center, down)
            h = ymax - ymin
            w = V[:, 2].max() - V[:, 2].min()                # z extent
            phv = (np.linalg.inv(RT) @ homog(pN).T).T[:, :3]  # into object canonical frame
            m = args.margin
            sel = ((np.abs(phv[:, 0]) <= l / 2 * m) &
                   (phv[:, 1] >= ymin - 0.05 * h) & (phv[:, 1] <= ymax + 0.05 * h) &
                   (np.abs(phv[:, 2]) <= w / 2 * m))
            if sel.any():
                acc.setdefault(did, []).append(phv[sel])

    import open3d as o3d
    outdir = os.path.join(args.out, 'dynamic_points'); os.makedirs(outdir, exist_ok=True)
    kept = skipped = 0
    for did in verts:
        chunks = acc.get(did, [])
        P = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        if len(P) < args.min_pts:
            skipped += 1; continue
        if len(P) > args.max_pts:
            P = P[np.random.choice(len(P), args.max_pts, replace=False)]
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(P.astype(np.float64))
        pc.colors = o3d.utility.Vector3dVector(np.full_like(P, 0.5))   # gray; ObjModel learns color
        o3d.io.write_point_cloud(os.path.join(outdir, f'dynamic_{did}.ply'), pc)
        kept += 1
    print(f"[dyn-points] kept {kept} objects (>= {args.min_pts} pts), skipped {skipped} (sparse -> template). "
          f"counts: " + ", ".join(f"{d}:{sum(len(c) for c in acc.get(d,[]))}" for d in sorted(verts, key=int))[:400])

if __name__ == '__main__':
    main()
