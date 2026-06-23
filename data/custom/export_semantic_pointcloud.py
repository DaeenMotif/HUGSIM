#!/usr/bin/env python3
"""Export the 3D semantic reconstruction as a POINT CLOUD: every Gaussian center (world frame)
colored by its learned semantic class argmax(feats3D). Static + ground (get_full_*) plus each
dynamic vehicle placed at its first-frame pose. Writes a .ply (view in MeshLab/CloudCompare) and
a BEV/side/perspective PNG montage. World axes: x=right, y=down, z=forward (OpenCV, front-cam frame0)."""
import sys, os
sys.path.append(os.getcwd())
import torch, numpy as np, json, argparse
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from omegaconf import OmegaConf
from scene import Scene
from gaussian_renderer import GaussianModel
from utils.semantic_utils import trainId2color, trainId2name

def cls_to_rgb(cls):
    rgb = np.full((len(cls), 3), 128, np.uint8)
    for k in np.unique(cls):
        rgb[cls == k] = trainId2color.get(int(k), (128, 128, 128))
    return rgb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--out-ply', required=True)
    ap.add_argument('--out-png', required=True)
    ap.add_argument('--opacity', type=float, default=0.1, help='drop Gaussians below this opacity (floaters)')
    ap.add_argument('--max-render', type=int, default=250000, help='subsample for the matplotlib views')
    args = ap.parse_args()

    cfg = OmegaConf.load(os.path.join(args.model_path, 'cfg.yaml')); cfg.model_path = args.model_path
    with torch.no_grad():
        g = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)
        scene = Scene(cfg, g, load_iteration=args.iteration, shuffle=False, data_type=cfg.data_type)
        xyz = g.get_full_xyz.detach().cpu().numpy()
        cls = g.get_full_3D_features.detach().cpu().numpy().argmax(1)
        op = g.get_full_opacity.detach().cpu().numpy().ravel()
        keep = op > args.opacity
        xyz, cls = xyz[keep], cls[keep]
        print(f"static+ground gaussians kept: {len(xyz)} (of {len(op)})")

        # dynamic vehicles at first-frame pose
        meta = json.load(open(os.path.join(args.model_path, 'meta_data.json')))
        first_rt = {}
        for f in meta['frames']:
            for did, rt in f.get('dynamics', {}).items():
                first_rt.setdefault(did, np.array(rt))
        dn = 0
        for did, dg in scene.dynamic_gaussians.items():
            if did not in first_rt:
                continue
            ox = dg.get_xyz.detach().cpu().numpy()
            RT = first_rt[did]
            wx = (RT[:3, :3] @ ox.T).T + RT[:3, 3]
            dc = dg.get_3D_features.detach().cpu().numpy().argmax(1)
            xyz = np.vstack([xyz, wx]); cls = np.concatenate([cls, dc]); dn += len(wx)
        print(f"+ dynamic-vehicle gaussians: {dn}")
        rgb = cls_to_rgb(cls)

    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    os.makedirs(os.path.dirname(args.out_ply), exist_ok=True)
    o3d.io.write_point_cloud(args.out_ply, pc)
    print("wrote PLY:", args.out_ply, "points:", len(xyz))

    # rendered views (subsample)
    if len(xyz) > args.max_render:
        idx = np.random.choice(len(xyz), args.max_render, replace=False)
        xr, cr = xyz[idx], rgb[idx] / 255.0
    else:
        xr, cr = xyz, rgb / 255.0
    fig = plt.figure(figsize=(22, 7))
    ax = fig.add_subplot(1, 3, 1); ax.scatter(xr[:, 2], -xr[:, 0], c=cr, s=0.2, linewidths=0)
    ax.set_title("BEV (top-down): forward z → , lateral ↑"); ax.set_aspect('equal'); ax.set_xlabel('z (m)'); ax.set_ylabel('-x (m)')
    ax2 = fig.add_subplot(1, 3, 2); ax2.scatter(xr[:, 2], -xr[:, 1], c=cr, s=0.2, linewidths=0)
    ax2.set_title("side: forward z → , height ↑"); ax2.set_xlabel('z (m)'); ax2.set_ylabel('-y (m)')
    ax3 = fig.add_subplot(1, 3, 3, projection='3d'); ax3.scatter(xr[:, 2], -xr[:, 0], -xr[:, 1], c=cr, s=0.15, linewidths=0)
    ax3.set_title("3D perspective"); ax3.view_init(elev=18, azim=-72); ax3.set_xlabel('z'); ax3.set_ylabel('-x'); ax3.set_zlabel('-y')
    present = sorted(set(cls.tolist()))
    handles = [Patch(facecolor=np.array(trainId2color.get(c, (128,128,128)))/255.0, label=f"{c} {trainId2name.get(c,'?')}") for c in present]
    fig.legend(handles=handles, loc='lower center', ncol=min(10, len(handles)), fontsize=8, framealpha=0.9)
    fig.suptitle(f"3D semantic reconstruction — {os.path.basename(args.model_path)} ({len(xyz)} pts)", fontsize=13)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(args.out_png, dpi=110)
    print("wrote PNG:", args.out_png)

if __name__ == '__main__':
    main()
