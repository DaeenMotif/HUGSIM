#!/usr/bin/env python3
"""Overlay RAW per-frame box trajectory vs the UNICYCLE-fitted/smoothed path, per dynamic vehicle.

Raw centers come from meta_data.json frames[].dynamics[track_id] (4x4 box->world), front cam (cam_1),
the exact source the unicycle is built from (utils/dynamic_utils.create_unicycle_model).
Fitted path comes from <export>/unicycle_{id}.pth (capture tuple) restored + densely sampled via
unicycle.forward() (kinematic integration). Shows whether the unicycle denoises the noisy boxes.
"""
import sys, os, json, argparse, glob
sys.path.append(os.getcwd())
import numpy as np, torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils.dynamic_utils import unicycle


def raw_tracks(meta_path, cam_key='cam_1'):
    d = json.load(open(meta_path))
    frames = [f for f in d['frames'] if cam_key in f['rgb_path']]
    frames.sort(key=lambda f: f['timestamp'])
    t0 = frames[0]['timestamp']
    tracks = {}
    for f in frames:
        t = f['timestamp'] - t0
        for tid, b2w in f.get('dynamics', {}).items():
            b2w = np.asarray(b2w, np.float64)
            tracks.setdefault(tid, []).append((t, b2w[0, 3], b2w[2, 3]))  # (time, x, z)
    return {k: np.array(v) for k, v in tracks.items()}


def fitted_path(pth, n_dense=200):
    cap = torch.load(pth, map_location='cpu', weights_only=False)
    m = unicycle.restore(cap)
    a = m.a.detach().cpu().numpy(); b = m.b.detach().cpu().numpy()
    ts = m.train_timestamp.detach().cpu().numpy()
    dense_t = np.linspace(ts[0], ts[-1], n_dense)
    da, db = [], []
    with torch.no_grad():
        for t in dense_t:
            ra, rb, *_ = m.forward(torch.tensor(float(t)))
            da.append(float(ra)); db.append(float(rb))
    return a, b, ts, np.array(da), np.array(db), dense_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', default='/home/daeen/HUGSIM/datasets/000/meta_data.json')
    ap.add_argument('--export', default='/home/daeen/HUGSIM/models/000_v3/exports/iter30000')
    ap.add_argument('--out', default='/home/daeen/HUGSIM/viz/recon_v3/unicycle_trajectories.png')
    ap.add_argument('--topk', type=int, default=9)
    args = ap.parse_args()

    raw = raw_tracks(args.meta)
    span = {k: float(np.linalg.norm(v[:, 1:].max(0) - v[:, 1:].min(0))) for k, v in raw.items() if len(v) >= 3}
    moving = sorted(span, key=span.get, reverse=True)[:args.topk]
    print("most-moving tracks (id: span_m):", {k: round(span[k], 1) for k in moving})

    n = len(moving); cols = 3; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.8)); axes = np.array(axes).ravel()
    for ax, tid in zip(axes, moving):
        r = raw[tid]
        pth = os.path.join(args.export, f'unicycle_{tid}.pth')
        ax.plot(r[:, 1], r[:, 2], '-', color='0.7', lw=1, zorder=1)
        ax.scatter(r[:, 1], r[:, 2], c=r[:, 0], cmap='Greys', s=42, marker='o',
                   edgecolors='0.4', linewidths=0.5, zorder=2, label='raw boxes')
        if os.path.exists(pth):
            a, b, ts, da, db, dt = fitted_path(pth)
            ax.scatter(da, db, c=dt, cmap='viridis', s=4, zorder=3)
            ax.plot(a, b, 'x', color='red', ms=6, mew=1.4, zorder=4, label='fitted waypts')
        ax.set_title(f"track {tid}  ({len(r)} obs, {span[tid]:.0f} m)", fontsize=9)
        ax.axis('equal'); ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='best')
    for ax in axes[n:]: ax.axis('off')
    fig.suptitle('Per-vehicle trajectory: raw boxes (gray, time-shaded) vs unicycle smooth path (viridis line) + fitted waypoints (red x)', fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=120); print("wrote", args.out)


if __name__ == '__main__':
    main()
