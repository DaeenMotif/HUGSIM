#!/usr/bin/env python3
"""v2 (no unicycle) vs v3 (unicycle) side-by-side on MOVING vehicles.

For each target track, project its per-frame box center (meta_data dynamics, world frame) into every
camera, score prominence (in-frame, close, centered), pick the best few views, and crop the SAME
(cam,frame) render from both v2 and v3 -> montage [v2 | v3] per view. Reveals whether the unicycle
sharpens / de-ghosts dynamic vehicles vs the plain Street-Gaussians-style per-frame box poses.
"""
import sys, os, json, argparse, glob, re
import numpy as np
from PIL import Image, ImageDraw


def load_frames(meta):
    d = json.load(open(meta))
    out = []
    for f in d['frames']:
        m = re.search(r'cam_(\d+)/(\d+)\.', f['rgb_path'])
        if not m:
            continue
        out.append(dict(cam=int(m.group(1)), fid=m.group(2),
                        c2w=np.asarray(f['camtoworld'], np.float64),
                        K=np.asarray(f['intrinsics'], np.float64),
                        W=f['width'], H=f['height'],
                        dyn={k: np.asarray(v, np.float64) for k, v in f.get('dynamics', {}).items()},
                        t=f['timestamp']))
    return out


def project(c2w, K, Xw, W, H):
    Xc = np.linalg.inv(c2w) @ np.append(Xw, 1.0)
    z = Xc[2]
    if z <= 0.3:
        return None
    uv = K[:3, :3] @ (Xc[:3] / z)
    u, v = uv[0], uv[1]
    if not (0 <= u < W and 0 <= v < H):
        return None
    center = 1.0 - (abs(u - W / 2) / (W / 2) + abs(v - H / 2) / (H / 2)) / 2
    return dict(u=u, v=v, z=z, score=center / z)  # closer + centered = higher


def find_png(exp, cam, fid, it):
    for split in ('test', 'train'):
        p = os.path.join(exp, split, f'ours_{it}', 'render', f'cam_{cam}_{fid}.png')
        if os.path.exists(p):
            return p
    return None


def crop(png, u, v, z, fx, real=7.0, minc=150, maxc=520):
    im = np.array(Image.open(png).convert('RGB'))
    H, W = im.shape[:2]
    half = int(np.clip(fx * real / z / 2, minc // 2, maxc // 2))
    x0, x1 = max(0, int(u) - half), min(W, int(u) + half)
    y0, y1 = max(0, int(v) - half), min(H, int(v) + half)
    c = im[y0:y1, x0:x1]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--meta', default='/home/daeen/HUGSIM/datasets/000/meta_data.json')
    ap.add_argument('--v2', default='/home/daeen/HUGSIM/models/000_v2/exports/iter30000')
    ap.add_argument('--v3', default='/home/daeen/HUGSIM/models/000_v3/exports/iter30000')
    ap.add_argument('--tracks', default='5,4,1,2,6,33')
    ap.add_argument('--per-track', type=int, default=1)
    ap.add_argument('--it', type=int, default=30000)
    ap.add_argument('--out', default='/home/daeen/HUGSIM/viz/compare_v2_v3_vehicles.png')
    args = ap.parse_args()

    frames = load_frames(args.meta)
    tracks = args.tracks.split(',')
    rows = []
    for tid in tracks:
        cand = []
        for f in frames:
            if tid not in f['dyn']:
                continue
            pr = project(f['c2w'], f['K'], f['dyn'][tid][:3, 3], f['W'], f['H'])
            if pr:
                cand.append((pr['score'], f, pr))
        cand.sort(key=lambda x: -x[0])
        picks, seen = [], set()
        for sc, f, pr in cand:
            key = (f['cam'], int(int(f['fid']) / 25))  # spread picks across time/cam
            if key in seen:
                continue
            p2, p3 = find_png(args.v2, f['cam'], f['fid'], args.it), find_png(args.v3, f['cam'], f['fid'], args.it)
            if not (p2 and p3):
                continue
            seen.add(key)
            fx = f['K'][0, 0]
            c2 = crop(p2, pr['u'], pr['v'], pr['z'], fx)
            c3 = crop(p3, pr['u'], pr['v'], pr['z'], fx)
            picks.append((tid, f['cam'], f['fid'], pr['z'], c2, c3))
            if len(picks) >= args.per_track:
                break
        rows.extend(picks)

    if not rows:
        raise SystemExit("no vehicle views found")
    # montage: each row = [v2 | v3], normalized to common tile height
    TH = 360
    def fit(c):
        h, w = c.shape[:2]
        nw = max(1, int(w * TH / h))
        return np.array(Image.fromarray(c).resize((nw, TH)))
    panels = []
    for tid, cam, fid, z, c2, c3 in rows:
        a, b = fit(c2), fit(c3)
        w = max(a.shape[1], b.shape[1])
        def pad(x):
            return np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)), constant_values=20)
        sep = np.full((TH, 6, 3), 255, np.uint8)
        row = np.concatenate([pad(a), sep, pad(b)], 1)
        # label strip
        lab = Image.new('RGB', (row.shape[1], 22), (0, 0, 0)); d = ImageDraw.Draw(lab)
        d.text((4, 4), f"track {tid}  cam{cam} f{fid}  z={z:.0f}m     [ v2 no-uc | v3 unicycle ]", fill=(230, 230, 80))
        panels.append(np.concatenate([np.array(lab), row], 0))
    W = max(p.shape[1] for p in panels)
    panels = [np.pad(p, ((0, 0), (0, W - p.shape[1]), (0, 0)), constant_values=20) for p in panels]
    gap = np.full((8, W, 3), 60, np.uint8)
    final = panels[0]
    for p in panels[1:]:
        final = np.concatenate([final, gap, p], 0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Image.fromarray(final).save(args.out)
    print(f"wrote {args.out}  ({len(rows)} vehicle views, tracks={tracks})")


if __name__ == '__main__':
    main()
