#!/usr/bin/env python3
"""Stitch rendered frames into a 6-camera GRID video (render-only, no GT), with optional per-cam
videos. Reads <model>/{train,test}/ours_<iter>/render/cam_<c>_<frame>.png produced by fast_render."""
import os, re, glob, argparse
import numpy as np, cv2, imageio

CAM_NAMES = {1: 'FRONT', 2: 'FRONT_LEFT', 3: 'FRONT_RIGHT', 4: 'REAR_LEFT', 5: 'REAR_RIGHT', 6: 'REAR'}

def writer(path, fps):
    return imageio.get_writer(path, format='FFMPEG', mode='I', fps=fps, codec='libx264',
                              macro_block_size=16, pixelformat='yuv420p',
                              output_params=['-crf', '30', '-preset', 'veryfast',
                                             '-profile:v', 'main', '-movflags', '+faststart'])

def collect(model, it, cam):
    """frame -> render png path, merged across train+test for camera cam (1-based)."""
    out = {}
    for split in ('train', 'test'):
        for rp in glob.glob(os.path.join(model, split, f'ours_{it}', 'render', f'cam_{cam}_*.png')):
            m = re.search(rf'cam_{cam}_(\d+)\.png$', rp)
            if m:
                out[int(m.group(1))] = rp
    return [out[f] for f in sorted(out)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--iter', type=int, required=True)
    ap.add_argument('--cams', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--viz', required=True)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--grid-w', type=int, default=640, help='per-tile width in the grid')
    ap.add_argument('--per-cam-videos', action='store_true', help='also write per-camera render videos')
    args = ap.parse_args()
    os.makedirs(args.viz, exist_ok=True)

    seqs = {c: collect(args.model, args.iter, c) for c in args.cams}
    n = max((len(v) for v in seqs.values()), default=0)
    print(f"[iter {args.iter}] frames/cam: " + ", ".join(f"cam{c}={len(seqs[c])}" for c in args.cams), flush=True)
    if n == 0:
        raise SystemExit(f"ERROR: no renders found for iter {args.iter}")

    grid_order = args.cams[:6]
    gh = (len(grid_order) + 2) // 3
    gw = writer(os.path.join(args.viz, f'render_iter{args.iter}_grid.mp4'), args.fps)
    camw = ({c: writer(os.path.join(args.viz, f'render_iter{args.iter}_cam{c}.mp4'), args.fps) for c in args.cams}
            if args.per_cam_videos else {})
    nwr = 0
    try:
        for k in range(n):
            tiles = {}
            for c in args.cams:
                if k >= len(seqs[c]):
                    continue
                rp = seqs[c][k]
                rd = cv2.imread(rp)
                if rd is None:
                    __import__('time').sleep(0.3); rd = cv2.imread(rp)
                if rd is None:
                    continue
                lab = rd.copy()
                cv2.putText(lab, f"cam_{c} {CAM_NAMES.get(c, '')}", (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                if c in camw:
                    camw[c].append_data(lab[:, :, ::-1])
                tw = args.grid_w
                tiles[c] = cv2.resize(lab, (tw, int(lab.shape[0] * tw / lab.shape[1])))
            if tiles:
                cell = max(t.shape[0] for t in tiles.values())
                tw = args.grid_w
                canvas = np.zeros((gh * cell, 3 * tw, 3), np.uint8)
                for i, c in enumerate(grid_order):
                    if c not in tiles:
                        continue
                    r, cc = divmod(i, 3)
                    t = tiles[c]
                    canvas[r * cell:r * cell + t.shape[0], cc * tw:cc * tw + t.shape[1]] = t
                gw.append_data(canvas[:, :, ::-1])
                nwr += 1
    finally:
        gw.close()
        for w in camw.values():
            w.close()
    if nwr == 0:
        raise SystemExit(f"ERROR: 0 frames assembled for iter {args.iter}")
    print(f"  wrote {args.viz}/render_iter{args.iter}_grid.mp4 ({nwr} frames)"
          f"{' + per-cam' if camw else ''}", flush=True)

if __name__ == '__main__':
    main()
