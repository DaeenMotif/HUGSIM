#!/usr/bin/env python3
"""Plot HUGSIM recon training curves: train_ground RGB loss, train RGB loss, the dist3d ground
regularizer (separate axis — it's ~1000x the RGB scale), and validation PSNR at checkpoints.
Sources: stdout logs (RGB/dist3d every 10 iters; no tensorboard) + results.json."""
import os, re, json, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def parse(text, key):
    """(iter -> value) for a postfix key like RGB or dist3d/dist, from tqdm lines."""
    pts = {}
    pat = re.compile(rf'(\d+)/\d+\s*\[[^\]]*?{key}=([0-9.]+)')
    for m in pat.finditer(text.replace('\r', '\n')):
        pts[int(m.group(1))] = float(m.group(2))
    return sorted(pts.items())

def smooth(xy, frac=40):
    if not xy: return [], [], [], []
    xs, ys = map(list, zip(*xy))
    w = max(2, len(ys) // frac)
    if len(ys) >= w:
        ys_s = np.convolve(np.array(ys, float), np.ones(w) / w, mode='valid')
        return xs, ys, xs[w - 1:], ys_s
    return xs, ys, xs, ys

def load_res(p):
    try: return json.load(open(p))
    except Exception: return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main-log', required=True, help='train.py log (RGB + dist3d)')
    ap.add_argument('--ground-log', default=None, help='train_ground.py log (RGB); optional')
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    main_txt = open(args.main_log, errors='ignore').read()
    # if the main log also contains a train_ground phase, keep only the train.py part
    gi = main_txt.find('==== train (')
    if gi > 0: main_txt = main_txt[gi:]
    rgb = parse(main_txt, 'RGB')
    dist = parse(main_txt, 'dist3d')

    g_rgb = []
    if args.ground_log and os.path.exists(args.ground_log):
        gtxt = open(args.ground_log, errors='ignore').read()
        gm = gtxt.find('==== train (')          # cut off the train.py phase if present
        if gm > 0: gtxt = gtxt[:gm]
        g_rgb = parse(gtxt, 'RGB')

    res_main = load_res(os.path.join(args.model, 'results.json'))
    res_grd = load_res(os.path.join(args.model, 'ground', 'results.json'))

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
    for a, xy, title, col in [(ax[0], g_rgb, 'train_ground: RGB loss', 'tab:blue'),
                              (ax[1], rgb, 'train: RGB loss', 'tab:orange'),
                              (ax[2], dist, 'train: dist3d (ground reg.)', 'tab:green')]:
        x, y, sx, sy = smooth(xy)
        if x:
            a.plot(x, y, lw=0.5, color=col, alpha=.22)
            a.plot(sx, sy, lw=1.7, color=col)
        else:
            a.text(0.5, 0.5, 'no data', ha='center', transform=a.transAxes)
        a.set_title(title); a.set_xlabel('iter'); a.grid(alpha=.3)
    plotted = False
    for res, lbl, c in [(res_main, 'full-scene test', 'tab:blue'), (res_grd, 'ground test', 'tab:gray')]:
        if res and res.get('test'):
            its = sorted(int(k) for k in res['test'])
            ax[3].plot(its, [res['test'][str(i)]['psnr'] for i in its], 'o-', label=lbl, color=c); plotted = True
    ax[3].set_title('validation PSNR @ checkpoints'); ax[3].set_xlabel('iter'); ax[3].set_ylabel('PSNR (dB)'); ax[3].grid(alpha=.3)
    if plotted: ax[3].legend()
    fig.suptitle(f"{os.path.basename(args.model.rstrip('/'))} — reconstruction losses & validation", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out} | ground_rgb={len(g_rgb)} rgb={len(rgb)} dist3d={len(dist)}")

if __name__ == '__main__':
    main()
