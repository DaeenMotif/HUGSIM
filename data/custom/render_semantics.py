#!/usr/bin/env python3
"""Render the 3D semantic reconstruction from a trained HUGSIM model: splat the per-Gaussian
semantic features (feats3D) into a 2D map, colorize, and compare to the GT 2D semantics + RGB.
Builds a montage [ rendered RGB | rendered 3D-semantic | GT 2D-semantic ] per frame."""
import sys, os
sys.path.append(os.getcwd())
import torch, numpy as np, cv2, argparse
from omegaconf import OmegaConf
from scene import Scene
from gaussian_renderer import render, GaussianModel
from utils.semantic_utils import colorize

def to_rgb_uint8(t):  # t: 3xHxW in [0,1]
    return (t.clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000',
                    help='for GT 2D semantics under <converted>/semantics; pass --sem-dir to override')
    ap.add_argument('--sem-dir', default='/home/daeen/HUGSIM/datasets/000/semantics')
    ap.add_argument('--cam', type=int, default=1)
    ap.add_argument('--frames', type=int, nargs='+', default=[0, 60, 125, 200])
    ap.add_argument('--out', required=True)
    ap.add_argument('--panel-w', type=int, default=560)
    args = ap.parse_args()

    cfg = OmegaConf.load(os.path.join(args.model_path, 'cfg.yaml')); cfg.model_path = args.model_path
    with torch.no_grad():
        g = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)
        scene = Scene(cfg, g, load_iteration=args.iteration, shuffle=False, data_type=cfg.data_type)
        bg = torch.tensor([1., 1, 1] if cfg.model.white_background else [0, 0, 0], device='cuda')
        cams = {int(c.image_name.split('_')[-1]): c for c in (scene.getTrainCameras() + scene.getTestCameras())
                if c.image_name.startswith(f'cam_{args.cam}_')}

        def sem_to_rgb(sem_np):  # int HxW -> BGR uint8 via HUGSIM palette
            pil = colorize(sem_np)
            return np.array(pil.convert('RGB'))[:, :, ::-1]

        rows = []
        for fi in args.frames:
            v = cams.get(fi)
            if v is None:
                print("no view for frame", fi); continue
            rp = render(v, v, scene.gaussians, scene.dynamic_gaussians, None, bg, False)
            rgb = to_rgb_uint8(rp['render'])[:, :, ::-1]                       # -> BGR for cv2
            sem = torch.argmax(rp['feats'], dim=0).cpu().numpy()              # rendered 3D semantic
            sem_rgb = sem_to_rgb(sem)
            gtp = os.path.join(args.sem_dir, f'cam_{args.cam}', f'{fi:06d}.npy')
            gt_rgb = sem_to_rgb(np.load(gtp)) if os.path.exists(gtp) else np.zeros_like(sem_rgb)
            H, W = rgb.shape[:2]; pw = args.panel_w; ph = int(H * pw / W)
            tiles = [cv2.resize(x, (pw, ph)) for x in (rgb, sem_rgb, gt_rgb)]
            sep = np.full((ph, 4, 3), 255, np.uint8)
            row = np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]])
            cv2.putText(row, f"frame {fi}:  RGB render | 3D-semantic render | GT 2D-semantic",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            rows.append(row); rows.append(np.full((4, row.shape[1], 3), 255, np.uint8))
        montage = np.vstack(rows)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        cv2.imwrite(args.out, montage)
        print("wrote", args.out, montage.shape)

if __name__ == '__main__':
    main()
