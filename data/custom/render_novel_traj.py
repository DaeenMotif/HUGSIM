#!/usr/bin/env python3
"""Render a NOVEL ego trajectory from a trained HUGSIM checkpoint: shift the ego laterally into the
LEFT lane and drive the same path. Deterministic lateral offset of each front-cam pose (no planner,
no re-train). Dynamic objects stay at their real world positions (their B2W is world-frame), so this
shows 'what the ego would see from the left lane'. Outputs a left-lane video + an original|left SBS.

render() uses viewmats=inv(viewpoint.c2w) at render time, so overriding viewpoint.c2w is sufficient."""
import sys, os
sys.path.append(os.getcwd())
import torch, numpy as np, argparse, cv2, imageio
from omegaconf import OmegaConf
from scene import Scene
from gaussian_renderer import render, GaussianModel

def writer(path, fps):
    return imageio.get_writer(path, format='FFMPEG', mode='I', fps=fps, codec='libx264',
                              macro_block_size=16, pixelformat='yuv420p',
                              output_params=['-crf', '30', '-preset', 'veryfast',
                                             '-profile:v', 'main', '-movflags', '+faststart'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True, help='exported scene dir (has scene.pth, cfg.yaml)')
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--shift', type=float, default=3.5, help='meters to move LEFT (one lane ~3.5)')
    ap.add_argument('--cam', type=int, default=1, help='1-based cam id to render (1=front)')
    ap.add_argument('--viz', required=True)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--limit', type=int, default=0, help='render only first N frames (0=all) for a quick test')
    args = ap.parse_args()
    os.makedirs(args.viz, exist_ok=True)

    cfg = OmegaConf.load(os.path.join(args.model_path, 'cfg.yaml')); cfg.model_path = args.model_path
    with torch.no_grad():
        g = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)
        scene = Scene(cfg, g, load_iteration=args.iteration, shuffle=False, data_type=cfg.data_type)
        bg = torch.tensor([1., 1, 1] if cfg.model.white_background else [0, 0, 0], device='cuda')
        cams = [c for c in (scene.getTrainCameras() + scene.getTestCameras())
                if c.image_name.startswith(f'cam_{args.cam}_')]
        cams.sort(key=lambda c: int(c.image_name.split('_')[-1]))
        if args.limit > 0: cams = cams[:args.limit]
        print(f"[novel-traj] {len(cams)} frames, cam_{args.cam}, left shift {args.shift} m", flush=True)

        def render_rgb(view, c2w_override=None):
            orig = view.c2w
            if c2w_override is not None: view.c2w = c2w_override
            rp = render(view, view, scene.gaussians, scene.dynamic_gaussians, None, bg, False)
            view.c2w = orig
            img = rp['render'].clamp(0, 1).detach().cpu().numpy().transpose(1, 2, 0)  # HxWx3 RGB
            return (img * 255).astype(np.uint8)

        wL = writer(os.path.join(args.viz, f'novel_leftlane_{args.shift:.1f}m_cam{args.cam}.mp4'), args.fps)
        wS = writer(os.path.join(args.viz, f'novel_sbs_orig_vs_left_{args.shift:.1f}m_cam{args.cam}.mp4'), args.fps)
        try:
            for k, view in enumerate(cams):
                c2w = view.c2w.clone(); R = c2w[:3, :3]; t = c2w[:3, 3]
                left = -R[:, 0].clone(); left[1] = 0.0            # horizontal left (world y = down)
                left = left / (left.norm() + 1e-9)
                c2wL = c2w.clone(); c2wL[:3, 3] = t + args.shift * left
                imgO = render_rgb(view)
                imgL = render_rgb(view, c2wL)
                lab = imgL.copy(); cv2.putText(lab, f"LEFT LANE +{args.shift:.1f}m", (12, 34),
                                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
                wL.append_data(lab)
                o = imgO.copy(); cv2.putText(o, "original lane", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
                sbs = np.hstack([o, np.full((o.shape[0], 6, 3), 255, np.uint8), lab])
                wS.append_data(sbs)
                if k % 25 == 0: print(f"  frame {k}", flush=True)
        finally:
            wL.close(); wS.close()
        print("[novel-traj] done ->", args.viz, flush=True)

if __name__ == '__main__':
    main()
