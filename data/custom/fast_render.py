#!/usr/bin/env python3
"""Lightweight render of an exported HUGSIM scene: saves ONLY render + gt (no semantic/depth/flow/
error_map), which makes it ~10x faster than eval_render/render.py (whose dpi=1000 error-map savefig
dominates). Writes the same dir layout render.py uses so assemble_render_video.py works unchanged:
    <model_path>/{train,test}/ours_<iter>/{render,gt}/<image_name>.png
"""
import sys, os
sys.path.append(os.getcwd())
import torch
import torchvision
from os import makedirs
from argparse import ArgumentParser
from omegaconf import OmegaConf
from tqdm import tqdm
from scene import Scene
from gaussian_renderer import render, GaussianModel

GAP = {'kitti': 2, 'kitti360': 4, 'waymo': 3, 'nuscenes': 6, 'pandaset': 6}

def render_set(name, scene, background):
    base = os.path.join(scene.model_path, name, f"ours_{scene.loaded_iter}")
    rdir = os.path.join(base, "render")
    makedirs(rdir, exist_ok=True)
    views = scene.getTrainCameras() if name == 'train' else scene.getTestCameras()
    gap = GAP.get(scene.data_type, 3)
    for idx, view in enumerate(tqdm(views, desc=f"fast-render {name}")):
        prev = views[idx - gap] if idx - gap >= 0 else views[0]
        with torch.no_grad():
            rp = render(view, prev, scene.gaussians, scene.dynamic_gaussians, None, background, False)
        # render-only (no GT) — grids are render-only; ~2x faster
        torchvision.utils.save_image(rp['render'].detach().clamp(0, 1), os.path.join(rdir, view.image_name + ".png"))

def main():
    ap = ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_test", action="store_true")
    args = ap.parse_args()
    cfg = OmegaConf.load(os.path.join(args.model_path, 'cfg.yaml'))
    cfg.model_path = args.model_path
    with torch.no_grad():
        g = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)
        scene = Scene(cfg, g, load_iteration=args.iteration, shuffle=False, data_type=cfg.data_type)
        bg = torch.tensor([1, 1, 1] if cfg.model.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        if not args.skip_train:
            render_set("train", scene, bg)
        if not args.skip_test:
            render_set("test", scene, bg)
    print("fast_render done ->", args.model_path)

if __name__ == "__main__":
    main()
