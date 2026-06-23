#!/usr/bin/env python3
"""
Convert our drivestudio-Waymo-style scene -> HUGSIM reconstruction input.

Source (read-only):  /home/daeen/lidar_annotation/outputs/drivestudio_scene/000
Target (--out):      a HUGSIM scene dir consumed via `--source_path` (meta_data.json + ply + pkl + images + masks)

Conventions are VERIFIED against:
  - HUGSIM authoritative target builder: data/waymo/load.py  (get_vertices, inv_pose, frames ordering, OPENCV camera_model)
  - drivestudio source loader:           datasets/waymo/waymo_sourceloader.py
  - our frame_info.json + the actual extrinsics matrix

KEY CORRECTION vs the recon spec: our `extrinsics/{c}.txt` are ALREADY OpenCV-cam->ego
(frame_info: "OpenCV camera axes"; verified by the matrix: cam-x->ego-right, cam-y->ego-down,
cam-z->ego-forward). Stock drivestudio stores Waymo-cam->ego and applies OPENCV2DATASET; OUR
pipeline already baked that in. Therefore:  c2w = ego_pose[i] @ extrinsics[c]   (NO opengl2waymo).

Idempotent; never writes under --src.
"""
import os, sys, json, pickle, argparse, glob
import numpy as np
import cv2

# ----------------------------------------------------------------------------- helpers
def load_mat(path):
    return np.loadtxt(path).reshape(4, 4)

def get_vertices(dim, bottom_center=np.array([0.0, 0.0, 0.0])):
    """IDENTICAL to data/waymo/load.py. dim = [length, height, width]; bottom-center origin,
    x=length(+/-l/2), y=height (0 .. -h, i.e. DOWN), z=width(+/-w/2). Returns 8x3."""
    vertices = bottom_center[None, :].repeat(8, axis=0)
    vertices[:4, 0] = vertices[:4, 0] + dim[0] / 2
    vertices[4:, 0] = vertices[4:, 0] - dim[0] / 2
    vertices[[0, 1, 4, 5], 1] = vertices[[0, 1, 4, 5], 1]
    vertices[[2, 3, 6, 7], 1] = vertices[[2, 3, 6, 7], 1] - dim[1]
    vertices[[0, 2, 5, 7], 2] = vertices[[0, 2, 5, 7], 2] + dim[2] / 2
    vertices[[1, 3, 4, 6], 2] = vertices[[1, 3, 4, 6], 2] - dim[2] / 2
    return vertices

# HUGSIM-vert-local (x=length, y=height-DOWN, z=width) -> our object-ENU-local (x=heading/length, y=left/width, z=up/height)
# columns = images of hv axes expressed in ol coords:  hv_x->(1,0,0), hv_y->(0,0,-1), hv_z->(0,1,0)
A_HV2OL = np.array([[1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, -1.0, 0.0]])

def T_hv2ol(h):
    """4x4: HUGSIM vert-local (bottom-center) -> our object-local (center origin). Bottom is at ol -z by h/2."""
    T = np.eye(4)
    T[:3, :3] = A_HV2OL
    T[:3, 3] = np.array([0.0, 0.0, -h / 2.0])
    return T

def project(points_w, c2w_norm, K3):
    """points_w (N,3) in normalized world -> (uv (N,2) int, valid (N,) bool, depth (N,)). OpenCV."""
    w2c = np.linalg.inv(c2w_norm)
    pc = (w2c[:3, :3] @ points_w.T).T + w2c[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        scr = (K3 @ pc.T).T
        uv = scr[:, :2] / scr[:, 2:3]
    return uv, z, pc

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/daeen/lidar_annotation/outputs/drivestudio_scene/000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cams', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--frames', default=None, help='subset like "0-30" or "0,5,10" for smoke tests; default all')
    ap.add_argument('--target-points', type=int, default=200000, help='approx per-cloud point budget')
    ap.add_argument('--move-thresh', type=float, default=1.0, help='m; instances moving more than this are dynamic')
    ap.add_argument('--no-color', action='store_true', help='skip per-point RGB sampling (gray clouds, faster)')
    ap.add_argument('--dyn-classes', nargs='+', default=['Vehicle'],
                    help='instance classes modeled as dynamic objects (default: vehicles only)')
    ap.add_argument('--mask-cat', default='vehicle', choices=['all', 'vehicle', 'human'],
                    help='dynamic_masks/<cat> used to build the keep-mask (default: vehicle)')
    ap.add_argument('--skip-images', action='store_true',
                    help='reuse existing images/ (class-independent; big time saver on re-runs)')
    args = ap.parse_args()

    SRC, OUT = args.src, args.out
    FRONT = args.cams[0]  # cam 0 = CAM_FRONT -> cam_1; defines inv_pose
    assert FRONT == 0, "front camera (id 0) expected first for inv_pose normalization"

    finfo = json.load(open(os.path.join(SRC, 'frame_info.json')))
    num_frames = finfo['num_frames']
    fps = finfo.get('frame_rate_hz', 10)
    dt = 1.0 / fps

    # frame subset
    if args.frames is None:
        frame_ids = list(range(num_frames))
    elif '-' in args.frames:
        a, b = args.frames.split('-'); frame_ids = list(range(int(a), int(b) + 1))
    else:
        frame_ids = [int(x) for x in args.frames.split(',')]
    frame_ids = [i for i in frame_ids if 0 <= i < num_frames]
    print(f"[cfg] frames={len(frame_ids)} ({frame_ids[0]}..{frame_ids[-1]})  cams={args.cams}")

    # --- calibration ---
    extr = {c: load_mat(os.path.join(SRC, 'extrinsics', f'{c}.txt')) for c in args.cams}          # OpenCV cam->ego
    intr = {c: np.loadtxt(os.path.join(SRC, 'intrinsics', f'{c}.txt')) for c in args.cams}         # [fx,fy,cx,cy,...]
    for c in args.cams:
        assert np.allclose(intr[c][4:9], 0), f"cam {c} has nonzero distortion {intr[c][4:9]}; images must be undistorted"
    ego = {i: load_mat(os.path.join(SRC, 'ego_pose', f'{i:03d}.txt')) for i in range(num_frames)}  # ego->world(ENU)

    def K3_of(c):
        fx, fy, cx, cy = intr[c][:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def K4_of(c):
        fx, fy, cx, cy = intr[c][:4]
        K = np.eye(4); K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx, fy, cx, cy
        return K

    def c2w(i, c):
        return ego[i] @ extr[c]                       # OpenCV cam->world, NO opengl2waymo (see header)

    inv_pose = np.linalg.inv(c2w(0, FRONT))            # normalize: front cam, frame 0 -> identity
    assert np.allclose(inv_pose @ c2w(0, FRONT), np.eye(4), atol=1e-5)
    def c2w_norm(i, c):
        return inv_pose @ c2w(i, c)

    # --- dirs ---
    for c in args.cams:
        os.makedirs(os.path.join(OUT, 'images', f'cam_{c+1}'), exist_ok=True)
        os.makedirs(os.path.join(OUT, 'masks', f'cam_{c+1}'), exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'ego_masks'), exist_ok=True)

    # --- per-cam image size (constant across frames) ---
    sizes = {}
    for c in args.cams:
        im0 = cv2.imread(os.path.join(SRC, 'images', f'{frame_ids[0]:03d}_{c}.jpg'))
        assert im0 is not None, f"missing image {frame_ids[0]:03d}_{c}.jpg"
        sizes[c] = im0.shape[:2]

    # --- images (class-independent; skippable) ---
    if args.skip_images:
        print("[1/5] images SKIPPED (reuse existing)")
    else:
        print("[1/5] images ...")
        for i in frame_ids:
            for c in args.cams:
                img = cv2.imread(os.path.join(SRC, 'images', f'{i:03d}_{c}.jpg'), cv2.IMREAD_COLOR)
                assert img is not None, f"missing image {i:03d}_{c}.jpg"
                cv2.imwrite(os.path.join(OUT, 'images', f'cam_{c+1}', f'{i:06d}.png'), img)  # BGR round-trip

    # --- ego masks (STATIC per-cam hood, separated from the dynamic/keep mask; used by the
    #     render-time hood overlay only — nonzero = ego-hood. cam_1/cam_6 (front/rear) have none) ---
    print("[1a/5] ego_masks (static hood per cam) ...")
    for c in args.cams:
        egom = cv2.imread(os.path.join(SRC, 'ego_masks', f'{c}.png'), cv2.IMREAD_GRAYSCALE)
        if egom is not None:
            cv2.imwrite(os.path.join(OUT, 'ego_masks', f'cam_{c+1}.png'), egom)

    # --- masks (keep = not dynamic[mask_cat] & not ego) + meta frames ---
    print(f"[1b/5] masks (dynamic_masks/{args.mask_cat}) + meta frames ...")
    frames_meta = []
    for i in frame_ids:
        for c in args.cams:
            H, W = sizes[c]
            dyn = cv2.imread(os.path.join(SRC, 'dynamic_masks', args.mask_cat, f'{i:03d}_{c}.png'), cv2.IMREAD_GRAYSCALE)
            egom = cv2.imread(os.path.join(SRC, 'ego_masks', f'{c}.png'), cv2.IMREAD_GRAYSCALE)
            keep = np.ones((H, W), bool)
            if dyn is not None:  keep &= (dyn == 0)
            if egom is not None: keep &= (egom == 0)
            np.save(os.path.join(OUT, 'masks', f'cam_{c+1}', f'{i:06d}.npy'), keep)
            frames_meta.append({
                'rgb_path': f'./images/cam_{c+1}/{i:06d}.png',
                'camtoworld': c2w_norm(i, c).tolist(),
                'intrinsics': K4_of(c).tolist(),
                'width': W, 'height': H,
                'timestamp': (i - frame_ids[0]) * dt,
                'dynamics': {},       # filled below (per timestep)
                '_i': i, '_c': c,     # scratch, stripped before write
            })

    # --- dynamic instances: verts + per-frame RT ---
    print("[2/5] instances -> verts + dynamics ...")
    ii = json.load(open(os.path.join(SRC, 'instances', 'instances_info.json')))
    verts = {}
    rts = {}                                            # frame_i -> {dyn_id(str): RT 4x4 list}
    dyn_id = 0
    n_class_skip = 0
    for _key, inst in ii.items():
        if inst['class_name'] not in args.dyn_classes:   # vehicles only (per scope)
            n_class_skip += 1
            continue
        fa = inst['frame_annotations']
        fids = fa['frame_idx']
        o2w = [np.array(m).reshape(4, 4) for m in fa['obj_to_world']]
        l, w, h = inst['dimensions_lwh']
        # movement in normalized frame
        centers_N = np.array([(inv_pose @ np.append(O[:3, 3], 1.0))[:3] for O in o2w])
        movement = float(np.max(centers_N.max(0) - centers_N.min(0))) if len(centers_N) > 1 else 0.0
        if movement <= args.move_thresh:
            continue                                    # static -> baked into points3d cloud
        did = str(dyn_id); dyn_id += 1
        verts[did] = get_vertices(np.array([l, h, w])).tolist()
        That = T_hv2ol(h)
        for idx, fid in enumerate(fids):
            if fid not in frame_ids:
                continue
            RT = (inv_pose @ o2w[idx]) @ That            # HUGSIM-vert-local -> normalized world
            rts.setdefault(fid, {})[did] = RT.tolist()
    print(f"       dynamic instances kept: {dyn_id} (classes={args.dyn_classes}; "
          f"{n_class_skip} skipped by class, rest static/non-moving)")

    # attach dynamics to every frame entry of that timestep
    for fm in frames_meta:
        fm['dynamics'] = rts.get(fm['_i'], {})

    # --- lidar -> points3d / ground_points3d (normalized world) ---
    print("[3/5] lidar -> point clouds ...")
    per_frame = max(1, args.target_points // max(1, len(frame_ids)))
    pts_s, col_s, pts_g, col_g = [], [], [], []         # static(non-ground) / ground
    for i in frame_ids:
        b = np.fromfile(os.path.join(SRC, 'lidar', f'{i:03d}.bin'), np.float32).reshape(-1, 14)
        xyz_e = b[:, 3:6]                                # point xyz in ego (cols 3:5; 0:2 are ray origin)
        ground = b[:, 10] > 0.5
        dynamic = b[:, 9] > 0.5                          # flow_class==1 -> moving point
        pw = (ego[i] @ np.c_[xyz_e, np.ones(len(xyz_e))].T).T[:, :3]
        pN = (inv_pose @ np.c_[pw, np.ones(len(pw))].T).T[:, :3]
        # color by projecting into this frame's cameras
        rgb = np.full((len(pN), 3), 128, np.uint8)
        if not args.no_color:
            imgs = {c: cv2.imread(os.path.join(OUT, 'images', f'cam_{c+1}', f'{i:06d}.png')) for c in args.cams}
            filled = np.zeros(len(pN), bool)
            for c in args.cams:
                uv, z, _ = project(pN, c2w_norm(i, c), K3_of(c))
                H, W = sizes[c]
                u = uv[:, 0]; v = uv[:, 1]
                ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (~filled)
                ui = u[ok].astype(int); vi = v[ok].astype(int)
                rgb[ok] = imgs[c][vi, ui][:, ::-1]      # BGR->RGB
                filled[ok] = True
        # split + per-frame subsample
        for sel, P, C in [(ground & ~dynamic, pts_g, col_g), (~ground & ~dynamic, pts_s, col_s)]:
            p = pN[sel]; r = rgb[sel]
            if len(p) > per_frame:
                idx = np.random.choice(len(p), per_frame, replace=False)
                p, r = p[idx], r[idx]
            P.append(p); C.append(r)
    pts_s = np.concatenate(pts_s); col_s = np.concatenate(col_s)
    pts_g = np.concatenate(pts_g); col_g = np.concatenate(col_g)
    print(f"       points3d={len(pts_s)}  ground_points3d={len(pts_g)}")

    def write_ply(path, xyz, rgb):
        import open3d as o3d
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        pc.colors = o3d.utility.Vector3dVector((rgb.astype(np.float64) / 255.0))
        o3d.io.write_point_cloud(path, pc)
    write_ply(os.path.join(OUT, 'points3d.ply'), pts_s, col_s)
    write_ply(os.path.join(OUT, 'ground_points3d.ply'), pts_g, col_g)

    # --- ground plane + front_info + ground_param ---
    print("[4/5] ground param ...")
    # In the normalized frame the front cam at frame 0 sits at the origin (inv_pose @ c2w(0,front)=I),
    # so front_cam_height = perpendicular distance from the origin to the fitted ground plane.
    import open3d as o3d
    gpc = o3d.geometry.PointCloud(); gpc.points = o3d.utility.Vector3dVector(pts_g.astype(np.float64))
    plane, _ = gpc.segment_plane(distance_threshold=0.1, ransac_n=3, num_iterations=200) if len(pts_g) > 10 else (np.array([0, 1, 0, 0]), None)
    a, bb, cc, dd = plane
    # signed distance from front-cam frame-0 origin (N origin = front cam frame0 = 0,0,0)
    front_cam_height = float(abs(dd) / (np.linalg.norm([a, bb, cc]) + 1e-9))
    json.dump({'height': front_cam_height, 'rect_mat': None}, open(os.path.join(OUT, 'front_info.json'), 'w'), indent=2)

    # high-level commands: 20-frame-ahead lateral offset of front cam, in current front-cam frame (x=right)
    cmds = []
    for k, i in enumerate(frame_ids):
        j = min(k + 20, len(frame_ids) - 1)
        w2c0 = np.linalg.inv(c2w_norm(i, FRONT))
        fut = (w2c0[:3, :3] @ c2w_norm(frame_ids[j], FRONT)[:3, 3]) + w2c0[:3, 3]
        lat = fut[0]                                    # +x = right in OpenCV cam
        cmds.append(0 if lat > 2.5 else (1 if lat < -2.5 else 2))   # 0=right,1=left,2=forward
    # front_cam_poses for ALL num_frames (sim/recon expects full length); fall back to identity outside subset
    fcp = np.stack([c2w_norm(i, FRONT) if i in frame_ids else np.eye(4) for i in range(num_frames)])
    pickle.dump((fcp, front_cam_height, cmds), open(os.path.join(OUT, 'ground_param.pkl'), 'wb'))

    # --- meta_data.json ---
    print("[5/5] meta_data.json ...")
    for fm in frames_meta:
        fm.pop('_i', None); fm.pop('_c', None)
    meta = {'camera_model': 'OPENCV', 'frames': frames_meta, 'verts': verts, 'inv_pose': inv_pose.tolist()}
    json.dump(meta, open(os.path.join(OUT, 'meta_data.json'), 'w'), indent=2)

    print(f"DONE -> {OUT}\n  frames={len(frames_meta)} verts={len(verts)} "
          f"front_cam_height={front_cam_height:.3f}")

if __name__ == '__main__':
    main()
