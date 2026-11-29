"""
Training loop for 3D Gaussian Splatting.
The structure follows the reference train.py (graphdeco-inria), rewritten to use our own
optimizer (NevaAdam), learning-rate schedule, activations, and loss with hand-written gradients.
"""
import os 
import sys
import csv
import time
from random import randint
from argparse import ArgumentParser, Namespace

import torch
from torchvision.utils import save_image

from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.general_utils import safe_state
from utils.image_utils import psnr
from optimization.loss import photometric_loss, l1_loss

def prepare_output(args):
    """
    Creating the output folder and saving the settings (render.py and metrics.py read them back).
    """
    if not args.model_path:
        args.model_path = os.path.join("output", time.strftime("neva_%Y%m%d_%H%M%S"))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as f:
        f.write(str(Namespace(**vars(args))))
    print("Output folder: ", args.model_path)

def evaluate(scene, gaussians, pipe, background, iteration):
    """
    Average L1 and PSNR on the held-out test photos (never trained on).
    """
    cameras = scene.getTestCameras()
    if not cameras:
        return None
    l1_total, psnr_total = 0.0, 0.0
    with torch.no_grad():
        for cam in cameras:
            image = torch.clamp(render(cam, gaussians, pipe, background)["render"], 0.0, 1.0)
            gt = torch.clamp(cam.original_image.cuda(), 0.0, 1.0)
            l1_total += l1_loss(image, gt).item()
            psnr_total += psnr(image, gt).mean().item()
    n = len(cameras)
    print(f"\n[ITER {iteration}] test: L1 {l1_total / n:.5f} PSNR {psnr_total / n:.3f}")
    return psnr_total / n 

def save_snapshot(scene, gaussians, pipe, background, iteration, model_path):
    """
    Saving a render of one fixed test view, to show how to reconstruction improves.
    """
    cam = (scene.getTestCameras() or scene.getTrainCameras())[0]
    with torch.no_grad():
        image = torch.clamp(render(cam, gaussians, pipe, background)["render"], 0.0, 1.0)
    folder = os.path.join(model_path, "snapshots")
    os.makedirs(folder, exist_ok = True)
    save_image(image, os.path.join(folder, f"iter_{iteration:05d}.png"))

def training(dataset, opt, pipe, args):
    # Setup: the Gaussians (shared model file) and the scene (cameras + COLMAP starting points)
    gaussians = GaussianModel(dataset.sh_degree)
    # Loads the photos and COLMAP cameras, and creates the starting Gaussians from the COLMAP point cloud by calling create_from_pcd. training_setup then build Neva's Adam and schedule.
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype = torch.float32, device = "cuda")

    train_cameras = scene.getTrainCameras()
    camera_order = []
    start_time = time.time()

    # Log file for the loss curve: one row every 10 itereation, plus test PSNR when evaluated
    log_file = open(os.path.join(dataset.model_path, "training_log.csv"), "w", newline = "")
    log = csv.writer(log_file)
    log.writerow(["iteration", "loss", "num_gaussians", "xyz_lr", "test_psnr", "seconds"])

    for iteration in range(1, opt.iterations +1):
        # 1. Learning-rate schedule (positions) and color detail (+1 SH degree every 1000 steps)
        xyz_lr = gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # 2. Pick a random training photo; every photo is used once per pass before repeating
        if not camera_order:
            camera_order = list(range(len(train_cameras)))
        # Removes a random index from the list, so each photo appears once per pass. When the list is empty it's refilled.
        camera = train_cameras[camera_order.pop(randint(0, len(camera_order) - 1))]

        # 3. Forward: render (Ethan's part) and compare with the photo (Neva's loss)
        render_pkg = render(camera, gaussians, pipe, background)
        image = render_pkg["render"]
        gt_image = camera.original_image.cuda()
        # opt.lambda_dssim is the 0.2 SSIM weight from the reference's settings, passed to Neva's loss.
        loss = photometric_loss(image, gt_image, opt.lambda_dssim)

        # 4. Backward: Neva's loss gradient --> rasterizer backward --> Neva's activations' backward
        loss.backward()

        with torch.no_grad():
            # 5. Densification (Alfonso's functions) on the reference schedule
            if iteration < opt.densify_until_iter:
                visible = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]
                gaussians.max_radii2D[visible] = torch.max(gaussians.max_radii2D[visible], radii[visible])
                gaussians.add_densification_stats(render_pkg["viewspace_points"], visible)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
            
            # 6. Adam step, then clear the gradient for the next iteration
            gaussians.optimizer.step()
            # Clears the gradients.
            # PyTorch adds new gradient onto old ones, so without this, every step would include all the previous steps' gradients.
            # It's a method NevaAdam inherits from PyTorch's base class.
            gaussians.optimizer.zero_grad(set_to_none = True)

            # 7. Progress, evaluation, saving, snapshots, and logging
            test_psnr = ""
            if iteration in args.test_iterations:
                test_psnr = evaluate(scene, gaussians, pipe, background, iteration)
            if iteration in args.save_iterations:
                print(f"[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
            if iteration in args.snapshot_iterations:
                save_snapshot(scene, gaussians, pipe, background, iteration, dataset.model_path)
            if iteration % 10 == 0 or test_psnr != "":
                log.writerow([iteration, f"{loss.item():.6f}", gaussians.get_xyz.shape[0], f"{xyz_lr:.3e}", test_psnr, f"{time.time() - start_time:.1f}"])
                log_file.flush()
            if iteration % 100 == 0:
                print(f"iter {iteration:6d} loss {loss.item():.5f} gaussians {gaussians.get_xyz.shape[0]} time {time.time() - start_time:.1f}s")
    log_file.close()

if __name__ == "__main__":
    parser = ArgumentParser(description = "3DGS training script")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--test_iterations", nargs = "+", type = int, default = [7_000, 30_000])
    parser.add_argument("--save_iterations", nargs = "+", type = int, default = [7_000, 30_000])

    # At these iterations the script will save a rendered image, which gives us the "how the reconstruction improves" images
    parser.add_argument("--snapshot_iterations", nargs = "+", type = int, default = [1, 1_000, 7_000, 30_000])
    parser.add_argument("--quiet", action = "store_true")
    args = parser.parse_args(sys.argv[1:])

    # Always saving and evaluating at the very last iteration too
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)

    safe_state(args.quiet)
    prepare_output(args)
    training(lp.extract(args), op.extract(args), pp.extract(args), args)
    print("Training complete!")