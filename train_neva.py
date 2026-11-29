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

    for iteration in range(1, opt.iterations +1):
        # 1. Learning-rate schedule (positions) and color detail (+1 SH degree every 1000 steps)
        gaussians.update_learning_rate(iteration)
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

        # 5. Adam step, then clear the gradients for the next iteration
        with torch.no_grad():
            gaussians.optimizer.step()
            # Clears the gradients.
            # PyTorch adds new gradient onto old ones, so without this, every step would include all the previous steps' gradients.
            # It's a method NevaAdam inherits from PyTorch's base class.
            gaussians.optimizer.zero_grad(set_to_none = True)

        if iteration % 100 == 0:
            print(f"iter {iteration:6d} loss {loss.item():.5f} gaussians {gaussians.get_xyz.shape[0]} time {time.time() - start_time:.1f}s")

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