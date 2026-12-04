# cse4081-3dgs

## Parameter Optimization (Neva Ildem)

My part is the optimization: the part that makes the Gaussians learn the scene. Every training step, the Gaussians get rendered, compared to a real photo with a loss function, and then every Gaussian's parameters are updated to make the render look more like the photo. I wrote all of the math for this myself: the loss and its gradient, the activation gradients, the Adam optimizer, and the learning-rate schedule. I only used PyTorch for tensors and the GPU, and I only used its automatic gradients inside the tests to check my hand-derived gradients, never during training.

### My files

| File | What it does |
|---|---|
| `optimization/loss.py` | L1 loss + SSIM, combined as `0.8 * L1 + 0.2 * (1 - SSIM)`, with hand-derived gradients. SSIM uses a separable Gaussian blur (rows then columns), which is 22 multiplications per pixel instead of 121. |
| `optimization/activations.py` | Turns raw numbers into valid values: `exp` for scale, `sigmoid` for opacity, normalize for the rotation quaternion. Each one has a hand-written gradient. |
| `optimization/adam.py` | Adam optimizer from scratch, plus functions that keep Adam's memory lined up when Gaussians get removed, added, or have their opacity reset. |
| `optimization/lr_schedule.py` | The position learning rate decays exponentially over training (big steps early, small steps later). |
| `train_neva.py` | My training loop. It also evaluates on test photos, writes a CSV log, and saves snapshot images. |
| `tests/` | 5 tests for everything above. |

I also edited `scene/gaussian_model.py` (it uses my optimizer, schedule, and activations), `metrics.py` (it uses my SSIM), and added `#include <cstdint>` to the reference rasterizer so it compiles on AI Panther.

### First-time setup (AI Panther)

```bash
source /etc/profile.d/modules.sh 2>/dev/null || source /opt/modules/init/bash
module load cuda/12.6.2-gcc-13.3.0-fna2be5
python3 -m venv ~/envs/gs
source ~/envs/gs/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install plyfile tqdm opencv-python-headless joblib
export TORCH_CUDA_ARCH_LIST="8.9"
pip install --no-build-isolation ./submodules/diff-gaussian-rasterization
pip install --no-build-isolation ./submodules/simple-knn
```

The cluster's default CUDA (13.0) is too new, so the 12.6 module is needed.

**Data prep:** the statue frames go in `data/panther/input/`, then `python convert.py -s data/panther --colmap_executable tools/colmap_wrapper.sh`. AI Panther has no COLMAP, so the wrapper runs the official COLMAP container (`apptainer pull data/colmap.sif docker://colmap/colmap:latest`, needs `module load apptainer/1.4.1-gcc-13.3.0-nmn2ykt`) and translates two option names that COLMAP 4 renamed.

### Data

Ethan filmed our dataset. The data was taken through a phone video while walking around the panther statue in front of the SUB. We split the video into 287 frames, removed the blurry ones, and ran COLMAP on the remaining frames to obtain the camera positions and the initial point cloud (126,223 points).

The data is not on GitHub because it is too big. If you want to use it, here is the COLMAP-processed data, ready for training (zip, about 287 MB):

**[Panther dataset (Google Drive)](https://drive.google.com/file/d/1RKed0la9xxujbMMpmZdLM4xPOM0wvE8l/view?usp=drive_link)**

The zip only has the two folders that training needs:
- `panther/images/` – the undistorted frames
- `panther/sparse/` – the COLMAP camera poses and point cloud

To use it, download the zip and unzip it inside the repo's `data/` folder so you get `data/panther/images` and `data/panther/sparse`. The `data/` folder is already in `.gitignore`, so it won't get committed by accident. Then you can run the training command below with `-s data/panther`.

### How to run

On AI Panther (GPU session), every new terminal first needs:

```bash
source /etc/profile.d/modules.sh 2>/dev/null || source /opt/modules/init/bash
module load cuda/12.6.2-gcc-13.3.0-fna2be5
source ~/envs/gs/bin/activate
```

Train, render the test views, and compute metrics:

```bash
python train_neva.py -s data/panther -r 2 -m output/neva_panther_30k --eval
python render.py -m output/neva_panther_30k
python metrics.py -m output/neva_panther_30k
```

`--eval` holds out every 8th photo for testing, and `-r 2` trains at half resolution.

### Tests

```bash
python -m tests.test_adam            # matches PyTorch's Adam (max difference ~1e-7)
python -m tests.test_lr_schedule     # matches the reference schedule (~1e-15)
python -m tests.test_activations     # gradients correct, outputs always valid
python -m tests.test_optimizer_sync  # works with pruning / cloning / opacity reset
python -m tests.test_loss            # L1 and SSIM gradients correct, SSIM matches a 2D-window version
```

All of them print `ALL PASS`. The gradient tests use `gradcheck`, which compares my gradients to a numerical derivative.

### Results

Panther statue (287 frames from Ethan's video, COLMAP poses, half resolution, every 8th frame held out for testing), 30,000 iterations. The "reference" column is the original graphdeco-inria code with the same settings.

| | Reference | Mine |
|---|---|---|
| Test PSNR at 7k | 24.64 | 24.35 |
| Test PSNR at 30k | 26.00 | 26.01 |
| PSNR (`metrics.py`) | 25.99 | 26.00 |
| SSIM (`metrics.py`) | 0.876 | 0.876 |
| LPIPS (`metrics.py`, lower is better) | 0.136 | 0.137 |
| Training time | 18 min 58 s | 21 min 13 s |
| Final number of Gaussians | | 2.43 million |

My version gets the same quality as the reference. It's about 2 minutes slower because the reference uses fused CUDA code for the loss and optimizer, while mine is written in plain PyTorch. The training log, metrics, and snapshot images are in `results/neva/panther_30k/`, and the reference's metrics are in `results/reference/`.

### Future Work

There are a few things I would like to improve about my part if I had more time:

- **Make the optimizer faster.** My version took about 21 minutes. Part of the reason is that my Adam updates every Gaussian at every step, even Gaussians that are not visible in the current photo and have a zero gradient. An Adam that only updates the visible Gaussians would skip a lot of wasted work. Writing the Adam step as a single CUDA kernel would also help, because right now each line of the update is its own GPU operation.

- **Tune the settings for our scene.** I kept the reference values for the learning rates and for the 0.8/0.2 split between L1 and SSIM. These values were tuned for the scenes in the original paper, so testing different values on our statue scene might give better results.

- **Test on more scenes.** I only did a full 30k comparison on our panther statue. Running the same comparison on more of the standard Mip-NeRF 360 scenes would better show whether my implementation matches the reference in general, not just on one scene.

### References

- B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis, "3D Gaussian Splatting for Real-Time Radiance Field Rendering," ACM Transactions on Graphics, 2023. Code: https://github.com/graphdeco-inria/gaussian-splatting
- G. Chen, W. Wang, "A Survey on 3D Gaussian Splatting," ACM Computing Surveys, 2026. doi: 10.1145/3807511
- D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," ICLR, 2015.
- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," IEEE Transactions on Image Processing, 2004.
- AI use: I used Claude to explain concepts, to teach unfamiliar mathematical concepts, and review my code and errors. I wrote and tested the code myself on AI Panther.

