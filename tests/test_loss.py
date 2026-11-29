import torch
import torch.nn.functional as F
from optimization.loss import L1Loss, SSIM, l1_loss, ssim, photometric_loss

def straightforward_ssim(x, y):
    """
    Independent SSIM using one full 11 x 11 2D Gaussian window, like the reference does.
    """
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    coords = torch.arange(11, dtype = x.dtype) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()

    # 2D = outer product of 1D
    window = (g[:, None] * g[None, :]).expand(x.shape[0], 1, 11, 11)

    def blur(t):
        return F.conv2d(t.unsqueeze(0), window, padding = 5, groups = x.shape[0]).squeeze(0)

    mu_x, mu_y = blur(x), blur(y)
    s_xx = blur(x * x) - mu_x ** 2
    s_yy = blur(y * y) - mu_y ** 2
    s_xy = blur(x * y) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + C1) * (2 * s_xy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (s_xx + s_yy + C2))
    return m.mean()

def main():
    torch.manual_seed(0)
    results = []

    # Small images for the gradient checks (gradcheck nudges every pixel)
    x = torch.rand(3, 16, 16, dtype = torch.float64, requires_grad = True)
    y = (x.detach() + 0.1 * torch.randn(3, 16, 16, dtype = torch.float64)).clamp(0, 1)

    # 1. Gradient checks: hand-written backwards vs. numerical derivative
    results.append(("L1 gradcheck ", torch.autograd.gradcheck(L1Loss.apply, (x, y))))
    results.append(("SSIM gradcheck ", torch.autograd.gradcheck(SSIM.apply, (x, y))))
    results.append(("full loss gradcheck ", torch.autograd.gradcheck(lambda a: photometric_loss(a, y), (x,))))

    # 2. Values: independent formulas (larger image)
    a = torch.rand(3, 64, 64, dtype = torch.float64)
    b = (a + 0.1 * torch.randn_like(a)).clamp(0, 1)
    results.append(("L1 matches mean |a - b| ", torch.allclose(l1_loss(a, b), (a - b).abs().mean())))
    results.append(("SSIM matches 2D-window SSIM ", torch.allclose(ssim(a, b), straightforward_ssim(a, b))))
    results.append(("SSIM of identical images = 1 ", torch.allclose(ssim(a, a), torch.tensor(1.0, dtype = torch.float64))))

    for name, ok in results:
        print(f"{name:32s} {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if all(ok for _, ok in results) else "SOME FAILED")

if __name__ == "__main__":
    main()