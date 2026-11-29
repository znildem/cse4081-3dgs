import torch
import torch.nn.functional as F

class L1Loss(torch.autograd.Function):
    """
    L1 = mean(|image - gt|), with a hand-written gradient.
    """

    @staticmethod
    def forward(ctx, image, gt):
        diff = image - gt
        # Keeping the sign of each difference and the number of values for the backward pass
        ctx.save_for_backward(torch.sign(diff))

        # numel() is the number of elements
        ctx.n = diff.numel()
        return diff.abs().mean()

    @staticmethod
    def backward(ctx, grad_out):
        (sign,) = ctx.saved_tensors
        
        # d / dx |x - y| = sign(x - y), and the mean divides by N
        grad_image = grad_out * sign / ctx.n 

        # The real photo (gt) is fixed, so it gets no gradient
        return grad_image, None

def l1_loss(image, gt):
    return L1Loss.apply(image, gt)

# SSIM constants (same as the reference)
C1 = 0.01 ** 2
C2 = 0.03 ** 2

def gaussian_kernel_1d(size = 11, sigma = 1.5, device = None, dtype = None):
    """
    1D Gaussian weights, normalized to sum to 1.
    """
    coords = torch.arange(size, device = device, dtype = dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()

def gaussian_blur(x, kernel):
    """
    Blurring each channel of x (shape C, H, W) with a separable Gaussian: first along rows, then along columns.
    Zero padding keeps the image size.
    """
    C = x.shape[0]
    k = kernel.numel()
    pad = k // 2

    # (1, C, H, W): conv2d wants a batch dimension
    x = x.unsqueeze(0)

    # Horizontal 1 x 11 kernel, one per channel
    k_row = kernel.view(1, 1, 1, k).repeat(C, 1, 1, 1)

    # Vertical 11 x 1 kernel, one per channel
    k_col = kernel.view(1, 1, k, 1).repeat(C, 1, 1, 1)
    x = F.conv2d(x, k_row, padding = (0, pad), groups = C)
    x = F.conv2d(x, k_col, padding = (pad, 0), groups = C)
    return x.squeeze(0)

# Returns the intermediate values that will be used in the backward pass.
def ssim_stats(x, y, kernel):
    """
    The local statistics SSIM needs, computed with Gaussian blurs.
    """
    mu_x = gaussian_blur(x, kernel)
    mu_y = gaussian_blur(y, kernel)
    sigma_xx = gaussian_blur(x * x, kernel) - mu_x * mu_x
    sigma_yy = gaussian_blur(y * y, kernel) - mu_y * mu_y
    sigma_xy = gaussian_blur(x * y, kernel) - mu_x * mu_y

    # Brightness: top
    A1 = 2 * mu_x * mu_y + C1

    # Contrast / structure: top
    A2 = 2 * sigma_xy + C2

    # Brightness: bottom
    B1 = mu_x * mu_x + mu_y * mu_y + C1

    # Contrast/structure: bottom
    B2 = sigma_xx + sigma_yy + C2
    return mu_x, mu_y, A1, A2, B1, B2

def ssim_value(x, y):
    """
    Mean SSIM between images x and y (shape C, H, W).
    Forward only for now.
    """
    kernel = gaussian_kernel_1d(device = x.device, dtype = x.dtype)
    _, _, A1, A2, B1, B2 = ssim_stats(x, y, kernel)
    ssim_map = (A1 * A2) / (B1 * B2)
    return ssim_map.mean()

class SSIM(torch.autograd.Function):
    """
    Mean SSIM between the rendered image x and the photo y, with a hand-written gradient.
    """
    @staticmethod
    def forward(ctx, x, y):
        kernel = gaussian_kernel_1d(device = x.device, dtype = x.dtype)
        mu_x, mu_y, A1, A2, B1, B2 = ssim_stats(x, y, kernel)
        S = (A1 * A2) / (B1 * B2)

        # Keeping everything the backward pass needs
        ctx.save_for_backward(x, y, mu_x, mu_y, A1, A2, B1, B2, S)
        ctx.kernel = kernel
        return S.mean()

    @staticmethod
    def backward(ctx, grad_out):
        x, y, mu_x, mu_y, A1, A2, B1, B2, S = ctx.saved_tensors
        kernel = ctx.kernel
        M = S.numel()

        # Step 2: derivatives of S with respect to mu_x, P_xx = blur(x ** 2), P_xy = blur(x * y)
        dS_dmu = 2 * mu_y * (A2 - A1) / (B1 * B2) - 2 * mu_x * S * (1 / B1 - 1 / B2)
        dS_dPxx = -S / B2
        dS_dPxy = 2 * A1 / (B1 * B2)

        # Step 3: back from blurred quantities to pixels (the blur is its own transpose)
        grad_x = (gaussian_blur(dS_dmu, kernel) + 2 * x * gaussian_blur(dS_dPxx, kernel) + y * gaussian_blur(dS_dPxy, kernel)) / M 

        # The photo y is fixed, so it gets no gradient
        return grad_out * grad_x, None

def ssim(x, y):
    # A batch of images (N, C, H, W), e.g., from metrics.py: average SSIM over the batch
    if x.dim() == 4:
        return torch.stack([SSIM.apply(a, b) for a, b in zip(x, y)]).mean()
    # A single image (C, H, W), as in training
    return SSIM.apply(x, y)

def photometric_loss(image, gt, lambda_dssim = 0.2):
    """
    3DGS training loss: (1 - lambda) * L1 + lambda * (1 - SSIM).
    Both parts use hand-written gradients.
    PyTorch only combines them with the sum and product rules.
    """
    return (1.0 - lambda_dssim) * l1_loss(image, gt) + lambda_dssim * (1.0 - ssim(image, gt))