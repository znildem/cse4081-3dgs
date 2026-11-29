import torch

class ExpActivation(torch.autograd.Function):
    """
    scale = exp(raw), with a hand-written gradient.
    """

    @staticmethod
    def forward(ctx, x):
        y = torch.exp(x)
        # Keeping y for the backward pass
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        # d/dx exp(x) = exp(x) = y, so by the chain rule:
        return grad_out * y

def scaling_activation(x):
    return ExpActivation.apply(x)

class SigmoidActivation(torch.autograd.Function):
    """
    opacity = sigmoid(raw) = 1 / (1 + exp(-raw)), with a hand-written gradient.
    """

    @staticmethod
    def forward(ctx, x):
        y = 1.0 / (1.0 + torch.exp(-x))

        # Keeping y for the backward pass
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        # d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x)) = y * (1 - y)
        return grad_out * y* (1.0 - y)

def opacity_activation(x):
    return SigmoidActivation.apply(x)

class NormalizeActivation(torch.autograd.Function):
    """
    rotation = q / |q| (unit quaternion), with a hand-written gradient.
    """

    @staticmethod
    def forward(ctx, q):
        # Length of each quaternion (one per row), clamp avoids dividing by zero
        norm = torch.sqrt((q * q).sum(dim = -1, keepdim = True)).clamp_min(1e-12)
        n = q / norm
        # Keeping n and the length for the backward pass
        ctx.save_for_backward(n, norm)
        return n
    
    @staticmethod
    def backward(ctx, grad_out):
        n, norm = ctx.saved_tensors

        # Removing the part of the gradient along n (changing length has no effect), then dividing by the length: dL / dq = (g - n(n . g)) / |q|
        dot = (n * grad_out).sum(dim = -1, keepdim = True)
        return (grad_out - n * dot) / norm

def rotation_activation(q):
    return NormalizeActivation.apply(q)