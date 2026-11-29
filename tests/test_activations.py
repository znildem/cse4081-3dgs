import torch
from optimization.activations import (ExpActivation, SigmoidActivation, NormalizeActivation, scaling_activation, opacity_activation, rotation_activation)

def main():
    torch.manual_seed(0)
    results = []

    # 1. Gradient checks: hand-written backward vs. numerical derivative (float64)
    x = torch.randn(20, 3, dtype = torch.float64, requires_grad = True)
    o = torch.randn(20, 1, dtype = torch.float64, requires_grad = True)
    q = torch.randn(20, 4, dtype = torch.float64, requires_grad = True)
    results.append(("exp gradcheck ", torch.autograd.gradcheck(ExpActivation.apply, (x,))))
    results.append(("sigmoid gradcheck ", torch.autograd.gradcheck(SigmoidActivation.apply, (o,))))
    results.append(("normalize gradcheck ", torch.autograd.gradcheck(NormalizeActivation.apply, (q,))))

    # 2. Forward checks: outputs match the standard definitions
    results.append(("exp matches torch.exp ", torch.allclose(scaling_activation(x), torch.exp(x))))
    results.append(("sigmoid matches torch.sigmoid ", torch.allclose(opacity_activation(o), torch.sigmoid(o))))
    results.append(("normalize matches F.normalize ", torch.allclose(rotation_activation(q), torch.nn.functional.normalize(q))))

    # 3. Property checks: outputs are always valid
    results.append(("scales are positive ", bool((scaling_activation(x) > 0).all())))
    results.append(("opacities in (0, 1) ", bool(((opacity_activation(o) < 1) & (opacity_activation(o) > 0)).all())))
    results.append(("rotations are unit length ", torch.allclose(rotation_activation(q).norm(dim = -1), torch.ones(20, dtype = torch.float64))))

    for name, ok in results:
        print(f"{name:32s} {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if all(ok for _, ok in results) else "SOME FAILED")

if __name__ == "__main__":
    main()