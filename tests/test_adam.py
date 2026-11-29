import torch
from optimization.adam import NevaAdam

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Makes the random numbers the same every run, so results are reproducible
    torch.manual_seed(0)

    # Three parameter groups shaped like real 3DGS data, with 3DGS learning rates
    names = ["xyz", "opacity", "rotation"]
    shapes = [(1000, 3), (1000, 1), (1000, 4)]
    lrs = [0.00016, 0.025, 0.001]

    # One shared starting point, copied twice so both optimizers start identical
    start = [torch.randn(s, device = device) for s in shapes]
    ours = [t.clone().requires_grad_(True) for t in start]
    ref = [t.clone().requires_grad_(True) for t in start]

    opt_ours = NevaAdam([{"params": [p], "lr": lr, "name": n} for p, lr, n in zip(ours, lrs, names)], lr = 0.0, eps = 1e-15)
    opt_ref = torch.optim.Adam([{"params": [p], "lr": lr, "name": n} for p, lr, n in zip(ref, lrs, names)], lr = 0.0, eps = 1e-15)

    # Running 200 steps, giving both optimizer exactly the same gradients
    for step in range(200):
        for p_ours, p_ref in zip(ours, ref):
            g = torch.randn_like(p_ours)
            p_ours.grad = g.clone()
            p_ref.grad = g.clone()
        opt_ours.step()
        opt_ref.step()

    # Comparing the results group by group
    all_ok = True
    for name, s, a, b in zip(names, start, ours, ref):
        # How far the parameters moved
        moved = (a -s).abs().max().item()
        # How far ours is from PyTorch's
        diff = (a - b).abs().max().item()
        ok = torch.allclose(a, b, rtol = 1e-5, atol = 1e-6)
        all_ok = all_ok and ok
        print(f"{name:9s} moved {moved:.6f} max diff vs torch {diff:.2e} {'PASS' if ok else 'FAIL'}")
    
    print("ALL PASS" if all_ok else "SOME FAILED")
    
if __name__ == "__main__":
    main()