import torch
from types import SimpleNamespace
from torch import nn
from scene.gaussian_model import GaussianModel

def make_model(N):
    g = GaussianModel(sh_degree = 3)
    g._xyz = nn.Parameter(torch.randn(N, 3, device = "cuda"))
    g._features_dc = nn.Parameter(torch.randn(N, 1, 3, device = "cuda"))
    g._features_rest = nn.Parameter(torch.randn(N, 15, 3, device = "cuda"))
    g._opacity = nn.Parameter(torch.randn(N, 1, device = "cuda"))
    g._scaling = nn.Parameter(torch.randn(N, 3, device = "cuda"))
    g._rotation = nn.Parameter(torch.randn(N, 4, device = "cuda"))
    g.spatial_lr_scale = 1.0
    args = SimpleNamespace(percent_dense = 0.01,
                           position_lr_init = 0.00016,
                           position_lr_final = 0.0000016,
                           position_lr_delay_mult = 0.01,
                           position_lr_max_steps = 30000,
                           feature_lr = 0.0025,
                           opacity_lr = 0.025,
                           scaling_lr = 0.005,
                           rotation_lr = 0.001)
    g.training_setup(args)
    g.max_radii2D = torch.zeros(N, device = "cuda")
    g.tmp_radii = torch.zeros(N, device = "cuda")
    return g

def adam_step(g):
    for grp in g.optimizer.param_groups:
        grp["params"][0].grad = torch.randn_like(grp["params"][0])
    g.optimizer.step()

def all_sizes(g):
    # Rows in every parameter group and in every group's Adam memory (exp_avg and exp_avg_sq)
    sizes = []
    for grp in g.optimizer.param_groups:
        p = grp["params"][0]
        st = g.optimizer.state[p]
        sizes += [p.shape[0], st["exp_avg"].shape[0], st["exp_avg_sq"].shape[0]]
    return sizes

def main():
    torch.manual_seed(0)
    g = make_model(6)
    adam_step(g)
    results = []

    # 1. Pruning (Alfonso's prune_points --> Neva's _prune_optimizer)
    g.prune_points(torch.tensor([True, False, False, True, False, False], device = "cuda"))
    results.append(("prune: all sizes 4 ", all(s ==4 for s in all_sizes(g)) and g.get_xyz.shape[0] == 4))

    # 2. Adding (Alfonso's densification_postfix --> Neva's cat_tensors_to_optimizer)
    g.densification_postfix(g._xyz[:3].detach(), g._features_dc[:3].detach(), g._features_rest[:3].detach(),
                            g._opacity[:3].detach(), g._scaling[:3].detach(), g._rotation[:3].detach(),
                            torch.zeros(3, device = "cuda"))
    xyz_state = g.optimizer.state[g._xyz]
    results.append(("add: all sizes 7 ", all( s == 7 for s in all_sizes(g)) and g.get_xyz.shape[0] == 7))
    results.append(("add: new rows have zero memory ", bool((xyz_state["exp_avg"][4:] == 0).all())))

    # 3. Opacity reset (Alfonso's reset_opacity --> Neva's replace_tensor_to_optimizer)
    g.reset_opacity()
    op_state = g.optimizer.state[g._opacity]
    results.append(("reset: opacity <= 0.01 ", g.get_opacity.max().item() <= 0.01 + 1e-6))
    results.append(("reset: opacity memory zero ", bool((op_state["exp_avg"] == 0).all())))

    # 4. Adam keeps working afterwards
    adam_step(g)
    results.append(("Adam steps after all three ", True))

    for name, ok in results:
        print(f"{name:32s} {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if all(ok for _, ok in results) else "SOME FAILED")

if __name__ == "__main__":
    main()