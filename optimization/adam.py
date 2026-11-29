import torch
from torch import nn

# The class inherits from PyTorch's base optimizer class
class NevaAdam(torch.optim.Optimizer):
    # Adam optimizer implemented from scratch

    # params: what we are optimizing
    # betas: how much past direction to keep and how much past gradient size to keep
    # eps: a tiny number that prevents dividing by zero
    def __init__(self, params, lr = 1e-3, betas = (0.9, 0.999), eps = 1e-15):
        defaults = dict(lr = lr, betas = betas, eps = eps)
        super().__init__(params, defaults)

    # Tell PyTorch not to track this math for gradients
    @torch.no_grad()
    def step(self, closure = None):
        # Loop over the groups (position, base color, extra color, opacity, scale, rotation), each has their own learning rate, that's why we loop over the groups.
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            # Loop over the parameters
            for p in group["params"]:
                # Skipping parameters that got no gradient at the current step.
                if p.grad is None:
                    continue
                grad = p.grad

                # Adam's memory for this parameter. It starts as an empty dictionary.
                # It creates these when they are seen for the first time:
                # - step: how many updates have happened (needed for bias correction)
                # - exp_avg: m, the running average of the gradient (direction)
                # - exp_avg_sq: v, the running average of the squared gradient (size)
                # Both start at zero, with the same shape as the parameter.
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                # t counts from one because if t is zero, bias correction would divide by zero.
                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                # 1. Updating the running averages
                # The direction memory
                m.mul_(beta1).add_(grad, alpha = 1 - beta1)
                # The size memory
                v.mul_(beta2).addcmul_(grad, grad, value = 1 - beta2)

                # 2. Bias correction
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                # 3. Updating the parameter
                p.add_(-lr * m_hat / (v_hat.sqrt() +eps))

    # Shared helper
    def _swap_param(self, group, new_values, new_m = None, new_v = None):
        """
        Replacing a group's parameter tensor and moving Adam's memory to the new tensor.
        """
        old_param = group["params"][0]

        # Taking the memory off the old key
        state = self.state.pop(old_param, None)

        # New trainable tensor
        new_param = nn.Parameter(new_values.detach())
        group["params"][0] = new_param

        # Only if Adam has stepped already
        if state if not None:
            state["exp_avg"] = new_m
            state["exp_avg_sq"] = new_v

            # Putting the memory on the new key
            self.state[new_param] = state
        return new_param

    @torch.no_grad()
    def prune_rows(self, keep_mask):
        """
        Keeping only the Gaussians where keep_mask is True, in every group.
        """
        new_params = {}
        for group in self.param_groups:
            old_param = group["params"][0]
            state = self.state.get(old_param, None)
            new_m = state["exp_avg"][keep_mask] if state if not None else None
            new_v = state["exp_avg_sq"][keep_mask] if state if not None else None
            new_params[group["name"]] = self._swap_param(group, old_param[keep_mask], new_m, new_v)
        return new_params

    @torch.no_grad()
    def add_rows(self, new_rows):
        """
        Appending new Gaussians (from clone/split) to every group.
        Their memory starts at zero.
        new_rows is a dictionary {group_name: tensor of new rows}.
        """
        new_params = {}
        for group in self.param_groups:
            old_param = group["params"][0]
            extra = new_rows[group["name"]]
            state = self.state.get(old_param, None)
            new_m = torch.cat((state["exp_avg"], torch.zeros_like(extra)), dim = 0) if state else None
            new_v = torch.cat((state["exp_avg_sq"], torch.zeros_like(extra)), dim = 0) if state else None
            new_params[group["name"]] = self._swap_param(group, torch.cat((old_param, extra), dim = 0), new_m, new_v)
        return new_params

    @torch.no_grad()
    def replace_param(self, name, new_values):
        """
        Replacing one group's values (same size) and resetting that group's memory to zero.
        Used for the opacity reset.
        """
        new_params = {}
        for group in self.param_groups:
            if group["name"] == name:
                state = self.state.get(group["params"][0], None)
                new_m = torch.zeros_like(new_values) if state else None
                new_v = torch.zeros_like(new_values) if state else None
                new_params[name] = self._swap_param(group, new_values, new_m, new_v)
        return new_params