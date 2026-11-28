import torch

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