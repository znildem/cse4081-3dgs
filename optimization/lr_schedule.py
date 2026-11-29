import math

# Called once at setup.
# Returns lr_at, which is called every training step with the step number.
def exponential_lr(lr_init, lr_final, max_steps, delay_steps = 0, delay_mult = 1.0):
    """
    Returns a function that gives the learning rate at a given step.
    Exponential (log-linear) decay from lr_init at step 0 to lr_final at max_steps, with an optional warm-up delay.
    """

    def lr_at(step):
        # A negative step or both rates zero means this parameter is not trained.
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            return 0.0

        # Optional warm-up: start at delay_mult * lr and ease up to the full lr
        if delay_steps > 0:
            progress = min(max(step / delay_steps, 0.0), 1.0)
            delay_rate = delay_mult + (1 - delay_mult) * math.sin(0.5 * math.pi * progress)
        else:
            delay_rate = 1.0

        # How far through training we are, from 0 to 1
        t = min(max(step / max_steps, 0.0), 1.0)

        # Log-linear interpolation between lr_init and lr_final
        lr = lr_init ** (1 - t) * lr_final ** t
        return delay_rate * lr
    
    return lr_at