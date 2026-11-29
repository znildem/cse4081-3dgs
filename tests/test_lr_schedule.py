from optimization.lr_schedule import exponential_lr
from utils.general_utils import get_expon_lr_func

def compare(name, ours, ref, steps):
    # Largest relative difference over all steps
    worst = 0.0
    for s in steps:
        a, b = ours(s), ref(s)
        # Guards against dividing by zero
        rel = abs(a - b) / max(abs(b), 1e-30)
        worst = max(worst, rel)
    ok = worst < 1e-9
    print(f"{name:28s} worst relative diff {worst:.2e} {'PASS' if ok else 'FAIL'}")
    return ok

def main():
    # Beyond 30k to check it stays at lr_final
    steps = range(0, 40001)

    # 1. Exactly the 3DGS settinngs (no warm-up)
    ours = exponential_lr(0.00016, 0.0000016, 30000, delay_mult = 0.01)
    ref = get_expon_lr_func(0.00016, 0.0000016, lr_delay_mult = 0.01, max_steps = 30000)
    ok1 = compare("3DGS position schedule ", ours, ref, steps)

    # 2. With a warm-up delay, to test that branch too
    ours = exponential_lr(0.01, 0.001, 30000, delay_steps = 1000, delay_mult = 0.01)
    ref = get_expon_lr_func(0.01, 0.001, lr_delay_steps = 1000, lr_delay_mult = 0.01, max_steps = 30000)
    ok2 = compare("with warm-up delay ", ours, ref, steps)

    print("ALL PASS" if ok1 and ok2 else "SOME FAILED")

if __name__ == "__main__":
    main()