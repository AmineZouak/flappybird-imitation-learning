import numpy as np

data = np.load("demos_flappy.npz")
actions = data["actions"]

n0 = (actions == 0).sum()
n1 = (actions == 1).sum()
print(f"Actions 0 (no jump): {n0}")
print(f"Actions 1 (jump):    {n1}")
print(f"Ratio 0/1: {n0 / max(1, n1):.2f}")
