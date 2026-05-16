"""Quick smoke test: run several random-policy episodes."""

import numpy as np
from plague_env import PlagueIncEnv


def run_episode(seed: int) -> dict:
    env = PlagueIncEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    total = 0.0
    while True:
        mask = env.legal_actions()
        a = int(rng.choice(np.flatnonzero(mask)))
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            return {"return": total, **info}


if __name__ == "__main__":
    for s in range(5):
        result = run_episode(s)
        print(f"seed={s}  return={result['return']:8.2f}  "
              f"outcome={result['outcome']:11s}  "
              f"days={result['days']:4d}  "
              f"dead={result['dead_fraction']*100:5.2f}%  "
              f"cure={result['cure_progress']*100:5.2f}%")
