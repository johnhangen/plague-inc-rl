"""Roll out a trained model across many seeds and summarise."""

from __future__ import annotations

import argparse
import numpy as np
from collections import Counter
from sb3_contrib import MaskablePPO

from plague_env import PlagueIncEnv, TRAITS


def run_one(model, seed: int) -> dict:
    env = PlagueIncEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    actions_taken = Counter()
    while True:
        mask = env.legal_actions()
        a, _ = model.predict(obs, action_masks=mask, deterministic=True)
        a = int(a)
        actions_taken[env.action_meaning(a)] += 1
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            evolved = [TRAITS[i].name for i, e in enumerate(env.evolved) if e]
            return {
                "return": total,
                "days": info["days"],
                "dead": info["dead_fraction"],
                "infected": info["infected_fraction"],
                "cure": info["cure_progress"],
                "outcome": info["outcome"],
                "evolved": evolved,
                "n_mutations": len(env.mutation_log),
                "actions": actions_taken,
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    model = MaskablePPO.load(args.model, device="cpu")
    print(f"Loaded {args.model}\n")

    results = []
    for s in range(args.n):
        r = run_one(model, s)
        results.append(r)
        print(f"seed={s:3d}  outcome={r['outcome']:11s}  "
              f"days={r['days']:4d}  "
              f"dead={r['dead']*100:6.2f}%  inf={r['infected']*100:6.2f}%  "
              f"cure={r['cure']*100:5.2f}%  return={r['return']:7.2f}  "
              f"mut={r['n_mutations']}")

    outcomes = Counter(r["outcome"] for r in results)
    print("\n--- SUMMARY ---")
    print(f"episodes:        {len(results)}")
    print(f"outcomes:        {dict(outcomes)}")
    print(f"mean return:     {np.mean([r['return'] for r in results]):.2f}")
    print(f"mean dead %:     {np.mean([r['dead'] for r in results])*100:.2f}")
    print(f"mean episode:    {np.mean([r['days'] for r in results]):.1f} days")
    print(f"extinction rate: {outcomes['extinction']}/{len(results)}")
    print(f"cure rate:       {outcomes['cure']}/{len(results)}")

    # Most-frequently-evolved traits across episodes
    trait_counts = Counter()
    for r in results:
        for t in r["evolved"]:
            trait_counts[t] += 1
    print("\nTop evolved traits (across episodes):")
    for t, c in trait_counts.most_common(15):
        print(f"  {t:25s}  {c}/{len(results)}")

    # Most-taken actions (sum across episodes)
    total_actions = Counter()
    for r in results:
        total_actions.update(r["actions"])
    print("\nMost-taken actions (across episodes):")
    for a, c in total_actions.most_common(10):
        print(f"  {a:35s}  {c}")

    # Single parseable line for autoresearch
    mean_dead = float(np.mean([r['dead'] for r in results]) * 100)
    mean_inf  = float(np.mean([r['infected'] for r in results]) * 100)
    mean_ret  = float(np.mean([r['return'] for r in results]))
    mean_days = float(np.mean([r['days'] for r in results]))
    extinct   = outcomes['extinction']
    cures     = outcomes['cure']
    print(
        f"\nAUTORESEARCH: mean_dead={mean_dead:.2f} mean_inf={mean_inf:.2f} "
        f"mean_return={mean_ret:.2f} mean_days={mean_days:.1f} "
        f"extinction={extinct}/{len(results)} cure={cures}/{len(results)}"
    )


if __name__ == "__main__":
    main()
