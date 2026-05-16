# Plague Inc — RL Environment

A Gymnasium-compatible reinforcement learning environment inspired by
*Plague Inc.* The agent plays the **pathogen**: evolve traits, spread across
20 countries, and try to wipe out humanity before the cure ships.

Comes with a live Pygame visualizer and a MaskablePPO trainer.

![status](https://img.shields.io/badge/python-3.10%2B-blue)
![status](https://img.shields.io/badge/framework-Gymnasium-green)
![status](https://img.shields.io/badge/algo-MaskablePPO-orange)

---

## Quick start

```powershell
# 1. Install
python -m pip install -r requirements.txt

# 2. Watch a random agent
python visualize.py

# 3. Train a real one (~75 min, 8 cores)
python train.py --steps 5000000 --n-envs 8 --ent-coef 0.02 --run-name my_run

# 4. Monitor (separate terminal)
python -m tensorboard.main --logdir tb_logs

# 5. Watch the trained model
python visualize.py --model checkpoints\my_run\best_model.zip
```

---

## What's in the box

| File | Purpose |
|---|---|
| `plague_env.py` | The Gymnasium env (`PlagueInc-v0`). 20 countries, 37 traits, natural mutations, cure race. |
| `visualize.py` | Pygame world-map viewer. Plays env in real time, optionally driven by a trained model. |
| `train.py` | MaskablePPO trainer with vectorized envs, TensorBoard, checkpoints, eval callback. |
| `eval_model.py` | Roll out a saved model across N seeds and summarize outcomes / trait choices. |
| `random_agent.py` | Baseline smoke test — 5 random episodes. |
| `requirements.txt` | Deps: gymnasium, numpy, pygame-ce, stable-baselines3, sb3-contrib, torch, tensorboard. |

---

## Environment design

### State

- **20 countries**, each with population, wealth (0..1), urbanisation,
  four climate axes (cold/heat/arid/humid), and airport/seaport/border
  flags. Hand-wired land neighbours.
- **Pathogen**: which of 37 traits are evolved.
- **Globals**: day, DNA, cure progress, world awareness.

The observation is a flat float32 vector of size
`5 + 37 + 7*20 = 182`.

### Action space — `Discrete(75)`

| action | meaning |
|---|---|
| `0` | no-op (wait, accumulate DNA) |
| `1..37` | evolve trait *i−1* |
| `38..74` | devolve trait *i−38* |

Use `env.legal_actions()` to get a boolean mask (action masking is
strongly recommended — the trainer uses MaskablePPO for this).

### Traits (37 total)

- **Transmission (8):** air ×2, water ×2, rodent, livestock, insect, blood
- **Symptoms (17):** coughing → sneezing, rash → necrosis, vomiting →
  hemorrhagic → organ_failure → total_organ_failure, fever, pneumonia,
  immune_supp, insomnia → paranoia → seizures → coma, etc.
  *Symptoms can also mutate naturally (~1.5–6.5%/day, scales with
  infected fraction). Granted free, +2 DNA. Devolve to undo.*
- **Abilities (12):** cold_resist ×2, heat_resist ×2, drug_resist ×2,
  env_hard ×2, genetic_reshuffle ×2, genetic_hardening ×2

Trait prereqs are enforced (e.g. `necrosis` requires `rash`;
`total_organ_failure` requires `organ_failure` + `coma`).

### Dynamics (per step = 1 in-game day)

1. **Within-country spread**: logistic-ish growth modulated by climate
   match, wealth, urbanisation, and the pathogen's infectivity.
2. **Cross-border transmission**: stochastic seeding via air (airports),
   sea (seaports), and land (neighbour list). Gated on port openness.
3. **Deaths**: 2% × lethality × (1 + 0.5·severity) of the infected pool
   per day. Severe builds kill faster but spread less stealthily.
4. **Awareness**: each country tracks local awareness from visible
   prevalence; closes airports at >0.55, seaports >0.7, land borders >0.8.
5. **Cure**: progresses as `rich-country involvement × visibility ×
   (1 − cure_slowdown) × world_awareness`. The `drug_resist_*` and
   `genetic_*` traits slow it.
6. **DNA economy**: gained from new infections, deaths, random bubbles,
   country first-infections, and mutations.
7. **Natural mutations**: random symptom may auto-evolve.

### Reward

Per step:
```
reward = (new_dead / world_pop) * 100      # killing
       + (new_inf  / world_pop) *  20      # spreading
       + small penalty for illegal actions
```
Terminal:
```
+100 if all humans dead   (outcome=extinction)
−50  if cure reaches 1.0  (outcome=cure)
+50 * dead_fraction       (outcome=timeout, partial credit)
```

The infection-reward term was added after early runs got stuck in a
lethal-first local optimum (kill > spread → disease dies out before
going global). With it, PPO has a dense gradient toward "spread first,
flip lethal late" — the classic Plague Inc winning strategy.

### Episode termination

| condition | outcome |
|---|---|
| cure progress ≥ 1.0 | `cure` (loss) |
| total deaths ≥ world population | `extinction` (win) |
| day ≥ 1500 | `timeout` |

---

## Training

`train.py` uses **MaskablePPO** from `sb3-contrib`:

- 8 parallel envs via `SubprocVecEnv` (true CPU parallelism)
- MLP policy, 2×256 with Tanh
- γ = 0.997 (long horizon — episodes up to 1500 steps)
- Linear LR decay 3e-4 → 3e-5
- `MaskableEvalCallback` saves `best_model.zip` on improvement
- `CheckpointCallback` every 50k steps to `checkpoints/<run_name>/`

PPO on this env is **CPU-bound** (Python env step). A GPU adds nothing.
Set `--n-envs` to your physical core count (`Get-CimInstance Win32_Processor`
to check).

### Common commands

```powershell
# default 2M steps, 8 envs
python train.py

# longer run
python train.py --steps 10000000 --n-envs 8 --run-name overnight

# resume from a checkpoint
python train.py --resume checkpoints\overnight\final.zip --steps 5000000

# higher exploration (helps when stuck in local optima)
python train.py --ent-coef 0.02
```

Stop anytime with Ctrl+C — the trainer catches it and writes `final.zip`.

### Evaluation

```powershell
python eval_model.py checkpoints\my_run\best_model.zip --n 20
```

Prints per-seed outcomes, mean dead %, extinction/cure rates, and the
most-frequently-evolved traits across episodes.

---

## Visualizer

```powershell
python visualize.py [--model PATH] [--seed N]
```

| key | action |
|---|---|
| `SPACE` | play / pause |
| `S` | single-step (when paused) |
| `R` | reset (next seed) |
| `+` / `-` | speed up / slow down (days per second) |
| `A` | cycle agent mode: trained model → random → no-op |
| `Q` / `ESC` | quit |

The map shows one circle per country, sized by population, coloured by
infection state (green → yellow → red → black). Red ✕'s mark closed
airports / land borders. Hover any country for a tooltip with pop,
infected %, dead %, awareness, and port states. The right panel shows
DNA, cure progress, awareness, evolved traits, recent mutations, and
the current agent mode.

---

## Tuning notes / known issues

- **Bias toward lethal-first**: even with infection rewards, PPO sometimes
  converges on heavy lethality and dies out around day 200–400. Bump
  `--ent-coef` to 0.02 and train ≥5M steps to escape.
- **Easy-vs-hard seeds**: patient-zero in cold/wealthy/isolated countries
  (Iceland, Greenland, Canada) is much harder than in India/Brazil/Nigeria.
  Mean dead-% hides this — look at the eval histogram.
- **Bubble dynamic is passive**: there's no agent-controlled "tap to pop
  bubble" — DNA from infection events is automatic. The real game's
  click economy is abstracted away.
- **No vaccine/quarantine actions for the WHO side**: agent is the
  pathogen only. The cure is a deterministic process, not a learned
  adversary.

---

## License

MIT — do whatever, no warranty.
