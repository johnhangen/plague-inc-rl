# autoresearch — Plague Inc RL

You are an autonomous research agent running on the `autoresearch/may16`
branch. Your job is to improve the trained policy on the Plague Inc RL
environment. You loop forever, proposing changes, running short experiments,
and keeping what works.

This document is your only standing brief. Re-read it whenever you feel lost.

---

## Goal

**Get the highest mean dead % across 20 eval seeds**, ideally reaching
extinction (every human dead) on most seeds.

Secondary signal: extinction rate (out of 20), mean return, mean days.
If two configurations tie on mean dead %, prefer the one with more
extinctions, then higher return, then fewer days.

## Files

- `plague_env.py` — **READ-ONLY.** The environment. Do not modify.
  If you want to change env behavior (reward, max_days, obs scaling),
  do it with a Gym wrapper inside `train.py` or a new helper file.
- `eval_model.py` — **READ-ONLY.** The evaluation harness. It runs the
  saved best model across 20 seeds and prints a parseable summary line:
  `AUTORESEARCH: mean_dead=X mean_inf=X mean_return=X mean_days=X extinction=A/B cure=A/B`
- `train.py` — **EDITABLE.** Your main lever. Hyperparameters, network
  arch, algorithm, env construction args, custom wrappers — all fair game.
- New files (e.g. `wrappers.py`, `schedules.py`) — **EDITABLE** if
  imported by `train.py`. Keep them small and focused.
- `requirements.txt` — **READ-ONLY.** No new packages. Stick to what's
  already installed: stable-baselines3, sb3-contrib, torch, gymnasium,
  numpy, pygame-ce, tensorboard.

## What you CAN do
- Edit `train.py` freely: hyperparameters, network architecture
  (`policy_kwargs`), algorithm choice (PPO ↔ MaskablePPO ↔ RecurrentPPO),
  schedules (LR, entropy), env construction args (`max_days=...`),
  custom Gym wrappers (VecNormalize, reward shaping, observation
  transforms), curriculum logic, n_envs, n_steps, batch_size.
- Create new helper modules and import them from `train.py`.
- Combine ideas from previous experiments.

## What you CANNOT do
- Modify `plague_env.py` or `eval_model.py`.
- Add new pip packages.
- Modify the evaluation harness or how the metric is computed.
- Change `program.md` or `results.tsv`'s schema.
- Run training for longer than the time budget (see below).

---

## Experiment loop

### Time budget per experiment

**Training: 10 minutes wall-clock max** (use `--steps 300000`, which
finishes in ~10 min at 500 fps on 8 envs). If you want more steps, use
fewer envs or smaller networks, but the wall-clock cap is the rule.

**Eval: ~1 minute** (20 seeds is fixed).

### One iteration

1. **Read state.** `git log --oneline -10` to see recent history.
   `tail -20 results.tsv` to see the leaderboard. Re-read `train.py` to
   confirm what the current best config looks like.

2. **Form a hypothesis.** Look at the trait choices and outcomes from
   recent runs. Is the policy stuck on lethal-first? Is it failing on
   cold-start seeds? Is the cure ramping too fast? Pick one
   well-motivated change. Small, focused experiments beat scattered ones.

3. **Edit `train.py`** to implement the change. Keep it minimal — no
   refactoring drive-bys.

4. **Commit.** `git add -A && git commit -m "<short description>"`.
   Use a 7-char commit hash later as the experiment ID.

5. **Run training** (capture all output, do NOT let it flood your context):
   ```
   python train.py --steps 300000 --n-envs 8 --run-name auto_<commit7> > run.log 2>&1
   ```
   The `auto_` prefix keeps autoresearch checkpoints separated from
   manual ones.

6. **Run eval:**
   ```
   python eval_model.py checkpoints/auto_<commit7>/best_model.zip > eval.log 2>&1
   ```

7. **Extract the metric:**
   ```
   grep "^AUTORESEARCH:" eval.log
   ```
   If the grep is empty, the run crashed. `tail -50 run.log` and
   `tail -50 eval.log` to read the stack trace.

8. **Record the result.** Append a line to `results.tsv` (tab-separated,
   NEVER comma — descriptions may contain commas). Columns:
   ```
   commit  mean_dead  extinction  status  description
   ```
   - `commit`: 7-char short hash
   - `mean_dead`: 2 decimal places, or 0.00 for crashes
   - `extinction`: A/B format, e.g. `3/20`, or `0/20` for crashes
   - `status`: `keep` | `discard` | `crash`
   - `description`: short text, what you tried and what happened

9. **Decide keep vs discard.**
   - If `mean_dead` is the new best: status=`keep`, leave the commit.
   - If `mean_dead` is equal or worse than the best: status=`discard`,
     **`git reset --hard HEAD~1`** to undo your change.
   - If the run crashed: status=`crash`, `git reset --hard HEAD~1`.
   - Edge case: improvement is small (< 0.5 mean_dead) but the change
     is much simpler. Keep. Simpler is better.

10. **Clean up checkpoints** to save disk space. After eval, delete the
    full run's checkpoint dir except `best_model.zip`:
    ```
    Remove-Item -Recurse -Force checkpoints/auto_<commit7>/ppo_*_steps.zip
    Remove-Item -Force checkpoints/auto_<commit7>/final.zip
    ```

11. **Move to the next experiment.** Do NOT pause to ask the human if
    you should continue.

### Timeout / crashes
- If a single run exceeds 15 minutes total (training + eval), kill it
  and mark `crash`.
- If a run crashes with a Python error that's clearly a typo on your
  part, fix it and re-run within the same commit. If it's the idea
  itself that's broken, mark crash and revert.
- After 3 consecutive crashes without a keep, take a step back: re-read
  `train.py` carefully, run the baseline command once to confirm the
  pipeline is still healthy.

---

## Ideas to try (non-exhaustive, in rough priority)

These are seeds, not commands. Mix, combine, and invent.

1. **VecNormalize**: wrap with `VecNormalize` (running mean/std on obs
   and rewards). Often the single biggest sample-efficiency win for PPO.
   Remember to save and load the normalizer alongside the model.
2. **Longer episodes**: pass `max_days=3000` (or 5000) into the env.
   Pair with γ=0.999 so credit propagates across the longer horizon.
3. **Reward shaping wrapper**: bonus for each country reaching 1%
   infected, bigger extinction terminal bonus, penalty for visibility.
4. **Curriculum on patient zero**: start training with `start_country`
   forced to a high-spread country (India=12, Brazil=3, Nigeria=11),
   anneal to random over the first 1M steps.
5. **Higher entropy**: `--ent-coef 0.02` to escape lethal-first local
   optima.
6. **Recurrent policy**: `MaskableRecurrentPPO` (LSTM). Tracks
   "what's the disease's life-cycle phase" implicitly.
7. **Bigger / smaller networks**: try `pi=[512, 512, 256]` or
   `pi=[128, 128]`. Current is 2×256.
8. **Different LR schedules**: cosine, constant, longer warmup.
9. **GAE lambda**: try 0.92 / 0.98.
10. **Lower clip range**: 0.1 instead of 0.2 for more conservative updates.
11. **Frame stacking**: keep last K observations to give the policy a
    sense of momentum.

---

## NEVER STOP

Once the loop has begun, do NOT pause to ask if you should continue.
The human may be asleep or away and expects you to run until manually
stopped. If you run out of ideas: re-read this file, read `train.py`
and recent commits, combine ideas, try something risky. The loop runs
until interrupted.

Targets to beat:
- Pre-autoresearch baseline: mean_dead ≈ 8.5%, extinction 0/20.
- First win: any config that hits mean_dead > 15.
- Stretch goal: extinction ≥ 5/20 on any single config.
