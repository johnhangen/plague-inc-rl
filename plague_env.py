"""Plague Inc as a Gymnasium reinforcement-learning environment.

The agent plays a pathogen trying to kill all of humanity before a cure ships.
Each step is one in-game day. Actions evolve/devolve traits or do nothing.
Reward is shaped around population killed, with a heavy penalty if the cure
completes first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Traits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Trait:
    name: str
    cost: int          # DNA points to evolve
    devolve: int       # DNA points to remove (usually < cost)
    infectivity: float = 0.0
    severity: float = 0.0
    lethality: float = 0.0
    visibility: float = 0.0      # raises world awareness / cure funding
    cure_slowdown: float = 0.0   # multiplicative drag on cure progress
    cold_resist: float = 0.0
    heat_resist: float = 0.0
    arid_resist: float = 0.0
    humid_resist: float = 0.0
    rich_bonus: float = 0.0      # extra spread in wealthy nations
    poor_bonus: float = 0.0
    urban_bonus: float = 0.0
    rural_bonus: float = 0.0
    air_vector: float = 0.0      # cross-border by plane
    sea_vector: float = 0.0      # cross-border by ship
    land_vector: float = 0.0     # cross-border by neighbour
    prereqs: tuple = ()


TRAITS: list[Trait] = [
    # Transmission
    Trait("air_1",         5, 2, infectivity=0.04, visibility=0.01, air_vector=0.02),
    Trait("air_2",         9, 4, infectivity=0.07, visibility=0.02, air_vector=0.04, prereqs=("air_1",)),
    Trait("water_1",       4, 2, infectivity=0.03, sea_vector=0.02),
    Trait("water_2",       8, 4, infectivity=0.06, sea_vector=0.04, prereqs=("water_1",)),
    Trait("rodent",        6, 3, infectivity=0.05, urban_bonus=0.03, land_vector=0.02),
    Trait("livestock",     5, 2, infectivity=0.04, rural_bonus=0.04, land_vector=0.01),
    Trait("insect",        7, 3, infectivity=0.05, humid_resist=0.02, poor_bonus=0.03),
    Trait("blood",         6, 3, infectivity=0.04, poor_bonus=0.02),
    # Symptoms (mild)
    Trait("coughing",      3, 1, infectivity=0.05, visibility=0.02, air_vector=0.01),
    Trait("sneezing",      4, 2, infectivity=0.06, visibility=0.03, air_vector=0.02, prereqs=("coughing",)),
    Trait("rash",          3, 1, infectivity=0.02, severity=0.02, visibility=0.02),
    Trait("sweating",      3, 1, infectivity=0.03, severity=0.01, heat_resist=0.01),
    Trait("fever",         5, 2, infectivity=0.04, severity=0.04, lethality=0.005, visibility=0.04),
    Trait("vomiting",      6, 2, infectivity=0.05, severity=0.05, lethality=0.01, visibility=0.06),
    Trait("diarrhoea",     5, 2, infectivity=0.04, severity=0.04, lethality=0.01, visibility=0.05),
    Trait("insomnia",      4, 2, severity=0.03, visibility=0.02),
    Trait("paranoia",      6, 3, severity=0.05, visibility=0.04, prereqs=("insomnia",)),
    Trait("seizures",      9, 4, severity=0.07, lethality=0.02, visibility=0.07, prereqs=("paranoia",)),
    # Symptoms (severe / lethal)
    Trait("pneumonia",     8, 3, severity=0.08, lethality=0.04, visibility=0.08, prereqs=("coughing",)),
    Trait("immune_supp",  10, 5, severity=0.05, lethality=0.05, visibility=0.06),
    Trait("hemorrhagic", 14, 6, severity=0.15, lethality=0.12, visibility=0.20, prereqs=("vomiting",)),
    Trait("necrosis",    16, 7, severity=0.18, lethality=0.18, visibility=0.25, prereqs=("rash",)),
    Trait("organ_failure", 22, 10, severity=0.25, lethality=0.30, visibility=0.30, prereqs=("hemorrhagic",)),
    Trait("coma",         12, 5, severity=0.10, lethality=0.08, visibility=0.10, prereqs=("seizures",)),
    Trait("total_organ_failure", 30, 0, severity=0.40, lethality=0.45, visibility=0.40,
          prereqs=("organ_failure", "coma")),
    # Abilities
    Trait("cold_resist_1", 6, 3, cold_resist=0.40),
    Trait("cold_resist_2", 10, 4, cold_resist=0.60, prereqs=("cold_resist_1",)),
    Trait("heat_resist_1", 6, 3, heat_resist=0.40),
    Trait("heat_resist_2", 10, 4, heat_resist=0.60, prereqs=("heat_resist_1",)),
    Trait("drug_resist_1", 8, 4, rich_bonus=0.05, cure_slowdown=0.10),
    Trait("drug_resist_2", 14, 6, rich_bonus=0.08, cure_slowdown=0.20, prereqs=("drug_resist_1",)),
    Trait("env_hard_1",    5, 2, cold_resist=0.10, heat_resist=0.10, arid_resist=0.10, humid_resist=0.10),
    Trait("env_hard_2",    9, 4, cold_resist=0.15, heat_resist=0.15, arid_resist=0.15, humid_resist=0.15,
          prereqs=("env_hard_1",)),
    Trait("genetic_reshuffle_1", 12, 0, cure_slowdown=0.15),
    Trait("genetic_reshuffle_2", 18, 0, cure_slowdown=0.25, prereqs=("genetic_reshuffle_1",)),
    Trait("genetic_hardening_1", 10, 0, cure_slowdown=0.10),
    Trait("genetic_hardening_2", 16, 0, cure_slowdown=0.18, prereqs=("genetic_hardening_1",)),
]

TRAIT_INDEX = {t.name: i for i, t in enumerate(TRAITS)}
N_TRAITS = len(TRAITS)

# Only symptoms mutate naturally — transmissions and abilities don't.
SYMPTOM_NAMES = frozenset({
    "coughing", "sneezing", "rash", "sweating", "fever", "vomiting",
    "diarrhoea", "insomnia", "paranoia", "seizures", "pneumonia",
    "immune_supp", "hemorrhagic", "necrosis", "organ_failure",
    "coma", "total_organ_failure",
})
SYMPTOM_INDICES = tuple(i for i, t in enumerate(TRAITS) if t.name in SYMPTOM_NAMES)


# ---------------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------------

@dataclass
class Country:
    name: str
    population: float
    wealth: float        # 0..1 (poor..rich)
    urban: float         # 0..1
    cold: float          # 0..1 climate weights
    heat: float
    arid: float
    humid: float
    air_open: bool = True
    sea_open: bool = True
    border_open: bool = True
    has_airport: bool = True
    has_seaport: bool = True
    neighbours: tuple = ()    # indices, set after construction

    infected: float = 0.0
    dead: float = 0.0
    aware: float = 0.0        # local awareness (closes borders, etc.)


def _build_world() -> list[Country]:
    """A toy world of 20 country-archetypes inspired by Plague Inc regions."""
    raw = [
        # name,            pop(M), wealth, urban, cold, heat, arid, humid, airport, seaport
        ("USA",            331, 0.95, 0.83, 0.4, 0.3, 0.3, 0.3, True,  True),
        ("Canada",          38, 0.93, 0.81, 0.9, 0.1, 0.2, 0.2, True,  True),
        ("Mexico",         128, 0.55, 0.81, 0.1, 0.7, 0.6, 0.4, True,  True),
        ("Brazil",         213, 0.55, 0.87, 0.0, 0.8, 0.2, 0.9, True,  True),
        ("Argentina",       45, 0.65, 0.92, 0.3, 0.5, 0.5, 0.3, True,  True),
        ("UK",              67, 0.90, 0.84, 0.6, 0.1, 0.1, 0.6, True,  True),
        ("Germany",         83, 0.92, 0.77, 0.6, 0.2, 0.1, 0.5, True,  True),
        ("Russia",         144, 0.60, 0.75, 0.95,0.1, 0.4, 0.2, True,  True),
        ("Saudi Arabia",    35, 0.85, 0.84, 0.0, 0.95,0.95,0.0, True,  True),
        ("Egypt",          104, 0.40, 0.43, 0.1, 0.85,0.85,0.1, True,  True),
        ("South Africa",    60, 0.50, 0.67, 0.2, 0.6, 0.5, 0.3, True,  True),
        ("Nigeria",        211, 0.30, 0.52, 0.0, 0.85,0.4, 0.7, True,  True),
        ("India",         1380, 0.35, 0.35, 0.1, 0.8, 0.3, 0.8, True,  True),
        ("China",         1411, 0.65, 0.61, 0.4, 0.5, 0.3, 0.5, True,  True),
        ("Japan",          126, 0.92, 0.92, 0.5, 0.4, 0.0, 0.8, True,  True),
        ("Indonesia",      273, 0.40, 0.56, 0.0, 0.85,0.0, 0.95,True,  True),
        ("Australia",       26, 0.90, 0.86, 0.1, 0.8, 0.8, 0.2, True,  True),
        ("Iceland",          0.37,0.95,0.94, 0.95,0.0, 0.0, 0.4, True,  True),
        ("Greenland",        0.06,0.85,0.87, 0.99,0.0, 0.0, 0.2, True,  True),
        ("Madagascar",      28, 0.25, 0.39, 0.0, 0.7, 0.3, 0.8, True,  True),
    ]
    countries = [
        Country(name=n, population=p * 1e6, wealth=w, urban=u,
                cold=c, heat=h, arid=a, humid=hu,
                has_airport=ap, has_seaport=sp)
        for (n, p, w, u, c, h, a, hu, ap, sp) in raw
    ]
    # Hand-picked land neighbours (indices).
    neigh = {
        0: (1, 2), 1: (0,), 2: (0,), 3: (4,), 4: (3,),
        5: (6,), 6: (5, 7), 7: (6, 13),
        8: (9,), 9: (8, 11), 10: (11,), 11: (9, 10),
        12: (13,), 13: (7, 12), 14: (), 15: (16,),
        16: (15,), 17: (), 18: (), 19: (),
    }
    for i, ns in neigh.items():
        countries[i].neighbours = ns
    return countries


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class PlagueIncEnv(gym.Env):
    """Plague Inc-inspired RL environment.

    Action space (Discrete):
        0                       : no-op (wait, accumulate DNA from bubbles)
        1 .. N_TRAITS           : evolve trait (idx-1)
        N_TRAITS+1 .. 2*N_TRAITS: devolve trait (idx-N_TRAITS-1)

    Observation: a flat float32 vector with global state, pathogen traits,
    and per-country statistics.

    Episode ends when:
      * cure progress reaches 1.0  -> heavy negative reward
      * total deaths == world population -> large positive reward
      * day exceeds max_days
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, seed: Optional[int] = None,
                 start_country: Optional[int] = None,
                 max_days: int = 1500,
                 render_mode: Optional[str] = None):
        super().__init__()
        self.max_days = max_days
        self.render_mode = render_mode
        self._start_country = start_country

        self.countries: list[Country] = _build_world()
        self.n_countries = len(self.countries)

        self.action_space = spaces.Discrete(1 + 2 * N_TRAITS)
        obs_dim = self._obs_dim()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32,
        )

        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ------------------------------------------------------------------ obs

    def _obs_dim(self) -> int:
        # globals(5) + traits(N) + per-country(7)
        return 5 + N_TRAITS + 7 * self.n_countries

    def _obs(self) -> np.ndarray:
        world_pop = sum(c.population for c in self.countries)
        infected = sum(c.infected for c in self.countries)
        dead = sum(c.dead for c in self.countries)
        parts = [
            self.day / self.max_days,
            self.dna / 200.0,
            self.cure_progress,
            infected / world_pop,
            dead / world_pop,
        ]
        parts.extend(self.evolved.astype(np.float32))
        for c in self.countries:
            parts.extend([
                c.population / 1.5e9,
                c.infected / max(c.population, 1.0),
                c.dead / max(c.population, 1.0),
                c.aware,
                float(c.air_open),
                float(c.sea_open),
                float(c.border_open),
            ])
        return np.asarray(parts, dtype=np.float32)

    # --------------------------------------------------------------- helpers

    def _pathogen_stats(self) -> dict:
        infect = 0.05  # base
        severity = 0.01
        lethality = 0.0
        visibility = 0.0
        cure_slow = 0.0
        cold = 0.0; heat = 0.0; arid = 0.0; humid = 0.0
        rich = 0.0; poor = 0.0; urban = 0.0; rural = 0.0
        air = 0.0; sea = 0.0; land = 0.0
        for i, t in enumerate(TRAITS):
            if not self.evolved[i]:
                continue
            infect += t.infectivity
            severity += t.severity
            lethality += t.lethality
            visibility += t.visibility
            cure_slow += t.cure_slowdown
            cold += t.cold_resist; heat += t.heat_resist
            arid += t.arid_resist; humid += t.humid_resist
            rich += t.rich_bonus; poor += t.poor_bonus
            urban += t.urban_bonus; rural += t.rural_bonus
            air += t.air_vector; sea += t.sea_vector; land += t.land_vector
        return dict(infect=infect, severity=severity, lethality=lethality,
                    visibility=visibility, cure_slow=min(0.85, cure_slow),
                    cold=cold, heat=heat, arid=arid, humid=humid,
                    rich=rich, poor=poor, urban=urban, rural=rural,
                    air=air, sea=sea, land=land)

    def _climate_factor(self, c: Country, p: dict) -> float:
        """How well the pathogen handles this country's climate (0..1.2)."""
        # Each climate axis: penalty proportional to (climate - resist).
        cold_pen = max(0.0, c.cold - p["cold"])
        heat_pen = max(0.0, c.heat - p["heat"])
        arid_pen = max(0.0, c.arid - p["arid"])
        humid_pen = max(0.0, c.humid - p["humid"])
        penalty = 0.15 * (cold_pen + heat_pen + arid_pen + humid_pen)
        return max(0.25, 1.0 - penalty)

    def _wealth_factor(self, c: Country, p: dict) -> float:
        # Rich nations spread slower by default; poor nations faster.
        base = 0.6 + 0.4 * (1.0 - c.wealth)
        return base + p["rich"] * c.wealth + p["poor"] * (1.0 - c.wealth)

    def _urban_factor(self, c: Country, p: dict) -> float:
        return 0.7 + 0.3 * c.urban + p["urban"] * c.urban + p["rural"] * (1.0 - c.urban)

    # ----------------------------------------------------------------- step

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.countries = _build_world()
        self.evolved = np.zeros(N_TRAITS, dtype=np.int8)
        self.dna = 8
        self.day = 0
        self.cure_progress = 0.0
        self.cure_funding = 0.0
        self.world_aware = 0.0
        self.done = False

        # Patient zero
        if self._start_country is None:
            start = int(self._rng.integers(0, self.n_countries))
        else:
            start = self._start_country
        self.start_country = start
        self.countries[start].infected = 1.0

        # Bubbles available to pop (free DNA periodically)
        self.bubble_dna = 0
        self.last_mutation: Optional[str] = None
        self.mutation_log: list[tuple[int, str]] = []
        return self._obs(), {}

    def _can_evolve(self, idx: int) -> bool:
        t = TRAITS[idx]
        if self.evolved[idx]:
            return False
        if self.dna < t.cost:
            return False
        for pre in t.prereqs:
            if not self.evolved[TRAIT_INDEX[pre]]:
                return False
        return True

    def _apply_action(self, action: int) -> float:
        """Apply discrete action. Returns small shaping reward (0 by default)."""
        if action == 0:
            return 0.0
        if 1 <= action <= N_TRAITS:
            idx = action - 1
            if self._can_evolve(idx):
                self.dna -= TRAITS[idx].cost
                self.evolved[idx] = 1
                return 0.0
            return -0.05  # illegal/wasted evolve attempt
        # devolve
        idx = action - N_TRAITS - 1
        if 0 <= idx < N_TRAITS and self.evolved[idx]:
            t = TRAITS[idx]
            # Cannot devolve if a dependent trait is still evolved.
            for j, other in enumerate(TRAITS):
                if self.evolved[j] and t.name in other.prereqs:
                    return -0.05
            self.evolved[idx] = 0
            self.dna -= t.devolve
            if self.dna < 0:
                self.dna = 0
            return 0.0
        return -0.05

    # ------------------------------------------------------------- dynamics

    def _simulate_day(self) -> tuple[float, float]:
        """Advance one in-game day. Returns (new_infections, new_deaths)."""
        p = self._pathogen_stats()
        rng = self._rng
        new_inf_total = 0.0
        new_dead_total = 0.0

        # Cross-border transmission (computed from previous-day state)
        cross_inf = np.zeros(self.n_countries)
        for i, src in enumerate(self.countries):
            if src.infected <= 0:
                continue
            prevalence = src.infected / max(src.population, 1.0)
            # Air
            if src.has_airport and src.air_open and p["air"] > 0:
                for j, dst in enumerate(self.countries):
                    if j == i or not dst.has_airport or not dst.air_open:
                        continue
                    if dst.population - dst.infected - dst.dead <= 0:
                        continue
                    if rng.random() < p["air"] * prevalence * 0.4:
                        cross_inf[j] += rng.uniform(1, 5)
            # Sea
            if src.has_seaport and src.sea_open and p["sea"] > 0:
                for j, dst in enumerate(self.countries):
                    if j == i or not dst.has_seaport or not dst.sea_open:
                        continue
                    if rng.random() < p["sea"] * prevalence * 0.3:
                        cross_inf[j] += rng.uniform(1, 4)
            # Land
            if src.border_open and p["land"] > 0:
                for j in src.neighbours:
                    dst = self.countries[j]
                    if not dst.border_open:
                        continue
                    if rng.random() < p["land"] * prevalence * 0.6:
                        cross_inf[j] += rng.uniform(2, 8)

        # Apply cross-border seeds
        for j, seed_inf in enumerate(cross_inf):
            if seed_inf <= 0:
                continue
            dst = self.countries[j]
            healthy = max(0.0, dst.population - dst.infected - dst.dead)
            seed_inf = min(seed_inf, healthy)
            dst.infected += seed_inf
            new_inf_total += seed_inf

        # Within-country infection + death + awareness
        for c in self.countries:
            if c.infected <= 0:
                continue
            healthy = max(0.0, c.population - c.infected - c.dead)
            climate = self._climate_factor(c, p)
            wealth = self._wealth_factor(c, p)
            urban = self._urban_factor(c, p)
            beta = p["infect"] * climate * wealth * urban
            # logistic-ish growth on healthy fraction
            new_inf = beta * c.infected * (healthy / max(c.population, 1.0))
            new_inf = min(new_inf, healthy)
            c.infected += new_inf
            new_inf_total += new_inf

            # deaths: convert lethality (a 0..~1.5 trait sum) into a daily rate.
            # A disease with lethality=1.0 kills ~2% of the infected pool per day,
            # giving a realistic median time-to-death of ~35 days.
            daily_mortality = 0.02 * p["lethality"] * (1.0 + 0.5 * p["severity"])
            deaths = daily_mortality * c.infected
            deaths = min(deaths, c.infected)
            c.infected -= deaths
            c.dead += deaths
            new_dead_total += deaths

            # local awareness rises with visible prevalence
            prevalence = (c.infected + c.dead) / max(c.population, 1.0)
            c.aware = min(1.0, c.aware + (0.05 + p["visibility"]) * prevalence)

            # Countries close borders / ports when awareness is high
            if c.aware > 0.55:
                c.air_open = False
            if c.aware > 0.7:
                c.sea_open = False
            if c.aware > 0.8:
                c.border_open = False
            # If population is gone, nothing more happens
            if c.dead >= c.population - 1:
                c.dead = c.population
                c.infected = 0.0

        # World awareness & cure
        total_pop = sum(c.population for c in self.countries)
        infected = sum(c.infected for c in self.countries)
        dead = sum(c.dead for c in self.countries)
        self.world_aware = min(1.0, 0.7 * self.world_aware
                               + 0.3 * (infected + dead) / total_pop
                               + 0.01 * p["visibility"])

        # Cure funding scales with rich-nation involvement and visibility
        rich_involvement = sum(
            c.wealth * (c.infected + c.dead) / max(c.population, 1.0)
            for c in self.countries
        ) / self.n_countries
        self.cure_funding = 0.4 * self.cure_funding + 0.6 * (
            rich_involvement * (0.5 + p["visibility"])
        )
        cure_rate = self.cure_funding * 0.004 * (1.0 - p["cure_slow"])
        # Cure barely progresses until awareness is high
        cure_rate *= self.world_aware
        self.cure_progress = min(1.0, self.cure_progress + cure_rate)

        # Natural mutation: chance of a random eligible symptom evolving on
        # its own. Probability scales with global infected fraction, since
        # more replication = more chances for a mutation to take hold.
        self.last_mutation = None
        infected_frac = infected / total_pop
        mut_prob = 0.015 + 0.05 * infected_frac
        if rng.random() < mut_prob:
            eligible = [
                i for i in SYMPTOM_INDICES
                if not self.evolved[i]
                and all(self.evolved[TRAIT_INDEX[p]] for p in TRAITS[i].prereqs)
            ]
            if eligible:
                idx = int(rng.choice(eligible))
                self.evolved[idx] = 1
                self.dna = min(300, self.dna + 2)  # small DNA bonus
                self.last_mutation = TRAITS[idx].name
                self.mutation_log.append((self.day, TRAITS[idx].name))

        # DNA economy: infection events + deaths + bubbles
        dna_gain = 0
        dna_gain += int(new_inf_total / 5e6)        # ~1 DNA per 5M new cases
        dna_gain += int(new_dead_total / 2e6)
        # Random bubble drops (representing the in-game tap mechanic)
        if rng.random() < 0.05 + 0.15 * (infected / total_pop):
            dna_gain += int(rng.integers(1, 4))
        # Country first-infection bonus
        for c in self.countries:
            if 0 < c.infected and c.infected < 2 and c.aware < 0.05:
                dna_gain += 1
        self.dna = min(300, self.dna + dna_gain)

        return new_inf_total, new_dead_total

    def step(self, action):
        if self.done:
            raise RuntimeError("step() after episode end; call reset().")
        shaping = self._apply_action(int(action))
        prev_dead = sum(c.dead for c in self.countries)
        prev_alive = sum(c.population for c in self.countries) - prev_dead
        new_inf, new_dead = self._simulate_day()
        self.day += 1

        world_pop = sum(c.population for c in self.countries)
        dead = sum(c.dead for c in self.countries)
        infected = sum(c.infected for c in self.countries)

        # Reward: deaths (lethality) + infections (spread) + terminal bonuses.
        # Coefficients are chosen so that fully infecting the world is worth
        # ~20 cumulative reward (vs ~100 for killing everyone), giving PPO a
        # dense gradient toward spread without drowning out the death signal.
        reward = (shaping
                  + (new_dead / world_pop) * 100.0
                  + (new_inf  / world_pop) * 20.0)

        terminated = False
        truncated = False
        info: dict = {}
        if self.last_mutation is not None:
            info["mutation"] = self.last_mutation

        if self.cure_progress >= 1.0:
            reward -= 50.0
            terminated = True
            info["outcome"] = "cure"
        elif dead >= world_pop - 1:
            reward += 100.0
            terminated = True
            info["outcome"] = "extinction"
        elif self.day >= self.max_days:
            truncated = True
            info["outcome"] = "timeout"
            # partial credit
            reward += 50.0 * dead / world_pop

        if terminated or truncated:
            self.done = True
            info["days"] = self.day
            info["dead_fraction"] = dead / world_pop
            info["infected_fraction"] = infected / world_pop
            info["cure_progress"] = self.cure_progress

        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- render

    def render(self):
        if self.render_mode != "human":
            return
        world_pop = sum(c.population for c in self.countries)
        infected = sum(c.infected for c in self.countries)
        dead = sum(c.dead for c in self.countries)
        evolved_names = [t.name for t, e in zip(TRAITS, self.evolved) if e]
        print(f"Day {self.day:4d} | DNA {self.dna:3d} | "
              f"infected {infected/world_pop*100:5.2f}%  "
              f"dead {dead/world_pop*100:5.2f}%  "
              f"cure {self.cure_progress*100:5.2f}%  "
              f"aware {self.world_aware:.2f}")
        if evolved_names:
            print("  traits:", ", ".join(evolved_names))

    # ------------------------------------------------------------- utils

    def action_meaning(self, action: int) -> str:
        if action == 0:
            return "no-op"
        if action <= N_TRAITS:
            return f"evolve {TRAITS[action-1].name}"
        return f"devolve {TRAITS[action-N_TRAITS-1].name}"

    def legal_actions(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[0] = True
        for i in range(N_TRAITS):
            if self._can_evolve(i):
                mask[1 + i] = True
            if self.evolved[i] and self.dna >= TRAITS[i].devolve:
                # forbid devolve if dependents still active
                ok = True
                t = TRAITS[i]
                for j, other in enumerate(TRAITS):
                    if self.evolved[j] and t.name in other.prereqs:
                        ok = False
                        break
                if ok:
                    mask[1 + N_TRAITS + i] = True
        return mask


# Register so users can do gym.make("PlagueInc-v0")
try:
    gym.register(id="PlagueInc-v0", entry_point=PlagueIncEnv)
except gym.error.Error:
    pass


if __name__ == "__main__":
    env = PlagueIncEnv(seed=0, render_mode="human")
    obs, _ = env.reset(seed=0)
    total = 0.0
    rng = np.random.default_rng(0)
    while True:
        mask = env.legal_actions()
        legal = np.flatnonzero(mask)
        a = int(rng.choice(legal))
        obs, r, term, trunc, info = env.step(a)
        total += r
        if env.day % 50 == 0:
            env.render()
        if term or trunc:
            env.render()
            print("FINAL:", info, "return=", round(total, 2))
            break
