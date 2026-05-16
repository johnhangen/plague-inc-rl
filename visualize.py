"""Pygame visualizer for the Plague Inc RL environment.

Controls
--------
  SPACE        play / pause
  S            single-step (when paused)
  R            reset episode
  + / -        speed up / slow down (days per second)
  A            toggle agent (random legal-action  <->  no-op only)
  ESC / Q      quit

The map is stylised: one circle per country, positioned roughly geographically,
sized by population, coloured by infection state (green = healthy,
yellow = mildly infected, red = ravaged, black = dead). Thin lines show land
neighbours; dashed lines fade in for active air/sea routes.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pygame

from plague_env import PlagueIncEnv, TRAITS, N_TRAITS


# Rough geographic layout in [0,1] x [0,1] (will be scaled into the map area).
COUNTRY_XY = [
    (0.18, 0.32),  # USA
    (0.20, 0.18),  # Canada
    (0.18, 0.48),  # Mexico
    (0.30, 0.68),  # Brazil
    (0.27, 0.88),  # Argentina
    (0.42, 0.26),  # UK
    (0.46, 0.28),  # Germany
    (0.62, 0.18),  # Russia
    (0.56, 0.46),  # Saudi Arabia
    (0.51, 0.46),  # Egypt
    (0.52, 0.86),  # South Africa
    (0.46, 0.62),  # Nigeria
    (0.68, 0.46),  # India
    (0.78, 0.36),  # China
    (0.90, 0.36),  # Japan
    (0.82, 0.62),  # Indonesia
    (0.90, 0.82),  # Australia
    (0.38, 0.12),  # Iceland
    (0.30, 0.08),  # Greenland
    (0.62, 0.78),  # Madagascar
]


# ---------------------------------------------------------------------------

WINDOW = (1280, 800)
MAP_RECT = pygame.Rect(20, 20, 900, 760)
PANEL_RECT = pygame.Rect(940, 20, 320, 760)

BG = (16, 20, 28)
PANEL_BG = (26, 32, 42)
MAP_BG = (22, 28, 38)
TEXT = (220, 226, 232)
DIM = (140, 150, 160)
LINK = (60, 72, 90)
HEALTHY = (70, 200, 110)
INFECTED = (240, 200, 60)
SEVERE = (230, 90, 60)
DEAD = (40, 40, 50)
CURE = (90, 170, 240)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def country_color(c) -> tuple:
    pop = max(c.population, 1.0)
    inf = c.infected / pop
    dead = c.dead / pop
    if dead > 0.95:
        return DEAD
    if inf + dead < 1e-5:
        return HEALTHY
    # blend: healthy -> infected -> severe -> dead
    sick = inf + dead
    if sick < 0.5:
        col = lerp(HEALTHY, INFECTED, sick / 0.5)
    elif sick < 0.85:
        col = lerp(INFECTED, SEVERE, (sick - 0.5) / 0.35)
    else:
        col = lerp(SEVERE, DEAD, (sick - 0.85) / 0.15)
    # darken proportional to dead share
    fade = 1.0 - 0.7 * dead
    return tuple(int(x * fade) for x in col)


def country_radius(pop: float) -> int:
    # log scaled, 5..28 px
    return int(5 + 4.5 * math.log10(max(pop / 1e6, 0.1) + 1))


def map_pos(xy: tuple, rect: pygame.Rect) -> tuple[int, int]:
    return (rect.x + int(xy[0] * rect.w), rect.y + int(xy[1] * rect.h))


# ---------------------------------------------------------------------------

def draw_country_links(surface, env):
    drawn = set()
    for i, c in enumerate(env.countries):
        for j in c.neighbours:
            key = tuple(sorted((i, j)))
            if key in drawn:
                continue
            drawn.add(key)
            p1 = map_pos(COUNTRY_XY[i], MAP_RECT)
            p2 = map_pos(COUNTRY_XY[j], MAP_RECT)
            pygame.draw.line(surface, LINK, p1, p2, 1)


def draw_countries(surface, env, font):
    hover = None
    mouse = pygame.mouse.get_pos()
    for i, c in enumerate(env.countries):
        pos = map_pos(COUNTRY_XY[i], MAP_RECT)
        r = country_radius(c.population)
        col = country_color(c)
        # halo for infected
        prevalence = (c.infected + c.dead) / max(c.population, 1.0)
        if prevalence > 0.01:
            pygame.draw.circle(surface, (*col, 80), pos,
                               r + int(6 * min(prevalence, 1.0)), 1)
        pygame.draw.circle(surface, col, pos, r)
        pygame.draw.circle(surface, (10, 12, 18), pos, r, 1)
        # port-closure indicators
        if not c.air_open:
            pygame.draw.line(surface, (200, 60, 60),
                             (pos[0] - r, pos[1] - r),
                             (pos[0] + r, pos[1] + r), 1)
        if not c.border_open:
            pygame.draw.line(surface, (200, 60, 60),
                             (pos[0] - r, pos[1] + r),
                             (pos[0] + r, pos[1] - r), 1)
        # hover
        if (mouse[0] - pos[0]) ** 2 + (mouse[1] - pos[1]) ** 2 <= (r + 4) ** 2:
            hover = i
    return hover


def draw_country_tooltip(surface, env, idx, font):
    c = env.countries[idx]
    pos = map_pos(COUNTRY_XY[idx], MAP_RECT)
    pop = c.population
    lines = [
        f"{c.name}",
        f"pop  {pop/1e6:7.1f} M",
        f"inf  {c.infected/pop*100:6.2f}%",
        f"dead {c.dead/pop*100:6.2f}%",
        f"aware {c.aware:.2f}",
        f"air {'open' if c.air_open else 'CLOSED'}  "
        f"sea {'open' if c.sea_open else 'CLOSED'}  "
        f"land {'open' if c.border_open else 'CLOSED'}",
    ]
    w = max(font.size(l)[0] for l in lines) + 14
    h = len(lines) * (font.get_height() + 2) + 8
    box = pygame.Rect(pos[0] + 14, pos[1] - h // 2, w, h)
    if box.right > MAP_RECT.right:
        box.x = pos[0] - 14 - w
    pygame.draw.rect(surface, (10, 14, 20), box)
    pygame.draw.rect(surface, DIM, box, 1)
    for k, l in enumerate(lines):
        surface.blit(font.render(l, True, TEXT),
                     (box.x + 7, box.y + 4 + k * (font.get_height() + 2)))


def draw_panel(surface, env, font, big_font, speed, paused, mode):
    pygame.draw.rect(surface, PANEL_BG, PANEL_RECT)
    pygame.draw.rect(surface, DIM, PANEL_RECT, 1)
    x = PANEL_RECT.x + 14
    y = PANEL_RECT.y + 14

    world_pop = sum(c.population for c in env.countries)
    infected = sum(c.infected for c in env.countries)
    dead = sum(c.dead for c in env.countries)

    title = big_font.render("PLAGUE  INC  RL", True, TEXT)
    surface.blit(title, (x, y))
    y += title.get_height() + 8

    def line(label, val, color=TEXT):
        nonlocal y
        s = font.render(f"{label:<10} {val}", True, color)
        surface.blit(s, (x, y))
        y += font.get_height() + 2

    line("day", f"{env.day} / {env.max_days}")
    line("DNA", f"{env.dna}")
    line("infected", f"{infected/world_pop*100:6.3f}%")
    line("dead", f"{dead/world_pop*100:6.3f}%", color=SEVERE)
    line("aware", f"{env.world_aware:6.3f}")
    line("speed", f"{speed:.1f} day/s")
    line("mode", {"model": "TRAINED MODEL",
                  "random": "RANDOM AGENT",
                  "noop": "NO-OP"}.get(mode, mode.upper()))
    line("state", "PAUSED" if paused else "RUNNING",
         color=(230, 200, 80) if paused else HEALTHY)

    # Cure bar
    y += 10
    bar = pygame.Rect(x, y, PANEL_RECT.w - 28, 18)
    pygame.draw.rect(surface, (30, 40, 60), bar)
    fill = bar.copy()
    fill.w = int(bar.w * env.cure_progress)
    pygame.draw.rect(surface, CURE, fill)
    pygame.draw.rect(surface, DIM, bar, 1)
    cure_label = font.render(f"cure  {env.cure_progress*100:5.2f}%",
                             True, TEXT)
    surface.blit(cure_label, (x, y + 22))
    y += 52

    # Evolved traits
    surface.blit(font.render("evolved traits:", True, DIM), (x, y))
    y += font.get_height() + 4
    any_evolved = False
    for i, t in enumerate(TRAITS):
        if not env.evolved[i]:
            continue
        any_evolved = True
        s = font.render(f"  {t.name}", True, HEALTHY)
        surface.blit(s, (x, y))
        y += font.get_height() + 1
        if y > PANEL_RECT.bottom - 100:
            break
    if not any_evolved:
        surface.blit(font.render("  (none)", True, DIM), (x, y))
        y += font.get_height() + 1

    # Recent mutations
    y += 6
    surface.blit(font.render("recent mutations:", True, DIM), (x, y))
    y += font.get_height() + 4
    if env.mutation_log:
        for day, name in env.mutation_log[-6:][::-1]:
            s = font.render(f"  day {day:4d}  {name}", True, (230, 200, 80))
            surface.blit(s, (x, y))
            y += font.get_height() + 1
    else:
        surface.blit(font.render("  (none yet)", True, DIM), (x, y))
        y += font.get_height() + 1

    # Controls help
    help_lines = [
        "",
        "SPACE  play/pause",
        "S      step",
        "R      reset",
        "+/-    speed",
        "A      toggle agent",
        "Q/ESC  quit",
    ]
    y = PANEL_RECT.bottom - len(help_lines) * (font.get_height() + 1) - 14
    for hl in help_lines:
        surface.blit(font.render(hl, True, DIM), (x, y))
        y += font.get_height() + 1


def draw_outcome(surface, env, info, big_font):
    if not info:
        return
    outcome = info.get("outcome", "")
    if not outcome:
        return
    msg_map = {
        "extinction": ("HUMANITY EXTINCT", (230, 90, 60)),
        "cure":       ("CURE COMPLETE",    CURE),
        "timeout":    ("TIME UP",          (230, 200, 80)),
    }
    msg, color = msg_map.get(outcome, (outcome.upper(), TEXT))
    surf = big_font.render(msg, True, color)
    rect = surf.get_rect(center=(MAP_RECT.centerx, MAP_RECT.centery))
    bg = rect.inflate(40, 24)
    pygame.draw.rect(surface, (10, 14, 20), bg)
    pygame.draw.rect(surface, color, bg, 2)
    surface.blit(surf, rect)


# ---------------------------------------------------------------------------

def pick_action(env, mode, rng, model=None, last_obs=None):
    """mode: 'noop' | 'random' | 'model'"""
    if mode == "noop":
        return 0
    if mode == "model" and model is not None:
        mask = env.legal_actions()
        action, _ = model.predict(last_obs, action_masks=mask, deterministic=True)
        return int(action)
    mask = env.legal_actions()
    legal = np.flatnonzero(mask)
    return int(rng.choice(legal))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None,
                    help="Path to a MaskablePPO .zip checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = None
    if args.model:
        from sb3_contrib import MaskablePPO  # lazy import
        print(f"Loading model from {args.model}")
        model = MaskablePPO.load(args.model, device="cpu")

    pygame.init()
    pygame.display.set_caption("Plague Inc RL — visualizer")
    screen = pygame.display.set_mode(WINDOW)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)
    big_font = pygame.font.SysFont("consolas", 22, bold=True)

    seed = args.seed
    env = PlagueIncEnv(seed=seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    speed = 30.0          # in-game days per real second
    paused = False
    # mode cycle: model (if loaded) -> random -> noop -> ...
    modes = (["model"] if model is not None else []) + ["random", "noop"]
    mode_idx = 0
    mode = modes[mode_idx]
    last_info: dict | None = None
    accum = 0.0           # fractional-day accumulator

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_s and paused:
                    a = pick_action(env, mode, rng, model, obs)
                    obs, _, term, trunc, info = env.step(a)
                    if term or trunc:
                        last_info = info
                elif ev.key == pygame.K_r:
                    seed += 1
                    obs, _ = env.reset(seed=seed)
                    rng = np.random.default_rng(seed)
                    last_info = None
                    accum = 0.0
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed = min(500.0, speed * 1.5)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(1.0, speed / 1.5)
                elif ev.key == pygame.K_a:
                    mode_idx = (mode_idx + 1) % len(modes)
                    mode = modes[mode_idx]

        if not paused and last_info is None:
            accum += speed * dt
            steps = int(accum)
            accum -= steps
            for _ in range(steps):
                a = pick_action(env, mode, rng, model, obs)
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    last_info = info
                    break

        # Draw
        screen.fill(BG)
        pygame.draw.rect(screen, MAP_BG, MAP_RECT)
        pygame.draw.rect(screen, DIM, MAP_RECT, 1)
        draw_country_links(screen, env)
        hover = draw_countries(screen, env, font)
        draw_panel(screen, env, font, big_font, speed, paused, mode)
        if hover is not None:
            draw_country_tooltip(screen, env, hover, font)
        draw_outcome(screen, env, last_info, big_font)
        pygame.display.flip()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
