#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pac-Man bioinspirado: ACO classico vs MsAACO (Cui et al., 2024) - VERSAO 2 (COM antiferomonio)
================================================================================================

Quando a forca do antiferomonio (anti_weight) e o raio (anti_radius) sao altos,
o Pac-Man evita ao maximo as redondezas dos fantasmas e faz o desvio largo,
mesmo existindo um caminho bem mais curto perto deles.

Teclas extras para demonstracao:
  [ / ]  diminuir / aumentar forca do antiferomonio (anti_weight)
  { / }  diminuir / aumentar raio do antiferomonio (anti_radius)
  R      recalcula nos mesmos pontos e fantasmas com os novos parametros

Uso:
    pip install pygame
    python3 pacman_v2_com_antiferomonio.py
    python3 pacman_v2_com_antiferomonio.py --compare
    python3 pacman_v2_com_antiferomonio.py --anti-weight 120 --anti-radius 3.5
"""
import argparse
import heapq
import math
import random
import threading
import time
from dataclasses import dataclass
from itertools import combinations, permutations

# --------------------------------------------------------------------------
# Mapa (20x20). '#' = obstaculo, '.' = livre.
# --------------------------------------------------------------------------
MAP = [
    "....................",
    ".###..####..###.##..",
    ".###..####..###.##..",
    "......##.......#....",
    ".##...##..####.....#",
    ".##........####.##..",
    "....###.....####....",
    ".##.###..#..........",
    ".##.........##.####.",
    "......##....##.####.",
    ".####.##............",
    ".####......###.##.#.",
    "...........###.##...",
    ".###.##...........#.",
    ".###.##..####.##....",
    ".......#.####.##.###",
    ".##....#.........###",
    ".##.####..##.......#",
    "....####..##.###....",
    "....................",
]
START = (0, 0)
SQRT2 = math.sqrt(2.0)
DIRS8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
NAMES = ["P", "A", "B", "C"]
GHOST_COLORS = [
    (255, 65, 65),    # Blinky (vermelho)
    (255, 184, 255),  # Pinky (rosa)
    (0, 255, 255),    # Inky (ciano)
    (255, 184, 82),   # Clyde (laranja)
]


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------
# Grade
# --------------------------------------------------------------------------
class Grid:
    def __init__(self, rows, diagonal=True):
        self.h = len(rows)
        self.w = len(rows[0])
        assert all(len(r) == self.w for r in rows), "mapa com linhas de tamanhos diferentes"
        self.wall = [[c == "#" for c in r] for r in rows]
        self.diagonal = diagonal
        self.n = self.w * self.h
        self.xy = [(i % self.w, i // self.w) for i in range(self.n)]
        self.free_nodes = [i for i in range(self.n) if not self.is_wall(*self.xy[i])]
        self.nbrs = [[] for _ in range(self.n)]
        for i in self.free_nodes:
            x, y = self.xy[i]
            for dx, dy in DIRS8:
                if dx and dy and not diagonal:
                    continue
                nx, ny = x + dx, y + dy
                if not self.inside(nx, ny) or self.wall[ny][nx]:
                    continue
                if dx and dy and (self.wall[y][nx] or self.wall[ny][x]):
                    continue
                self.nbrs[i].append((ny * self.w + nx, SQRT2 if dx and dy else 1.0, dx, dy))

    def inside(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h

    def is_wall(self, x, y):
        return (not self.inside(x, y)) or self.wall[y][x]

    def idx(self, x, y):
        return y * self.w + x

    def reachable(self, s):
        seen = {s}
        stack = [s]
        while stack:
            u = stack.pop()
            for v, *_ in self.nbrs[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen


def path_length(grid, path):
    return sum(math.dist(grid.xy[a], grid.xy[b]) for a, b in zip(path, path[1:]))


def count_turns(grid, path):
    turns, prev = 0, None
    for a, b in zip(path, path[1:]):
        d = (grid.xy[b][0] - grid.xy[a][0], grid.xy[b][1] - grid.xy[a][1])
        if prev is not None and d != prev:
            turns += 1
        prev = d
    return turns


# --------------------------------------------------------------------------
# Campo de antiferomonio ao redor dos fantasmas
# --------------------------------------------------------------------------
def build_antipheromone(grid, ghost_cells, radius=3.2):
    """
    Gera repulsao em [0.0, 1.0] ao redor dos fantasmas.
    1.0 na celula do fantasma e alta intensidade nas redondezas para forcar
    o contorno largo em torno dos fantasmas.
    """
    rep = [0.0] * grid.n
    if not ghost_cells or radius <= 0:
        return rep
    ghost_set = set(ghost_cells)
    for i in grid.free_nodes:
        if i in ghost_set:
            rep[i] = 1.0
            continue
        xi, yi = grid.xy[i]
        val = 0.0
        for g_idx in ghost_set:
            xg, yg = grid.xy[g_idx]
            d = math.hypot(xi - xg, yi - yg)
            if d <= radius:
                strength = (1.0 - (d / radius)) ** 1.5
                if strength > val:
                    val = strength
        rep[i] = val
    return rep


def path_anti_penalty(grid, path, rep, anti_weight):
    """Soma a penalidade acumulada de antiferomonio ao longo do caminho."""
    if not rep or anti_weight <= 0 or len(path) < 2:
        return 0.0
    pen = 0.0
    for a, b in zip(path, path[1:]):
        step_len = math.dist(grid.xy[a], grid.xy[b])
        pen += step_len * anti_weight * rep[b]
    return pen


# --------------------------------------------------------------------------
# Algoritmos de caminho entre dois pontos (COM antiferomonio)
# --------------------------------------------------------------------------
@dataclass
class ACOParams:
    M: int = 50                  # formigas
    K: int = 100                 # iteracoes
    alpha: float = 1.0
    beta: float = 7.0
    rho: float = 0.2             # evaporacao
    Q: float = 1.0
    # --- antiferomonio (fantasmas) ---
    anti_weight: float = 120.0   # forca do antiferomonio (alto = desvia longe)
    anti_radius: float = 3.2     # raio de influencia ao redor dos fantasmas
    # --- so MsAACO (valores do artigo) ---
    a: float = 1.0               # peso de curva na heuristica (Eq. 6)
    wh_max: float = 0.9          # Eq. 7
    wh_min: float = 0.2          # Eq. 7
    k: float = 2.0               # coeficiente de Eq. 7
    q0_init: float = 0.5         # Eq. 10
    z: float = 400.0             # Eq. 13


def astar(grid, S, T, stop=None, ghost_cells=None, anti_weight=0.0, anti_radius=3.2):
    """A* com penalidade de antiferomonio (evita redondezas dos fantasmas)."""
    xy = grid.xy
    rep = build_antipheromone(grid, ghost_cells, anti_radius) if ghost_cells and anti_weight > 0 else None
    openh = [(math.dist(xy[S], xy[T]), 0.0, 0.0, S)]
    g_raw = {S: 0.0}
    g_cost = {S: 0.0}
    prev = {}
    while openh:
        if stop and stop():
            raise Cancelled()
        _, cc, gc, u = heapq.heappop(openh)
        if u == T:
            path = [u]
            while u in prev:
                u = prev[u]
                path.append(u)
            path.reverse()
            return dict(path=path, length=gc, turns=count_turns(grid, path), best_iter=0,
                        history=[], fallback=False, ok_rate=1.0)
        if cc > g_cost.get(u, math.inf):
            continue
        for v, c, _, _ in grid.nbrs[u]:
            ng_raw = gc + c
            pen = (1.0 + anti_weight * rep[v]) if rep is not None else 1.0
            ncc = cc + c * pen
            if ncc < g_cost.get(v, math.inf):
                g_cost[v] = ncc
                g_raw[v] = ng_raw
                prev[v] = u
                heapq.heappush(openh, (ncc + math.dist(xy[v], xy[T]), ncc, ng_raw, v))
    raise ValueError("sem caminho")


def run_aco(grid, S, T, mode, p, rng, stop=None, on_iter=None, ghost_cells=None):
    """
    mode = 'classic' : ACO classico + antiferomonio
    mode = 'ms'      : MsAACO (Cui et al., 2024) + antiferomonio (libera contorno quando ha fantasma)
    """
    ms = mode == "ms"
    nbrs, xy, n = grid.nbrs, grid.xy, grid.n
    free = grid.free_nodes
    dST = math.dist(xy[S], xy[T])
    k0 = 0.7 * p.K
    rep = build_antipheromone(grid, ghost_cells, p.anti_radius)

    tau = [0.0] * n
    dist_to_t = [0.0] * n
    dist_from_s = [0.0] * n
    if ms:
        for i in free:
            dSi = math.dist(xy[S], xy[i])
            diT = math.dist(xy[i], xy[T])
            dist_from_s[i] = dSi
            dist_to_t[i] = diT
            # Reduz feromonio inicial nas celulas sob influencia de antiferomonio
            base_tau = dST / (dSi + diT) if (dSi + diT) > 0 else 1.0
            tau[i] = base_tau / (1.0 + p.anti_weight * rep[i])
    else:
        for i in free:
            tau[i] = 1.0 / (1.0 + p.anti_weight * rep[i])
    classic_w = {1.0: 1.0, SQRT2: SQRT2 ** -p.beta}

    best_path, best_len, best_cost, best_turns, best_iter = None, math.inf, math.inf, 0, 0
    history, ok_total = [], 0

    for it in range(1, p.K + 1):
        if stop and stop():
            raise Cancelled()

        if ms:
            base_q0 = ((p.K - it) / p.K) * p.q0_init
            q0 = base_q0 * 0.7 if it <= k0 else min(0.95, base_q0 * 1.15)
        else:
            q0 = 0.0

        ta = tau if p.alpha == 1.0 else [t ** p.alpha for t in tau]
        good = []
        sample_paths = []

        for ant_idx in range(p.M):
            cur, path = S, [S]
            seen = bytearray(n)
            seen[S] = 1
            length, cost, turns, pd, reached = 0.0, 0.0, 0, None, False

            while True:
                if cur == T:
                    reached = True
                    break
                cand = [e for e in nbrs[cur] if not seen[e[0]]]
                if not cand:
                    break

                if ms:
                    xc, yc = xy[cur]
                    xt, yt = xy[T]
                    dx_goal = xt - xc
                    dy_goal = yt - yc
                    # Se ha antiferomonio perto, nao restringe direcao para permitir contornar o fantasma
                    near_danger = rep[cur] > 0.05 or any(rep[e[0]] > 0.15 for e in cand)
                    if not near_danger:
                        guided = [
                            e for e in cand
                            if (dx_goal * e[2] + dy_goal * e[3]) > 0
                        ]
                        if guided:
                            cand = guided

                    ws = []
                    for j, c, dx, dy in cand:
                        is_turn = 1.0 if (pd is not None and (dx, dy) != pd) else 0.0
                        diT = dist_to_t[j]
                        dSj = dist_from_s[j]
                        H = (
                            p.wh_max - (p.wh_max - p.wh_min) * math.exp(-p.k * diT / dST)
                            if dST > 0 else p.wh_max
                        )
                        G = 1.0 - H
                        denom = max(G * dSj + p.a * is_turn + H * diT, 1e-9)
                        eta_j = ((G + H) / denom) ** p.beta
                        anti_factor = (1.0 + p.anti_weight * rep[j]) ** 2
                        ws.append((ta[j] * eta_j) / anti_factor)
                else:
                    ws = [
                        (ta[e[0]] * classic_w[e[1]]) / ((1.0 + p.anti_weight * rep[e[0]]) ** 2)
                        for e in cand
                    ]

                if ms and rng.random() <= q0:
                    pick = max(range(len(ws)), key=ws.__getitem__)
                else:
                    total_w = sum(ws)
                    if total_w <= 0:
                        pick = rng.randrange(len(cand))
                    else:
                        r = rng.random() * total_w
                        acc, pick = 0.0, len(ws) - 1
                        for ii, w in enumerate(ws):
                            acc += w
                            if acc >= r:
                                pick = ii
                                break

                j, c, dx, dy = cand[pick]
                if pd is not None and (dx, dy) != pd:
                    turns += 1
                pd = (dx, dy)
                length += c
                cost += c * (1.0 + p.anti_weight * rep[j])
                seen[j] = 1
                path.append(j)
                cur = j

            if ant_idx < 8:
                sample_paths.append(path)
            if reached:
                good.append((path, cost))
                better = cost < best_cost - 1e-9
                tie = abs(cost - best_cost) <= 1e-9 and (
                    length < best_len - 1e-9 or
                    (abs(length - best_len) <= 1e-9 and turns < best_turns)
                )
                if better or tie:
                    best_path = path
                    best_len = length
                    best_cost = cost
                    best_turns = turns
                    best_iter = it

        ok_total += len(good)

        keep = 1.0 - p.rho
        for i in free:
            tau[i] *= keep
        for path, c_val in good:
            d = p.Q / max(c_val, 1e-6)
            for node in path:
                # Deposito reduzido onde ha antiferomonio
                tau[node] += d / (1.0 + p.anti_weight * rep[node])
        if ms and best_path is not None:
            denom = max((1.0 - p.rho) * best_cost, 1e-6)
            tmax = (100 + 200 * (1 - p.rho)) / denom
            tmin = tmax / p.z
            for i in free:
                tau[i] = min(max(tau[i], tmin), tmax)

        history.append(best_len if best_path is not None else None)
        if on_iter and (it % 4 == 0 or it == p.K):
            on_iter(it, p.K, tau, sample_paths, best_path, rep)

    if best_path is None:
        res = astar(grid, S, T, stop=stop, ghost_cells=ghost_cells,
                    anti_weight=p.anti_weight, anti_radius=p.anti_radius)
        res["fallback"] = True
        return res
    return dict(path=best_path, length=best_len, cost=best_cost, turns=best_turns,
                best_iter=best_iter, history=history, fallback=False,
                ok_rate=ok_total / (p.K * p.M))


# --------------------------------------------------------------------------
# Rota completa: 3 pontos (considerando antiferomonio na escolha da ordem)
# --------------------------------------------------------------------------
def plan_route(grid, start, targets, solver, progress=None, ghost_cells=None,
               anti_weight=0.0, anti_radius=3.2):
    nodes = [start] + list(targets)
    pairs = list(combinations(range(len(nodes)), 2))
    legs = {}
    t0 = time.time()
    for k, (i, j) in enumerate(pairs):
        if progress:
            progress(k, len(pairs))
        legs[(i, j)] = solver(nodes[i], nodes[j], k, len(pairs))

    def leg_path(a, b):
        return legs[(a, b)]["path"] if a < b else legs[(b, a)]["path"][::-1]

    rep_route = build_antipheromone(grid, ghost_cells, anti_radius) if ghost_cells and anti_weight > 0 else None

    best = None
    for perm in permutations(range(1, len(nodes))):
        order = [0] + list(perm)
        route = [nodes[0]]
        for a, b in zip(order, order[1:]):
            route += leg_path(a, b)[1:]
        L = path_length(grid, route)
        T_ = count_turns(grid, route)
        pen = path_anti_penalty(grid, route, rep_route, anti_weight) if rep_route else 0.0
        key = (round(L + pen, 6), T_)
        if best is None or key < best[0]:
            best = (key, order, route)
    _, order, route = best
    leg_info = []
    for a, b in zip(order, order[1:]):
        r = legs[(a, b)] if a < b else legs[(b, a)]
        leg_info.append(dict(label=f"{NAMES[a]}->{NAMES[b]}", length=r["length"], turns=r["turns"],
                             best_iter=r["best_iter"], fallback=r["fallback"], ok_rate=r["ok_rate"]))
    return dict(route=route, order=order[1:], length=path_length(grid, route),
                turns=count_turns(grid, route), legs=leg_info, elapsed=time.time() - t0,
                conv_mean=sum(l["best_iter"] for l in leg_info) / len(leg_info))


def pick_targets(grid, reach, rng, start_idx):
    cand = [i for i in reach if i != start_idx]
    for _ in range(300):
        pts = rng.sample(cand, 3)
        if all(math.dist(grid.xy[start_idx], grid.xy[p]) >= 6 for p in pts) and \
           all(math.dist(grid.xy[a], grid.xy[b]) >= 5 for a, b in combinations(pts, 2)):
            return pts
    return rng.sample(cand, 3)


class PlannerJob:
    def __init__(self, grid, start_cell, targets, mode, params, seed, ghost_cells=None):
        self.grid = grid
        self.start_cell = start_cell
        self.targets = targets
        self.mode = mode
        self.params = params
        self.seed = seed
        self.ghost_cells = list(ghost_cells) if ghost_cells else []
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self.done = False
        self.result = None
        rep_init = build_antipheromone(grid, self.ghost_cells, params.anti_radius)
        self._status = (0, 6, 0, params.K, None, [], None, rep_init)
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def status(self):
        with self._lock:
            return self._status

    def launch(self):
        self._thread.start()

    def cancel(self):
        self._cancel_event.set()

    def _run(self):
        rng = random.Random(self.seed)
        try:
            def solver(a, b, leg_idx, total_legs):
                def on_iter(it, total_it, tau, sample_paths, best_path, rep):
                    max_t = max((tau[idx] for idx in self.grid.free_nodes), default=1.0)
                    norm_tau = {idx: (tau[idx] / max_t if max_t > 0 else 0.0) for idx in self.grid.free_nodes}
                    ant_heads = [p[-1] for p in sample_paths if p]
                    with self._lock:
                        self._status = (leg_idx, total_legs, it, total_it, norm_tau, ant_heads, best_path, rep)

                return run_aco(
                    self.grid, a, b, self.mode, self.params, rng,
                    stop=self._cancel_event.is_set,
                    on_iter=on_iter,
                    ghost_cells=self.ghost_cells,
                )

            def on_progress(k, total):
                rep_cur = build_antipheromone(self.grid, self.ghost_cells, self.params.anti_radius)
                with self._lock:
                    self._status = (k, total, 0, self.params.K, None, [], None, rep_cur)

            self.result = plan_route(
                self.grid, self.start_cell, self.targets, solver, on_progress,
                ghost_cells=self.ghost_cells,
                anti_weight=self.params.anti_weight,
                anti_radius=self.params.anti_radius,
            )
        except Cancelled:
            self.result = None
        except Exception as exc:
            print(f"[Erro no planejamento ACO]: {exc}")
            self.result = None
        finally:
            self.done = True


class FixedGhost:
    def __init__(self, cell_idx, color):
        self.pos = cell_idx
        self.color = color

    def world_xy(self, grid, cell_size):
        x, y = grid.xy[self.pos]
        return (x + 0.5) * cell_size, (y + 0.5) * cell_size


def benchmark(grid, rounds, params, seed):
    rng = random.Random(seed)
    s = grid.idx(*START)
    reach = grid.reachable(s)
    rows = {"A* (seguro)": [], "ACO classico": [], "MsAACO": []}
    for r in range(rounds):
        pts = pick_targets(grid, reach, rng, s)
        ghost_cells = [g for g in reach if g != s and g not in pts][:4]
        runs = [
            ("A* (seguro)", lambda a, b: astar(grid, a, b, ghost_cells=ghost_cells, anti_weight=params.anti_weight, anti_radius=params.anti_radius)),
            ("ACO classico", lambda a, b: run_aco(grid, a, b, "classic", params, random.Random(rng.random()), ghost_cells=ghost_cells)),
            ("MsAACO", lambda a, b: run_aco(grid, a, b, "ms", params, random.Random(rng.random()), ghost_cells=ghost_cells)),
        ]
        opt = None
        for name, solver in runs:
            res = plan_route(
                grid, s, pts, lambda a, b, _s=solver: _s(a, b),
                ghost_cells=ghost_cells,
                anti_weight=params.anti_weight,
                anti_radius=params.anti_radius,
            )
            opt = res["length"] if opt is None else opt
            rows[name].append((res["length"], res["turns"], res["conv_mean"], res["elapsed"], res["length"] / opt - 1))
        print(f"rodada {r + 1}/{rounds} ok", flush=True)
    print(f"\n{'algoritmo':<14}{'comprimento':>12}{'curvas':>9}{'conv.(it)':>11}{'tempo(s)':>10}{'gap otimo':>11}")
    for name, data in rows.items():
        m = [sum(x[i] for x in data) / len(data) for i in range(5)]
        print(f"{name:<14}{m[0]:>12.2f}{m[1]:>9.1f}{m[2]:>11.1f}{m[3]:>10.2f}{m[4] * 100:>10.1f}%")


def print_comparison_table(metrics_list):
    if not metrics_list:
        return
    print("\n=== COMPARACAO (MESMA RODADA - COM ANTIFEROMONIO) ===")
    print(f"{'modo':<16}{'custo/tam':>11}{'curvas':>8}{'passos':>8}{'tempo(s)':>10}{'status':<10}")
    for m in metrics_list:
        print(
            f"{m['label']:<16}"
            f"{m['length']:>11.2f}"
            f"{m['turns']:>8d}"
            f"{m['steps']:>8d}"
            f"{m['elapsed']:>10.2f}"
            f"{m['status']:<10}"
        )
    print("=" * 63, flush=True)


CELL = 32
PANEL = 340
BG = (8, 8, 16)
WALL = (33, 56, 200)
WALL_EDGE = (90, 120, 255)
YELLOW = (255, 221, 0)
RED = (235, 60, 60)
WHITE = (235, 235, 245)
GRAY = (140, 140, 160)
GREEN = (90, 220, 120)
CYAN = (90, 210, 255)
ORANGE = (255, 170, 60)
MAGENTA = (220, 80, 220)
MODE_NAMES = {
    "manual": "Manual",
    "classic": "ACO classico",
    "ms": "MsAACO (artigo)",
    "compare": "Comparacao (1->2->3)",
}


class Game:
    def __init__(self, grid, params, seed, start_compare=False):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption("Pac-Man V2 (Com Antiferomonio) - Desvio dos Fantasmas")
        self.grid, self.params = grid, params
        self.W = grid.w * CELL
        self.H = max(grid.h * CELL, 660)
        self.screen = pygame.display.set_mode((self.W + PANEL, self.H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("dejavusansmono,consolas,couriernew,monospace", 15)
        self.big = pygame.font.SysFont("dejavusansmono,consolas,couriernew,monospace", 30, bold=True)
        self.mid = pygame.font.SysFont("dejavusansmono,consolas,couriernew,monospace", 18, bold=True)
        self.rng = random.Random(seed)
        self.start_idx = grid.idx(*START)
        self.reach = grid.reachable(self.start_idx)
        self.state, self.mode = "menu", None
        self.targets = []
        self.ghosts = []
        self.anti_field = [0.0] * grid.n
        self.speed = 7.0
        self.show_trail = True
        self.paused = False
        self.planner = None
        self.result = None
        self.eaten = set()
        self.pos = self.start_idx
        self.nxt = None
        self.t = 0.0
        self.cost = 1.0
        self.face = 0.0
        self.steps = 0
        self.route = None
        self.route_i = 0
        self.want = None
        self.curdir = None
        self.trail_surf = None
        self.walked_path = [self.start_idx]
        self.run_start_time = 0.0
        self.compare_queue = []
        self.compare_metrics = []
        self.current_step_label = None
        self.current_step_algo = None
        self.printed_round_table = False
        if start_compare:
            self.start_round("compare", new_targets=True)

    def refresh_antipheromone(self):
        self.anti_field = build_antipheromone(
            self.grid, [g.pos for g in self.ghosts], self.params.anti_radius
        )

    def spawn_fixed_ghosts(self):
        forbidden = {self.start_idx} | set(self.targets)
        candidates = [
            i for i in self.reach
            if i not in forbidden and math.dist(self.grid.xy[self.start_idx], self.grid.xy[i]) >= 6.0
        ]
        if len(candidates) < len(GHOST_COLORS):
            candidates = [i for i in self.reach if i not in forbidden]
        chosen = self.rng.sample(candidates, min(len(GHOST_COLORS), len(candidates)))
        self.ghosts = [FixedGhost(cell_idx, color) for cell_idx, color in zip(chosen, GHOST_COLORS)]
        self.refresh_antipheromone()

    def _reset_pacman_for_step(self, step_label, algo_mode):
        self.current_step_label = step_label
        self.current_step_algo = algo_mode
        self.eaten = set()
        self.pos = self.start_idx
        self.nxt = None
        self.t = 0.0
        self.cost = 1.0
        self.face = 0.0
        self.steps = 0
        self.route = None
        self.route_i = 0
        self.result = None
        self.want = None
        self.curdir = None
        self.trail_surf = None
        self.walked_path = [self.start_idx]
        self.run_start_time = time.time()

    def _launch_step(self, step_label, algo_mode):
        self._reset_pacman_for_step(step_label, algo_mode)
        if algo_mode == "manual":
            self.state = "playing"
        else:
            self.state = "planning"
            ghost_cells = [g.pos for g in self.ghosts]
            self.planner = PlannerJob(
                self.grid, self.start_idx, self.targets, algo_mode, self.params,
                self.rng.randrange(1 << 30), ghost_cells=ghost_cells
            )
            self.planner.launch()

    def _record_current_step(self, status_text):
        if not self.current_step_label:
            return
        elapsed = time.time() - self.run_start_time
        if self.current_step_algo == "manual":
            length = path_length(self.grid, self.walked_path)
            turns = count_turns(self.grid, self.walked_path)
        else:
            length = self.result["length"] if self.result else path_length(self.grid, self.walked_path)
            turns = self.result["turns"] if self.result else count_turns(self.grid, self.walked_path)
        self.compare_metrics.append({
            "label": self.current_step_label,
            "length": length,
            "turns": turns,
            "steps": self.steps,
            "elapsed": elapsed,
            "status": status_text,
        })
        self.current_step_label = None

    def _advance_compare_or_finish(self, status_text):
        self._record_current_step(status_text)
        if self.mode == "compare" and self.compare_queue:
            next_label, next_algo = self.compare_queue.pop(0)
            self._launch_step(next_label, next_algo)
            return True
        if self.mode == "compare" and not self.printed_round_table:
            print_comparison_table(self.compare_metrics)
            self.printed_round_table = True
        return False

    def start_round(self, mode, new_targets=False):
        if self.planner is not None and not self.planner.done:
            self.planner.cancel()
        if new_targets or not self.targets or not self.ghosts:
            self.targets = pick_targets(self.grid, self.reach, self.rng, self.start_idx)
            self.spawn_fixed_ghosts()
        else:
            self.refresh_antipheromone()
        self.mode = mode
        self.paused = False
        self.compare_metrics = []
        self.printed_round_table = False

        if mode == "compare":
            self.compare_queue = [("ACO classico", "classic"), ("MsAACO", "ms")]
            self._launch_step("Manual", "manual")
        elif mode == "manual":
            self.compare_queue = []
            self._launch_step("Manual", "manual")
        elif mode == "classic":
            self.compare_queue = []
            self._launch_step("ACO classico", "classic")
        elif mode == "ms":
            self.compare_queue = []
            self._launch_step("MsAACO", "ms")

    def choose_next(self):
        g = self.grid
        x, y = g.xy[self.pos]
        if self.current_step_algo == "manual":
            for d in (self.want, self.curdir):
                if d and not g.is_wall(x + d[0], y + d[1]):
                    self.curdir = d
                    return g.idx(x + d[0], y + d[1])
            self.curdir = None
            return None
        if self.route and self.route_i < len(self.route) - 1:
            return self.route[self.route_i + 1]
        return None

    def pacman_xy(self):
        x0, y0 = self.grid.xy[self.pos]
        cx0, cy0 = (x0 + 0.5) * CELL, (y0 + 0.5) * CELL
        if self.nxt is None:
            return cx0, cy0
        x1, y1 = self.grid.xy[self.nxt]
        cx1, cy1 = (x1 + 0.5) * CELL, (y1 + 0.5) * CELL
        return cx0 + (cx1 - cx0) * self.t, cy0 + (cy1 - cy0) * self.t

    def check_ghost_collision(self):
        px, py = self.pacman_xy()
        hit_dist = CELL * 0.62
        for ghost in self.ghosts:
            gx, gy = ghost.world_xy(self.grid, CELL)
            if math.hypot(px - gx, py - gy) < hit_dist:
                if not self._advance_compare_or_finish("COLISAO"):
                    self.state = "gameover"
                return True
        return False

    def advance(self, dt):
        budget = self.speed * dt
        g = self.grid
        while budget > 0 and self.state == "playing":
            if self.nxt is None:
                self.nxt = self.choose_next()
                if self.nxt is None:
                    return
                a, b = g.xy[self.pos], g.xy[self.nxt]
                self.cost = math.dist(a, b)
                self.face = math.atan2(b[1] - a[1], b[0] - a[0])
            need = (1 - self.t) * self.cost
            if budget >= need:
                budget -= need
                self.pos, self.nxt, self.t = self.nxt, None, 0.0
                self.steps += 1
                self.walked_path.append(self.pos)
                if self.current_step_algo != "manual":
                    self.route_i += 1
                if self.pos in self.targets:
                    self.eaten.add(self.pos)
                if self.check_ghost_collision():
                    return
                if len(self.eaten) == len(self.targets):
                    if not self._advance_compare_or_finish("OK"):
                        self.state = "done"
                    return
            else:
                self.t += budget / self.cost
                budget = 0

    def update(self, dt):
        if self.state == "planning" and self.planner is not None and self.planner.done:
            if self.planner.result:
                self.result = self.planner.result
                self.route = self.result["route"]
                self.state = "playing"
            else:
                self.state = "menu"
        elif self.state == "playing" and not self.paused:
            if self.check_ghost_collision():
                return
            self.advance(dt)

    def handle(self, ev):
        pg = self.pg
        if ev.type == pg.QUIT:
            if self.mode == "compare" and not self.printed_round_table:
                self._record_current_step("INTERROMP")
                print_comparison_table(self.compare_metrics)
            return False
        if ev.type != pg.KEYDOWN:
            return True
        k = ev.key
        if self.state == "menu":
            if k == pg.K_ESCAPE:
                return False
            m = {pg.K_1: "manual", pg.K_2: "classic", pg.K_3: "ms", pg.K_4: "compare"}.get(k)
            if m:
                self.start_round(m, new_targets=True)
            return True
        if k == pg.K_ESCAPE or k == pg.K_m:
            if self.planner is not None and not self.planner.done:
                self.planner.cancel()
            if self.mode == "compare" and not self.printed_round_table:
                self._record_current_step("PARADO")
                print_comparison_table(self.compare_metrics)
                self.printed_round_table = True
            self.state = "menu"
        elif k in (pg.K_1, pg.K_2, pg.K_3, pg.K_4):
            mode_map = {pg.K_1: "manual", pg.K_2: "classic", pg.K_3: "ms", pg.K_4: "compare"}
            self.start_round(mode_map[k], new_targets=(mode_map[k] == "compare"))
        elif k == pg.K_r:
            self.start_round(self.mode, new_targets=False)
        elif k == pg.K_n:
            self.start_round(self.mode, new_targets=True)
        elif k == pg.K_LEFTBRACKET:
            if ev.mod & pg.KMOD_SHIFT:
                self.params.anti_radius = max(0.5, round(self.params.anti_radius - 0.3, 2))
            else:
                self.params.anti_weight = max(0.0, round(self.params.anti_weight - 15.0, 1))
            self.refresh_antipheromone()
        elif k == pg.K_RIGHTBRACKET:
            if ev.mod & pg.KMOD_SHIFT:
                self.params.anti_radius = min(6.0, round(self.params.anti_radius + 0.3, 2))
            else:
                self.params.anti_weight = min(500.0, round(self.params.anti_weight + 15.0, 1))
            self.refresh_antipheromone()
        elif k == pg.K_SPACE:
            self.paused = not self.paused
        elif k == pg.K_p:
            self.show_trail = not self.show_trail
        elif k in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
            self.speed = min(30.0, self.speed + 1)
        elif k in (pg.K_MINUS, pg.K_KP_MINUS):
            self.speed = max(1.0, self.speed - 1)
        elif self.current_step_algo == "manual":
            d = {pg.K_UP: (0, -1), pg.K_w: (0, -1), pg.K_DOWN: (0, 1), pg.K_s: (0, 1),
                 pg.K_LEFT: (-1, 0), pg.K_a: (-1, 0), pg.K_RIGHT: (1, 0), pg.K_d: (1, 0)}.get(k)
            if d:
                self.want = d
        return True

    def cell_center(self, idx):
        x, y = self.grid.xy[idx]
        return (x + 0.5) * CELL, (y + 0.5) * CELL

    def text(self, s, x, y, color=WHITE, font=None):
        surf = (font or self.font).render(s, True, color)
        self.screen.blit(surf, (x, y))
        return y + surf.get_height() + 3

    def draw_pacman(self, px, py, moving):
        pg = self.pg
        r = CELL * 0.43
        pg.draw.circle(self.screen, YELLOW, (px, py), r)
        mouth = (0.08 + 0.5 * abs(math.sin(pg.time.get_ticks() / 90))) if moving else 0.3
        a = self.face
        p1 = (px + math.cos(a - mouth) * r * 1.4, py + math.sin(a - mouth) * r * 1.4)
        p2 = (px + math.cos(a + mouth) * r * 1.4, py + math.sin(a + mouth) * r * 1.4)
        pg.draw.polygon(self.screen, BG, [(px, py), p1, p2])

    def draw_ghost(self, ghost):
        pg = self.pg
        gx, gy = ghost.world_xy(self.grid, CELL)
        r = CELL * 0.40
        top_y = gy - r * 0.15
        body_rect = pg.Rect(gx - r, top_y, r * 2, r * 1.15)
        pg.draw.circle(self.screen, ghost.color, (int(gx), int(top_y)), int(r))
        pg.draw.rect(self.screen, ghost.color, body_rect)
        foot_r = r / 3.0
        base_y = top_y + r * 1.15
        for idx in range(3):
            fx = gx - r + foot_r + idx * (2 * foot_r)
            pg.draw.circle(self.screen, ghost.color, (int(fx), int(base_y)), int(foot_r))
        for ox in (-r * 0.35, r * 0.35):
            pg.draw.circle(self.screen, WHITE, (int(gx + ox), int(top_y - r * 0.05)), int(r * 0.25))
            pg.draw.circle(self.screen, BG, (int(gx + ox + r * 0.06), int(top_y - r * 0.05)), int(r * 0.12))

    def draw_antipheromone_overlay(self, overlay, rep):
        if not rep:
            return
        pg = self.pg
        for idx, lvl in enumerate(rep):
            if lvl > 0.04:
                x, y = self.grid.xy[idx]
                alpha = min(145, int(lvl * 145))
                pg.draw.rect(
                    overlay,
                    (220, 80, 220, alpha),
                    (x * CELL + 2, y * CELL + 2, CELL - 4, CELL - 4),
                    border_radius=5,
                )

    def draw_ants_calculating(self):
        if self.state != "planning" or self.planner is None:
            return
        pg = self.pg
        _, _, _, _, norm_tau, ant_heads, best_path, rep = self.planner.status
        overlay = pg.Surface((self.W, self.H), pg.SRCALPHA)
        self.draw_antipheromone_overlay(overlay, rep)
        if norm_tau:
            for idx, lvl in norm_tau.items():
                if lvl > 0.08:
                    x, y = self.grid.xy[idx]
                    alpha = min(140, int(lvl * 140))
                    pg.draw.rect(overlay, (90, 210, 255, alpha), (x * CELL + 4, y * CELL + 4, CELL - 8, CELL - 8), border_radius=4)
        if best_path and len(best_path) > 1:
            pts = [self.cell_center(i) for i in best_path]
            pg.draw.lines(overlay, (90, 220, 120, 160), False, pts, 3)
        self.screen.blit(overlay, (0, 0))
        for head in ant_heads:
            ax, ay = self.cell_center(head)
            pg.draw.circle(self.screen, ORANGE, (int(ax), int(ay)), int(CELL * 0.18))

    def draw_world(self):
        pg, g = self.pg, self.grid
        pg.draw.rect(self.screen, BG, (0, 0, self.W, self.H))
        for y in range(g.h):
            for x in range(g.w):
                if g.wall[y][x]:
                    rect = pg.Rect(x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2)
                    pg.draw.rect(self.screen, WALL, rect, border_radius=6)
                    pg.draw.rect(self.screen, WALL_EDGE, rect, 1, border_radius=6)
        if self.state != "planning" and self.anti_field:
            anti_surf = pg.Surface((self.W, self.H), pg.SRCALPHA)
            self.draw_antipheromone_overlay(anti_surf, self.anti_field)
            self.screen.blit(anti_surf, (0, 0))
        self.draw_ants_calculating()
        if self.route and self.show_trail:
            if self.trail_surf is None:
                self.trail_surf = pg.Surface((self.W, self.H), pg.SRCALPHA)
                pts = [self.cell_center(i) for i in self.route]
                if len(pts) > 1:
                    pg.draw.lines(self.trail_surf, (255, 221, 0, 110), False, pts, 4)
            self.screen.blit(self.trail_surf, (0, 0))
        pulse = 1 + 0.12 * math.sin(pg.time.get_ticks() / 180)
        for n, t in enumerate(self.targets):
            if t in self.eaten:
                continue
            cx, cy = self.cell_center(t)
            pg.draw.circle(self.screen, GREEN, (cx, cy), CELL * 0.30 * pulse)
            pg.draw.circle(self.screen, (190, 255, 210), (cx - 3, cy - 3), 3)
            label = NAMES[n + 1]
            if self.result:
                label = str(self.result["order"].index(n + 1) + 1)
            surf = self.font.render(label, True, WHITE)
            self.screen.blit(surf, (cx - surf.get_width() / 2, cy - CELL * 0.85))
        for ghost in self.ghosts:
            self.draw_ghost(ghost)
        px, py = self.pacman_xy()
        self.draw_pacman(px, py, self.nxt is not None)

    def draw_panel(self):
        pg = self.pg
        x = self.W + 14
        pg.draw.rect(self.screen, (16, 16, 30), (self.W, 0, PANEL, self.H))
        pg.draw.line(self.screen, WALL_EDGE, (self.W, 0), (self.W, self.H), 2)
        y = self.text("PAC-MAN V2 (ANTIFEROMONIO)", x, 12, YELLOW, self.mid)
        y = self.text(f"Modo: {MODE_NAMES.get(self.mode, '-')}", x, y + 4, CYAN)
        if self.current_step_label:
            y = self.text(f"Etapa atual: {self.current_step_label}", x, y, WHITE)
        y = self.text(f"Forca anti: {self.params.anti_weight:.0f}  Raio: {self.params.anti_radius:.1f}", x, y, MAGENTA)
        y = self.text(f"Frutas (verde): {len(self.eaten)}/3  Passos: {self.steps}", x, y, GREEN)
        y = self.text(f"Velocidade: {self.speed:.0f} cel/s" + ("   [PAUSADO]" if self.paused else ""), x, y)
        y += 6

        if self.state == "planning" and self.planner is not None:
            k, t, it, total_it, _, _, _, _ = self.planner.status
            y = self.text("Formigas calculando...", x, y, ORANGE, self.mid)
            y = self.text(f"Trecho {min(k + 1, t)}/{t}   Iter: {it}/{total_it}", x, y, ORANGE)
        elif self.result:
            r = self.result
            ordem = " -> ".join(["P"] + [NAMES[i] for i in r["order"]])
            y = self.text("ROTA PLANEJADA (DESVIO)", x, y, GREEN, self.mid)
            y = self.text(f"Ordem: {ordem}", x, y)
            y = self.text(f"Custo/Tam: {r['length']:.2f}   Curvas: {r['turns']}", x, y)
            y = self.text(f"Tempo: {r['elapsed']:.2f}s   Conv: it {r['conv_mean']:.1f}", x, y)

        if self.compare_metrics:
            y += 8
            y = self.text("COMPARACAO (MESMA RODADA)", x, y, YELLOW, self.mid)
            for m in self.compare_metrics:
                y = self.text(
                    f"{m['label'][:12]:<12} tam={m['length']:>5.1f} c={m['turns']:>2} {m['status']}",
                    x, y, CYAN
                )

        y = self.H - 215
        for line in [
            "TECLAS",
            "setas/WASD  mover (manual)",
            "1/2/3/4  modo (4 = sequencial)",
            "[ / ]  forca anti (- / +)",
            "{ / }  raio anti  (- / +)",
            "R  repetir   N  novos pontos",
            "SPACE  pausar   P  rota   M  menu",
        ]:
            y = self.text(line, x, y, GRAY if line != "TECLAS" else WHITE)

    def draw_menu(self):
        self.screen.fill(BG)
        cx = (self.W + PANEL) // 2
        s = self.big.render("PAC-MAN V2 (COM ANTIFEROMONIO)", True, YELLOW)
        self.screen.blit(s, (cx - s.get_width() / 2, 100))
        items = [
            ("1", "Manual", "jogue com as setas"),
            ("2", "ACO classico + antiferomonio", "desvia das redondezas dos fantasmas"),
            ("3", "MsAACO + antiferomonio", "ACO do artigo + desvio largo dos fantasmas"),
            ("4", "Comparacao (1 -> 2 -> 3)", "jogue e veja ACO classico e MsAACO em seguida"),
        ]
        y = 200
        for k, name, desc in items:
            s = self.mid.render(f"[{k}] {name}", True, CYAN)
            self.screen.blit(s, (cx - 300, y))
            self.text(desc, cx - 300 + 20, y + 28, GRAY)
            y += 72
        self.text("ESC sai", cx - 30, self.H - 40, GRAY)

    def draw(self):
        if self.state == "menu":
            self.draw_menu()
        else:
            self.draw_world()
            self.draw_panel()
            if self.state == "planning":
                dots = "." * (1 + (self.pg.time.get_ticks() // 400) % 3)
                s = self.big.render("Formigas calculando" + dots, True, ORANGE)
                self.screen.blit(s, (self.W / 2 - s.get_width() / 2, self.H / 2 - 20))
            elif self.state == "gameover":
                s = self.big.render("GAME OVER!", True, RED)
                self.screen.blit(s, (self.W / 2 - s.get_width() / 2, self.H / 2 - 20))
                s2 = self.font.render("R repetir  |  N novos pontos  |  M menu", True, WHITE)
                self.screen.blit(s2, (self.W / 2 - s2.get_width() / 2, self.H / 2 + 20))
            elif self.state == "done":
                s = self.big.render("CONCLUIDO!", True, GREEN)
                self.screen.blit(s, (self.W / 2 - s.get_width() / 2, self.H / 2 - 20))
                s2 = self.font.render("R repetir  |  N novos pontos  |  M menu", True, WHITE)
                self.screen.blit(s2, (self.W / 2 - s2.get_width() / 2, self.H / 2 + 20))
        self.pg.display.flip()

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for ev in self.pg.event.get():
                running = self.handle(ev) and running
            self.update(dt)
            self.draw()
        self.pg.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--benchmark", type=int, default=0, help="N rodadas sem janela")
    ap.add_argument("--compare", action="store_true", help="inicia direto na comparacao Manual -> ACO -> MsAACO")
    ap.add_argument("--no-diagonal", action="store_true", help="so 4 direcoes")
    ap.add_argument("--ants", type=int, default=50)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--anti-weight", type=float, default=120.0)
    ap.add_argument("--anti-radius", type=float, default=3.2)
    args = ap.parse_args()
    grid = Grid(MAP, diagonal=not args.no_diagonal)
    params = ACOParams(
        M=args.ants,
        K=args.iters,
        anti_weight=args.anti_weight,
        anti_radius=args.anti_radius,
    )
    seed = args.seed if args.seed is not None else random.randrange(1 << 30)
    if args.benchmark:
        benchmark(grid, args.benchmark, params, seed)
        return
    Game(grid, params, seed, start_compare=args.compare).run()


if __name__ == "__main__":
    main()