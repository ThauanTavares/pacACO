#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pac-Man bioinspirado: ACO classico vs MsAACO (Cui et al., 2024) - SEM antiferomonio
=====================================================================================
Fantasmas bloqueados como obstaculos rigidos no grafo de navegacao.
"""
import argparse
import heapq
import math
import random
import threading
import time
from dataclasses import dataclass
from itertools import combinations, permutations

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

FIXED_GHOSTS_XY = [(10, 2), (19, 2), (19, 9), (18, 14)]
FIXED_TARGETS_XY = [(14, 19), (18, 6), (19, 11)]

SQRT2 = math.sqrt(2.0)
DIRS8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
NAMES = ["P", "A", "B", "C"]
GHOST_COLORS = [
    (255, 65, 65),
    (255, 184, 255),
    (0, 255, 255),
    (255, 184, 82),
]


class Cancelled(Exception):
    pass


class Grid:
    def __init__(self, rows, diagonal=True, blocked_xy=None):
        self.h = len(rows)
        self.w = len(rows[0])
        assert all(len(r) == self.w for r in rows), "mapa com linhas de tamanhos diferentes"
        self.wall = [[c == "#" for c in r] for r in rows]
        self.blocked = set(blocked_xy or [])
        self.diagonal = diagonal
        self.n = self.w * self.h
        self.xy = [(i % self.w, i // self.w) for i in range(self.n)]
        self.free_nodes = [i for i in range(self.n) if not self.is_blocked(*self.xy[i])]
        self.nbrs = [[] for _ in range(self.n)]
        for i in self.free_nodes:
            x, y = self.xy[i]
            for dx, dy in DIRS8:
                if dx and dy and not diagonal:
                    continue
                nx, ny = x + dx, y + dy
                if self.is_blocked(nx, ny):
                    continue
                if dx and dy and (self.is_blocked(nx, y) or self.is_blocked(x, ny)):
                    continue
                self.nbrs[i].append((ny * self.w + nx, SQRT2 if dx and dy else 1.0, dx, dy))

    def inside(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h

    def is_wall(self, x, y):
        return (not self.inside(x, y)) or self.wall[y][x]

    def is_blocked(self, x, y):
        return self.is_wall(x, y) or ((x, y) in self.blocked)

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


@dataclass
class ACOParams:
    M: int = 50
    K: int = 100
    alpha: float = 1.0
    beta: float = 7.0
    rho: float = 0.2
    Q: float = 1.0
    a: float = 1.0
    wh_max: float = 0.9
    wh_min: float = 0.2
    k: float = 2.0
    q0_init: float = 0.5
    z: float = 400.0


def astar(grid, S, T, stop=None):
    xy = grid.xy
    openh = [(math.dist(xy[S], xy[T]), 0.0, S)]
    g = {S: 0.0}
    prev = {}
    while openh:
        if stop and stop():
            raise Cancelled()
        _, gc, u = heapq.heappop(openh)
        if u == T:
            path = [u]
            while u in prev:
                u = prev[u]
                path.append(u)
            path.reverse()
            return dict(path=path, length=gc, turns=count_turns(grid, path), best_iter=0,
                        history=[], fallback=False, ok_rate=1.0)
        if gc > g.get(u, math.inf):
            continue
        for v, c, _, _ in grid.nbrs[u]:
            ng = gc + c
            if ng < g.get(v, math.inf):
                g[v] = ng
                prev[v] = u
                heapq.heappush(openh, (ng + math.dist(xy[v], xy[T]), ng, v))
    raise ValueError("sem caminho")


def run_aco(grid, S, T, mode, p, rng, stop=None, on_iter=None):
    ms = mode == "ms"
    nbrs, xy, n = grid.nbrs, grid.xy, grid.n
    free = grid.free_nodes
    dST = math.dist(xy[S], xy[T])
    k0 = 0.7 * p.K

    tau = [0.0] * n
    dist_to_t = [0.0] * n
    dist_from_s = [0.0] * n
    if ms:
        for i in free:
            dSi = math.dist(xy[S], xy[i])
            diT = math.dist(xy[i], xy[T])
            dist_from_s[i] = dSi
            dist_to_t[i] = diT
            tau[i] = dST / (dSi + diT) if (dSi + diT) > 0 else 1.0
    else:
        for i in free:
            tau[i] = 1.0
    classic_w = {1.0: 1.0, SQRT2: SQRT2 ** -p.beta}

    best_path, best_len, best_turns, best_iter = None, math.inf, 0, 0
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
            length, turns, pd, reached = 0.0, 0, None, False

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
                    has_blocked_ahead = any(
                        grid.is_blocked(xc + dx, yc + dy)
                        for dx, dy in DIRS8
                        if (dx_goal * dx + dy_goal * dy) > 0
                    )
                    if not has_blocked_ahead:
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
                        ws.append(ta[j] * eta_j)
                else:
                    ws = [ta[e[0]] * classic_w[e[1]] for e in cand]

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
                seen[j] = 1
                path.append(j)
                cur = j

            if ant_idx < 8:
                sample_paths.append(path)
            if reached:
                good.append((path, length))
                better = length < best_len - 1e-9
                tie = abs(length - best_len) <= 1e-9 and turns < best_turns
                if better or tie:
                    best_path, best_len, best_turns, best_iter = path, length, turns, it

        ok_total += len(good)

        keep = 1.0 - p.rho
        for i in free:
            tau[i] *= keep
        for path, L in good:
            d = p.Q / max(L, 1e-6)
            for node in path:
                tau[node] += d
        if ms and best_path is not None:
            denom = max((1.0 - p.rho) * best_len, 1e-6)
            tmax = (100 + 200 * (1 - p.rho)) / denom
            tmin = tmax / p.z
            for i in free:
                tau[i] = min(max(tau[i], tmin), tmax)

        history.append(best_len if best_path is not None else None)
        if on_iter and (it % 4 == 0 or it == p.K):
            on_iter(it, p.K, tau, sample_paths, best_path)

    if best_path is None:
        res = astar(grid, S, T, stop=stop)
        res["fallback"] = True
        return res
    return dict(path=best_path, length=best_len, turns=best_turns, best_iter=best_iter,
                history=history, fallback=False, ok_rate=ok_total / (p.K * p.M))


def plan_route(grid, start, targets, solver, progress=None):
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

    best = None
    for perm in permutations(range(1, len(nodes))):
        order = [0] + list(perm)
        route = [nodes[0]]
        for a, b in zip(order, order[1:]):
            route += leg_path(a, b)[1:]
        L, T_ = path_length(grid, route), count_turns(grid, route)
        key = (round(L, 6), T_)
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


def get_fixed_targets(grid):
    return [grid.idx(x, y) for x, y in FIXED_TARGETS_XY]


class PlannerJob:
    def __init__(self, grid, start_cell, targets, mode, params, seed):
        self.grid = grid
        self.start_cell = start_cell
        self.targets = targets
        self.mode = mode
        self.params = params
        self.seed = seed
        self._cancel_event = threading.Event()
        self._lock = threading.Lock()
        self.done = False
        self.result = None
        self._status = (0, 6, 0, params.K, None, [], None)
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
                def on_iter(it, total_it, tau, sample_paths, best_path):
                    max_t = max((tau[idx] for idx in self.grid.free_nodes), default=1.0)
                    norm_tau = {idx: (tau[idx] / max_t if max_t > 0 else 0.0) for idx in self.grid.free_nodes}
                    ant_heads = [p[-1] for p in sample_paths if p]
                    with self._lock:
                        self._status = (leg_idx, total_legs, it, total_it, norm_tau, ant_heads, best_path)

                return run_aco(
                    self.grid, a, b, self.mode, self.params, rng,
                    stop=self._cancel_event.is_set,
                    on_iter=on_iter
                )

            def on_progress(k, total):
                with self._lock:
                    self._status = (k, total, 0, self.params.K, None, [], None)

            self.result = plan_route(self.grid, self.start_cell, self.targets, solver, on_progress)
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


def print_comparison_table(metrics_list):
    if not metrics_list:
        return
    print("\n=== COMPARACAO (FIXO2 - SEM ANTIFEROMONIO) ===")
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
        pygame.display.set_caption("Pac-Man Fixo2 (Sem Antiferomonio)")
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
        self.targets = get_fixed_targets(self.grid)
        self.ghosts = []
        self.spawn_fixed_ghosts()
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
            self.start_round("compare")

    def spawn_fixed_ghosts(self):
        self.ghosts = [
            FixedGhost(self.grid.idx(x, y), color)
            for (x, y), color in zip(FIXED_GHOSTS_XY, GHOST_COLORS)
        ]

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
            self.planner = PlannerJob(
                self.grid, self.start_idx, self.targets, algo_mode, self.params,
                self.rng.randrange(1 << 30)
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

    def start_round(self, mode):
        if self.planner is not None and not self.planner.done:
            self.planner.cancel()
        self.targets = get_fixed_targets(self.grid)
        self.spawn_fixed_ghosts()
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
        hit_dist = CELL * 0.45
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
                self.start_round(m)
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
            self.start_round(mode_map[k])
        elif k in (pg.K_r, pg.K_n):
            self.start_round(self.mode)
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

    def draw_ants_calculating(self):
        if self.state != "planning" or self.planner is None:
            return
        pg = self.pg
        _, _, _, _, norm_tau, ant_heads, best_path = self.planner.status
        overlay = pg.Surface((self.W, self.H), pg.SRCALPHA)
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
            pg.draw.circle(self.screen, GREEN, (cx, cy), CELL * 0.24 * pulse)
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
        y = self.text("PAC-MAN FIXO2 (SEM ANTI)", x, 12, YELLOW, self.mid)
        y = self.text(f"Modo: {MODE_NAMES.get(self.mode, '-')}", x, y + 4, CYAN)
        if self.current_step_label:
            y = self.text(f"Etapa atual: {self.current_step_label}", x, y, WHITE)
        y = self.text(f"Pontos comidos: {len(self.eaten)}/3  Passos: {self.steps}", x, y, GREEN)
        y = self.text(f"Velocidade: {self.speed:.0f} cel/s" + ("   [PAUSADO]" if self.paused else ""), x, y)
        y += 6

        if self.state == "planning" and self.planner is not None:
            k, t, it, total_it, _, _, _ = self.planner.status
            y = self.text("Formigas calculando...", x, y, ORANGE, self.mid)
            y = self.text(f"Trecho {min(k + 1, t)}/{t}   Iter: {it}/{total_it}", x, y, ORANGE)
        elif self.result:
            r = self.result
            ordem = " -> ".join(["P"] + [NAMES[i] for i in r["order"]])
            y = self.text("ROTA PLANEJADA", x, y, GREEN, self.mid)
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

        y = self.H - 190
        for line in ["TECLAS", "setas/WASD  mover (manual)", "1/2/3/4  modo (4 = sequencial)",
                     "R  repetir cenario fixo", "SPACE  pausar   +/-  velocidade",
                     "P  mostrar/ocultar rota", "M/ESC  menu"]:
            y = self.text(line, x, y, GRAY if line != "TECLAS" else WHITE)

    def draw_menu(self):
        self.screen.fill(BG)
        cx = (self.W + PANEL) // 2
        s = self.big.render("PAC-MAN FIXO2 (SEM ANTI)", True, YELLOW)
        self.screen.blit(s, (cx - s.get_width() / 2, 100))
        items = [
            ("1", "Manual", "jogue com as setas"),
            ("2", "ACO classico", "desvia dos fantasmas sem antiferomonio"),
            ("3", "MsAACO", "ACO do artigo (Cui et al., 2024)"),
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
                s2 = self.font.render("R repetir  |  M menu", True, WHITE)
                self.screen.blit(s2, (self.W / 2 - s2.get_width() / 2, self.H / 2 + 20))
            elif self.state == "done":
                s = self.big.render("CONCLUIDO!", True, GREEN)
                self.screen.blit(s, (self.W / 2 - s.get_width() / 2, self.H / 2 - 20))
                s2 = self.font.render("R repetir  |  M menu", True, WHITE)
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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-diagonal", action="store_true")
    ap.add_argument("--ants", type=int, default=50)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()
    grid = Grid(MAP, diagonal=not args.no_diagonal, blocked_xy=FIXED_GHOSTS_XY)
    params = ACOParams(M=args.ants, K=args.iters)
    Game(grid, params, args.seed, start_compare=args.compare).run()


if __name__ == "__main__":
    main()