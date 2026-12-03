from calendar import c
import heapq

import numpy as np
from environment import SnakeEnv

OBS_HEADING = [SnakeEnv.UP, SnakeEnv.DOWN, SnakeEnv.LEFT, SnakeEnv.RIGHT]

FOOD_BIT = {SnakeEnv.UP: 7, SnakeEnv.DOWN: 8, SnakeEnv.LEFT: 9, SnakeEnv.RIGHT: 10}

DELTA_TO_DIR = {(-1, 0): SnakeEnv.UP, (0, 1): SnakeEnv.RIGHT, (1, 0): SnakeEnv.DOWN, (0, -1): SnakeEnv.LEFT}

def abs_to_action(heading, desired_dir):
    """Return the action (0/1/2) that turns heading into desired_dir. Return None if desired_dir is a reversal."""
    if desired_dir == heading:
        return 0
    if desired_dir == (heading + 1) % 4:
        return 1
    if desired_dir == (heading - 1) % 4:
        return 2
    return None

def action_to_dir(heading, action):
    if action == 0:
        return heading
    if action == 1:
        return (heading + 1) % 4
    return (heading - 1) % 4      # action 2

def random_policy(obs, env):
    return env.action_space.sample()

def greedy_policy(obs, env):
    """One-step greedy. Uses only the 11-bit obs"""
    heading = OBS_HEADING[np.argmax(obs[3:7])]
    safe = [a for a in range(3) if obs[a] == 0]
    towards = [a for a in safe if obs[FOOD_BIT[action_to_dir(heading, a)]] == 1]

    if towards:
        return towards[0]
    if safe:
        return safe[0]
    return 0

def manhattan(a, b):
    """Manhattan distance between cells"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def neighbors(cell, blocked, size):
    """Adjacent cells of 'cell' that are inside the grid and not blocked"""
    r, c = cell
    deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    candidates = [(r + dr, c + dc) for dr, dc in deltas]
    return [(nr, nc) for nr, nc in candidates if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in blocked]
    
def reconstruct_path(parent, goal):
    """Follow parent links from goal back to start; return the path start -> goal."""
    path = []
    cell = goal
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return path[::-1]

def astar_search(start, goal, blocked, size):
    """Return a list of cells from start to goal, or None if there's no path."""
    frontier = [(manhattan(start, goal), 0, start)]
    best_g = {start: 0}
    parent = {start: None}

    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell == goal:
            return reconstruct_path(parent, goal)
        if g > best_g[cell]:
            continue
        for nxt in neighbors(cell, blocked, size):
            new_g = g + 1
            if nxt not in best_g or new_g < best_g[nxt]:
                best_g[nxt] = new_g
                parent[nxt] = cell
                heapq.heappush(frontier, (new_g + manhattan(nxt, goal), new_g, nxt))

    return None

def astar_policy(obs, env):
    """Plans with the full state: env.snake, env.food, env.direction."""
    head = env.snake[0]
    blocked = set(env.snake[:-1])
    path = astar_search(head, env.food, blocked, env.size)

    if path is None:
        return greedy_policy(obs, env)

    next_cell = path[1]
    delta = (next_cell[0] - head[0], next_cell[1] - head[1])
    return abs_to_action(env.direction, DELTA_TO_DIR[delta])