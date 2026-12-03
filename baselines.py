import heapq

import numpy as np
from environment import SnakeEnv

OBS_HEADING = [SnakeEnv.UP, SnakeEnv.DOWN, SnakeEnv.LEFT, SnakeEnv.RIGHT]
FOOD_BIT = {SnakeEnv.UP: 7, SnakeEnv.DOWN: 8, SnakeEnv.LEFT: 9, SnakeEnv.RIGHT: 10}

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
    

def astar_search(start, goal, blocked, size):
    """Return a list of cells from start to goal, or None if there's no path."""
    pass

def astar_policy(obs, env):
    """Plans with the full state: env.snake, env.food, env.direction."""
    parent_process