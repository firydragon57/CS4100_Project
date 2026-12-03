from baselines import *
from environment import SnakeEnv


def test_abs_to_action_roundtrip():
    for h in range(4):
        for a, d in [(0, h), (1, (h + 1) % 4), (2, (h - 1) % 4)]:
            assert abs_to_action(h, d) == a
        assert abs_to_action(h, (h + 2) % 4) is None

def test_greedy_goes_straight_to_food():
    env = SnakeEnv(size=5)
    env.reset(seed=0)
    env.snake = [(2, 2), (2, 1), (2, 0)]
    env.direction = SnakeEnv.RIGHT
    env.food = (2, 4)                    # directly ahead
    obs = env.get_obs()
    assert greedy_policy(obs, env) == 0

def test_astar_avoids_dead_end_that_greedy_enters():
    # 5x5 board (H = head, o = body, T = tail, F = food, * = dead-end pocket)
    #   row 0:  .  .  .  .  F
    #   row 1:  o  o  o  .  .
    #   row 2:  o  *  o  T  .
    #   row 3:  o  H  .  .  .
    #   row 4:  o  o  .  .  .
    env = SnakeEnv(size=5)
    env.reset(seed=0)
    env.snake = [(3, 1), (4, 1), (4, 0), (3, 0), (2, 0),
                 (1, 0), (1, 1), (1, 2), (2, 2), (2, 3)]
    env.direction = SnakeEnv.UP
    env.food = (0, 4)
    obs = env.get_obs()

    assert greedy_policy(obs, env) == 0   # straight up, into the pocket
    assert astar_policy(obs, env) == 1    # turn right, toward the open side