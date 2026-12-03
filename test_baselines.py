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