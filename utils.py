import time

from environment import SnakeEnv


def render(env: SnakeEnv):
    grid = [["."] * env.size for _ in range(env.size)]
    for r, c in env.snake[1:]:
        grid[r][c] = "o"
    if env.food is not None:
        grid[env.food[0]][env.food[1]] = "F"
    hr, hc = env.snake[0]
    grid[hr][hc] = "H"
    print("\n".join(" ".join(row) for row in grid) + "\n")

def run_episode(env, policy, seed, show=False, delay=0.15):
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    if show:
        render(env)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(policy(obs, env))
        if show:
            render(env)
            time.sleep(delay)
    return info["score"], env.steps