from environment import SnakeEnv
import numpy as np

def evaluate(agent, num_episodes: int, seed: int = 1000) -> tuple:
    env = SnakeEnv(size=10)
    score = []
    for episode in range(num_episodes):
        s, _ = env.reset(seed=seed + episode)
        s = tuple(s)
        over = False
        while not over:
            a = agent.Q[s].argmax()
            s_prime, r, terminated, truncated, _ = env.step(a)
            s_prime = tuple(s_prime)
            over = terminated or truncated
            s = s_prime
        score.append(env.score)
    env.close()
    return np.mean(score), np.max(score)