import numpy as np
from environment import SnakeEnv
from collections import defaultdict
import random
from utils import render

class QLearning:
    def __init__(self, env: SnakeEnv, alpha: float, gamma: float):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.Q = defaultdict(lambda: np.zeros(env.action_space.n))

    def behavior_policy(self, state, epsilon: float) -> int:
        if self.env.np_random.random() < epsilon:
            return self.env.np_random.integers(self.env.action_space.n)
        else:
            return np.argmax(self.Q[state])

    def update(self, s, a: int, r: float, s_prime, done: bool):
        if not done:
            self.Q[s][a] += self.alpha * (r + self.gamma * np.max(self.Q[s_prime]) - self.Q[s][a])
        else:
            self.Q[s][a] += self.alpha * (r - self.Q[s][a])

    def run(self, num_episodes: int) -> np.ndarray:
        score = []
        longest_ep = 0
        current_ep = 0
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            epsilon = 1.0 - min(1.0, episode / 100000) * 0.99
            over = False
            while not over:
                a = self.behavior_policy(s, epsilon)
                s_prime, r, terminated, truncated, _ = self.env.step(a)
                s_prime = tuple(s_prime)
                self.update(s, a, r, s_prime, terminated or truncated)
                over = terminated or truncated
                current_ep += 1
                s = s_prime
            if current_ep > longest_ep:
                longest_ep = current_ep
            score.append(self.env.score)
            current_ep = 0
        best_score = np.max(score)
        return score, best_score, longest_ep
    
if __name__ == "__main__":
    env = SnakeEnv(size=10)
    env.reset(seed=0)
    for alpha in [0.001, 0.01, 0.1]:
        agent = QLearning(env=env,alpha=alpha,gamma=0.99)
        score, best_score, longest_ep = agent.run(num_episodes=200000)
        

        print("Alpha:", alpha)
        print("Mean score:", np.mean(score[-1000:]))
        print("Best return:", best_score)
        print("Longest episode:", longest_ep)
        
        #obs, _ = env.reset()
        #render(env)
        #terminated, truncated = False, False
        #while not (terminated or truncated):
        #    obs, r, terminated, truncated, _ = env.step(agent.behavior_policy(tuple(obs), epsilon=0.0))
        #    render(env)