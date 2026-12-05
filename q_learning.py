import numpy as np
from environment import SnakeEnv
from collections import defaultdict
import random

class QLearning:
    def __init__(self, env: SnakeEnv, alpha: float, epsilon: float, gamma: float):
        self.env = env
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.Q = defaultdict(lambda: np.zeros(env.action_space.n))

    def behavior_policy(self, state) -> int:
        if self.env.np_random.random() < self.epsilon:
            return self.env.np_random.integers(self.env.action_space.n)
        else:
            return np.argmax(self.Q[state])

    def update(self, s, a: int, r: float, s_prime, done: bool):
        if not done:
            self.Q[s][a] += self.alpha * (r + self.gamma * np.max(self.Q[s_prime]) - self.Q[s][a])
        else:
            self.Q[s][a] += self.alpha * (r - self.Q[s][a])

    def run(self, num_episodes: int) -> np.ndarray:
        rewards = np.zeros(num_episodes)
        longest_ep = 0
        current_ep = 0
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            over = False
            while not over:
                a = self.behavior_policy(s)
                s_prime, r, terminated, truncated, _ = self.env.step(a)
                s_prime = tuple(s_prime)
                self.update(s, a, r, s_prime, terminated or truncated)
                rewards[episode] += r
                over = terminated or truncated
                current_ep += 1
                s = s_prime
            if current_ep > longest_ep:
                longest_ep = current_ep
            current_ep = 0
        best_reward = np.max(rewards)
        return rewards, best_reward, longest_ep
    
if __name__ == "__main__":
    env = SnakeEnv(size=10)
    env.reset(seed=0)
    for alpha in [0.001, 0.01, 0.1]:
        agent = QLearning(env=env,alpha=alpha,epsilon=0.1,gamma=0.99)
        rewards, best_reward, longest_ep = agent.run(num_episodes=200000)

        print("Alpha:", alpha)
        print("Mean return:", np.mean(rewards))
        print("Best return:", best_reward)
        print("Longest episode:", longest_ep)
        print("Number of visited observations:", len(agent.Q))