import numpy as np
from environment import SnakeEnv
from collections import defaultdict
import random
from utils import render
import matplotlib.pyplot as plt
from evaluate_agents import evaluate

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
            error = r + self.gamma * np.max(self.Q[s_prime]) - self.Q[s][a]
        else:
            error = r - self.Q[s][a]
        self.Q[s][a] += self.alpha * error

    def run(self, num_episodes: int) -> np.ndarray:
        score = []
        longest_ep = 0
        current_ep = 0
        eval_mean = []
        eval_max = []
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            epsilon = 1.0 - min(1.0, episode / (num_episodes * .5)) * .99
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
            if (episode + 1) % 1000 == 0:
                mean, max = evaluate(agent=self, num_episodes=100)
                eval_mean.append(mean)
                eval_max.append(max)
        best_score = np.max(score)
        return score, best_score, longest_ep, eval_mean, eval_max
    
if __name__ == "__main__":
    import pandas as pd

    def moving_average(data, window=1000):
        return pd.Series(data).rolling(
            window=window,
            min_periods=1
        ).mean().to_numpy()
    env = SnakeEnv(size=10)
    env.reset(seed=0)
    score_ma = []
    eval_plot = []
    for alpha in [0.001, 0.01, 0.1]:
        agent = QLearning(env=env,alpha=alpha,gamma=0.99)
        score, best_score, longest_ep, eval_mean, eval_max = agent.run(num_episodes=200000)

        print("Alpha:", alpha)
        print("Mean training score:", np.mean(score[-1000:]))
        print("Best return:", best_score)
        print("Longest episode:", longest_ep)
        print("Mean eval score: ", np.mean(eval_mean))
        print("Max eval score: ", np.max(eval_max))
        score_ma.append(moving_average(score))
        eval_plot.append(eval_mean)
        
    plt.axhline(y=27.13, color="red", label="A*")
    plt.axhline(y=18.78, color="purple", label="Greedy")
    plt.axhline(y=.15, color="black", linestyle="--", label="Random")
    plt.plot(score_ma[2], label="Q-Learning (α=0.1)", color="green")
    plt.plot(score_ma[1], label="Q-Learning (α=0.01)", color="orange")
    plt.plot(score_ma[0], label="Q-Learning (α=0.001)", color="blue")
    plt.title("Q-Learning Training Scores over Episodes")
    plt.xlabel("Episodes")
    plt.ylabel("Score")
    plt.legend(loc="center left", fontsize="small")
    plt.show()
    
    plt.axhline(y=27.13, color="red", label="A*")
    plt.axhline(y=18.78, color="purple", label="Greedy")
    plt.axhline(y=.15, color="black", linestyle="--", label="Random")
    plt.plot(eval_plot[2], label="Q-Learning (α=0.1)", color="green")
    plt.plot(eval_plot[1], label="Q-Learning (α=0.01)", color="orange")
    plt.plot(eval_plot[0], label="Q-Learning (α=0.001)", color="blue")
    plt.title("Q-Learning Evaluation Scores over Training")
    plt.xlabel("Episodes")
    plt.ylabel("Mean Eval Score")
    plt.legend(loc="lower right", fontsize="small")
    plt.show()
        #obs, _ = env.reset()
        #render(env)
        #terminated, truncated = False, False
        #while not (terminated or truncated):
        #    obs, r, terminated, truncated, _ = env.step(agent.behavior_policy(tuple(obs), epsilon=0.0))
        #    render(env)