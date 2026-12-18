import numpy as np
from environment import SnakeEnv
from q_learning import QLearning
import matplotlib.pyplot as plt
from evaluate_agents import evaluate

class SARSA(QLearning):
    def sarsa_update(self, s, a, r, s_prime, a_prime, done):
        if not done:
            self.Q[s][a] += self.alpha * (r + self.gamma * self.Q[s_prime][a_prime] - self.Q[s][a])
        else:
            self.Q[s][a] += self.alpha * (r - self.Q[s][a])

    def run(self, num_episodes):
        score = []
        longest_ep = 0
        current_ep = 0
        eval_mean = []
        eval_max = []
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            epsilon = 1.0 - min(1.0, episode / (num_episodes * .5)) * .99
            a = self.behavior_policy(s, epsilon)
            over = False
            while not over:
                s_prime, r, terminated, truncated, _ = self.env.step(a)
                s_prime = tuple(s_prime)
                a_prime = self.behavior_policy(s_prime, epsilon)
                self.sarsa_update(s, a, r, s_prime, a_prime, terminated or truncated)
                over = terminated or truncated
                current_ep += 1
                s, a = s_prime, a_prime
            if current_ep > longest_ep:
                longest_ep = current_ep
            score.append(self.env.score)
            current_ep = 0
            if (episode + 1) % 1000 == 0:
                mean, max = evaluate(agent=self, num_episodes=100)
                eval_mean.append(mean)
                eval_max.append(max)
        best_reward = np.max(score)
        return score, best_reward, longest_ep, eval_mean, eval_max

if __name__ == "__main__":
    import pandas as pd

    def moving_average(data, window=1000):
        return pd.Series(data).rolling(
            window=window,
            min_periods=1
        ).mean().to_numpy()
    env = SnakeEnv(size=10)
    eval_plot = []
    score_ma = []
    for alpha in [0.001, 0.01, 0.1]:
        env.reset(seed=0)
        agent = SARSA(env=env,alpha=alpha, gamma=0.99)
        score, best_reward, longest_ep, eval_mean, eval_max = agent.run(num_episodes=200000)

        print("Alpha:", alpha)
        print("Mean score (last 1000 episodes):", np.mean(score[-1000:]))
        print("Best return:", best_reward)
        print("Longest episode:", longest_ep)
        score_ma.append(moving_average(score))
        eval_plot.append(eval_mean)
    
    plt.axhline(y=27.13, color="red", label="A*")
    plt.axhline(y=18.78, color="purple", label="Greedy")
    plt.axhline(y=.15, color="black", linestyle="--", label="Random")
    plt.plot(score_ma[2], label="SARSA (α=0.1)", color="green")
    plt.plot(score_ma[1], label="SARSA (α=0.01)", color="orange")
    plt.plot(score_ma[0], label="SARSA (α=0.001)", color="blue")
    plt.title("SARSA Training Scores over Episodes")
    plt.xlabel("Episodes")
    plt.ylabel("Score")
    plt.legend(loc="center left", fontsize="small")
    plt.show()
    
    plt.axhline(y=27.13, color="red", label="A*")
    plt.axhline(y=18.78, color="purple", label="Greedy")
    plt.axhline(y=.15, color="black", linestyle="--", label="Random")
    plt.plot(eval_plot[2], label="SARSA (α=0.1)", color="green")
    plt.plot(eval_plot[1], label="SARSA (α=0.01)", color="orange")
    plt.plot(eval_plot[0], label="SARSA (α=0.001)", color="blue")
    plt.title("SARSA Evaluation Scores over Training")
    plt.xlabel("Episodes")
    plt.ylabel("Mean Eval Score")
    plt.legend(loc="lower right", fontsize="small")
    plt.show()