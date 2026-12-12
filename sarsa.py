import numpy as np
from environment import SnakeEnv
from q_learning import QLearning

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
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            epsilon = 1.0 - min(1.0, episode / 100000) * 0.99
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
        best_reward = np.max(score)
        return score, best_reward, longest_ep

if __name__ == "__main__":
    env = SnakeEnv(size=10)
    for alpha in [0.001, 0.01, 0.1]:
        env.reset(seed=0)
        agent = SARSA(env=env,alpha=alpha, gamma=0.99)
        score, best_reward, longest_ep = agent.run(num_episodes=20000)

        print("Alpha:", alpha)
        print("Mean score (last 1000 episodes):", np.mean(score[-1000:]))
        print("Best return:", best_reward)
        print("Longest episode:", longest_ep)
        print("Number of visited observations:", len(agent.Q))