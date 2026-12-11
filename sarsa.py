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
        rewards = np.zeros(num_episodes)
        longest_ep = 0
        current_ep = 0
        for episode in range(num_episodes):
            s, _ = self.env.reset()
            s = tuple(s)
            a = self.behavior_policy(s)
            over = False
            while not over:
                s_prime, r, terminated, truncated, info = self.env.step(a)
                s_prime = tuple(s_prime)
                a_prime = self.behavior_policy(s_prime)
                self.sarsa_update(s, a, r, s_prime, a_prime, terminated or truncated)
                rewards[episode] += r
                over = terminated or truncated
                current_ep += 1
                s, a = s_prime, a_prime
            if current_ep > longest_ep:
                longest_ep = current_ep
            current_ep = 0
        best_reward = np.max(rewards)
        return rewards, best_reward, longest_ep

if __name__ == "__main__":
    env = SnakeEnv(size=10)
    for alpha in [0.001, 0.01, 0.1]:
        env.reset(seed=0)
        agent = SARSA(env=env,alpha=alpha,epsilon=0.1,gamma=0.99)
        rewards, best_reward, longest_ep = agent.run(num_episodes=200000)

        print("Alpha:", alpha)
        print("Mean return:", np.mean(rewards))
        print("Best return:", best_reward)
        print("Longest episode:", longest_ep)
        print("Number of visited observations:", len(agent.Q))