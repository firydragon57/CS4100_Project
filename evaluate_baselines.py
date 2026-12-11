import matplotlib.pyplot as plt
import numpy as np
from baselines import astar_policy, greedy_policy, random_policy
from environment import SnakeEnv
from utils import run_episode

POLICIES = [random_policy, greedy_policy, astar_policy]

def evaluate(policy, seeds, show=False):
    env = SnakeEnv()
    scores, lengths = [], []
    for seed in seeds:
        score, length = run_episode(env, policy, seed, show=show)
        scores.append(score)
        lengths.append(length)
    return np.array(scores), np.array(lengths)

def plot_policy(scores):
    plt.hist(scores, bins=range(scores.max() + 2))
    plt.xlabel("score")
    plt.ylabel("episodes")
    plt.title("Random policy, 100 episodes")
    plt.show()

if __name__ == "__main__":
    for policy in POLICIES:
        scores, lengths = evaluate(policy, range(200), show=False)
    
        plot_policy(scores)
    
        print(f"Best Score: {max(scores)}, Longest Length: {max(lengths)}, Average Length: {lengths.mean()}, Average Score: {scores.mean()}, STD: {scores.std():.4}")