import numpy as np
import gymnasium as gym
from gymnasium import spaces

class SnakeEnv(gym.Env):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    def __init__(self, size=10, max_steps=1000):
        super().__init__()

        self.size = size
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.MultiBinary(11)
        self.directions = {self.UP: (-1, 0), self.RIGHT: (0, 1), self.DOWN: (1, 0), self.LEFT: (0, -1)}
        
    def reset(self, *, seed: int | None=None, options: dict | None=None):
        super().reset(seed=seed)

        center = self.size // 2

        self.snake = [
            (center, 2),
            (center, 1),
            (center, 0)
        ]

        self.direction = self.RIGHT
        self.score = 0
        self.steps = 0
        self.food = self.place_food()

        return self.get_obs(), {}
    
    def place_food(self):
        all_cells = {
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
        }

        empty_cells = list(all_cells - set(self.snake))

        if not empty_cells:
            return None

        return empty_cells[self.np_random.integers(len(empty_cells))]
    
    def next_position(self, direction):
        r, c = self.snake[0]
        dr, dc = self.directions[direction]
        return (r + dr, c + dc)
    
    def is_collision(self, position):
        r, c = position
        if r < 0 or r >= self.size:
            return True
        if c < 0 or c >= self.size:
            return True
        #exclude tail as it will move away
        if position in self.snake[:-1]:
            return True
        return False
    
    def get_obs(self):
        head_r, head_c = self.snake[0]

        straight = self.direction
        right = (self.direction + 1) % 4
        left = (self.direction - 1) % 4

        danger_straight = self.is_collision(self.next_position(straight))
        danger_right = self.is_collision(self.next_position(right))
        danger_left = self.is_collision(self.next_position(left))

        moving_up = self.direction == 0
        moving_right = self.direction == 1
        moving_down = self.direction == 2
        moving_left = self.direction == 3

        food_up = False
        food_down = False
        food_left = False
        food_right = False

        if self.food is not None:
            food_r, food_c = self.food
            food_up = food_r < head_r
            food_down = food_r > head_r
            food_left = food_c < head_c
            food_right = food_c > head_c

        return np.array([
            danger_straight,
            danger_right,
            danger_left,
            moving_up,
            moving_down,
            moving_left,
            moving_right,
            food_up,
            food_down,
            food_left,
            food_right
        ], dtype=np.int8)
        
    def step(self, action):
        self.steps += 1
        
        # no change for action 0, keeps direction
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4
        new_head = self.next_position(self.direction)

        # check collision
        if self.is_collision(new_head):
            return self.get_obs(), -2.0, True, False, {"score": self.score}

        # Move the head
        self.snake.insert(0, new_head)

        reward = 0.0
        terminated = False

        if new_head == self.food:
            # snake grows
            reward = 1.0
            self.score += 1
            self.food = self.place_food()

            # game won
            if self.food is None:
                terminated = True

        else:
            # remove tail
            self.snake.pop()

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        return (
            self.get_obs(),
            reward,
            terminated,
            truncated,
            {"score": self.score}
        )