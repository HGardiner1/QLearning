# env.py
import numpy as np
from constants import START_REWARD, EMPTY_REWARD, WALL_REWARD, GOAL_REWARD

ACTIONS = [(0,-1), (0,1), (-1,0), (1,0)]  # LEFT, RIGHT, UP, DOWN

class GridWorld:
    def __init__(self, grid):
        self.grid = np.array(grid)
        self.h, self.w = self.grid.shape
        self.start = (0, 0)
        self.goal = tuple(np.argwhere(self.grid == GOAL_REWARD)[0][::-1])
        self.s = self.start

    def reset(self):
        self.s = self.start
        return self.s

    def step(self, a):
        dx, dy = ACTIONS[a]
        x, y = self.s
        nx, ny = x + dx, y + dy

        # Check bounds and walls
        if not (0 <= nx < self.w and 0 <= ny < self.h):
            return (x, y), WALL_REWARD, False
        if self.grid[ny, nx] == WALL_REWARD:
            return (x, y), WALL_REWARD, False

        self.s = (nx, ny)
        reward = self.grid[ny, nx]
        done = (reward == GOAL_REWARD)
        return self.s, reward, done
