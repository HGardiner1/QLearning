from env import GridWorld
from agent.qlearning import q_learning
from constants import *

import pygame
from enum import Enum
import numpy as np

# Define Actions
class RobotAction(Enum):
    LEFT=0
    RIGHT=1
    UP=2
    DOWN=3

grid_size = 3
        
def main():
    env = GridWorld([
        [START_REWARD, EMPTY_REWARD, EMPTY_REWARD, EMPTY_REWARD, EMPTY_REWARD],
        [EMPTY_REWARD, WALL_REWARD,  EMPTY_REWARD, WALL_REWARD,  EMPTY_REWARD],
        [EMPTY_REWARD, EMPTY_REWARD, EMPTY_REWARD, WALL_REWARD,  GOAL_REWARD],
        [EMPTY_REWARD, WALL_REWARD,  EMPTY_REWARD, EMPTY_REWARD, EMPTY_REWARD],
        [EMPTY_REWARD, EMPTY_REWARD, EMPTY_REWARD, WALL_REWARD,  EMPTY_REWARD],
    ])


    Q = q_learning(env,
                   episodes=5000,
                   learning_rate_a=0.1,
                   discount_factor_g=0.9,
                   epsilon=0.2,
                   eps_decay=0.995,
                   eps_min=0.05)

    print("Training finished")
    print("Greedy policy after training:")
    for y in range(env.h):
        print(np.argmax(Q[y], axis=1))

if __name__ == "__main__":
    main()  

    
    