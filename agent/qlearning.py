from constants import START_REWARD, EMPTY_REWARD, WALL_REWARD, GOAL_REWARD
import numpy as np
import random



def q_learning(env, episodes, learning_rate_a, discount_factor_g, epsilon, eps_decay, eps_min):
    Q = np.zeros((env.h, env.w, 4))   # 4 actions per state

    for ep in range(episodes):
        state = env.reset()
        done = False

        while not done:
            x, y = state

            # --- ε-greedy action selection ---
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(Q[y, x])

            # --- Environment step ---
            next_state, reward, done = env.step(action)
            nx, ny = next_state

            # --- Compute indices for clarity ---
            q_state_action_idx = (y, x, action)
            q_new_state_idx = (ny, nx)

            # --- Bellman Update ---
            Q[q_state_action_idx] = Q[q_state_action_idx] + learning_rate_a * (
                reward + discount_factor_g * np.max(Q[q_new_state_idx]) - Q[q_state_action_idx]
            )
            if (ep + 1) % 100 == 0:
                print(f"\nEpisode {ep+1}, Step: {state} → {next_state}, Action: {action}")
                print_q_table(Q)


            # --- Move to next state ---
            state = next_state

        # --- Decay exploration ---
        epsilon = max(epsilon * eps_decay, eps_min)

    return Q

def print_q_table(Q):
    # Prints the Q-table for each action at every (y, x) state.
    actions = ['←', '→', '↑', '↓']
    for y in range(Q.shape[0]):
        for x in range(Q.shape[1]):
            q_values = Q[y, x]
            q_str = ', '.join(f"{actions[i]}:{q_values[i]:6.2f}" for i in range(4))
            print(f"({x},{y}) | {q_str}")
        print('-' * 50)
