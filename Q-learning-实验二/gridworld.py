"""The GridWorld, Q-learning updates and Q-table metrics from Experiment 1."""

from random import Random

import numpy as np


MAP = (
    "S....",
    ".#.#.",
    "...#.",
    ".#...",
    "....G",
)
ACTIONS = ("up", "right", "down", "left")
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
GAMMA = 0.9
EPSILON = 0.1
MAX_STEPS = 200
SLIPS = ((0, 0.8), (-1, 0.1), (1, 0.1))
VALUE_TOLERANCE = 1e-12


class GridWorld:
    def __init__(self):
        self.states = [
            (row, col)
            for row, cells in enumerate(MAP)
            for col, cell in enumerate(cells)
            if cell in "S."
        ]
        goal = next(
            (row, cells.index("G")) for row, cells in enumerate(MAP) if "G" in cells
        )
        start = next(
            (row, cells.index("S")) for row, cells in enumerate(MAP) if "S" in cells
        )
        self.indices = {cell: index for index, cell in enumerate([*self.states, goal])}
        self.start = self.indices[start]
        self.goal = self.indices[goal]

    def move(self, state, direction):
        row, col = self.states[state]
        dr, dc = DELTAS[direction]
        next_state = self.indices.get((row + dr, col + dc), state)
        reward = 10 if next_state == self.goal else -1
        return next_state, reward

    def step(self, state, action, rng):
        draw = rng.random()
        if draw < SLIPS[0][1]:
            offset = SLIPS[0][0]
        elif draw < SLIPS[0][1] + SLIPS[1][1]:
            offset = SLIPS[1][0]
        else:
            offset = SLIPS[2][0]
        return self.move(state, (action + offset) % len(ACTIONS))


def value_iteration(grid):
    """Compute Q* from the expected Bellman update for the evaluation reference."""
    shape = (len(grid.states), len(ACTIONS), len(SLIPS))
    successors = np.empty(shape, dtype=int)
    rewards = np.empty(shape, dtype=float)
    probabilities = np.array([probability for _, probability in SLIPS])
    for state, action, branch in np.ndindex(shape):
        offset = SLIPS[branch][0]
        successors[state, action, branch], rewards[state, action, branch] = grid.move(
            state, (action + offset) % len(ACTIONS)
        )

    values = np.zeros(len(grid.states) + 1)
    for iteration in range(1, 10_001):
        q_values = (rewards + GAMMA * values[successors]) @ probabilities
        next_values = q_values.max(axis=1)
        change = np.max(np.abs(next_values - values[:-1]))
        values[:-1] = next_values
        if change < VALUE_TOLERANCE:
            break
    else:
        raise RuntimeError("Value iteration did not converge.")

    q_values = (rewards + GAMMA * values[successors]) @ probabilities
    residual = float(np.max(np.abs(q_values.max(axis=1) - values[:-1])))
    return q_values, iteration, residual


def train(grid, epsilons, seed):
    """Use sampled transitions to learn Q and keep metrics reproducible by seed."""
    episodes = len(epsilons)
    rng = Random(seed)
    q_values = np.zeros((len(grid.states), len(ACTIONS)))
    visits = np.zeros(q_values.shape, dtype=int)
    checkpoints = np.empty((episodes + 1, *q_values.shape))
    checkpoints[0] = q_values
    returns = np.empty(episodes)
    reached_goal = np.zeros(episodes, dtype=bool)

    for episode, epsilon in enumerate(epsilons):
        state = grid.start
        total_reward = 0
        for _ in range(MAX_STEPS):
            if rng.random() < epsilon:
                action = rng.randrange(len(ACTIONS))
            else:
                row = q_values[state]
                best_value = max(row)
                best_actions = [i for i, value in enumerate(row) if value == best_value]
                action = rng.choice(best_actions)

            next_state, reward = grid.step(state, action, rng)
            terminal = next_state == grid.goal
            prior_visits = int(visits[state, action])
            alpha = 0.5 / (prior_visits + 1) ** 0.6
            target = reward if terminal else reward + GAMMA * max(q_values[next_state])
            q_values[state, action] += alpha * (target - q_values[state, action])
            visits[state, action] += 1
            total_reward += reward
            if terminal:
                reached_goal[episode] = True
                break
            state = next_state

        returns[episode] = total_reward
        checkpoints[episode + 1] = q_values

    return checkpoints, returns, reached_goal, visits


def evaluate(checkpoints, q_star):
    rmse = np.sqrt(np.mean((checkpoints - q_star) ** 2, axis=(1, 2)))
    # The greedy policy chooses uniformly among tied maximizers of the learned Q.
    greedy_actions = checkpoints == checkpoints.max(axis=2, keepdims=True)
    optimal_actions = np.isclose(q_star, q_star.max(axis=1, keepdims=True), rtol=0, atol=1e-9)
    optimal_probability = (greedy_actions & optimal_actions).sum(axis=2) / greedy_actions.sum(axis=2)
    agreement = optimal_probability.mean(axis=1)
    return rmse, agreement
