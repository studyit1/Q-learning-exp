"""Experiment 1: compare tabular Q-learning with Q* in a stochastic GridWorld."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def train(grid, episodes, seed):
    """Use sampled transitions to learn Q and keep metrics reproducible by seed."""
    rng = Random(seed)
    q_values = np.zeros((len(grid.states), len(ACTIONS)))
    visits = np.zeros(q_values.shape, dtype=int)
    checkpoints = np.empty((episodes + 1, *q_values.shape))
    checkpoints[0] = q_values
    returns = np.empty(episodes)
    reached_goal = np.zeros(episodes, dtype=bool)

    for episode in range(episodes):
        state = grid.start
        total_reward = 0
        for _ in range(MAX_STEPS):
            if rng.random() < EPSILON:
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


def rolling_mean(series, window):
    cumulative = np.pad(np.cumsum(series, axis=1), ((0, 0), (1, 0)))
    return (cumulative[:, window:] - cumulative[:, :-window]) / window


def draw_series(ax, episodes, samples, color, ylabel, bounds=None):
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    lower = mean - std
    upper = mean + std
    if bounds is not None:
        lower = lower.clip(*bounds)
        upper = upper.clip(*bounds)
        ax.set_ylim(*bounds)
    marker = "o" if len(episodes) == 1 else None
    ax.plot(episodes, mean, color=color, linewidth=2, marker=marker, label="Seed mean")
    if len(samples) > 1:
        ax.fill_between(episodes, lower, upper, color=color, alpha=0.18, label="±1 SD")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.legend(loc="best", frameon=False)


def save_plots(output, rmse, agreement, returns, window):
    episodes = np.arange(rmse.shape[1])
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.5), sharex=True, layout="constrained")
    fig.suptitle("Q-learning in a stochastic GridWorld", fontweight="bold")
    draw_series(axes[0], episodes, rmse, "#1d5b93", "RMSE to Q*")
    draw_series(axes[1], episodes, agreement * 100, "#227766", "Optimal actions (%)", (0, 100))
    axes[1].set_ylim(0, 101)
    axes[1].set_xlabel("Training episode (0 = before training)")
    fig.savefig(output / "01_q_convergence.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.0), layout="constrained")
    ax.set_title(f"Training return (rolling {window}-episode mean)", fontweight="bold")
    draw_series(ax, episodes[window:], rolling_mean(returns, window), "#975229", "Undiscounted return")
    ax.set_xlabel("Training episode")
    fig.savefig(output / "02_episode_returns.png", dpi=180)
    plt.close(fig)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5_000, help="episodes per seed (default: 5000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="random seeds (default: 0 to 9)")
    parser.add_argument("--window", type=int, default=100, help="return smoothing window (default: 100)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if args.episodes < 1 or args.window < 1:
        parser.error("--episodes and --window must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    return args


def main():
    args = arguments()
    grid = GridWorld()
    q_star, iterations, residual = value_iteration(grid)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rmse_by_seed = []
    agreement_by_seed = []
    returns_by_seed = []
    success_by_seed = []
    visits_by_seed = []

    with (
        (args.output_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file,
        (args.output_dir / "final_q_values.csv").open("w", newline="", encoding="utf-8") as values_file,
    ):
        metrics_writer = csv.writer(metrics_file)
        metrics_writer.writerow(["seed", "episode", "rmse", "greedy_optimal_fraction", "episode_return", "reached_goal"])
        values_writer = csv.writer(values_file)
        values_writer.writerow(["seed", "row", "column", "action", "q_star", "q_learned", "visits"])
        for seed in args.seeds:
            checkpoints, returns, reached_goal, visits = train(grid, args.episodes, seed)
            rmse, agreement = evaluate(checkpoints, q_star)
            rmse_by_seed.append(rmse)
            agreement_by_seed.append(agreement)
            returns_by_seed.append(returns)
            success_by_seed.append(reached_goal)
            visits_by_seed.append(visits)
            metrics_writer.writerow([seed, 0, rmse[0], agreement[0], "", ""])
            for episode, (error, match, reward, success) in enumerate(
                zip(rmse[1:], agreement[1:], returns, reached_goal), start=1
            ):
                metrics_writer.writerow([seed, episode, error, match, int(reward), int(success)])
            for (state, action), reference in np.ndenumerate(q_star):
                row, col = grid.states[state]
                values_writer.writerow([
                    seed, row, col, ACTIONS[action], reference,
                    checkpoints[-1, state, action], visits[state, action],
                ])
            print(f"Seed {seed}: RMSE {rmse[0]:.4f} -> {rmse[-1]:.4f}, "
                  f"optimal actions {agreement[-1]:.1%}, min visits {visits.min()}", flush=True)

    rmse = np.array(rmse_by_seed)
    agreement = np.array(agreement_by_seed)
    returns = np.array(returns_by_seed)
    reached_goal = np.array(success_by_seed)
    window = min(args.window, args.episodes)
    summary = {
        "episodes_per_seed": args.episodes,
        "seeds": args.seeds,
        "map": MAP,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "max_steps_per_episode": MAX_STEPS,
        "evaluated_state_action_pairs": int(q_star.size),
        "value_iteration_iterations": iterations,
        "bellman_residual_v_inf": residual,
        "initial_rmse_mean": float(rmse[:, 0].mean()),
        "final_rmse_mean": float(rmse[:, -1].mean()),
        "final_rmse_sd": float(rmse[:, -1].std()),
        "initial_greedy_optimal_fraction_mean": float(agreement[:, 0].mean()),
        "final_greedy_optimal_fraction_mean": float(agreement[:, -1].mean()),
        "return_window_episodes": window,
        "first_window_return_mean": float(returns[:, :window].mean()),
        "last_window_return_mean": float(returns[:, -window:].mean()),
        "first_window_goal_fraction": float(reached_goal[:, :window].mean()),
        "last_window_goal_fraction": float(reached_goal[:, -window:].mean()),
        "min_visits_across_seeds_and_pairs": int(np.min(visits_by_seed)),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_plots(args.output_dir, rmse, agreement, returns, window)
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
