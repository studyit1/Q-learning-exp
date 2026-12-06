"""Experiment 2: compare exploration schedules in the original GridWorld."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from gridworld import ACTIONS, EPSILON, GAMMA, MAP, MAX_STEPS, SLIPS, GridWorld, evaluate, train, value_iteration

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DECAY_END = 0.001
VISIT_THRESHOLDS = (1, 5, 10, 50, 100)
GROUPS = {
    "A": ("Constant", "#1d5b93"),
    "B": ("Linear decay", "#237768"),
    "C": ("Stop exploration", "#a64d28"),
}
SEED_METRICS = (
    "initial_rmse", "final_rmse", "greedy_optimal_fraction", "training_steps",
    "never_visited_pairs", "pairs_under_10_visits", "min_pair_visits",
    "last_window_training_goal_fraction", "last_window_training_mean_return",
    "greedy_goal_probability", "greedy_expected_steps",
)


def exploration_schedules(episodes):
    stop_after = max(1, episodes // 10)
    early_stop = np.zeros(episodes)
    early_stop[:stop_after] = EPSILON
    return {
        "A": np.full(episodes, EPSILON),
        "B": np.linspace(EPSILON, DECAY_END, num=episodes),
        "C": early_stop,
    }, stop_after


def model_transitions(grid):
    """Return P[next state | state, chosen action], including the goal column."""
    size = len(grid.states)
    transitions = np.zeros((size, len(ACTIONS), size + 1))
    for state in range(size):
        for action in range(len(ACTIONS)):
            for offset, probability in SLIPS:
                successor, _ = grid.move(state, (action + offset) % len(ACTIONS))
                transitions[state, action, successor] += probability
    return transitions


def greedy_policy_outcomes(grid, q_values, transitions):
    """Calculate finite-horizon outcomes of a frozen, tie-uniform greedy policy."""
    greedy = q_values == q_values.max(axis=1, keepdims=True)
    weights = greedy / greedy.sum(axis=1, keepdims=True)
    policy_transitions = np.einsum("sa,san->sn", weights, transitions)
    live = np.zeros(len(grid.states))
    live[grid.start] = 1
    expected_steps = 0.0
    for _ in range(MAX_STEPS):
        expected_steps += float(live.sum())
        live = live @ policy_transitions[:, :grid.goal]
    goal_probability = 1.0 - float(live.sum())
    return goal_probability, expected_steps


def plot_results(output, schedules, rmse_by_group, visits_by_group, seed_count):
    episode_count = len(schedules["A"])
    episodes = np.arange(episode_count + 1)
    fig, (exploration, error) = plt.subplots(2, 1, figsize=(8.6, 6.5), sharex=True, layout="constrained")
    fig.suptitle("Exploration schedules and Q-value error", fontweight="bold")
    for group, (label, color) in GROUPS.items():
        exploration.step(episodes[1:], schedules[group], where="post", color=color,
                         linewidth=2, label=f"{group}  {label}")
        samples = np.array(rmse_by_group[group])
        mean = samples.mean(axis=0)
        sd = samples.std(axis=0)
        error.plot(episodes, mean, color=color, linewidth=2, label=f"{group}  {label}")
        if seed_count > 1:
            error.fill_between(episodes, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.14)
    exploration.set_ylabel("Exploration probability (ε)")
    exploration.set_ylim(-0.006, 0.11)
    exploration.legend(loc="center right", frameon=False)
    error.set_ylabel("RMSE to Q*")
    error.set_xlabel("Training episode (0 = before training)")
    error.set_title("Lines: seed means   |   Bands: ±1 SD" if seed_count > 1 else "One seed per group", fontsize=10)
    for axis in (exploration, error):
        axis.set_axisbelow(True)
        axis.grid(alpha=0.22)
    fig.savefig(output / "01_exploration_and_rmse.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    x = np.arange(len(VISIT_THRESHOLDS))
    width = 0.24
    for offset, (group, (label, color)) in enumerate(GROUPS.items(), start=-1):
        visits = np.array(visits_by_group[group])
        counts = (visits[..., None] >= VISIT_THRESHOLDS).sum(axis=1)
        bars = ax.bar(x + offset * width, counts.mean(axis=0), width, color=color, label=f"{group}  {label}")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_title("State–action coverage after training", fontweight="bold")
    ax.set_xlabel("Minimum visits per state–action pair")
    ax.set_ylabel("Mean number of pairs meeting threshold")
    ax.set_xticks(x, VISIT_THRESHOLDS)
    ax.set_ylim(0, 90)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", ncols=3, frameon=False)
    fig.savefig(output / "02_state_action_coverage.png", dpi=180)
    plt.close(fig)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5000, help="training episodes per seed and group (default: 5000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="distinct seeds (default: 0 to 9)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    return args


def main():
    args = arguments()
    grid = GridWorld()
    q_star, iterations, residual = value_iteration(grid)
    transitions = model_transitions(grid)
    schedules, stop_after = exploration_schedules(args.episodes)
    window = min(100, args.episodes)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    rmse_by_group = {group: [] for group in GROUPS}
    visits_by_group = {group: [] for group in GROUPS}
    group_summary = {}

    with (
        (output / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file,
        (output / "final_q_values.csv").open("w", newline="", encoding="utf-8") as values_file,
        (output / "seed_summary.csv").open("w", newline="", encoding="utf-8") as seed_file,
    ):
        metrics_writer = csv.writer(metrics_file)
        metrics_writer.writerow(["group", "seed", "episode", "epsilon", "rmse", "greedy_optimal_fraction", "episode_return", "reached_goal"])
        values_writer = csv.writer(values_file)
        values_writer.writerow(["group", "seed", "row", "column", "action", "q_star", "q_learned", "visits"])
        seed_writer = csv.DictWriter(seed_file, fieldnames=("group", "seed", *SEED_METRICS))
        seed_writer.writeheader()
        for group, epsilons in schedules.items():
            seed_rows = []
            for seed in args.seeds:
                checkpoints, returns, reached_goal, visits = train(grid, epsilons, seed)
                rmse, agreement = evaluate(checkpoints, q_star)
                final_q = checkpoints[-1]
                goal_probability, expected_steps = greedy_policy_outcomes(grid, final_q, transitions)
                row = {
                    "group": group,
                    "seed": seed,
                    "initial_rmse": float(rmse[0]),
                    "final_rmse": float(rmse[-1]),
                    "greedy_optimal_fraction": float(agreement[-1]),
                    "training_steps": int(visits.sum()),
                    "never_visited_pairs": int((visits == 0).sum()),
                    "pairs_under_10_visits": int((visits < 10).sum()),
                    "min_pair_visits": int(visits.min()),
                    "last_window_training_goal_fraction": float(reached_goal[-window:].mean()),
                    "last_window_training_mean_return": float(returns[-window:].mean()),
                    "greedy_goal_probability": goal_probability,
                    "greedy_expected_steps": expected_steps,
                }
                seed_writer.writerow(row)
                seed_rows.append(row)
                rmse_by_group[group].append(rmse)
                visits_by_group[group].append(visits.ravel())

                metrics_writer.writerow([group, seed, 0, "", rmse[0], agreement[0], "", ""])
                for index, epsilon in enumerate(epsilons):
                    episode = index + 1
                    metrics_writer.writerow([
                        group, seed, episode, epsilon, rmse[episode], agreement[episode],
                        int(returns[index]), int(reached_goal[index]),
                    ])
                for (state, action), reference in np.ndenumerate(q_star):
                    grid_row, col = grid.states[state]
                    values_writer.writerow([
                        group, seed, grid_row, col, ACTIONS[action], reference,
                        final_q[state, action], visits[state, action],
                    ])
                print(f"Group {group}, seed {seed}: RMSE={rmse[-1]:.4f}, "
                      f"unvisited={row['never_visited_pairs']}, greedy steps={expected_steps:.2f}", flush=True)

            metrics = {}
            for key in SEED_METRICS:
                numbers = np.array([record[key] for record in seed_rows])
                metrics[key] = {"mean": float(numbers.mean()), "sd": float(numbers.std())}
            visits_array = np.array(visits_by_group[group])
            coverage = {
                str(threshold): float((visits_array >= threshold).sum(axis=1).mean())
                for threshold in VISIT_THRESHOLDS
            }
            group_summary[group] = {"metrics": metrics, "mean_pairs_at_least_n_visits": coverage}

    summary = {
        "episodes_per_seed_per_group": args.episodes,
        "seeds": args.seeds,
        "map": MAP,
        "gamma": GAMMA,
        "max_steps_per_episode": MAX_STEPS,
        "state_action_pairs": q_star.size,
        "training_window_episodes": window,
        "value_iteration_iterations": iterations,
        "bellman_residual_v_inf": residual,
        "exploration": {
            "initial_epsilon": EPSILON,
            "group_b_final_epsilon": float(schedules["B"][-1]),
            "group_c_constant_epsilon_episodes": stop_after,
        },
        "groups": group_summary,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(output, schedules, rmse_by_group, visits_by_group, len(args.seeds))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
