"""Experiment 3: compare Q-learning step-size schedules in the original GridWorld."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from gridworld import ACTIONS, EPSILON, GAMMA, MAP, MAX_STEPS, GridWorld, evaluate, train, value_iteration

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def slow_decay(prior_visits):
    return 0.5 / (prior_visits + 1) ** 0.6


def constant_rate(prior_visits):
    return 0.1


def fast_decay(prior_visits):
    return 0.5 / (prior_visits + 1) ** 1.2


GROUPS = {
    "A": ("Slow decay", "0.5 / (i + 1)^0.6", "#1d5b93", slow_decay),
    "B": ("Constant", "0.1", "#237768", constant_rate),
    "C": ("Fast decay", "0.5 / (i + 1)^1.2", "#a64d28", fast_decay),
}
SEED_METRICS = (
    "initial_rmse", "final_rmse", "final_greedy_optimal_fraction", "training_steps",
    "never_visited_pairs", "pairs_under_10_visits", "tail_q_rms_sd",
    "tail_rmse_sd", "last_window_training_goal_fraction", "last_window_training_mean_return",
)


def plot_results(output, rmse_by_group, seed_rows_by_group, visits_limit, tail_window):
    fig, (rates, error) = plt.subplots(2, 1, figsize=(8.6, 6.5), layout="constrained")
    fig.suptitle("Learning-rate schedules and Q-value error", fontweight="bold")
    visit_axis = np.unique(np.geomspace(1, max(2, visits_limit), 180).astype(int))
    for group, (label, _, color, rate) in GROUPS.items():
        rates.loglog(visit_axis, [rate(int(visits) - 1) for visits in visit_axis],
                     color=color, linewidth=2, label=f"{group}  {label}")
        samples = np.array(rmse_by_group[group])
        episodes = np.arange(samples.shape[1])
        mean = samples.mean(axis=0)
        sd = samples.std(axis=0)
        error.plot(episodes, mean, color=color, linewidth=2)
        if len(samples) > 1:
            error.fill_between(episodes, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.14)
    rates.set_xlabel("Visit number for a state–action pair (log scale)")
    rates.set_ylabel("Learning rate (log scale)")
    rates.legend(frameon=False)
    error.set_xlabel("Training episode (0 = before training)")
    error.set_ylabel("RMSE to Q*")
    if len(seed_rows_by_group["A"]) > 1:
        error.set_title("Lines: seed means   |   Bands: ±1 SD", fontsize=10)
    for axis in (rates, error):
        axis.set_axisbelow(True)
        axis.grid(alpha=0.22)
    fig.savefig(output / "01_learning_rates_and_rmse.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), layout="constrained")
    fig.suptitle("Final error and late-training Q-value fluctuation", fontweight="bold")
    for axis, key, title in zip(
        axes,
        ("final_rmse", "tail_q_rms_sd"),
        ("Final RMSE to Q*", f"Q fluctuations over last {tail_window} episodes"),
        strict=True,
    ):
        axis.set_title(title, fontsize=10)
        for index, (group, (label, _, color, _)) in enumerate(GROUPS.items()):
            values = np.array([row[key] for row in seed_rows_by_group[group]])
            jitter = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else np.zeros(1)
            axis.scatter(index + jitter, values, color=color, s=24, alpha=0.8)
            axis.hlines(values.mean(), index - 0.24, index + 0.24, color="#233044", linewidth=2.2)
            axis.text(index, -0.07, f"{group}\n{label}", ha="center", va="top",
                      transform=axis.get_xaxis_transform(), fontsize=9)
        axis.set_xticks([])
        axis.set_xlim(-0.5, 2.5)
        axis.set_ylim(bottom=0)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("RMSE")
    axes[1].set_ylabel("RMS temporal standard deviation of Q")
    fig.supxlabel("Dots: individual seeds   |   Horizontal marks: seed means", fontsize=9)
    fig.savefig(output / "02_final_error_and_fluctuation.png", dpi=180)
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
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tail_window = min(1000, args.episodes)
    score_window = min(100, args.episodes)
    rmse_by_group = {group: [] for group in GROUPS}
    seed_rows_by_group = {group: [] for group in GROUPS}
    max_pair_visits = 0

    with (
        (output / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file,
        (output / "final_q_values.csv").open("w", newline="", encoding="utf-8") as values_file,
        (output / "seed_summary.csv").open("w", newline="", encoding="utf-8") as seed_file,
    ):
        metrics_writer = csv.writer(metrics_file)
        metrics_writer.writerow(["group", "seed", "episode", "rmse", "greedy_optimal_fraction", "episode_return", "reached_goal"])
        values_writer = csv.writer(values_file)
        values_writer.writerow(["group", "seed", "row", "column", "action", "q_star", "q_learned", "visits"])
        seed_writer = csv.DictWriter(seed_file, fieldnames=("group", "seed", *SEED_METRICS))
        seed_writer.writeheader()
        for group, (_, _, _, learning_rate) in GROUPS.items():
            for seed in args.seeds:
                checkpoints, returns, reached_goal, visits = train(grid, args.episodes, seed, learning_rate)
                rmse, agreement = evaluate(checkpoints, q_star)
                tail_q = checkpoints[-tail_window:]
                q_fluctuation = np.sqrt(tail_q.var(axis=0).mean())
                max_pair_visits = max(max_pair_visits, int(visits.max()))
                row = {
                    "group": group,
                    "seed": seed,
                    "initial_rmse": float(rmse[0]),
                    "final_rmse": float(rmse[-1]),
                    "final_greedy_optimal_fraction": float(agreement[-1]),
                    "training_steps": int(visits.sum()),
                    "never_visited_pairs": int((visits == 0).sum()),
                    "pairs_under_10_visits": int((visits < 10).sum()),
                    "tail_q_rms_sd": float(q_fluctuation),
                    "tail_rmse_sd": float(rmse[-tail_window:].std()),
                    "last_window_training_goal_fraction": float(reached_goal[-score_window:].mean()),
                    "last_window_training_mean_return": float(returns[-score_window:].mean()),
                }
                seed_writer.writerow(row)
                seed_rows_by_group[group].append(row)
                rmse_by_group[group].append(rmse)

                metrics_writer.writerow([group, seed, 0, rmse[0], agreement[0], "", ""])
                for episode, (error, match, reward, success) in enumerate(
                    zip(rmse[1:], agreement[1:], returns, reached_goal, strict=True), start=1
                ):
                    metrics_writer.writerow([group, seed, episode, error, match, int(reward), int(success)])
                for (state, action), reference in np.ndenumerate(q_star):
                    grid_row, col = grid.states[state]
                    values_writer.writerow([
                        group, seed, grid_row, col, ACTIONS[action], reference,
                        checkpoints[-1, state, action], visits[state, action],
                    ])
                print(f"Group {group}, seed {seed}: RMSE={rmse[-1]:.4f}, "
                      f"late Q fluctuation={q_fluctuation:.4f}", flush=True)

    group_summary = {}
    for group, rows in seed_rows_by_group.items():
        metrics = {}
        for key in SEED_METRICS:
            numbers = np.array([row[key] for row in rows])
            metrics[key] = {"mean": float(numbers.mean()), "sd": float(numbers.std())}
        group_summary[group] = {"learning_rate": GROUPS[group][1], "metrics": metrics}

    summary = {
        "episodes_per_seed_per_group": args.episodes,
        "seeds": args.seeds,
        "map": MAP,
        "gamma": GAMMA,
        "epsilon": EPSILON,
        "max_steps_per_episode": MAX_STEPS,
        "state_action_pairs": q_star.size,
        "tail_q_window_episodes": tail_window,
        "training_score_window_episodes": score_window,
        "value_iteration_iterations": iterations,
        "bellman_residual_v_inf": residual,
        "groups": group_summary,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(output, rmse_by_group, seed_rows_by_group, max_pair_visits, tail_window)
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
