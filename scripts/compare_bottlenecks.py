"""
compare_bottlenecks.py

Head-to-head comparison of the two concept bottleneck approaches:
  standard  — FlexibleMultiTaskNetwork (argmax integers → MLP)
  lane      — ConceptLaneBottleneck    (weighted embeddings → MLP)

Runs N seeds per method, records evaluation reward at regular checkpoints,
then prints a table and saves a reward-curve plot.

Usage:
  python scripts/compare_bottlenecks.py --game DynamicObstacles
  python scripts/compare_bottlenecks.py --game DoorKey --seeds 3 --total_timesteps 2000000
"""

import argparse, json, os, random, sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
from gymnasium.envs.registration import register
import gymnasium as gym
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from custom_dynamic_obstacles_env import CustomDynamicObstaclesEnv
from Minigrid_train import (
    DynamicObstaclesEnvWrapper,
    DoorKeyEnvWrapper,
    set_random_seed,
)


# ---------------------------------------------------------------------------
# Checkpoint callback — records (timestep, mean_reward) during training
# ---------------------------------------------------------------------------

class RewardCheckpointCallback(BaseCallback):
    """
    Evaluates the policy every `eval_freq` timesteps using a
    non-vectorised env and records mean reward.
    """
    def __init__(self, eval_env, eval_freq: int, n_eval_episodes: int = 20):
        super().__init__(verbose=0)
        self.eval_env       = eval_env
        self.eval_freq      = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.timesteps: list[int]   = []
        self.rewards:   list[float] = []
        self._last_eval = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_freq:
            mean_r, _ = evaluate_policy(
                self.model, self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True,
                warn=False,
            )
            self.timesteps.append(self.num_timesteps)
            self.rewards.append(float(mean_r))
            self._last_eval = self.num_timesteps
            print(f'    step {self.num_timesteps:>8,} | mean_reward = {mean_r:.3f}')
        return True


# ---------------------------------------------------------------------------
# Environment factory (mirrors Minigrid_train.py setup)
# ---------------------------------------------------------------------------

_registered: set[str] = set()

def make_envs(game: str, grid_size: int, n_envs: int, seed: int, concept_version: int, rows: int = 160):
    env_id = _get_env_id(game, grid_size)
    _register_if_needed(game, grid_size)

    kwargs_wrapper = {"ROWS": rows, "COLS": rows}
    wrapper_cls = DynamicObstaclesEnvWrapper if game == 'DynamicObstacles' else DoorKeyEnvWrapper
    if game == 'DynamicObstacles':
        kwargs_wrapper["concept_version"] = concept_version

    vec_env = make_vec_env(
        env_id, n_envs=n_envs, seed=seed,
        env_kwargs={'highlight': False},
        wrapper_class=wrapper_cls,
        wrapper_kwargs=kwargs_wrapper,
    )

    single_env = gym.make(env_id, render_mode="rgb_array", highlight=False)
    single_env = wrapper_cls(single_env, rows, rows, **({} if game == 'DoorKey' else {'concept_version': concept_version}))
    single_env.reset(seed=seed)

    return vec_env, single_env


def _get_env_id(game, grid_size):
    if game == 'DynamicObstacles':
        return f'MiniGrid-Custom-Dynamic-Obstacles-{grid_size}x{grid_size}-v0'
    return f'MiniGrid-DoorKey-{grid_size}x{grid_size}-v0'


def _register_if_needed(game, grid_size):
    env_id = _get_env_id(game, grid_size)
    if env_id in _registered:
        return
    if game == 'DynamicObstacles':
        register(
            id=env_id,
            entry_point='custom_dynamic_obstacles_env:CustomDynamicObstaclesEnv',
            kwargs={'size': grid_size, 'n_obstacles': grid_size // 2},
        )
    else:
        register(
            id=env_id,
            entry_point='minigrid.envs:DoorKeyEnv',
            kwargs={'size': grid_size},
        )
    _registered.add(env_id)


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_one(
    game:             str,
    grid_size:        int,
    concept_version:  int,
    bottleneck_type:  str,
    lane_emb_size:    int,
    lane_non_concept_dim: int,
    seed:             int,
    total_timesteps:  int,
    num_samples:      int,
    num_envs:         int,
    eval_freq:        int,
    n_eval_episodes:  int,
    rows:             int = 160,
) -> dict:
    """Train one PPO run and return a result dict."""
    set_random_seed(seed)

    vec_env, single_env = make_envs(game, grid_size, num_envs, seed, concept_version, rows)

    policy_kwargs = {
        "concept_dim":            len(single_env.get_concept()),
        "task_types":             single_env.task_types,
        "num_classes":            single_env.num_classes,
        "concept_names":          single_env.concept_names,
        "share_features_extractor": True,
        "net_arch":               dict(pi=[64, 64], vf=[64, 64]),
        "focal_loss":             False,
        "bottleneck_type":        bottleneck_type,
        "lane_emb_size":          lane_emb_size,
        "lane_non_concept_dim":   lane_non_concept_dim,
    }

    model = PPO(
        "CnnPolicy",
        vec_env,
        n_steps=512,
        n_epochs=10,
        learning_rate=lambda p: 3e-4 * p,
        ent_coef=0.01,
        clip_range=lambda p: 0.1 * p,
        batch_size=256,
        verbose=0,
        seed=seed,
        policy_kwargs=policy_kwargs,
        concept_loss_type="vanilla_freeze",
        con_coef=0.5,
        intervention=False,
        non_vectorized_env=single_env,
        num_samples=num_samples,
        accept_rate=1.0,
        active_learning=False,
        unlabeled_set_ratio=10,
        model_ensembles=5,
        gpt4o=False,
        hashing=True,
    )

    cb = RewardCheckpointCallback(vec_env, eval_freq=eval_freq, n_eval_episodes=n_eval_episodes)

    model.learn(
        total_timesteps=total_timesteps,
        query_num_times=1,
        query_labels_per_time=num_samples,
        callback=cb,
    )

    final_mean, final_std = evaluate_policy(model, vec_env, n_eval_episodes=50, deterministic=True, warn=False)

    vec_env.close()
    single_env.close()

    return {
        'timesteps':   cb.timesteps,
        'rewards':     cb.rewards,
        'final_mean':  final_mean,
        'final_std':   final_std,
    }


# ---------------------------------------------------------------------------
# Multi-seed runner
# ---------------------------------------------------------------------------

SEEDS = [123, 456, 789, 1011, 1213]

def run_method(label: str, bottleneck_type: str, args, seeds: list[int]) -> list[dict]:
    print(f'\n{"="*60}')
    print(f'  METHOD: {label}  ({len(seeds)} seeds)')
    print(f'{"="*60}')
    results = []
    for i, seed in enumerate(seeds):
        print(f'\n  [{i+1}/{len(seeds)}] seed={seed}')
        t0 = time.time()
        r = train_one(
            game=args.game,
            grid_size=args.grid_size,
            concept_version=args.concept_version,
            bottleneck_type=bottleneck_type,
            lane_emb_size=args.lane_emb_size,
            lane_non_concept_dim=args.lane_non_concept_dim,
            seed=seed,
            total_timesteps=args.total_timesteps,
            num_samples=args.num_samples,
            num_envs=args.num_envs,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval_episodes,
        )
        elapsed = time.time() - t0
        print(f'  => final reward {r["final_mean"]:.3f} ± {r["final_std"]:.3f}  ({elapsed/60:.1f} min)')
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Analysis & plotting
# ---------------------------------------------------------------------------

def interpolate_to_common_grid(results: list[dict], n_points: int = 50) -> tuple:
    """Interpolate all runs to a common timestep grid for averaging."""
    all_ts   = [r['timesteps'] for r in results if r['timesteps']]
    all_rews = [r['rewards']   for r in results if r['rewards']]
    if not all_ts:
        return np.array([]), np.array([]), np.array([])

    t_min = max(ts[0]  for ts in all_ts)
    t_max = min(ts[-1] for ts in all_ts)
    if t_min >= t_max:
        return np.array([]), np.array([]), np.array([])

    grid = np.linspace(t_min, t_max, n_points)
    interp = np.array([np.interp(grid, ts, rews) for ts, rews in zip(all_ts, all_rews)])

    return grid, interp.mean(axis=0), interp.std(axis=0)


def plot_comparison(std_results: list[dict], lane_results: list[dict], save_path: str, args):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'Bottleneck Comparison — {args.game}  '
        f'({len(std_results)} seeds, {args.total_timesteps:,} steps)',
        fontsize=13, fontweight='bold',
    )

    colors = {'standard': '#2196F3', 'lane': '#FF5722'}

    # ---- Left: learning curves ----------------------------------------
    ax = axes[0]
    ax.set_title('Learning Curve (mean ± 1 std across seeds)', fontsize=11)
    ax.set_xlabel('Environment steps')
    ax.set_ylabel('Mean episode reward')

    for label, results, color in [
        ('Standard (argmax)', std_results,  colors['standard']),
        ('Lane (weighted emb)', lane_results, colors['lane']),
    ]:
        grid, mean, std = interpolate_to_common_grid(results)
        if len(grid) == 0:
            continue
        ax.plot(grid, mean, color=color, linewidth=2, label=label)
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.18)

    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ---- Right: final reward bar chart --------------------------------
    ax = axes[1]
    ax.set_title('Final Reward (50 eval episodes, mean ± std)', fontsize=11)

    methods     = ['Standard\n(argmax)', f'Lane\n(e={args.lane_emb_size}, n={args.lane_non_concept_dim})']
    all_results = [std_results, lane_results]
    bar_colors  = [colors['standard'], colors['lane']]

    for i, (method, results, color) in enumerate(zip(methods, all_results, bar_colors)):
        finals = [r['final_mean'] for r in results]
        mean_f = np.mean(finals)
        std_f  = np.std(finals)
        bar = ax.bar(i, mean_f, color=color, alpha=0.85, width=0.5, label=method)
        ax.errorbar(i, mean_f, yerr=std_f, fmt='none', color='black', capsize=8, linewidth=2)
        ax.text(i, mean_f + std_f + 0.01, f'{mean_f:.3f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    ax.set_xticks([0, 1])
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylabel('Mean episode reward')
    ax.grid(True, axis='y', alpha=0.3)

    # Annotate winner
    std_final  = np.mean([r['final_mean'] for r in std_results])
    lane_final = np.mean([r['final_mean'] for r in lane_results])
    winner     = 'Lane' if lane_final > std_final else 'Standard'
    delta      = abs(lane_final - std_final)
    ax.set_xlabel(f'Winner: {winner}  (Δ = {delta:.3f})', fontsize=11, fontweight='bold',
                  color=colors['lane'] if winner == 'Lane' else colors['standard'])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'\nPlot saved → {save_path}')


def print_table(std_results: list[dict], lane_results: list[dict], args):
    w = 60
    print()
    print('=' * w)
    print(f'{"COMPARISON RESULTS":^{w}}')
    print(f'  Game: {args.game}   Seeds: {len(std_results)}   '
          f'Steps: {args.total_timesteps:,}   Labels: {args.num_samples}')
    print('=' * w)

    std_finals  = [r['final_mean'] for r in std_results]
    lane_finals = [r['final_mean'] for r in lane_results]

    def row(label, values):
        mean_v = np.mean(values)
        std_v  = np.std(values)
        best_v = np.max(values)
        worst_v = np.min(values)
        print(f'  {label:<28}  {mean_v:+.3f} ± {std_v:.3f}  '
              f'[best {best_v:+.3f} / worst {worst_v:+.3f}]')

    print(f'\n  {"Method":<28}  {"Mean ± Std":^18}  {"Range"}')
    print(f'  {"-"*56}')
    row('Standard (argmax)', std_finals)
    row(f'Lane (e={args.lane_emb_size},n={args.lane_non_concept_dim})', lane_finals)

    print()
    delta    = np.mean(lane_finals) - np.mean(std_finals)
    winner   = 'Lane' if delta > 0 else 'Standard'
    sign     = '↑' if delta > 0 else '↓'
    pct      = abs(delta) / (abs(np.mean(std_finals)) + 1e-8) * 100
    print(f'  Winner: {winner}  ({sign} {abs(delta):.3f} = {pct:.1f}% vs Standard)')

    # Per-seed breakdown
    print(f'\n  Per-seed final rewards:')
    seed_list = SEEDS[:len(std_results)]
    print(f'  {"Seed":<8}  {"Standard":>10}  {"Lane":>10}  {"Delta":>10}  {"Better"}')
    print(f'  {"-"*52}')
    for seed, s, l in zip(seed_list, std_finals, lane_finals):
        d = l - s
        better = 'Lane ↑' if d > 0 else 'Std  ↑'
        print(f'  {seed:<8}  {s:>10.3f}  {l:>10.3f}  {d:>+10.3f}  {better}')

    print('=' * w)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--game',             type=str,   default='DynamicObstacles',
                        choices=['DynamicObstacles', 'DoorKey'])
    parser.add_argument('--seeds',            type=int,   default=3,
                        help='Number of seeds to run per method')
    parser.add_argument('--total_timesteps',  type=int,   default=1_000_000)
    parser.add_argument('--num_samples',      type=int,   default=500,
                        help='Concept label budget (same for both methods)')
    parser.add_argument('--num_envs',         type=int,   default=8)
    parser.add_argument('--eval_freq',        type=int,   default=50_000,
                        help='Evaluate every N env steps')
    parser.add_argument('--n_eval_episodes',  type=int,   default=20)
    parser.add_argument('--concept_version',  type=int,   default=3,
                        help='Concept version (3 for DynamicObstacles)')
    parser.add_argument('--lane_emb_size',    type=int,   default=16)
    parser.add_argument('--lane_non_concept_dim', type=int, default=64)
    parser.add_argument('--output_dir',       type=str,   default='comparison_results')
    args = parser.parse_args()

    args.grid_size = 7 if args.game == 'DoorKey' else 5
    if args.game == 'DoorKey':
        args.total_timesteps = max(args.total_timesteps, 2_000_000)
        args.concept_version = 1

    os.makedirs(args.output_dir, exist_ok=True)
    seeds = SEEDS[:args.seeds]

    # ---- Train both methods -----------------------------------------------
    std_results  = run_method('Standard (FlexibleMultiTaskNetwork)', 'standard', args, seeds)
    lane_results = run_method('Lane (ConceptLaneBottleneck)',         'lane',     args, seeds)

    # ---- Save raw results -------------------------------------------------
    result_path = os.path.join(args.output_dir, f'{args.game}_results.json')
    with open(result_path, 'w') as f:
        json.dump({'standard': std_results, 'lane': lane_results,
                   'args': vars(args)}, f, indent=2)
    print(f'\nRaw results saved → {result_path}')

    # ---- Print table ------------------------------------------------------
    print_table(std_results, lane_results, args)

    # ---- Plot -------------------------------------------------------------
    plot_path = os.path.join(args.output_dir, f'{args.game}_comparison.png')
    plot_comparison(std_results, lane_results, plot_path, args)


if __name__ == '__main__':
    main()
