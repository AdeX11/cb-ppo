"""
compare_concept_scaling.py

Tests the hypothesis:
  "The lane bottleneck holds up better (or improves more) as the number
   of concepts increases."

Strategy: fix the environment (DynamicObstacles 5×5 or 6×6), vary concept
granularity by sweeping concept_version and grid_size.

Concept configurations used:
  v1 / 5x5  →  5 concepts   num_classes=[2,2,4,2,2]
  v2 / 5x5  →  9 concepts   num_classes=[11×8, 4]
  v3 / 5x5  → 11 concepts   num_classes=[6,6,4,6,6,6,6,2,2,2,2]
  v3 / 6x6  → 13 concepts   num_classes=[6,6,4,6,6,6,6,6,6,2,2,2,2]

Output:
  - JSON with all raw results
  - 3-panel plot:
      (a) reward vs n_concepts  (both methods, with error bars)
      (b) gap (lane − standard) vs n_concepts  — the key hypothesis plot
      (c) concept accuracy vs n_concepts  — shows *why* the gap changes

Usage:
  python scripts/compare_concept_scaling.py
  python scripts/compare_concept_scaling.py --seeds 3 --total_timesteps 500000
"""

import argparse, json, os, random, sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback
from gymnasium.envs.registration import register
import gymnasium as gym

sys.path.insert(0, os.path.dirname(__file__))
from custom_dynamic_obstacles_env import CustomDynamicObstaclesEnv
from Minigrid_train import DynamicObstaclesEnvWrapper, set_random_seed

# ---------------------------------------------------------------------------
# Concept configurations to sweep  (the x-axis of the scaling plot)
# ---------------------------------------------------------------------------

CONCEPT_CONFIGS = [
    {'grid_size': 5, 'concept_version': 1, 'label': 'v1 / 5×5\n(5 concepts)'},
    {'grid_size': 5, 'concept_version': 2, 'label': 'v2 / 5×5\n(9 concepts)'},
    {'grid_size': 5, 'concept_version': 3, 'label': 'v3 / 5×5\n(11 concepts)'},
    {'grid_size': 6, 'concept_version': 3, 'label': 'v3 / 6×6\n(13 concepts)'},
]

SEEDS = [123, 456, 789, 1011, 1213]

# ---------------------------------------------------------------------------
# Callback: track reward + concept accuracy checkpoints
# ---------------------------------------------------------------------------

class ScalingCallback(BaseCallback):
    """Records mean reward and concept accuracy at regular intervals."""

    def __init__(self, eval_env, eval_freq: int, n_eval_episodes: int = 20):
        super().__init__(verbose=0)
        self.eval_env        = eval_env
        self.eval_freq       = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.timesteps:         list[int]   = []
        self.rewards:           list[float] = []
        self.concept_accs:      list[float] = []  # from tensorboard logger
        self._last_eval = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_freq:
            mean_r, _ = evaluate_policy(
                self.model, self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True, warn=False,
            )
            self.timesteps.append(self.num_timesteps)
            self.rewards.append(float(mean_r))

            # Concept accuracy is logged by ppo.py as "train/concept_overall"
            acc = self.model.logger.name_to_value.get('train/concept_overall', float('nan'))
            self.concept_accs.append(float(acc))

            self._last_eval = self.num_timesteps
        return True


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

_registered: set = set()

def _env_id(grid_size):
    return f'MiniGrid-Custom-Dynamic-Obstacles-{grid_size}x{grid_size}-v0'

def _ensure_registered(grid_size):
    eid = _env_id(grid_size)
    if eid not in _registered:
        register(
            id=eid,
            entry_point='custom_dynamic_obstacles_env:CustomDynamicObstaclesEnv',
            kwargs={'size': grid_size, 'n_obstacles': grid_size // 2},
        )
        _registered.add(eid)

def make_envs(grid_size, concept_version, n_envs, seed, rows=160):
    _ensure_registered(grid_size)
    eid = _env_id(grid_size)
    vec = make_vec_env(
        eid, n_envs=n_envs, seed=seed,
        env_kwargs={'highlight': False},
        wrapper_class=DynamicObstaclesEnvWrapper,
        wrapper_kwargs={'ROWS': rows, 'COLS': rows, 'concept_version': concept_version},
    )
    single = gym.make(eid, render_mode='rgb_array', highlight=False)
    single = DynamicObstaclesEnvWrapper(single, rows, rows, concept_version=concept_version)
    single.reset(seed=seed)
    return vec, single


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_one(cfg, bottleneck_type, seed, args):
    grid_size      = cfg['grid_size']
    concept_version = cfg['concept_version']

    set_random_seed(seed)
    vec_env, single_env = make_envs(grid_size, concept_version, args.num_envs, seed)

    policy_kwargs = {
        'concept_dim':            len(single_env.get_concept()),
        'task_types':             single_env.task_types,
        'num_classes':            single_env.num_classes,
        'concept_names':          single_env.concept_names,
        'share_features_extractor': True,
        'net_arch':               dict(pi=[64, 64], vf=[64, 64]),
        'focal_loss':             False,
        'bottleneck_type':        bottleneck_type,
        'lane_emb_size':          args.lane_emb_size,
        'lane_non_concept_dim':   args.lane_non_concept_dim,
    }

    model = PPO(
        'CnnPolicy', vec_env,
        n_steps=512, n_epochs=10,
        learning_rate=lambda p: 3e-4 * p,
        ent_coef=0.01,
        clip_range=lambda p: 0.1 * p,
        batch_size=256,
        verbose=0,
        seed=seed,
        policy_kwargs=policy_kwargs,
        concept_loss_type='vanilla_freeze',
        con_coef=0.5,
        intervention=False,
        non_vectorized_env=single_env,
        num_samples=args.num_samples,
        accept_rate=1.0,
        active_learning=False,
        unlabeled_set_ratio=10,
        model_ensembles=5,
        gpt4o=False,
        hashing=True,
    )

    cb = ScalingCallback(vec_env, eval_freq=args.eval_freq, n_eval_episodes=args.n_eval_episodes)
    model.learn(
        total_timesteps=args.total_timesteps,
        query_num_times=1,
        query_labels_per_time=args.num_samples,
        callback=cb,
    )

    final_mean, final_std = evaluate_policy(
        model, vec_env, n_eval_episodes=50, deterministic=True, warn=False
    )
    # Final concept accuracy from last logged value
    final_acc = model.logger.name_to_value.get('train/concept_overall', float('nan'))

    vec_env.close()
    single_env.close()

    return {
        'n_concepts':     len(single_env.task_types),
        'timesteps':      cb.timesteps,
        'rewards':        cb.rewards,
        'concept_accs':   cb.concept_accs,
        'final_mean':     final_mean,
        'final_std':      final_std,
        'final_acc':      float(final_acc),
    }


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------

def run_sweep(bottleneck_type: str, args, seeds: list) -> list[list[dict]]:
    """Returns list[cfg_idx][seed_idx] of result dicts."""
    all_results = []
    for ci, cfg in enumerate(CONCEPT_CONFIGS):
        cfg_results = []
        print(f'\n  Config {ci+1}/{len(CONCEPT_CONFIGS)}: {cfg["label"].replace(chr(10)," ")}')
        for si, seed in enumerate(seeds):
            print(f'    [{bottleneck_type}] seed={seed} ...', end='', flush=True)
            t0 = time.time()
            r = train_one(cfg, bottleneck_type, seed, args)
            elapsed = time.time() - t0
            print(f'  reward={r["final_mean"]:.3f}  acc={r["final_acc"]:.3f}  ({elapsed/60:.1f}m)')
            cfg_results.append(r)
        all_results.append(cfg_results)
    return all_results


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def aggregate(cfg_results: list[dict]):
    """Given list of seed results for one config, return (mean, std) scalars."""
    finals = [r['final_mean'] for r in cfg_results]
    accs   = [r['final_acc']  for r in cfg_results]
    return (np.mean(finals), np.std(finals),
            np.nanmean(accs),  np.nanstd(accs))


def get_n_concepts_list(std_sweep):
    return [results[0]['n_concepts'] for results in std_sweep]


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_scaling(std_sweep, lane_sweep, save_path, args):
    xs   = get_n_concepts_list(std_sweep)
    x_pos = np.arange(len(xs))

    std_means,  std_stds,  std_accs,  std_acc_stds  = zip(*[aggregate(r) for r in std_sweep])
    lane_means, lane_stds, lane_accs, lane_acc_stds = zip(*[aggregate(r) for r in lane_sweep])
    gaps      = [l - s for l, s in zip(lane_means, std_means)]
    gap_stds  = [np.sqrt(ls**2 + ss**2) for ls, ss in zip(lane_stds, std_stds)]

    COL_STD  = '#2196F3'
    COL_LANE = '#FF5722'
    COL_GAP  = '#4CAF50'

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        f'Scaling with Number of Concepts — DynamicObstacles\n'
        f'({len(args.seeds_list)} seeds × {args.total_timesteps:,} steps, '
        f'lane e={args.lane_emb_size} n={args.lane_non_concept_dim})',
        fontsize=12, fontweight='bold',
    )
    xlabels = [c['label'] for c in CONCEPT_CONFIGS]

    # ---- Panel A: reward vs n_concepts ------------------------------------
    ax = axes[0]
    ax.set_title('(a)  Final Reward vs Concept Count', fontsize=11)
    ax.errorbar(x_pos, std_means,  yerr=std_stds,  fmt='o-', color=COL_STD,
                linewidth=2, markersize=7, capsize=5, label='Standard (argmax)')
    ax.errorbar(x_pos, lane_means, yerr=lane_stds, fmt='s-', color=COL_LANE,
                linewidth=2, markersize=7, capsize=5, label='Lane (weighted emb)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel('Mean episode reward (50 ep)')
    ax.set_xlabel('Concept configuration  →  more concepts')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Panel B: gap (lane − standard) -----------------------------------
    ax = axes[1]
    ax.set_title('(b)  Gap: Lane − Standard  (hypothesis plot)', fontsize=11)
    bar_colors = [COL_LANE if g > 0 else COL_STD for g in gaps]
    bars = ax.bar(x_pos, gaps, color=bar_colors, alpha=0.75, width=0.55)
    ax.errorbar(x_pos, gaps, yerr=gap_stds, fmt='none', color='black',
                capsize=6, linewidth=1.5)
    ax.axhline(0, color='black', linewidth=1, linestyle='--')
    for bar, g in zip(bars, gaps):
        yoff = 0.005 if g >= 0 else -0.015
        va   = 'bottom' if g >= 0 else 'top'
        ax.text(bar.get_x() + bar.get_width()/2, g + yoff,
                f'{g:+.3f}', ha='center', va=va, fontsize=10, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel('Δ reward  (+ = Lane wins)')
    ax.set_xlabel('Concept configuration  →  more concepts')
    ax.grid(True, axis='y', alpha=0.3)

    # Trend annotation
    if len(gaps) >= 2:
        m = np.polyfit(range(len(gaps)), gaps, 1)[0]
        trend = f'Trend: {"↑ gap grows" if m > 0.005 else ("↓ gap shrinks" if m < -0.005 else "→ gap stable")}'
        ax.set_xlabel(f'← more concepts →\n{trend}', fontsize=10, fontweight='bold')

    # ---- Panel C: concept accuracy ----------------------------------------
    ax = axes[2]
    ax.set_title('(c)  Concept Accuracy vs Concept Count', fontsize=11)
    ax.errorbar(x_pos, std_accs,  yerr=std_acc_stds,  fmt='o-', color=COL_STD,
                linewidth=2, markersize=7, capsize=5, label='Standard')
    ax.errorbar(x_pos, lane_accs, yerr=lane_acc_stds, fmt='s-', color=COL_LANE,
                linewidth=2, markersize=7, capsize=5, label='Lane')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel('Mean concept classification accuracy')
    ax.set_xlabel('Concept configuration  →  more concepts')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(1.0, color='gray', linewidth=0.8, linestyle=':')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'\nPlot saved → {save_path}')


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def print_table(std_sweep, lane_sweep, args):
    xs = get_n_concepts_list(std_sweep)
    w  = 72
    print()
    print('=' * w)
    print(f'{"CONCEPT SCALING RESULTS":^{w}}')
    print(f'  seeds={len(args.seeds_list)}  steps={args.total_timesteps:,}  labels={args.num_samples}')
    print('=' * w)
    print(f'  {"Config":<18} {"n_concepts":>10} {"Standard":>12} {"Lane":>12} {"Gap":>10} {"Winner"}')
    print(f'  {"-"*68}')

    gaps = []
    for cfg, std_r, lane_r in zip(CONCEPT_CONFIGS, std_sweep, lane_sweep):
        n  = std_r[0]['n_concepts']
        sm = np.mean([r['final_mean'] for r in std_r])
        ss = np.std([r['final_mean']  for r in std_r])
        lm = np.mean([r['final_mean'] for r in lane_r])
        ls = np.std([r['final_mean']  for r in lane_r])
        g  = lm - sm
        gaps.append(g)
        winner = 'Lane ↑' if g > 0 else 'Std  ↑'
        label  = cfg['label'].replace('\n', ' ')
        print(f'  {label:<18} {n:>10}  '
              f'{sm:>6.3f}±{ss:.3f}  {lm:>6.3f}±{ls:.3f}  {g:>+8.3f}  {winner}')

    print(f'  {"-"*68}')
    # trend
    if len(gaps) >= 2:
        slope = np.polyfit(range(len(gaps)), gaps, 1)[0]
        direction = 'GROWS' if slope > 0.003 else ('SHRINKS' if slope < -0.003 else 'STABLE')
        print(f'\n  Gap trend as concepts increase: {direction}  (slope={slope:+.4f}/concept-config)')
        if direction == 'GROWS':
            print('  → Hypothesis SUPPORTED: Lane advantage increases with more concepts.')
        elif direction == 'SHRINKS':
            print('  → Hypothesis NOT supported: Standard catches up at higher concept counts.')
        else:
            print('  → Hypothesis INCONCLUSIVE: gap does not change significantly.')
    print('=' * w)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',               type=int, default=3)
    parser.add_argument('--total_timesteps',     type=int, default=1_000_000)
    parser.add_argument('--num_samples',         type=int, default=500)
    parser.add_argument('--num_envs',            type=int, default=8)
    parser.add_argument('--eval_freq',           type=int, default=100_000)
    parser.add_argument('--n_eval_episodes',     type=int, default=20)
    parser.add_argument('--lane_emb_size',       type=int, default=16)
    parser.add_argument('--lane_non_concept_dim',type=int, default=64)
    parser.add_argument('--output_dir',          type=str, default='comparison_results')
    parser.add_argument('--configs',             type=str, default='all',
                        help='Comma-separated indices of CONCEPT_CONFIGS to run (e.g. "0,2,3"), '
                             'or "all"')
    args = parser.parse_args()

    args.seeds_list = SEEDS[:args.seeds]
    os.makedirs(args.output_dir, exist_ok=True)

    # Optionally run a subset of configs (useful for quick tests)
    global CONCEPT_CONFIGS
    if args.configs != 'all':
        indices = [int(i) for i in args.configs.split(',')]
        CONCEPT_CONFIGS = [CONCEPT_CONFIGS[i] for i in indices]

    print(f'Concept scaling sweep: {len(CONCEPT_CONFIGS)} configs × '
          f'{args.seeds} seeds × 2 methods = '
          f'{len(CONCEPT_CONFIGS) * args.seeds * 2} runs')
    print('Configs:', [c["label"].replace("\n"," ") for c in CONCEPT_CONFIGS])

    # ---- Run both sweeps --------------------------------------------------
    print('\n\n>>> STANDARD BOTTLENECK <<<')
    std_sweep  = run_sweep('standard', args, args.seeds_list)

    print('\n\n>>> LANE BOTTLENECK <<<')
    lane_sweep = run_sweep('lane', args, args.seeds_list)

    # ---- Save raw results -------------------------------------------------
    result_path = os.path.join(args.output_dir, 'scaling_results.json')
    with open(result_path, 'w') as f:
        json.dump({'standard': std_sweep, 'lane': lane_sweep, 'args': vars(args)}, f, indent=2)
    print(f'\nRaw results → {result_path}')

    # ---- Print table + plot -----------------------------------------------
    print_table(std_sweep, lane_sweep, args)

    plot_path = os.path.join(args.output_dir, 'scaling_comparison.png')
    plot_scaling(std_sweep, lane_sweep, plot_path, args)


if __name__ == '__main__':
    main()
