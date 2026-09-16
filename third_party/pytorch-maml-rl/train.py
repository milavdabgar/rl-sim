# PORTED (2026-07-25): gym -> gymnasium.
import gymnasium as gym
import torch
import json
import os
import yaml
import numpy as np
from tqdm import trange

import maml_rl.envs
from maml_rl.metalearners import MAMLTRPO
from maml_rl.baseline import LinearFeatureBaseline
from maml_rl.samplers import MultiTaskSampler
from maml_rl.utils.helpers import get_policy_for_env, get_input_size
from maml_rl.utils.reinforcement_learning import get_returns


def main(args):
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    if args.output_folder is not None:
        if not os.path.exists(args.output_folder):
            os.makedirs(args.output_folder)
        policy_filename = os.path.join(args.output_folder, 'policy.th')
        config_filename = os.path.join(args.output_folder, 'config.json')
        # ADDED (2026-07-25): upstream computes train/valid returns per batch
        # but never persists them (its own docstring says so) - added here
        # so the reward curve can be independently verified after the fact,
        # not just eyeballed off the tqdm bar.
        metrics_filename = os.path.join(args.output_folder, 'metrics.jsonl')
        # ADDED (2026-09-10): append when resuming so a later analysis pass
        # sees the full history, not just batches from this invocation.
        metrics_file = open(metrics_filename, 'a' if args.resume is not None else 'w')

        with open(config_filename, 'w') as f:
            config.update(vars(args))
            json.dump(config, f, indent=2)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    env = gym.make(config['env-name'], **config.get('env-kwargs', {}))
    env.close()

    # Policy
    policy = get_policy_for_env(env,
                                hidden_sizes=config['hidden-sizes'],
                                nonlinearity=config['nonlinearity'])
    # ADDED (2026-09-10): upstream has no resume support at all -- every
    # invocation starts a fresh random policy and a batch counter at 0,
    # so stopping a long run (e.g. for a hardware swap) throws away
    # everything trained so far. --resume loads a previously-saved
    # policy.th (see the "Save policy" block below -- it's overwritten
    # after every batch, so any completed batch's weights are safe to
    # resume from) and continues the batch numbering in metrics.jsonl so
    # a later analysis pass can tell resumed batches from a fresh run.
    start_batch = 0
    if args.resume is not None:
        with open(args.resume, 'rb') as f:
            policy.load_state_dict(torch.load(f, map_location='cpu'))
        print(f'Resumed policy from {args.resume}')
        if args.resume_batch is not None:
            start_batch = args.resume_batch
    policy.share_memory()

    # Baseline
    baseline = LinearFeatureBaseline(get_input_size(env))

    # Sampler
    sampler = MultiTaskSampler(config['env-name'],
                               env_kwargs=config.get('env-kwargs', {}),
                               batch_size=config['fast-batch-size'],
                               policy=policy,
                               baseline=baseline,
                               env=env,
                               seed=args.seed,
                               num_workers=args.num_workers)

    metalearner = MAMLTRPO(policy,
                           fast_lr=config['fast-lr'],
                           first_order=config['first-order'],
                           device=args.device)

    num_iterations = 0
    for batch in trange(start_batch, config['num-batches']):
        tasks = sampler.sample_tasks(num_tasks=config['meta-batch-size'])
        futures = sampler.sample_async(tasks,
                                       num_steps=config['num-steps'],
                                       fast_lr=config['fast-lr'],
                                       gamma=config['gamma'],
                                       gae_lambda=config['gae-lambda'],
                                       device=args.sampler_device)
        logs = metalearner.step(*futures,
                                max_kl=config['max-kl'],
                                cg_iters=config['cg-iters'],
                                cg_damping=config['cg-damping'],
                                ls_max_steps=config['ls-max-steps'],
                                ls_backtrack_ratio=config['ls-backtrack-ratio'])

        train_episodes, valid_episodes = sampler.sample_wait(futures)
        num_iterations += sum(sum(episode.lengths) for episode in train_episodes[0])
        num_iterations += sum(sum(episode.lengths) for episode in valid_episodes)
        train_returns = get_returns(train_episodes[0])
        valid_returns = get_returns(valid_episodes)
        logs.update(tasks=tasks,
                    num_iterations=num_iterations,
                    train_returns=train_returns,
                    valid_returns=valid_returns)

        # Save policy
        if args.output_folder is not None:
            with open(policy_filename, 'wb') as f:
                torch.save(policy.state_dict(), f)

            metrics_file.write(json.dumps({
                'batch': batch,
                'num_iterations': num_iterations,
                'train_return_mean': float(np.mean(train_returns)),
                'valid_return_mean': float(np.mean(valid_returns)),
                'loss_before': float(np.mean(logs['loss_before'])),
                'loss_after': float(np.mean(logs.get('loss_after', logs['loss_before']))),
                'kl_before': float(np.mean(logs['kl_before'])),
                'kl_after': float(np.mean(logs.get('kl_after', logs['kl_before']))),
                # line search in MAMLTRPO.step() falls through without
                # setting loss_after/kl_after if no improving step was found
                'line_search_failed': 'loss_after' not in logs,
            }) + '\n')
            metrics_file.flush()

    if args.output_folder is not None:
        metrics_file.close()


if __name__ == '__main__':
    import argparse
    import multiprocessing as mp

    # PORTED (2026-07-25): must be 'spawn', not the 'fork' this repo
    # originally assumed (Python's own Linux default also moved off 'fork'
    # in newer versions). Reason: as soon as anything in the *parent*
    # process touches torch.cuda (even just `is_available()`, as happens a
    # few lines below), PyTorch refuses to let a *forked* child touch CUDA
    # again - "Cannot re-initialize CUDA in forked subprocess" - which is
    # fatal here since SamplerWorker does real GPU work with --use-cuda.
    # 'spawn' avoids that, at the cost of requiring every object crossing
    # the process boundary (SamplerWorker's envs, policy, baseline, ...) to
    # be picklable; see the EzPickle fixes in envs/mujoco/{ant,half_cheetah}.py
    # for the one place that wasn't.
    mp.set_start_method('spawn')

    parser = argparse.ArgumentParser(description='Reinforcement learning with '
        'Model-Agnostic Meta-Learning (MAML) - Train')

    parser.add_argument('--config', type=str, required=True,
        help='path to the configuration file.')

    # Miscellaneous
    misc = parser.add_argument_group('Miscellaneous')
    misc.add_argument('--output-folder', type=str,
        help='name of the output folder')
    misc.add_argument('--resume', type=str, default=None,
        help='ADDED (2026-09-10): path to a policy.th checkpoint to resume '
        'training from (e.g. <old-output-folder>/policy.th). Loads the '
        'policy weights only -- the sampler/baseline/optimizer state is '
        'reinitialized fresh, which is fine for MAML-TRPO since it has no '
        'persistent optimizer momentum across batches. Pair with '
        '--resume-batch to continue the batch count/metrics.jsonl history '
        'correctly instead of restarting numbering at 0.')
    misc.add_argument('--resume-batch', type=int, default=None,
        help='batch number to resume counting from (typically the last '
        'completed batch + 1 from the run being resumed, i.e. the line '
        'count of its metrics.jsonl). Only meaningful with --resume.')
    misc.add_argument('--seed', type=int, default=None,
        help='random seed')
    misc.add_argument('--num-workers', type=int, default=mp.cpu_count() - 1,
        help='number of workers for trajectories sampling (default: '
             '{0})'.format(mp.cpu_count() - 1))
    misc.add_argument('--use-cuda', action='store_true',
        help='use cuda (default: false, use cpu). WARNING: Full upport for cuda '
        'is not guaranteed. Using CPU is encouraged.')
    misc.add_argument('--sampler-cuda', action='store_true',
        help='also run the per-worker trajectory sampling / fast-adaptation '
        'on cuda (default: false, workers stay on CPU even with --use-cuda). '
        'ADDED (2026-07-25): found that running many spawned worker '
        'processes concurrently on the GPU causes one worker to '
        'nondeterministically hang indefinitely (reproduced: 500-batch run '
        'stalled solid after 67 batches, one of 11 workers pegged at ~95% '
        'CPU with zero progress for 50+ min while the other 10 sat idle; a '
        '150s/728-trial CPU-only stress test of the same rollout code found '
        'zero hangs/NaNs, pointing at GPU multi-process contention rather '
        'than an algorithmic bug). Sampling is small-batch/CPU-bound anyway '
        '(matches this repo\'s own "CPU encouraged" guidance); the actual '
        'network update (MAMLTRPO.step, the TRPO meta-gradient) still runs '
        'on --use-cuda\'s device regardless of this flag, in the single '
        'main process where GPU use has run stably.')

    args = parser.parse_args()
    args.device = ('cuda' if (torch.cuda.is_available()
                   and args.use_cuda) else 'cpu')
    args.sampler_device = (args.device if args.sampler_cuda else 'cpu')

    main(args)
