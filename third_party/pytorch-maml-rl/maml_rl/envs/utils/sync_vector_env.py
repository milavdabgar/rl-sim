import numpy as np

from gymnasium.vector.utils import concatenate, create_empty_array

# PORTED (2026-07-25): upstream subclassed `gym.vector.SyncVectorEnv`
# (pre-0.26), which spoke the old non-autoreset 4-tuple step API that the
# rest of this codebase (multi_task_sampler.py, episode.py) is written
# against: step envs one batch at a time, skip envs that are already done
# (rather than auto-resetting them), and track a `dones` bool array.
#
# gymnasium's SyncVectorEnv is a different animal: 5-tuple
# (obs, reward, terminated, truncated, info) steps, and it auto-resets each
# sub-env internally the moment it's done - which actively conflicts with
# the batch_ids/variable-length-episode bookkeeping this file's step_wait
# depends on. Rather than fight that by subclassing and monkeypatching, this
# is a small standalone reimplementation that composes plain gymnasium envs
# directly and reproduces the old contract explicitly. `concatenate()`'s
# argument order also changed upstream (space now comes first).
class SyncVectorEnv:
    def __init__(self,
                 env_fns,
                 observation_space=None,
                 action_space=None,
                 **kwargs):
        self.envs = [env_fn() for env_fn in env_fns]
        self.num_envs = len(self.envs)

        self.observation_space = observation_space or self.envs[0].observation_space
        self.action_space = action_space or self.envs[0].action_space
        self.single_observation_space = self.observation_space
        self.single_action_space = self.action_space

        for env in self.envs:
            if not hasattr(env.unwrapped, 'reset_task'):
                raise ValueError('The environment provided is not a '
                                 'meta-learning environment. It does not have '
                                 'the method `reset_task` implemented.')

        self._dones = np.zeros((self.num_envs,), dtype=bool)
        self._seeds = [None for _ in range(self.num_envs)]
        self._actions = None

    @property
    def dones(self):
        return self._dones

    def seed(self, seeds=None):
        # gymnasium envs seed via reset(seed=...) rather than a standalone
        # seed() call, so stash the seeds and apply them on the next reset().
        if seeds is None:
            seeds = [None for _ in range(self.num_envs)]
        elif isinstance(seeds, int):
            seeds = [seeds + i for i in range(self.num_envs)]
        assert len(seeds) == self.num_envs
        self._seeds = list(seeds)

    def reset_task(self, task):
        for env in self.envs:
            env.unwrapped.reset_task(task)

    def reset(self):
        observations_list = [
            env.reset(seed=seed)[0] for env, seed in zip(self.envs, self._seeds)
        ]
        # Match the old one-shot gym `.seed()` semantics: only apply an
        # explicit seed on the first reset after it's set.
        self._seeds = [None for _ in range(self.num_envs)]
        self._dones = np.zeros((self.num_envs,), dtype=bool)

        observations = create_empty_array(self.single_observation_space,
                                          n=self.num_envs,
                                          fn=np.zeros)
        concatenate(self.single_observation_space, observations_list, observations)
        return observations

    def step(self, actions):
        self._actions = actions
        return self.step_wait()

    def step_wait(self):
        observations_list, infos = [], []
        batch_ids, j = [], 0
        num_actions = len(self._actions)
        rewards = np.zeros((num_actions,), dtype=np.float64)
        for i, env in enumerate(self.envs):
            if self._dones[i]:
                continue

            action = self._actions[j]
            observation, rewards[j], terminated, truncated, info = env.step(action)
            self._dones[i] = terminated or truncated
            batch_ids.append(i)

            if not self._dones[i]:
                observations_list.append(observation)
                infos.append(info)
            j += 1
        assert num_actions == j

        if observations_list:
            observations = create_empty_array(self.single_observation_space,
                                              n=len(observations_list),
                                              fn=np.zeros)
            concatenate(self.single_observation_space,
                        observations_list,
                        observations)
        else:
            observations = None

        return (observations, rewards, np.copy(self._dones),
                {'batch_ids': batch_ids, 'infos': infos})

    def close(self):
        for env in self.envs:
            env.close()
