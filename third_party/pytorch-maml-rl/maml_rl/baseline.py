import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

class LinearFeatureBaseline(nn.Module):
    """Linear baseline based on handcrafted features, as described in [1] 
    (Supplementary Material 2).

    [1] Yan Duan, Xi Chen, Rein Houthooft, John Schulman, Pieter Abbeel, 
        "Benchmarking Deep Reinforcement Learning for Continuous Control", 2016 
        (https://arxiv.org/abs/1604.06778)
    """
    def __init__(self, input_size, reg_coeff=1e-5):
        super(LinearFeatureBaseline, self).__init__()
        self.input_size = input_size
        self._reg_coeff = reg_coeff

        self.weight = nn.Parameter(torch.Tensor(self.feature_size,),
                                   requires_grad=False)
        self.weight.data.zero_()
        # PORTED (2026-07-25): register as a buffer (was a plain attribute)
        # so `.to(device)` moves it along with `weight` - needed since
        # nothing else in this codebase ever moved a bare instance attribute
        # to the sampling device, which broke the `XT_X + reg_coeff * eye`
        # line below whenever sampling ran on GPU.
        self.register_buffer('_eye', torch.eye(self.feature_size, dtype=torch.float32))

    @property
    def feature_size(self):
        return 2 * self.input_size + 4

    def _feature(self, episodes):
        ones = episodes.mask.unsqueeze(2)
        observations = episodes.observations
        # PORTED (2026-07-25): torch.arange() defaults to CPU; `ones` lives
        # on `episodes.device`, which is 'cuda' when sampling on GPU. This
        # upstream bug only surfaces with --use-cuda (never hit on the CPU
        # path the original README steers people towards).
        time_step = torch.arange(len(episodes), device=ones.device).view(-1, 1, 1) * ones / 100.0

        return torch.cat([
            observations,
            observations ** 2,
            time_step,
            time_step ** 2,
            time_step ** 3,
            ones
        ], dim=2)

    def fit(self, episodes):
        # sequence_length * batch_size x feature_size
        featmat = self._feature(episodes).view(-1, self.feature_size)
        # sequence_length * batch_size x 1
        returns = episodes.returns.view(-1, 1)

        # Remove blank (all-zero) episodes that only exist because episode lengths vary
        flat_mask = episodes.mask.flatten()
        flat_mask_nnz = torch.nonzero(flat_mask)
        featmat = featmat[flat_mask_nnz].view(-1, self.feature_size)
        returns = returns[flat_mask_nnz].view(-1, 1)

        reg_coeff = self._reg_coeff
        XT_y = torch.matmul(featmat.t(), returns)
        XT_X = torch.matmul(featmat.t(), featmat)
        for _ in range(5):
            try:
                # PORTED (2026-07-25): torch.lstsq was removed (deprecated
                # since 1.9). torch.linalg.lstsq (the general replacement)
                # requires MAGMA for GPU tensors, which this torch build
                # wasn't compiled with ("MAGMA library not found in
                # compilation") - that RuntimeError was getting silently
                # swallowed by the broad `except RuntimeError` below and
                # retried 5 times against an error that doesn't depend on
                # reg_coeff, always ending in the generic "not full-rank"
                # message further down. `XT_X + reg_coeff*eye` is square and
                # (by construction, for reg_coeff > 0) positive-definite, so
                # torch.linalg.solve is both the actually-correct tool here
                # and avoids the MAGMA dependency entirely (uses
                # LU/cuSOLVER-equivalent, not MAGMA).
                coeffs = torch.linalg.solve(XT_X + reg_coeff * self._eye, XT_y)

                # An extra round of increasing regularization eliminated
                # inf or nan in the least-squares solution most of the time
                if torch.isnan(coeffs).any() or torch.isinf(coeffs).any():
                    raise RuntimeError

                break
            except RuntimeError:
                reg_coeff *= 10
        else:
            raise RuntimeError('Unable to solve the normal equations in '
                '`LinearFeatureBaseline`. The matrix X^T*X (with X the design '
                'matrix) is not full-rank, regardless of the regularization '
                '(maximum regularization: {0}).'.format(reg_coeff))
        self.weight.copy_(coeffs.flatten())

    def forward(self, episodes):
        features = self._feature(episodes)
        values = torch.mv(features.view(-1, self.feature_size), self.weight)
        return values.view(features.shape[:2])
