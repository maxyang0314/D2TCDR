import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Beta


# ==========================================
# E8: Joint User-Item State Encoder
# ==========================================

class DebiasAgent(nn.Module):

    def __init__(
        self,
        input_dim=256,
        state_dim='8',
        hidden_dim=32
    ):

        super().__init__()

        state_dim = str(state_dim)

        if state_dim not in {
            '2', '4', '8', '16', '32', 'raw'
        }:

            raise ValueError(
                f'Invalid state dimension: {state_dim}'
            )

        self.state_dim = (
            input_dim
            if state_dim == 'raw'
            else int(state_dim)
        )

        # ==================================
        # 1. Joint State Encoder
        # ==================================

        if state_dim == 'raw':

            # E8-Raw: no dimensionality reduction
            self.joint_encoder = nn.Identity()

        else:

            # E8-D2 / D4 / D8 / D16 / D32
            self.joint_encoder = nn.Sequential(

                nn.Linear(input_dim, 64),
                nn.ReLU(),

                nn.Linear(64, 32),
                nn.ReLU(),

                nn.Linear(
                    32,
                    self.state_dim
                )

            )

        # ==================================
        # 2. Policy Network
        # ==================================

        self.policy = nn.Sequential(

            nn.Linear(
                self.state_dim,
                hidden_dim
            ),

            nn.LayerNorm(hidden_dim),

            nn.ReLU(),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.ReLU()

        )

        # ==================================
        # 3. Beta Distribution Head
        # ==================================

        self.weight_head = nn.Linear(
            hidden_dim,
            2
        )

    # ======================================
    # Forward
    # ======================================

    def forward(self, raw_features):

        # Frozen features -> Compact State
        state = self.joint_encoder(
            raw_features.detach()
        )

        # Compact State -> Policy Hidden
        hidden = self.policy(state)

        # Beta distribution parameters
        a, b = (
            F.softplus(
                self.weight_head(hidden)
            ) + 1.0
        ).unbind(dim=-1)

        return Beta(a, b)


# ==========================================
# Per-sample Action Sampling
# ==========================================

def sample_actions(
    agent,
    raw_features,
    eligible_mask,
    frequency,
    training=True
):

    # Default weight = 1
    sample_weights = torch.ones(
        raw_features.size(0),
        dtype=raw_features.dtype,
        device=raw_features.device
    )

    # Identify Tail-next Samples
    tail_indices = torch.where(
        eligible_mask
    )[0]

    # No Tail Sample in current batch
    if tail_indices.numel() == 0:

        return (
            sample_weights,
            None,
            raw_features.new_empty((0,))
        )

    # Per-sample Beta distribution
    distribution = agent(
        raw_features[tail_indices]
    )

    # ======================================
    # Training: sample alpha
    # ======================================

    if training:

        alphas = distribution.sample().clamp(
            1e-6,
            1.0 - 1e-6
        )

        log_prob = distribution.log_prob(
            alphas
        ).mean()

    # ======================================
    # Deterministic action, if needed
    # ======================================

    else:

        alphas = distribution.mean

        log_prob = None

    # ======================================
    # Loss Reweighting
    # ======================================

    sample_weights[tail_indices] = (
        1.0
        + alphas.detach()
        * (
            1.0 - frequency[tail_indices]
        )
    )

    return (
        sample_weights.detach(),
        log_prob,
        alphas.detach()
    )