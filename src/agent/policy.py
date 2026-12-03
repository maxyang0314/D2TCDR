import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Beta


# ==========================================
# E8 / E9: User-Item State Encoder
# ==========================================

class DebiasAgent(nn.Module):

    def __init__(
        self,
        input_dim=256,
        state_dim='8',
        hidden_dim=32,
        use_hpr_f=False
    ):

        super().__init__()

        state_dim = str(state_dim)

        if state_dim not in {
            '2', '4', '8', '16', '32', 'raw'
        }:

            raise ValueError(
                f'Invalid state dimension: {state_dim}'
            )

        # ==================================
        # 1. Joint Embedding Dimension
        # ==================================

        self.state_dim = (
            input_dim
            if state_dim == 'raw'
            else int(state_dim)
        )

        # Enable hybrid state
        self.use_hpr_f = bool(use_hpr_f)

        # Final Policy State Dimension
        self.policy_state_dim = (
            self.state_dim
            + (2 if self.use_hpr_f else 0)
        )

        # ==================================
        # 2. Joint State Encoder
        # ==================================

        if state_dim == 'raw':

            self.joint_encoder = nn.Identity()

        else:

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
        # 3. Policy Network
        # ==================================

        self.policy = nn.Sequential(

            nn.Linear(
                self.policy_state_dim,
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
        # 4. Beta Distribution Head
        # ==================================

        self.weight_head = nn.Linear(
            hidden_dim,
            2
        )

    # ======================================
    # Forward
    # ======================================

    def forward(
        self,
        raw_features,
        hpr=None,
        frequency=None
    ):

        # ==================================
        # 1. Learn Compact User-Item State
        # ==================================

        state = self.joint_encoder(
            raw_features.detach()
        )

        # ==================================
        # 2. E9: Add HPR and F
        # ==================================

        if self.use_hpr_f:

            if hpr is None or frequency is None:

                raise ValueError(
                    "Hybrid state requires HPR and F"
                )

            state = torch.cat(

                [
                    state,
                    hpr.detach().reshape(-1, 1),
                    frequency.detach().reshape(-1, 1)
                ],

                dim=-1

            )

        # ==================================
        # 3. Policy Network
        # ==================================

        hidden = self.policy(state)

        # ==================================
        # 4. Beta Distribution
        # ==================================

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
    training=True,
    hpr=None
):

    # Default weight = 1

    sample_weights = torch.ones(
        raw_features.size(0),
        dtype=raw_features.dtype,
        device=raw_features.device
    )

    # ======================================
    # 1. Identify Tail-next Samples
    # ======================================

    tail_indices = torch.where(
        eligible_mask
    )[0]

    # No Tail-next Samples

    if tail_indices.numel() == 0:

        return (
            sample_weights,
            None,
            raw_features.new_empty((0,))
        )

    # ======================================
    # 2. Generate Per-sample Distribution
    # ======================================

    distribution = agent(

        raw_features[tail_indices],

        hpr=(
            None
            if hpr is None
            else hpr[tail_indices]
        ),

        frequency=frequency[tail_indices]

    )

    # ======================================
    # 3. Sample Continuous Action
    # ======================================

    if training:

        alphas = distribution.sample().clamp(
            1e-6,
            1.0 - 1e-6
        )

        log_prob = distribution.log_prob(
            alphas
        ).mean()

    else:

        alphas = distribution.mean

        log_prob = None

    # ======================================
    # 4. Loss Reweighting
    # ======================================

    sample_weights[tail_indices] = (

        1.0
        + alphas.detach()
        * (1.0 - frequency[tail_indices])

    )

    return (
        sample_weights.detach(),
        log_prob,
        alphas.detach()
    )