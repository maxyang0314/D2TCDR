from collections import Counter
import math
import torch


# ==========================================
# 1. Target Item Frequency
# ==========================================

def build_target_frequency(train_data):

    counter = Counter(
        int(item)
        for item in train_data['next']
        if int(item) != 0
    )

    if not counter:
        raise ValueError('Training targets are empty.')

    max_frequency = max(counter.values())

    return counter, max_frequency


# ==========================================
# 2. Frequency and Tail Eligibility
# ==========================================

def build_weight_inputs(
    batch_df,
    tail_items,
    target_counter,
    max_frequency,
    device
):

    targets = [
        int(item)
        for item in batch_df['next']
    ]

    denominator = math.log1p(max_frequency)

    frequency = torch.tensor(
        [
            math.log1p(target_counter.get(item, 0))
            / denominator
            for item in targets
        ],
        dtype=torch.float32,
        device=device
    )

    eligible = torch.tensor(
        [
            item in tail_items
            for item in targets
        ],
        dtype=torch.bool,
        device=device
    )

    return frequency, eligible


# ==========================================
# 3. Frozen User-Item Feature Extraction
# ==========================================

@torch.no_grad()
def build_frozen_features(
    frozen_model,
    train_data,
    args
):

    device = torch.device(args.device)

    frozen_model.eval()

    frozen_model.requires_grad_(False)

    cuda_devices = (
        [torch.cuda.current_device()]
        if device.type == 'cuda'
        else []
    )

    chunks = []

    # Fix diffusion noise and preserve training RNG
    with torch.random.fork_rng(
        devices=cuda_devices
    ):

        torch.manual_seed(
            args.random_seed + 1707
        )

        for start in range(
            0,
            len(train_data),
            args.batch_size
        ):

            batch = train_data.iloc[
                start:start + args.batch_size
            ]

            # History sequence
            seq = torch.as_tensor(
                batch['seq'].tolist(),
                dtype=torch.long,
                device=device
            )

            # Ground-truth next item
            target = torch.as_tensor(
                batch['next'].tolist(),
                dtype=torch.long,
                device=device
            )

            # Native D2TCDR inference representation
            _, history, _, _, _, _, _ = frozen_model(
                seq,
                None,
                None,
                False,
                args,
                0,
                train_flag=False
            )

            # Next Item Embedding
            next_emb = (
                frozen_model.target_embeddings(
                    target
                )
            )

            # Joint raw representation
            features = torch.cat(
                [history, next_emb],
                dim=-1
            )

            if (
                features.ndim != 2
                or not torch.isfinite(features).all()
            ):
                raise RuntimeError(
                    'Invalid frozen representation.'
                )

            # Store fixed features on CPU
            chunks.append(
                features.cpu()
            )

    return torch.cat(
        chunks,
        dim=0
    )

def build_hpr(batch_df, popular_items, device):
    """
    Historical Popular Ratio (HPR).
    Same definition as the original Agent.
    """

    hpr_values = []

    for history in batch_df['seq']:

        # Remove padding items
        valid_history = [
            int(item)
            for item in history
            if int(item) != 0
        ]

        # Historical Popular Ratio
        if valid_history:

            hpr = sum(
                item in popular_items
                for item in valid_history
            ) / len(valid_history)

        else:

            hpr = 0.0

        hpr_values.append(hpr)

    return torch.tensor(
        hpr_values,
        dtype=torch.float32,
        device=device
    )