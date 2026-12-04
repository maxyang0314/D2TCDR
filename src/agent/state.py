from collections import Counter
import math
import torch
import torch.nn.functional as F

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

# ==========================================
# E10: Shared History Representation
# ==========================================

@torch.no_grad()
def shared_history(model, seq, source=False):

    # 1. Select domain-specific embedding table
    embedding_table = (
        model.souce_embeddings
        if source
        else model.target_embeddings
    )

    # 2. Position embeddings
    positions = torch.arange(
        seq.size(1),
        device=seq.device
    ).unsqueeze(0)

    embeddings = (
        embedding_table(seq)
        + model.position_embeddings(positions)
    )

    # 3. Project into shared latent space
    shared_embeddings = model.shared_layer(
        embeddings
    )

    # 4. Remove padding information
    mask = (seq > 0).unsqueeze(-1)

    # 5. Masked mean pooling
    history_embedding = (
        (shared_embeddings * mask).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1)
    )

    return history_embedding

# ==========================================
# E10: Source Preference Context
# ==========================================

@torch.no_grad()
def build_source_context(
    model,
    source_data,
    target_data,
    args
):

    device = torch.device(args.device)

    tau = args.source_temperature
    chunk_size = args.source_chunk_size

    if tau <= 0 or chunk_size <= 0:
        raise ValueError(
            "Invalid source aggregation settings."
        )

    model.eval()

    # ======================================
    # 1. Select Source Training Histories
    # ======================================

    bank_size = args.source_bank_size

    if bank_size > 0 and len(source_data) > bank_size:

        source_data = source_data.sample(
            n=bank_size,
            random_state=args.random_seed + 2007
        )

    # ======================================
    # 2. Build Source Preference Bank
    # ======================================

    bank_parts = []

    for start in range(
        0,
        len(source_data),
        args.batch_size
    ):

        batch = source_data.iloc[
            start:start + args.batch_size
        ]

        seq = torch.as_tensor(
            batch['seq'].tolist(),
            dtype=torch.long,
            device=device
        )

        # Exclude empty histories
        valid = seq.gt(0).any(dim=1)

        if valid.any():

            source_emb = shared_history(
                model,
                seq[valid],
                source=True
            )

            bank_parts.append(
                source_emb.cpu()
            )

    if not bank_parts:
        raise ValueError(
            "Empty Source preference bank."
        )

    source_bank = torch.cat(
        bank_parts,
        dim=0
    ).float()

    if not torch.isfinite(source_bank).all():
        raise RuntimeError(
            "Invalid Source preference bank."
        )

    print(
        "SOURCE_BANK_SHAPE:",
        tuple(source_bank.shape)
    )

    # ======================================
    # 3. Target-specific Source Aggregation
    # ======================================

    contexts = []

    query_batch_size = min(
        args.batch_size,
        256
    )

    for start in range(
        0,
        len(target_data),
        query_batch_size
    ):

        batch = target_data.iloc[
            start:start + query_batch_size
        ]

        seq = torch.as_tensor(
            batch['seq'].tolist(),
            dtype=torch.long,
            device=device
        )

        # Target query in shared space
        target_shared = shared_history(
            model,
            seq,
            source=False
        ).float()

        query = F.normalize(
            target_shared,
            dim=-1
        )

        numerator = torch.zeros(
            query.size(0),
            source_bank.size(1),
            device=device
        )

        denominator = torch.zeros(
            query.size(0),
            1,
            device=device
        )

        # Process Source Bank in chunks
        for bank_chunk in source_bank.split(
            chunk_size
        ):

            values = bank_chunk.to(device)

            keys = F.normalize(
                values,
                dim=-1
            )

            # Cosine similarity
            similarity = (
                query @ keys.T
            ).clamp(-1, 1)

            # Softmax numerator
            # Shift by 1 for numerical stability
            weights = torch.exp(
                (similarity - 1.0) / tau
            )

            numerator += weights @ values

            denominator += weights.sum(
                dim=1,
                keepdim=True
            )

        if (denominator <= 0).any():
            raise RuntimeError(
                "Source weights underflow. "
                "Increase source_temperature."
            )

        source_context = (
            numerator / denominator
        )

        contexts.append(
            source_context.cpu()
        )

    source_context = torch.cat(
        contexts,
        dim=0
    )

    if not torch.isfinite(source_context).all():
        raise RuntimeError(
            "Invalid Source context."
        )

    # ======================================
    # 4. Optional Shuffled Control
    # ======================================

    if args.source_context == 'shuffled':

        generator = torch.Generator()

        generator.manual_seed(
            args.random_seed + 2107
        )

        permutation = torch.randperm(
            len(source_context),
            generator=generator
        )

        source_context = source_context[
            permutation
        ]

    print(
        "SOURCE_CONTEXT_SHAPE:",
        tuple(source_context.shape)
    )

    print(
        "SOURCE_CONTEXT_FEATURE_STD:",
        source_context.std(
            dim=0,
            unbiased=False
        ).mean().item()
    )

    return source_context