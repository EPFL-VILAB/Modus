"""Shared helpers: model loading, seeding, image resizing, sharding."""
import random
import time

import numpy as np
from PIL import Image

from evaluate.integrity import write_json as write_json


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_inferencer(checkpoint, modality_config):
    """Load the released checkpoint with the public loader and wrap it in the public inferencer."""
    from any2any.any2any_tasks import create_inferencer
    from any2any.load_any2any import load_any2any_model_training_checkpoint

    model, vae_model, tokenizer, new_token_ids, registry = load_any2any_model_training_checkpoint(
        checkpoint_path=checkpoint, model_path=checkpoint, model_name="bagel_from_json",
        init_on_gpu=True, use_ema=False, modality_config_path=modality_config,
    )
    return create_inferencer(model, vae_model, tokenizer, new_token_ids, modality_registry=registry)


def call(inferencer, hyper, **inputs):
    """One inferencer call; moves tensors in `hyper` to the model device first."""
    import torch
    from any2any.any2any_tasks import move_tensors_to_device

    device = next(inferencer.model.parameters()).device
    hyper = move_tensors_to_device(hyper, device)
    with torch.no_grad():
        return inferencer(**inputs, **hyper)


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resize_image(image, mode):
    """mode: None (keep the size) or ["square", S] (resize to S x S, bicubic, aspect ratio not kept)."""
    if not mode:
        return image
    kind, size = mode[0], int(mode[1])
    if kind != "square":
        raise ValueError(f"unsupported resize mode {mode}")
    return image.resize((size, size), Image.BICUBIC)


def shard_indices(n, shard, limit=0):
    """shard = (i, k): every k-th index starting at i; limit > 0 keeps only the first `limit` of them (for quick checks)."""
    i, k = shard
    idx = list(range(n))[i::k]
    return idx[:limit] if limit else idx


def instruction_flags(cfg):
    return dict(
        use_instruction=cfg.get("use_instruction", True),
        use_target_instruction=cfg.get("use_target_instruction", True),
        use_condition_instruction=cfg.get("use_condition_instruction", False),
        do_modality_norm=False,
    )
