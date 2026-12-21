import hashlib

import torch


def tensor_hash(t: torch.Tensor, length: int = 16) -> str:
    """SHA256 of the raw bytes of a tensor, cut to length hex characters.

    Two tensors get the same hash only if every byte matches. Values that compare
    equal but differ in bits, like 0.0 and -0.0, get different hashes.
    This is the same hash the step 1 notebook used, so results can be compared.
    """
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:length]
