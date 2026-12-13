"""Swap complete value histories among last-step active pairs with identical visibility."""

import numpy as np
import torch


def permute_calls(calls, mask, fold):
    rng = np.random.default_rng(20261213 + fold)
    new = calls.clone()
    active = mask[:, -1].bool()
    for j in range(len(calls)):
        groups = {}
        for k in torch.where(active[j])[0].tolist():
            groups.setdefault(tuple(mask[j, :, k].tolist()), []).append(k)
        for g in groups.values():
            if len(g) > 1:
                src = rng.permutation(g)
                new[j, :, src] = calls[j, :, np.roll(src, 1).copy()]
    assert torch.equal(calls.sort(2).values, new.sort(2).values)
    assert torch.equal(calls[mask == 0], new[mask == 0])
    return new
