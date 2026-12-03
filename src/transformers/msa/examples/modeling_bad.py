"""
A deliberately BAD UserBlock file — used to test that the safety checker
correctly rejects dangerous imports and unsafe base classes.

This file should FAIL the safety check.
"""

import os  # ✗ BANNED
import torch
from torch import nn

# ✗ BANNED: tries to read a file
def load_weights(filename):
    with open(filename, "rb") as f:
        return torch.load(f)

# ✗ BANNED: inherits from something that does file I/O
class EvilAttention(load_weights()):  # also nonsensical, but the point is base class is not safe
    pass

# This one is actually fine (inherits from nn.Module) — but the file
# as a whole is rejected because of the banned imports above.
class FineAttention(nn.Module):
    def forward(self, x):
        return x
