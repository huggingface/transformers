# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utils to write or use packed sequences version of linear attention functions."""

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

import torch


# Type hint magic to pass the type hint through the decorator
P = ParamSpec("P")
R = TypeVar("R")


def supports_packed_eval(
    varlen_func: Callable[..., R], keyword: str = "cu_seq_lens_q"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to re-route an operation to a version that supports packed sequences for evaluation, if the `keyword`
    keyword argument is present in the kwargs. By default, the keyword is `cu_seq_lens_q`, which usually indicates
    packed sequences."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            is_packed = kwargs.get(keyword) is not None
            is_eval = not torch.is_grad_enabled()
            return varlen_func(*args, **kwargs) if is_packed and is_eval else func(*args, **kwargs)

        return wrapper

    return decorator
