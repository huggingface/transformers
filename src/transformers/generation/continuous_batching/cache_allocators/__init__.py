from .cache_allocator import CacheAllocator
from .cache_pool import CachePool
from .compressed_latents import IndexedMLACacheAllocator, MLACacheAllocator
from .full_attention import FullAttentionCacheAllocator, IndexedAttentionCacheAllocator
from .linear_attention import LinearAttentionCacheAllocator
from .sliding_attention import SlidingAttentionCacheAllocator


# Attention types
FULL_ATTENTION = FullAttentionCacheAllocator.layer_type
SLIDING_ATTENTION = SlidingAttentionCacheAllocator.layer_type
INDEXED_ATTENTION = IndexedAttentionCacheAllocator.layer_type
LINEAR_ATTENTION = LinearAttentionCacheAllocator.layer_type


__all__ = [
    "FullAttentionCacheAllocator",
    "IndexedAttentionCacheAllocator",
    "IndexedMLACacheAllocator",
    "MLACacheAllocator",
    "SlidingAttentionCacheAllocator",
    "LinearAttentionCacheAllocator",
    "CacheAllocator",
    "CachePool",
]
