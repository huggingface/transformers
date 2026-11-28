"""Compatibility import for the optional Transformers adapter."""
from .src.transformers.integrations.rmsnorm import native_rmsnorm

__all__ = ["native_rmsnorm"]
