"""Minimal package init for standalone EC-MTED V3 dependency (dataset index)."""

from .dataset import IndexedCase, load_index_cases

__all__ = ["IndexedCase", "load_index_cases"]
