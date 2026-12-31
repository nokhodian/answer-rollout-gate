"""Rollout gate for a brand-mention extractor (stdlib only)."""

from .gate import Report, evaluate, load_answers, run_gate
from .extract import Brand, BoundaryAliasExtractor, SubstringExtractor, load_brands

__all__ = [
    "Brand",
    "BoundaryAliasExtractor",
    "Report",
    "SubstringExtractor",
    "evaluate",
    "load_answers",
    "load_brands",
    "run_gate",
]
