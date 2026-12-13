"""COCO detection sensitivity analysis, independent of the serving runtime."""

from .analyzer import analyze, analyze_coco

__all__ = ["analyze", "analyze_coco"]
