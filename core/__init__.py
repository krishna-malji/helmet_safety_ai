"""Core module — unified processing pipeline and Pydantic config schemas."""

from core.pipeline import ProcessingPipeline, PipelineResult
from core.schemas import AppConfig

__all__ = ["ProcessingPipeline", "PipelineResult", "AppConfig"]
