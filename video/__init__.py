"""Video module — camera capture and frame preprocessing."""

from video.camera import Camera, CameraManager
from video.frame_processor import FrameProcessor, ProcessedFrame

__all__ = ["Camera", "CameraManager", "FrameProcessor", "ProcessedFrame"]
