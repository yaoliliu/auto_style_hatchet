"""
视频风格化处理管线

这个包提供了完整的视频风格化处理功能，包括：
- 笑点检测 (InternVL)
- 时间定位 (VideoChat-R1) 
- 关键帧提取
- 图像风格化 (Flux-Kontext)
- 视频合成

主要类：
- VideoStylePipeline: 主要的管线类
"""

from .video_style_pipeline import VideoStylePipeline
from .models import InternVLFunnyDetector, VideoChatTimer, FluxStylizer
from .utils import VideoProcessor, KeyFrameExtractor

__version__ = "1.0.0"

__all__ = [
    'VideoStylePipeline',
    'InternVLFunnyDetector',
    'VideoChatTimer',
    'FluxStylizer', 
    'VideoProcessor',
    'KeyFrameExtractor'
]
