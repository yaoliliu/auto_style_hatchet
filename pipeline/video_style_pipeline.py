"""
视频风格化处理管线
用于检测视频中的笑点并进行风格化重绘
"""

import os
import json
import cv2
import numpy as np
import torch
from PIL import Image
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import tempfile
import logging
import subprocess
import shutil

from .models.internvl_detector import InternVLFunnyDetector
from .models.videochat_timer import VideoChatTimer
from .models.flux_stylizer import FluxStylizer
from .utils.video_utils import VideoProcessor
from .utils.frame_extractor import KeyFrameExtractor

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoStylePipeline:
    """
    视频风格化处理管线主类
    
    Pipeline:
    1. 使用InternVL检测视频中的笑点
    2. 使用VideoChat-R1获取笑点的具体时间
    3. 提取关键帧
    4. 使用Flux-Kontext进行风格化
    5. 将风格化图像插入回视频
    """
    
    def __init__(
        self,
        internvl_model_path: str = "/raid/model_zoo/InternVL3-38B",
        videochat_model_path: str = "/raid/model_zoo/VideoChat-R1-thinking_7B",
        flux_model_path: str = "/raid/model_zoo/FLUX.1-Kontext-dev",
        lora_path: Optional[str] = None,
        loras_dir: str = "/raid/users/lyl/auto-style/loras",
        device: str = "cuda:4",
        temp_dir: Optional[str] = None
    ):
        """
        初始化视频风格化管线
        
        Args:
            internvl_model_path: InternVL模型路径
            videochat_model_path: VideoChat-R1模型路径
            flux_model_path: Flux-Kontext模型路径
            lora_path: 特定LoRA权重路径（可选）
            loras_dir: LoRA文件夹路径
            device: 设备
            temp_dir: 临时文件目录
        """
        self.device = device
        self.temp_dir = temp_dir or tempfile.mkdtemp()
        
        # 初始化各个模型
        logger.info("初始化模型...")
        self.funny_detector = None
        self.timer = None
        self.stylizer = None
        self.video_processor = VideoProcessor()
        self.frame_extractor = KeyFrameExtractor()
        
        # 模型路径
        self.internvl_model_path = internvl_model_path
        self.videochat_model_path = videochat_model_path
        self.flux_model_path = flux_model_path
        self.lora_path = lora_path
        self.loras_dir = loras_dir
        
        logger.info("管线初始化完成")

    def _ensure_gradio_compatible(self, input_video: str, desired_output: Optional[str] = None) -> str:
        """
        使用 ffmpeg 将视频转码为适合 Gradio/浏览器播放的标准 MP4：
        - 编码：H.264 (libx264)
        - 像素格式：yuv420p（浏览器兼容）
        - faststart：将 moov 放前面，支持边下边播

        Args:
            input_video: 需要转码的源视频路径（cv2 生成的可能不兼容）
            desired_output: 期望的输出路径（可选），若未提供则在临时目录生成 *_gradio.mp4

        Returns:
            可被 Gradio 可靠播放的视频路径；若转码失败，回退为 input_video。
        """
        try:
            # 目标路径：若用户提供的路径为 .mp4，则覆盖输出；否则输出到临时目录 *_gradio.mp4
            out_path: str
            if desired_output and desired_output.lower().endswith(".mp4"):
                out_path = desired_output
            else:
                base = os.path.splitext(os.path.basename(desired_output or input_video))[0]
                out_path = os.path.join(self.temp_dir, f"{base}_gradio.mp4")

            # 若输入已是 mp4 且可能已经兼容，也进行一次规范化转码以确保兼容性
            cmd = [
                "ffmpeg", "-y",
                "-i", input_video,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                # 音频转码为 AAC，提升浏览器兼容性
                "-c:a", "aac",
                "-b:a", "128k",
                "-ar", "48000",
                "-ac", "2",
                out_path
            ]

            logger.info(f"使用 ffmpeg 规范化视频以适配 Gradio: {' '.join(cmd)}")
            completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if completed.returncode != 0:
                logger.warning(
                    "ffmpeg 转码失败，回退到原始视频。stderr: " + completed.stderr.decode(errors="ignore")
                )
                return input_video

            return out_path
        except FileNotFoundError:
            # ffmpeg 不存在
            logger.warning("未找到 ffmpeg，可安装后获得更佳的浏览器/Gradio 兼容性。已回退到原始视频。")
            return input_video
        except Exception as e:
            logger.warning(f"规范化视频到 Gradio 兼容格式时出错，已回退到原始视频: {e}")
            return input_video
    
    def _normalize_timed_events(self, timed_events: List[Dict], video_path: str) -> List[Dict]:
        """
        将可能重叠的 time_range 规范化为互斥的时间段，并尽量均衡分配。

        策略：
        - 使用每个事件时间段的中心点进行排序；
        - 相邻事件的分界点取相邻中心点的中点；
        - 第一个分界点为 0，最后一个为视频总时长；
        - 每个事件的新 time_range 为相邻分界点之间的闭区间，保证不重叠且尽量平均。

        Args:
            timed_events: [{'event': str, 'time_range': (start, end)}, ...]
            video_path: 原视频路径，用于获取时长

        Returns:
            规范化后的 timed_events，结构不变，time_range 互斥且覆盖时间线。
        """
        if not timed_events:
            return timed_events

        # 获取视频总时长
        info = self.video_processor.get_video_info(video_path)
        duration = float(max(0.0, info.get('duration', 0.0)))

        # 构建中心点并排序
        enriched = []
        for item in timed_events:
            start, end = item.get('time_range', (0.0, 0.0)) or (0.0, 0.0)
            # 纠正非法范围并裁剪到视频区间
            s = float(max(0.0, min(start, end)))
            e = float(min(duration, max(start, end)))
            if e <= s:
                # 若无有效区间，给一个极小窗口
                e = min(duration, s + 1e-3)
            center = (s + e) / 2.0
            # 裁剪中心
            center = float(min(max(center, 0.0), duration))
            enriched.append({
                'event': item.get('event'),
                'orig_range': (s, e),
                'center': center
            })

        # 若视频时长未知或为 0，则直接返回原结果
        if duration <= 0.0:
            return [
                {
                    'event': it['event'],
                    'time_range': it.get('orig_range', (0.0, 0.0))
                } for it in enriched
            ]

        # 按中心时间排序
        enriched.sort(key=lambda x: x['center'])

        n = len(enriched)
        # 生成分界点：enriched[0]['orig_range'][0], mid(c0,c1), ..., mid(c_{n-2}, c_{n-1}), enriched[-1]['orig_range'][1]
        centers = [it['center'] for it in enriched]
        boundaries: List[float] = [enriched[0]['orig_range'][0]]
        for i in range(n - 1):
            mid = (centers[i] + centers[i + 1]) / 2.0
            # 保证单调非降并在 [0, duration]
            mid = float(min(max(mid, boundaries[-1]), duration))
            boundaries.append(mid)
        boundaries.append(enriched[-1]['orig_range'][1])

        # 生成新的不重叠区间
        normalized: List[Dict] = []
        for i, it in enumerate(enriched):
            s = float(boundaries[i])
            e = float(boundaries[i + 1])
            if e < s:
                e = s
            normalized.append({
                'event': it['event'],
                'time_range': (s, e)
            })

        return normalized

    def get_available_loras(self) -> List[str]:
        """
        获取可用的LoRA列表
        
        Returns:
            LoRA文件名列表
        """
        lora_files = []
        if os.path.exists(self.loras_dir):
            for file in os.listdir(self.loras_dir):
                if file.endswith('.safetensors'):
                    lora_files.append(file)
        return sorted(lora_files)
    
    def get_lora_path(self, lora_name: str) -> str:
        """
        根据LoRA名称获取完整路径
        
        Args:
            lora_name: LoRA文件名
            
        Returns:
            LoRA完整路径
        """
        if lora_name:
            return os.path.join(self.loras_dir, lora_name)
        return self.lora_path
    
    def _ensure_funny_detector(self):
        """确保笑点检测器已初始化"""
        if self.funny_detector is None:
            logger.info("初始化InternVL笑点检测器...")
            self.funny_detector = InternVLFunnyDetector(self.internvl_model_path, self.device)
    
    def _ensure_timer(self):
        """确保时间定位器已初始化"""
        if self.timer is None:
            logger.info("初始化VideoChat时间定位器...")
            self.timer = VideoChatTimer(self.videochat_model_path, self.device)
    
    def _ensure_stylizer(self, lora_name: Optional[str] = None):
        """确保风格化器已初始化"""
        if self.stylizer is None:
            logger.info("初始化Flux风格化器...")
            lora_path = self.get_lora_path(lora_name) if lora_name else self.lora_path
            if not lora_path:
                # 如果没有指定LoRA，使用第一个可用的
                available_loras = self.get_available_loras()
                if available_loras:
                    lora_path = self.get_lora_path(available_loras[0])
                    logger.info(f"使用默认LoRA: {available_loras[0]}")
                else:
                    raise ValueError("没有找到可用的LoRA文件")
            self.stylizer = FluxStylizer(self.flux_model_path, lora_path, self.device)
        elif lora_name:
            # 如果需要切换LoRA
            new_lora_path = self.get_lora_path(lora_name)
            self.stylizer.update_lora_weights(new_lora_path)
    
    def process_video(
        self,
        video_path: str,
        output_path: str,
        num_funny_points: int = 2,
        frames_per_event: int = 1,
        lora_name: Optional[str] = None,
        style_prompt: str = "make this picture into breeze style.",
        display_duration: float = 1.5,
        guidance_scale: float = 2.5,
        num_inference_steps: int = 28,
        progress_callback: Optional[callable] = None
    ) -> Dict:
        """
        处理视频的主要接口
        
        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径
            num_funny_points: 要检测的笑点数量
            frames_per_event: 每个笑点提取的关键帧数量
            lora_name: 要使用的LoRA名称（可选）
            style_prompt: 风格化提示词
            display_duration: 风格化图像展示时长（秒）
            guidance_scale: Flux生成的引导强度
            num_inference_steps: Flux推理步数
            progress_callback: 进度回调函数，接收(stage, progress, message)参数
            
        Returns:
            包含处理结果的字典
        """
        
        def update_progress(stage: str, progress: float, message: str = ""):
            """更新进度的辅助函数"""
            if progress_callback:
                try:
                    progress_callback(stage, progress, message)
                except Exception as e:
                    logger.warning(f"进度回调函数执行失败: {e}")
        
        try:
            logger.info(f"开始处理视频: {video_path}")
            update_progress("初始化", 0.0, "开始处理视频")
            
            # 步骤1: 检测笑点
            logger.info("步骤1: 检测视频中的笑点...")
            update_progress("检测笑点", 0.1, "正在检测视频中的笑点...")
            self._ensure_funny_detector()
            funny_events = self.funny_detector.detect_funny_events(
                video_path, 
                num_events=num_funny_points
            )
            logger.info(f"检测到 {len(funny_events)} 个笑点: {funny_events}")
            update_progress("检测笑点", 0.25, f"检测到 {len(funny_events)} 个笑点")
            
            # 步骤2: 获取笑点时间
            logger.info("步骤2: 获取笑点的具体时间...")
            update_progress("时间定位", 0.35, "正在获取笑点的具体时间戳...")
            self._ensure_timer()
            timed_events = []
            for event in funny_events:
                time_range = self.timer.get_event_time(video_path, event)
                timed_events.append({
                    'event': event,
                    'time_range': time_range
                })
            logger.info(f"时间定位完成(原始): {timed_events}")

            # 将时间段规范化为互斥且尽量平均
            timed_events = self._normalize_timed_events(timed_events, video_path)
            logger.info(f"时间定位完成(规范化): {timed_events}")
            update_progress("时间定位", 0.45, "时间定位完成")
            
            # 步骤3: 提取关键帧
            logger.info("步骤3: 提取关键帧...")
            update_progress("提取关键帧", 0.55, "正在提取关键帧...")
            key_frames = []
            for timed_event in timed_events:
                frames = self.frame_extractor.extract_key_frames(
                    video_path, 
                    timed_event['time_range'],
                    max_frames=frames_per_event
                )
                key_frames.extend(frames)
            logger.info(f"提取到 {len(key_frames)} 个关键帧")
            update_progress("提取关键帧", 0.65, f"提取到 {len(key_frames)} 个关键帧")
            
            # 步骤4: 风格化处理
            logger.info("步骤4: 进行风格化处理...")
            update_progress("风格化处理", 0.70, "正在进行风格化处理...")
            self._ensure_stylizer(lora_name)
            stylized_frames = []
            total_frames = len(key_frames)
            for i, frame_info in enumerate(key_frames):
                # 更新风格化进度
                frame_progress = 0.70 + (i / total_frames) * 0.15  # 0.70到0.85
                update_progress("风格化处理", frame_progress, f"正在风格化第 {i+1}/{total_frames} 帧")
                
                stylized_image = self.stylizer.stylize_image(
                    frame_info['image'],
                    style_prompt,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps
                )
                stylized_frames.append({
                    'timestamp': frame_info['timestamp'],
                    'original_image': frame_info['image'],
                    'stylized_image': stylized_image
                })
            update_progress("风格化处理", 0.85, f"风格化完成，共处理 {len(stylized_frames)} 帧")
            
            # 步骤5: 合成最终视频
            logger.info("步骤5: 合成最终视频...")
            update_progress("合成视频", 0.90, "正在合成最终视频...")
            final_video_path = self.video_processor.insert_stylized_frames(
                video_path,
                stylized_frames,
                output_path,
                display_duration=display_duration
            )
            # 使用 ffmpeg 进行标准化，确保可在 Gradio/浏览器中正常播放
            update_progress("优化视频", 0.95, "正在优化视频格式...")
            final_video_path = self._ensure_gradio_compatible(final_video_path, output_path)
            
            update_progress("完成", 1.0, "视频处理完成!")
            
            result = {
                'success': True,
                'output_video': final_video_path,
                'funny_events': funny_events,
                'timed_events': timed_events,
                'key_frames_count': len(key_frames),
                'stylized_frames_count': len(stylized_frames),
                'frames_per_event': frames_per_event,
                'lora_used': lora_name or 'default'
            }
            
            logger.info("视频处理完成!")
            return result
            
        except Exception as e:
            logger.error(f"处理视频时出错: {str(e)}")
            update_progress("错误", 0.0, f"处理失败: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def preview_funny_events(self, video_path: str, num_funny_points: int = 2) -> List[str]:
        """
        预览检测到的笑点（不进行完整处理）
        
        Args:
            video_path: 视频路径
            num_funny_points: 要检测的笑点数量
            
        Returns:
            笑点列表
        """
        self._ensure_funny_detector()
        return self.funny_detector.detect_funny_events(video_path, num_funny_points)
    
    def get_event_timestamps(self, video_path: str, events: List[str]) -> List[Dict]:
        """
        获取指定事件的时间戳
        
        Args:
            video_path: 视频路径
            events: 事件列表
            
        Returns:
            包含事件和时间戳的字典列表
        """
        self._ensure_timer()
        results = []
        for event in events:
            time_range = self.timer.get_event_time(video_path, event)
            results.append({
                'event': event,
                'time_range': time_range
            })
        return results
    
    def cleanup(self):
        """清理临时文件"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        logger.info("临时文件清理完成")
