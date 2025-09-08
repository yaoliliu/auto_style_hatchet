"""
关键帧提取器
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple
import tempfile
import os


class KeyFrameExtractor:
    """关键帧提取器，用于从时间范围内选择最清晰的帧"""
    
    def __init__(self):
        pass
    
    def calculate_frame_sharpness(self, image: Image.Image) -> float:
        """
        计算图像清晰度（使用拉普拉斯方差）
        
        Args:
            image: PIL图像
            
        Returns:
            清晰度分数，越高越清晰
        """
        # 转换为OpenCV格式
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # 转换为灰度图
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # 计算拉普拉斯方差
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        return laplacian_var
    
    def calculate_frame_brightness(self, image: Image.Image) -> float:
        """
        计算图像亮度
        
        Args:
            image: PIL图像
            
        Returns:
            平均亮度值
        """
        # 转换为numpy数组
        np_image = np.array(image)
        
        # 计算平均亮度
        brightness = np.mean(np_image)
        
        return brightness
    
    def calculate_frame_contrast(self, image: Image.Image) -> float:
        """
        计算图像对比度
        
        Args:
            image: PIL图像
            
        Returns:
            对比度分数
        """
        # 转换为灰度图
        gray_image = image.convert('L')
        np_image = np.array(gray_image)
        
        # 计算标准差作为对比度指标
        contrast = np.std(np_image)
        
        return contrast
    
    def score_frame_quality(self, image: Image.Image) -> float:
        """
        综合评分图像质量
        
        Args:
            image: PIL图像
            
        Returns:
            质量分数
        """
        sharpness = self.calculate_frame_sharpness(image)
        brightness = self.calculate_frame_brightness(image)
        contrast = self.calculate_frame_contrast(image)
        
        # 亮度权重：避免过暗或过亮的图像
        brightness_score = 1.0 - abs(brightness - 127.5) / 127.5
        
        # 综合得分
        quality_score = (
            sharpness * 0.5 +      # 清晰度占50%
            contrast * 0.3 +       # 对比度占30%
            brightness_score * 100 * 0.2  # 亮度占20%
        )
        
        return quality_score
    
    def extract_key_frames(
        self, 
        video_path: str, 
        time_range: Tuple[float, float],
        max_frames: int = 5,
        sampling_interval: float = 0.1
    ) -> List[Dict]:
        """
        从指定时间范围内提取关键帧
        
        Args:
            video_path: 视频路径
            time_range: (开始时间, 结束时间) 元组
            max_frames: 最大提取帧数
            sampling_interval: 采样间隔（秒）
            
        Returns:
            关键帧信息列表，包含timestamp, image, quality_score
        """
        start_time, end_time = time_range
        
        # 确保时间范围有效
        if start_time >= end_time:
            end_time = start_time + 2.0  # 默认2秒范围
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # 计算采样时间点
        current_time = start_time
        sample_times = []
        while current_time <= end_time:
            sample_times.append(current_time)
            current_time += sampling_interval
        
        # 提取候选帧
        candidate_frames = []
        for sample_time in sample_times:
            # 设置视频位置
            cap.set(cv2.CAP_PROP_POS_MSEC, sample_time * 1000)
            ret, frame = cap.read()
            
            if ret:
                # 转换为PIL图像
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                
                # 计算质量分数
                quality_score = self.score_frame_quality(image)
                
                candidate_frames.append({
                    'timestamp': sample_time,
                    'image': image,
                    'quality_score': quality_score
                })
        
        cap.release()
        
        # 按质量分数排序并选择最佳帧
        candidate_frames.sort(key=lambda x: x['quality_score'], reverse=True)
        
        # 选择最佳的max_frames个帧
        key_frames = candidate_frames[:max_frames]
        
        # 按时间顺序重新排序
        key_frames.sort(key=lambda x: x['timestamp'])
        
        return key_frames
    
    def extract_single_best_frame(
        self, 
        video_path: str, 
        time_range: Tuple[float, float]
    ) -> Dict:
        """
        从时间范围内提取单个最佳帧
        
        Args:
            video_path: 视频路径
            time_range: 时间范围
            
        Returns:
            最佳帧信息
        """
        key_frames = self.extract_key_frames(video_path, time_range, max_frames=1)
        return key_frames[0] if key_frames else None
    
    def extract_frames_with_motion_detection(
        self, 
        video_path: str, 
        time_range: Tuple[float, float],
        motion_threshold: float = 1000.0
    ) -> List[Dict]:
        """
        基于运动检测提取关键帧
        
        Args:
            video_path: 视频路径
            time_range: 时间范围
            motion_threshold: 运动阈值
            
        Returns:
            运动关键帧列表
        """
        start_time, end_time = time_range
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # 设置起始位置
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # 读取第一帧作为背景
        ret, prev_frame = cap.read()
        if not ret:
            return []
        
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        
        motion_frames = []
        frame_idx = start_frame + 1
        
        while frame_idx <= end_frame:
            ret, current_frame = cap.read()
            if not ret:
                break
            
            current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            
            # 计算帧差
            frame_diff = cv2.absdiff(prev_gray, current_gray)
            motion_score = np.sum(frame_diff)
            
            # 如果运动分数超过阈值，记录该帧
            if motion_score > motion_threshold:
                timestamp = frame_idx / fps
                frame_rgb = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                quality_score = self.score_frame_quality(image)
                
                motion_frames.append({
                    'timestamp': timestamp,
                    'image': image,
                    'quality_score': quality_score,
                    'motion_score': motion_score
                })
            
            prev_gray = current_gray
            frame_idx += 1
        
        cap.release()
        
        # 按质量分数排序
        motion_frames.sort(key=lambda x: x['quality_score'], reverse=True)
        
        return motion_frames
