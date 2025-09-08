"""
视频处理工具类
"""

import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from typing import List, Dict, Tuple
import subprocess
import json
from pathlib import Path


class VideoProcessor:
    """视频处理器"""
    
    def __init__(self):
        self.temp_files = []
    
    def _create_temp_file(self, suffix: str = '.mp4') -> str:
        """创建临时文件"""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_path = temp_file.name
        temp_file.close()
        self.temp_files.append(temp_path)
        return temp_path
    
    def _run_ffmpeg_command(self, command: List[str]) -> bool:
        """运行FFmpeg命令"""
        try:
            result = subprocess.run(
                command, 
                capture_output=True, 
                text=True, 
                check=True
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg命令执行失败: {e}")
            print(f"错误输出: {e.stderr}")
            return False
    
    def get_video_info_with_ffprobe(self, video_path: str) -> Dict:
        """使用ffprobe获取视频详细信息，包括音频"""
        command = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', video_path
        ]
        
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            info = json.loads(result.stdout)
            
            video_stream = None
            audio_stream = None
            
            for stream in info['streams']:
                if stream['codec_type'] == 'video' and video_stream is None:
                    video_stream = stream
                elif stream['codec_type'] == 'audio' and audio_stream is None:
                    audio_stream = stream
            
            video_info = {
                'duration': float(info['format']['duration']),
                'has_audio': audio_stream is not None,
                'format': info['format']
            }
            
            if video_stream:
                video_info.update({
                    'fps': eval(video_stream.get('r_frame_rate', '25/1')),
                    'width': int(video_stream['width']),
                    'height': int(video_stream['height']),
                    'video_codec': video_stream['codec_name']
                })
            
            if audio_stream:
                video_info.update({
                    'audio_codec': audio_stream['codec_name'],
                    'sample_rate': int(audio_stream.get('sample_rate', 44100)),
                    'channels': int(audio_stream.get('channels', 2))
                })
                
            return video_info
            
        except subprocess.CalledProcessError as e:
            print(f"ffprobe命令执行失败: {e}")
            return self.get_video_info(video_path)  # 回退到OpenCV方法
    
    def extract_audio(self, video_path: str, output_audio_path: str = None) -> str:
        """提取视频中的音频"""
        if output_audio_path is None:
            output_audio_path = self._create_temp_file('.aac')
        
        command = [
            'ffmpeg', '-i', video_path, 
            '-vn',  # 不处理视频
            '-acodec', 'aac',  # 使用AAC编码
            '-y',  # 覆盖输出文件
            output_audio_path
        ]
        
        if self._run_ffmpeg_command(command):
            return output_audio_path
        else:
            return None
    
    def extract_frame_at_time(self, video_path: str, timestamp: float) -> Image.Image:
        """
        在指定时间提取视频帧
        
        Args:
            video_path: 视频路径
            timestamp: 时间戳（秒）
            
        Returns:
            提取的帧图像
        """
        cap = cv2.VideoCapture(video_path)
        
        # 设置到指定时间
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            # 转换BGR到RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        else:
            raise ValueError(f"无法在时间 {timestamp} 提取帧")
    
    def get_video_info(self, video_path: str) -> Dict:
        """
        获取视频信息
        
        Args:
            video_path: 视频路径
            
        Returns:
            视频信息字典
        """
        cap = cv2.VideoCapture(video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        cap.release()
        
        return {
            'fps': fps,
            'frame_count': frame_count,
            'duration': duration,
            'width': width,
            'height': height
        }
    
    def extract_frames_in_range(
        self, 
        video_path: str, 
        start_time: float, 
        end_time: float, 
        max_frames: int = 10
    ) -> List[Tuple[float, Image.Image]]:
        """
        在时间范围内提取帧
        
        Args:
            video_path: 视频路径
            start_time: 开始时间（秒）
            end_time: 结束时间（秒）
            max_frames: 最大帧数
            
        Returns:
            (时间戳, 图像) 元组列表
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        # 计算帧间隔
        total_frames = end_frame - start_frame
        if total_frames <= max_frames:
            step = 1
        else:
            step = total_frames // max_frames
        
        frames = []
        for frame_idx in range(start_frame, end_frame, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                timestamp = frame_idx / fps
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                frames.append((timestamp, image))
            
            if len(frames) >= max_frames:
                break
        
        cap.release()
        return frames
    
    def insert_stylized_frames(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str,
        display_duration: float = 1.5
    ) -> str:
        """
        将风格化帧插入视频，保持音频同步
        
        Args:
            video_path: 原始视频路径
            stylized_frames: 风格化帧列表，包含timestamp和stylized_image
            output_path: 输出视频路径
            display_duration: 风格化图像显示时长
            
        Returns:
            输出视频路径
        """
        # 获取视频信息
        video_info = self.get_video_info_with_ffprobe(video_path)
        
        # 创建临时文件
        temp_video_no_audio = self._create_temp_file('.mp4')
        temp_audio = None
        
        # 如果有音频，先提取音频
        if video_info.get('has_audio', False):
            temp_audio = self.extract_audio(video_path)
        
        # 创建带风格化帧的视频（无音频）
        self._create_video_with_stylized_frames(
            video_path, stylized_frames, temp_video_no_audio, display_duration
        )
        
        # 如果有音频，需要调整音频以匹配新的视频长度
        if temp_audio and video_info.get('has_audio', False):
            # 获取新视频的长度
            new_video_info = self.get_video_info_with_ffprobe(temp_video_no_audio)
            new_duration = new_video_info['duration']
            original_duration = video_info['duration']
            
            # 创建调整后的音频
            adjusted_audio = self._create_temp_file('.aac')
            self._adjust_audio_for_stylized_video(
                video_path, temp_audio, adjusted_audio, 
                stylized_frames, display_duration, original_duration, new_duration
            )
            
            # 合并视频和调整后的音频
            self._merge_video_and_audio(temp_video_no_audio, adjusted_audio, output_path)
        else:
            # 如果没有音频，直接转换为Gradio兼容格式
            self._convert_to_gradio_format(temp_video_no_audio, output_path)
        
        return output_path
    
    def _create_video_with_stylized_frames(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str,
        display_duration: float
    ):
        """创建包含风格化帧的视频（无音频）"""
        # 获取视频信息
        video_info = self.get_video_info(video_path)
        fps = video_info['fps']
        
        # 读取原始视频
        cap = cv2.VideoCapture(video_path)
        
        # 设置输出视频编写器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (video_info['width'], video_info['height']))
        
        # 对风格化帧按时间戳排序
        stylized_frames_sorted = sorted(stylized_frames, key=lambda x: x['timestamp'])
        
        frame_idx = 0
        stylized_frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_idx / fps
            
            # 检查是否需要插入风格化帧
            if stylized_frame_idx < len(stylized_frames_sorted):
                stylized_frame_info = stylized_frames_sorted[stylized_frame_idx]
                stylized_timestamp = stylized_frame_info['timestamp']
                
                # 如果当前时间接近风格化帧的时间戳
                if abs(current_time - stylized_timestamp) < 1.0 / fps:
                    # 插入风格化帧
                    stylized_image = stylized_frame_info['stylized_image']
                    
                    # 调整风格化图像尺寸以匹配视频
                    stylized_image_resized = stylized_image.resize(
                        (video_info['width'], video_info['height']), 
                        Image.Resampling.LANCZOS
                    )
                    
                    # 转换为OpenCV格式
                    stylized_frame = cv2.cvtColor(
                        np.array(stylized_image_resized), 
                        cv2.COLOR_RGB2BGR
                    )
                    
                    # 写入风格化帧，持续指定时长
                    num_stylized_frames = int(display_duration * fps)
                    for _ in range(num_stylized_frames):
                        out.write(stylized_frame)
                    
                    stylized_frame_idx += 1
                    
                    # 跳过原始帧对应的时间
                    skip_frames = int(display_duration * fps)
                    for _ in range(skip_frames):
                        ret, _ = cap.read()
                        if not ret:
                            break
                        frame_idx += 1
                else:
                    # 写入原始帧
                    out.write(frame)
            else:
                # 写入原始帧
                out.write(frame)
            
            frame_idx += 1
        
        cap.release()
        out.release()
    
    def _adjust_audio_for_stylized_video(
        self,
        original_video_path: str,
        original_audio_path: str,
        output_audio_path: str,
        stylized_frames: List[Dict],
        display_duration: float,
        original_duration: float,
        new_duration: float
    ):
        """调整音频以匹配插入风格化帧后的视频"""
        # 对风格化帧按时间戳排序
        stylized_frames_sorted = sorted(stylized_frames, key=lambda x: x['timestamp'])
        
        # 计算需要创建的音频段
        audio_segments = []
        current_time = 0.0
        
        for stylized_frame_info in stylized_frames_sorted:
            stylized_timestamp = stylized_frame_info['timestamp']
            
            # 添加从current_time到stylized_timestamp的原始音频段
            if stylized_timestamp > current_time:
                audio_segments.append({
                    'type': 'original',
                    'start': current_time,
                    'end': stylized_timestamp,
                    'duration': stylized_timestamp - current_time
                })
            
            # 添加风格化帧期间的静音段
            audio_segments.append({
                'type': 'silence',
                'duration': display_duration
            })
            
            current_time = stylized_timestamp + display_duration
        
        # 添加剩余的原始音频
        if current_time < original_duration:
            audio_segments.append({
                'type': 'original',
                'start': current_time,
                'end': original_duration,
                'duration': original_duration - current_time
            })
        
        # 使用FFmpeg创建调整后的音频
        self._create_adjusted_audio_with_ffmpeg(
            original_audio_path, output_audio_path, audio_segments
        )
    
    def _create_adjusted_audio_with_ffmpeg(
        self,
        original_audio_path: str,
        output_audio_path: str,
        audio_segments: List[Dict]
    ):
        """使用FFmpeg创建调整后的音频"""
        # 创建临时音频片段文件
        temp_segments = []
        
        for i, segment in enumerate(audio_segments):
            temp_segment = self._create_temp_file('.aac')
            temp_segments.append(temp_segment)
            
            if segment['type'] == 'original':
                # 提取原始音频片段
                command = [
                    'ffmpeg', '-i', original_audio_path,
                    '-ss', str(segment['start']),
                    '-t', str(segment['duration']),
                    '-acodec', 'copy',
                    '-y', temp_segment
                ]
            elif segment['type'] == 'silence':
                # 创建静音段
                command = [
                    'ffmpeg', '-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=48000',
                    '-t', str(segment['duration']),
                    '-acodec', 'aac',
                    '-y', temp_segment
                ]
            
            if not self._run_ffmpeg_command(command):
                print(f"创建音频片段 {i} 失败")
                continue
        
        # 合并所有音频片段
        if temp_segments:
            # 创建文件列表
            list_file = self._create_temp_file('.txt')
            with open(list_file, 'w') as f:
                for segment_file in temp_segments:
                    if os.path.exists(segment_file):
                        f.write(f"file '{segment_file}'\n")
            
            # 合并音频
            command = [
                'ffmpeg', '-f', 'concat', '-safe', '0', '-i', list_file,
                '-acodec', 'aac', '-y', output_audio_path
            ]
            self._run_ffmpeg_command(command)
    
    def _merge_video_and_audio(self, video_path: str, audio_path: str, output_path: str):
        """合并视频和音频"""
        command = [
            'ffmpeg', '-i', video_path, '-i', audio_path,
            '-c:v', 'libx264',  # 使用H.264编码视频
            '-c:a', 'aac',      # 使用AAC编码音频
            '-preset', 'medium',  # 编码预设
            '-crf', '23',       # 视频质量
            '-movflags', '+faststart',  # 优化网络播放
            '-y', output_path
        ]
        self._run_ffmpeg_command(command)
    
    def _convert_to_gradio_format(self, input_path: str, output_path: str):
        """转换视频为Gradio兼容格式"""
        command = [
            'ffmpeg', '-i', input_path,
            '-c:v', 'libx264',  # 使用H.264编码
            '-preset', 'medium',  # 编码预设
            '-crf', '23',       # 视频质量
            '-movflags', '+faststart',  # 优化网络播放
            '-pix_fmt', 'yuv420p',  # 像素格式兼容性
            '-y', output_path
        ]
        self._run_ffmpeg_command(command)
    
    def create_side_by_side_comparison(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str
    ) -> str:
        """
        创建原始帧和风格化帧的对比视频，保持音频
        
        Args:
            video_path: 原始视频路径
            stylized_frames: 风格化帧列表
            output_path: 输出路径
            
        Returns:
            对比视频路径
        """
        # 获取视频信息
        video_info = self.get_video_info_with_ffprobe(video_path)
        
        # 创建临时无音频对比视频
        temp_video_no_audio = self._create_temp_file('.mp4')
        
        # 创建对比视频（无音频）
        self._create_side_by_side_video_no_audio(video_path, stylized_frames, temp_video_no_audio)
        
        # 如果原视频有音频，提取并合并
        if video_info.get('has_audio', False):
            temp_audio = self.extract_audio(video_path)
            if temp_audio:
                self._merge_video_and_audio(temp_video_no_audio, temp_audio, output_path)
            else:
                self._convert_to_gradio_format(temp_video_no_audio, output_path)
        else:
            self._convert_to_gradio_format(temp_video_no_audio, output_path)
        
        return output_path
    
    def _create_side_by_side_video_no_audio(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str
    ):
        """创建无音频的并排对比视频"""
        video_info = self.get_video_info(video_path)
        fps = video_info['fps']
        
        # 新的视频宽度是原来的两倍
        new_width = video_info['width'] * 2
        new_height = video_info['height']
        
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (new_width, new_height))
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_idx / fps
            
            # 创建对比帧
            comparison_frame = np.zeros((new_height, new_width, 3), dtype=np.uint8)
            comparison_frame[:, :video_info['width']] = frame  # 左侧原始帧
            
            # 检查是否有对应的风格化帧
            stylized_frame = frame  # 默认使用原始帧
            for sf_info in stylized_frames:
                if abs(current_time - sf_info['timestamp']) < 1.0 / fps:
                    stylized_image = sf_info['stylized_image']
                    stylized_image_resized = stylized_image.resize(
                        (video_info['width'], video_info['height']), 
                        Image.Resampling.LANCZOS
                    )
                    stylized_frame = cv2.cvtColor(
                        np.array(stylized_image_resized), 
                        cv2.COLOR_RGB2BGR
                    )
                    break
            
            comparison_frame[:, video_info['width']:] = stylized_frame  # 右侧风格化帧
            
            out.write(comparison_frame)
            frame_idx += 1
        
        cap.release()
        out.release()
    
    def create_stylized_video_replacement(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str
    ) -> str:
        """
        创建风格化视频，直接替换对应时间戳的帧（不插入新帧），保持音频
        
        Args:
            video_path: 原始视频路径
            stylized_frames: 风格化帧列表
            output_path: 输出路径
            
        Returns:
            风格化视频路径
        """
        # 获取视频信息
        video_info = self.get_video_info_with_ffprobe(video_path)
        
        # 创建临时无音频风格化视频
        temp_video_no_audio = self._create_temp_file('.mp4')
        
        # 创建风格化视频（无音频）
        self._create_stylized_video_no_audio(video_path, stylized_frames, temp_video_no_audio)
        
        # 如果原视频有音频，提取并合并
        if video_info.get('has_audio', False):
            temp_audio = self.extract_audio(video_path)
            if temp_audio:
                self._merge_video_and_audio(temp_video_no_audio, temp_audio, output_path)
            else:
                self._convert_to_gradio_format(temp_video_no_audio, output_path)
        else:
            self._convert_to_gradio_format(temp_video_no_audio, output_path)
        
        return output_path
    
    def _create_stylized_video_no_audio(
        self,
        video_path: str,
        stylized_frames: List[Dict],
        output_path: str
    ):
        """创建无音频的风格化视频，直接替换帧"""
        video_info = self.get_video_info(video_path)
        fps = video_info['fps']
        
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (video_info['width'], video_info['height']))
        
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = frame_idx / fps
            
            # 检查是否有对应的风格化帧
            output_frame = frame  # 默认使用原始帧
            for sf_info in stylized_frames:
                if abs(current_time - sf_info['timestamp']) < 1.0 / fps:
                    stylized_image = sf_info['stylized_image']
                    stylized_image_resized = stylized_image.resize(
                        (video_info['width'], video_info['height']), 
                        Image.Resampling.LANCZOS
                    )
                    output_frame = cv2.cvtColor(
                        np.array(stylized_image_resized), 
                        cv2.COLOR_RGB2BGR
                    )
                    break
            
            out.write(output_frame)
            frame_idx += 1
        
        cap.release()
        out.release()
    
    def cleanup(self):
        """清理临时文件"""
        for temp_file in self.temp_files:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    print(f"清理临时文件 {temp_file} 时出错: {e}")
        self.temp_files.clear()
