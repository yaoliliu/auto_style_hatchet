"""
InternVL模型包装器，用于检测视频中的笑点
"""

import torch
import numpy as np
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
import json
import re
from typing import List, Dict

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InternVLFunnyDetector:
    """InternVL视频笑点检测器"""
    
    def __init__(self, model_path: str, device: str = "cuda:4"):
        """
        初始化InternVL模型
        
        Args:
            model_path: 模型路径
            device: 设备
        """
        self.device = device
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            load_in_8bit=False,
            low_cpu_mem_usage=True,
            use_flash_attn=True,
            trust_remote_code=True,
        ).eval().to(device)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True, 
            use_fast=False
        )
        
        self.generation_config = dict(max_new_tokens=1024, do_sample=True)
    
    def build_transform(self, input_size: int = 448):
        """构建图像变换"""
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        return transform
    
    def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        """寻找最接近的宽高比"""
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio
    
    def dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
        """动态预处理图像"""
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        target_ratios = set(
            (i, j) for n in range(min_num, max_num + 1) 
            for i in range(1, n + 1) for j in range(1, n + 1) 
            if i * j <= max_num and i * j >= min_num
        )
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        target_aspect_ratio = self.find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size
        )

        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size
            )
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        
        assert len(processed_images) == blocks
        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize((image_size, image_size))
            processed_images.append(thumbnail_img)
        return processed_images
    
    def get_index(self, bound, fps, max_frame, first_idx=0, num_segments=32):
        """获取视频帧索引"""
        if bound:
            start, end = bound[0], bound[1]
        else:
            start, end = -100000, 100000
        start_idx = max(first_idx, round(start * fps))
        end_idx = min(round(end * fps), max_frame)
        seg_size = float(end_idx - start_idx) / num_segments
        frame_indices = np.array([
            int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
            for idx in range(num_segments)
        ])
        return frame_indices
    
    def load_video(self, video_path, bound=None, input_size=448, max_num=1, num_segments=8):
        """加载和预处理视频"""
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        max_frame = len(vr) - 1
        fps = float(vr.get_avg_fps())

        pixel_values_list, num_patches_list = [], []
        transform = self.build_transform(input_size=input_size)
        frame_indices = self.get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)
        
        for frame_index in frame_indices:
            img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
            img = self.dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
            pixel_values = [transform(tile) for tile in img]
            pixel_values = torch.stack(pixel_values)
            num_patches_list.append(pixel_values.shape[0])
            pixel_values_list.append(pixel_values)
        
        pixel_values = torch.cat(pixel_values_list)
        return pixel_values, num_patches_list
    
    def detect_funny_events(self, video_path: str, num_events: int = 2) -> List[str]:
        """
        检测视频中的笑点
        
        Args:
            video_path: 视频路径
            num_events: 要检测的笑点数量
            
        Returns:
            笑点事件列表
        """
        pixel_values, num_patches_list = self.load_video(video_path, num_segments=8, max_num=1)
        pixel_values = pixel_values.to(torch.bfloat16).to(self.device)
        
        video_prefix = ''.join([f'Frame{i+1}: <image>\n' for i in range(len(num_patches_list))])
        
        question = video_prefix + f'''Describe the video in detail, think why this video is funny, and finally identify exactly {num_events} most funny events in this video. Your output structure should be a valid JSON:
{{
   "description": "[description here]",
   "think": "[analysis here]", 
   "funny_events": ["[funny event 1]", "[funny event 2]", ...]
}}

Make sure the funny_events list contains exactly {num_events} events. Each event should be described clearly and concisely.'''
        
        response, _ = self.model.chat(
            self.tokenizer, 
            pixel_values, 
            question, 
            self.generation_config,
            num_patches_list=num_patches_list, 
            history=None, 
            return_history=True
        )
        
        # 解析响应，提取笑点事件
        funny_events = self._parse_funny_events(response, num_events)
        return funny_events
    
    def _parse_funny_events(self, response: str, expected_count: int) -> List[str]:
        """
        解析模型响应，提取笑点事件
        
        Args:
            response: 模型响应
            expected_count: 期望的事件数量
            
        Returns:
            笑点事件列表
        """
        try:
            # 尝试提取JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)
                if 'funny_events' in data and isinstance(data['funny_events'], list):
                    events = data['funny_events'][:expected_count]
                    if len(events) >= expected_count:
                        return events
            
            # 备用解析方法：查找列表格式
            events = []
            lines = response.split('\n')
            for line in lines:
                line = line.strip()
                if (line.startswith('"') and line.endswith('"')) or \
                   (line.startswith("'") and line.endswith("'")):
                    event = line.strip('"\'')
                    if event and len(events) < expected_count:
                        events.append(event)
            
            if len(events) >= expected_count:
                return events[:expected_count]
            
            # 如果仍然没有找到足够的事件，使用简单的分句方法
            sentences = re.split(r'[.!?]', response)
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 10 and ('funny' in sentence.lower() or 
                                         'laugh' in sentence.lower() or 
                                         'humor' in sentence.lower()):
                    if len(events) < expected_count:
                        events.append(sentence)
            
            return events[:expected_count] if events else [f"Event {i+1}" for i in range(expected_count)]
            
        except Exception as e:
            print(f"解析笑点事件时出错: {e}")
            # 返回默认事件
            return [f"Funny event {i+1}" for i in range(expected_count)]
