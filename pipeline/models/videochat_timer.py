"""
VideoChat-R1模型包装器，用于获取事件的具体时间
"""

import torch
import re
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from typing import Tuple, Optional


class VideoChatTimer:
    """VideoChat-R1视频时间定位器"""
    
    def __init__(self, model_path: str, device: str = "cuda:4"):
        """
        初始化VideoChat-R1模型
        
        Args:
            model_path: 模型路径
            device: 设备
        """
        self.device = device
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, 
            torch_dtype="auto",
        ).to(device)
        
        self.processor = AutoProcessor.from_pretrained(model_path)
    
    def get_event_time(self, video_path: str, event: str) -> Tuple[float, float]:
        """
        获取事件在视频中的具体时间
        
        Args:
            video_path: 视频路径
            event: 事件描述
            
        Returns:
            (开始时间, 结束时间) 元组，单位为秒
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                    },
                    {
                        "type": "text", 
                        "text": f'''To accurately pinpoint the event "{event}" in the video, determine the precise time period of the event.

Output your thought process within the <think> </think> tags, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.

Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".'''
                    },
                ],
            }
        ]
        
        # 预处理输入
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, return_video_kwargs=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = inputs.to(self.device)
        
        # 推理
        generated_ids = self.model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        # 解析时间范围
        time_range = self._parse_time_range(output_text[0])
        return time_range
    
    def _parse_time_range(self, response: str) -> Tuple[float, float]:
        """
        解析模型响应中的时间范围
        
        Args:
            response: 模型响应文本
            
        Returns:
            (开始时间, 结束时间) 元组
        """
        try:
            # 查找<answer>标签中的时间范围
            answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL | re.IGNORECASE)
            if answer_match:
                answer_text = answer_match.group(1).strip()
                time_match = re.search(r'(\d+\.?\d*)\s*to\s*(\d+\.?\d*)', answer_text)
                if time_match:
                    start_time = float(time_match.group(1))
                    end_time = float(time_match.group(2))
                    return (start_time, end_time)
            
            # 备用解析：直接查找时间格式
            time_patterns = [
                r'(\d+\.?\d*)\s*[-–—]\s*(\d+\.?\d*)',  # 12.5-15.3
                r'(\d+\.?\d*)\s*~\s*(\d+\.?\d*)',      # 12.5~15.3
                r'(\d+\.?\d*)\s*to\s*(\d+\.?\d*)',     # 12.5 to 15.3
                r'from\s*(\d+\.?\d*)\s*to\s*(\d+\.?\d*)',  # from 12.5 to 15.3
            ]
            
            for pattern in time_patterns:
                match = re.search(pattern, response)
                if match:
                    start_time = float(match.group(1))
                    end_time = float(match.group(2))
                    return (start_time, end_time)
            
            # 查找单个时间戳，使用前后1秒作为范围
            single_time_match = re.search(r'(\d+\.?\d*)\s*seconds?', response)
            if single_time_match:
                timestamp = float(single_time_match.group(1))
                return (max(0, timestamp - 1.0), timestamp + 1.0)
            
            # 如果都没找到，返回默认时间范围
            print(f"无法解析时间范围，响应: {response}")
            return (0.0, 2.0)
            
        except Exception as e:
            print(f"解析时间范围时出错: {e}")
            return (0.0, 2.0)
    
    def batch_get_event_times(self, video_path: str, events: list) -> list:
        """
        批量获取多个事件的时间
        
        Args:
            video_path: 视频路径
            events: 事件列表
            
        Returns:
            时间范围列表
        """
        results = []
        for event in events:
            time_range = self.get_event_time(video_path, event)
            results.append(time_range)
        return results
