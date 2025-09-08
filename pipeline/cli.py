#!/usr/bin/env python3
"""
视频风格化处理命令行接口
"""

import argparse
import os
import json
from pathlib import Path
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipeline import VideoStylePipeline


def main():
    parser = argparse.ArgumentParser(description='视频风格化处理工具')
    
    parser.add_argument('--input', '-i', required=True, help='输入视频路径')
    parser.add_argument('--output', '-o', required=True, help='输出视频路径')
    parser.add_argument('--num-funny-points', '-n', type=int, default=2, 
                       help='要检测的笑点数量 (默认: 2)')
    parser.add_argument('--frames-per-event', '-f', type=int, default=1,
                       help='每个笑点提取的关键帧数量 (默认: 1)')
    parser.add_argument('--lora-name', '-l', help='要使用的LoRA文件名')
    parser.add_argument('--style-prompt', '-s', default="make this picture into breeze style.",
                       help='风格化提示词')
    parser.add_argument('--display-duration', '-d', type=float, default=1.5,
                       help='风格化图像展示时长（秒）')
    parser.add_argument('--guidance-scale', '-g', type=float, default=2.5,
                       help='Flux生成的引导强度')
    parser.add_argument('--inference-steps', type=int, default=28,
                       help='Flux推理步数')
    parser.add_argument('--device', default="cuda:4", help='使用的设备')
    parser.add_argument('--preview-only', action='store_true',
                       help='仅预览笑点，不进行完整处理')
    parser.add_argument('--config', help='配置文件路径')
    
    # 模型路径参数
    parser.add_argument('--internvl-model', default="/raid/model_zoo/InternVL3-38B",
                       help='InternVL模型路径')
    parser.add_argument('--videochat-model', default="/raid/model_zoo/VideoChat-R1-thinking_7B",
                       help='VideoChat-R1模型路径')
    parser.add_argument('--flux-model', default="/raid/model_zoo/FLUX.1-Kontext-dev",
                       help='Flux-Kontext模型路径')
    parser.add_argument('--loras-dir', default="/raid/users/lyl/auto-style/loras",
                       help='LoRA文件夹路径')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"错误: 输入视频文件不存在: {args.input}")
        return 1
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    try:
        # 初始化管线
        print("正在初始化视频风格化管线...")
        pipeline = VideoStylePipeline(
            internvl_model_path=args.internvl_model,
            videochat_model_path=args.videochat_model,
            flux_model_path=args.flux_model,
            loras_dir=args.loras_dir,
            device=args.device
        )
        
        # 显示可用的LoRA
        if args.lora_name:
            available_loras = pipeline.get_available_loras()
            if args.lora_name not in available_loras:
                print(f"错误: LoRA '{args.lora_name}' 不存在")
                print(f"可用的LoRA: {available_loras}")
                return 1
        
        if args.preview_only:
            # 仅预览笑点
            print(f"正在检测视频中的笑点...")
            funny_events = pipeline.preview_funny_events(args.input, args.num_funny_points)
            
            print(f"\n检测到的笑点:")
            for i, event in enumerate(funny_events, 1):
                print(f"{i}. {event}")
            
            # 获取时间戳
            print(f"\n正在获取笑点时间戳...")
            timed_events = pipeline.get_event_timestamps(args.input, funny_events)
            
            print(f"\n笑点时间戳:")
            for event_info in timed_events:
                start_time, end_time = event_info['time_range']
                print(f"事件: {event_info['event']}")
                print(f"时间: {start_time:.2f}s - {end_time:.2f}s")
                print()
        
        else:
            # 完整处理
            print(f"开始处理视频: {args.input}")
            result = pipeline.process_video(
                video_path=args.input,
                output_path=args.output,
                num_funny_points=args.num_funny_points,
                frames_per_event=args.frames_per_event,
                lora_name=args.lora_name,
                style_prompt=args.style_prompt,
                display_duration=args.display_duration,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.inference_steps
            )
            
            if result['success']:
                print(f"\n处理完成!")
                print(f"输出视频: {result['output_video']}")
                print(f"检测到的笑点: {len(result['funny_events'])}")
                print(f"提取的关键帧: {result['key_frames_count']}")
                print(f"风格化的帧: {result['stylized_frames_count']}")
                print(f"每个笑点的帧数: {result['frames_per_event']}")
                print(f"使用的LoRA: {result['lora_used']}")
                
                # 保存处理结果信息
                result_info_path = args.output.replace('.mp4', '_info.json')
                with open(result_info_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                print(f"处理信息已保存到: {result_info_path}")
            
            else:
                print(f"处理失败: {result['error']}")
                return 1
        
        # 清理
        pipeline.cleanup()
        
    except Exception as e:
        print(f"运行时错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
