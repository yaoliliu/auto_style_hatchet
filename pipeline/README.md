# 视频风格化处理管线

这是一个完整的视频风格化处理管线，能够自动检测视频中的笑点并进行风格化重绘。

## 🌟 功能特性

- **智能笑点检测**: 使用InternVL模型自动识别视频中的笑点
- **精确时间定位**: 通过VideoChat-R1模型精确定位笑点的时间范围
- **关键帧提取**: 智能提取最清晰、质量最高的关键帧，支持每个笑点提取多帧
- **风格化重绘**: 使用Flux-Kontext和可选择的LoRA进行高质量的风格化处理
- **LoRA选择**: 支持从loras文件夹中选择不同的风格LoRA
- **自动视频合成**: 将风格化图像无缝插入原视频中
- **Web界面**: 提供友好的Gradio Web界面

## 🚀 快速开始

### 1. 安装依赖

```bash
cd pipeline
pip install -r requirements.txt
```

### 2. 命令行使用

```bash
# 基本使用
python cli.py -i input_video.mp4 -o output_video.mp4

# 预览笑点
python cli.py -i input_video.mp4 -o output_video.mp4 --preview-only

# 自定义参数
python cli.py -i input_video.mp4 -o output_video.mp4 \
    --num-funny-points 3 \
    --frames-per-event 2 \
    --lora-name "breeze_stlye.safetensors" \
    --style-prompt "transform into anime style" \
    --display-duration 2.0
```

### 3. Web界面

```bash
python gradio_app.py
```

然后在浏览器中访问 `http://localhost:7860`

### 4. Python API使用

```python
from pipeline import VideoStylePipeline

# 初始化管线
pipeline = VideoStylePipeline()

# 查看可用的LoRA
available_loras = pipeline.get_available_loras()
print("可用的LoRA:", available_loras)

# 仅预览笑点
funny_events = pipeline.preview_funny_events("video.mp4", num_funny_points=2)
print("检测到的笑点:", funny_events)

# 获取时间戳
timed_events = pipeline.get_event_timestamps("video.mp4", funny_events)
for event_info in timed_events:
    print(f"事件: {event_info['event']}")
    print(f"时间: {event_info['time_range']}")

# 完整处理（需要所有模型）
result = pipeline.process_video(
    video_path="input.mp4",
    output_path="output.mp4",
    num_funny_points=2,
    frames_per_event=1,
    lora_name="breeze_stlye.safetensors",
    style_prompt="make this picture into breeze style."
)
```

## 📁 项目结构

```
pipeline/
├── __init__.py                 # 包初始化
├── video_style_pipeline.py     # 主管线类
├── models/                     # 模型包装器
│   ├── __init__.py
│   ├── internvl_detector.py    # InternVL笑点检测器
│   ├── videochat_timer.py      # VideoChat-R1时间定位器
│   └── flux_stylizer.py        # Flux风格化器
├── utils/                      # 工具类
│   ├── __init__.py
│   ├── video_utils.py          # 视频处理工具
│   └── frame_extractor.py      # 关键帧提取器
├── cli.py                      # 命令行接口
├── gradio_app.py              # Web界面
├── example.py                 # 使用示例
├── config.ini                 # 配置文件
├── requirements.txt           # 依赖列表
└── README.md                  # 本文件
```

## ⚙️ 配置说明

### 模型路径配置

在使用前，请确保以下模型路径正确：

- **InternVL模型**: `/raid/model_zoo/InternVL3-38B`
- **VideoChat-R1模型**: `/raid/model_zoo/VideoChat-R1-thinking_7B`
- **Flux-Kontext模型**: `/raid/model_zoo/FLUX.1-Kontext-dev`
- **LoRA权重**: `/raid/users/lyl/ai-toolkit/output/breeze_kontext_lora_2/breeze_kontext_lora_2.safetensors`

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_funny_points` | 2 | 要检测的笑点数量 |
| `frames_per_event` | 1 | 每个笑点提取的关键帧数量 |
| `lora_name` | None | 要使用的LoRA文件名（从loras文件夹选择） |
| `style_prompt` | "make this picture into breeze style." | 风格化提示词 |
| `display_duration` | 1.5 | 风格化图像展示时长（秒） |
| `guidance_scale` | 2.5 | Flux生成的引导强度 |
| `num_inference_steps` | 28 | Flux推理步数 |

## 🔧 命令行参数

```bash
usage: cli.py [-h] --input INPUT --output OUTPUT [--num-funny-points NUM_FUNNY_POINTS]
              [--style-prompt STYLE_PROMPT] [--display-duration DISPLAY_DURATION]
              [--guidance-scale GUIDANCE_SCALE] [--inference-steps INFERENCE_STEPS]
              [--device DEVICE] [--preview-only] [--config CONFIG]
              [--internvl-model INTERNVL_MODEL] [--videochat-model VIDEOCHAT_MODEL]
              [--flux-model FLUX_MODEL] [--lora-path LORA_PATH]

optional arguments:
  -h, --help            show this help message and exit
  --input INPUT, -i INPUT
                        输入视频路径
  --output OUTPUT, -o OUTPUT
                        输出视频路径
  --num-funny-points NUM_FUNNY_POINTS, -n NUM_FUNNY_POINTS
                        要检测的笑点数量 (默认: 2)
  --frames-per-event FRAMES_PER_EVENT, -f FRAMES_PER_EVENT
                        每个笑点提取的关键帧数量 (默认: 1)
  --lora-name LORA_NAME, -l LORA_NAME
                        要使用的LoRA文件名
  --style-prompt STYLE_PROMPT, -s STYLE_PROMPT
                        风格化提示词
  --display-duration DISPLAY_DURATION, -d DISPLAY_DURATION
                        风格化图像展示时长（秒）
  --guidance-scale GUIDANCE_SCALE, -g GUIDANCE_SCALE
                        Flux生成的引导强度
  --inference-steps INFERENCE_STEPS
                        Flux推理步数
  --device DEVICE       使用的设备
  --preview-only        仅预览笑点，不进行完整处理
  --config CONFIG       配置文件路径
```

## 🎯 处理流程

1. **笑点检测**: 使用InternVL分析视频内容，识别笑点
2. **时间定位**: 通过VideoChat-R1精确定位每个笑点的时间范围
3. **关键帧提取**: 从时间范围内提取最清晰的关键帧
4. **风格化处理**: 使用Flux-Kontext对关键帧进行风格化
5. **视频合成**: 将风格化图像插入原视频中

## 💡 使用技巧

1. **选择合适的笑点数量**: 建议2-3个，太多可能影响观看体验
2. **设置关键帧数量**: 每个笑点可以提取1-3个关键帧，更多帧数可以获得更好的效果
3. **选择合适的LoRA**: 从loras文件夹中选择符合需求的风格LoRA
4. **调整展示时长**: 根据视频节奏调整风格化图像的展示时间
5. **优化提示词**: 使用具体、清晰的风格描述可以获得更好的效果
6. **预览功能**: 使用`--preview-only`先查看检测到的笑点
7. **GPU显存**: 如果遇到显存不足，可以减少`num_inference_steps`或`frames_per_event`

## 🐛 常见问题

### Q: 检测不到笑点怎么办？
A: 确保视频内容确实包含笑点，或者尝试调整笑点数量参数。

### Q: 处理速度很慢？
A: 可以减少推理步数或使用更强的GPU，也可以减少笑点数量。

### Q: 风格化效果不满意？
A: 尝试调整风格化提示词，使用更具体的描述，或调整引导强度。

### Q: 内存不足？
A: 确保有足够的GPU显存，或者尝试处理更短的视频。

## 📄 许可证

本项目遵循 MIT 许可证。详见 LICENSE 文件。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📧 联系方式

如有问题或建议，请通过Issue联系我们。
