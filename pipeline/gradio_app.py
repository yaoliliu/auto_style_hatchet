"""
视频风格化处理的Gradio Web界面
"""

import gradio as gr
import os
import tempfile
from pathlib import Path
import sys
import datetime
import subprocess
import threading
import queue
import time
import shutil
import json
import argparse
import socket

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipeline import VideoStylePipeline


class VideoStyleGradioApp:
    """视频风格化Gradio应用（支持中英文切换）"""

    def __init__(self):
        self.pipeline = None
        self.temp_dir = tempfile.mkdtemp()
        self.current_logs = None
        self.log_queue = queue.Queue()
        self.processing = False
        self.assets_dir = os.path.join(str(project_root), 'assets')
        self.language = 'zh'  # 默认中文
        # 设置默认视频路径（如果存在的话）
        self.default_video_path = None
        default_videos = [
            os.path.join(self.assets_dir, '300652754_nb2-1-16.mp4'),
            os.path.join(self.assets_dir, '739363002-1-192.mp4')
        ]
        for video_path in default_videos:
            if os.path.exists(video_path):
                self.default_video_path = video_path
                break

    def t(self, zh_text: str, en_text: str = None) -> str:
        """
        国际化文本函数，根据当前语言返回对应文本
        
        Args:
            zh_text: 中文文本
            en_text: 英文文本，如果为None则使用中文文本
            
        Returns:
            根据当前语言设置返回的文本
        """
        if self.language == 'en' and en_text is not None:
            return en_text
        return zh_text

    def set_language(self, lang):
        self.language = lang
        return gr.update(value=lang)
    
    def get_assets_video_list(self):
        """获取assets目录下的视频文件列表"""
        try:
            video_files = []
            if os.path.exists(self.assets_dir):
                for file in os.listdir(self.assets_dir):
                    if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv')):
                        video_files.append(file)
            return sorted(video_files)
        except Exception as e:
            print(f"获取assets视频列表失败: {e}")
            return []
    
    def on_select_asset_video(self, selected_video, current_video):
        """选择示例视频时的处理函数"""
        try:
            if selected_video:
                asset_path = os.path.join(self.assets_dir, selected_video)
                if os.path.exists(asset_path):
                    # 返回预览视频和设置为输入视频
                    return asset_path, asset_path
            return gr.update(value=None), current_video
        except Exception as e:
            print(f"选择示例视频失败: {e}")
            return gr.update(value=None), current_video
    
    def initialize_pipeline(self):
        """初始化视频处理管线"""
        if self.pipeline is None:
            self.pipeline = VideoStylePipeline()
        return self.pipeline
    
    def get_available_loras(self):
        """获取可用的LoRA列表"""
        try:
            # 直接扫描loras目录，避免初始化整个pipeline
            loras_dir = "/raid/users/lyl/auto-style/loras"
            lora_files = []
            if os.path.exists(loras_dir):
                for file in os.listdir(loras_dir):
                    if file.endswith('.safetensors'):
                        lora_files.append(file)
            return ["使用默认"] + sorted(lora_files)
        except Exception as e:
            print(f"获取LoRA列表失败: {e}")
            return ["使用默认"]

    def load_lora_activation_prompt(self, lora_name: str, current_prompt: str):
        """当选择某个LoRA时，自动加载其同名txt中的激活词到“风格化提示词”。

        - 当选择“使用默认”或找不到对应txt时，不修改当前提示词。
        """
        try:
            if not lora_name or lora_name == "使用默认":
                return current_prompt

            # 匹配同名txt文件
            loras_dir = "/raid/users/lyl/auto-style/loras"
            base = os.path.splitext(lora_name)[0]
            txt_path = os.path.join(loras_dir, f"{base}.txt")

            if os.path.exists(txt_path):
                with open(txt_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                # 若有内容，则将其作为新的提示词返回
                if content:
                    return content
        except Exception as e:
            print(f"加载LoRA激活词失败: {e}")
        # 兜底：保持原值不变
        return current_prompt
    
    def _read_process_output(self, process, log_queue):
        """读取进程输出的线程函数"""
        try:
            # 只读取 stdout（stderr 已在 Popen 时重定向到 stdout），以便统一处理
            for line in iter(process.stdout.readline, ''):
                if line:
                    # 保持原始输出到父进程终端（不吞掉），再将带时间戳的副本放入队列
                    try:
                        # 直接写入父进程的 stdout，保留原始换行和编码
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    except Exception:
                        # 如果写入终端失败，不影响日志收集
                        pass

                    # 去掉末尾换行用于日志显示
                    log_line = line.rstrip('\n')
                    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                    formatted_line = f"[{timestamp}] {log_line}"
                    log_queue.put(formatted_line)
        except Exception as e:
            log_queue.put(f"[ERROR] 读取日志时出错: {e}")

    def process_video_with_realtime_logs(
        self,
        video_file,
        num_funny_points,
        frames_per_event,
        lora_name,
        style_prompt,
        display_duration,
        guidance_scale,
        inference_steps,
        progress=gr.Progress()
    ):
        """带实时日志捕获的视频处理函数 - 使用生成器实现实时更新"""
        
        if video_file is None:
            yield None, "请先上传视频文件", "错误：未上传视频文件", "错误：未上传视频文件"
            return
        
        if self.processing:
            yield None, "正在处理中，请等待...", "", self.current_logs
            return
        
        try:
            self.processing = True
            self.current_logs = ""
            
            # 清空日志队列
            while not self.log_queue.empty():
                try:
                    self.log_queue.get_nowait()
                except queue.Empty:
                    break
            
            # 获取输入文件路径
            input_path = video_file
            
            # 生成输出文件路径
            output_filename = f"stylized_{Path(input_path).stem}.mp4"
            output_path = os.path.join(self.temp_dir, output_filename)
            
            progress(0.1, desc="准备处理...")
            
            # 创建处理脚本
            script_content = f'''
import sys
import os
sys.path.insert(0, "{str(project_root)}")

from pipeline import VideoStylePipeline
import logging

# 设置日志格式，确保能看到所有日志
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s',
    force=True
)

# 初始化pipeline
print("正在初始化视频处理管线...")
pipeline = VideoStylePipeline()

# 处理视频
print("开始处理视频...")
result = pipeline.process_video(
    video_path={json.dumps(input_path)},
    output_path={json.dumps(output_path)},
    num_funny_points={int(num_funny_points)},
    frames_per_event={int(frames_per_event)},
    lora_name={(json.dumps(lora_name) if lora_name != "使用默认" else "None")},
    style_prompt={json.dumps(style_prompt)},
    display_duration={float(display_duration)},
    guidance_scale={float(guidance_scale)},
    num_inference_steps={int(inference_steps)}
)

if result['success']:
    print("处理成功完成!")
    print(f"检测到的笑点数: {{len(result['funny_events'])}}")
    print(f"提取的关键帧数: {{result['key_frames_count']}}")
    print(f"风格化的帧数: {{result['stylized_frames_count']}}")
    print(f"使用的LoRA: {{result['lora_used']}}")
    
    # 输出笑点信息
    for i, event in enumerate(result['funny_events'], 1):
        print(f"笑点{{i}}: {{event}}")
else:
    print(f"处理失败: {{result['error']}}")
    sys.exit(1)
'''
            
            script_path = os.path.join(self.temp_dir, "process_video.py")
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(script_content)
            
            progress(0.3, desc="启动处理进程...")
            
            # 启动子进程执行处理
            process = subprocess.Popen(
                [sys.executable, script_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding='utf-8',
                errors='ignore'
            )
            
            # 启动线程读取输出
            reader_thread = threading.Thread(
                target=self._read_process_output,
                args=(process, self.log_queue)
            )
            reader_thread.daemon = True
            reader_thread.start()
            
            progress(0.5, desc="正在处理...")
            
            # 等待进程完成，同时实时更新日志
            all_logs = []
            last_yield_time = time.time()
            
            while process.poll() is None:
                # 读取新的日志行
                new_logs_in_batch = []
                try:
                    while True:
                        log_line = self.log_queue.get_nowait()
                        all_logs.append(log_line)
                        new_logs_in_batch.append(log_line)
                        if len(all_logs) > 1000:
                            all_logs = all_logs[-800:]
                except queue.Empty:
                    pass
                
                # 每0.5秒或有新日志时yield一次更新
                current_time = time.time()
                if new_logs_in_batch or (current_time - last_yield_time > 0.5):
                    self.current_logs = "\n".join(all_logs[-50:])
                    yield None, "🔄 正在处理...", "", self.current_logs
                    last_yield_time = current_time
                
                time.sleep(0.1)
            
            # 处理完成后，读取剩余的日志
            try:
                while True:
                    log_line = self.log_queue.get_nowait()
                    all_logs.append(log_line)
            except queue.Empty:
                pass
            
            # 等待读取线程完成
            reader_thread.join(timeout=2)
            
            progress(0.9, desc="处理完成，生成结果...")
            
            # 检查处理结果
            return_code = process.returncode
            final_logs = "\n".join(all_logs)
            
            if return_code == 0 and os.path.exists(output_path):
                # 解析结果信息
                info_text = "处理完成！\n\n"
                
                # 从日志中提取信息
                funny_count = 0
                key_frames = 0
                stylized_frames = 0
                lora_used = lora_name if lora_name != "使用默认" else "默认"
                
                for log in all_logs:
                    if "检测到的笑点数:" in log:
                        try:
                            funny_count = int(log.split(":")[-1].strip())
                        except:
                            pass
                    elif "提取的关键帧数:" in log:
                        try:
                            key_frames = int(log.split(":")[-1].strip())
                        except:
                            pass
                    elif "风格化的帧数:" in log:
                        try:
                            stylized_frames = int(log.split(":")[-1].strip())
                        except:
                            pass
                
                # 提取笑点信息
                funny_events = []
                for log in all_logs:
                    if "笑点" in log and ":" in log:
                        parts = log.split(":", 2)
                        if len(parts) >= 3:
                            event_desc = parts[2].strip()
                            if event_desc and not event_desc.startswith("检测到"):
                                funny_events.append(event_desc)
                
                if funny_events:
                    info_text += f"检测到的笑点 ({len(funny_events)}个):\n"
                    for i, event in enumerate(funny_events, 1):
                        info_text += f"{i}. {event}\n"
                    info_text += "\n"
                
                info_text += f"""统计信息:
- 提取的关键帧: {key_frames}
- 风格化的帧: {stylized_frames}
- 使用的LoRA: {lora_used}
"""
                
                progress(1.0, desc="处理成功完成")

                # 为保证 Gradio 能正确访问播放文件，将输出复制到项目 output 目录下并使用安全文件名
                try:
                    output_dir = os.path.join(str(project_root), 'output')
                    os.makedirs(output_dir, exist_ok=True)

                    # 生成安全的文件名，避免空格和特殊字符
                    original_stem = Path(output_path).stem
                    safe_stem = ''.join(c if (c.isalnum() or c in '._-') else '_' for c in original_stem)
                    timestamp = int(time.time())
                    safe_name = f"stylized_{safe_stem}_{timestamp}.mp4"
                    dest_path = os.path.join(output_dir, safe_name)

                    shutil.copy2(output_path, dest_path)
                    serve_path = dest_path
                except Exception:
                    # 如果复制失败，回退到原始输出路径
                    serve_path = output_path

                self.processing = False
                yield serve_path, "✅ 处理成功!", info_text, final_logs
            else:
                error_msg = f"❌ 处理失败 (退出码: {return_code})"
                progress(1.0, desc="处理失败")
                self.processing = False
                yield None, error_msg, "", final_logs
                
        except Exception as e:
            import traceback
            error_msg = f"❌ 处理过程中出现错误: {str(e)}"
            error_logs = f"[错误] {error_msg}\n[详情] {traceback.format_exc()}"
            self.processing = False
            yield None, error_msg, "", error_logs
    
    def get_current_logs(self):
        """获取当前日志内容"""
        default_text = self.t("等待处理开始...", "Waiting for processing to start...")
        if self.processing:
            new_logs = []
            try:
                while True:
                    log_line = self.log_queue.get_nowait()
                    new_logs.append(log_line)
            except queue.Empty:
                pass
            if new_logs:
                current_lines = self.current_logs.split('\n') if self.current_logs else []
                current_lines.extend(new_logs)
                if len(current_lines) > 100:
                    current_lines = current_lines[-100:]
                self.current_logs = '\n'.join(current_lines)
            return self.current_logs
        else:
            return self.current_logs if self.current_logs else default_text

    def toggle_default_video(self, use_default: bool, current_video):
        """当勾选使用默认视频时，返回默认视频路径，否则保留当前视频或清空"""
        try:
            if use_default and os.path.exists(self.default_video_path):
                return self.default_video_path
            # 取消勾选时保留用户已上传的视频；若无则清空
            return current_video if current_video else gr.update(value=None)
        except Exception:
            return current_video if current_video else gr.update(value=None)
    
    def preview_funny_events(self, video_file, num_funny_points, progress=gr.Progress()):
        """预览笑点"""
        
        if video_file is None:
            return "请先上传视频文件"
        
        try:
            # 初始化管线
            progress(0.1, desc="初始化管线...")
            pipeline = self.initialize_pipeline()
            
            progress(0.3, desc="检测笑点...")
            funny_events = pipeline.preview_funny_events(video_file, int(num_funny_points))
            
            progress(0.7, desc="获取时间戳...")
            timed_events = pipeline.get_event_timestamps(video_file, funny_events)
            
            progress(1.0, desc="预览完成")
            
            # 格式化预览结果
            preview_text = f"检测到的笑点 ({len(funny_events)}个):\n\n"
            
            for i, event_info in enumerate(timed_events, 1):
                start_time, end_time = event_info['time_range']
                preview_text += f"{i}. {event_info['event']}\n"
                preview_text += f"   时间: {start_time:.2f}s - {end_time:.2f}s\n\n"
            
            return preview_text
            
        except Exception as e:
            return f"预览失败: {str(e)}"

        
    def create_interface(self):
        """创建Gradio界面（支持中英文切换）"""
        with gr.Blocks(title=self.t("视频风格化处理", "Video Stylization"), theme=gr.themes.Soft()) as interface:
            # 语言切换
            with gr.Row():
                lang_toggle = gr.Radio([
                    ('zh', '中文'),
                    ('en', 'English')
                ], value='zh', label=self.t('界面语言', 'Language'), info=self.t('切换界面显示语言', 'Switch UI language'))

            gr.Markdown(self.t("# 🎬 视频风格化处理工具", "# 🎬 Video Stylization Tool"))
            gr.Markdown(self.t("上传短视频，自动检测笑点并进行风格化重绘", "Upload a short video, automatically detect funny moments and stylize them."))

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown(self.t("## 📤 输入设置", "## 📤 Input Settings"))
                    video_input = gr.Video(
                        label=self.t("上传视频", "Upload Video"),
                        height=300
                    )
                    available_assets = self.get_assets_video_list()
                    with gr.Row():
                        assets_dropdown = gr.Dropdown(
                            choices=available_assets,
                            value=None,
                            label=self.t("选择示例视频 (来自 assets/)", "Select Example Video (from assets/ directory)"),
                            info=self.t("从项目 assets 目录自动读取的视频列表", "Videos auto-scanned from the assets directory"),
                            allow_custom_value=False
                        )
                    asset_preview = gr.Video(label=self.t("示例预览", "Example Preview"), height=160)

                    with gr.Accordion(self.t("🔧 高级设置", "🔧 Advanced Settings"), open=True):
                        num_funny_points = gr.Slider(
                            minimum=1,
                            maximum=5,
                            value=2,
                            step=1,
                            label=self.t("笑点数量", "Number of Funny Points"),
                            info=self.t("要检测和处理的笑点数量", "Number of funny moments to detect and process")
                        )
                        frames_per_event = gr.Slider(
                            minimum=1,
                            maximum=5,
                            value=1,
                            step=1,
                            label=self.t("每个笑点的关键帧数", "Key Frames per Event"),
                            info=self.t("从每个笑点时间段提取的关键帧数量", "Number of key frames extracted per funny moment")
                        )
                        available_loras = self.get_available_loras()
                        lora_dropdown = gr.Dropdown(
                            choices=available_loras,
                            value="使用默认",
                            label=self.t("选择风格LoRA", "Select Style LoRA"),
                            info=self.t("选择要使用的风格化LoRA", "Choose the LoRA style to use"),
                            allow_custom_value=False
                        )
                        style_prompt = gr.Textbox(
                            value=self.t("make this picture into breeze style.", "make this picture into breeze style."),
                            label=self.t("风格化提示词", "Style Prompt"),
                            info=self.t("描述想要的风格化效果", "Describe the desired stylization effect"),
                            lines=2
                        )
                        display_duration = gr.Slider(
                            minimum=0.5,
                            maximum=3.0,
                            value=1.5,
                            step=0.1,
                            label=self.t("展示时长（秒）", "Display Duration (seconds)"),
                            info=self.t("风格化图像在视频中的展示时间", "How long the stylized image is shown in the video")
                        )
                        guidance_scale = gr.Slider(
                            minimum=1.0,
                            maximum=5.0,
                            value=2.5,
                            step=0.1,
                            label=self.t("引导强度", "Guidance Scale"),
                            info=self.t("Flux生成的引导强度，越高越忠实于提示词", "Flux guidance strength; higher means more faithful to the prompt")
                        )
                        inference_steps = gr.Slider(
                            minimum=20,
                            maximum=50,
                            value=28,
                            step=1,
                            label=self.t("推理步数", "Inference Steps"),
                            info=self.t("生成质量与速度的平衡", "Balance between quality and speed")
                        )
                    with gr.Row():
                        preview_btn = gr.Button(self.t("🔍 预览笑点", "🔍 Preview Funny Points"), variant="secondary")
                        process_btn = gr.Button(self.t("🚀 开始处理", "🚀 Start Processing"), variant="primary")
                with gr.Column(scale=1):
                    gr.Markdown(self.t("## 📥 处理结果", "## 📥 Results"))
                    video_output = gr.Video(label=self.t("处理后的视频", "Processed Video"), height=300)
                    status_output = gr.Textbox(
                        label=self.t("处理状态", "Status"),
                        lines=3,
                        interactive=False
                    )
                    info_output = gr.Textbox(
                        label=self.t("详细信息", "Details"),
                        lines=6,
                        interactive=False
                    )
                    logs_output = gr.Textbox(
                        label=self.t("实时处理日志", "Realtime Logs"),
                        lines=12,
                        interactive=False,
                        value=self.t("等待处理开始...", "Waiting for processing to start..."),
                        max_lines=30,
                        autoscroll=True
                    )
            with gr.Accordion(self.t("📋 使用说明", "📋 Instructions"), open=True):
                gr.Markdown(self.t(
                    """
### 使用步骤：
1. **上传视频**: 选择包含笑点的短视频文件
2. **调整参数**: 根据需要调整笑点数量和风格化设置
3. **预览笑点**: 可以先预览检测到的笑点和时间戳
4. **开始处理**: 点击开始处理按钮进行完整的风格化处理
5. **下载结果**: 处理完成后可以下载风格化后的视频

### 参数说明：
- **笑点数量**: 控制检测和处理的笑点数量，建议2-3个
- **风格化提示词**: 描述期望的风格，如"动漫风格"、"油画风格"等
- **展示时长**: 风格化图像在视频中的停留时间
- **引导强度**: 控制生成结果与提示词的匹配度
- **推理步数**: 影响生成质量，数值越高质量越好但速度越慢

### 注意事项：
- 支持常见视频格式 (MP4, AVI, MOV等)
- 建议视频时长在30秒以内以获得最佳体验
- 处理时间取决于视频长度和参数设置
                    """,
                    """
### Steps:
1. **Upload Video**: Select a short video with funny moments
2. **Adjust Parameters**: Tune the number of funny points and stylization settings
3. **Preview Funny Points**: Preview detected funny moments and timestamps
4. **Start Processing**: Click to stylize the video
5. **Download Result**: Download the stylized video after processing

### Parameter Description:
- **Number of Funny Points**: How many funny moments to detect and process (suggest 2-3)
- **Style Prompt**: Describe the desired style, e.g. "anime style", "oil painting style"
- **Display Duration**: How long the stylized image stays in the video
- **Guidance Scale**: Controls how closely the result matches the prompt
- **Inference Steps**: Higher means better quality but slower

### Notes:
- Supports common video formats (MP4, AVI, MOV, etc.)
- Recommended video length: under 30 seconds for best experience
- Processing time depends on video length and settings
                    """
                ))
            # 事件绑定
            preview_btn.click(
                fn=self.preview_funny_events,
                inputs=[video_input, num_funny_points],
                outputs=[info_output],
                show_progress=True
            )
            process_btn.click(
                fn=self.process_video_with_realtime_logs,
                inputs=[video_input, num_funny_points, frames_per_event, lora_dropdown,
                    style_prompt, display_duration, guidance_scale, inference_steps
                ],
                outputs=[video_output, status_output, info_output, logs_output],
                show_progress=True
            )
            assets_dropdown.change(
                fn=self.on_select_asset_video,
                inputs=[assets_dropdown, video_input],
                outputs=[asset_preview, video_input],
                show_progress=False
            )
            lora_dropdown.change(
                fn=self.load_lora_activation_prompt,
                inputs=[lora_dropdown, style_prompt],
                outputs=[style_prompt],
                show_progress=False
            )
            lang_toggle.change(
                fn=self.set_language,
                inputs=[lang_toggle],
                outputs=[lang_toggle],
                show_progress=False
            )
        return interface

def main():
    """启动Gradio应用"""
    parser = argparse.ArgumentParser(description="视频风格化 Gradio 启动参数")
    parser.add_argument("--public", action="store_true", help="允许通过公网/局域网 IP 访问 (绑定 0.0.0.0)")
    parser.add_argument("--host", type=str, default=None, help="自定义绑定主机名或 IP，优先级高于 --public")
    parser.add_argument("--port", type=int, default=7860, help="服务端口")
    parser.add_argument("--share", action="store_true", help="启用 Gradio share 链接（外网临时域名）")
    args = parser.parse_args()
    
    args.share = True

    app = VideoStyleGradioApp()
    interface = app.create_interface()

    host = args.host if args.host else ("0.0.0.0" if args.public else "127.0.0.1")
    port = args.port

    try:
        if host == "0.0.0.0":
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
                s.close()
            except Exception:
                local_ip = "<你的主机IP>"
            print(f"[INFO] 公网/局域网访问已启用：请在其他设备浏览器访问 http://{local_ip}:{port}")
            print("[NOTE] 若仍无法访问，请检查防火墙/安全组是否放通该端口。")
        else:
            print(f"[INFO] 仅本机访问： http://{host}:{port}")
        if args.share:
            print("[INFO] 将同时生成 Gradio 临时外网链接（可能需要数秒）。")
    except Exception:
        pass

    interface.launch(
        server_name=host,
        server_port=port,
        share=args.share,
        show_error=True
    )

if __name__ == '__main__':
    main()