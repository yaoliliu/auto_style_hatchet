import asyncio
import os
import sys
sys.path.insert(0, "..")
import json
import tempfile
from pathlib import Path

# 添加项目路径
current_dir = os.path.dirname(os.path.abspath(__file__))
capimodel_dir = os.path.dirname(current_dir)
sys.path.append(capimodel_dir)
sys.path.append(current_dir)

import hatchet.utils as utils
from hatchet.worker import run
from hatchet.hatchet import hatchet_client
from hatchet.hatchet import Context, RateLimit, ConcurrencyExpression, ConcurrencyLimitStrategy, RateLimitDuration
from hatchet.logger import logger
from hatchet.s3_manager import S3Manager, BucketName

from functools import lru_cache
import concurrent.futures

# 导入视频风格化管线
from pipeline import VideoStylePipeline

# S3配置
config_path = os.path.join(capimodel_dir, "hatchet/s3_config.yaml")
s3_manager_video = S3Manager(BucketName.VIDEO, config_path)

# 单例模式加载管线
@lru_cache(maxsize=1)
def get_video_style_pipeline():
    """获取视频风格化管线实例"""
    return VideoStylePipeline(
        internvl_model_path="/raid/model_zoo/InternVL3-38B",
        videochat_model_path="/raid/model_zoo/VideoChat-R1-thinking_7B",
        flux_model_path="/raid/model_zoo/FLUX.1-Kontext-dev",
        loras_dir="/raid/users/lyl/auto-style/loras",
        device="cuda:4"
    )

def run_video_style_processing(
    video_url: str, 
    num_funny_points: int = 2,
    frames_per_event: int = 1,
    lora_name: str = None,
    style_prompt: str = "make this picture into breeze style.",
    display_duration: float = 1.5,
    guidance_scale: float = 2.5,
    num_inference_steps: int = 28
):
    """
    运行视频风格化处理
    
    Args:
        video_url: 输入视频URL
        num_funny_points: 要检测的笑点数量
        frames_per_event: 每个笑点提取的关键帧数量
        lora_name: 要使用的LoRA名称（可选）
        style_prompt: 风格化提示词
        display_duration: 风格化图像展示时长（秒）
        guidance_scale: Flux生成的引导强度
        num_inference_steps: Flux推理步数
        
    Returns:
        处理后的视频路径
    """
    pipeline = get_video_style_pipeline()
    
    # 下载输入视频
    logger.info(f"下载输入视频: {video_url}")
    try:
        response = utils.requests.get(video_url, timeout=300)
        response.raise_for_status()
        video_bytes = response.content
    except Exception as e:
        raise RuntimeError(f"Failed to download video: {video_url}, error: {e}")
    
    # 保存到临时文件
    video_id = str(utils.uuid.uuid4())
    input_path = f"/tmp/video_style_inputs/input_{video_id}.mp4"
    os.makedirs(os.path.dirname(input_path), exist_ok=True)
    with open(input_path, 'wb') as f:
        f.write(video_bytes)
    
    # 生成输出路径
    output_id = str(utils.uuid.uuid4())
    output_path = f"/tmp/video_style_outputs/styled_{output_id}.mp4"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 处理视频
    logger.info("开始视频风格化处理...")
    result = pipeline.process_video(
        video_path=input_path,
        output_path=output_path,
        num_funny_points=num_funny_points,
        frames_per_event=frames_per_event,
        lora_name=lora_name,
        style_prompt=style_prompt,
        display_duration=display_duration,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps
    )
    
    if not result['success']:
        raise RuntimeError(f"Video processing failed: {result.get('error', 'Unknown error')}")
    
    logger.info(f"视频处理成功: {result}")
    return result['output_video']

def run_video_preview(video_url: str, num_funny_points: int = 2):
    """
    预览视频中的笑点
    
    Args:
        video_url: 输入视频URL
        num_funny_points: 要检测的笑点数量
        
    Returns:
        检测到的笑点列表
    """
    pipeline = get_video_style_pipeline()
    
    # 下载输入视频
    logger.info(f"下载输入视频用于预览: {video_url}")
    try:
        response = utils.requests.get(video_url, timeout=300)
        response.raise_for_status()
        video_bytes = response.content
    except Exception as e:
        raise RuntimeError(f"Failed to download video: {video_url}, error: {e}")
    
    # 保存到临时文件
    video_id = str(utils.uuid.uuid4())
    input_path = f"/tmp/video_style_preview/input_{video_id}.mp4"
    os.makedirs(os.path.dirname(input_path), exist_ok=True)
    with open(input_path, 'wb') as f:
        f.write(video_bytes)
    
    # 预览笑点
    logger.info("开始预览笑点...")
    funny_events = pipeline.preview_funny_events(input_path, num_funny_points)
    
    logger.info(f"预览完成，检测到笑点: {funny_events}")
    return funny_events

# 视频风格化工作流 v1
@hatchet_client.workflow(
    name="video_style_worker.video_style_workflow_v1",
    version="1.0.0",
    concurrency=ConcurrencyExpression(
        expression="input.user_id",
        max_runs=5,
        limit_strategy=ConcurrencyLimitStrategy.GROUP_ROUND_ROBIN,
    )
)
class VideoStyleWorkflow:
    @hatchet_client.step(
        name="video_style_processing",
        timeout="2h",
        retries=1,
        rate_limits=[RateLimit(key='video-style-processing', limit=10, duration=RateLimitDuration.MINUTE)],
    )
    async def video_style_processing(self, context: Context):
        await s3_manager_video.connect()

        # 获取输入参数
        workflow_input = context.workflow_input()
        user_id = workflow_input.get("user_id")
        request_id = workflow_input.get("request_id", "")
        video_url = workflow_input.get("video_url", "")
        request_args = workflow_input.get("arguments", {})
        
        logger.info(f"[video_style_workflow_v1] 开始视频风格化处理: {workflow_input}")
        
        if not video_url:
            raise ValueError("No video URL found in workflow input")
        
        try:
            # 异步运行视频处理
            loop = utils.asyncio.get_event_loop()
            with concurrent.futures.ThreadPoolExecutor() as pool:
                output_path = await loop.run_in_executor(
                    pool,
                    run_video_style_processing,
                    video_url,
                    request_args.get("num_funny_points", 2),
                    request_args.get("frames_per_event", 1),
                    request_args.get("lora_name", None),
                    request_args.get("style_prompt", "make this picture into breeze style."),
                    request_args.get("display_duration", 1.5),
                    request_args.get("guidance_scale", 2.5),
                    request_args.get("num_inference_steps", 28),
                )
            
            logger.info(f"[video_style_workflow_v1] 视频处理成功: {output_path}")
            
            # 上传到S3
            with open(output_path, "rb") as f:
                video_bytes = f.read()
            
            s3_file_path = f"video_style_outputs/{user_id}/{request_id}/{os.path.basename(output_path)}"
            logger.info(f"[video_style_workflow_v1] 上传到S3: {s3_file_path}")
            
            await s3_manager_video.upload_file(file_content=video_bytes, file_name=s3_file_path)
            presigned_url = await s3_manager_video.get_presigned_url(file_key=s3_file_path, expires_in=86400*2)
            
            logger.info(f"[video_style_workflow_v1] S3上传成功，预签名URL: {presigned_url}")
            
            response = {
                "success": True,
                "user_id": user_id,
                "timestamp": utils.datetime.now(utils.timezone.utc).isoformat(),
                "request_id": request_id,
                "model_api_name": "selfhosted/video-style-v1",
                "output_path": output_path,
                "s3_url": presigned_url,
                "status": "completed",
                "arguments": request_args,
            }
            
            logger.info(f"[video_style_workflow_v1] 返回结果: {response}")
            return response
            
        except Exception as e:
            logger.error(f"视频风格化处理错误: {str(e)}")
            logger.exception(utils.traceback.format_exc())
            raise e

# 视频笑点预览工作流 v1
@hatchet_client.workflow(
    name="video_style_worker.video_preview_workflow_v1",
    version="1.0.0",
    concurrency=ConcurrencyExpression(
        expression="input.user_id",
        max_runs=10,
        limit_strategy=ConcurrencyLimitStrategy.GROUP_ROUND_ROBIN,
    )
)
class VideoPreviewWorkflow:
    @hatchet_client.step(
        name="video_funny_preview",
        timeout="30m",
        retries=1,
        rate_limits=[RateLimit(key='video-preview', limit=20, duration=RateLimitDuration.MINUTE)],
    )
    async def video_funny_preview(self, context: Context):
        # 获取输入参数
        workflow_input = context.workflow_input()
        user_id = workflow_input.get("user_id")
        request_id = workflow_input.get("request_id", "")
        video_url = workflow_input.get("video_url", "")
        request_args = workflow_input.get("arguments", {})
        
        logger.info(f"[video_preview_workflow_v1] 开始预览视频笑点: {workflow_input}")
        
        if not video_url:
            raise ValueError("No video URL found in workflow input")
        
        try:
            # 异步运行预览
            loop = utils.asyncio.get_event_loop()
            with concurrent.futures.ThreadPoolExecutor() as pool:
                funny_events = await loop.run_in_executor(
                    pool,
                    run_video_preview,
                    video_url,
                    request_args.get("num_funny_points", 2),
                )
            
            logger.info(f"[video_preview_workflow_v1] 预览完成: {funny_events}")
            
            response = {
                "success": True,
                "user_id": user_id,
                "timestamp": utils.datetime.now(utils.timezone.utc).isoformat(),
                "request_id": request_id,
                "funny_events": funny_events,
                "status": "completed",
                "arguments": request_args,
            }
            
            logger.info(f"[video_preview_workflow_v1] 返回结果: {response}")
            return response
            
        except Exception as e:
            logger.error(f"视频预览错误: {str(e)}")
            logger.exception(utils.traceback.format_exc())
            raise e

worker_name = "video-style-worker"

worker_summary_description = """ 
This worker is responsible for video stylization tasks, including:
1. Detecting funny moments in videos using InternVL
2. Timing funny events using VideoChat-R1
3. Extracting key frames
4. Stylizing frames using Flux-Kontext with LoRA support
5. Compositing final stylized videos
6. Previewing funny events detection
"""

work_flows = []
work_flows.append(VideoStyleWorkflow())
work_flows.append(VideoPreviewWorkflow())

if __name__ == "__main__":
    try:
        run(worker_name, worker_summary_description, work_flows)
    finally:
        asyncio.run(s3_manager_video.disconnect())