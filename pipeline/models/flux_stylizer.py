"""
Flux-Kontext模型包装器，用于图像风格化
"""

import torch
from PIL import Image
from typing import Optional

try:
    from diffusers import FluxKontextPipeline
    FLUX_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Flux not available: {e}")
    FLUX_AVAILABLE = False
    FluxKontextPipeline = None


class FluxStylizer:
    """Flux-Kontext图像风格化器"""
    
    def __init__(
        self, 
        model_path: str, 
        lora_path: str,
        device: str = "cuda:4",
        torch_dtype: torch.dtype = torch.bfloat16
    ):
        """
        初始化Flux-Kontext模型
        
        Args:
            model_path: Flux模型路径
            lora_path: LoRA权重路径
            device: 设备
            torch_dtype: 数据类型
        """
        if not FLUX_AVAILABLE:
            raise ImportError("Flux-Kontext不可用，请检查diffusers安装")
            
        self.device = device
        self.torch_dtype = torch_dtype
        
        # 加载Flux管线
        self.pipe = FluxKontextPipeline.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
        )
        
        # 加载LoRA权重
        self.pipe.load_lora_weights(lora_path, adapter_name="lora")
        self.pipe.set_adapters(["lora"], adapter_weights=[1])
        self.pipe.to(device)
    
    def stylize_image(
        self,
        image: Image.Image,
        prompt: str = "make this picture into breeze style.",
        guidance_scale: float = 2.5,
        num_inference_steps: int = 28,
        seed: Optional[int] = None,
        preserve_aspect_ratio: bool = True
    ) -> Image.Image:
        """
        对图像进行风格化处理
        
        Args:
            image: 输入图像
            prompt: 风格化提示词
            guidance_scale: 引导强度
            num_inference_steps: 推理步数
            seed: 随机种子
            preserve_aspect_ratio: 是否保持宽高比
            
        Returns:
            风格化后的图像
        """
        # 确保图像是RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 获取原始尺寸
        original_width, original_height = image.size
        
        # 如果需要保持宽高比，确保尺寸不超过合理范围
        if preserve_aspect_ratio:
            max_size = 1024
            if max(original_width, original_height) > max_size:
                if original_width > original_height:
                    new_width = max_size
                    new_height = int(original_height * max_size / original_width)
                else:
                    new_height = max_size
                    new_width = int(original_width * max_size / original_height)
                
                # 确保尺寸是8的倍数（Flux要求）
                new_width = (new_width // 8) * 8
                new_height = (new_height // 8) * 8
            else:
                new_width = (original_width // 8) * 8
                new_height = (original_height // 8) * 8
        else:
            new_width = original_width
            new_height = original_height
        
        # 生成器设置
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
        
        # 进行风格化
        try:
            result = self.pipe(
                prompt=prompt,
                image=image,
                num_inference_steps=num_inference_steps,
                width=new_width,
                height=new_height,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            
            stylized_image = result[0][0] if isinstance(result[0], list) else result[0]
            
            # 如果需要，调整回原始尺寸
            if preserve_aspect_ratio and (new_width != original_width or new_height != original_height):
                stylized_image = stylized_image.resize((original_width, original_height), Image.Resampling.LANCZOS)
            
            return stylized_image
            
        except Exception as e:
            print(f"风格化处理出错: {e}")
            # 返回原图作为备用
            return image
    
    def batch_stylize_images(
        self,
        images: list,
        prompt: str = "make this picture into breeze style.",
        guidance_scale: float = 2.5,
        num_inference_steps: int = 28,
        seed: Optional[int] = None
    ) -> list:
        """
        批量处理多张图像
        
        Args:
            images: 图像列表
            prompt: 风格化提示词
            guidance_scale: 引导强度
            num_inference_steps: 推理步数
            seed: 随机种子
            
        Returns:
            风格化后的图像列表
        """
        stylized_images = []
        
        for i, image in enumerate(images):
            # 为每张图设置不同的种子（如果提供了种子）
            current_seed = seed + i if seed is not None else None
            
            stylized_image = self.stylize_image(
                image=image,
                prompt=prompt,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                seed=current_seed
            )
            stylized_images.append(stylized_image)
        
        return stylized_images
    
    def update_lora_weights(self, new_lora_path: str, adapter_weight: float = 1.0):
        """
        更新LoRA权重
        
        Args:
            new_lora_path: 新的LoRA权重路径
            adapter_weight: 适配器权重
        """
        try:
            self.pipe.unload_lora_weights()
            self.pipe.load_lora_weights(new_lora_path, adapter_name="lora")
            self.pipe.set_adapters(["lora"], adapter_weights=[adapter_weight])
            print(f"LoRA权重已更新: {new_lora_path}")
        except Exception as e:
            print(f"更新LoRA权重时出错: {e}")
    
    def set_lora_weight(self, weight: float):
        """
        设置LoRA权重强度
        
        Args:
            weight: 权重值
        """
        try:
            self.pipe.set_adapters(["lora"], adapter_weights=[weight])
            print(f"LoRA权重强度已设置为: {weight}")
        except Exception as e:
            print(f"设置LoRA权重时出错: {e}")
