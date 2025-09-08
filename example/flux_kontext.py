import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

from diffusers import FluxKontextPipeline
import torch
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

dataset = '/raid/users/lyl/ai-toolkit/test_loras/test_dataset'

def iter_valid_images(root: str):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}
    for p in Path(root).rglob('*'):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                with Image.open(p) as im:
                    im.verify()  # 仅校验，不解码像素
                yield p
            except Exception:
                pass 

pipe = FluxKontextPipeline.from_pretrained(
    "/raid/model_zoo/FLUX.1-Kontext-dev",
    torch_dtype=torch.bfloat16,
)

pipe.load_lora_weights("/raid/users/lyl/ai-toolkit/output/breeze_kontext_lora_2/breeze_kontext_lora_2.safetensors", adapter_name="lora")
pipe.set_adapters(["lora"], adapter_weights=[1])
pipe.to("cuda")

# 存储所有的输入和输出图片对
image_pairs = []

for idx, img_path in enumerate(iter_valid_images(dataset)):
    input_image = Image.open(img_path)
    image = pipe(
        prompt="make this picture into breeze style.",
        image=input_image,
        num_inference_steps=28,
        width=input_image.width,
        height=input_image.height,
        guidance_scale=2.5,
        generator=torch.Generator(device="cpu").manual_seed(43),
    )[0][0]

    out_dir = "/raid/users/lyl/ai-toolkit/test_loras/breeze_test_out"
    os.makedirs(out_dir, exist_ok=True)
    image.save(f"{out_dir}/output_{idx:05d}.png")
    
    # 保存图片对用于后续拼接
    image_pairs.append((input_image.copy(), image, img_path.name))

# 创建拼接图片
def create_comparison_grid(image_pairs, output_path, max_file_size_mb=20):
    if not image_pairs:
        print("没有找到图片对进行拼接")
        return
    
    def resize_keep_aspect_ratio(img, max_width, max_height):
        """保持宽高比的图片缩放"""
        width, height = img.size
        ratio = min(max_width / width, max_height / height)
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        return img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    def calculate_optimal_size(image_pairs, pairs_per_row=3):
        """计算最优的显示尺寸，以控制最终文件大小"""
        total_pairs = len(image_pairs)
        rows = (total_pairs + pairs_per_row - 1) // pairs_per_row
        
        # 根据图片数量动态调整单张图片的最大尺寸
        if total_pairs <= 4:
            max_single_size = 512
        elif total_pairs <= 9:
            max_single_size = 384
        elif total_pairs <= 16:
            max_single_size = 256
        else:
            max_single_size = 192
        
        return max_single_size, pairs_per_row, rows
    
    def save_with_compression(canvas, output_path, max_size_mb):
        """保存图片并控制文件大小"""
        # 首先尝试高质量保存
        quality = 95
        temp_path = output_path.replace('.png', '_temp.jpg')
        
        while quality > 20:
            canvas.save(temp_path, 'JPEG', quality=quality, optimize=True)
            
            # 检查文件大小
            file_size_mb = os.path.getsize(temp_path) / (1024 * 1024)
            
            if file_size_mb <= max_size_mb:
                # 如果满足大小要求，转换为最终格式
                final_img = Image.open(temp_path)
                final_img.save(output_path, 'PNG', optimize=True)
                os.remove(temp_path)
                print(f"拼接图片已保存到: {output_path}")
                print(f"文件大小: {file_size_mb:.2f}MB")
                return
            
            quality -= 10
        
        # 如果仍然太大，进一步缩小图片
        print("图片仍然较大，进行额外缩放...")
        scale_factor = 0.8
        new_size = (int(canvas.width * scale_factor), int(canvas.height * scale_factor))
        canvas_resized = canvas.resize(new_size, Image.Resampling.LANCZOS)
        save_with_compression(canvas_resized, output_path, max_size_mb)
    
    # 计算最优布局参数
    max_single_size, pairs_per_row, rows = calculate_optimal_size(image_pairs)
    
    # 处理所有图片对，保持宽高比
    processed_pairs = []
    max_display_width = 0
    max_display_height = 0
    
    for input_img, output_img, filename in image_pairs:
        # 保持宽高比缩放
        input_resized = resize_keep_aspect_ratio(input_img, max_single_size, max_single_size)
        output_resized = resize_keep_aspect_ratio(output_img, max_single_size, max_single_size)
        
        # 记录最大显示尺寸
        max_display_width = max(max_display_width, input_resized.width, output_resized.width)
        max_display_height = max(max_display_height, input_resized.height, output_resized.height)
        
        processed_pairs.append((input_resized, output_resized, filename))
    
    # 计算画布尺寸
    gap = 15
    text_height = 30
    
    # 每个图片对的宽度：两张图片 + 中间间隙
    pair_width = max_display_width * 2 + gap
    # 画布总宽度：所有图片对 + 间隙
    canvas_width = pairs_per_row * pair_width + (pairs_per_row + 1) * gap
    # 画布总高度：所有行 + 文字高度 + 间隙
    canvas_height = rows * (max_display_height + text_height + gap) + gap
    
    # 创建白色背景的画布
    canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except:
        font = ImageFont.load_default()
    
    draw = ImageDraw.Draw(canvas)
    
    for i, (input_img, output_img, filename) in enumerate(processed_pairs):
        row = i // pairs_per_row
        col = i % pairs_per_row
        
        # 计算当前图片对的位置
        y_offset = row * (max_display_height + text_height + gap) + gap
        x_offset = col * pair_width + (col + 1) * gap
        
        # 在指定区域内居中显示图片
        input_x = x_offset + (max_display_width - input_img.width) // 2
        input_y = y_offset + (max_display_height - input_img.height) // 2
        
        output_x = x_offset + max_display_width + gap + (max_display_width - output_img.width) // 2
        output_y = y_offset + (max_display_height - output_img.height) // 2
        
        # 粘贴图片
        canvas.paste(input_img, (input_x, input_y))
        canvas.paste(output_img, (output_x, output_y))
        
        # 添加文件名标签
        text_y = y_offset + max_display_height + 5
        draw.text((x_offset, text_y), f"输入: {filename}", fill='black', font=font)
        draw.text((x_offset + max_display_width + gap, text_y), f"输出", fill='black', font=font)
    
    # 保存图片并控制文件大小
    save_with_compression(canvas, output_path, max_file_size_mb)

# 生成拼接对比图
comparison_output = "/raid/users/lyl/ai-toolkit/test_loras/breeze_test_out/comparison_grid.png"
create_comparison_grid(image_pairs, comparison_output)