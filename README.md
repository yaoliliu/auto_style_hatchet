# Quick start

## Install dependencies

```bash
pip install -r requirements.txt
```

for videor1 grounding pipeline, please also install:

```bash
cd VideoChat-R1
pip install -r requirements.txt
```

## fetch model weights

download these models:
- [OpenGVLab/InternVL3-38B](https://huggingface.co/OpenGVLab/InternVL3-38B)
- [OpenGVLab/VideoChat-R1-thinking_7B](https://huggingface.co/OpenGVLab/VideoChat-R1-thinking_7B)
- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)

change the path in `hachet_worker.py` to your model path.

``` python
    return VideoStylePipeline(
        internvl_model_path="",
        videochat_model_path="",
        flux_model_path="",
        loras_dir="",
        device="cuda:0"
    )
```

## Run the gradio demo

```bash
python pipeline/gradio_app_enable_lang_change.py
```

## Run the worker

```bash
python hachet_worker.py
```