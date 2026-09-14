import os
import torch
from matplotlib import pyplot as plt
from diffusers import FluxPipeline
from pathlib import Path
from uuid import uuid4

os.environ["HF_HUB_OFFLINE"] = '1'
os.environ["TRANSFORMERS_OFFLINE"] = '1'

model_path = Path(r'/media/andrey/datadisk/MODELS/NSFW/FLUX/v1_dev')
out_path = Path(__file__).parent.resolve().joinpath('generated')

pipe = FluxPipeline.from_pretrained(model_path, dtype=torch.bfloat16)
pipe.enable_sequential_cpu_offload()

prompt = "..."

generator = torch.Generator(device='cpu').manual_seed(12345)

image = pipe(
    prompt,
    height=1024,
    width=1024,
    guidance_scale=3.5,
    num_inference_steps=50,
    max_sequence_length=512,
    generator=generator
).images[0]

photo_id = uuid4()
image.save(out_path.joinpath(f'generated_{photo_id}.png'))

plt.imshow(image)
plt.axis('off')
plt.show()

