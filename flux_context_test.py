import os
os.environ["HF_HUB_OFFLINE"] = '1'
os.environ["TRANSFORMERS_OFFLINE"] = '1'
import torch
from matplotlib import pyplot as plt
from PIL import Image
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image
from pathlib import Path
from uuid import uuid4

model_path = Path(r'/media/andrey/datadisk/MODELS/NSFW/FLUX/v1_Kontext')
path = Path(__file__).parent.resolve()
pipe = FluxKontextPipeline.from_pretrained(str(model_path), dtype=torch.bfloat16)
pipe.enable_sequential_cpu_offload()

with Image.open(path.joinpath('photo1.jpg')) as img:
    input_image = load_image(img)
    img.close()

generator = torch.Generator(device='cpu').manual_seed(12345)
image = pipe(
  image=input_image,
  prompt="Add two smiling white girls wearing restaurant uniform with dark blue\"PASTEL\" logo.",
  guidance_scale=2.5,
  generator=generator
).images[0]

photo_id = uuid4()
image.save(path.joinpath(f'context/generated_{photo_id}.png'))

plt.imshow(image)
plt.axis('off')
plt.show()

