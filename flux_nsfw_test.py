from diffusers import AutoPipelineForText2Image
import torch
import os
from matplotlib import pyplot as plt
from pathlib import Path
from uuid import uuid4

os.environ["HF_HUB_OFFLINE"] = '1'
os.environ["TRANSFORMERS_OFFLINE"] = '1'
base_path = Path(r'/media/andrey/Transcend/models/FLUX/v1_dev')
model_path = Path(r'/media/andrey/Transcend/models/FLUX/FluxLustly')
out_path = Path(__file__).parent.resolve().joinpath('generated')
pipeline = AutoPipelineForText2Image.from_pretrained(base_path, dtype=torch.bfloat16)
pipeline.to('cuda')
#pipeline.enable_model_cpu_offload()
#pipeline.enable_sequential_cpu_offload()
pipeline.load_lora_weights(model_path, weight_name='flux_lustly-ai_v1.safetensors', adapter_name='v1')

pipeline.set_adapters(['v1'], adapter_weights=[0.5])  # toggle adapter weights to cure artifacts

prompt = "..."

generator = torch.Generator(device='cuda').manual_seed(12345)

out = pipeline(
    prompt=prompt,
    guidance_scale=4,
    height=768,
    width=768,
    num_inference_steps=20,
    generator=generator,
).images[0]

photo_id = uuid4()
out.save(out_path.joinpath(f'generated_{photo_id}.png'))
plt.imshow(out)
plt.axis('off')
plt.show()

