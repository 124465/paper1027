from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import torch

pipe=StableDiffusionImg2ImgPipeline.from_pretrained(
'runwayml/stable-diffusion-v1-5',
torch_dtype=torch.float16
).to('cuda')

img=Image.open('example.png').convert('RGB')
img=img.resize((512,512))

out=pipe(
prompt='rocky trail in rainy weather',
image=img,
strength=0.3,
guidance_scale=7
).images[0]

out.save('augmented.png')
