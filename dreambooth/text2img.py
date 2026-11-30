from diffusers import DiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel
import torch
import os
import numpy as np
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--root_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--prompt", required=True)
parser.add_argument("--image_type", default="rgb", help="rgb or normal")
parser.add_argument("--ckpt_i", type=int, required=False, default=-1)

args, extras = parser.parse_known_args()
root_dir = args.root_dir
out_dir = args.output_dir
prompt = args.prompt
ckpt_i = args.ckpt_i

assert args.image_type in ["rgb", "normal"]
if args.image_type == "normal":
    prompt = prompt + ", normal map"

print(prompt)
num_images_per_prompt = 5

if ckpt_i == -1:  # concept image of a single reference model
    ckpt_list = range(75, 251, 25)
    num_images_per_prompt = 20
elif ckpt_i == -2:  # reference prior visualization
    ckpt_list = [150]
elif ckpt_i == -3:  # concept image of a group of reference models
    ckpt_list = range(100, 351, 25)
    num_images_per_prompt = 20
else:
    ckpt_list = [ckpt_i]  # concept prior visualization

for i in ckpt_list:
    for cfg_scale in [7.5]:
        # inputs
        ckpt_path = f"{root_dir}/checkpoint-{i}"
        print(ckpt_path)

        model_id = "sd2-community/stable-diffusion-2-1-base"

        # CS535 fork: upstream passed `dtype=torch.float16`, which is not a kwarg
        # `DiffusionPipeline.from_pretrained` accepts (it is `torch_dtype`), so it was
        # silently swallowed and the pipeline ran in fp32. Correcting the name alone is
        # still not enough: `from_pretrained` does not cast modules handed to it by the
        # caller, so the unet and text encoder must be loaded as fp16 themselves. Same
        # bug as in threestudio/models/guidance/stable_diffusion_vsd_guidance.py.
        unet = UNet2DConditionModel.from_pretrained(
            f"{ckpt_path}/unet", torch_dtype=torch.float16
        )

        # if you have trained with `--args.train_text_encoder` make sure to also load the text encoder
        text_encoder = CLIPTextModel.from_pretrained(
            f"{ckpt_path}/text_encoder", torch_dtype=torch.float16
        )

        pipe = DiffusionPipeline.from_pretrained(
            model_id,
            unet=unet,
            text_encoder=text_encoder,
            torch_dtype=torch.float16,
            use_safetensors=True,
        ).to("cuda")

        if ckpt_i in [-1, -3]:  # run twrice for more samples
            # CS535 fork: 20 images per prompt plus classifier-free guidance is a batch
            # of 40 latents through the UNet at once, which does not fit in 24 GB. Draw
            # them in chunks instead. The total number of images is unchanged, and this
            # branch passes no generator, so the samples are random either way.
            chunk = int(os.environ.get("THEMESTATION_T2I_CHUNK", 5))

            def sample(n):
                out, left = [], n
                while left > 0:
                    b = min(chunk, left)
                    out += pipe(
                        prompt,
                        num_inference_steps=100,
                        guidance_scale=cfg_scale,
                        num_images_per_prompt=b,
                    ).images  # [0,255]
                    left -= b
                return out

            images = sample(num_images_per_prompt)
            images += sample(num_images_per_prompt)
        else:
            generator = [
                torch.Generator(device="cuda").manual_seed(i)
                for i in range(num_images_per_prompt)
            ]
            images = pipe(
                prompt,
                generator=generator,
                num_inference_steps=100,
                guidance_scale=cfg_scale,
                num_images_per_prompt=num_images_per_prompt,
            ).images  # [0,255]

        for j, image in enumerate(images):
            if not os.path.exists(f"{out_dir}/checkpoint-{i}"):
                os.makedirs(f"{out_dir}/checkpoint-{i}")
            image.save(
                f"{out_dir}/checkpoint-{i}/cfg_{int(cfg_scale*10)}_{prompt}_{j}.png"
            )
