"""Use the checkpoint's own Z-Image denoiser for every cell of a comparison."""

import torch
from PIL import Image

from .conditioning import encode, splice


def schedule(steps, skip):
    """Unshifted Euler grid, excluding the final zero appended by Diffusers."""
    if steps < 1 or not 0 <= skip < steps:
        raise ValueError("skip must be in [0, steps)")
    return [i / steps for i in range(steps - skip, 0, -1)]


def output_size(size, longest):
    """Fit the requested long edge and respect the VAE and patch strides."""
    scale = longest / max(size)
    return tuple(max(16, round(n * scale / 16) * 16) for n in size)


class Engine:
    def __init__(self, model, vl_model, *, device="cuda", offline=False, native_vl=False):
        from diffusers import ZImagePipeline
        from transformers import AutoProcessor, Qwen3VLModel

        dtype = torch.bfloat16
        self.pipe = ZImagePipeline.from_pretrained(
            model, torch_dtype=dtype, local_files_only=offline
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.processor = AutoProcessor.from_pretrained(vl_model, local_files_only=offline)
        self.vl = Qwen3VLModel.from_pretrained(
            vl_model, dtype=dtype, local_files_only=offline
        ).eval()
        if not native_vl:
            splice(self.vl, self.pipe.text_encoder)
        # All conditioning, including empty text, goes through the same VL template.
        self.pipe.text_encoder = None
        self.pipe.to(device)
        self.vl.to(device)
        self.device = device

    def conditions(self, images, prompt, layers, max_pixels):
        return encode(self.vl, self.processor, images, prompt, layers, max_pixels)

    @torch.inference_mode()
    def clean_latent(self, image: Image.Image, size):
        vae = self.pipe.vae
        pixels = self.pipe.image_processor.preprocess(image, width=size[0], height=size[1])
        posterior = vae.encode(pixels.to(self.device, vae.dtype)).latent_dist
        return (posterior.mode().float() - vae.config.shift_factor) * vae.config.scaling_factor

    @torch.inference_mode()
    def draw(self, condition, size, *, steps, skip, seed, clean=None, negative=None, guidance=0):
        grid = schedule(steps, skip)
        scheduler = self.pipe.scheduler
        scheduler.set_timesteps(sigmas=grid)
        sigma = float(scheduler.sigmas[0])
        w, h = size
        shape = (1, self.pipe.transformer.in_channels, h // 8, w // 8)
        rng = torch.Generator().manual_seed(seed)
        noise = torch.randn(shape, generator=rng, dtype=torch.float32).to(self.device)
        if skip and clean is None:
            raise ValueError("Partial denoising requires an input image")
        start = (1 - sigma) * clean + sigma * noise if skip else noise
        result = self.pipe(
            prompt_embeds=[condition.features],
            negative_prompt_embeds=[negative.features] if guidance else None,
            latents=start,
            width=w,
            height=h,
            sigmas=grid,
            guidance_scale=guidance,
        )
        return result.images[0], scheduler.sigmas.tolist()
