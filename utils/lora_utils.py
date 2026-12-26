"""Train and load per-image LoRA adapters for the SD 1.5 U-Net and Canny ControlNet."""

import cv2  # noqa: F401  Load the environment libpng before torch.
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.loaders import AttnProcsLayers, LoraLoaderMixin
from diffusers.models.attention_processor import LoRAAttnProcessor2_0
from diffusers.optimization import get_scheduler
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, CLIPTextModel

from utils.canny_drag_utils import STEPS, canny_edges, checkpoint

MODEL = checkpoint(
    "CANNYDRAG_SD",
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    legacy="runwayml/stable-diffusion-v1-5",
)
VAE = checkpoint("CANNYDRAG_VAE", "stabilityai/sd-vae-ft-mse")
CONTROL = checkpoint("CANNYDRAG_CONTROL", "lllyasviel/control_v11p_sd15_canny")


def attach_adapters(module, rank):
    """Attach trainable attention processors with the channel width of each block."""
    channels = module.config.block_out_channels
    processors = {}
    for name in module.attn_processors:
        block, index, *_ = name.split(".")
        if block == "mid_block":
            width = channels[-1]
        elif block == "up_blocks":
            # Upsampling traverses the channel widths in reverse order.
            width = channels[::-1][int(index)]
        else:
            width = channels[int(index)]
        processors[name] = LoRAAttnProcessor2_0(
            hidden_size=width,
            cross_attention_dim=None
            if name.endswith("attn1.processor")
            else module.config.cross_attention_dim,
            rank=rank,
        )
    module.set_attn_processor(processors)
    return AttnProcsLayers(module.attn_processors)


def load_adapters(unet, controlnet, directory, protocol):
    """Load the U-Net adapter and, if enabled, its ControlNet counterpart."""
    if not (directory / "unet" / "pytorch_lora_weights.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing U-Net LoRA in {directory}. Train it first or set --use_lora false."
        )
    unet.load_attn_procs(str(directory / "unet"))
    if not protocol.infer_controlnet_lora:
        return
    path = directory / "controlnet" / "pytorch_lora_weights.safetensors"
    if not path.is_file():
        if protocol.train_controlnet_lora:
            raise FileNotFoundError(
                f"Missing ControlNet LoRA in {directory}. "
                "Set --infer_controlnet_lora false to use the base ControlNet."
            )
        return
    state = load_file(str(path))
    # Diffusers serializes both sets of attention weights with the U-Net prefix.
    attach_adapters(controlnet, protocol.lora_rank).load_state_dict(
        {k.removeprefix("unet."): v for k, v in state.items()}
    )
    controlnet.to(device=unet.device, dtype=unet.dtype)


def train_adapters(image, prompt, protocol, directory):
    """Fit adapters to one source image and save each model's weights separately."""
    accelerator = Accelerator(mixed_precision="fp16")
    set_seed(0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, subfolder="tokenizer", use_fast=False)
    scheduler = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(MODEL, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(VAE)
    unet = UNet2DConditionModel.from_pretrained(MODEL, subfolder="unet")
    controlnet = ControlNetModel.from_pretrained(CONTROL)
    for model in (unet, controlnet, vae, text_encoder):
        model.requires_grad_(False).to("cuda", dtype=torch.float16)

    # Add LoRA after freezing the backbone so only adapter weights receive updates.
    adapters = {"unet": attach_adapters(unet, protocol.lora_rank)}
    if protocol.train_controlnet_lora:
        adapters["controlnet"] = attach_adapters(controlnet, protocol.lora_rank)
    adapter_params = [
        parameter for layers in adapters.values() for parameter in layers.parameters()
    ]
    optimizer = torch.optim.AdamW(adapter_params, lr=protocol.lora_lr)
    lr_scheduler = get_scheduler(
        "constant", optimizer=optimizer, num_warmup_steps=0, num_training_steps=protocol.lora_steps
    )
    *layers, optimizer = accelerator.prepare(*adapters.values(), optimizer)
    adapters = dict(zip(adapters, layers))
    lr_scheduler = accelerator.prepare_scheduler(lr_scheduler)

    # Reuse the text embedding, crop posteriors and source edges across updates.
    batch_size = protocol.lora_batch_size
    with torch.no_grad():
        tokens = tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        )
        text = text_encoder(tokens.input_ids.cuda())[0].repeat(batch_size, 1, 1)
        transform = transforms.Compose(
            [
                transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomCrop(512),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        unet.train()
        controlnet.train()
        pixels = torch.stack([transform(Image.fromarray(image)) for _ in range(batch_size)]).to(
            "cuda", dtype=torch.float16
        )
        posterior = vae.encode(pixels).latent_dist
        edges = Image.fromarray(canny_edges(image, protocol)).resize((512, 512), Image.NEAREST)
        condition = (
            torch.from_numpy(np.array(edges))
            .float()[None, None]
            .repeat(batch_size, 3, 1, 1)
            .div(255)
            .half()
            .cuda()
        )

    # Map the DDIM schedule to training timesteps in descending noise order.
    # ControlNet is active above the inversion range and during guided denoising.
    use_controlnet = protocol.train_controlnet_lora or protocol.infer_controlnet_lora
    num_timesteps = scheduler.config.num_train_timesteps
    denoise_start = num_timesteps - round(
        (STEPS - protocol.inversion_steps) / STEPS * num_timesteps
    )
    guidance_end = denoise_start - round(protocol.canny_steps / STEPS * num_timesteps)
    intervals = [
        (denoise_start, num_timesteps),
        (guidance_end, denoise_start),
        (0, guidance_end),
    ]
    probabilities = np.array([hi - lo for lo, hi in intervals], dtype=np.float64) / num_timesteps

    for _ in tqdm(range(protocol.lora_steps), desc="Adapt"):
        latents = posterior.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        # Pick one interval per batch, then draw a timestep for each crop.
        stage = np.random.choice(3, p=probabilities) if use_controlnet else None
        lo, hi = intervals[stage] if use_controlnet else (0, num_timesteps)
        timesteps = torch.randint(lo, hi, (batch_size,), device=latents.device)
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        residuals = {}
        if use_controlnet and stage < 2:
            down, mid = controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text,
                controlnet_cond=condition,
                conditioning_scale=protocol.controlnet_condition_scale,
                return_dict=False,
            )
            residuals = dict(
                down_block_additional_residuals=down, mid_block_additional_residual=mid
            )
        prediction = unet(noisy_latents, timesteps, text, **residuals).sample
        loss = F.mse_loss(prediction.float(), noise.float())
        accelerator.backward(loss)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

    for name, layers in adapters.items():
        LoraLoaderMixin.save_lora_weights(
            save_directory=str(directory / name),
            unet_lora_layers=layers,
            text_encoder_lora_layers=None,
            safe_serialization=True,
        )
