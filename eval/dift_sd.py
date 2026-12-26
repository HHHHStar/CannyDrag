"""Extract dense Stable Diffusion 2.1 features for DragBench point matching."""

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline


class SDFeaturizer:
    """Read DIFT descriptors from the second upsampling block of the U-Net."""

    def __init__(self, model):
        self.pipe = StableDiffusionPipeline.from_pretrained(model, safety_checker=None)
        # Feature extraction only uses the VAE encoder.
        self.pipe.vae.decoder = None
        self.pipe.scheduler = DDIMScheduler.from_pretrained(model, subfolder="scheduler")
        self.pipe.to("cuda")
        self.pipe.enable_attention_slicing()

    @torch.no_grad()
    def forward(self, img_tensor, prompt):
        """Average eight noisy feature maps at timestep 261 for one CHW image in [-1, 1]."""
        pipe = self.pipe
        prompt_embeddings = pipe.encode_prompt(
            prompt=prompt, device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=False
        )[0].repeat(8, 1, 1)
        images = img_tensor.repeat(8, 1, 1, 1).cuda()
        latents = pipe.vae.encode(images).latent_dist.sample() * pipe.vae.config.scaling_factor
        timestep = torch.tensor(261, dtype=torch.long, device=latents.device)
        noisy_latents = pipe.scheduler.add_noise(latents, torch.randn_like(latents), timestep)
        return self._features(noisy_latents, timestep, prompt_embeddings).mean(0, keepdim=True)

    def _features(self, noisy, t, text):
        """Run the U-Net through the second upsampling block and return its activations."""
        unet = self.pipe.unet
        time_embedding = unet.time_embedding(
            unet.time_proj(t.expand(noisy.shape[0])).to(unet.dtype)
        )
        hidden_states = unet.conv_in(noisy)
        skip_states = (hidden_states,)
        for block in unet.down_blocks:
            context = (
                {"encoder_hidden_states": text}
                if getattr(block, "has_cross_attention", False)
                else {}
            )
            hidden_states, residuals = block(
                hidden_states=hidden_states, temb=time_embedding, **context
            )
            skip_states += residuals

        hidden_states = unet.mid_block(hidden_states, time_embedding, encoder_hidden_states=text)

        # When the latent grid is not divisible by the full upsampling factor,
        # match the next skip connection instead of doubling the spatial size.
        needs_upsample_size = any(size % (2**unet.num_upsamplers) for size in noisy.shape[2:])
        for block in unet.up_blocks[:2]:
            num_skips = len(block.resnets)
            residuals, skip_states = skip_states[-num_skips:], skip_states[:-num_skips]
            context = (
                {"encoder_hidden_states": text}
                if getattr(block, "has_cross_attention", False)
                else {}
            )
            hidden_states = block(
                hidden_states=hidden_states,
                temb=time_embedding,
                res_hidden_states_tuple=residuals,
                upsample_size=skip_states[-1].shape[2:] if needs_upsample_size else None,
                **context,
            )
        return hidden_states
