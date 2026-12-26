"""Edit points, lines and regions with Canny guidance and paired DDIM denoising."""

import gc
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2  # noqa: F401  Load the environment libpng before torch.
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionPipeline,
)
from tqdm.auto import tqdm

from cannydrag_pipeline_line import line_maps
from cannydrag_pipeline_point import point_maps
from cannydrag_pipeline_region import region_maps
from utils.attn_utils import share_attention
from utils.canny_drag_utils import STEPS, TASKS, canny_edges
from utils.drag_utils import (
    check_handle_reach_target,
    interpolate_feature_patch,
    point_tracking,
)
from utils.lora_utils import CONTROL, MODEL, VAE, load_adapters, train_adapters

EDGE_MAPS = {"point": point_maps, "line": line_maps, "region": region_maps}


class CannyDrag:
    """Track handles and optimize the edited latent for one source image.

    The reference and edited branches start from the same inverted latent.
    Only the edited branch receives motion supervision.
    """

    def __init__(self, sample, weights, protocol):
        self.protocol = protocol
        self.canny_steps = protocol.canny_steps
        self.scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )

        pipe = StableDiffusionPipeline.from_pretrained(MODEL, scheduler=self.scheduler).to("cuda")
        self.unet = pipe.unet
        self.vae = AutoencoderKL.from_pretrained(VAE).to("cuda")
        self.controlnet = ControlNetModel.from_pretrained(CONTROL).to("cuda")
        if protocol.use_lora:
            load_adapters(self.unet, self.controlnet, weights, protocol)
        self.vae.requires_grad_(False)

        self.scheduler.set_timesteps(STEPS)
        self.times = self.scheduler.timesteps[-protocol.inversion_steps :]
        set_seed(protocol.seed)
        tokens = pipe.tokenizer(
            sample.prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        )
        with torch.no_grad():
            self.text = pipe.text_encoder(tokens.input_ids.cuda())[0]

        # Input pairs alternate handle and target in image (x, y) coordinates.
        # Tracking uses (row, column) on a half-resolution feature grid.
        height, width = sample.image.shape[:2]
        self.resolution = (height // 2, width // 2)
        points = [
            torch.tensor([y / height * (height // 2), x / width * (width // 2)]).round()
            for x, y in sample.points
        ]
        self.initial = points[::2]
        self.targets = points[1::2]
        self.handles = self.initial.copy()
        self.stalled = 0
        self.finished = False

    def predict(self, z, t, condition):
        """Predict noise for one latent or a batch ordered as [source, edit]."""
        text = self.text if z.shape[0] == 1 else torch.cat([self.text, self.text])
        residuals = {}
        if condition is not None:
            # ControlNet expects the spatial dimensions of the decoded latent.
            image_size = (8 * z.shape[-2], 8 * z.shape[-1])
            if condition.shape[-2:] != image_size:
                condition = F.interpolate(
                    condition, image_size, mode="bilinear", align_corners=False
                )
            down, mid = self.controlnet(
                z,
                t,
                encoder_hidden_states=text,
                controlnet_cond=condition,
                conditioning_scale=self.protocol.controlnet_condition_scale,
                return_dict=False,
            )
            residuals = dict(
                down_block_additional_residuals=down, mid_block_additional_residual=mid
            )
        return self.unet(z, t, encoder_hidden_states=text, return_dict=False, **residuals)[0]

    def features(self, z, t, condition):
        """Return the next denoised latent and the current U-Net feature map."""
        # Index 0 captures the middle feature after ControlNet adds its residual.
        # Higher indices select the outputs of the upsampling blocks.
        captured = []
        block_index = self.protocol.feature_idx
        if block_index == 0:
            hook = self.unet.up_blocks[0].register_forward_pre_hook(
                lambda module, args, kwargs: captured.append(kwargs["hidden_states"]),
                with_kwargs=True,
            )
        else:
            hook = self.unet.up_blocks[block_index - 1].register_forward_hook(
                lambda module, args, out: captured.append(out)
            )
        try:
            noise = self.predict(z, t, condition)
        finally:
            hook.remove()
        feature = F.interpolate(captured[0].float(), self.resolution, mode="bilinear")
        return self.scheduler.step(noise, t, z, return_dict=False)[0], feature

    @torch.no_grad()
    def invert(self, image, edges):
        """Encode the source and follow the DDIM schedule from low to high noise."""
        z = self.vae.encode(image).latent_dist.mean * 0.18215
        stride = self.scheduler.config.num_train_timesteps // STEPS
        # Reversing the schedule puts the guided steps at the end of inversion.
        for i, t in enumerate(reversed(self.times)):
            noise = self.predict(z, t, edges if i >= len(self.times) - self.canny_steps else None)
            previous_t = t - stride
            alpha = (
                self.scheduler.alphas_cumprod[previous_t]
                if previous_t >= 0
                else self.scheduler.final_alpha_cumprod
            )
            next_alpha = self.scheduler.alphas_cumprod[t]
            clean_latent = (z - (1 - alpha) ** 0.5 * noise) / alpha**0.5
            z = next_alpha**0.5 * clean_latent + (1 - next_alpha) ** 0.5 * noise
        return z

    @torch.no_grad()
    def references(self, z, edges):
        """Cache source latents and features for each potential optimization step."""
        references = []
        for i, t in enumerate(self.times[: self.protocol.optim_end_step]):
            z, feature = self.features(z, t, edges if i < self.canny_steps else None)
            references.append((z.cpu(), feature.cpu()))
        return references

    def motion_loss(self, feature, reference):
        """Match each source patch to a patch one move closer to the target."""
        cfg = self.protocol
        loss = 0.0
        for handle, target, initial in zip(self.handles, self.targets, self.initial):
            distance = (target - handle).norm()
            if distance < 2:
                continue
            delta = (target - handle) / distance * min(cfg.d, distance)
            source_patch = interpolate_feature_patch(
                reference, initial[0], initial[1], cfg.r1
            ).detach()
            shifted_patch = interpolate_feature_patch(
                feature, handle[0] + delta[0], handle[1] + delta[1], cfg.r1
            )
            loss += (2 * cfg.r1) ** 2 * F.l1_loss(source_patch, shifted_patch)
        return loss

    def optimize(self, z, t, edges, ref, mask):
        """Alternate latent updates and handle tracking at a single DDIM timestep."""
        cfg = self.protocol
        z = z.detach().clone().requires_grad_()
        reference_latent, reference_feature = (x.cuda() for x in ref)
        accelerator = Accelerator(mixed_precision="fp16")
        optimizer = torch.optim.Adam([z], lr=cfg.latent_lr)
        z, self.unet, optimizer = accelerator.prepare(z, self.unet, optimizer)

        first_update = True
        tracking_rounds = latent_updates = 0
        while tracking_rounds < cfg.track_per_step:
            optimizer.zero_grad()
            next_latent, feature = self.features(z, t, edges)
            if first_update:
                point_tracking(reference_feature, feature, self.handles, self.initial, cfg.r2)
                first_update = False
            if (
                check_handle_reach_target(self.handles, self.targets)
                or self.stalled >= cfg.max_track_no_change
            ):
                self.finished = True
                break

            # Penalize changes to the denoised latent outside the editable mask.
            motion = self.motion_loss(feature, reference_feature)
            loss = motion + cfg.lam * ((next_latent - reference_latent) * (1.0 - mask)).abs().sum()
            accelerator.backward(loss)
            optimizer.step()

            # Several gradient updates can precede one tracking round.
            latent_updates += 1
            if (
                latent_updates >= cfg.max_drag_per_track
                or motion <= cfg.drag_loss_threshold * (2 * cfg.r1) ** 2
            ):
                previous_handles = self.handles.copy()
                point_tracking(reference_feature, feature, self.handles, self.initial, cfg.r2)
                unchanged = all(torch.equal(a, b) for a, b in zip(previous_handles, self.handles))
                self.stalled = self.stalled + 1 if unchanged else 0
                tracking_rounds += 1
                latent_updates = 0
        return z.detach()

    def run(self, sample):
        """Return the RGB edit and two edge previews with dark edges on white."""
        image = torch.from_numpy(sample.image).float() / 127.5 - 1
        source = (image + 1).mul(127.5).clamp(0, 255).byte().numpy()
        image = image.permute(2, 0, 1)[None].cuda()
        edges = canny_edges(source, self.protocol)
        edge_maps = (
            list(EDGE_MAPS[sample.task](edges, sample, self.canny_steps)) if self.canny_steps else []
        )

        def condition(frame):
            """Convert a byte edge map to a 1 × 3 × H × W ControlNet input in [0, 1]."""
            return (
                torch.from_numpy(np.repeat(frame[:, :, None], 3, axis=2))
                .float()
                .div(255)
                .permute(2, 0, 1)[None]
                .cuda()
            )

        original_edges = condition(edges)
        z = self.invert(image, original_edges)
        references = self.references(z, original_edges)
        source_z = z.clone()

        # Project the edit mask through the tracking grid onto the latent grid.
        mask = torch.from_numpy((sample.mask > 0).astype(np.float32))[None, None].cuda()
        mask = F.interpolate(
            F.interpolate(mask, self.resolution, mode="nearest"), z.shape[-2:], mode="nearest"
        )

        sharing_attention = False
        for i, t in enumerate(tqdm(self.times, desc="Edit")):
            moved_condition = condition(edge_maps[i]) if i < self.canny_steps else None
            if (
                i < self.protocol.optim_end_step
                and not self.finished
                and self.stalled < self.protocol.max_track_no_change
            ):
                z = self.optimize(z, t, moved_condition, references[i], mask)
            elif not sharing_attention:
                # Tracking can finish before the edge guidance schedule ends.
                share_attention(self.unet)
                sharing_attention = True

            # Keep the source first so both branches can attend to its appearance.
            with torch.no_grad():
                paired_edges = (
                    torch.cat([original_edges, moved_condition])
                    if moved_condition is not None
                    else None
                )
                noise = self.predict(torch.cat([source_z, z]), t, paired_edges)
                z = self.scheduler.step(noise[1:2], t, z, return_dict=False)[0]
                source_z = self.scheduler.step(noise[:1], t, source_z, return_dict=False)[0]

        with torch.no_grad():
            result = (self.vae.decode((1 / 0.18215) * z).sample / 2 + 0.5).clamp(0, 1)
            result = F.interpolate(result, sample.image.shape[:2], mode="bilinear")
            rgb = (result[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return rgb, 255 - edges, 255 - (edge_maps[-1] if edge_maps else edges)


def edit(sample, protocol=None, weights=None):
    """Run one edit and return the image, source edges and moved edges.

    The demo uses a temporary adapter directory. Benchmarks pass a directory
    for the current sample so later runs can load the same weights.
    """
    protocol = protocol or TASKS[sample.task]
    if not torch.cuda.is_available():
        raise RuntimeError("CannyDrag requires a CUDA GPU.")
    weight_context = (
        TemporaryDirectory(prefix="cannydrag-") if weights is None else nullcontext(weights)
    )
    try:
        with weight_context as weight_dir:
            directory = Path(weight_dir)
            if protocol.train_lora:
                train_adapters(sample.image, sample.prompt, protocol, directory)
                gc.collect()
                torch.cuda.empty_cache()
            return CannyDrag(sample, directory, protocol).run(sample)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
