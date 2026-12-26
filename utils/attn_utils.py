"""Share source appearance across the source and edited branches of a U-Net pass."""

import torch
import torch.nn.functional as F
from einops import rearrange


class MutualAttention:
    """Reuse source keys and values in the last six SD 1.5 self-attention blocks."""

    def __init__(self):
        self.layer = 0

    def __call__(self, q, k, v, is_cross):
        """Attend to tensors shaped (batch, heads, tokens, head dimension)."""
        # SD 1.5 visits self-attention and cross-attention in pairs.
        share = not is_cross and self.layer // 2 >= 10
        self.layer = (self.layer + 1) % self.num_layers
        if share:
            # Join the two query sequences so both attend to the same source keys.
            q = torch.cat([q[:1], q[1:2]], dim=2)
            k, v = k[:1], v[:1]
        attended = F.scaled_dot_product_attention(q, k, v)
        if share:
            attended = torch.cat(attended.chunk(2, dim=2), dim=0)
        return rearrange(attended, "b h n d -> b n (h d)")


def _attention_forward(attn, editor):
    """Build a forward pass that delegates attention to the shared editor."""

    def forward(hidden_states, encoder_hidden_states=None, attention_mask=None):
        residual = hidden_states
        input_ndim = hidden_states.ndim
        is_cross = encoder_hidden_states is not None

        if input_ndim == 4:
            batch_size, channels, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channels, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        # Some Diffusers processors store LoRA projections separately from the layer.
        processor = getattr(attn, "processor", None)
        has_lora = (
            processor is not None
            and hasattr(processor, "to_q_lora")
            and hasattr(processor, "to_k_lora")
            and hasattr(processor, "to_v_lora")
            and hasattr(processor, "to_out_lora")
        )

        query = attn.to_q(hidden_states)
        if has_lora:
            query = query + processor.to_q_lora(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        if has_lora:
            key = key + processor.to_k_lora(encoder_hidden_states)
            value = value + processor.to_v_lora(encoder_hidden_states)

        query, key, value = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=attn.heads), (query, key, value)
        )

        hidden_states = editor(query, key, value, is_cross)

        hidden_states = attn.to_out[0](hidden_states)
        if has_lora:
            hidden_states = hidden_states + processor.to_out_lora(hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channels, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

    return forward


def share_attention(unet):
    """Patch the U-Net in place, sharing one layer counter across attention calls."""
    editor = MutualAttention()
    layers = [module for module in unet.modules() if module.__class__.__name__ == "Attention"]
    editor.num_layers = len(layers)
    for layer in layers:
        layer.forward = _attention_forward(layer, editor)
