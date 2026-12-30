"""Qwen3-VL conditioning. Only image-pad rows are eligible for dropout."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Condition:
    features: torch.Tensor
    image_rows: torch.Tensor

    def thin(self, fraction: float, seed: int) -> "Condition":
        """Remove a fixed number of rows after encoding. Preserve order and all delimiters."""
        if not 0 <= fraction <= 1:
            raise ValueError("dropout must be between 0 and 1")
        positions = self.image_rows.nonzero().flatten().cpu()
        count = round(len(positions) * fraction)
        if count == 0:
            return self
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(positions), generator=generator)
        keep = torch.ones(len(self.features), dtype=torch.bool)
        keep[positions[order[:count]]] = False
        keep = keep.to(self.features.device)
        return Condition(self.features[keep], self.image_rows[keep])


def splice(vl, text_encoder):
    """Keep the vision tower, merger and M-RoPE. Require every LM weight to match."""
    vl.language_model.load_state_dict(text_encoder.state_dict(), strict=True)


@torch.inference_mode()
def encode(vl, processor, images, prompt, layers, max_pixels):
    """One VL forward for all requested zero-based decoder layers."""
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    chat = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    options = {}
    if images:
        options.update(images=images, size={"shortest_edge": 32**2, "longest_edge": max_pixels})
    inputs = processor(text=[chat], return_tensors="pt", **options).to(vl.device)
    outputs = vl(**inputs, output_hidden_states=True, use_cache=False)
    valid = inputs.attention_mask[0].bool()
    image_rows = inputs.input_ids[0, valid] == vl.config.image_token_id
    if images and not image_rows.any():
        raise ValueError("VL template contained no image tokens")
    # hidden_states[0] is the embedding input. Block 34 is index 35, i.e. -2.
    return {
        layer: Condition(outputs.hidden_states[layer + 1][0, valid], image_rows) for layer in layers
    }
