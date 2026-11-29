"""
LoRA adapters for Leffa's generative UNet, shared by training and inference.

The adapters sit on the self-attention layers (attn1) only. Leffa has no
cross-attention; the garment reaches the person through self-attention, where
garment tokens are concatenated onto the person's, so that is the part to tune.
"""

TARGETS = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"]


def add_lora(unet, rank: int):
    """Inject empty adapters into the UNet, in place."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGETS, init_lora_weights="gaussian")
    return inject_adapter_in_model(config, unet)


def lora_state(unet) -> dict:
    """Just the adapter weights, for saving."""
    from peft import get_peft_model_state_dict

    return {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}


def load_lora(unet, path: str):
    """Inject adapters sized to match the file at `path`, then load it."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(path)
    rank = next(v.shape[0] for k, v in state.items() if "lora_A" in k)
    add_lora(unet, rank)
    set_peft_model_state_dict(unet, state)
    return unet
