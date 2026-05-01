# src/models/moe_llava_wrapper.py
"""
MoE-LLaVA inference wrapper with gate-weight capture.

Gate logits live in model.model.layers[i].mlp.deepspeed_moe.gate.wg — a Linear
whose output is raw router logits (shape [tokens, num_experts]).
We hook each such Linear to capture softmax(logits) per forward pass.
"""
import os
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

# Must be set before any torch import of inductor / dynamo
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from src.models.base_wrapper import BaseVLMWrapper


def _conv_template_for(model_name: str) -> str:
    n = model_name.lower()
    if "stablelm" in n:
        return "stablelm"
    if "phi" in n:
        return "phi"
    if "qwen" in n:
        return "qwen"
    return "mistral"


class MoELLaVAWrapper(BaseVLMWrapper):
    def __init__(self):
        # Each entry is a list of per-forward-call tensors [tokens, n_experts].
        # Prefill has many tokens; each decode step has exactly 1 token.
        self._gate_cache: dict[str, list] = {}
        # Parallel cache for raw pre-softmax router logits (for logit-vs-combine
        # probe ablation, see scripts/26_logit_probe_compare.py).
        self._gate_logits_cache: dict[str, list] = {}
        self._hooks = []
        self.model = None
        self.tokenizer = None
        self.processor = None
        self._conv_template = "stablelm"

    def load(self, model_path: str, device: str = "cuda") -> None:
        import sys
        sys.path.insert(0, "vendor/MoE-LLaVA")

        # DeepSpeed MoE requires distributed, even for single-GPU inference.
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29520")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl", init_method="env://", world_size=1, rank=0
            )
        import deepspeed
        if deepspeed.comm.comm.cdb is None:
            deepspeed.init_distributed(dist_backend="nccl", init_method="env://")

        from moellava.model.builder import load_pretrained_model
        from moellava.mm_utils import get_model_name_from_path

        model_name = get_model_name_from_path(model_path)
        self._conv_template = _conv_template_for(model_name)
        self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
            model_path=model_path,
            model_base=None,
            model_name=model_name,
            load_4bit=False,
            device=device,
        )
        self.device = device
        self.model.eval()
        self._register_gate_hooks()

    def _register_gate_hooks(self):
        """Hook each TopKGate to capture router combine_weights AND raw logits.

        DeepSpeed calls F.linear(input, self.wg.weight) directly, bypassing
        wg.forward() and any hooks on wg. We hook TopKGate.forward instead.
        TopKGate returns (l_aux, combine_weights, dispatch_mask, exp_counts);
        combine_weights[token, expert] is the sparse (top-k masked) routing probability.

        We additionally re-apply the gate's Linear to the input to recover the
        DENSE pre-softmax router logits — these expose un-selected expert
        magnitudes and routing uncertainty that are destroyed by the softmax+top-k
        composition. Used by the logit-vs-combine_weights probe ablation
        (see scripts/25_extract_logits_only.py / scripts/26_logit_probe_compare.py).
        """
        n_registered = 0
        for name, module in self.model.named_modules():
            # Match: model.layers.N.mlp.deepspeed_moe.gate  (TopKGate)
            if name.endswith(".mlp.deepspeed_moe.gate"):
                def make_hook(lname):
                    def hook(mod, inp, out):
                        # out: (l_aux, combine_weights, dispatch_mask, exp_counts)
                        # combine_weights: [tokens, n_experts, capacity] — sum capacity dim
                        w = out[1].sum(-1).float().detach().cpu()  # [tokens, n_experts]
                        self._gate_cache.setdefault(lname, []).append(w)
                        # Re-apply F.linear with wg.weight to recover raw pre-softmax logits.
                        # Mirrors DeepSpeed's internal `F.linear(input.float(), self.wg.weight.float())`.
                        try:
                            hidden = inp[0]
                            logits = torch.nn.functional.linear(
                                hidden.float(), mod.wg.weight.float(), bias=None
                            ).detach().cpu()
                            self._gate_logits_cache.setdefault(lname, []).append(logits)
                        except Exception:
                            # Fall through: probe ablation is optional, never break gen.
                            pass
                    return hook
                self._hooks.append(module.register_forward_hook(make_hook(name)))
                n_registered += 1
        print(f"[MoELLaVAWrapper] registered {n_registered} gate hooks")

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 128) -> str:
        from moellava.conversation import conv_templates, SeparatorStyle
        from moellava.mm_utils import (tokenizer_image_token, process_images,
                                        KeywordsStoppingCriteria)
        from moellava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

        self.clear_gate_cache()
        image = Image.open(image_path).convert("RGB")

        full_prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
        conv = conv_templates[self._conv_template].copy()
        conv.append_message(conv.roles[0], full_prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)

        image_tensor = process_images([image], self.processor["image"], self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [t.to(self.device, dtype=torch.float16) for t in image_tensor]
        else:
            image_tensor = image_tensor.to(self.device, dtype=torch.float16)

        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=image_tensor,
                do_sample=False,
                temperature=0,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )

        output = self.tokenizer.decode(
            output_ids[0, input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        if stop_str and output.endswith(stop_str):
            output = output[:-len(stop_str)].strip()
        return output

    def _vision_num_patches(self) -> int:
        """Number of image tokens the vision tower expands <image> into."""
        try:
            vt = self.model.get_vision_tower()
            if hasattr(vt, "num_patches"):
                return int(vt.num_patches)
            cfg = getattr(vt, "config", None) or getattr(vt, "vision_config", None)
            if cfg is not None and hasattr(cfg, "image_size") and hasattr(cfg, "patch_size"):
                return int((cfg.image_size // cfg.patch_size) ** 2)
        except Exception:
            pass
        # Fallback for CLIP-ViT-L/14@336 used by MoE-LLaVA-StableLM
        return 576

    def generate_with_attention(
        self, image_path: str, prompt: str, max_new_tokens: int = 128,
    ) -> dict:
        """
        Like generate(), but also captures per-layer attention during decoding
        and reduces it to image-attention mass per (generated_token, layer, head).

        Returns:
          {
            "text": str,
            "generated_ids": List[int],     # decoded token ids (same length as n_gen)
            "image_mass": np.ndarray,       # (n_gen, L, H) float32 — sum of attention
                                            # weights on image-token columns, per layer/head
            "n_gen": int,
            "img_start": int,               # index in T_k where image tokens start
            "img_end": int,                 # exclusive upper bound
            "prefill_len": int,             # length of prefix incl. image-expanded tokens
          }
        """
        import numpy as np
        from moellava.conversation import conv_templates, SeparatorStyle
        from moellava.mm_utils import (tokenizer_image_token, process_images,
                                        KeywordsStoppingCriteria)
        from moellava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN

        self.clear_gate_cache()
        image = Image.open(image_path).convert("RGB")

        full_prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
        conv = conv_templates[self._conv_template].copy()
        conv.append_message(conv.roles[0], full_prompt)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)

        image_tensor = process_images([image], self.processor["image"], self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [t.to(self.device, dtype=torch.float16) for t in image_tensor]
        else:
            image_tensor = image_tensor.to(self.device, dtype=torch.float16)

        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)

        # Locate the single <image> slot in input_ids (pre-expansion).
        img_tok_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False)
        if img_tok_positions.numel() == 0:
            raise RuntimeError("IMAGE_TOKEN_INDEX not found in input_ids")
        img_slot = int(img_tok_positions[0].item())
        num_patches = self._vision_num_patches()
        # After prepare_inputs_labels_for_multimodal the single slot expands into
        # `num_patches` embeddings, so img tokens occupy [img_slot, img_slot+num_patches).
        img_start = img_slot
        img_end = img_slot + num_patches

        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                images=image_tensor,
                do_sample=False,
                temperature=0,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
                output_attentions=True,
                return_dict_in_generate=True,
            )

        sequences = outputs.sequences               # (1, total_ids)
        gen_ids = sequences[0, input_ids.shape[1]:].tolist()
        attn_steps = outputs.attentions             # tuple of steps
        # Step 0 is prefill; remaining are decode steps (one query token each).
        if len(attn_steps) == 0:
            prefill_len = 0
            decode_steps: tuple = ()
        else:
            prefill_layer0 = attn_steps[0][0]       # (1, H, T_pre, T_pre)
            prefill_len = int(prefill_layer0.shape[-1])
            decode_steps = attn_steps[1:]
        n_gen = len(decode_steps)
        if n_gen == 0:
            image_mass = np.zeros((0, 0, 0), dtype=np.float32)
        else:
            n_layers = len(decode_steps[0])
            n_heads = int(decode_steps[0][0].shape[1])
            image_mass = np.zeros((n_gen, n_layers, n_heads), dtype=np.float32)
            for g, step in enumerate(decode_steps):
                for li, layer_attn in enumerate(step):
                    # layer_attn: (1, H, 1, T_k_g); img span is stable across steps.
                    mass = layer_attn[0, :, 0, img_start:img_end].float().sum(dim=-1)
                    image_mass[g, li, :] = mass.detach().cpu().numpy()

        output_text = self.tokenizer.decode(
            sequences[0, input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        if stop_str and output_text.endswith(stop_str):
            output_text = output_text[: -len(stop_str)].strip()

        return {
            "text": output_text,
            "generated_ids": gen_ids,
            "image_mass": image_mass,
            "n_gen": n_gen,
            "img_start": img_start,
            "img_end": img_end,
            "prefill_len": prefill_len,
        }

    def get_gate_weights(self) -> dict[str, torch.Tensor]:
        """Return {layer: Tensor[n_generated, n_experts]} for decode steps only.

        Decode steps have exactly 1 token (use_cache=True). Prefill has more tokens
        and corresponds to image+prompt context — filtered out here because the
        dataset builder indexes by generated-token position.
        """
        result = {}
        for k, tensors in self._gate_cache.items():
            decode = [t for t in tensors if t.shape[0] == 1]
            if decode:
                result[k] = torch.cat(decode, dim=0)  # [n_generated, n_experts]
        return result

    def get_prefill_gate_weights(self) -> dict[str, torch.Tensor]:
        """Return {layer: Tensor[n_input_tokens, n_experts]} for the prefill step."""
        result = {}
        for k, tensors in self._gate_cache.items():
            prefill = [t for t in tensors if t.shape[0] > 1]
            if prefill:
                result[k] = torch.cat(prefill, dim=0)
        return result

    def get_gate_logits(self) -> dict[str, torch.Tensor]:
        """Return {layer: Tensor[n_generated, n_experts]} of raw pre-softmax router
        logits for decode steps only. Pair with `get_gate_weights()` for the
        logit-vs-combine_weights probe ablation."""
        result = {}
        for k, tensors in self._gate_logits_cache.items():
            decode = [t for t in tensors if t.shape[0] == 1]
            if decode:
                result[k] = torch.cat(decode, dim=0)
        return result

    def clear_gate_cache(self) -> None:
        self._gate_cache = {}
        self._gate_logits_cache = {}

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
