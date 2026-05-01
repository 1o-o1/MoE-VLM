# src/models/deepseek_wrapper.py
"""
DeepSeek-VL2-Tiny wrapper with gate-weight extraction hooks.
DeepSeek-VL2 uses MoE blocks with gate modules accessible via
model.language_model.model.layers[i].mlp.gate.
"""
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

from src.models.base_wrapper import BaseVLMWrapper


class DeepSeekVL2Wrapper(BaseVLMWrapper):
    def __init__(self):
        self._gate_cache: dict[str, torch.Tensor] = {}
        self._hooks = []
        self.model = None
        self.tokenizer = None
        self.processor = None

    def load(self, model_path: str, device: str = "cuda") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM

        self.processor = DeepseekVLV2Processor.from_pretrained(model_path)
        self.tokenizer = self.processor.tokenizer
        self.model = DeepseekVLV2ForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        self.model.eval()
        self.device = device
        self._register_gate_hooks()

    def _register_gate_hooks(self):
        """Hook each MoE gate module to capture softmax weights."""
        for name, module in self.model.named_modules():
            if "mlp.gate" in name and hasattr(module, "weight"):
                layer_name = name

                def make_hook(lname):
                    def hook(module, input, output):
                        # output may be tuple; take first element
                        logits = output[0] if isinstance(output, tuple) else output
                        weights = F.softmax(logits.float(), dim=-1)
                        self._gate_cache[lname] = weights.detach().cpu()
                    return hook

                h = module.register_forward_hook(make_hook(layer_name))
                self._hooks.append(h)

    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 128) -> str:
        self.clear_gate_cache()
        image = Image.open(image_path).convert("RGB")

        conversation = [
            {
                "role": "<|User|>",
                "content": f"<image>\n{prompt}",
                "images": [image],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]

        inputs = self.processor(
            conversations=conversation,
            images=[image],
            force_batchify=True,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0,
            )

        # Decode only the newly generated tokens
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[0, input_len:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def get_gate_weights(self) -> dict[str, torch.Tensor]:
        return dict(self._gate_cache)

    def clear_gate_cache(self) -> None:
        self._gate_cache = {}

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
