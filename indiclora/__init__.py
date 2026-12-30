"""LoRA fine-tuning of a small open LLM for Hindi and Telugu intent classification."""
import os
from pathlib import Path

# On a Mac, stop with an out-of-memory error at about 7 GB instead of pushing the whole machine into swap.
# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = os.environ.get("INDICLORA_BASE", "Qwen/Qwen3-0.6B")
BASE_REVISION = os.environ.get("INDICLORA_REVISION", "c1899de289a04d12100db370d81485cdf75e47ca")
EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
LANGS = {"hi": "hi-IN", "te": "te-IN"}
LANG_NAMES = {"hi": "Hindi", "te": "Telugu"}
