"""Export Apple MobileCLIP-S0 (image + text encoders, INT8 quantized) and CLIP tokenizer
for HawkLock Phase 2 semantic verification.

Usage:
    uv run --python 3.12 --with open_clip_torch --with timm --with onnx --with onnxruntime --with transformers --with pillow python scripts/export_mobileclip.py
"""

from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTokenizerFast


class NormalizedImageEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip_model = clip_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.clip_model.encode_image(pixel_values)
        return F.normalize(feats, dim=-1)


class NormalizedTextEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip_model = clip_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        feats = self.clip_model.encode_text(input_ids)
        return F.normalize(feats, dim=-1)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    models_dir = repo_root / "models"
    android_assets_dir = (
        repo_root / "android_app" / "app" / "src" / "main" / "assets" / "models"
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    android_assets_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading MobileCLIP2-S0 (dfndr2b)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "MobileCLIP2-S0", pretrained="dfndr2b"
    )
    model.eval()

    # Reparameterize MobileOne blocks into single inference Conv2d layers if supported.
    try:
        from open_clip.timm_model import TimmModel  # noqa: F401
        if hasattr(model.visual, "trunk") and hasattr(model.visual.trunk, "reparameterize"):
            model.visual.trunk.reparameterize()
            print("  Reparameterized MobileCLIP visual trunk.")
    except Exception as exc:
        print(f"  Note: reparameterize skipped ({exc})")

    # Inspect visual input resolution and normalization.
    img_size = getattr(model.visual, "image_size", 256)
    if isinstance(img_size, (tuple, list)):
        img_h, img_w = int(img_size[0]), int(img_size[1])
    else:
        img_h = img_w = int(img_size)
    context_len = int(getattr(model, "context_length", 77))
    print(f"  Image size: {img_h}x{img_w}, context_length: {context_len}")
    print(f"  Preprocess pipeline: {preprocess}")

    print("[2/5] Verifying tokenizer equivalence & saving clip_tokenizer.json...")
    oc_tokenizer = open_clip.get_tokenizer("MobileCLIP2-S0")
    hf_tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")

    for prompt in ["a photo of a bus", "red mug", "black cat", "person wearing white shirt"]:
        oc_ids = oc_tokenizer([prompt])[0].tolist()
        hf_ids = hf_tokenizer(
            prompt, padding="max_length", truncation=True, max_length=context_len
        )["input_ids"]
        # OpenAI CLIP pads with 0 in open_clip vs 49407 in HF; compare up to EOT token (49407).
        eot = 49407
        oc_prefix = oc_ids[: oc_ids.index(eot) + 1] if eot in oc_ids else oc_ids
        hf_prefix = hf_ids[: hf_ids.index(eot) + 1] if eot in hf_ids else hf_ids
        if oc_prefix != hf_prefix:
            raise RuntimeError(
                f"Tokenizer mismatch for '{prompt}': open_clip={oc_prefix} vs hf={hf_prefix}"
            )
    print("  Tokenizer verified: token IDs match open_clip exactly up to EOT (49407).")

    tok_out = models_dir / "clip_tokenizer.json"
    hf_tokenizer.backend_tokenizer.save(str(tok_out))
    shutil.copy2(tok_out, android_assets_dir / "clip_tokenizer.json")

    image_encoder = NormalizedImageEncoder(model).eval()
    text_encoder = NormalizedTextEncoder(model).eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_img_onnx = tmp / "clip_image_fp32.onnx"
        raw_txt_onnx = tmp / "clip_text_fp32.onnx"

        print("[3/5] Exporting FP32 ONNX models...")
        dummy_img = torch.randn(1, 3, img_h, img_w, dtype=torch.float32)
        dummy_ids = oc_tokenizer(["a photo of a bus"]).to(torch.int64)

        torch.onnx.export(
            image_encoder,
            (dummy_img,),
            str(raw_img_onnx),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
        torch.onnx.export(
            text_encoder,
            (dummy_ids,),
            str(raw_txt_onnx),
            input_names=["input_ids"],
            output_names=["text_embeds"],
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
        print(
            f"  FP32 sizes: image={raw_img_onnx.stat().st_size / 1e6:.2f} MB, "
            f"text={raw_txt_onnx.stat().st_size / 1e6:.2f} MB"
        )

        print("[4/5] Applying MatMul-only dynamic INT8 quantization (preserving Conv2d accuracy)...")
        img_out = models_dir / "clip_image.onnx"
        txt_out = models_dir / "clip_text.onnx"
        quantize_dynamic(
            model_input=str(raw_img_onnx),
            model_output=str(img_out),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
        )
        quantize_dynamic(
            model_input=str(raw_txt_onnx),
            model_output=str(txt_out),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
        )

    shutil.copy2(img_out, android_assets_dir / "clip_image.onnx")
    shutil.copy2(txt_out, android_assets_dir / "clip_text.onnx")

    print("[5/5] Verifying quantized ONNX sessions in onnxruntime...")
    img_sess = ort.InferenceSession(str(img_out), providers=["CPUExecutionProvider"])
    txt_sess = ort.InferenceSession(str(txt_out), providers=["CPUExecutionProvider"])

    test_img = np.zeros((1, 3, img_h, img_w), dtype=np.float32)
    test_ids = oc_tokenizer(["a photo of a bus"]).numpy().astype(np.int64)
    img_emb = img_sess.run(None, {"pixel_values": test_img})[0]
    txt_emb = txt_sess.run(None, {"input_ids": test_ids})[0]
    print(f"  Verified image output: shape={img_emb.shape}, norm={np.linalg.norm(img_emb):.4f}")
    print(f"  Verified text  output: shape={txt_emb.shape}, norm={np.linalg.norm(txt_emb):.4f}")
    print("Done:")
    print(f"  {img_out} ({img_out.stat().st_size / 1e6:.2f} MB)")
    print(f"  {txt_out} ({txt_out.stat().st_size / 1e6:.2f} MB)")
    print(f"  {tok_out} ({tok_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
