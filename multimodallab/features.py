"""Extract frozen CLIP image/text features for all project samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from .data import clean_text, iter_samples, load_manifest


def extract_features(
    zip_path: Path,
    cache_path: Path,
    *,
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 64,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    train_manifest, test_manifest = load_manifest(zip_path)
    train_raw = [item.text for item in iter_samples(zip_path, train_manifest, clean=False, with_images=False)]
    train_clean = [clean_text(text) for text in train_raw]
    test_raw = [item.text for item in iter_samples(zip_path, test_manifest, clean=False, with_images=False)]
    test_clean = [clean_text(text) for text in test_raw]
    train_samples = list(iter_samples(zip_path, train_manifest, clean=False, with_images=True))
    test_samples = list(iter_samples(zip_path, test_manifest, clean=False, with_images=True))

    def run(samples, raw_texts, clean_texts):
        image_features = []
        clean_features = []
        raw_features = []
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                batch = samples[start : start + batch_size]
                images = [item.image for item in batch]
                image_inputs = processor(images=images, return_tensors="pt")
                image_embed = model.get_image_features(
                    pixel_values=image_inputs["pixel_values"].to(device)
                )
                image_features.append(F.normalize(image_embed, dim=-1).cpu().numpy())
                for texts, target in ((clean_texts, clean_features), (raw_texts, raw_features)):
                    text_inputs = processor(
                        text=texts[start : start + batch_size],
                        padding=True,
                        truncation=True,
                        max_length=77,
                        return_tensors="pt",
                    )
                    text_embed = model.get_text_features(
                        input_ids=text_inputs["input_ids"].to(device),
                        attention_mask=text_inputs["attention_mask"].to(device),
                    )
                    target.append(F.normalize(text_embed, dim=-1).cpu().numpy())
                print(f"features {min(start + batch_size, len(samples))}/{len(samples)}", flush=True)
        return np.concatenate(image_features), np.concatenate(clean_features), np.concatenate(raw_features)

    train_image, train_text_clean, train_text_raw = run(train_samples, train_raw, train_clean)
    test_image, test_text_clean, test_text_raw = run(test_samples, test_raw, test_clean)
    payload = {
        "train_image": train_image,
        "train_text_clean": train_text_clean,
        "train_text_raw": train_text_raw,
        "train_y": np.asarray([item.label for item in train_samples], dtype=np.int64),
        "train_guid": np.asarray([item.guid for item in train_samples]),
        "test_image": test_image,
        "test_text_clean": test_text_clean,
        "test_text_raw": test_text_raw,
        "test_guid": np.asarray([item.guid for item in test_samples]),
    }
    np.savez_compressed(cache_path, **payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[2] / "project5.zip")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent.parent / "outputs/cache/features.npz")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    data = extract_features(args.zip, args.cache, batch_size=args.batch_size)
    print({key: value.shape for key, value in data.items()})


if __name__ == "__main__":
    main()