#!/usr/bin/env python
"""
End-to-end MVSA prep:
- Parse labelResultAll.txt (per-annotator text/image labels)
- Discard samples where all three annotators disagree within a modality
- Derive text_label/image_label (majority or first tie-break)
- Discard samples where text vs image disagree
- Build CSV with: id, text_path, image_path, label, image_description
- Stratified train/valid/test splits
"""

import argparse
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

def parse_labels(label_file: Path):
    """Parse the tab-delimited labelResultAll.txt file."""
    df_raw = pd.read_csv(label_file, sep="\t", dtype=str)
    cols = list(df_raw.columns)
    if len(cols) < 4:
        raise ValueError(f"Unexpected columns in {label_file}: {cols}")

    # First column is ID, next three columns are annotator pairs "text,image"
    df_raw = df_raw.rename(columns={cols[0]: "id"})
    annot_cols = cols[1:4]

    def split_pair(val):
        if isinstance(val, str) and "," in val:
            t, i = val.split(",", 1)
            return t.strip(), i.strip()
        return None, None

    for idx, col in enumerate(annot_cols):
        tcol = f"text_{chr(ord('a') + idx)}"
        icol = f"image_{chr(ord('a') + idx)}"
        df_raw[tcol], df_raw[icol] = zip(*df_raw[col].apply(split_pair))

    return df_raw[["id", "text_a", "text_b", "text_c", "image_a", "image_b", "image_c"]]

def resolve_three(a, b, c):
    uniq = {a, b, c}
    if len(uniq) == 3:
        return None  # all different -> discard sample for that modality
    counts = pd.Series([a, b, c]).value_counts()
    return counts.idxmax()

def caption_image(path, processor, model, device):
    image = Image.open(path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(out[0], skip_special_tokens=True)

def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, default=Path("data/MVSA"))
    ap.add_argument("--out_dir", type=Path, default=Path("data/MVSA/splits"))
    ap.add_argument("--test_size", type=float, default=0.1)
    ap.add_argument("--val_size", type=float, default=0.1)
    ap.add_argument("--blip_model", type=str, default="Salesforce/blip-image-captioning-base")
    args = ap.parse_args()

    labels_path = args.data_root / "labelResultAll.txt"

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = parse_labels(labels_path)

    # Resolve per-modality labels; drop rows with unresolved modality
    df["text_label"] = df[["text_a", "text_b", "text_c"]].apply(lambda r: resolve_three(*r), axis=1)
    df["image_label"] = df[["image_a", "image_b", "image_c"]].apply(lambda r: resolve_three(*r), axis=1)
    df = df.dropna(subset=["text_label", "image_label"])

    # Drop disagreements between modalities
    df = df[df["text_label"] == df["image_label"]].copy()
    df["label"] = df["text_label"]

    # Paths (MVSA raw pack stores both under data/{id}.txt/.jpg)
    df["text_path"] = df["id"].apply(lambda x: args.data_root / "data" / f"{x}.txt")
    df["image_path"] = df["id"].apply(lambda x: args.data_root / "data" / f"{x}.jpg")

    # Drop rows with missing or unreadable files
    initial_len = len(df)
    df = df[df["text_path"].apply(lambda p: Path(p).exists()) & df["image_path"].apply(lambda p: Path(p).exists())].copy()
    missing_dropped = initial_len - len(df)
    if missing_dropped:
        print(f"Dropped {missing_dropped} rows due to missing text/image files.")

    if not df.empty:
        good_mask = df["image_path"].apply(is_valid_image)
        unreadable_dropped = len(df) - good_mask.sum()
        df = df[good_mask].copy()
        if unreadable_dropped:
            print(f"Dropped {unreadable_dropped} rows due to unreadable images.")
    else:
        print("No rows left after missing-file filtering; exiting.")
        return

    # Generate image descriptions
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    processor = BlipProcessor.from_pretrained(args.blip_model)
    model = BlipForConditionalGeneration.from_pretrained(args.blip_model).to(device).eval()

    if df.empty:
        print("No rows to caption; exiting.")
        return

    descriptions = []
    keep_indices = []
    for idx, p in tqdm(list(df["image_path"].items()), desc="Captioning images"):
        try:
            descriptions.append(caption_image(p, processor, model, device))
            keep_indices.append(idx)
        except Exception as e:
            print(f"Skipping {p} due to error: {e}")
            continue
    if not keep_indices:
        print("No images captioned successfully; exiting.")
        return
    df = df.loc[keep_indices].copy()
    df["image_description"] = descriptions

    # Final columns
    df = df[["id", "text_path", "image_path", "label", "image_description"]]

    # Stratified splits
    train_df, temp_df = train_test_split(df, test_size=args.test_size + args.val_size,
                                         stratify=df["label"], random_state=42)
    val_size_adj = args.val_size / (args.test_size + args.val_size)
    val_df, test_df = train_test_split(temp_df, test_size=1 - val_size_adj,
                                       stratify=temp_df["label"], random_state=42)

    train_df.to_csv(args.out_dir / "train.csv", index=False)
    val_df.to_csv(args.out_dir / "valid.csv", index=False)
    test_df.to_csv(args.out_dir / "test.csv", index=False)
    print(f"Saved splits to {args.out_dir}")

if __name__ == "__main__":
    main()
