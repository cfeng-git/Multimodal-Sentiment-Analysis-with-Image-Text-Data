
print(">>> top-level main.py is executing")

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
print(">>> a")
from transformers import set_seed
print(">>> t")
from matplotlib import pyplot as plt
import pandas as pd 
print(">>> b")
from data.mvsa_mv import MVSA_MV
from models.image_only import ImageClassifier
from models.multimodal import MultimodalClassifier
from models.multimodal_2 import MultimodalClassifier_2
print(">>> c")
from models.text_only import TextClassifier
from utils.config import load_config, merge_config_and_args, validate_config
from tqdm.auto import tqdm 
from utils.losses import compute_frequency_class_weights, focal_loss
print(">>> import succeed")


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_SPLIT_DIR = PROJECT_ROOT / "data" / "MVSA" / "splits"
TRAIN_CSV = DATA_SPLIT_DIR / "train.csv"
VAL_CSV = DATA_SPLIT_DIR / "valid.csv"
TEST_CSV = DATA_SPLIT_DIR / "test.csv"
# TEXT_MODEL_ID = "vinai/bertweet-base"
# VISION_MODEL_ID = "google/vit-base-patch16-224"





def str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "t", "yes", "y"}


def parse_args():
    parser = argparse.ArgumentParser()

    # The only argument we require is the config file.
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Config name or path. If a bare name is given, searches 'configs/<name>.yaml'."
    )

    # Optional overrides (can add more if needed)
    parser.add_argument("--learning_rate", type=float, help="Override LR")
    parser.add_argument("--batch_size", type=int, help="Override batch size")
    parser.add_argument("--num_epochs", type=int, help="Override epochs")
    parser.add_argument(
        "--training",
        type=str2bool,
        default=True,
        help="Whether to run training (train/val) or just test evaluation.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Optional path to a model state_dict to load before training/eval.",
    )

    return parser.parse_args()


def plot_history(history, num_epochs, save_dir, model_key):
    epochs_range = range(1, num_epochs + 1)
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))

    axes[0, 0].plot(epochs_range, history["train_loss"], label="train")
    axes[0, 0].plot(epochs_range, history["val_loss"], label="val")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs_range, history["train_acc"], label="train")
    axes[0, 1].plot(epochs_range, history["val_acc"], label="val")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs_range, history["train_precision"], label="train")
    axes[1, 0].plot(epochs_range, history["val_precision"], label="val")
    axes[1, 0].set_title("Precision (macro)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()

    axes[1, 1].plot(epochs_range, history["train_recall"], label="train")
    axes[1, 1].plot(epochs_range, history["val_recall"], label="val")
    axes[1, 1].set_title("Recall (macro)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()

    axes[2, 0].plot(epochs_range, history["train_f1"], label="train")
    axes[2, 0].plot(epochs_range, history["val_f1"], label="val")
    axes[2, 0].set_title("F1 (macro)")
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].legend()
    # Hide unused subplot
    axes[2, 1].axis("off")

    fig.tight_layout()
    plot_path = save_dir / f"{model_key}_metrics.png"
    plt.savefig(plot_path)
    plt.close(fig)
    print(f"Saved training curves to {plot_path}")


def plot_per_class_metrics(history, num_epochs, labels, save_dir, model_key):
    """Plot per-class metrics over epochs using validation results."""
    epochs_range = range(1, num_epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metric_keys = [
        ("acc", "Per-Class Accuracy"),
        ("precision", "Per-Class Precision"),
        ("recall", "Per-Class Recall"),
        ("f1", "Per-Class F1"),
    ]

    for ax, (key, title) in zip(axes.flat, metric_keys):
        per_class_history = history["val_per_class"][key]
        for cls_idx, label in enumerate(labels):
            values = [epoch_vals[cls_idx] for epoch_vals in per_class_history]
            ax.plot(epochs_range, values, label=str(label))
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    fig.tight_layout()
    plot_path = save_dir / f"{model_key}_per_class_metrics.png"
    plt.savefig(plot_path)
    plt.close(fig)
    print(f"Saved per-class validation curves to {plot_path}")


def main():
    print(">>> Entering main()")

    # load configuration file as a dictionary
    args = parse_args()
    print(">>> Parsed args:", args)

    config = load_config(args.config)
    print(">>> Loaded config OK")

    validate_config(config)
    print(">>> validate_config OK")

    config = merge_config_and_args(config, args)
    print(">>> merge_config_and_args OK")

    print("Loaded config:", config.get("_config_path"))
    print("Final Config:")
    print(config)

    # ... rest of your original main() code ...

    

    # Extracting values from config:

    # get parameters related to training
    batch_size = config["training"]["batch_size"]
    num_epochs = config["training"]["num_epochs"]
    lr = config["training"]["learning_rate"]
    weight_decay = config["training"].get("weight_decay", 0.0)
    seed = config["training"].get("seed", 42)
    class_weighting = config["training"].get("class_weighting", "inverse_frequency")
    if class_weighting not in ("inverse_frequency", "none"):
        raise ValueError(f"training.class_weighting must be 'inverse_frequency' or 'none', got {class_weighting}")
    loss_type = config["training"].get("loss_type", "cross_entropy")
    if loss_type not in ("cross_entropy", "focal"):
        raise ValueError(f"training.loss_type must be 'cross_entropy' or 'focal', got {loss_type}")
    focal_gamma = float(config["training"].get("focal_gamma", 2.0))
    training_mode = args.training

    # model selection (name corresponds to a class under models/)
    model_section = config["model"]
    model_key = model_section.get("name")
    max_length = model_section.get("max_length", 128)

    target_by_model = {"text_only": "text", "image_only": "image", "multimodal": "combined", "multimodal_2": "combined"}
    if model_key not in target_by_model:
        raise ValueError(f"model.name must be one of {list(target_by_model)}, got {model_key}")
    target = target_by_model[model_key]
    target_col_map = {"text": "text_label", "image": "image_label", "combined": "combined_label"}
    target_col = target_col_map[target]
    train_df = pd.read_csv(TRAIN_CSV)
    labels = sorted(train_df[target_col].dropna().unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    num_labels = len(label2id)
    class_weights = None
    if class_weighting == "inverse_frequency":
        class_weights = compute_frequency_class_weights(train_df[target_col], label2id)

    # try to get text_model_id and vision_model_id, otherwise use the default ones 
    text_model_id = config["model"].get("text_model_id", "vinai/bertweet-base")
    vision_model_id = config["model"].get("vision_model_id", "google/vit-base-patch16-224")

    # set random seed
    set_seed(seed)



    # build model first

    

    if model_key == "text_only":
        model = TextClassifier(num_labels=num_labels, model_name=text_model_id)
        tokenizer = model.tokenizer
        image_processor = None
    elif model_key == "image_only":
        model = ImageClassifier(num_labels=num_labels, label2id=label2id, id2label=id2label, model_name=vision_model_id)
        tokenizer = None
        image_processor = model.processor
    elif model_key == "multi_2":
        model = MultimodalClassifier_2(num_labels=num_labels, text_model_name=text_model_id, vision_model_name=vision_model_id)
        tokenizer = model.tokenizer
        image_processor = model.image_processor
    else:
        model = MultimodalClassifier(num_labels=num_labels, text_model_name=text_model_id, vision_model_name=vision_model_id)
        tokenizer = model.tokenizer
        image_processor = model.image_processor

    # # Build preprocessors based on modality
    # tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ID, use_fast=False) if target in ("text", "combined") else None
    # image_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_ID) if target in ("image", "combined") else None

    # Build datasets (hardcoded split paths)
    train_ds = MVSA_MV(
        csv_path=TRAIN_CSV,
        target=target,
        max_len=max_length,
        tokenizer=tokenizer,
        image_processor=image_processor,
    )
    
    val_ds = MVSA_MV(
        csv_path=VAL_CSV,
        target=target,
        max_len=max_length,
        tokenizer=tokenizer,
        image_processor=image_processor,
        label2id=label2id,
    )
    test_ds = MVSA_MV(
        csv_path=TEST_CSV,
        target=target,
        max_len=max_length,
        tokenizer=tokenizer,
        image_processor=image_processor,
        label2id=label2id,
    )

    

    # # Instantiate model
    # if model_key == "text_only":
    #     model = TextClassifier(num_labels=num_labels)
    #     tokenizer = model.tokenizer
    # elif model_key == "image_only":
    #     model = ImageClassifier(num_labels=num_labels, label2id=label2id, id2label=id2label)
    #     image_processor = model.processor
    # else:
    #     model = MultimodalClassifier(num_labels=num_labels)
    #     tokenizer = model.tokenizer
    #     image_processor = model.image_processor

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else: 
        device = torch.device("cpu") 
    model.to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = (PROJECT_ROOT / ckpt_path).resolve()
        state = torch.load(ckpt_path, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint from {ckpt_path}")
        if missing:
            print(f"Missing keys: {missing}")
        if unexpected:
            print(f"Unexpected keys: {unexpected}")

    def to_device(batch):
        return {k: v.to(device) for k, v in batch.items()}

    def run_epoch(loader, train: bool, return_per_class: bool = False):
        model.train(mode=train)
        total_loss = total_correct = total_samples = 0
        conf_mat = torch.zeros((num_labels, num_labels), device=device, dtype=torch.long)
        iterator = tqdm(loader, desc="train" if train else "eval", leave=False)

        if train:
            optimizer.zero_grad(set_to_none=True)

        for batch in iterator:
            if batch is None:
                continue
            batch = to_device(batch)
            model_inputs = {k: v for k, v in batch.items() if k != "labels"}
            with torch.set_grad_enabled(train):
                outputs = model(**model_inputs)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
                if loss_type == "cross_entropy":
                    loss = torch.nn.functional.cross_entropy(
                        logits,
                        batch["labels"],
                        weight=class_weights,
                    )
                else:
                    loss = focal_loss(
                        logits,
                        batch["labels"],
                        weight=class_weights,
                        gamma=focal_gamma,
                    )
                if train:
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            preds = logits.argmax(dim=-1)
            total_correct += (preds == batch["labels"]).sum().item()
            total_samples += preds.size(0)
            total_loss += loss.item() * preds.size(0)
            cm_update = torch.bincount(
                batch["labels"] * num_labels + preds,
                minlength=num_labels * num_labels,
            ).reshape(num_labels, num_labels)
            conf_mat += cm_update

            avg_loss = total_loss / max(total_samples, 1)
            acc = total_correct / max(total_samples, 1)
            iterator.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")

        tp = conf_mat.diag()
        pred_pos = conf_mat.sum(dim=0)
        true_pos = conf_mat.sum(dim=1)
        precision_per_class = tp / pred_pos.clamp(min=1)
        recall_per_class = tp / true_pos.clamp(min=1)
        per_class_acc = torch.where(true_pos > 0, tp / true_pos, torch.zeros_like(tp, dtype=torch.float))
        precision = precision_per_class.mean().item()
        recall = recall_per_class.mean().item()
        f1_per_class = (2 * precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + 1e-12)
        # Only average F1 over classes that have at least one true example to avoid inflating scores.
        support_mask = true_pos > 0
        if support_mask.any():
            f1 = f1_per_class[support_mask].mean().item()
        else:
            f1 = 0.0

        base_return = (
            total_loss / max(total_samples, 1),
            total_correct / max(total_samples, 1),
            precision,
            recall,
            f1,
        )

        if not return_per_class:
            return base_return

        per_class = {
            "acc": per_class_acc.detach().cpu().tolist(),
            "precision": precision_per_class.detach().cpu().tolist(),
            "recall": recall_per_class.detach().cpu().tolist(),
            "f1": f1_per_class.detach().cpu().tolist(),
        }
        return (*base_return, per_class)

    # DataLoaders
    def safe_collate(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return default_collate(batch)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=safe_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=safe_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=safe_collate)

    # Optimizer on trainable params only
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    save_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / f"{model_key}_best.pt"
    best_val_acc = -1.0

    if training_mode:
        print(f"Training {model_key} on {target} labels...")
        history = {
            "train_loss": [],
            "train_acc": [],
            "train_precision": [],
            "train_recall": [],
            "train_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": [],
            "val_per_class": {"acc": [], "precision": [], "recall": [], "f1": []},
        }
        for epoch in range(num_epochs):
            train_loss, train_acc, train_prec, train_rec, train_f1 = run_epoch(train_loader, train=True)
            val_results = run_epoch(val_loader, train=False, return_per_class=True)
            val_loss, val_acc, val_prec, val_rec, val_f1, val_per_class = val_results
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"train_prec={train_prec:.4f} train_rec={train_rec:.4f} train_f1={train_f1:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"val_prec={val_prec:.4f} val_rec={val_rec:.4f} val_f1={val_f1:.4f}"
            )
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["train_precision"].append(train_prec)
            history["train_recall"].append(train_rec)
            history["train_f1"].append(train_f1)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_precision"].append(val_prec)
            history["val_recall"].append(val_rec)
            history["val_f1"].append(val_f1)
            history["val_per_class"]["acc"].append(val_per_class["acc"])
            history["val_per_class"]["precision"].append(val_per_class["precision"])
            history["val_per_class"]["recall"].append(val_per_class["recall"])
            history["val_per_class"]["f1"].append(val_per_class["f1"])
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)
                print(f"  Saved new best model to {best_path} (val_acc={val_acc:.4f})")
        plot_history(history, num_epochs, save_dir, model_key)
        plot_per_class_metrics(history, num_epochs, [id2label[i] for i in range(num_labels)], save_dir, model_key)
    else:
        print(f"Evaluating {model_key} on test split...")

    # Load best checkpoint for final test eval if training was run and an improvement was saved
    if training_mode and best_path.exists():
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"Loaded best checkpoint from {best_path} for test evaluation.")

    test_loss, test_acc, test_prec, test_rec, test_f1 = run_epoch(test_loader, train=False)
    print(
        f"Test loss={test_loss:.4f} test_acc={test_acc:.4f} "
        f"test_prec={test_prec:.4f} test_rec={test_rec:.4f} test_f1={test_f1:.4f}"
    )


if __name__ == "__main__":
    main()
