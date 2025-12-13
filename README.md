# Multimodal Sentiment Analysis with Image-Text Data

Training and evaluation are driven by `main.py` and the MVSA splits under `data/MVSA/splits/`. Dataset preparation from raw MVSA assets (text, image, `labelResultAll.txt`) is handled by `prepare_mvsa.py`.

## Quick start

- Prepare the dataset (only needed once, starting from the raw MVSA release with `data/` and `labelResultAll.txt`):

  ```bash
  python prepare_mvsa.py \
    --data_root data/MVSA \
    --out_dir data/MVSA/splits \
    --blip_model Salesforce/blip-image-captioning-base
  ```

  The script resolves annotator disagreements, drops conflicting samples, filters missing/corrupt files, generates BLIP captions, and writes unified CSVs with columns `id,text_path,image_path,label,image_description`.

- Train/evaluate (examples):

  ```bash
  # Text model (default config)
  python main.py --config configs/train_text.yaml --training true

  # Multimodal CMAC model
  python main.py --config configs/train_cmac.yaml --training true

  # Test only with a saved checkpoint
  python main.py --config configs/train_text.yaml --training false \
    --checkpoint outputs/checkpoints/text_only_best.pt
  ```

- Data paths are fixed to `data/MVSA/splits/train.csv`, `valid.csv`, `test.csv`, and each CSV must expose a single `label` column.
- Models live under `models/` and are subclasses of `nn.Module`, with frozen backbones and trainable heads.
- Best validation checkpoints and metric plots are saved to `outputs/checkpoints/`.

## Config

Each config file under `configs/` follows the same schema:

- `training`
  - `batch_size`, `num_epochs`, `learning_rate`, `weight_decay`, `seed`
  - `early_stopping_patience`: optional int; if set, training stops after this many epochs without validation accuracy improvement.
- `model`
  - `name`: one of `text_only`, `image_only`, `multimodal`, `multimodal_2`, `cmac`
  - `text_model_id` / `vision_model_id` for Hugging Face backbones (defaults: `vinai/bertweet-base`, `google/vit-base-patch16-224`)
  - `max_length`: tokenizer truncation length for text inputs
  - Additional model-specific hyperparameters (e.g., `middle_hidden_size`, dropout rates for CMAC)



## Training vs testing

- `--training true`: runs train/val loops, tracks best validation accuracy, saves the best model to `outputs/checkpoints/<model>_best.pt`, and saves metric plots to `outputs/checkpoints/`:
  - `*_loss.png`, `*_acc.png`, `*_precision.png`, `*_recall.png`, `*_f1.png`
  - Per-class validation plots `*_{acc|precision|recall|f1}_per_class.png`
  Test evaluation then loads the best checkpoint automatically.
- `--training false`: skips training/validation and only evaluates on the test split. Provide `--checkpoint` to load a saved `state_dict`.

## Models

- `text_only`: BERTweet text classifier (`vinai/bertweet-base`), frozen encoder, trainable head.
- `image_only`: ViT image classifier (`google/vit-base-patch16-224`), frozen encoder, trainable head.
- `multimodal`: concatenates frozen text and vision encoders; trains a fusion head.
- `multimodal_2`: multimodal classifier with auxiliary text/image heads (CMCN-style supervision).
- `cmac`:  Cross-Modality Attention Combine with Bert and ViT backbones, dual attention blocks, dual heads.

## Dataset

- [MVSA Multiview Dataset](./docs/MVSA_MV_dataset.md)
- `prepare_mvsa.py` should be run once to generate cleaned splits with unified labels and BLIP image descriptions. By default it expects the raw MVSA directory to contain `data/` (with images & texts) and `labelResultAll.txt`.
