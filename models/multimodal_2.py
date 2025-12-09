import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, ViTModel


class MultimodalClassifier_2(nn.Module):
    """
    Multimodal classifier with CMCN-style multi-branch supervision:
      - text-only head
      - image-only head
      - fused (text+image) head

    Encoders are frozen; only the heads are trained.
    """

    def __init__(
        self,
        num_labels,
        text_model_name: str = "vinai/bertweet-base",
        vision_model_name: str = "google/vit-base-patch16-224",
        lambda_text: float = 0.5,
        lambda_image: float = 0.5,
        lambda_fusion: float = 1.0,
    ):
        super().__init__()

        self.num_labels = num_labels
        self.lambda_text = lambda_text
        self.lambda_image = lambda_image
        self.lambda_fusion = lambda_fusion

        # Preprocessors (used by main.py / dataset)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_fast=False)
        self.image_processor = AutoImageProcessor.from_pretrained(vision_model_name)

        # Encoders
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.vision_encoder = ViTModel.from_pretrained(vision_model_name)

        text_hidden = self.text_encoder.config.hidden_size
        vision_hidden = self.vision_encoder.config.hidden_size
        fused_hidden = text_hidden + vision_hidden

        # Branch heads
        self.text_head = nn.Linear(text_hidden, num_labels)
        self.image_head = nn.Linear(vision_hidden, num_labels)

        # Fusion head (a tiny MLP, can be just Linear if you prefer)
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_hidden, fused_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fused_hidden, num_labels),
        )

        # Freeze encoders, train only heads
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        # Heads are trainable by default

        self.loss_fct = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        pixel_values=None,
        labels=None,
    ):
        # ----- text branch -----
        if input_ids is None:
            raise ValueError("MultimodalClassifier expects text inputs (input_ids).")
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # CLS token representation
        text_cls = text_outputs.last_hidden_state[:, 0]        # [B, H_t]
        logits_text = self.text_head(text_cls)                 # [B, C]

        # ----- image branch -----
        if pixel_values is None:
            raise ValueError("MultimodalClassifier expects image inputs (pixel_values).")
        vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        # ViTModel has .pooler_output by default
        vision_cls = vision_outputs.pooler_output              # [B, H_v]
        logits_image = self.image_head(vision_cls)             # [B, C]

        # ----- fusion branch -----
        fused = torch.cat([text_cls, vision_cls], dim=-1)      # [B, H_t + H_v]
        logits_fusion = self.fusion_head(fused)                # [B, C]

        # ----- loss: weighted sum of all branches -----
        loss = None
        if labels is not None:
            loss_terms = []

            if self.lambda_text > 0:
                loss_t = self.loss_fct(logits_text, labels)
                loss_terms.append(self.lambda_text * loss_t)

            if self.lambda_image > 0:
                loss_i = self.loss_fct(logits_image, labels)
                loss_terms.append(self.lambda_image * loss_i)

            if self.lambda_fusion > 0:
                loss_f = self.loss_fct(logits_fusion, labels)
                loss_terms.append(self.lambda_fusion * loss_f)

            if loss_terms:
                loss = sum(loss_terms)

        # main "logits" = fused logits (used by main.py for metrics)
        return {
            "loss": loss,
            "logits": logits_fusion,
            "logits_text": logits_text,
            "logits_image": logits_image,
        }

