import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoImageProcessor, ViTModel


class TextBackbone(nn.Module):
    """Text encoder + projection."""

    def __init__(
        self,
        model_name: str,
        middle_hidden_size: int,
        dropout: float,
        freeze_encoder: bool,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.sequence_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, middle_hidden_size),
            nn.ReLU(inplace=True),
        )
        self.pool_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, middle_hidden_size),
            nn.ReLU(inplace=True),
        )
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        seq = self.sequence_proj(outputs.last_hidden_state)
        if outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = self.pool_proj(pooled)
        return seq, pooled


class ImageBackbone(nn.Module):
    """ViT-based image encoder with sequence + pooled outputs."""

    def __init__(
        self,
        model_name: str,
        middle_hidden_size: int,
        dropout: float,
        freeze_encoder: bool,
    ):
        super().__init__()
        self.encoder = ViTModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.sequence_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, middle_hidden_size),
            nn.ReLU(inplace=True),
        )
        self.pool_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, middle_hidden_size),
            nn.ReLU(inplace=True),
        )
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, pixel_values):
        outputs = self.encoder(pixel_values=pixel_values)
        seq = self.sequence_proj(outputs.last_hidden_state)
        if outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = self.pool_proj(pooled)
        return seq, pooled


class CMAC(nn.Module):
    """Cross-Modal Attentive Classifier."""

    def __init__(
        self,
        num_labels: int,
        text_model_name: str = "vinai/bertweet-base",
        vision_model_name: str = "google/vit-base-patch16-224",
        middle_hidden_size: int = 512,
        text_dropout: float = 0.1,
        image_dropout: float = 0.1,
        attention_heads: int = 4,
        attention_dropout: float = 0.1,
        fuse_dropout: float = 0.1,
        out_hidden_size: int = 512,
        freeze_text: bool = True,
        freeze_image: bool = True,
    ):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_fast=False)
        self.image_processor = AutoImageProcessor.from_pretrained(vision_model_name)

        self.text_backbone = TextBackbone(
            text_model_name,
            middle_hidden_size,
            text_dropout,
            freeze_text,
        )
        self.image_backbone = ImageBackbone(
            vision_model_name,
            middle_hidden_size,
            image_dropout,
            freeze_image,
        )

        self.text_to_image_attn = nn.MultiheadAttention(
            embed_dim=middle_hidden_size,
            num_heads=attention_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.image_to_text_attn = nn.MultiheadAttention(
            embed_dim=middle_hidden_size,
            num_heads=attention_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        def make_classifier():
            return nn.Sequential(
                nn.Dropout(fuse_dropout),
                nn.Linear(middle_hidden_size * 2, out_hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(fuse_dropout),
                nn.Linear(out_hidden_size, num_labels),
            )

        self.text_classifier = make_classifier()
        self.image_classifier = make_classifier()
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        pixel_values=None,
        labels=None,
    ):
        if input_ids is None or pixel_values is None:
            raise ValueError("CMAC requires both text and image inputs.")

        text_seq, text_feat = self.text_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        image_seq, image_feat = self.image_backbone(pixel_values)

        text_from_image, _ = self.image_to_text_attn(
            query=text_seq,
            key=image_seq,
            value=image_seq,
        )
        image_from_text, _ = self.text_to_image_attn(
            query=image_seq,
            key=text_seq,
            value=text_seq,
        )

        text_context = text_from_image.mean(dim=1)
        image_context = image_from_text.mean(dim=1)

        text_logits = self.text_classifier(torch.cat([text_feat, text_context], dim=-1))
        image_logits = self.image_classifier(torch.cat([image_feat, image_context], dim=-1))
        logits = (text_logits + image_logits) / 2

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            "text_logits": text_logits,
            "image_logits": image_logits,
        }
