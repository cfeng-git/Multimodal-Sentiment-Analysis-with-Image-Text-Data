import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, ViTModel


class SoftAttention(nn.Module):
    """Generic soft-attention pooling block."""

    def __init__(self, hidden_size: int, attn_hidden_size: int | None = None):
        super().__init__()
        attn_hidden_size = attn_hidden_size or hidden_size
        self.proj = nn.Linear(hidden_size, attn_hidden_size)
        self.score = nn.Linear(attn_hidden_size, 1, bias=False)

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None):
        # features: [B, T, H]; mask: [B, T] with 1 for real tokens
        attn_hidden = torch.relu(self.proj(features))
        scores = self.score(attn_hidden).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return context, weights


class FusionHead(nn.Module):
    """Small MLP used to fuse text/image representations."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CMCN(nn.Module):
    """Compositional Multimodal Co-attention Network with modular components."""

    def __init__(
        self,
        num_labels: int,
        text_model_name: str = "vinai/bertweet-base",
        vision_model_name: str = "google/vit-base-patch16-224",
        attn_hidden_size: int | None = None,
        fusion_hidden_size: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, use_fast=False)
        self.image_processor = AutoImageProcessor.from_pretrained(vision_model_name)

        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.vision_encoder = ViTModel.from_pretrained(vision_model_name)

        text_hidden = self.text_encoder.config.hidden_size
        vision_hidden = self.vision_encoder.config.hidden_size

        self.text_attention = SoftAttention(text_hidden, attn_hidden_size)
        self.image_attention = SoftAttention(vision_hidden, attn_hidden_size)

        fusion_input = text_hidden + vision_hidden
        fusion_hidden_size = fusion_hidden_size or fusion_input
        self.fusion_head = FusionHead(fusion_input, fusion_hidden_size, dropout=dropout)
        self.classifier = nn.Linear(fusion_hidden_size, num_labels)

        for module in (self.text_encoder, self.vision_encoder):
            for param in module.parameters():
                param.requires_grad = False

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
            raise ValueError("CMCN expects both text inputs and image inputs.")

        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        text_features = text_outputs.last_hidden_state
        text_repr, text_weights = self.text_attention(text_features, attention_mask)

        vision_outputs = self.vision_encoder(pixel_values=pixel_values)
        vision_features = vision_outputs.last_hidden_state
        vision_repr, vision_weights = self.image_attention(vision_features)

        fused = torch.cat([text_repr, vision_repr], dim=-1)
        fused_hidden = self.fusion_head(fused)
        logits = self.classifier(fused_hidden)

        loss = None
        if labels is not None:
            loss = self.loss_fct(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            "text_repr": text_repr,
            "image_repr": vision_repr,
            "text_attention": text_weights,
            "image_attention": vision_weights,
        }
