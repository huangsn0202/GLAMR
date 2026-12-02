# -*- coding: utf-8 -*-
"""全局初始化、三种信息操作、共享状态更新与共享分类器。"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GlobalInitializer(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, text_global: Tensor, image_global: Tensor) -> Tensor:
        return self.network(torch.cat((text_global, image_global), dim=-1))


class StateGuidedReader(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, state: Tensor, sequence: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        key_padding_mask = None if valid_mask is None else ~valid_mask.bool()
        output, _ = self.attention(
            query=state.unsqueeze(1),
            key=sequence,
            value=sequence,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.norm(output.squeeze(1))


class TextReader(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.reader = StateGuidedReader(feature_dim, num_heads, dropout)

    def forward(self, state: Tensor, text_local: Tensor, text_mask: Tensor) -> Tensor:
        return self.reader(state, text_local, text_mask)


class ImageReader(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.reader = StateGuidedReader(feature_dim, num_heads, dropout)

    def forward(self, state: Tensor, image_local: Tensor) -> Tensor:
        return self.reader(state, image_local)


class CrossModalInteractor(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.text_from_image = nn.MultiheadAttention(
            feature_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.image_from_text = nn.MultiheadAttention(
            feature_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.text_norm = nn.LayerNorm(feature_dim)
        self.image_norm = nn.LayerNorm(feature_dim)
        self.text_reader = StateGuidedReader(feature_dim, num_heads, dropout)
        self.image_reader = StateGuidedReader(feature_dim, num_heads, dropout)
        self.output = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def enhance(
        self, text_local: Tensor, text_mask: Tensor, image_local: Tensor
    ) -> tuple[Tensor, Tensor]:
        text_delta, _ = self.text_from_image(
            query=text_local,
            key=image_local,
            value=image_local,
            need_weights=False,
        )
        image_delta, _ = self.image_from_text(
            query=image_local,
            key=text_local,
            value=text_local,
            key_padding_mask=~text_mask.bool(),
            need_weights=False,
        )
        return self.text_norm(text_local + text_delta), self.image_norm(image_local + image_delta)

    def read(
        self,
        state: Tensor,
        enhanced_text: Tensor,
        text_mask: Tensor,
        enhanced_image: Tensor,
    ) -> Tensor:
        text_vector = self.text_reader(state, enhanced_text, text_mask)
        image_vector = self.image_reader(state, enhanced_image)
        return self.output(torch.cat((text_vector, image_vector), dim=-1))

    def forward(
        self, state: Tensor, text_local: Tensor, text_mask: Tensor, image_local: Tensor
    ) -> Tensor:
        enhanced_text, enhanced_image = self.enhance(text_local, text_mask, image_local)
        return self.read(state, enhanced_text, text_mask, enhanced_image)


class StateUpdater(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(feature_dim * 2, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, state: Tensor, content: Tensor) -> Tensor:
        gate = torch.sigmoid(self.gate(torch.cat((state, content), dim=-1)))
        return self.norm(state + gate * content)


class SharedClassifier(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, num_classes)

    def forward(self, state: Tensor) -> Tensor:
        return self.linear(state)

