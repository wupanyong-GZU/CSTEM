"""Patch encoding, temporal mixing and time-domain prediction."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class PatchPositionEncoding(nn.Module):
    """Sinusoidal position encoding for patch tokens."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        rate = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * rate)
        encoding[:, 1::2] = torch.cos(position * rate[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.encoding[:, : x.shape[1]].to(device=x.device, dtype=x.dtype)


class PatchTokenEmbedding(nn.Module):
    """Overlapping patches with value projection, position encoding and bias."""

    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super().__init__()
        if min(d_model, patch_len, stride) < 1 or padding < 0:
            raise ValueError("invalid patch dimensions")
        self.patch_len, self.stride, self.padding = patch_len, stride, padding
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PatchPositionEncoding(d_model)
        self.learnable_bias = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time_marks=None):
        del time_marks
        patches = F.pad(x, (0, self.padding), mode="replicate")
        patches = patches.unfold(-1, self.patch_len, self.stride)
        batch, nodes, patch_count, _ = patches.shape
        patch_tokens = self.value_embedding(patches).reshape(batch * nodes, patch_count, -1)
        patch_tokens = patch_tokens + self.position_embedding(patch_tokens)
        patch_tokens = patch_tokens.reshape(batch, nodes, patch_count, -1)
        return self.dropout(patch_tokens + self.learnable_bias)


class SpatiotemporalPatchEmbedding(PatchTokenEmbedding):
    """Append node, time-of-day, and day-of-week features to each patch."""

    def __init__(
        self,
        d_model,
        patch_len,
        stride,
        padding,
        dropout,
        num_nodes,
        context_dim=16,
        slots_per_day=None,
        days_per_week=7,
        time_format="auto",
        time_interval_minutes=None,
    ):
        super().__init__(d_model, patch_len, stride, padding, dropout)
        if time_format not in {"normalized", "normalized_centered", "index", "auto"}:
            raise ValueError("time_format must be normalized, normalized_centered, index, or auto")
        self.num_nodes = int(num_nodes)
        self.context_dim = int(context_dim)
        if time_interval_minutes is not None:
            time_interval_minutes = int(time_interval_minutes)
            if time_interval_minutes <= 0 or 1440 % time_interval_minutes:
                raise ValueError("time_interval_minutes must be a positive divisor of 1440")
            derived_slots = 1440 // time_interval_minutes
            if slots_per_day is not None and int(slots_per_day) != derived_slots:
                raise ValueError(
                    "slots_per_day conflicts with time_interval_minutes: "
                    f"expected {derived_slots}, got {slots_per_day}"
                )
            slots_per_day = derived_slots
        if slots_per_day is None:
            # Preserve the historical PEMS default when no dataset metadata is
            # available. Dataset-specific callers should pass the interval.
            slots_per_day = 288
        if int(slots_per_day) < 1:
            raise ValueError("slots_per_day must be positive")
        self.slots_per_day = int(slots_per_day)
        self.days_per_week = int(days_per_week)
        self.time_format = time_format
        self.time_interval_minutes = time_interval_minutes
        self.hidden_dim = d_model + 3 * self.context_dim
        self.tod_embedding = nn.Embedding(self.slots_per_day, self.context_dim)
        self.dow_embedding = nn.Embedding(self.days_per_week, self.context_dim)
        nn.init.xavier_uniform_(self.tod_embedding.weight)
        nn.init.xavier_uniform_(self.dow_embedding.weight)

    def forward(self, x, time_marks, node_embeddings):
        """Embed signal patches and append node/time context.

        ``x`` is ``[B, N, L]``; ``time_marks`` is either shared ``[B, L, 2]``
        or node-specific ``[B, L, N, 2]``.
        """
        patch = super().forward(x, time_marks)
        batch, nodes, patch_count, _ = patch.shape
        if node_embeddings.shape != (nodes, self.context_dim):
            raise ValueError("node_embeddings must be [N, context_dim]")
        if time_marks is None or time_marks.ndim not in (3, 4) or time_marks.shape[-1] < 2:
            raise ValueError("time marks must be [B,L,2] or [B,L,N,2]")
        if time_marks.shape[:2] != (batch, x.shape[-1]):
            raise ValueError("time marks must align with history")
        if time_marks.ndim == 4 and time_marks.shape[2] != nodes:
            raise ValueError("per-node marks must match the node axis")

        end = (
            torch.arange(patch_count, device=patch.device) * self.stride + self.patch_len - 1
        ).clamp_max(x.shape[-1] - 1)
        marks = time_marks.to(device=patch.device, dtype=torch.float32)[:, end, ..., :2]
        # Auto mode also accepts integer slot indices.
        use_index = self.time_format == "index"
        if self.time_format == "auto":
            finite = torch.isfinite(marks).all()
            integer_like = torch.allclose(marks, marks.round())
            use_index = bool(finite and integer_like)
        centered = self.time_format == "normalized_centered"
        if self.time_format == "auto" and not use_index:
            # Centered time features use the range
            # [-0.5, 0.5], whereas converted NPZ files use [0, 1] fractions.
            centered = bool((marks < 0).any())
        if not use_index and centered:
            # Centered hourly features use hour/23 and weekday/6 before
            # centering, so map back to the corresponding discrete indices.
            tod_value = (marks[..., 0] + 0.5) * (self.slots_per_day - 1)
            dow_value = (marks[..., 1] + 0.5) * (self.days_per_week - 1)
        elif not use_index:
            tod_value = marks[..., 0] * self.slots_per_day
            dow_value = marks[..., 1] * self.days_per_week
        else:
            tod_value, dow_value = marks[..., 0], marks[..., 1]
        tod = tod_value.round().long().clamp(0, self.slots_per_day - 1)
        dow = dow_value.round().long().clamp(0, self.days_per_week - 1)

        node_context = node_embeddings.view(1, nodes, 1, self.context_dim).expand(
            batch, -1, patch_count, -1
        )
        tod_feature, dow_feature = self.tod_embedding(tod), self.dow_embedding(dow)
        if time_marks.ndim == 3:
            tod_feature = tod_feature.unsqueeze(1).expand(-1, nodes, -1, -1)
            dow_feature = dow_feature.unsqueeze(1).expand(-1, nodes, -1, -1)
        else:
            tod_feature, dow_feature = (
                tod_feature.permute(0, 2, 1, 3),
                dow_feature.permute(0, 2, 1, 3),
            )
        return torch.cat((patch, node_context, tod_feature, dow_feature), dim=-1)


class PatchSequenceMixer(nn.Module):
    """Residual depthwise convolution over the patch axis."""

    def __init__(self, d_model, expansion=2, kernel_size=3, dropout=0.1):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")
        channel_width = int(d_model * expansion)
        self.norm = nn.LayerNorm(d_model)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.channel_mixer = nn.Sequential(
            nn.Conv1d(d_model, channel_width, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channel_width, d_model, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, patch_features):
        batch, nodes, patches, dim = patch_features.shape
        mixed = self.norm(patch_features).reshape(batch * nodes, patches, dim).transpose(1, 2)
        mixed = self.channel_mixer(self.depthwise(mixed))
        mixed = mixed.transpose(1, 2).reshape(batch, nodes, patches, dim)
        return patch_features + self.dropout(mixed)


class PatchForecastProjection(nn.Module):
    """Flatten all patch tokens and map them to the forecast horizon."""

    def __init__(self, num_patches, d_model, pred_len, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(num_patches * d_model, pred_len),
            nn.Dropout(dropout),
        )

    def forward(self, patch_features):
        """Project ``[B, N, P, D]`` patch features to ``[B, pred_len, N]``."""
        return self.projection(patch_features).transpose(1, 2).contiguous()
