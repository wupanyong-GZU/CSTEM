"""CSTEM dual-branch model and configuration."""

from dataclasses import dataclass, fields

import torch
from torch import nn

from .experts import AuxiliaryLossBridge, SpatiotemporalExpertBlock
from .patches import PatchForecastProjection, PatchSequenceMixer, SpatiotemporalPatchEmbedding
from .spectral import SpectralForecastBranch


@dataclass(frozen=True)
class CSTEMConfig:
    """Model dimensions and routing settings. enc_in is the number of nodes."""

    enc_in: int
    seq_len: int = 96
    pred_len: int = 96
    d_model: int = 64
    patch_len: int = 16
    stride: int = 8
    padding: int = 8
    dropout: float = 0.1
    node_emb_dim: int = 16
    slots_per_day: int | None = None
    days_per_week: int = 7
    time_interval_minutes: int | None = None
    time_feature_format: str = "normalized"
    moe_layers: int = 2
    num_experts: int = 4
    num_experts_per_tok: int = 2
    moe_hidden_ratio: float = 2.0
    moe_balance_coef: float = 0.01
    moe_z_coef: float = 0.0001
    router_temperature: float = 1.0
    graph_k: int = 8
    graph_temperature: float = 0.2
    use_graph: bool = True
    temporal_mixer_layers: int = 2
    keep_freq: int = 8
    freq_rank: int = 4
    freq_scale: float = 0.05

    @classmethod
    def from_namespace(cls, args):
        """Read model options from an archived experiment namespace."""
        values = {f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)}
        values.setdefault("enc_in", getattr(args, "num_nodes", 1))
        values.setdefault("time_feature_format", getattr(args, "stid_time_format", "auto"))
        values.setdefault("moe_layers", 1)
        values.setdefault("temporal_mixer_layers", 1)
        values.setdefault("pred_len", 12)
        return cls(**values)


class CSTEMBackbone(nn.Module):
    """Complete CSTEM backbone."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = int(config.seq_len)
        self.pred_len = int(config.pred_len)
        self.num_nodes = int(config.enc_in)
        self.d_model = int(config.d_model)
        self.node_emb_dim = int(config.node_emb_dim)
        self.num_moe_layers = int(config.moe_layers)
        self.patch_len, self.stride, self.padding = (
            int(config.patch_len),
            int(config.stride),
            int(config.padding),
        )
        if (
            min(
                self.seq_len,
                self.pred_len,
                self.num_nodes,
                self.d_model,
                self.node_emb_dim,
                self.num_moe_layers,
            )
            < 1
        ):
            raise ValueError("model dimensions must be positive")
        if (
            self.patch_len < 1
            or self.stride < 1
            or self.padding < 0
            or self.seq_len + self.padding < self.patch_len
        ):
            raise ValueError("invalid patch geometry")
        self.num_patches = 1 + (self.seq_len + self.padding - self.patch_len) // self.stride

        self.node_embeddings = nn.Parameter(torch.empty(self.num_nodes, self.node_emb_dim))
        nn.init.xavier_uniform_(self.node_embeddings)
        self.patch_embedding = SpatiotemporalPatchEmbedding(
            self.d_model,
            self.patch_len,
            self.stride,
            self.padding,
            float(config.dropout),
            self.num_nodes,
            self.node_emb_dim,
            config.slots_per_day,
            int(config.days_per_week),
            config.time_feature_format,
            config.time_interval_minutes,
        )
        self.hidden_dim = self.patch_embedding.hidden_dim
        self.moe_layers = nn.ModuleList(
            [
                SpatiotemporalExpertBlock(
                    self.d_model,
                    self.node_emb_dim,
                    int(config.num_experts),
                    int(config.num_experts_per_tok),
                    float(config.moe_hidden_ratio),
                    float(config.dropout),
                    int(config.graph_k),
                    bool(config.use_graph),
                    float(config.graph_temperature),
                    float(config.router_temperature),
                    float(config.moe_balance_coef),
                    float(config.moe_z_coef),
                )
                for _ in range(self.num_moe_layers)
            ]
        )
        self.register_buffer("adjacency", torch.empty(0))
        self.use_graph = bool(config.use_graph)
        mixer_count = int(config.temporal_mixer_layers)
        if mixer_count < 0:
            raise ValueError("temporal_mixer_layers must be nonnegative")
        self.temporal_mixers = nn.ModuleList(
            [
                PatchSequenceMixer(self.hidden_dim, 2, 3, float(config.dropout))
                for _ in range(mixer_count)
            ]
        )
        self.forecast_head = PatchForecastProjection(
            self.num_patches, self.hidden_dim, self.pred_len, float(config.dropout)
        )
        self.frequency_branch = SpectralForecastBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            keep_freq=int(config.keep_freq),
            rank=int(config.freq_rank),
        )

        self.output_gate = nn.Parameter(torch.tensor(0.0))

        self.freq_scale = float(config.freq_scale)

        self.last_moe_aux = {}

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "adjacency"
        if key in state_dict and self.adjacency.shape != state_dict[key].shape:
            self.adjacency = self.adjacency.new_empty(state_dict[key].shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def set_adjacency(self, adjacency):
        adjacency = torch.as_tensor(
            adjacency, dtype=self.node_embeddings.dtype, device=self.node_embeddings.device
        )
        expected = (self.num_nodes, self.num_nodes)
        if (
            tuple(adjacency.shape) != expected
            or not torch.isfinite(adjacency).all()
            or (adjacency < 0).any()
        ):
            raise ValueError(f"adjacency must be finite nonnegative {expected}")
        self.adjacency = adjacency

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None):
        """Run patch representation -> dynamic expert mixture -> patch mixing -> time-frequency heads."""
        del x_dec, x_mark_dec
        values = x_enc.permute(0, 2, 1).contiguous()
        patch_features = self.patch_embedding(values, x_mark_enc, self.node_embeddings)
        adjacency = self.adjacency if self.use_graph and self.adjacency.numel() else None
        losses, auxiliaries = [], []
        for layer in self.moe_layers:
            patch_features, auxiliary = layer(patch_features, self.node_embeddings, adjacency, True)
            losses.append(auxiliary["loss"])
            auxiliaries.append(auxiliary)
        for mixer in self.temporal_mixers:
            patch_features = mixer(patch_features)
        time_forecast = self.forecast_head(patch_features)

        frequency_forecast = self.frequency_branch(values)

        output = (
            time_forecast + self.freq_scale * torch.sigmoid(self.output_gate) * frequency_forecast
        )

        total_loss = torch.stack(losses).sum()

        if self.training:
            output = AuxiliaryLossBridge.apply(
                output,
                total_loss,
            )

        self.last_moe_aux = {
            "loss": total_loss,
            "layers": auxiliaries,
            "selected_experts": auxiliaries[-1]["selected_experts"],
        }

        return output


class CSTEMModel(nn.Module):
    """Forecast [batch, horizon, nodes] from values and calendar marks."""

    def __init__(self, args):
        super().__init__()
        if not isinstance(args, CSTEMConfig):
            args = CSTEMConfig.from_namespace(args)
        self.config = args
        self.model = CSTEMBackbone(args)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        if x_enc.ndim == 4:
            if x_mark_enc is None and x_enc.shape[-1] >= 3:
                x_mark_enc = x_enc[..., 1:3]
            x_enc = x_enc[..., 0]
        if x_enc.ndim != 3:
            raise ValueError(f"expected x_enc [B,L,N] or [B,L,N,F], got {tuple(x_enc.shape)}")
        if x_enc.shape[1:] != (self.config.seq_len, self.config.enc_in):
            raise ValueError(
                f"expected history [B,{self.config.seq_len},{self.config.enc_in}], got {tuple(x_enc.shape)}"
            )
        return self.model(x_enc, x_mark_enc, x_dec, x_mark_dec)


Model = CSTEMModel
