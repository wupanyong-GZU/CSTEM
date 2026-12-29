"""Multiscale context, learned neighbor aggregation and sparse routing."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FeatureExpert(nn.Module):
    def __init__(self, dim, hidden_ratio=2.0, dropout=0.1):
        super().__init__()
        expert_width = max(1, round(dim * hidden_ratio))
        self.net = nn.Sequential(
            nn.Linear(dim, expert_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_width, dim),
        )

    def forward(self, x):
        return self.net(x)


class DynamicExpertMixture(nn.Module):
    """Route each flattened patch token to its top-k FFN experts."""

    def __init__(self, dim, num_experts=4, top_k=2, hidden_ratio=2.0, dropout=0.1):
        super().__init__()
        if num_experts < 2 or not 1 <= top_k <= num_experts:
            raise ValueError("require experts >= 2 and 1 <= top_k <= experts")
        self.dim, self.num_experts, self.top_k = dim, num_experts, top_k
        self.experts = nn.ModuleList(
            [FeatureExpert(dim, hidden_ratio, dropout) for _ in range(num_experts)]
        )

    def forward(self, tokens, logits, return_routes=False):
        """Apply top-k routing and return both the mixture and diagnostics."""
        if tokens.ndim != 2 or tokens.shape[1] != self.dim or tokens.shape[0] == 0:
            raise ValueError("tokens must be nonempty [T,D]")
        if logits.shape != (tokens.shape[0], self.num_experts):
            raise ValueError("logits must be [T,num_experts]")
        logits = logits.float()
        probabilities = logits.softmax(-1)
        scores, selected = logits.topk(self.top_k, dim=-1)
        weights = scores.softmax(-1)
        mixture = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(selected == expert_id)
            if token_ids.numel() == 0:
                continue
            values = expert(tokens.index_select(0, token_ids))
            values = values.to(tokens.dtype) * weights[token_ids, slots, None].to(tokens.dtype)
            mixture = mixture.index_add(0, token_ids, values)
        load = (
            torch.bincount(selected.flatten(), minlength=self.num_experts).float()
            / selected.numel()
        )
        importance = probabilities.mean(0)
        auxiliary = {
            "balance_loss": self.num_experts * (load.detach() * importance).sum(),
            "z_loss": logits.logsumexp(-1).square().mean(),
            "expert_load": load.detach(),
            "expert_importance": importance.detach(),
            "router_entropy": (
                -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1).mean().detach()
            ),
        }
        if return_routes:
            auxiliary["selected_experts"] = selected.detach()
            auxiliary["selected_weights"] = weights.detach()
        return mixture, auxiliary


class CrossScaleTemporalContext(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    d_model,
                    d_model,
                    kernel_size=k,
                    padding=k // 2,
                    groups=d_model,
                )
                for k in (3, 5, 7)
            ]
        )

        self.fusion = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(3 * d_model, d_model, kernel_size=1),
        )

    def forward(self, x):
        features = [branch(x) for branch in self.branches]

        x = torch.cat(features, dim=1)

        return self.fusion(x)


class SpatiotemporalExpertBlock(nn.Module):
    """Route context-enriched patch tokens through a dynamic expert mixture."""

    def __init__(
        self,
        d_model,
        context_dim=16,
        num_experts=4,
        top_k=2,
        hidden_ratio=2.0,
        dropout=0.1,
        graph_k=8,
        use_graph=True,
        graph_temperature=0.2,
        router_temperature=1.0,
        balance_coef=1e-2,
        z_coef=1e-4,
    ):
        super().__init__()
        if d_model < 2 or context_dim < 1 or graph_k < 1:
            raise ValueError("invalid MoE dimensions")
        if graph_temperature <= 0 or router_temperature <= 0:
            raise ValueError("temperatures must be positive")
        self.d_model, self.context_dim = d_model, context_dim
        self.hidden_dim = d_model + 3 * context_dim
        self.graph_k, self.use_graph = graph_k, use_graph
        self.graph_temperature, self.router_temperature = graph_temperature, router_temperature
        self.balance_coef, self.z_coef = balance_coef, z_coef
        self.value_norm = nn.LayerNorm(d_model)

        self.temporal_context = CrossScaleTemporalContext(d_model)

        self.spatial_projection = nn.Linear(d_model, d_model, bias=False)
        self.context_norm = nn.LayerNorm(d_model)
        self.temporal_scale = nn.Parameter(torch.tensor(0.1))
        self.spatial_scale = nn.Parameter(torch.tensor(0.1))
        router_dim = max(16, d_model // 2)
        self.content_router = nn.Sequential(nn.Linear(3 * d_model, router_dim), nn.GELU())
        self.context_router = nn.Sequential(
            nn.LayerNorm(3 * context_dim),
            nn.Linear(3 * context_dim, router_dim, bias=False),
            nn.Tanh(),
        )
        self.context_prior_logit = nn.Parameter(torch.tensor(math.log(2.0 / 3.0)))
        self.router_out = nn.Linear(router_dim, num_experts)
        nn.init.normal_(self.router_out.weight, std=0.02)
        nn.init.zeros_(self.router_out.bias)
        self.routed_experts = DynamicExpertMixture(
            d_model, num_experts, top_k, hidden_ratio, dropout
        )
        self.shared_expert = FeatureExpert(d_model, hidden_ratio, dropout)
        self.expert_scale = nn.Parameter(torch.tensor(0.1))
        self.dropout = nn.Dropout(dropout)

    def _select_graph(self, node_embeddings, adjacency):
        """Select top-k neighbors from a fixed graph or embedding similarity."""
        nodes = node_embeddings.shape[0]
        count = min(self.graph_k, nodes)
        with torch.autocast(device_type=node_embeddings.device.type, enabled=False):
            if adjacency is None:
                normalized = F.normalize(node_embeddings.float(), dim=-1, eps=1e-6)
                scores = normalized @ normalized.T / self.graph_temperature
                if nodes > 1:
                    scores = scores.masked_fill(
                        torch.eye(nodes, device=scores.device, dtype=torch.bool), -torch.inf
                    )
                    count = min(count, nodes - 1)
                values, neighbors = scores.topk(count, dim=-1)
                weights = values.softmax(-1)
            else:
                graph = adjacency.to(device=node_embeddings.device, dtype=torch.float32)
                expected = (nodes, nodes)
                if (
                    tuple(graph.shape) != expected
                    or not torch.isfinite(graph).all()
                    or (graph < 0).any()
                ):
                    raise ValueError(f"adjacency must be finite nonnegative {expected}")
                empty_rows = graph.sum(-1) == 0
                graph = graph + torch.diag(empty_rows.to(graph.dtype))
                values, neighbors = graph.topk(count, dim=-1)
                weights = values / values.sum(-1, keepdim=True).clamp_min(1e-12)
        return neighbors, weights

    def forward(self, patch_features, node_embeddings, adjacency=None, return_routes=False):
        """Apply cross-scale spatiotemporal context, route tokens, and return auxiliary metrics."""
        if (
            patch_features.ndim != 4
            or patch_features.shape[-1] != self.hidden_dim
            or min(patch_features.shape[:3]) < 1
        ):
            raise ValueError(f"patch_features must be nonempty [B,N,P,{self.hidden_dim}]")
        batch, nodes, patches, _ = patch_features.shape
        if node_embeddings.shape != (nodes, self.context_dim):
            raise ValueError("node_embeddings must be [N, context_dim]")
        if node_embeddings.device != patch_features.device:
            raise ValueError("patch_features and node_embeddings must share a device")

        signal_features = patch_features[..., : self.d_model]
        context_features = patch_features[..., self.d_model :]
        normalized_signal = self.value_norm(signal_features)
        temporal = (
            self.temporal_context(
                normalized_signal.reshape(batch * nodes, patches, self.d_model).transpose(1, 2)
            )
            .transpose(1, 2)
            .reshape(batch, nodes, patches, self.d_model)
        )
        if self.use_graph:
            neighbors, weights = self._select_graph(node_embeddings, adjacency)
            aggregate = torch.zeros_like(normalized_signal)
            for index in range(neighbors.shape[1]):
                aggregate = aggregate + (
                    normalized_signal.index_select(1, neighbors[:, index])
                    * weights[:, index].to(normalized_signal.dtype)[None, :, None, None]
                )
            spatial = self.spatial_projection(aggregate)
        else:
            spatial = torch.zeros_like(normalized_signal)

        fused_context = (
            signal_features + self.temporal_scale * temporal + self.spatial_scale * spatial
        )
        expert_input = self.context_norm(fused_context)
        router_hidden = self.content_router(torch.cat((normalized_signal, temporal, spatial), -1))
        router_hidden = (
            router_hidden
            + 0.25 * self.context_prior_logit.sigmoid() * self.context_router(context_features)
        )
        with torch.autocast(device_type=patch_features.device.type, enabled=False):
            logits = (
                F.linear(
                    router_hidden.float(),
                    self.router_out.weight.float(),
                    self.router_out.bias.float(),
                )
                / self.router_temperature
            )
        mixture, auxiliary = self.routed_experts(
            expert_input.reshape(-1, self.d_model),
            logits.reshape(-1, self.routed_experts.num_experts),
            return_routes,
        )
        update = self.shared_expert(expert_input) + mixture.reshape_as(expert_input)
        output = torch.cat(
            (
                (fused_context + self.expert_scale * self.dropout(update)).to(patch_features.dtype),
                context_features,
            ),
            -1,
        )
        auxiliary["loss"] = (
            self.balance_coef * auxiliary["balance_loss"] + self.z_coef * auxiliary["z_loss"]
        )
        if return_routes:
            for name in ("selected_experts", "selected_weights"):
                auxiliary[name] = auxiliary[name].reshape(
                    batch, nodes, patches, self.routed_experts.top_k
                )
        return output, auxiliary


class AuxiliaryLossBridge(torch.autograd.Function):
    """Keep output values unchanged while propagating an auxiliary loss."""

    @staticmethod
    def forward(ctx, output, auxiliary_loss):
        if auxiliary_loss.numel() != 1:
            raise ValueError("auxiliary_loss must be scalar")
        ctx.dtype = auxiliary_loss.dtype
        ctx.auxiliary_requires_grad = auxiliary_loss.requires_grad
        return output

    @staticmethod
    def backward(ctx, grad_output):
        extra_gradient = None
        if ctx.auxiliary_requires_grad:
            extra_gradient = torch.ones((), dtype=ctx.dtype, device=grad_output.device)
        return grad_output, extra_gradient
