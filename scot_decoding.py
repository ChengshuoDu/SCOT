#!/usr/bin/env python3
"""SCOT decoding as a HuggingFace logits processor.

At each generation step, SCOT builds a local source distribution from the
highest-probability tokens, chooses diverse anchor tokens by farthest-point
sampling, solves a source-capacitated transport problem, and masks the logits to
the adaptive subset induced by the SCOT source marginal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor


@dataclass(frozen=True)
class SCOTConfig:
    selection_temperature: float = 1.0
    pool_size: int = 256
    target_size: int = 5
    c: float = 4.0
    gamma: float = 0.05
    outer_iter: int = 4
    inner_iter: int = 6
    adaptive_mass: float = 0.6


def make_scot_processor(
    model: Any,
    config: SCOTConfig | None = None,
    subset_stats_path: str | Path | None = None,
) -> "SCOTLogitsProcessor":
    embeddings = model.get_input_embeddings().weight.detach()
    return SCOTLogitsProcessor(
        embeddings,
        config or SCOTConfig(),
        subset_stats_path=subset_stats_path,
    )


@torch.no_grad()
def _fps_indices(embeddings: torch.Tensor, target_size: int) -> torch.Tensor:
    batch, pool_size, _ = embeddings.shape
    target_size = min(target_size, pool_size)
    device = embeddings.device

    selected = torch.zeros((batch, target_size), dtype=torch.long, device=device)
    selected_mask = torch.zeros((batch, pool_size), dtype=torch.bool, device=device)
    batch_idx = torch.arange(batch, device=device)

    selected[:, 0] = 0
    selected_mask[:, 0] = True

    first = embeddings[:, 0]
    min_dist = (1.0 - torch.sum(embeddings * first.unsqueeze(1), dim=-1)).clamp_min(0.0)

    for step in range(1, target_size):
        score = min_dist.masked_fill(selected_mask, float("-inf"))
        idx = torch.argmax(score, dim=1)
        selected[:, step] = idx
        selected_mask[batch_idx, idx] = True

        new = embeddings[batch_idx, idx]
        new_dist = (1.0 - torch.sum(embeddings * new.unsqueeze(1), dim=-1)).clamp_min(0.0)
        min_dist = torch.minimum(min_dist, new_dist)

    return selected


@torch.no_grad()
def _selected_prob_weights(
    source_weights: torch.Tensor,
    target_idx: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    weights = source_weights.gather(1, target_idx)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(eps)


@torch.no_grad()
def _scot_source_marginal(
    cost: torch.Tensor,
    source_weights: torch.Tensor,
    target_weights: torch.Tensor,
    config: SCOTConfig,
    eps: float,
) -> torch.Tensor:
    gamma = max(float(config.gamma), eps)
    kernel = torch.exp(-cost / gamma).clamp_min(1e-30)
    transport = target_weights.unsqueeze(2) * source_weights.unsqueeze(1)
    capacity = float(config.c) * source_weights

    beta = torch.zeros_like(source_weights)
    beta_best = beta.clone()
    alpha_best = torch.zeros_like(target_weights)

    for _ in range(int(config.outer_iter)):
        q_mat = kernel * transport
        y = beta_best.clone()
        accel = 1.0

        for _ in range(int(config.inner_iter)):
            beta_prev = beta.clone()

            exp_beta = torch.exp(-beta / gamma)
            qv = (q_mat * exp_beta.unsqueeze(1)).sum(dim=2)
            alpha = gamma * (
                torch.log(qv.clamp_min(1e-30))
                - torch.log(target_weights.clamp_min(1e-30))
            )

            exp_alpha = torch.exp(-alpha / gamma)
            col_mass = torch.exp(-y / gamma) * torch.bmm(
                q_mat.transpose(1, 2),
                exp_alpha.unsqueeze(-1),
            ).squeeze(-1)

            beta = torch.clamp(y - gamma * (capacity - col_mass), min=0.0)
            next_accel = (1.0 + (1.0 + 4.0 * accel * accel) ** 0.5) / 2.0
            y = beta + ((accel - 1.0) / next_accel) * (beta - beta_prev)
            accel = next_accel
            alpha_best = alpha
            beta_best = beta

        transport = (
            torch.exp(-alpha_best / gamma).unsqueeze(2)
            * q_mat
            * torch.exp(-beta_best / gamma).unsqueeze(1)
        )

    return transport.sum(dim=1)


@torch.no_grad()
def _adaptive_keep_mask(
    marginal: torch.Tensor,
    adaptive_mass: float,
    eps: float,
) -> torch.Tensor:
    batch, pool_size = marginal.shape
    sorted_idx = torch.argsort(marginal, dim=-1, descending=True)
    sorted_mass = marginal.gather(1, sorted_idx).clamp_min(0.0)
    threshold = float(adaptive_mass) * sorted_mass.sum(dim=-1, keepdim=True).clamp_min(eps)

    reached = sorted_mass.cumsum(dim=-1) >= threshold
    keep_count = reached.to(torch.long).argmax(dim=-1) + 1
    keep_count = torch.where(
        reached.any(dim=-1),
        keep_count,
        torch.full_like(keep_count, pool_size),
    ).clamp(min=1, max=pool_size)

    rank = torch.arange(pool_size, device=marginal.device).unsqueeze(0)
    keep_sorted = rank < keep_count.unsqueeze(1)
    keep = torch.zeros((batch, pool_size), dtype=torch.bool, device=marginal.device)
    keep.scatter_(1, sorted_idx, keep_sorted)
    return keep


class SCOTLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        embeddings: torch.Tensor,
        config: SCOTConfig | None = None,
        subset_stats_path: str | Path | None = None,
    ) -> None:
        self.config = config or SCOTConfig()
        self.embeddings = F.normalize(embeddings.detach().float(), p=2, dim=-1)
        self._embeddings_device = self.embeddings.device
        self.subset_stats_path = Path(subset_stats_path) if subset_stats_path else None
        self._stats_header_written = False
        self._stats_calls = 0

    def _embeddings_for(self, device: torch.device) -> torch.Tensor:
        if self._embeddings_device != device:
            self.embeddings = self.embeddings.to(device)
            self._embeddings_device = device
        return self.embeddings

    def _record_subset_stats(
        self,
        keep_mask: torch.Tensor,
        source_weights: torch.Tensor,
    ) -> None:
        if self.subset_stats_path is None:
            return

        counts = keep_mask.sum(dim=-1).detach().to(torch.long).cpu()
        selected_mass = (
            source_weights * keep_mask.to(source_weights.dtype)
        ).sum(dim=-1).detach().float().cpu()
        if counts.numel() == 0:
            return

        pool_size = int(keep_mask.shape[1])
        hist = torch.bincount(counts, minlength=pool_size + 1)
        self.subset_stats_path.parent.mkdir(parents=True, exist_ok=True)
        need_header = (
            not self._stats_header_written
            and (
                not self.subset_stats_path.exists()
                or self.subset_stats_path.stat().st_size == 0
            )
        )

        with self.subset_stats_path.open("a", encoding="utf-8") as handle:
            if need_header:
                hist_cols = ",".join(f"hist_{i}" for i in range(1, pool_size + 1))
                handle.write(
                    "call,batch,total_count,min_count,max_count,total_selected_mass,"
                    f"{hist_cols}\n"
                )
            hist_values = ",".join(str(int(hist[i].item())) for i in range(1, pool_size + 1))
            handle.write(
                f"{self._stats_calls},{int(counts.numel())},"
                f"{int(counts.sum().item())},{int(counts.min().item())},"
                f"{int(counts.max().item())},{float(selected_mass.sum().item()):.10g},"
                f"{hist_values}\n"
            )

        self._stats_header_written = True
        self._stats_calls += 1

    @torch.no_grad()
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        config = self.config
        batch, vocab = scores.shape
        pool_size = min(int(config.pool_size), vocab)
        target_size = min(int(config.target_size), pool_size)
        eps = 1e-12

        probs = torch.softmax(scores.float() / float(config.selection_temperature), dim=-1)
        top_probs, top_idx = torch.topk(probs, k=pool_size, dim=-1, largest=True, sorted=True)
        source_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(eps)

        source_emb = self._embeddings_for(scores.device)[top_idx]
        target_idx = _fps_indices(source_emb, target_size)
        target_emb = source_emb.gather(
            1,
            target_idx.unsqueeze(-1).expand(batch, target_size, source_emb.shape[-1]),
        )
        target_weights = _selected_prob_weights(source_weights, target_idx, eps)

        cost = (
            1.0 - torch.bmm(target_emb, source_emb.transpose(1, 2)).clamp(-1.0, 1.0)
        ).clamp_min(0.0)
        cost = cost / cost.amax(dim=(1, 2), keepdim=True).clamp_min(eps)

        marginal = _scot_source_marginal(cost, source_weights, target_weights, config, eps)
        keep_top_mask = _adaptive_keep_mask(marginal, config.adaptive_mass, eps)
        self._record_subset_stats(keep_top_mask, source_weights)

        keep_vocab_mask = torch.zeros((batch, vocab), dtype=torch.bool, device=scores.device)
        keep_vocab_mask.scatter_(1, top_idx, keep_top_mask)
        return scores.masked_fill(~keep_vocab_mask, float("-inf"))
