"""PGRanker: lookup-seeded residual GAT and attention-pooled phenotype query.
The auxiliary direct branch and adaptive gate are retained for the original
joint training objective and frozen state dictionaries. Inference uses the
ungated graph score. """
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
ENCODER_MODES = ('dynamic_residual_gat',)
FUSION_MODES = ('residual_adaptive',)

class GeneNetContributionRanker(nn.Module):
    """Manuscript PGRanker; historical class name preserves checkpoint compatibility."""

    def __init__(self, gene_feature_dim: int, n_hpo_terms: int, n_genes: int, hidden_dim: int=256, gat_heads: int=4, dropout: float=0.25, encoder_mode: str='dynamic_residual_gat', use_direct_hpo_support: bool=True, gat_layers: int=1, gat_residual: bool=True, gat_use_edge_attr: bool=True, fusion_mode: str='residual_adaptive', residual_beta_init: float=0.1, graph_gate_init: float=0.05):
        super().__init__()
        if encoder_mode not in ENCODER_MODES:
            raise ValueError(f'encoder_mode must be one of {ENCODER_MODES}, got {encoder_mode!r}')
        if n_genes <= 0 or n_hpo_terms <= 0:
            raise ValueError('n_genes and n_hpo_terms must be positive')
        if fusion_mode not in FUSION_MODES:
            raise ValueError(f'fusion_mode must be one of {FUSION_MODES}, got {fusion_mode!r}')
        if int(gat_layers) != 1 or not gat_residual or not gat_use_edge_attr or not use_direct_hpo_support:
            raise ValueError('The released model requires one weighted residual GAT layer and lookup support')
        if not 0.0 < float(residual_beta_init) < 1.0:
            raise ValueError('residual_beta_init must lie strictly between 0 and 1')
        if not 0.0 < float(graph_gate_init) < 1.0:
            raise ValueError('graph_gate_init must lie strictly between 0 and 1')
        self.encoder_mode = encoder_mode
        self.use_direct_hpo_support = bool(use_direct_hpo_support)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.n_genes = int(n_genes)
        self.gat_layers = int(gat_layers)
        self.gat_residual = bool(gat_residual)
        self.gat_use_edge_attr = bool(gat_use_edge_attr)
        self.fusion_mode = fusion_mode
        self.graph_support_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.LeakyReLU())
        edge_dim = 1 if self.gat_use_edge_attr else None
        self.residual_convs = nn.ModuleList([GATConv(hidden_dim, hidden_dim, heads=gat_heads, concat=False, dropout=dropout, edge_dim=edge_dim, fill_value='mean') for _ in range(self.gat_layers)])
        self.residual_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.gat_layers)])
        initial_logit = torch.logit(torch.tensor(float(residual_beta_init)))
        self.residual_logits = nn.Parameter(initial_logit.repeat(self.gat_layers))
        self.hpo_embedding = nn.Embedding(n_hpo_terms, hidden_dim)
        self.hpo_attention = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
        self.support_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.LeakyReLU())
        self.scorer = self._make_scorer(hidden_dim * 2, hidden_dim, dropout)
        self.graph_scorer = self._make_scorer(hidden_dim * 4, hidden_dim, dropout)
        gate_logit = torch.logit(torch.tensor(float(graph_gate_init)))
        self.graph_gate_network = nn.Sequential(nn.Linear(hidden_dim * 2 + 1, hidden_dim // 2), nn.LeakyReLU(), nn.Linear(hidden_dim // 2, 1))
        nn.init.zeros_(self.graph_gate_network[-1].weight)
        nn.init.constant_(self.graph_gate_network[-1].bias, gate_logit.item())

    @staticmethod
    def _make_scorer(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(nn.Linear(input_dim, hidden_dim * 2), nn.LeakyReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim), nn.LeakyReLU(), nn.Dropout(dropout / 2), nn.Linear(hidden_dim, 1))

    @property
    def is_dynamic(self) -> bool:
        return True

    def _residual_gat(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None, return_attention: bool=False):
        attention = []
        for layer, (conv, norm) in enumerate(zip(self.residual_convs, self.residual_norms)):
            kwargs = {}
            if self.gat_use_edge_attr:
                kwargs['edge_attr'] = edge_attr
            if return_attention:
                message, weights = conv(x, edge_index, return_attention_weights=True, **kwargs)
                attention.append((f'gat{layer}', *weights))
            else:
                message = conv(x, edge_index, **kwargs)
            message = F.leaky_relu(message)
            beta = torch.sigmoid(self.residual_logits[layer])
            x = norm(x + beta * message) if self.gat_residual else norm(message)
        return (x, attention) if return_attention else x

    def encode_genes(self, gene_data, direct_support: torch.Tensor | None=None) -> torch.Tensor | None:
        """Encode the lookup-seeded graph for one patient."""
        if direct_support is None:
            raise ValueError('PGRanker requires a full direct-support vector')
        if direct_support.ndim != 1 or direct_support.shape[0] != self.n_genes:
            raise ValueError(f'PGRanker direct_support must have shape [{self.n_genes}], got {tuple(direct_support.shape)}')
        dynamic_x = self.graph_support_proj(direct_support.unsqueeze(-1))
        return self._residual_gat(dynamic_x, gene_data.edge_index, getattr(gene_data, 'edge_attr', None))

    def encode_query(self, hpo_indices: torch.Tensor) -> torch.Tensor:
        emb = self.hpo_embedding(hpo_indices)
        weights = torch.softmax(self.hpo_attention(emb).squeeze(-1), dim=0)
        return (weights.unsqueeze(-1) * emb).sum(dim=0)

    def encode_queries(self, hpo_indices: torch.Tensor, hpo_mask: torch.Tensor) -> torch.Tensor:
        emb = self.hpo_embedding(hpo_indices)
        logits = self.hpo_attention(emb).squeeze(-1)
        logits = logits.masked_fill(~hpo_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        return (weights.unsqueeze(-1) * emb).sum(dim=1)

    def _support_features(self, values: torch.Tensor) -> torch.Tensor:
        if not self.use_direct_hpo_support:
            return values.new_zeros((*values.shape, self.hidden_dim))
        return self.support_proj(values.unsqueeze(-1))

    @staticmethod
    def _select_gene_vectors(gene_embeddings: torch.Tensor, candidate_idx: torch.Tensor) -> torch.Tensor:
        if gene_embeddings.ndim == 2:
            return gene_embeddings[candidate_idx]
        if gene_embeddings.ndim == 3 and candidate_idx.ndim == 2:
            gather_idx = candidate_idx.unsqueeze(-1).expand(-1, -1, gene_embeddings.shape[-1])
            return torch.gather(gene_embeddings, 1, gather_idx)
        raise ValueError(f'Unsupported gene embedding/candidate shapes: {tuple(gene_embeddings.shape)}, {tuple(candidate_idx.shape)}')

    def score_candidate_batch(self, gene_embeddings: torch.Tensor | None, query_embeddings: torch.Tensor, candidate_idx: torch.Tensor, support_values: torch.Tensor) -> torch.Tensor:
        """Score candidates with shapes ``[batch, candidates]``."""
        if candidate_idx.ndim != 2 or support_values.shape != candidate_idx.shape:
            raise ValueError('candidate_idx and support_values must have shape [B, C]')
        q = query_embeddings.unsqueeze(1).expand(-1, candidate_idx.shape[1], -1)
        support = self._support_features(support_values)
        if gene_embeddings is None:
            raise ValueError(f'{self.encoder_mode} requires gene embeddings')
        g = self._select_gene_vectors(gene_embeddings, candidate_idx)
        return self.score_candidate_components(gene_embeddings, query_embeddings, candidate_idx, support_values)['full']

    def score_candidate_components(self, gene_embeddings: torch.Tensor, query_embeddings: torch.Tensor, candidate_idx: torch.Tensor, support_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return separately rankable lookup and GeneNet branch scores.

        This is defined only for the improved residual-fusion architecture.
        ``lookup`` is the learned direct phenotype-support scoring branch,
        ``genenet`` is the learned GeneNet encoder/scorer before fusion, and
        ``genenet_gated`` is what remains after zeroing only the additive
        direct score while retaining the fitted fusion gate.  The ungated
        ``genenet`` score is the pure branch-isolation result; it retains
        patient-specific phenotype support as the graph's node input but does
        not use the direct lookup scoring branch or its candidate-level gate.
        """
        if gene_embeddings is None:
            raise ValueError('GeneNet component scoring requires gene embeddings')
        if candidate_idx.ndim != 2 or support_values.shape != candidate_idx.shape:
            raise ValueError('candidate_idx and support_values must have shape [B, C]')
        q = query_embeddings.unsqueeze(1).expand(-1, candidate_idx.shape[1], -1)
        g = self._select_gene_vectors(gene_embeddings, candidate_idx)
        support = self._support_features(support_values)
        direct_score = self.scorer(torch.cat([q, support], dim=-1)).squeeze(-1)
        graph_delta = self.score_candidate_graph(gene_embeddings, query_embeddings, candidate_idx)
        gate_features = torch.cat([g, q, support_values.unsqueeze(-1)], dim=-1)
        gate = torch.sigmoid(self.graph_gate_network(gate_features).squeeze(-1))
        gated_graph = gate * graph_delta
        return {'full': direct_score + gated_graph, 'lookup': direct_score, 'genenet': graph_delta, 'genenet_gated': gated_graph}

    def score_candidate_graph(self, gene_embeddings: torch.Tensor, query_embeddings: torch.Tensor, candidate_idx: torch.Tensor) -> torch.Tensor:
        """Score candidates using only the learned graph-ranking pathway."""
        q = query_embeddings.unsqueeze(1).expand(-1, candidate_idx.shape[1], -1)
        g = self._select_gene_vectors(gene_embeddings, candidate_idx)
        features = torch.cat([g, q, g * q, torch.abs(g - q)], dim=-1)
        return self.graph_scorer(features).squeeze(-1)

    def score_graph_candidates(self, gene_embeddings: torch.Tensor, hpo_indices: torch.Tensor, candidate_idx: torch.Tensor) -> torch.Tensor:
        query = self.encode_query(hpo_indices).unsqueeze(0)
        candidates = candidate_idx.unsqueeze(0)
        embeddings = gene_embeddings.unsqueeze(0) if gene_embeddings.ndim == 2 else gene_embeddings
        return self.score_candidate_graph(embeddings, query, candidates).squeeze(0)

    def score_all_genes_graph(self, gene_embeddings: torch.Tensor, hpo_indices: torch.Tensor, chunk: int=4096) -> torch.Tensor:
        outputs = []
        for start in range(0, self.n_genes, chunk):
            candidates = torch.arange(start, min(start + chunk, self.n_genes), device=gene_embeddings.device)
            outputs.append(self.score_graph_candidates(gene_embeddings, hpo_indices, candidates))
        return torch.cat(outputs, dim=0)

    def score_candidates(self, gene_embeddings: torch.Tensor | None, hpo_indices: torch.Tensor, candidate_idx: torch.Tensor, direct_support: torch.Tensor) -> torch.Tensor:
        query = self.encode_query(hpo_indices).unsqueeze(0)
        candidates = candidate_idx.unsqueeze(0)
        values = direct_support[candidate_idx].unsqueeze(0)
        embeddings = gene_embeddings.unsqueeze(0) if gene_embeddings is not None and gene_embeddings.ndim == 2 else gene_embeddings
        return self.score_candidate_batch(embeddings, query, candidates, values).squeeze(0)

    def score_all_genes(self, gene_embeddings: torch.Tensor | None, hpo_indices: torch.Tensor, direct_support: torch.Tensor, chunk: int=4096) -> torch.Tensor:
        outputs = []
        for start in range(0, self.n_genes, chunk):
            candidates = torch.arange(start, min(start + chunk, self.n_genes), device=direct_support.device)
            outputs.append(self.score_candidates(gene_embeddings, hpo_indices, candidates, direct_support))
        return torch.cat(outputs, dim=0)

    def score_all_genes_components(self, gene_embeddings: torch.Tensor, hpo_indices: torch.Tensor, direct_support: torch.Tensor, chunk: int=4096) -> dict[str, torch.Tensor]:
        """Score all genes with every component/isolation interpretation."""
        query = self.encode_query(hpo_indices).unsqueeze(0)
        batched_embeddings = gene_embeddings.unsqueeze(0) if gene_embeddings.ndim == 2 else gene_embeddings
        outputs = {name: [] for name in ('full', 'lookup', 'genenet', 'genenet_gated')}
        for start in range(0, self.n_genes, chunk):
            stop = min(start + chunk, self.n_genes)
            candidates = torch.arange(start, stop, device=direct_support.device).unsqueeze(0)
            values = direct_support[start:stop].unsqueeze(0)
            components = self.score_candidate_components(batched_embeddings, query, candidates, values)
            for name in outputs:
                outputs[name].append(components[name].squeeze(0))
        return {name: torch.cat(parts, dim=0) for name, parts in outputs.items()}
