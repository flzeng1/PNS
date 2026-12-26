import torch
import torch.nn.functional as F


def build_observed_labels(y: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
    """Return a label tensor exposing ground-truth labels strictly on train_mask.

    All non-training positions (validation, test, unlabeled) are masked to -1
    so downstream modules cannot access unseen labels.
    """
    if y.dim() == 2 and y.size(1) == 1:
        y = y.squeeze(1)
    observed_y = torch.full_like(y, -1)
    observed_y[train_mask] = y[train_mask]
    return observed_y


def _extract_non_self_edges(edge_index):
    """Extract (src, dst) edge index tensors with self-loops removed.

    Supports both PyG tensor edge_index ([2, E]) and torch_sparse SparseTensor (adj_t).
    In message passing, edges flow src -> dst (src are incoming 1-hop neighbors of dst).
    """
    if isinstance(edge_index, torch.Tensor):
        src, dst = edge_index[0], edge_index[1]
    elif hasattr(edge_index, 'coo'):
        # For SparseTensor adj_t (transposed adjacency), row=dst and col=src.
        row, col, _ = edge_index.coo()
        src, dst = col, row
    else:
        raise TypeError(f"Unsupported edge_index type: {type(edge_index)}")

    non_self = src != dst
    return src[non_self], dst[non_self]


def _smooth_features(
    x: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    steps: int = 1,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Apply label-free residual feature smoothing over graph topology."""
    h = x.float()
    if steps <= 0 or src.numel() == 0:
        return h

    num_nodes = h.size(0)
    deg = torch.zeros(num_nodes, dtype=h.dtype, device=h.device)
    deg.index_add_(0, dst, torch.ones(dst.size(0), dtype=h.dtype, device=h.device))
    has_deg = (deg > 0).unsqueeze(1)
    deg_clamped = deg.clamp(min=1.0).unsqueeze(1)

    for _ in range(steps):
        neigh_sum = torch.zeros_like(h)
        neigh_sum.index_add_(0, dst, h[src])
        neigh_mean = neigh_sum / deg_clamped
        h = torch.where(has_deg, (1.0 - alpha) * h + alpha * neigh_mean, h)
    return h


def _purity_from_prototype(
    x: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    observed_y: torch.Tensor,
    train_mask: torch.Tensor,
    n_cls: int,
    feat_smooth_steps: int = 1,
    smooth_alpha: float = 0.5,
    soft: bool = False,
    temp: float = 0.1,
) -> torch.Tensor:
    """Compute leak-free 1-hop purity via training-only class feature prototypes.

    - Known training neighbors use exact ground-truth labels from observed_y.
    - Unlabeled neighbors use prototype-based pseudo-labels estimated strictly from
      node features X, graph topology, and training-set prototypes.
    """
    num_nodes = train_mask.size(0)
    device = train_mask.device

    purity = torch.full((num_nodes,), -1.0, dtype=torch.float32, device=device)
    if not train_mask.any():
        return purity
    purity[train_mask] = 1.0  # Default for isolated training nodes (no anomalous neighbors)

    h = _smooth_features(x, src, dst, steps=feat_smooth_steps, alpha=smooth_alpha)
    h = F.normalize(h, p=2, dim=-1)

    prototypes = torch.zeros((n_cls, h.size(1)), dtype=h.dtype, device=device)
    valid_cls = torch.zeros(n_cls, dtype=torch.bool, device=device)
    for c in range(n_cls):
        cls_mask = train_mask & (observed_y == c)
        if cls_mask.any():
            prototypes[c] = F.normalize(
                h[cls_mask].mean(dim=0, keepdim=True), p=2, dim=-1
            ).squeeze(0)
            valid_cls[c] = True

    sim = torch.matmul(h, prototypes.t())
    if not valid_cls.all():
        sim[:, ~valid_cls] = -float('inf')

    if soft:
        node_dist = F.softmax(sim / temp, dim=-1)
    else:
        pseudo_y = sim.argmax(dim=-1)
        node_dist = F.one_hot(pseudo_y, num_classes=n_cls).to(h.dtype)

    # Override training nodes with their exact observed one-hot labels.
    node_dist[train_mask] = F.one_hot(
        observed_y[train_mask].long(), num_classes=n_cls
    ).to(h.dtype)

    if src.numel() == 0:
        return purity

    dst_is_train = train_mask[dst]
    if not dst_is_train.any():
        return purity

    e_src = src[dst_is_train]
    e_dst = dst[dst_is_train]
    target_cls = observed_y[e_dst].long()

    same_weight = node_dist[e_src, target_cls].float()
    same_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    same_sum.index_add_(0, e_dst, same_weight)
    deg.index_add_(0, e_dst, torch.ones_like(same_weight))

    valid_nodes = train_mask & (deg > 0)
    purity[valid_nodes] = same_sum[valid_nodes] / deg[valid_nodes]
    return purity


def _purity_from_lp(
    num_nodes: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    observed_y: torch.Tensor,
    train_mask: torch.Tensor,
    n_cls: int,
    lp_steps: int = 10,
    lp_alpha: float = 0.5,
    soft: bool = False,
) -> torch.Tensor:
    """Compute leak-free 1-hop purity via class-balanced label propagation.

    Uses only observed_y on train_mask, normalizes class seed weights inversely
    by class count, and analytically subtracts direct 1-hop self-echo from each
    central training node to its unlabeled neighbors.
    """
    device = train_mask.device
    purity = torch.full((num_nodes,), -1.0, dtype=torch.float32, device=device)
    if not train_mask.any():
        return purity
    purity[train_mask] = 1.0

    if src.numel() == 0:
        return purity

    y0 = torch.zeros((num_nodes, n_cls), dtype=torch.float32, device=device)
    for c in range(n_cls):
        cls_mask = train_mask & (observed_y == c)
        cnt = cls_mask.sum().item()
        if cnt > 0:
            y0[cls_mask, c] = 1.0 / float(cnt)

    deg_src = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg_dst = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    ones = torch.ones(src.size(0), dtype=torch.float32, device=device)
    deg_src.index_add_(0, src, ones)
    deg_dst.index_add_(0, dst, ones)
    norm_w = (deg_src[src].clamp(min=1.0) * deg_dst[dst].clamp(min=1.0)).pow(-0.5)

    y_prop = y0.clone()
    for _ in range(lp_steps):
        agg = torch.zeros_like(y_prop)
        agg.index_add_(0, dst, y_prop[src] * norm_w.unsqueeze(1))
        y_prop = (1.0 - lp_alpha) * agg + lp_alpha * y0

    dst_is_train = train_mask[dst]
    if not dst_is_train.any():
        return purity

    e_src = src[dst_is_train]
    e_dst = dst[dst_is_train]
    e_w = norm_w[dst_is_train]
    target_cls = observed_y[e_dst].long()

    # Exact 1-hop self-echo coefficient in Y^(K)
    echo_coeff = (1.0 - lp_alpha) if lp_steps == 1 else lp_alpha * (1.0 - lp_alpha)

    neigh_scores = y_prop[e_src].clone()
    src_is_train = train_mask[e_src]
    src_is_unlabeled = ~src_is_train

    if src_is_unlabeled.any():
        # Subtract direct 1-hop self-contribution from e_dst -> e_src
        echo = echo_coeff * e_w[src_is_unlabeled].unsqueeze(1) * y0[e_dst[src_is_unlabeled]]
        neigh_scores[src_is_unlabeled] = (neigh_scores[src_is_unlabeled] - echo).clamp(min=0.0)

    if src_is_train.any():
        neigh_scores[src_is_train] = F.one_hot(
            observed_y[e_src[src_is_train]].long(), num_classes=n_cls
        ).float()

    score_sum = neigh_scores.sum(dim=-1)
    informative = score_sum > 1e-12
    if not informative.any():
        return purity

    e_dst = e_dst[informative]
    target_cls = target_cls[informative]
    neigh_scores = neigh_scores[informative]
    score_sum = score_sum[informative]

    if soft:
        probs = neigh_scores / score_sum.unsqueeze(1)
        same_weight = probs[torch.arange(e_dst.size(0), device=device), target_cls]
    else:
        pred_cls = neigh_scores.argmax(dim=-1)
        same_weight = (pred_cls == target_cls).float()

    same_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    same_sum.index_add_(0, e_dst, same_weight)
    deg.index_add_(0, e_dst, torch.ones_like(same_weight))

    valid_nodes = train_mask & (deg > 0)
    purity[valid_nodes] = same_sum[valid_nodes] / deg[valid_nodes]
    return purity


def _purity_from_train_only(
    num_nodes: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    observed_y: torch.Tensor,
    train_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute 1-hop purity strictly from labeled training neighbors only.

    Training nodes with no labeled 1-hop neighbors retain purity=1.0 so they are
    not mistakenly discarded as anomalous-connectivity nodes.
    """
    device = train_mask.device
    purity = torch.full((num_nodes,), -1.0, dtype=torch.float32, device=device)
    if not train_mask.any():
        return purity
    purity[train_mask] = 1.0

    if src.numel() == 0:
        return purity

    both_train = train_mask[src] & train_mask[dst]
    if not both_train.any():
        return purity

    e_src = src[both_train]
    e_dst = dst[both_train]
    same = (observed_y[e_src] == observed_y[e_dst]).float()

    same_sum = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    same_sum.index_add_(0, e_dst, same)
    deg.index_add_(0, e_dst, torch.ones_like(same))

    valid_nodes = train_mask & (deg > 0)
    purity[valid_nodes] = same_sum[valid_nodes] / deg[valid_nodes]
    return purity


@torch.no_grad()
def compute_node_purity(
    edge_index,
    x: torch.Tensor,
    observed_y: torch.Tensor,
    train_mask: torch.Tensor,
    n_cls: int,
    nld_mode: str = 'prototype',
    feat_smooth_steps: int = 1,
    smooth_alpha: float = 0.5,
    soft: bool = False,
    temp: float = 0.1,
    lp_steps: int = 10,
    lp_alpha: float = 0.5,
) -> torch.Tensor:
    """Compute leak-free 1-hop node purity for all nodes in train_mask."""
    if observed_y.dim() == 2 and observed_y.size(1) == 1:
        observed_y = observed_y.squeeze(1)

    num_nodes = train_mask.size(0)
    assert observed_y.size(0) == num_nodes, "observed_y and train_mask length mismatch"
    assert torch.all(observed_y[~train_mask] == -1), (
        "Data leakage detected: observed_y must be -1 for all nodes outside train_mask!"
    )
    assert torch.all((observed_y[train_mask] >= 0) & (observed_y[train_mask] < n_cls)), (
        "observed_y[train_mask] must contain valid class indices in [0, n_cls)."
    )

    src, dst = _extract_non_self_edges(edge_index)
    src = src.to(train_mask.device)
    dst = dst.to(train_mask.device)

    if nld_mode == 'prototype':
        return _purity_from_prototype(
            x=x.to(train_mask.device),
            src=src,
            dst=dst,
            observed_y=observed_y,
            train_mask=train_mask,
            n_cls=n_cls,
            feat_smooth_steps=feat_smooth_steps,
            smooth_alpha=smooth_alpha,
            soft=soft,
            temp=temp,
        )
    if nld_mode == 'lp':
        return _purity_from_lp(
            num_nodes=num_nodes,
            src=src,
            dst=dst,
            observed_y=observed_y,
            train_mask=train_mask,
            n_cls=n_cls,
            lp_steps=lp_steps,
            lp_alpha=lp_alpha,
            soft=soft,
        )
    if nld_mode == 'train_only':
        return _purity_from_train_only(
            num_nodes=num_nodes,
            src=src,
            dst=dst,
            observed_y=observed_y,
            train_mask=train_mask,
        )
    raise ValueError(f"Unsupported nld_mode: {nld_mode}. Choose from 'prototype', 'lp', 'train_only'.")


@torch.no_grad()
def select_pure_nodes(
    edge_index,
    x: torch.Tensor,
    observed_y: torch.Tensor,
    train_mask: torch.Tensor,
    n_cls: int,
    confusion_rate: float = 0.5,
    nld_mode: str = 'prototype',
    min_keep_per_class: int = 1,
    feat_smooth_steps: int = 1,
    smooth_alpha: float = 0.5,
    soft: bool = False,
    temp: float = 0.1,
    lp_steps: int = 10,
    lp_alpha: float = 0.5,
    select_deviation: bool = False,
):
    """Filter training nodes by leak-free node purity with per-class retention safeguard.

    Returns:
        pure_train_mask: bool tensor [N], strict subset of train_mask
        pure_idx_info: list of length n_cls with selected node index tensors per class
        pure_class_num_list: list of int counts per class matching pure_idx_info
        purity: float tensor [N] of computed purity scores (-1 outside train_mask)
    """
    if observed_y.dim() == 2 and observed_y.size(1) == 1:
        observed_y = observed_y.squeeze(1)

    purity = compute_node_purity(
        edge_index=edge_index,
        x=x,
        observed_y=observed_y,
        train_mask=train_mask,
        n_cls=n_cls,
        nld_mode=nld_mode,
        feat_smooth_steps=feat_smooth_steps,
        smooth_alpha=smooth_alpha,
        soft=soft,
        temp=temp,
        lp_steps=lp_steps,
        lp_alpha=lp_alpha,
    )

    pure_train_mask = torch.zeros_like(train_mask, dtype=torch.bool)
    pure_idx_info = []
    pure_class_num_list = []

    for c in range(n_cls):
        cls_nodes = torch.nonzero(train_mask & (observed_y == c), as_tuple=False).view(-1)
        if cls_nodes.numel() == 0:
            pure_idx_info.append(cls_nodes)
            pure_class_num_list.append(0)
            continue

        cls_purity = purity[cls_nodes]
        min_keep = min(max(int(min_keep_per_class), 0), cls_nodes.numel())

        if not select_deviation:
            keep_mask = cls_purity >= confusion_rate
            if keep_mask.sum().item() < min_keep:
                topk_idx = torch.topk(cls_purity, k=min_keep, largest=True).indices
                keep_mask = torch.zeros_like(keep_mask)
                keep_mask[topk_idx] = True
        else:
            keep_mask = cls_purity < confusion_rate
            if keep_mask.sum().item() < min_keep:
                topk_idx = torch.topk(cls_purity, k=min_keep, largest=False).indices
                keep_mask = torch.zeros_like(keep_mask)
                keep_mask[topk_idx] = True

        selected = cls_nodes[keep_mask]
        pure_train_mask[selected] = True
        pure_idx_info.append(selected)
        pure_class_num_list.append(int(selected.numel()))

    assert not torch.any(pure_train_mask & ~train_mask), "Selected nodes must be a subset of train_mask."
    assert int(pure_train_mask.sum().item()) == sum(pure_class_num_list)

    return pure_train_mask, pure_idx_info, pure_class_num_list, purity
