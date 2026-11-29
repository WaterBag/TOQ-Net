import torch
import torch.nn.functional as F
def _binary_auprc(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    y_true = y_true.detach().cpu().float().flatten()
    y_score = y_score.detach().cpu().float().flatten()
    valid = torch.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]
    n_pos = int((y_true == 1).sum().item())
    if n_pos == 0:
        return float("nan")
    order = torch.argsort(y_score, descending=True)
    sorted_true = y_true[order]
    tp = torch.cumsum(sorted_true, dim=0)
    fp = torch.cumsum(1.0 - sorted_true, dim=0)
    precision = tp / (tp + fp).clamp_min(1.0)
    return (precision * sorted_true).sum().item() / n_pos


def _fd_loss(logits: torch.Tensor, target: torch.Tensor, query_mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    weight = pos_weight.to(logits.device).view(1, 1, -1)
    per_item = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=weight, reduction="none")
    mask = query_mask.unsqueeze(-1).float()
    return (per_item * mask).sum() / mask.sum().clamp_min(1.0) / logits.shape[-1]
