import torch
import torch.nn.functional as F


def _norm_score(x, x_hat):
    """Per-point error score, normalized to unit scale relative to rec_loss."""
    if x.dim() == 3:
        score = torch.mean((x - x_hat) ** 2, dim=-1)  # [B, T]
    else:
        score = (x - x_hat) ** 2
    # Normalize by the MSE level so smoothness is measured relative to error magnitude.
    scale = torch.mean(score).detach() + 1e-8
    return score / scale


def reconstruction_smooth_loss(x, x_hat, lam=1.0, reduction="mean"):
    """MSE + λ * 1st-order smoothness of per-point error (normalized)."""
    rec_loss = F.mse_loss(x_hat, x)
    score = _norm_score(x, x_hat)
    diff = score[:, 1:] - score[:, :-1]
    smooth_loss = torch.mean(diff ** 2)
    total_loss = rec_loss + lam * smooth_loss
    return total_loss, {
        "rec_loss": rec_loss.detach(),
        "smooth_loss": smooth_loss.detach(),
    }


def reconstruction_second_order_smooth_loss(x, x_hat, lam=1.0):
    """MSE + λ * 2nd-order smoothness (curvature) of per-point error (normalized)."""
    rec_loss = F.mse_loss(x_hat, x)
    score = _norm_score(x, x_hat)
    curvature = score[:, 2:] - 2 * score[:, 1:-1] + score[:, :-2]
    smooth_loss = torch.mean(curvature ** 2)
    total_loss = rec_loss + lam * smooth_loss
    return total_loss, {
        "rec_loss": rec_loss.detach(),
        "smooth2_loss": smooth_loss.detach(),
    }


def tv_smooth_loss(x, x_hat, lam=1.0):
    """MSE + λ * total-variation of per-point error (normalized)."""
    rec_loss = F.mse_loss(x_hat, x)
    score = _norm_score(x, x_hat)
    tv_loss = torch.mean(torch.abs(score[:, 1:] - score[:, :-1]))
    total_loss = rec_loss + lam * tv_loss
    return total_loss, {
        "rec_loss": rec_loss.detach(),
        "tv_loss": tv_loss.detach(),
    }


def frequency_smooth_score_loss(x, x_hat, lam=1.0):
    """MSE + λ * high-frequency penalty on per-point error (normalized)."""
    rec_loss = F.mse_loss(x_hat, x)
    score = _norm_score(x, x_hat)

    S = torch.fft.rfft(score, dim=-1)
    power = torch.abs(S) ** 2
    F_len = power.shape[-1]
    freq = torch.arange(F_len, device=power.device).float()
    weight = freq ** 2
    weight = weight / (weight.max() + 1e-8)
    freq_loss = torch.mean(power * weight)

    total_loss = rec_loss + lam * freq_loss
    return total_loss, {
        "rec_loss": rec_loss.detach(),
        "freq_loss": freq_loss.detach(),
    }
