import torch


def get_device(device=None, logger=None, verbost=False):
    """Minimal stub to satisfy data_loader.py import."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')
