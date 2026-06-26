"""Minimal PyTorch utilities for baseline models."""

import torch
import numpy as np
import math


class EarlyStoppingTorch:
    def __init__(self, save_path=None, patience=7, verbose=False, delta=0.0001):
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.save_path:
            import os
            torch.save(model.state_dict(), os.path.join(self.save_path, 'best_network.pth'))
        self.val_loss_min = val_loss


def adjust_learning_rate(optimizer, epoch, lradj, learning_rate):
    if lradj == 'type1':
        lr_adjust = {epoch: learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif lradj == 'type2':
        lr_adjust = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
    else:
        return
    if epoch in lr_adjust:
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_adjust[epoch]


def get_device(use_cuda=True):
    if use_cuda and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')
