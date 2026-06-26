import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import pandas as pd
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.cluster import KMeans, MiniBatchKMeans
from utils.device import get_device
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Data Load
def load_data(file_path, logger):
    '''
    https://github.com/jinnnju/PaAno/blob/main/utils/data_preprocess.py
    return:
    - data: N_samples, N_features
    - labels: N_samples
    '''
    try:
        df = pd.read_csv(file_path)  
        if df.empty: 
            logger.info(f"Empty file: {file_path}")
            return [], []
        data = df.iloc[:, :-1].squeeze(axis=1) 
        labels = df.iloc[:, -1] 
       
        return data, labels
    except Exception as e:
        logger.info(f"Error loading file {file_path}: {e}")
        return [], []


def load_and_split_data(file_path, logger):
    '''
    https://github.com/jinnnju/PaAno/blob/main/utils/data_preprocess.py
    '''

    try:
        data, labels = load_data(file_path, logger)
        if len(data) == 0 or len(labels) == 0:  
            logger.info(f"Empty data or labels for file: {file_path}")
            return [], [], [], [], [], []

    
        file_name_parts = file_path.split('/')[-1].split('_')
        train_end_part = [file_name_parts[i + 1] for i, part in enumerate(file_name_parts) if part == 'tr']
       

        if train_end_part and len(train_end_part[0]) > 1:
            train_end = int(train_end_part[0])
            train_data = data[:train_end].to_numpy(copy=True)
            train_labels = labels[:train_end].to_numpy(copy=True)
            train_idxs = np.arange(len(train_labels))
            test_data = data[train_end:].to_numpy(copy=True)
            test_labels = labels[train_end:].to_numpy(copy=True)
            test_idxs = np.arange(len(test_labels))
        else:
            logger.info(f"Invalid file format or missing 'tr_' in: {file_path}")
            return [], [], [], [], [], []

        return train_data, train_labels, train_idxs, test_data, test_labels, test_idxs
    except IsADirectoryError:
        logger.info(f"Skipped directory: {file_path}")
        return [], [], [], [], [], []
    except ValueError as e:
        logger.info(f"Error processing file {file_path}: {e}")
        return [], [], [], [], [], []


class TSDataset(Dataset):
    """
    返回 dict: {'feature': tensor, 'label': tensor, 'id': int}
    支持 train/test 两种模式
    """
    def __init__(
        self,
        data,
        labels,
        indices,
        seq_len,
        logger,
        stride=1,
        pred_len=0,
        to_gpu=False,
        normalize=True,
        means=None,
        stds=None,
        eps=1e-7,
        device="cpu",
    ):
        """
        Args:
            data: np.ndarray, shape (N, C) 或 (N,) 单变量
            labels: np.ndarray, shape (N,)
            indices: np.ndarray, shape (N,)
            normalize: bool, 是否做 z-score 标准化
            means: np.ndarray, shape(C, )
            stds: np.ndarray, shape(C, )
            to_gpu: bool, 是否放在GPU上
            logger: logger类
        """
        self.data = np.asarray(data)
        if self.data.ndim == 1:
            self.data = self.data[:, None]
        elif self.data.ndim != 2:
            raise ValueError(f"data must have shape (N,) or (N, C), got {self.data.shape}")
        self.labels = labels
        self.indices = indices
        self.seq_len = seq_len
        if seq_len >= len(self.data):
            raise ValueError(f"seq_len ({seq_len}) must be less than data length ({len(self.data)})")
        self.stride = stride
        self.pred_len = int(pred_len)
        if self.pred_len < 0:
            raise ValueError(f"pred_len must be >= 0, got {self.pred_len}")
        self.logger = logger
        self.to_gpu = to_gpu
        self.normalize = normalize
        self.device = device
        if self.normalize:
            self.means = means
            self.stds = np.asarray(stds).copy()
            self.stds[self.stds == 0] = 1
            self.eps = eps

        # 标准化
        if self.normalize:
            self.data = (self.data-self.means) / (self.stds + self.eps)

        # to gpu
        if self.to_gpu:
            self.device = get_device("cuda")
        else:
            self.device = "cpu"
        self.data = torch.from_numpy(self.data).type(torch.float).to(self.device)
        self.labels = torch.from_numpy(self.labels).type(torch.long).to(self.device)
        self.indices = torch.from_numpy(self.indices).type(torch.long).to(self.device)

        # windows
        self.num_windows = (len(self.data) - self.seq_len - self.pred_len) // self.stride + 1
        if self.num_windows <= 0:
            raise ValueError(
                f"seq_len ({self.seq_len}) + pred_len ({self.pred_len}) must be less than or equal to "
                f"data length ({len(self.data)})"
            )

    def __len__(self):
        return self.num_windows
    
    def __getitem__(self, idx):
        
        s_begin = idx * self.stride
        s_end = s_begin + self.seq_len
        p_begin = s_end
        p_end = p_begin + self.pred_len

        feature = self.data[s_begin: s_end]
        label = self.labels[s_begin: s_end]
        indices = self.indices[s_begin: s_end]
        predict_target = self.data[p_begin: p_end]
        predict_label = self.labels[p_begin: p_end]
        predict_indices = self.indices[p_begin: p_end]

        return {
            'feature': feature,
            'label': label,
            'id': indices,
            'predict_target': predict_target,
            'predict_label': predict_label,
            'predict_indices': predict_indices
        }
    
    def _inverse_transform(self, data):
        if self.normalize:
            return data*(self.stds + self.eps) + self.means
