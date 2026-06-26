# 编码方案：时间序列异常检测训练数据纯净性研究

## 项目结构

```
WSTAD/
├── data_processing/       # 模块1
├── method1_iforest/       # 模块2
├── method2_similarity/    # 模块3
├── result_aggregation/    # 模块4
├── visualization/         # 模块5
├── config.py              # 全局配置
├── run_pipeline.py        # 主调度脚本
├── datasets/              # 数据软链接
├── processed/             # 模块1输出
├── results/               # 模块2/3/4输出
│   ├── method1/
│   ├── method2/
│   └── summary/
└── figures/               # 模块5输出
    ├── per_dataset/
    └── summary/
```

## 数据流总览

```
CSV 文件 ──► [模块1: 数据处理] ──► processed/{dataset}/
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
          [模块2: iForest自检]                  [模块3: 相似度匹配]
          results/method1/{dataset}/           results/method2/{dataset}/
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        ▼
                              [模块4: 结果整理]
                              results/summary/
                                        │
                                        ▼
                              [模块5: 可视化]
                              figures/
```

---

## 模块1：数据处理 (`data_processing/`)

### 功能

加载原始 CSV，完成 train/test 切分与标准化，输出统一的预处理数据，是所有下游模块的数据入口。

### 在全局框架中的角色

**上游依赖**：无（直接读取 `datasets/` 下原始 CSV）

**下游消费者**：模块2、模块3 均从 `processed/` 读取

### 核心输出

| 输出文件 | 内容 |
|----------|------|
| `processed/{dataset}/train.npy` | 标准化后的训练数据 (T_train × C)，C 因数据集而异 |
| `processed/{dataset}/test.npy` | 标准化后的测试数据 (T_test × C) |
| `processed/{dataset}/test_labels.npy` | 测试标签 (T_test,) |
| `processed/{dataset}/stats.json` | 基础统计：n_features, train_len, test_len, mean, std, test_anomaly_ratio, segment_len_mean, train_has_anomalies(bool) |

### 关键处理逻辑

1. 加载 CSV，最后一列为 Label，其余列为特征（列数动态检测）
2. 从文件名解析 `tr_` 后的数字作为 `train_len`（与 `data_loader.py` 的 `load_and_split_data` 逻辑一致）
3. `train = data[:train_len]`, `test = data[train_len:]`（`1st_` 后的数字仅供标识参考，不作切分依据）
4. 基于 training 的 mean/std 对 train + test 做 Z-score 标准化（std=0 的常量维度设为 1 避免除零）
5. 检查 training 部分是否存在 Label=1（如 TAO 数据集的已知情况）
6. 计算 test 异常比例、连续异常片段平均长度等统计量

---

## 模块2：方法一 — iForest 自检 (`method1_iforest/`)

### 功能

在 training set 上训练 Isolation Forest，对 training 自身打分，提取异常分数最高的片段，判断训练数据是否内含异常。

### 在全局框架中的角色

**上游依赖**：模块1（`processed/{dataset}/`）

**下游消费者**：模块4（结果整理）、模块5（可视化）

### 核心输出

| 输出文件 | 内容 |
|----------|------|
| `results/method1/{dataset}/anomaly_scores.npy` | training 每个时间点的异常分数 (T_train,) |
| `results/method1/{dataset}/topk_segments.json` | top-K 高异常分片段列表，每个含 `center_idx`, `start`, `end`, `score`, `dim_contributions`(可选) |

### 关键处理逻辑

1. 读取 `train.npy`，每个时间点的 C 维向量（C = n_features）作为 iForest 输入
2. `IsolationForest(contamination='auto', random_state=42)` 训练 + 评分
3. 使用 `score_samples` 取负值作为异常分数（越高越异常）
4. 选取 top-10 异常分最高点，以 `segment_len_mean`（来自 stats.json）为窗口半径展开为片段
5. 相邻片段合并去重（窗口重叠 > 50% 时合并）
6. 可选：通过逐维度独立训练 iForest 得到各维度贡献度

---

## 模块3：方法二 — 跨序列相似度匹配 (`method2_similarity/`)

### 功能

利用 test set 的已知异常 label，将异常分为连续型异常和点异常，分别在 training set 中搜索相似模式。

### 在全局框架中的角色

**上游依赖**：模块1（`processed/{dataset}/`）

**下游消费者**：模块4（结果整理）、模块5（可视化）

### 核心输出

| 输出文件 | 内容 |
|----------|------|
| `results/method2/{dataset}/anomaly_classes.json` | 异常分类结果：`segment_anomalies` 列表、`point_anomalies` 列表 |
| `results/method2/{dataset}/segment_matches.json` | 每个连续异常在 training 中的 top-3 匹配 |
| `results/method2/{dataset}/point_matches.json` | 每个点异常在 training 中的 top-3 匹配 |

### 子模块 3A：异常分类

1. 从 `test_labels.npy` 提取所有 Label=1 的位置
2. 连续 ≥3 个 Label=1 → **连续型异常**（segment anomaly）
3. 孤立点或连续 ≤2 → **点异常**（point anomaly）
4. 输出每个异常的 `(start, end)` 或 `(position,)`

### 子模块 3B：连续型异常匹配

1. 对每个连续型异常片段，取 `test.npy[start:end]` 作为 query
2. 在 `train.npy` 上以相同长度滑动窗口
3. 每个窗口位置计算两种相似度：
   - **DTW 距离**：逐维度计算后取均值
   - **Pearson 相关系数**：query 与窗口各维度相关系数取均值
4. 综合两种得分（DTW↓ + Pearson↑ 归一化后加权）排序，取 top-3

### 子模块 3C：点异常匹配

1. 对每个点异常位置 t，在 test 上取上下文 `[t-w, t+w]`（w 从 stats.json 的 `segment_len_mean` 或默认 15）
2. 对每个维度 d 计算突变得分：`s_d = |x_d[t] - median(x_d[t-w:t+w])| / MAD_d`
3. **跳过 MAD_d = 0 的常量维度**（这些维度不可能产生有意义的突变）
4. 取突变得分 top-m 维度（m = min(5, 有效维度数)）作为"异常维度签名"
5. 在 training 上用同样公式滑窗扫描，匹配得分 = 签名维度的突变得分均值
6. 取 top-3 匹配点（排除窗口重叠的重复匹配）

---

## 模块4：结果整理 (`result_aggregation/`)

### 功能

汇总模块2和模块3的所有结果，生成结构化的纯净性评估表和统计汇总。

### 在全局框架中的角色

**上游依赖**：模块2、模块3

**下游消费者**：模块5（可视化）

### 核心输出

| 输出文件 | 内容 |
|----------|------|
| `results/summary/contamination_report.csv` | 每个数据集的纯净性评估行 |
| `results/summary/global_stats.json` | 跨数据集的汇总统计 |

### contamination_report.csv 字段

| 字段 | 来源 |
|------|------|
| dataset | — |
| domain | 模块1 stats.json |
| n_features | 模块1 stats.json |
| train_len, test_len | 模块1 stats.json |
| train_has_anomalies | 模块1 stats.json（TAO为True，其余待验证） |
| test_anomaly_ratio | 模块1 stats.json |
| m1_topk_mean_score | 模块2（top-K 平均异常分数） |
| m1_suspicious_count | 模块2（人工标注的可疑片段数，初始为 ?） |
| m2a_segment_count | 模块3（连续型异常数量） |
| m2a_top1_similarity_mean | 模块3（连续型 top-1 平均相似度） |
| m2b_point_count | 模块3（点异常数量） |
| m2b_top1_spike_match_mean | 模块3（点异常 top-1 平均突变得分匹配度） |
| overall_judgment | 综合判断：clean / suspected / contaminated |

### 汇总统计（global_stats.json）

- 疑似污染数据集数量与比例
- 按领域分组的污染情况
- 连续异常污染 vs 点异常污染的分布

---

## 模块5：可视化 (`visualization/`)

### 功能

将所有分析结果转化为可视化图表，支持按数据集逐一审查。

### 在全局框架中的角色

**上游依赖**：模块1（原始数据）、模块2、模块3、模块4

**下游消费者**：无（终点模块）

### 核心输出（按数据集）

| 图表 | 内容 |
|------|------|
| `figures/{dataset}/m1_iforest_overview.png` | training 全序异常分数曲线 + top-K 片段高亮 |
| `figures/{dataset}/m1_iforest_detail_{k}.png` | 每个 top-K 片段的各维度细节图 |
| `figures/{dataset}/m2a_segment_match_{i}.png` | 第 i 个 test 连续异常 vs training top-3 匹配 |
| `figures/{dataset}/m2b_point_match_{i}.png` | 第 i 个 test 点异常 vs training top-3 匹配 |
| `figures/summary/contamination_heatmap.png` | 17 数据集 × 各指标的热力图总览 |
| `figures/summary/domain_summary.png` | 按领域分组的污染统计柱状图 |

### 可视化规范

- 维度展示策略：当 n_features ≤ 5 时绘制全部维度，当 n_features > 5 时选取异常贡献最高的 5 个维度（来自模块2的 `dim_contributions` 或模块3的异常维度签名），避免高维数据集全绘导致信息过载
- 异常区域用红色半透明底色高亮
- test-training 对比图采用上下或左右并排布局，共享 y 轴范围
