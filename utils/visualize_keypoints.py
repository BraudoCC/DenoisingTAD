"""
可视化诊断分析：在7个诊断维度上定位关键片段，生成 fine / medium / coarse 三张图。
每张图纵向排列14个子图（7个案例 × 2行：原始值+重构值 / 异常分数）。
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
# 仅在非 notebook 环境设置 Agg 后端，避免覆盖 %matplotlib inline
if 'inline' not in matplotlib.get_backend():
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── 中文字体 ────────────────────────────────────────────────────────
_ZH_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if os.path.exists(_ZH_FONT_PATH):
    fm.fontManager.addfont(_ZH_FONT_PATH)
    matplotlib.rcParams['font.family'] = 'Noto Sans CJK JP'
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 常量 ────────────────────────────────────────────────────────────
CONTEXT_RATIOS = [0.5, 2.0, 5.0]
CONTEXT_TAGS  = ['fine', 'medium', 'coarse']
VUS_WINDOW    = 100

RED   = '#D62728'   # 异常
BLUE  = '#1F77B4'   # 正常
ORANGE = '#FF7F0E'  # 边界偏移

# ══════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════

def _range_convert(binary_arr):
    arr = np.asarray(binary_arr).astype(int)
    segs, i, n = [], 0, len(arr)
    while i < n:
        while i < n and arr[i] == 0: i += 1
        if i >= n: break
        j = i
        while j < n and arr[j] != 0: j += 1
        segs.append((i, j - 1))
        i = j
    return segs

def _extend_positive_range(label, window=5):
    label = np.asarray(label).astype(int)
    out = label.copy().astype(float)
    segs = _range_convert(label)
    n = len(out)
    for s, e in segs:
        x1 = np.arange(e, min(e + window // 2, n))
        out[x1] += np.sqrt(1 - (x1 - e) / max(window, 1))
        x2 = np.arange(max(s - window // 2, 0), s)
        out[x2] += np.sqrt(1 - (s - x2) / max(window, 1))
    return np.minimum(np.ones(n), out)

def _compute_vus_soft_label(label, sliding_window):
    label = np.asarray(label).astype(int)
    max_window = 2 * sliding_window
    soft = np.zeros_like(label, dtype=float)
    for w in range(max_window + 1):
        soft += _extend_positive_range(label, window=w)
    return soft / (max_window + 1)

def _percentile_of_value(values, x):
    return float(np.mean(np.asarray(values) <= x))

def _distance_to_anomaly(label):
    label = np.asarray(label).astype(int)
    n = len(label)
    anom_idx = np.where(label == 1)[0]
    if len(anom_idx) == 0:
        return np.full(n, np.inf)
    all_idx = np.arange(n)
    pos = np.searchsorted(anom_idx, all_idx)
    left = np.full(n, np.inf)
    right = np.full(n, np.inf)
    vl = pos > 0; vr = pos < len(anom_idx)
    left[vl] = all_idx[vl] - anom_idx[pos[vl] - 1]
    right[vr] = anom_idx[pos[vr]] - all_idx[vr]
    return np.minimum(left, right)

def _merge_close_segments(segs, merge_gap=3):
    if not segs: return []
    merged = [segs[0]]
    for s, e in segs[1:]:
        ls, le = merged[-1]
        if s - le - 1 <= merge_gap:
            merged[-1] = (ls, e)
        else:
            merged.append((s, e))
    return merged

def _compute_view_bounds(center_start, center_end, ratio, data_len):
    seg_len = center_end - center_start
    ctx = max(int(seg_len * ratio), 20)
    return max(0, center_start - ctx), min(data_len, center_end + ctx)

def _find_segment(labels, position, center_radius=10):
    pos = position
    if labels[pos] == 1:
        s = pos
        while s > 0 and labels[s - 1] == 1: s -= 1
        e = pos
        while e < len(labels) - 1 and labels[e + 1] == 1: e += 1
        return s, e
    return max(0, pos - center_radius), min(len(labels) - 1, pos + center_radius)

# ══════════════════════════════════════════════════════════════════════
# 7个案例查找器
# ══════════════════════════════════════════════════════════════════════

def _case_score_extremum(df, target_label, agg, name, color):
    """极值点案例：按label筛选后取score极值。"""
    mask = df['y_true'].values == target_label
    if not mask.any(): return None
    sub = df.loc[mask]
    fn = sub['score'].idxmin if agg == 'idxmin' else sub['score'].idxmax
    pos = int(fn())
    labels = df['y_true'].values
    s, e = _find_segment(labels, pos)
    return {'name': name, 'position': pos, 'seg_start': s, 'seg_end': e,
            'score_val': float(df['score'].values[pos]), 'color': color}

def _case_hard_missed(df):
    """遗漏最严重的异常事件。"""
    label = df['y_true'].values.astype(int)
    score = df['score'].values
    events = _range_convert(label)
    if not events: return None
    best = None
    best_miss = -1.0
    for s, e in events:
        ev = score[s:e + 1]
        q90 = float(np.quantile(ev, 0.90))
        mx = float(np.max(ev))
        miss = 0.7 * (1 - _percentile_of_value(score, q90)) + 0.3 * (1 - _percentile_of_value(score, mx))
        if miss > best_miss:
            best_miss = miss
            peak = int(s + np.argmax(ev))
            best = {'name': '遗漏异常事件', 'position': peak, 'seg_start': s, 'seg_end': e,
                    'score_val': float(score[peak]), 'color': RED,
                    'detail': f'遗漏分={best_miss:.3f}'}
    return best

def _case_poor_coverage(df):
    """高分段覆盖最少的异常事件。"""
    label = df['y_true'].values.astype(int)
    score = df['score'].values
    th = np.quantile(score, 0.95)
    events = _range_convert(label)
    if not events: return None
    best = None
    worst_cov = 1.0
    for s, e in events:
        cov = float(np.mean(score[s:e + 1] >= th))
        if cov < worst_cov:
            worst_cov = cov
            peak = int(s + np.argmax(score[s:e + 1]))
            best = {'name': '覆盖不足异常事件', 'position': peak, 'seg_start': s, 'seg_end': e,
                    'score_val': float(score[peak]), 'color': RED,
                    'detail': f'高分段覆盖={cov:.1%}'}
    return best

def _case_severe_fp(df):
    """远离异常的强假阳性片段。"""
    label = df['y_true'].values.astype(int)
    score = df['score'].values
    if not np.any(label == 1): return None
    soft = _compute_vus_soft_label(label, VUS_WINDOW)
    score_rank = pd.Series(score).rank(pct=True).values
    severity = score_rank * (1.0 - soft)
    severity[label == 1] = 0.0
    normal_sev = severity[label == 0]
    if len(normal_sev) == 0 or np.max(normal_sev) < 1e-8: return None
    th = np.quantile(normal_sev, 0.99)
    mask = (label == 0) & (severity >= th)
    segs = _range_convert(mask.astype(int))
    segs = _merge_close_segments(segs, merge_gap=5)
    if not segs: return None
    dist = _distance_to_anomaly(label)
    best = max(segs, key=lambda seg: (
        np.max(severity[seg[0]:seg[1] + 1]) * np.min(dist[seg[0]:seg[1] + 1])
    ))
    s, e = best
    peak = int(s + np.argmax(severity[s:e + 1]))
    d = dist[peak]
    return {'name': '远离异常的强假阳性', 'position': peak, 'seg_start': s, 'seg_end': e,
            'score_val': float(score[peak]), 'color': BLUE,
            'detail': f'距异常={d:.0f}步'}

def _case_boundary_shift(df):
    """峰值在标注段外的边界偏移事件。"""
    label = df['y_true'].values.astype(int)
    score = df['score'].values
    events = _range_convert(label)
    if not events: return None
    n = len(label)
    buf = 2 * VUS_WINDOW
    best = None
    best_shift = -1.0
    for s, e in events:
        ss = max(0, s - buf); ee = min(n - 1, e + buf)
        peak_pos = int(ss + np.argmax(score[ss:ee + 1]))
        if s <= peak_pos <= e: continue
        peak_score = float(score[peak_pos])
        peak_rank = _percentile_of_value(score, peak_score)
        offset = peak_pos - s if peak_pos < s else peak_pos - e
        stype = '提前报警' if peak_pos < s else '延迟报警'
        shift = peak_rank * min(abs(offset) / max(buf, 1), 1.0)
        if shift > best_shift:
            best_shift = shift
            pad = 100
            inspect_s = max(0, min(s, peak_pos) - pad)
            inspect_e = min(n - 1, max(e, peak_pos) + pad)
            best = {'name': '边界偏移事件', 'position': peak_pos,
                    'seg_start': s, 'seg_end': e,
                    'view_start': inspect_s, 'view_end': inspect_e,
                    'score_val': peak_score, 'color': ORANGE,
                    'detail': f'{stype} 偏移={int(abs(offset))}'}
    return best

# ══════════════════════════════════════════════════════════════════════
# 绘图
# ══════════════════════════════════════════════════════════════════════

_CASE_BUILDERS = [
    ('极值点', lambda df: _case_score_extremum(df, 1, 'idxmin', '最易遗漏异常（极值点）', RED)),
    ('极值点', lambda df: _case_score_extremum(df, 0, 'idxmax', '最强假阳性正常点（极值点）', BLUE)),
    ('极值点', lambda df: _case_score_extremum(df, 1, 'idxmax', '最易检出异常（极值点）', RED)),
    ('遗漏事件', _case_hard_missed),
    ('覆盖事件', _case_poor_coverage),
    ('假阳性', _case_severe_fp),
    ('边界偏移', _case_boundary_shift),
]


def visualize_dataset(result_dir, dataset_name, output_dir):
    ds_dir = os.path.join(result_dir, dataset_name)
    scores_path = os.path.join(ds_dir, 'scores.csv')
    recon_path = os.path.join(ds_dir, 'test_recon.csv')
    if not os.path.exists(scores_path) or not os.path.exists(recon_path):
        print(f"  跳过 {dataset_name}: 缺少文件")
        return

    scores_df = pd.read_csv(scores_path)
    recon_df = pd.read_csv(recon_path)
    original = recon_df['original'].values
    reconstructed = recon_df['reconstructed'].values
    scores = recon_df['score'].values

    # 收集7个案例
    cases = []
    for _tag, builder in _CASE_BUILDERS:
        c = builder(scores_df)
        if c is None:
            cases.append(None)
        else:
            # 确保有 view_start/view_end
            if 'view_start' not in c:
                c['view_start'], c['view_end'] = c['seg_start'], c['seg_end']
            cases.append(c)

    os.makedirs(output_dir, exist_ok=True)

    # 3张图：fine / medium / coarse
    N = len(cases)
    ROWS = N * 2
    for ratio, tag in zip(CONTEXT_RATIOS, CONTEXT_TAGS):
        fig, axes = plt.subplots(ROWS, 1, figsize=(22, ROWS * 2.67), sharex=False)

        for idx, case in enumerate(cases):
            ax_val = axes[idx * 2]
            ax_score = axes[idx * 2 + 1]

            if case is None:
                for ax in (ax_val, ax_score):
                    ax.text(0.5, 0.5, '无此类事件', ha='center', va='center',
                            transform=ax.transAxes, fontsize=12, color='gray')
                    ax.set_ylabel(_CASE_BUILDERS[idx][0], fontsize=9)
                continue

            vs, ve = _compute_view_bounds(case['view_start'], case['view_end'], ratio, len(original))
            x = np.arange(vs, ve)

            # 原始值 + 重构值
            ax_val.plot(x, original[vs:ve], color='gray', linewidth=0.6, label='原始值')
            ax_val.plot(x, reconstructed[vs:ve], color='steelblue', linewidth=0.8, label='重构值')
            ax_val.axvspan(case['seg_start'], case['seg_end'], alpha=0.15, color=case['color'])
            ax_val.set_ylabel(case['name'], fontsize=9)
            ax_val.legend(fontsize=8, loc='upper right')
            sv = case['score_val']
            detail = case.get('detail', f'分={sv:.4f}')
            ax_val.set_title(f'{case["name"]}  |  {detail}  |  位置={case["position"]}',
                             fontsize=9, loc='right')

            # 异常分数
            ax_score.plot(x, scores[vs:ve], color=case['color'], linewidth=0.8)
            ax_score.axvspan(case['seg_start'], case['seg_end'], alpha=0.15, color=case['color'])
            ax_score.axhline(y=case['score_val'], color=case['color'], linewidth=1, linestyle='--')
            ax_score.axvline(x=case['position'], color=case['color'], linewidth=1.5, linestyle='--')
            ax_score.set_ylabel('异常分数', fontsize=9)

        fig.suptitle(f'{dataset_name} — 诊断分析（{tag} 上下文）', fontsize=13, fontweight='bold')
        axes[-1].set_xlabel('时间步', fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f'diagnosis_{tag}.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='生成诊断可视化')
    parser.add_argument('--result_dir', type=str, default='baselines/results/PatchTST',
                        help='模型结果目录，如 baselines/results/PatchTST 或 baselines/results/FreMLP')
    parser.add_argument('--dataset', type=str, default=None,
                        help='指定单个数据集名称，不指定则处理结果目录下所有数据集')
    args = parser.parse_args()

    result_dir = args.result_dir
    datasets = [args.dataset] if args.dataset else sorted(
        d for d in os.listdir(result_dir) if os.path.isdir(os.path.join(result_dir, d)))

    for ds_name in datasets:
        print(f"处理 {ds_name}...")
        visualize_dataset(result_dir, ds_name, os.path.join(result_dir, ds_name))

    print(f"完成。共 {len(datasets)} 个数据集。")


if __name__ == '__main__':
    main()
