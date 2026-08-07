"""
全訓練集淹水網格分群

以訓練集全部事件的所有網格為輸入，找出「淹水頻率高」的網格。

輸出（dataset/static）：
  flood_cluster.npy  (635,770) int8    0/1，NODATA = -1
  flood_cluster_freq.npy    (635,770) float32 0~1，NODATA = -1

用法：python raw_data/cluster_flood.py
"""

import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

import config


NODATA_THRESHOLD = -999.0
BATCH_SIZE = 10000
FREQ_THRESHOLD = 0.5      # freq >= 0.5 -> 至少一半事件會淹（0.8 = 8/10）

TRAIN_DATA_DIR = config.OUTPUT_DIR_TRAIN
OUTPUT_DIR = config.OUTPUT_DIR_STATIC
VIS_DIR = config.DATA_VIS_DIR
CACHE_DIR = os.path.join(OUTPUT_DIR, 'flood_cache')

# 4 個特徵全部在單一事件內部完成正規化，因此不受該事件的降雨規模、記錄長度、
FEATURE_NAMES = [
    'wet_rank',      # 有水時間比例在該事件內的百分位
    'depth_rank',    # 最大水深在該事件內的百分位
    'depth_ratio',   # 最大水深 / 該事件 P99.9 水深（相對振幅）
    'recession',     # (max - final) / max（積水滯留 vs 過水）
]


def natural_key(path):
    name = os.path.basename(path)
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', name)]


def list_events():
    """train_data 底下的事件目錄（.DS_Store 這類非目錄項目會被濾掉）。"""
    return sorted(
        (e for e in os.listdir(TRAIN_DATA_DIR)
         if os.path.isdir(os.path.join(TRAIN_DATA_DIR, e))),
        key=natural_key,
    )


def midrank_percentile(values):
    """
    值在自身分佈中的百分位（0~1），同值取中位排名。
    半數以上格點的水深恰為 0，必須 tie-aware 才不會給乾格製造假的排序差異。
    """
    ordered = np.sort(values)
    lo = np.searchsorted(ordered, values, side='left')
    hi = np.searchsorted(ordered, values, side='right')
    return (((lo + hi - 1) / 2.0) / max(values.size - 1, 1)).astype(np.float32)


def compute_event_features(event):
    """讀入單一事件的逐時刻水深，回傳 (feats (N,4), valid_mask, 幀數)。"""
    flood_dir = os.path.join(TRAIN_DATA_DIR, event, 'flood')
    flood_max_path = os.path.join(flood_dir, 'dm1maxd0.csv')
    if not os.path.exists(flood_max_path):
        raise FileNotFoundError(f'找不到 flood max 檔案：{flood_max_path}')

    # dm1maxd0.csv 只用來取有效遮罩；max_depth 一律由時間序列自行取，
    # 才能與 final_depth 出自同一組幀。
    flood_max = pd.read_csv(flood_max_path, header=None).values.astype(np.float32)
    valid_mask = flood_max > NODATA_THRESHOLD

    files = sorted(glob.glob(os.path.join(flood_dir, '*.csv')), key=natural_key)
    files = [p for p in files if os.path.basename(p) != 'dm1maxd0.csv']
    if len(files) < 2:
        raise ValueError(f'{event} 的 flood frame 少於 2 個')

    # 逐幀讀入並只保留有效格，避免整份 (T, H, W) 佔記憶體
    series = np.empty((len(files), int(valid_mask.sum())), dtype=np.float32)
    for i, path in enumerate(files):
        series[i] = pd.read_csv(path, header=None).values.astype(np.float32)[valid_mask]
    np.clip(series, 0.0, None, out=series)

    wet_fraction = (series > 0.0).mean(axis=0).astype(np.float32)
    max_depth = series.max(axis=0)
    is_dry = max_depth <= 0.0

    p999 = float(np.percentile(max_depth, 99.9))
    depth_ratio = (np.clip(max_depth / p999, 0.0, 2.0).astype(np.float32)
                   if p999 > 0 else np.zeros_like(max_depth))

    # 乾格分母為 0，用 where 護欄後顯式設 0
    recession = np.where(is_dry, 0.0,
                         (max_depth - series[-1]) / np.where(is_dry, 1.0, max_depth))

    feats = np.stack([
        midrank_percentile(wet_fraction),
        midrank_percentile(max_depth),
        depth_ratio,
        np.clip(recession, 0.0, 1.0).astype(np.float32),
    ], axis=1).astype(np.float32)

    if not np.isfinite(feats).all():
        raise ValueError(f'{event} 的特徵含 NaN/Inf')
    return feats, valid_mask, len(files)


def load_features(events):
    """回傳 (feats_list, valid_mask)。讀 700 個 CSV 約 8 分鐘，因此結果快取起來。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    feats_list, valid_mask = [], None

    for event in events:
        cache_path = os.path.join(CACHE_DIR, f'{event}.npz')
        feats = mask = None

        if os.path.exists(cache_path):
            data = np.load(cache_path)
            if data['feats'].shape[1] == len(FEATURE_NAMES):
                feats, mask = data['feats'], data['valid_mask']
                #print(f'  {event}: 讀取快取 {feats.shape}')

        if feats is None:
            feats, mask, n_frames = compute_event_features(event)
            np.savez_compressed(cache_path, feats=feats, valid_mask=mask)
            #print(f'  {event}: T={n_frames:3d}  特徵 {feats.shape}  -> 已快取')

        if valid_mask is None:
            valid_mask = mask
        elif not np.array_equal(valid_mask, mask):
            raise ValueError(f'{event} 的有效遮罩與其他事件不一致，無法跨事件對位')
        feats_list.append(feats)

    return feats_list, valid_mask


def scatter_to_grid(values, valid_mask, fill, dtype):
    grid = np.full(valid_mask.shape, fill, dtype=dtype)
    grid[valid_mask] = values
    return grid


def plot_binary_map(cluster_map, n_flood, path):
    img = np.zeros(cluster_map.shape + (4,), dtype=np.float32)
    img[cluster_map == -1] = [0.85, 0.85, 0.85, 1.0]
    img[cluster_map == 0] = [0.97, 0.97, 0.99, 1.0]
    img[cluster_map == 1] = [0.05, 0.30, 0.65, 1.0]

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(img, origin='upper', interpolation='nearest')
    ax.set_title(f'Persistent Flood Cells  (freq >= {FREQ_THRESHOLD}, n={n_flood:,})',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Column (W)')
    ax.set_ylabel('Row (H)')
    ax.legend(handles=[
        mpatches.Patch(color=[0.05, 0.30, 0.65], label='Flood (label 1)'),
        mpatches.Patch(color=[0.97, 0.97, 0.99], label='Non-flood (label 0)'),
        mpatches.Patch(color=[0.85, 0.85, 0.85], label='NODATA'),
    ], loc='lower right', fontsize=9, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    #print(f'  -> {path}')


def plot_freq_map(freq_map, n_events, path):
    cmap = plt.get_cmap('YlGnBu').copy()
    cmap.set_bad(color=[0.85, 0.85, 0.85])

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(np.ma.masked_where(freq_map < 0, freq_map), origin='upper',
                   interpolation='nearest', cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f'Flood Frequency across {n_events} Training Events',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Column (W)')
    ax.set_ylabel('Row (H)')
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label('Fraction of events flooded')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    #print(f'  -> {path}')


def cluster_flood():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)

    events = list_events()
    n_events = len(events)
    #print(f'事件（{n_events}）：{", ".join(events)}')
    #print(f'二值化門檻：freq >= {FREQ_THRESHOLD}')

    #print('\n[1/4] 計算各事件特徵...')
    feats_list, valid_mask = load_features(events)
    n_valid = int(valid_mask.sum())
    #print(f'      有效格：{n_valid:,} / {valid_mask.size:,}')

    #print('\n[2/4] 堆疊並逐欄標準化...')
    X = np.concatenate(feats_list, axis=0)
    # 轉回 float32：StandardScaler 會升成 float64，精度差異足以讓邊界點翻群
    X_scaled = StandardScaler().fit_transform(X).astype(np.float32)
    #print(f'      X: {X.shape}  特徵：{", ".join(FEATURE_NAMES)}')

    #print('\n[3/4] MiniBatchKMeans 分群（k=2）...')
    labels = MiniBatchKMeans(n_clusters=2, n_init=10, random_state=42,
                             batch_size=BATCH_SIZE).fit_predict(X_scaled)
    # KMeans 給哪一群 0 或 1 是隨機的，而 dataset.py 會對這張圖做 clip(0,1)，
    # 不強制對齊的話靜態通道的語意可能整個顛倒
    wet_rank = X[:, FEATURE_NAMES.index('wet_rank')]
    if wet_rank[labels == 0].mean() > wet_rank[labels == 1].mean():
        labels = 1 - labels
        #print('      標籤已對調，使 label 1 = 淹水群')

    #print('        cluster  ' + '  '.join(f'{n:>12s}' for n in FEATURE_NAMES) + '        n')
    '''
    for k in (0, 1):
        m = X[labels == k].mean(axis=0)
        tag = ' (flood)' if k == 1 else ''
        print(f'        {k}{tag:8s} ' + '  '.join(f'{v:12.4f}' for v in m)
              + f'  {int((labels == k).sum()):>9,}')
    '''

    #print(f'\n[4/4] 跨 {n_events} 個事件投票...')
    labels_2d = labels.reshape(n_events, n_valid)
    freq = (labels_2d == 1).mean(axis=0).astype(np.float32)
    final = (freq >= FREQ_THRESHOLD).astype(np.int8)
    n_flood = int(final.sum())
    '''
    for i, event in enumerate(events):
        print(f'        {event:4s} 淹水格 {int((labels_2d[i] == 1).sum()):>8,}')
    print('      freq 分佈：')
    for t in np.linspace(0, 1, n_events + 1):
        print(f'        freq >= {t:.2f}: {int((freq >= t).sum()):>8,}')
    print(f'\n      最終淹水格：{n_flood:,} / {n_valid:,} ({n_flood / n_valid * 100:.2f}%)')
    '''
    cluster_map = scatter_to_grid(final, valid_mask, -1, np.int8)
    freq_map = scatter_to_grid(freq, valid_mask, -1.0, np.float32)
    labels_path = os.path.join(OUTPUT_DIR, 'flood_cluster.npy')
    freq_path = os.path.join(OUTPUT_DIR, 'flood_cluster_freq.npy')
    np.save(labels_path, cluster_map)
    np.save(freq_path, freq_map)

    #plot_binary_map(cluster_map, n_flood, os.path.join(VIS_DIR, 'flood_cluster_map.png'))
    #plot_freq_map(freq_map, n_events, os.path.join(VIS_DIR, 'flood_cluster_freq.png'))

    print(f'  ✅ 成功輸出洪水網格分群資料:')
    print(f'  分群檔案：{labels_path}')
    print(f'  淹水頻率檔案：{freq_path}')

    return labels_path, freq_path


if __name__ == '__main__':
    cluster_flood()
