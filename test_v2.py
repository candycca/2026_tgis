"""
測試腳本：載入訓練好的模型，對指定資料夾執行推論，
儲存所有樣本的視覺化結果，並將指標寫入 test.json。

用法：
    python test.py
    python test.py --test_dir test_data --checkpoint checkpoints/best_model.pth
    python test.py --test_dir val_data  --output_dir visualizations/val_check
"""
import os
import argparse
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from torch.utils.data import DataLoader

from config import CONFIG
from dataset import StochasticRainDataset, get_static_tensor, fit_dynamic_scaler, fit_static_scaler, fit_target_scaler
from model import HydroNetDualBranch
from utils import find_typhoon_data, find_max_data, find_static_data


def save_sample_visualization(pred_m, target_m, mask_np, sample_idx, save_dir):
    """
    儲存單一樣本的預測 vs 真實值比較圖（視覺化樣式與 train_v2.py 一致）。

    pred_m / target_m : numpy [3, 1, H, W]  — 已還原到物理空間（公尺）
    mask_np           : numpy [3, 1, H, W]
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    titles = ['t+1', 't+2', 't+3']

    valid_pred = pred_m[mask_np > 0]
    valid_target = target_m[mask_np > 0]
    if len(valid_pred) > 0 and len(valid_target) > 0:
        all_valid = np.concatenate([valid_pred, valid_target])
        abs_max = max(abs(np.percentile(all_valid, 1)), abs(np.percentile(all_valid, 99)))
        abs_max = max(abs_max, 0.01)
    else:
        abs_max = 0.1
    vmin, vmax = -abs_max, abs_max
    cmap = 'RdBu_r'

    for i in range(3):
        pred_masked = np.ma.masked_where(mask_np[i, 0] == 0, pred_m[i, 0])
        target_masked = np.ma.masked_where(mask_np[i, 0] == 0, target_m[i, 0])

        im1 = axes[0, i].imshow(pred_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0, i].set_title(f'Prediction {titles[i]}')
        axes[0, i].axis('off')
        plt.colorbar(im1, ax=axes[0, i], fraction=0.046, pad=0.04).set_label('m')

        im2 = axes[1, i].imshow(target_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[1, i].set_title(f'Ground Truth {titles[i]}')
        axes[1, i].axis('off')
        plt.colorbar(im2, ax=axes[1, i], fraction=0.046, pad=0.04).set_label('m')

    plt.suptitle(f'Sample {sample_idx + 1}', fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'sample_{sample_idx + 1:04d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _finite_or_empty(arr):
    arr = np.asarray(arr, dtype=np.float32)
    return arr[np.isfinite(arr)]

def run_test(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")

    # ── 資料掃描 ───────────────────────────────────────────────────────────────
    print(f"\n載入測試資料：{args.test_dir}")
    test_sequences = find_typhoon_data(args.test_dir)
    if not test_sequences:
        raise RuntimeError(f"找不到任何有效序列：{args.test_dir}")
    train_data_dir = CONFIG['train_data_dir']
    print(f"\n建立 Scaler（來源：{train_data_dir}）")
    static_files = find_static_data(CONFIG['static_data_dir'])
    max_files = find_max_data(train_data_dir)

    dynamic_scaler = fit_dynamic_scaler(max_files)
    static_scalers = fit_static_scaler(static_files)
    

    # ── Dataset / DataLoader ──────────────────────────────────────────────────
    test_dataset = StochasticRainDataset(
        test_sequences,
        CONFIG,
        dynamic_scaler=dynamic_scaler,
        diff=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG.get('batch_size', 2),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda'),
    )
    static_tensor = get_static_tensor(CONFIG, static_files, static_scalers)
    print(f"測試樣本數: {len(test_dataset)}，批次數: {len(test_loader)}")

    # ── 載入模型 ──────────────────────────────────────────────────────────────
    print(f"\n載入 Checkpoint：{args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = HydroNetDualBranch(
        output_steps=CONFIG.get('output_seq_len', 3),
        static_in_channels=CONFIG.get('static_in', 4),
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  來自 Epoch {checkpoint.get('epoch', '?')}，"
          f"Val Loss {checkpoint.get('val_loss', float('nan')):.6f}")

    # ── 輸出目錄 ──────────────────────────────────────────────────────────────
    vis_dir = args.output_dir
    os.makedirs(vis_dir, exist_ok=True)
    print(f"\n視覺化結果將儲存於：{vis_dir}")

    # ── 推論 ──────────────────────────────────────────────────────────────────
    target_scale = CONFIG.get('target_scale', 1.0)
    raw_flood_threshold = CONFIG.get('flood_threshold', 0.001)

    total_mae = 0.0
    total_flood_mae = 0.0
    total_rmse = 0.0
    total_flood_rmse = 0.0
    
    n_batches = 0
    n_flood_batches = 0
    global_sample_idx = 0
    all_pred = [[] for _ in range(3)]
    all_target = [[] for _ in range(3)]

    with torch.no_grad():
        for batch_idx, (rain_input, flood_target, mask) in enumerate(test_loader):

            rain_input = rain_input.to(device, non_blocking=True)
            flood_target = flood_target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            b = rain_input.size(0)
            static_batch = static_tensor.unsqueeze(0).expand(b, -1, -1, -1).to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                pred = model(rain_input, static_batch)

            pred_phys = pred.detach() / target_scale
            tgt_phys = flood_target.detach() / target_scale

            # ── 指標計算（與 train_v2.py 完全一致）──────────────────────────
            mae = (torch.abs(pred_phys - tgt_phys) * mask).sum() / (mask.sum() + 1e-6)
            rmse = torch.sqrt(((pred_phys - tgt_phys) ** 2 * mask).sum() / (mask.sum() + 1e-6))
            
            total_mae += mae.item()
            total_rmse += rmse.item()
            
            n_batches += 1

            flood_mask = (torch.abs(tgt_phys) > raw_flood_threshold).float() * mask
            if flood_mask.sum() > 0:
                flood_mse = ((pred_phys - tgt_phys) ** 2 * flood_mask).sum() / (flood_mask.sum() + 1e-6)
                flood_rmse = torch.sqrt(flood_mse)
                flood_mae_val = (torch.abs(pred_phys - tgt_phys) * flood_mask).sum() / (flood_mask.sum() + 1e-6)
               

                total_flood_mae += flood_mae_val.item()
                total_flood_rmse += flood_rmse.item()
               
                n_flood_batches += 1

            # ── 視覺化：直接使用已還原到物理空間的值 ─────────────────────────
            pred_m = pred_phys.cpu().numpy()   # [B, 3, 1, H, W]，單位：公尺
            tgt_m = tgt_phys.cpu().numpy()
            mask_np = mask.cpu().numpy()

            for i in range(b):
                save_sample_visualization(pred_m[i], tgt_m[i], mask_np[i], global_sample_idx, vis_dir)
               

            for i in range(3):
                valid = mask_np[:, i, 0, :, :] > 0
                all_pred[i].append(pred_m[:, i, 0, :, :][valid].ravel())
                all_target[i].append(tgt_m[:, i, 0, :, :][valid].ravel())

            print(f"  Batch {batch_idx + 1}/{len(test_loader)} — "
                  f"MAE: {mae.item():.6f} m  RMSE: {rmse.item():.6f} m")

    all_pred = [
        np.concatenate(v) if v else np.array([], dtype=np.float32)
        for v in all_pred
    ]
    all_target = [
        np.concatenate(v) if v else np.array([], dtype=np.float32)
        for v in all_target
    ]

    # ── 平均指標 ──────────────────────────────────────────────────────────────
    avg_mae = total_mae / n_batches
    avg_rmse = total_rmse / n_batches
   
    avg_flood_mae = total_flood_mae / n_flood_batches if n_flood_batches > 0 else float('nan')
    avg_flood_rmse = total_flood_rmse / n_flood_batches if n_flood_batches > 0 else float('nan')
   
    metrics = {
        "test_dir": args.test_dir,
        "checkpoint": args.checkpoint,
        "n_samples": len(test_dataset),
        "n_batches": n_batches,
        "val_mae": avg_mae,
        "val_flood_mae": avg_flood_mae,
        "val_rmse": avg_rmse,
        "val_flood_rmse": avg_flood_rmse,
       
    }

    print("\n" + "=" * 50)
    print("測試結果")
    print("=" * 50)
    print(f"  MAE:        {avg_mae:.6f} m")
    print(f"  Flood MAE:  {avg_flood_mae:.6f} m")
    print(f"  RMSE:       {avg_rmse:.6f} m")
    print(f"  Flood RMSE: {avg_flood_rmse:.6f} m")
    

    json_path = os.path.join(vis_dir, 'test.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n測試結果已寫入：{json_path}")
    print(f"視覺化圖片（共 {global_sample_idx} 張）已儲存於：{vis_dir}")
   

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='洪水預測模型測試腳本')
    parser.add_argument(
        '--test_dir', type=str, default='dataset/val_data',
        help='測試資料根目錄（預設：dataset/val_data）',
    )
    parser.add_argument(
        '--checkpoint', type=str, default='checkpoints/best_model.pth',
        help='模型 Checkpoint 路徑（預設：checkpoints/best_model.pth）',
    )
   
    parser.add_argument(
        '--output_dir', type=str, default='visualizations/test',
        help='視覺化與 test.json 的輸出目錄（預設：visualizations/test）',
    )
    args = parser.parse_args()
    run_test(args)
