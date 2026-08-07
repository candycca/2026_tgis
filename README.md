# 雲林淹水預測模型（HydroNet Dual-Branch）

以歷史颱風事件的**時序降雨**與**地形靜態特徵**，用 ConvLSTM + CNN 雙分支模型預測未來 3 小時的**淹水深度增量**。


- 輸入：過去 6 小時觀測雨量 + 未來 3 小時預報雨量（共 9 幀）、當下淹水深度、4 通道靜態地理特徵
- 輸出：t+1 / t+2 / t+3 三個時刻的淹水深度變化量（公尺，可正可負）
- 資料範圍：13 場颱風事件（2001 桃芝 ～ 2023 杜蘇芮），TWD97 / EPSG:3826，40 m 網格
- 研究區域：雲林縣舊虎尾溪與牛挑灣溪流域(yl_SW)

---

## 1. 環境安裝

需要 Python 3.10+ 與 conda（GDAL、rasterio 用 pip 裝常會失敗，建議走 conda-forge）。

```bash
# 建立環境
conda create -n flood python=3.10
conda activate flood

# 地理套件走 conda-forge（重要）
conda install -c conda-forge gdal=3.12 rasterio pyproj

# 其餘套件
pip install -r requirements.txt
```

若有 NVIDIA GPU，請依 CUDA 版本另行安裝對應的 PyTorch（`requirements.txt` 內的 `torch==2.2.2` 為 CPU/通用版）。訓練 batch_size=2 約需 4.5 GB VRAM。

---

## 2. 完整實驗流程

四個步驟必須**照順序**執行，且**一律在專案根目錄下指令**（所有路徑皆為相對根目錄）。

### 步驟 0：放置原始資料

前處理腳本不會自己下載資料，請先把原始檔按下列位置擺好：

| 路徑 | 內容 |
| --- | --- |
| `raw_data/dynamic/typhoon_hourly_rain_up_to_2023_OK.xlsx` | 各颱風逐時雨量，一個事件一個工作表（表名如 `2009_莫拉克`） |
| `raw_data/dynamic/CWA_rain_targets_20251126_2323.csv` | 中央氣象署測站經緯度對照表 |
| `raw_data/dynamic/raw_flood_data/20/`, `21/`, … | 各事件的淹水模擬 `dm1d*.asc`、`dm1maxd0.asc` |
| `raw_data/static/yl_dem/*.grd` | 雲林 DEM 圖磚（含對應 `.hdr`） |
| `raw_data/static/raw_LU.tif` | 土地利用分類圖（EPSG:32651） |

事件編號的對照關係（資料夾 `20`→`t3`、`t3`→`2005_海棠`）以及**訓練／驗證切分**都定義在 [raw_data/config.py](raw_data/config.py) 的 `FLOOD_FOLDER_MAPPING`、`ID_TO_NAME_MAPPING`、`train_test_split`。要換切分方式改這裡。

### 步驟 1：動態資料前處理

```bash
python raw_data/data_preprocess_dynamic.py
```

做兩件事：

1. **淹水**：`.asc` 前 6 行存成 `metadata.txt`（網格範圍基準），其餘轉為 `dm1dXXXX.csv`
2. **雨量**：讀 Excel 各工作表，用 IDW（反距離平方加權）把測站點雨量內插成網格，逐時輸出 `事件名_XXXX.csv`

產出落在 `dataset/train_data/tX/` 與 `dataset/val_data/tX/`。

### 步驟 2：靜態資料前處理

```bash
python raw_data/data_preprocess_static.py
```

**必須在步驟 1 之後跑** — 它會從 `dataset/train_data/` 第一個事件的 `flood/metadata.txt` 取得基準網格範圍與有效遮罩，再產生：

- `dem.tif` — DEM 圖磚鑲嵌 + 重採樣至 40 m + 裁切對齊
- `slope.tif` — 由 DEM 以 WhiteboxTools 計算坡度
- `manning_n.tif` — 土地利用重投影至 EPSG:3826，再依類別查表轉曼寧係數
- `flood_cluster.npy` / `flood_cluster_freq.npy` — 呼叫 [cluster_flood.py](raw_data/cluster_flood.py)，對訓練集全部事件的網格做 KMeans（k=2）分群，跨事件投票出「常淹水網格」二值圖

最後三張 tif 會統一套上動態資料的遮罩，確保與淹水網格逐格對位。全部輸出至 `dataset/static_data/`。

> 分群步驟要讀完所有事件的逐時 CSV（約 8 分鐘），結果快取在 `dataset/static_data/flood_cache/`。改了特徵定義請先刪掉這個資料夾。

### 步驟 3：訓練

```bash
python train_v2.py
```

超參數全部集中在 [config.py](config.py)，訓練腳本不吃命令列參數。常調的：

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `batch_size` | 2 | 一個 batch 約 4.5 GB VRAM |
| `accumulation_steps` | 4 | 梯度累積，等效 batch = 2×4 = 8 |
| `learning_rate` | 1e-4 | AdamW，搭配 ReduceLROnPlateau |
| `num_epochs` | 40 | |
| `early_stopping_patience` | 10 | 驗證損失連續 10 epoch 未改善即停 |
| `target_scale` | 10.0 | 目標值放大倍率，讓小量級的增量好學 |
| `flood_weight` | 100.0 | 損失中淹水區的權重倍數 |
| `flood_threshold` | 0.005 | 判定「有淹水變化」的門檻（公尺） |

訓練中每個 epoch 會輸出 Loss / MAE / RMSE（含只算淹水區的版本），存最佳模型，並畫出驗證比較圖。

### 步驟 4：測試

```bash
# 預設：用 best_model.pth 跑 val_data
python test_v2.py

# 指定資料夾與 checkpoint
python test_v2.py --test_dir dataset/val_data \
                  --checkpoint checkpoints/best_model.pth \
                  --output_dir visualizations/test
```

輸出每個樣本的「預測 vs 真實」對照圖，與彙總指標 `test.json`（MAE、RMSE、Flood MAE、Flood RMSE，單位公尺）。

---

## 3. 檔案架構

```
data_preprocess/
│
├── raw_data/                       【原始資料與前處理腳本】
│   ├── dynamic/                    原始動態輸入（人工放置，不進版控）
│   │   ├── typhoon_hourly_rain_up_to_2023_OK.xlsx   逐時測站雨量
│   │   ├── CWA_rain_targets_*.csv                   測站座標表
│   │   └── raw_flood_data/20|21|…/                  各事件淹水模擬 .asc
│   ├── static/                     原始靜態輸入（人工放置，不進版控）
│   │   ├── yl_dem/*.grd                             雲林 DEM 圖磚
│   │   └── raw_LU.tif                               土地利用分類圖
│   ├── config.py                   前處理設定：路徑、事件編號對照、訓練/驗證切分
│   ├── data_preprocess_dynamic.py  步驟 1：淹水 asc→csv、雨量 IDW 內插
│   ├── data_preprocess_static.py   步驟 2：DEM / 坡度 / 曼寧係數 + 對齊遮罩
│   └── cluster_flood.py            常淹水網格分群（被步驟 2 呼叫，也可單獨執行）
│
├── dataset/                        【前處理產出 — 模型實際讀取的資料，不進版控】
│   ├── train_data/tX/              訓練事件（t1,t2,t3,t5,t6,t7,t9,t10,t12,t13）
│   │   ├── rain/                   事件名_XXXX.csv 逐時雨量網格 + rain_max.csv
│   │   └── flood/                  dm1dXXXX.csv 逐時累積淹水深度
│   │                               + dm1maxd0.csv（最大值）+ metadata.txt（網格基準）
│   ├── val_data/tX/                驗證事件（t4, t8, t11），結構同上
│   └── static_data/                全區共用的靜態特徵
│       ├── dem.tif  slope.tif  manning_n.tif        3 個連續地理通道
│       ├── flood_cluster.npy                        常淹水二值圖（第 4 通道）
│       ├── flood_cluster_freq.npy                   淹水頻率圖（分析用，不進模型）
│       └── flood_cache/                             分群特徵快取，可安全刪除
│
├── config.py                       【模型與訓練超參數】路徑、序列長度、batch、學習率、損失權重
├── dataset.py                      【資料管線】Dataset、MinMax scaler、預報擾動、padding
├── model.py                        【模型定義】ConvLSTMCell / SEBlock / HydroNetDualBranch
├── utils.py                        【共用工具】序列掃描、加權損失函數、視覺化
├── train_v2.py                     【訓練進入點】
├── test_v2.py                      【測試進入點】
│
├── checkpoints/                    【訓練產出，不進版控】
│   ├── best_model.pth              驗證損失最佳的權重
│   ├── checkpoint_epoch_N.pth      每 10 epoch 的定期存檔
│   ├── training_history.json       逐 epoch 的 loss / 指標 / 學習率
│   └── training_curves.png         訓練曲線圖
│
├── visualizations/                 【圖表產出，不進版控】
│   ├── validation/                 訓練途中每 epoch 的驗證對照圖
│   ├── test/                       test_v2.py 的逐樣本對照圖 + test.json
│   └── dataset_test/               前處理階段的檢查圖（分群圖等）
│
└── requirements.txt
```

`dataset/`、`raw_data/dynamic/`、`raw_data/static/`、`checkpoints/`、`visualizations/` 皆已列入 `.gitignore` — 體積大且可由腳本重新產生。

---

## 4. 資料流與模型

### 一組訓練樣本怎麼構成

`find_typhoon_data()` 以每個時刻 t 為中心，掃出**同時滿足**下列條件的序列（缺一幀就跳過）：

```
雨量  t-5 t-4 t-3 t-2 t-1 t  │ t+1 t+2 t+3      共 9 幀
      └──── 過去觀測 ────┘  └── 未來預報 ──┘
淹水  t  t+1 t+2 t+3                          共 4 幀
```

- **未來 3 幀雨量會被加上隨機擾動**（`_add_forecast_error`）：以高斯平滑產生空間連續的乘性 + 加性誤差場，模擬預報不確定性。訓練與測試都會加。
- 雨量做 `log1p` 後 MinMax 正規化；scaler 由**訓練集**的 `rain_max.csv` 擬合，測試時沿用同一組。
- **預測目標是增量不是絕對深度**：`target[t+i] = (flood[t+i] − flood[t+i−1]) × target_scale`。
- 動態輸入為 2 通道：`[正規化雨量, 當下淹水深度 flood_t]`，形狀 `[9, 2, H, W]`。
- 所有網格右下補零至 8 的倍數（`pad_multiple`，因為 encoder 有 3 層 MaxPool）。
- `mask` 標記有效格（原始值 > −999），損失與指標只在有效格上計算。

### 模型結構

```
雨量時序 [B,9,2,H,W] ─→ 3 層 (Conv→InstanceNorm→LeakyReLU→ConvLSTM→MaxPool) ─┐
                                                        取最後 3 個時間步     │
                                                                    [B,64,H/8,W/8]
                                                                              ├─→ concat
靜態特徵 [B,4,H,W] ───→ 3 層 (Conv→LeakyReLU→MaxPool) → InstanceNorm ────────┘  [B,128,…]
                                                                                    │
                                        SEBlock 通道重校準 → 1×1 Conv 融合 → [B,64,…]
                                                                                    │
                                    3 層 ResizeConvBlock（上採樣，避免棋盤格） → Conv
                                                                                    │
                                                              輸出 [B,3,1,H,W] 增量
```

靜態特徵 4 通道依序為 `dem` / `manning_n` / `slope`（`glob` 掃 `dataset/static_data/*.tif`）+ `flood_cluster`。

### 損失函數

`flood_diff_loss()` 是遮罩加權 MSE，兩個設計重點：

1. **淹水區加權**：`|target| > threshold` 的格點權重提升為 `1 + (flood_weight−1) × (1 + log1p(|target|×10))`。用 `log1p` 而非線性放大，保留「深水比淺水重要」但避免梯度爆炸。
2. **零區懲罰**：對 `|target| ≤ threshold` 的格點額外算一項 MSE（`zero_weight`），防止模型為了衝高加權區分數而在小區域亂噴極值。

---

## 5. 常見問題

**改了訓練／驗證切分之後**
`raw_data/config.py` 的 `train_test_split` 改動後，步驟 1、2 都要重跑（分群只用訓練集，切分變了分群結果也會變），並刪除 `dataset/static_data/flood_cache/`。
