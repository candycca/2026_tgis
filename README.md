# 基於ConvLSTM之颱風洪水預測研究

以歷史颱風事件的**時序降雨**與**地形靜態特徵**，用 ConvLSTM + CNN 雙分支模型預測未來 3 小時的**淹水深度增量**。


- 輸入：過去 6 小時觀測雨量 + 未來 3 小時預報雨量（共 9 幀）、當下淹水深度、4 通道靜態地理特徵
- 輸出：t+1 / t+2 / t+3 三個時刻的淹水深度變化量（公尺，可正可負）
- 資料範圍：13 場颱風事件（2001 桃芝 ～ 2023 杜蘇芮），TWD97 / EPSG:3826，40 m 網格
- 研究區域：雲林縣舊虎尾溪與牛挑灣溪流域(yl_SW)

---

## 1. 環境安裝

需要 Python 3.10+ 與 conda

```bash
# 建立環境
conda create -n flood python=3.10
conda activate flood
pip install -r requirements.txt
```

若有 NVIDIA GPU，請依 CUDA 版本另行安裝對應的 PyTorch

---

## 2. 準備資料集
使用者可以使用我們製作的資料集也可以自行製作資料集

### 2.1. 下載資料集
資料集：**[下載](https://drive.google.com/drive/folders/1-PKRZJ9D_od5s7HH117SC1DAwFpjrOoM?usp=share_link)**

安裝完後請將資料集(dataset)按照檔案架構放入專案中即可 
### 2.2. 自行製作資料集
#### 步驟0 : 下載原始檔
請先把原始檔按下列位置擺好：

| 路徑 | 內容 | 來源 |
| --- | --- | --- |
| `raw_data/dynamic/typhoon_hourly_rain_up_to_2023_OK.xlsx` | 各颱風逐時雨量，一個事件一個工作表（表名如 `2009_莫拉克`） |
| `raw_data/dynamic/CWA_rain_targets_20251126_2323.csv` | 中央氣象署測站經緯度對照表 |
| `raw_data/dynamic/raw_flood_data/20/`, `21/`, … | 各事件的淹水模擬 `dm1d*.asc`、`dm1maxd0.asc` |yl_SW雲林縣舊虎尾溪與牛挑灣溪流域區域的模擬資料
| `raw_data/static/yl_dem/*.grd` | 雲林 DEM 圖磚（含對應 `.hdr`） | [2025年版全臺灣20公尺網格數值地形模型DTM資料](https://data.gov.tw/dataset/176927)
| `raw_data/static/raw_LU.tif` | 土地利用分類圖（EPSG:32651） |[Sentinel-2 10-Meter Land Use/Land Cover](https://livingatlas.arcgis.com/landcover/)


事件編號的對照關係（資料夾 `20`→`t3`、`t3`→`2005_海棠`）以及**訓練／驗證切分**都定義在 [raw_data/config.py](raw_data/config.py) 的 `FLOOD_FOLDER_MAPPING`、`ID_TO_NAME_MAPPING`、`train_test_split`

#### 步驟 1：動態資料前處理

```bash
cd [專案所在路徑]
python raw_data/data_preprocess_dynamic.py
```

主要工作內容：

1. **淹水資料轉換**：`.asc` 前 6 行存成 `metadata.txt`（網格範圍基準），其餘轉為 `dm1dXXXX.csv`
2. **雨量資料轉換**：讀 Excel 各工作表，用 IDW（反距離平方加權）把測站點雨量內插成網格，逐時輸出 `事件名_XXXX.csv`

產出落在 `dataset/train_data/tX/` 與 `dataset/val_data/tX/`。

### 步驟 2：靜態資料前處理

```bash
cd [專案所在路徑]
python raw_data/data_preprocess_static.py
```

**必須在步驟 1 之後跑** — 它會從 `dataset/train_data/` 第一個事件的 `flood/metadata.txt` 取得基準網格範圍與有效遮罩，再產生：

- `dem.tif` — DEM 圖磚鑲嵌 + 重採樣至 40 m + 裁切對齊
- `slope.tif` — 由 DEM 以 WhiteboxTools 計算坡度
- `manning_n.tif` — 土地利用重投影至 EPSG:3826，再依類別查表轉曼寧係數
- `flood_cluster.npy` / `flood_cluster_freq.npy` — 呼叫 [cluster_flood.py](raw_data/cluster_flood.py)，按照淹水頻率對訓練集全部事件的網格做 KMeans（k=2）分群

最後三張 tif 會統一套上動態資料的遮罩，確保與淹水網格逐格對位。全部輸出至 `dataset/static_data/`。

> 分群步驟要讀完所有事件的逐時 CSV，結果快取在 `dataset/static_data/flood_cache/`。若有修改特徵定義請先刪掉這個快取。

---

## 3. 訓練

資料集備妥後即可開始訓練

```bash
cd [專案所在路徑]
python train_v2.py
```

超參數以及資料集路徑全部集中在 [config.py](config.py)，訓練腳本不吃命令列參數。常調參數如下的：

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

訓練中每個 epoch 會輸出 Loss / MAE / RMSE（含全部計算與只算淹水區的），存最佳模型，並畫出驗證比較圖。

---
## 4. 測試

```bash
# 預設：用 best_model.pth 跑 val_data
cd [專案所在路徑]
python test_v2.py

# 指定測試資料夾、輸出資料夾與 checkpoint(model path)
python test_v2.py --test_dir dataset/val_data
                  --checkpoint checkpoints/best_model.pth
                  --output_dir visualizations/test
```

輸出每個樣本的「預測 vs 真實」對照圖，與彙總指標 `test.json`（MAE、RMSE、Flood MAE、Flood RMSE，單位公尺）。

---

## 5. 檔案架構

```
data_preprocess/
│
├── raw_data/                       【原始資料與前處理腳本】
│   ├── dynamic/                    原始動態輸入（人工放置）
│   │   ├── typhoon_hourly_rain_up_to_2023_OK.xlsx   逐時測站雨量
│   │   ├── CWA_rain_targets_*.csv                   測站座標表
│   │   └── raw_flood_data/20|21|…/                  各事件淹水模擬 .asc
│   ├── static/                     原始靜態輸入（人工放置）
│   │   ├── yl_dem/*.grd                             雲林 DEM 圖磚
│   │   └── raw_LU.tif                               土地利用分類圖
│   ├── config.py                   前處理設定：輸入輸出資料夾路徑、事件編號對照、訓練/驗證切分
│   ├── data_preprocess_dynamic.py  步驟 1：淹水 asc→csv、雨量 IDW 內插
│   ├── data_preprocess_static.py   步驟 2：DEM / 坡度 / 曼寧係數 + 對齊遮罩
│   └── cluster_flood.py            常淹水網格分群（被步驟 2 呼叫，也可單獨執行）
│
├── dataset/                        【前處理產出 — 模型實際讀取的資料】
│   ├── train_data/tX/              訓練事件（t1,t2,t3,t5,t6,t7,t9,t10,t12,t13）
│   │   ├── rain/                   事件名_XXXX.csv 逐時雨量網格 + rain_max.csv
│   │   └── flood/                  dm1dXXXX.csv 逐時累積淹水深度
│   │                               + dm1maxd0.csv（最大值）+ metadata.txt（網格基準）
│   ├── val_data/tX/                驗證事件（t4, t8, t11），結構同上
│   └── static_data/                全區共用的靜態特徵
│       ├── dem.tif  slope.tif  manning_n.tif        3 個連續地理通道
│       ├── flood_cluster.npy                        常淹水二值圖（第 4 通道）
│       ├── flood_cluster_freq.npy                   淹水頻率圖
│       └── flood_cache/                             分群特徵快取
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

## 6. 資料流與模型
### 6.1 一組訓練樣本怎麼構成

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

- `mask` 標記有效格（原始值 > −999），損失與指標只在有效格上計算。

### 6.2 模型架構 HydroNetDualBranch

![模型架構](src/model.png)

- **動態輸入**：9 個時間步（過去 6 小時觀測 + 未來 3 小時預報），每步 2 通道（降雨量 + 當前淹水深度）
- **靜態輸入**：4 個地理特徵通道（DEM、坡度、分群地圖、Manning 係數）

- **輸出**：未來 3 個時間步的淹水變化量地圖



### 6.3 損失函數
#### `flood_diff_loss`（加權 MSE )
**強度權重：**

$$w_\text{intensity}(y) = 1 + \log(1 + 10|y|)$$

**像素權重（淹水區放大）：**

$$w(y) = 1 + (\lambda_f - 1) \cdot \mathbf{1}[|y| > \tau] \cdot w_\text{intensity}(y)$$

**主損失（加權 MSE，限有效遮罩內）：**

$$\mathcal{L}_\text{flood} = \frac{\sum_i (\hat{y}_i - y_i)^2 \cdot m_i \cdot w(y_i)}{\sum_i m_i \cdot w(y_i)}$$

**防止乾燥區域預測極值：**

$$\mathcal{L}_\text{zero} = \frac{\sum_i (\hat{y}_i - y_i)^2 \cdot m_i \cdot \mathbf{1}[|y_i| \leq \tau]}{\sum_i m_i \cdot \mathbf{1}[|y_i| \leq \tau]}$$

**總損失：**

$$\mathcal{L} = \mathcal{L}_\text{flood} + \lambda_z \cdot \mathcal{L}_\text{zero}$$


| 參數 | 值 | 說明 |
|------|----|------|
| $\tau$ | 0.005 × 10 = 0.05 | 淹水判定閾值（訓練空間） |
| $\lambda_f$ | 100.0 | 淹水區域權重倍數 |
| $\lambda_z$ | 20.0 | 零值懲罰係數 |




