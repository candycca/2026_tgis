import glob
import os
import sys
import config
import numpy as np
import pandas as pd
import whitebox
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from cluster_flood import cluster_flood
from rasterio.warp import calculate_default_transform, reproject

NODATA_THRESHOLD = -999.0

#==================靜態資料處理函式(DEM,Slope,Manning,cluster)==================
def load_ref_data():
    # ref_dir = os.path.join(config.OUTPUT_DIR, "t1", "flood")
    if len(os.listdir(config.OUTPUT_DIR_TRAIN)) != 0:
        ref_parent_dir = sorted([f for f in os.listdir(config.OUTPUT_DIR_TRAIN) if f.startswith("t") and os.path.isdir(os.path.join(config.OUTPUT_DIR_TRAIN, f))])[0]
        ref_dir = os.path.join(config.OUTPUT_DIR_TRAIN,ref_parent_dir, "flood")  # Use first available flood folder for metadata
        metadata_path = os.path.join(ref_dir, "metadata.txt") 
    else:
        ref_parent_dir = sorted([f for f in os.listdir(config.OUTPUT_DIR_VAL) if f.startswith("t") and os.path.isdir(os.path.join(config.OUTPUT_DIR_VAL, f))])[0]
        ref_dir = os.path.join(config.OUTPUT_DIR_VAL,ref_parent_dir, "flood")  # Use first available flood folder for metadata
        metadata_path = os.path.join(ref_dir, "metadata.txt")
   
    # Dynamically find a reference CSV for mask (avoid hardcoding dm1d0000.csv)
    ref_csv = None
    if os.path.exists(ref_dir):
        # Look for files like dm1d*.csv. Sort ensures we pick 0000 if present, or the first available.
        candidates = sorted([f for f in os.listdir(ref_dir) if f.endswith('.csv') and 'dm1d' in f])
        if candidates:
            print(f"Using extraction mask reference: {candidates[0]}")
            ref_csv = os.path.join(ref_dir, candidates[0])

    if not os.path.exists(metadata_path) or not ref_csv:
        print(f"ERROR: Reference metadata/mask not found in {ref_dir}.")
        print("Please ensure valid flood data exists in inputs.")
        return

    # 1. Load Metadata
    print("Reading Metadata...")
    meta = {}
    with open(metadata_path, 'r') as f:
        for line in f:
            if not line.strip(): continue
            parts = line.split()
            if len(parts) >= 2:
                meta[parts[0]] = float(parts[1])

    ncols = int(meta['ncols'])
    nrows = int(meta['nrows'])
    xll = meta['xllcorner']
    yll = meta['yllcorner']
    cellsize = meta['cellsize']

    xur = xll + ncols * cellsize
    yur = yll + nrows * cellsize
    print(f"Grid TWD97 Bounds: X[{xll:.1f}, {xur:.1f}], Y[{yll:.1f}, {yur:.1f}]")

    # 2. Load Mask
    print("Loading Mask from reference flood data...")
    # Read without header
    ref_df = pd.read_csv(ref_csv, header=None)
    ref_data = ref_df.values.astype(np.float32)
    # Mask True where value is NODATA (or close to it)
    mask = ref_data > NODATA_THRESHOLD
    print(f"  ✅ 成功載入動態洪水資料的mask與meta_data: {ref_csv}")
    

    return meta, mask

def align_data(input_file, output_dir, ref_meta, ref_mask):
    output_file = os.path.join(output_dir, f"{os.path.basename(input_file)}")

    try:
        with rasterio.open(input_file) as src:
            meta = src.meta.copy()
            no_data = src.nodata if src.nodata is not None else np.nan
            src_crs = src.crs if src.crs is not None else "EPSG:3826"
            ref_rows, ref_cols = int(ref_meta['nrows']), int(ref_meta['ncols'])
            ref_cellsize = float(ref_meta['cellsize'])
            ref_xll = float(ref_meta['xllcorner'])
            ref_yll = float(ref_meta['yllcorner'])
            ref_ymax = ref_yll + ref_rows * ref_cellsize
            ref_transform = from_origin(ref_xll, ref_ymax, ref_cellsize, ref_cellsize)
            ref_crs = "EPSG:3826"

            same_shape = src.height == ref_rows and src.width == ref_cols
            same_transform = src.transform.almost_equals(ref_transform)
            same_crs = src_crs == ref_crs

            if not same_shape or not same_transform or not same_crs:
                print(f"  ⚠️  輸入檔案 {input_file} 與基準網格不一致，將進行重採樣。")
                input_data = np.full((ref_rows, ref_cols), no_data, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=input_data,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=src.nodata,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    dst_nodata=no_data,
                    resampling=Resampling.nearest
                )
                print(f"  重採樣後矩陣大小: {input_data.shape[1]} x {input_data.shape[0]}")
                print(f"  重採樣後解析度: {ref_cellsize} x {ref_cellsize}")
            else:
                input_data = src.read(1).astype(np.float32)

            # Mask: > -999 為有效資料 (NODATA_value = -999.999)
            input_data[~ref_mask] = no_data

            meta.update(
                driver="GTiff",
                height=ref_rows,
                width=ref_cols,
                transform=ref_transform,
                crs=ref_crs,
                nodata=no_data,
                dtype=rasterio.float32,
                count=1
            )

        with rasterio.open(output_file, "w", **meta) as dst:
            dst.write(input_data, 1)
        print(f"  ✅ 成功對齊檔案: {os.path.basename(input_file)}")

    except Exception as e:
        print(f"Error processing {input_file}: {e}")

    return output_file

def get_dem(input_dir, output_dir, ref_meta):
    input_files = sorted(glob.glob(os.path.join(input_dir, "*.grd")))
    if not input_files:
        sys.exit("No .grd files found in the input directory.")
        return
    
    output_tif = os.path.join(output_dir, "dem.tif")
    
    # 柵格資料重採樣與鑲嵌
    # 篩選目標區域內的patch，進行鑲嵌合併與重採樣到40m解析度，最後裁剪對其使其左下角的座標對其我們設定檔設定的座標
    ref_rows = int(ref_meta["nrows"])
    ref_cols = int(ref_meta["ncols"])
    cellsize = float(ref_meta["cellsize"])
    xll = float(ref_meta["xllcorner"])
    yll = float(ref_meta["yllcorner"])
    dst_crs = "EPSG:3826"
    dst_transform = from_origin(xll, yll + ref_rows * cellsize, cellsize, cellsize)
    dem = np.full((ref_rows, ref_cols), np.nan, dtype=np.float32)

    for input_file in input_files:
        with rasterio.open(input_file) as src:
            src_crs = src.crs if src.crs is not None else dst_crs
            src_nodata = src.nodata if src.nodata is not None else -999.0
            patch = np.full((ref_rows, ref_cols), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=patch,
                src_transform=src.transform,
                src_crs=src_crs,
                src_nodata=src_nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            valid = np.isfinite(patch)
            dem[valid] = patch[valid]

    meta = {
        "driver": "GTiff",
        "height": ref_rows,
        "width": ref_cols,
        "count": 1,
        "dtype": rasterio.float32,
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": np.nan,
    }

    with rasterio.open(output_tif, "w", **meta) as dst:
        dst.write(dem, 1)
    print(f"  ✅ 成功輸出DEM網格: {output_tif}")


    return output_tif

def get_slope(dem_path, output_dir):
    # 檢查輸入檔案是否存在
    if not os.path.exists(dem_path):
        sys.exit(f"Error: 找不到輸入檔案 {dem_path}")
    # 初始化
    wbt = whitebox.WhiteboxTools()
    wbt.set_working_dir(os.getcwd())
    # 確保輸出資料夾存在（WhiteboxTools 不會自動建立子目錄）
    slope_path = os.path.join(output_dir, "slope.tif")
    
    result = wbt.slope(dem_path, slope_path)
    if result != 0:
        sys.exit(f"Error: 無法計算坡度，請檢查 DEM 檔案是否正確。詳細錯誤訊息")
    else:
        print(f"  ✅ 成功輸出坡度網格: {slope_path}")

    return slope_path

def load_land_use(input_file):
    src_path = input_file
    dst_path = os.path.join(os.path.dirname(input_file), "LU_resampled.tif")
    #將原本的坐標系統EPSG:32651，轉換成目標座標系統 EPSG:3826
    dst_crs = "EPSG:3826"
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            src.width,
            src.height,
            *src.bounds
        )

        meta = src.meta.copy()
        meta.update({
            "crs": dst_crs,
            "transform": transform,
            "width": width,
            "height": height
        })

        with rasterio.open(dst_path, "w", **meta) as dst:
            for band_id in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band_id),
                    destination=rasterio.band(dst, band_id),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest
                )

    return dst_path


def get_manning(input_path, output_dir, ref_meta):  
    # 檢查輸入檔案是否存在
    if not os.path.exists(input_path):
        sys.exit(f"Error: 找不到輸入檔案 {input_path}")
    lu_tif = load_land_use(input_path)

    min_x = int(ref_meta["xllcorner"])
    min_y = int(ref_meta["yllcorner"])
    max_x = min_x + int(ref_meta["ncols"]) * int(ref_meta["cellsize"])
    max_y = min_y + int(ref_meta["nrows"]) * int(ref_meta["cellsize"])
    extent = [min_x, min_y, max_x, max_y]

    with rasterio.open(lu_tif) as src:
        # 讀取第一波段，並裁剪到指定的範圍
        window = rasterio.windows.from_bounds(*extent, transform=src.transform)
        data = src.read(1, window=window)
        crop_transform = src.window_transform(window)

        # 讀取地理中繼資料與邊界資訊
        meta = src.meta.copy()
        
    output_tif = os.path.join(output_dir, "manning_n.tif")
    # 土地利用類別中英文對照與自訂顏色表
    # 格式: {編號: (名稱, 顏色十六進位值)}
    land_cover_info = {
        1: ("Water (水體)", "#1f77b4"),           # 藍色
        2: ("Trees (林地/樹木)", "#2ca02c"),       # 深綠
        4: ("Flooded Vegetation (淹水植被)", "#bcbd22"), # 黃綠/濕地
        5: ("Crops (農作物)", "#8c564b"),          # 棕色/農田
        7: ("Built (建物/建地)", "#d62728"),       # 紅色
        8: ("Bare Ground (裸地)", "#c7c7c7"),      # 灰色
        11: ("Rangeland/grass (草地)", "#9467bd")   # 紫色
    }

    # 建立分類的索引矩陣 (1D/2D numpy mapping)
    # -1 代表無效或無對照值 (例如 9: Snow/Ice, 10: Cloud, 0: NoData)
    class_indices = np.full(data.shape, -1, dtype=int)
    for idx, (code, _) in enumerate(land_cover_info.items()):
        class_indices[data == code] = idx

    # 建立土地類別與曼寧係數的對應關係
    condlist = [
        data == 1,   # Water (水體)
        data == 2,   # Trees (林地/樹木)
        data == 4,   # Flooded Vegetation (淹水植被)
        data == 5,   # Crops (農作物)
        data == 7,   # Built (建物/建地)
        data == 8,   # Bare Ground (裸地)
        data == 11   # Rangeland/grass (草地)
    ]
    choicelist = [
        0.038,  # Water
        0.126,  # Trees
        0.061,  # Flooded Vegetation
        0.035,  # Crops
        0.092,  # Built
        0.027,  # Bare Ground
        0.038   # Rangeland/grass
    ]
    
    # 使用 numpy.select 轉換，其餘值 (9, 10, 0 等) 預設為 np.nan
    manning_n = np.select(condlist, choicelist, default=np.nan)
    
    meta.update(
        height=data.shape[0],
        width=data.shape[1],
        transform=crop_transform,
        dtype=rasterio.float32,
        count=1,
        nodata=np.nan
    )


    with rasterio.open(output_tif, "w", **meta) as dst:
        dst.write(manning_n.astype(np.float32), 1)
    
    print(f"  ✅ 成功輸出曼寧係數網格: {output_tif}")
    return output_tif






def main():

    #==================靜態資料處理(DEM,Slope,Manning,cluster)==================
    dem_dir = config.INPUTS_DIR_DEM
    LU_file = config.INPUTS_LU_FILE
    output_dir = config.OUTPUT_DIR_STATIC
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n========= [1]載入動態洪水資料的mask與meta_data =========")
    mask_meta, ref_mask = load_ref_data()


    print("\n========= [2]產生靜態資料:DEM,Slope,Manning coefficient =========")
    print("\n[2-1] 產生 DEM 網格")
    dem_file = get_dem(dem_dir, output_dir, mask_meta)
    print("\n[2-2] 產生 Slope 網格")
    slope_file = get_slope(dem_file, output_dir)
    print("\n[2-3] 產生 Manning 網格")
    manning_file = get_manning(LU_file, output_dir, mask_meta)
    print("\n[2-4] 產生 Cluster 網格")
    cluster_file, cluster_freq_file = cluster_flood()
   
    
    #對齊
    print("\n========= [3]針對 DEM,Slope,Manning 進行資料對齊處理 =========")
    
    dem_file = align_data(dem_file, output_dir, mask_meta, ref_mask)
    slope_file = align_data(slope_file, output_dir, mask_meta, ref_mask)
    manning_file = align_data(manning_file, output_dir, mask_meta, ref_mask)

    print("\n========= 完成 =========")
    


if __name__ == "__main__":
    main()
