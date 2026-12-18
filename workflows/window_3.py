"""Local research workflow. Launch through run.py."""
import os
import torch

if "DATA_DIR" not in globals():
    raise SystemExit("Use run.py from the repository root.")

LANDUSE_DIR = DATA_DIR
GHSL_DIR    = DATA_DIR
ROAD_DIR    = DATA_DIR

# 用地：完整版本（四期）
LANDUSE_FULL = {
    1985: os.path.join(LANDUSE_DIR, "newlanduse1985.gpkg"),
    1995: os.path.join(LANDUSE_DIR, "newlanduse1995.gpkg"),
    2004: os.path.join(LANDUSE_DIR, "newlanduse2004.gpkg"),
    2017: os.path.join(LANDUSE_DIR, "newlanduse2017.gpkg"),
}
# 用地：noroad 版本
LANDUSE_NOROAD = {
    1985: os.path.join(LANDUSE_DIR, "newlanduse1985_noroad.gpkg"),
    1995: os.path.join(LANDUSE_DIR, "newlanduse1995_noroad.gpkg"),
    2004: os.path.join(LANDUSE_DIR, "newlanduse2004_noroad.gpkg"),
    2017: os.path.join(LANDUSE_DIR, "newlanduse2017_noroad.gpkg"),
}
# 路网
ROADS = {
    1985: os.path.join(ROAD_DIR, "85_road.gpkg"),
    1995: os.path.join(ROAD_DIR, "95_road.gpkg"),
    2004: os.path.join(ROAD_DIR, "04_road.gpkg"),
    2017: os.path.join(ROAD_DIR, "17_road.gpkg"),
}

# 预计算的空间句法（Angular NACH/NAIN/Integration 等）
SYNTAX_GPKG = {
    1985: os.path.join(DATA_DIR, "spacesyntax1985.gpkg"),
    1995: os.path.join(DATA_DIR, "spacesyntax1995.gpkg"),
    2004: os.path.join(DATA_DIR, "spacesyntax2004.gpkg"),
    2017: os.path.join(DATA_DIR, "spacesyntax2017.gpkg"),
}

# 更新地块（2004-2017）
UPDATED_POLY = os.path.join(DATA_DIR, "2004_2017.gpkg")

# GHSL 栅格文件
SURFACE_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_2005_UTM51N.tif"),  # 近似
    2017: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_2015_UTM51N.tif"),  # 近似
}
VOLUME_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_2005_UTM51N.tif"),
    2017: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_2015_UTM51N.tif"),
}

# 存在性检查
def exists(p):
    try:
        return os.path.exists(p)
    except:
        return False

print("数据路径设置完成。关键文件检查：")
missing = []
for y, p in LANDUSE_FULL.items():
    if not exists(p): missing.append(p)
for y, p in SURFACE_TIFS.items():
    if not exists(p): missing.append(p)
for y, p in VOLUME_TIFS.items():
    if not exists(p): missing.append(p)

if missing:
    print("以下文件未找到，请检查：")
    for p in missing:
        print(" -", p)
else:
    print("GHSL 与完整用地文件均已找到。")

# 记录 noroad 与 road 的可用性
NOROAD_AVAILABLE = {y: exists(p) for y, p in LANDUSE_NOROAD.items()}
ROAD_AVAILABLE   = {y: exists(p) for y, p in ROADS.items()}
print("noroad 可用性：", NOROAD_AVAILABLE)
print("roads  可用性：", ROAD_AVAILABLE)
print("更新地块存在：", exists(UPDATED_POLY))

# 空间句法文件可用性
SYNTAX_AVAILABLE = {y: exists(p) for y, p in SYNTAX_GPKG.items()}
print("spacesyntax 可用性：", SYNTAX_AVAILABLE)

# %% [markdown]
# # 3、导入所有依赖库

# %%
# 原始代码单元格索引：6


# %%
# 原始代码单元格索引：7


# %%
# 原始代码单元格索引：8


# %%
# 原始代码单元格索引：9
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import geopandas as gpd
import rioxarray as rxr
from shapely.geometry import box
from rasterstats import zonal_stats

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import subgraph
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import kneighbors_graph

print("所有依赖加载完成")

# %% [markdown]
# # 4、加载四个年份的用地数据并统一 CRS

# %%
# 原始代码单元格索引：11
# 加载 FULL 用地（四期）+ 六类映射（其他→缺失）
# 依赖：LANDUSE_FULL, target_crs（EPSG:32651）
# 输出：gdfs_full_unified[year]，字段：geometry, NEW_LU
import geopandas as gpd
import pandas as pd
import numpy as np

target_crs = "EPSG:32651"

def light_fix(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

# 六类映射：六大谱系保留，其他（道路/水域/农林/村镇…）→ 缺失
def map_to_new_classes(v: str) -> str:
    if v is None:
        return "缺失"
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN"]:
        return "缺失"

    if s in ["工业", "工业用地"]:
        return "工业类"
    if s in ["公共服务用地", "公共管理与公共服务用地", "公服用地", "公服设施用地"]:
        return "公服设施类"
    if s in ["公用设施用地", "交通场站用地", "基础设施用地", "市政设施用地"]:
        return "基础设施类"
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服"]:
        return "商业类"

    # 其他一律缺失（但节点保留）
    return "缺失"

def load_landuse(path, crs=target_crs):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(crs, allow_override=True)
    elif str(gdf.crs).upper() != crs:
        gdf = gdf.to_crs(crs)
    gdf["geometry"] = gdf.geometry.apply(light_fix)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    return gdf

gdfs_full_unified = {}

cand_cols = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]
for year in [1985, 1995, 2004, 2017]:
    gdf_full = load_landuse(LANDUSE_FULL[year], target_crs)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_unified[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"{year} FULL loaded: {len(gdf_full)} | 六类+缺失分布：")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# # 5、读取 GHSL 栅格，并按其像元尺寸逐像元生成严格对齐的 100*100m 网格

# %%
# 原始代码单元格索引：13
# 生成与 GHSL 对齐的 100m 网格 aligned_grid_gdf
# 输出：aligned_grid_gdf, res, crs_ghsl
import rasterio
import geopandas as gpd
from shapely.geometry import box
import numpy as np
import os

reference_tif = SURFACE_TIFS[1985]
with rasterio.open(reference_tif) as src:
    transform = src.transform
    width, height = src.width, src.height
    bounds = src.bounds
    res = float(transform.a)       # ≈100
    crs_ghsl = src.crs

print(f"参考 TIF | CRS={crs_ghsl} | res={res} | bounds={bounds}")

minx, miny, maxx, maxy = bounds.left, bounds.bottom, bounds.right, bounds.top
xs = np.arange(minx, maxx, res)
ys = np.arange(miny, maxy, res)

cells = []
cid = 0
for x in xs:
    for y in ys:
        cells.append({"cell_id": cid, "geometry": box(x, y, x+res, y+res)})
        cid += 1

aligned_grid_gdf = gpd.GeoDataFrame(cells, crs=crs_ghsl)
print("aligned_grid_gdf:", aligned_grid_gdf.shape)

# %% [markdown]
# # 6、裁剪网格到苏州古城范围内 + 采样计算四个年份的 BCR / FAR / Hmean

# %%
# 原始代码单元格索引：15
# 裁剪网格到 AOI + 采样 GHSL 指标
# 输出：grid_clipped（全节点格网）、features_ghsl（全节点特征表）
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.ops import unary_union

# AOI 用 2017 FULL 用地并集（包含所有类型，不删路）
aoi_2017_full = gdfs_full_unified[2017].copy()
if str(aoi_2017_full.crs) != str(aligned_grid_gdf.crs):
    aoi_2017_full = aoi_2017_full.to_crs(aligned_grid_gdf.crs)

AOI = unary_union(aoi_2017_full.geometry)
aoi_gdf = gpd.GeoDataFrame(geometry=[AOI], crs=aligned_grid_gdf.crs)

# 质心落入 AOI 的网格
cent = aligned_grid_gdf.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped = aligned_grid_gdf[cent["centroid"].within(aoi_gdf.iloc[0].geometry)].copy()

grid_clipped = grid_clipped.reset_index(drop=True)
grid_clipped["cell_id"] = np.arange(len(grid_clipped))
grid_clipped = grid_clipped[["cell_id","geometry"]]
print("grid_clipped:", len(grid_clipped))

# 质心坐标采样
centroids = grid_clipped.geometry.centroid
xs = centroids.x.values
ys = centroids.y.values

def sample_raster_values(tif_path, xs, ys):
    with rasterio.open(tif_path) as src:
        nd = src.nodata
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))),
                           dtype=np.float64, count=len(xs))
        vals = np.where(np.isnan(vals), 0.0, vals)
        if nd is not None:
            vals = np.where(vals == nd, 0.0, vals)
        vals = np.where(vals < 0, 0.0, vals)
        return vals

CELL_SIZE = float(res)
A_CELL = CELL_SIZE * CELL_SIZE
H_STOREY = 3.3
EPS = 1.0

records = []
for year in [1985, 1995, 2004, 2017]:
    print("GHSL:", year)
    s_vals = sample_raster_values(SURFACE_TIFS[year], xs, ys)  # m2
    v_vals = sample_raster_values(VOLUME_TIFS[year], xs, ys)   # m3

    bcr  = np.clip(s_vals / A_CELL, 0.0, 1.0)
    far  = v_vals / (A_CELL * H_STOREY)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS))

    df = pd.DataFrame({
        "cell_id": grid_clipped["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records.append(df)

features_ghsl = records[0]
for k in records[1:]:
    features_ghsl = features_ghsl.merge(k, on="cell_id", how="inner")

print("features_ghsl:", features_ghsl.shape)

# %% [markdown]
# 导出格网

# %%
# 原始代码单元格索引：17
print(grid_clipped.columns)
print(grid_clipped.head())

# %%
# 原始代码单元格索引：18
# grid_clipped = ...
# ...生成 grid_clipped 的代码

# ✅ Export grid_clipped for reproducibility
import os
EXPORT_DATA_DIR = os.path.join(DATA_DIR, "DATA_FOR_RUN/grid")
os.makedirs(EXPORT_DATA_DIR, exist_ok=True)

out_grid = os.path.join(EXPORT_DATA_DIR, "grid_clipped.gpkg")
grid_clipped.to_file(out_grid, driver="GPKG")
print("Saved grid_clipped:", out_grid)

# %% [markdown]
# # 7、统一分类体系 + 提取主导用地

# %%
# 原始代码单元格索引：20
# FULL 用地主导类（面积最大；非六类=缺失）
# 输出：lu_all（全节点，每年 LU + has）
import geopandas as gpd
import pandas as pd
import numpy as np

def majority_landuse_area_max_allow_empty(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry","NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id","geometry"]], land_small, how="intersection")
    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"]*len(grid_gdf),
            f"has_LU_{year}": [0]*len(grid_gdf)
        })
    ov["__area__"] = ov.geometry.area.astype("float64")
    best = ov.loc[ov.groupby("cell_id")["__area__"].idxmax(), ["cell_id","NEW_LU"]]
    best = best.rename(columns={"NEW_LU": f"LU_{year}"})
    best[f"has_LU_{year}"] = 1

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(best, on="cell_id", how="left")
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    return out

lu_tables = []
for yr in [1985, 1995, 2004, 2017]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped, gdfs_full_unified[yr], yr)
    lu_tables.append(tbl)

lu_all = lu_tables[0]
for t in lu_tables[1:]:
    lu_all = lu_all.merge(t, on="cell_id", how="inner")

print("lu_all:", lu_all.shape)
print(lu_all[[f"LU_{y}" for y in [1985,1995,2004,2017]]].head())

# %% [markdown]
# # 8、合并 GHSL 指标与主导用地；构造“是否更新（仅看用地）”

# %%
# 原始代码单元格索引：22
# ============================================================
# 8) 合并 GHSL + LU，构造 df_all
# Suzhou joint-update version:
# - Update = LU change OR FAR/BCR change
# - Transform update: LU changes
# - Renewal update: LU unchanged but FAR/BCR changes
# ============================================================

import pandas as pd
import numpy as np

UPDATE_TAU = 0.20
LINEAGE_CLASSES = ["工业类", "公服设施类", "基础设施类", "公共空间类", "居住类", "商业类"]
LINEAGE_SET = set(LINEAGE_CLASSES)

df_all = features_ghsl.merge(lu_all, on="cell_id", how="inner").copy()
N = len(df_all)
print("df_all(all nodes):", df_all.shape)

# 可监督：2017 是六大谱系
labeled_mask_np = df_all["LU_2017"].isin(LINEAGE_SET).values

def compute_update_flags(df, lu_t, lu_t1, far_t, far_t1, bcr_t, bcr_t1, lineage_set, tau=0.20):
    valid = df[lu_t].isin(lineage_set) & df[lu_t1].isin(lineage_set)

    lu_change = (df[lu_t] != df[lu_t1]).values

    far_base = df[far_t].abs().values.astype(np.float32)
    far_next = df[far_t1].abs().values.astype(np.float32)
    bcr_base = df[bcr_t].abs().values.astype(np.float32)
    bcr_next = df[bcr_t1].abs().values.astype(np.float32)

    far_ratio = np.abs(far_next - far_base) / (far_base + 1e-6)
    bcr_ratio = np.abs(bcr_next - bcr_base) / (bcr_base + 1e-6)

    density_change = (far_ratio >= tau) | (bcr_ratio >= tau)
    updated = (valid.values & (lu_change | density_change)).astype(int)

    update_type = np.where(
        valid.values & lu_change, "transform",
        np.where(valid.values & density_change, "renewal", "none")
    )

    return updated, update_type, far_ratio, bcr_ratio, valid.values

updated_flag, update_type, far_ratio_0417, bcr_ratio_0417, valid_0417 = compute_update_flags(
    df_all,
    "LU_2004", "LU_2017",
    "FAR_2004", "FAR_2017",
    "BCR_2004", "BCR_2017",
    LINEAGE_SET,
    UPDATE_TAU
)

df_all["updated_2004_2017"] = updated_flag.astype(int)
df_all["update_type_2004_2017"] = update_type
df_all["far_ratio_2004_2017"] = far_ratio_0417.astype(np.float32)
df_all["bcr_ratio_2004_2017"] = bcr_ratio_0417.astype(np.float32)
df_all["valid_2004_2017"] = valid_0417.astype(int)

updated_flag = df_all["updated_2004_2017"].values.astype(int)

print(f"N(all)={N} | labeled(2017六类)={int(labeled_mask_np.sum())}")
print("updated counts:", pd.Series(updated_flag).value_counts().to_dict())
print("update type counts:")
print(df_all["update_type_2004_2017"].value_counts())

# %% [markdown]
# # 9、构造输入特征（≤2004）与目标（2017）

# %% [markdown]
# ## 9.1 构造 X（全节点）与 y（缺失=-1）

# %%
# 原始代码单元格索引：25
# 构造 X（全节点）与 y（缺失=-1）
# 输出：X(DataFrame), y_land(np), y_density(np), y_height(np), cls_to_id/id_to_cls
import numpy as np
import pandas as pd

def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# 历史 LU one-hot（含缺失）
for yr in [1985, 1995, 2004]:
    X_parts.append(onehot(df_all[f"LU_{yr}"], f"LU{yr}"))

# 历史数值：先全加（后面你再用白名单清理）
num_cols = []
for yr in [1985, 1995, 2004]:
    num_cols += [f"BCR_{yr}", f"FAR_{yr}", f"Hmean_{yr}"]
X_parts.append(df_all[num_cols].astype(np.float32))

X = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y：2017 六类（缺失=-1）
cats_2017 = df_all["LU_2017"].astype("category")
valid_classes = [c for c in cats_2017.cat.categories if c != "缺失"]
cls_to_id = {k:i for i,k in enumerate(valid_classes)}
id_to_cls = {v:k for k,v in cls_to_id.items()}

y_land = df_all["LU_2017"].map(lambda x: cls_to_id.get(x, -1)).astype(int).values

y_density = df_all["BCR_2017"].astype(np.float32).values
y_height  = df_all["Hmean_2017"].astype(np.float32).values

assert X.shape[0] == len(df_all) == len(y_land) == len(y_density) == len(y_height)

print("X:", X.shape, "| classes:", len(cls_to_id), "| labeled y:", int((y_land>=0).sum()))

# %% [markdown]
# ## 9.2 再增强输入特征

# %%
# 原始代码单元格索引：27
# 邻域用地构成（全节点；缺失不计）
# 输出：X 加入 nbrYYYY_cnt_*, nbrYYYY_prp_*
import numpy as np
import pandas as pd

REF_YEARS = [1985, 1995, 2004]

minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)
cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})

# 只用 df_all 里存在的 cell_id
id_set = set(df_all["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all["cell_id"].values
cid_to_idx = {cid:i for i,cid in enumerate(cid_order)}
cid_to_rc = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

X_nbr_all = []
for ref_year in REF_YEARS:
    cats = df_all[f"LU_{ref_year}"].astype("category")
    cats_list = [c for c in cats.cat.categories if c != "缺失"]
    cls2id = {k:i for i,k in enumerate(cats_list)}
    K = len(cls2id)
    lab = df_all[f"LU_{ref_year}"].map(lambda x: cls2id.get(x, -1)).astype(int).values

    hist_counts = np.zeros((len(df_all), K), dtype=np.float32)
    for i, cid in enumerate(cid_order):
        r, c = cid_to_rc[cid]
        for dr, dc in DIRS:
            nbr = pos_map.get((r+dr, c+dc))
            if nbr is None:
                continue
            j = cid_to_idx.get(nbr, None)
            if j is None:
                continue
            k = lab[j]
            if k >= 0:
                hist_counts[i, k] += 1.0

    hist_sums = hist_counts.sum(axis=1, keepdims=True)
    hist_props = hist_counts / np.maximum(hist_sums, 1e-6)

    hist_cols_cnt = [f"nbr{ref_year}_cnt_{name}" for name in cats_list]
    hist_cols_prp = [f"nbr{ref_year}_prp_{name}" for name in cats_list]

    X_nbr = pd.DataFrame(
        np.hstack([hist_counts, hist_props]),
        columns=hist_cols_cnt + hist_cols_prp
    ).astype(np.float32)

    X_nbr_all.append(X_nbr)

X = pd.concat([X] + X_nbr_all, axis=1).fillna(0.0).astype(np.float32)
print("加入邻域构成后 X:", X.shape)

# %% [markdown]
# ## 9.3 空间句法（路网 → 中心性 → 网格聚合）

# %%
# 原始代码单元格索引：29
# 空间句法映射（预计算 gpkg → 全节点格网）
# 输出：X 加入句法列 *_1985/*_1995/*_2004
import os
import geopandas as gpd
import numpy as np
import pandas as pd

REF_YEARS = [1985, 1995, 2004]
aoicrs = grid_clipped.crs

def syntax_from_gpkg_for_year(year):
    path = SYNTAX_GPKG.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs, allow_override=True)
    elif str(ss.crs) != str(aoicrs):
        ss = ss.to_crs(aoicrs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry":
            continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

X_syntax_all = []
for y in REF_YEARS:
    print("map syntax:", y)
    xs = syntax_from_gpkg_for_year(y)
    X_syntax_all.append(xs)

for xs in X_syntax_all:
    X = pd.concat([X, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1)

X = X.fillna(0.0).astype(np.float32)
print("加入句法后 X:", X.shape)

# %% [markdown]
# ## 9.4 距离交通/公服设施 + 市中心

# %%
# 原始代码单元格索引：31
# dist_trans/dist_public + dist_center（全节点）
# 输出：X 加入距离列
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEARS = [1985, 1995, 2004]

def to_points(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped.crs)
    pts = []
    for g in gdf.geometry:
        gt = g.geom_type
        if gt in ["Polygon","MultiPolygon"]:
            pts.append(g.centroid)
        elif gt in ["LineString","MultiLineString"]:
            pts.append(g.interpolate(0.5, normalized=True))
        elif gt in ["Point","MultiPoint"]:
            pts.append(g.representative_point())
        else:
            pts.append(g.centroid)
    return gpd.GeoDataFrame(geometry=pts, crs=gdf.crs)

def nearest_dist_matrix(query_xy, ref_points_gdf):
    if len(ref_points_gdf) == 0:
        return np.full((len(query_xy),), 10000.0, dtype=np.float32)
    ref_xy = np.c_[ref_points_gdf.geometry.x.values, ref_points_gdf.geometry.y.values]
    kd = KDTree(ref_xy)
    d, _ = kd.query(query_xy, k=1)
    return d[:,0].astype(np.float32)

# 全节点质心（按 df_all 顺序）
centroids = grid_clipped.geometry.centroid
cid_to_cent = dict(zip(grid_clipped["cell_id"].values, centroids.values))
C = np.array([cid_to_cent[cid] for cid in df_all["cell_id"].values])
cent_arr = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

X_dist_all = []
for yr in REF_YEARS:
    full = gdfs_full_unified[yr]
    trans = full[full["NEW_LU"]=="基础设施类"].copy()
    pub   = full[full["NEW_LU"]=="公服设施类"].copy()

    trans_points = to_points(trans.to_crs(grid_clipped.crs))
    pub_points   = to_points(pub.to_crs(grid_clipped.crs))

    dist_trans = nearest_dist_matrix(cent_arr, trans_points)
    dist_pub   = nearest_dist_matrix(cent_arr, pub_points)

    X_dist_all.append(pd.DataFrame({
        f"dist_trans_{yr}": dist_trans,
        f"dist_public_{yr}": dist_pub
    }).astype(np.float32))

# 市中心固定点
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)
X_center = pd.DataFrame({"dist_center": dist_center})

for xd in X_dist_all:
    X = pd.concat([X, xd], axis=1)

X = pd.concat([X, X_center], axis=1).fillna(0.0).astype(np.float32)
print("加入距离后 X:", X.shape)

# %% [markdown]
# # 10、八邻接 + 边权 + 类权重(1/√f) + Focal Loss + 更新样本温和加权 + 平衡早停，三头多任务（分类 + BCR 回归 + Hmean 回归）

# %% [markdown]
# ## 10.1 清理X

# %%
# 原始代码单元格索引：34
# X 白名单清理（全节点）
import pandas as pd

KEEP_X_COLS = [
    # syntax 1985
    'Int_1985','Int1000_1985','Int2000_1985','Int500_1985','NACH_1985','NACH500_1985','NACH1000_1985','NACH2000_1985',
    'NAIN_1985','NAIN500_1985','NAIN1000_1985','NAIN2000_1985',
    # syntax 1995
    'Int_1995','Int1000_1995','Int2000_1995','Int500_1995','NACH_1995','NACH500_1995','NACH1000_1995','NACH2000_1995',
    'NAIN_1995','NAIN500_1995','NAIN1000_1995','NAIN2000_1995',
    # syntax 2004
    'Int_2004','Int1000_2004','Int2000_2004','Int500_2004','NACH_2004','NACH500_2004','NACH1000_2004','NACH2000_2004',
    'NAIN_2004','NAIN500_2004','NAIN1000_2004','NAIN2000_2004',

    # distances
    'dist_trans_1985','dist_public_1985','dist_trans_1995','dist_public_1995','dist_trans_2004','dist_public_2004','dist_center',

    # LU one-hot（注意：缺失列你原白名单没列 LU2004_缺失；如果你想要也可加上）
    'LU1985_公共空间类','LU1985_公服设施类','LU1985_商业类','LU1985_基础设施类','LU1985_居住类','LU1985_工业类','LU1985_缺失',
    'LU1995_公共空间类','LU1995_公服设施类','LU1995_商业类','LU1995_基础设施类','LU1995_居住类','LU1995_工业类','LU1995_缺失',
    'LU2004_公共空间类','LU2004_公服设施类','LU2004_商业类','LU2004_基础设施类','LU2004_居住类','LU2004_工业类',

    # FAR
    'FAR_1985','FAR_1995','FAR_2004',

    # nbr cnt only
    'nbr1985_cnt_公共空间类','nbr1985_cnt_公服设施类','nbr1985_cnt_商业类','nbr1985_cnt_基础设施类','nbr1985_cnt_居住类','nbr1985_cnt_工业类',
    'nbr1995_cnt_公共空间类','nbr1995_cnt_公服设施类','nbr1995_cnt_商业类','nbr1995_cnt_基础设施类','nbr1995_cnt_居住类','nbr1995_cnt_工业类',
    'nbr2004_cnt_公共空间类','nbr2004_cnt_公服设施类','nbr2004_cnt_商业类','nbr2004_cnt_基础设施类','nbr2004_cnt_居住类','nbr2004_cnt_工业类',
]

X = X.copy()
X.columns = X.columns.map(str)
X = X.loc[:, ~pd.Index(X.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS if c in X.columns]
missing = [c for c in KEEP_X_COLS if c not in X.columns]

print(f"[X-Clean] before={X.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("缺失白名单列（多半是 spacesyntax 字段名不一致）：")
    for c in missing[:50]:
        print(" -", c)

X = X.loc[:, present].fillna(0.0).astype(np.float32)

assert X.shape[0] == len(df_all)
print("[X-Clean] final X:", X.shape)

# %% [markdown]
# ## 10.2 GNN

# %%
# 原始代码单元格索引：36
# GNN 多任务（全节点图；监督仅在 labeled 节点）
# 输出：data（全节点），train_mask/test_mask（只覆盖 labeled），训练得到 model
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

USE_EDGE_WEIGHTS = True
ALPHA = 1.5
BETA_BCR = 0.3
BETA_H = 0.2

# ---------- 10.1 构建邻接图（全节点） ----------
minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)

cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})
# 只保留 df_all 中存在的节点（全节点，基本等同）
id_set = set(df_all["cell_id"].tolist())
rc = rc[rc["cell_id"].isin(id_set)].reset_index(drop=True)

rc_map = {(r, c): cid for cid, r, c in zip(rc["cell_id"], rc["r"], rc["c"])}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
edges, weights = [], []

for r, c, cid in zip(rc["r"], rc["c"], rc["cell_id"]):
    for dr, dc in DIRS:
        nbr = rc_map.get((r+dr, c+dc))
        if nbr is None:
            continue
        edges.append([cid, nbr])
        dist = math.sqrt(dr*dr + dc*dc)
        w = (1.0 / dist) if USE_EDGE_WEIGHTS else 1.0
        weights.append(w)

edges = np.array(edges, dtype=np.int64).T
edge_weight = np.array(weights, dtype=np.float32)

# cell_id -> 连续 index（0..N-1）
cid_order = df_all["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all)
assert X.shape[0] == N

# ---------- 10.2 组装 data（全节点） ----------
x = torch.tensor(X.values, dtype=torch.float32)
y_cls = torch.tensor(y_land, dtype=torch.long)                 # 缺失 = -1
y_bcr = torch.tensor(y_density, dtype=torch.float32).unsqueeze(1)
y_h   = torch.tensor(y_height, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag, dtype=torch.long)

data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
data.y_cls = y_cls
data.y_bcr = y_bcr
data.y_h   = y_h
data.updated = updated_tensor

# ---------- 10.3 train/test 只在 labeled 节点上切分 ----------
rng = np.random.default_rng(42)
labeled_mask_np = (df_all["LU_2017"].values != "缺失")
idx_all = np.where(labeled_mask_np)[0]
upd_sub = updated_flag[idx_all]

idx_tr, idx_te = [], []
for g in [0, 1]:
    grp = idx_all[upd_sub == g]
    grp_perm = rng.permutation(grp)
    n_te = int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te = np.concatenate(idx_te)
idx_tr = np.concatenate(idx_tr)

train_mask = torch.zeros(N, dtype=torch.bool)
test_mask  = torch.zeros(N, dtype=torch.bool)
train_mask[idx_tr] = True
test_mask[idx_te]  = True

data.train_mask = train_mask
data.test_mask  = test_mask

print(f"[Split] N(all)={N} | labeled={len(idx_all)} | Train={train_mask.sum().item()} | Test={test_mask.sum().item()}")

# ---------- 10.4 特征缩放：one-hot 不缩放，其余缩放 ----------
from sklearn.preprocessing import StandardScaler

binary_cols = [c for c in X.columns if c.startswith(("LU1985_","LU1995_","LU2004_"))]
cont_cols = [c for c in X.columns if c not in set(binary_cols)]

scaler = StandardScaler()
scaler.fit(X.loc[idx_tr, cont_cols])

X_scaled = X.copy()
X_scaled.loc[:, cont_cols] = scaler.transform(X[cont_cols])
X = X_scaled.astype(np.float32)

# 写回 data.x
data.x = torch.tensor(X.values, dtype=torch.float32)
print(f"[Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---------- 10.5 类别权重（只在 train_mask 上统计；y=-1 不会出现） ----------
y_train_np = y_land[idx_tr]  # 这里 idx_tr 已确保是 labeled
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id))
cls_weights = torch.tensor(
    (1.0 / (np.sqrt(cls_counts) + 1e-6)) / np.mean(1.0 / (np.sqrt(cls_counts) + 1e-6)),
    dtype=torch.float32
)

def focal_loss(logits, targets, class_weight=None, gamma=1.8):
    log_prob = F.log_softmax(logits, dim=1)
    prob = torch.exp(log_prob)
    pt = prob[range(len(targets)), targets]
    fl = -(1 - pt) ** gamma * log_prob[range(len(targets)), targets]
    if class_weight is not None:
        fl = fl * class_weight[targets]
    return fl.mean()

# ---------- 10.6 模型 ----------
class MultiTaskGCN(torch.nn.Module):
    def __init__(self, in_dim, hid=128, num_classes=0):
        super().__init__()
        self.g1 = GCNConv(in_dim, hid)
        self.g2 = GCNConv(hid, hid)
        self.cls = torch.nn.Linear(hid, num_classes)
        self.bcr = torch.nn.Linear(hid, 1)
        self.hh  = torch.nn.Linear(hid, 1)
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight):
        h = torch.relu(self.g1(x, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        h = torch.relu(self.g2(h, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        return self.cls(h), self.bcr(h), self.hh(h), h

model = MultiTaskGCN(data.x.shape[1], hid=128, num_classes=len(cls_to_id))
if CHECK_GRAPH:
    assert data.x.ndim == 2 and data.edge_index.shape[0] == 2
    assert not (train_mask & test_mask).any()
    model.eval()
    data = data.to(next(model.parameters()).device)
    with torch.no_grad():
        outputs = model(data.x, data.edge_index, data.edge_weight)
    assert all(y.shape[0] == data.x.shape[0] and torch.isfinite(y).all() for y in outputs)
    print("GRAPH OK", tuple(data.x.shape), tuple(data.edge_index.shape))
    raise SystemExit(0)

opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss = torch.nn.MSELoss()

# ---------- 10.7 评估（只在 test_mask 上；已保证都是 labeled） ----------
@torch.no_grad()
def eval_groups():
    model.eval()
    logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    test_ids = torch.where(data.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data.y_cls[test_ids]  # 不会含 -1
    acc_all = (pred == true).float().mean().item()

    mse_b = mse_loss(bcr[test_ids], data.y_bcr[test_ids]).item()
    mse_h = mse_loss(hh[test_ids], data.y_h[test_ids]).item()

    upd_mask = data.updated[test_ids] == 1
    nup_mask = data.updated[test_ids] == 0

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data.y_cls[idx]
        return (p == t).float().mean().item()

    return acc_all, mse_b, mse_h, acc(upd_mask), acc(nup_mask)

# ---------- 10.8 训练 ----------
best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    # 分类 loss 只在 train_mask（全是 labeled）
    fl = focal_loss(logits[data.train_mask], data.y_cls[data.train_mask], class_weight=cls_weights)

    # 回归 loss（你若只想在 labeled 上回归，也可改成 data.train_mask；我这里就沿用同一掩码）
    loss_b = mse_loss(bcr[data.train_mask], data.y_bcr[data.train_mask])
    loss_h = mse_loss(hh[data.train_mask],  data.y_h[data.train_mask])

    loss = ALPHA*fl + BETA_BCR*loss_b + BETA_H*loss_h
    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups()
        HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
        print(f"Ep{epoch:03d} loss={loss:.4f} acc={acc_all:.3f} upd={acc_upd:.3f} nup={acc_nup:.3f} HM={HM:.3f}")
        if HM > best["score"]:
            best["score"] = HM
            best["state"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best["state"])
acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups()
HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
print("\n===== Best HM =====")
print(f"Acc={acc_all:.3f} | upd={acc_upd:.3f} | nup={acc_nup:.3f} | HM={HM:.3f}")

# %% [markdown]
# ## 10.3 XGBoost 更新潜力模型训练

# %%
# 原始代码单元格索引：38
# ============================================================
# 10.3) 更新潜力 XGBoost（2004 -> 2017）
# Scope-limited version:
# - Research scope = LU_2004 and LU_2017 are both in six lineage classes
# - label = Updated = Transform OR Renewal, only within valid_2004_2017
# - Out-of-scope cells are not used for training / evaluation
# ============================================================

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import pandas as pd
import os

UPDATE_THRESHOLD_2017 = 0.50

X_np = X.values.astype(np.float32)
y_upd_all = df_all["updated_2004_2017"].values.astype(int)

# 研究范围：2004 与 2017 都属于六大谱系
scope_mask_2004_2017 = (df_all["valid_2004_2017"].values == 1)

idx_tr2 = np.array([i for i in idx_tr if scope_mask_2004_2017[i]], dtype=int)
idx_te2 = np.array([i for i in idx_te if scope_mask_2004_2017[i]], dtype=int)

X_train = X_np[idx_tr2]
X_test  = X_np[idx_te2]
y_train = y_upd_all[idx_tr2]
y_test  = y_upd_all[idx_te2]

print("[10.3] Scope cells:", int(scope_mask_2004_2017.sum()), "/", len(df_all))
print("[10.3] X_train:", X_train.shape, "| X_test:", X_test.shape)
print("[10.3] y_train pos-ratio:", y_train.mean() if len(y_train) else None)

pos_ratio = float(y_train.mean()) if len(y_train) and y_train.mean() > 0 else 0.1
w_pos = 0.5 / max(pos_ratio, 1e-6)
w_neg = 0.5 / max(1 - pos_ratio, 1e-6)
sample_weight = np.where(y_train == 1, w_pos, w_neg).astype(np.float32)

xgb_potential = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

xgb_potential.fit(
    X_train, y_train,
    sample_weight=sample_weight,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)

# ---------- Test-set evaluation, scope only ----------
y_prob_test = xgb_potential.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= UPDATE_THRESHOLD_2017).astype(int)

acc = accuracy_score(y_test, y_pred_test)
auc = roc_auc_score(y_test, y_prob_test) if len(np.unique(y_test)) > 1 else float("nan")

print("\n[10.3][更新潜力模型 | Scope: 六大 -> 六大 | LU+FAR/BCR] 测试集：")
print(f"Threshold={UPDATE_THRESHOLD_2017:.2f}")
print(f"Accuracy={acc:.3f} | AUC={auc:.3f}")
print(classification_report(y_test, y_pred_test, digits=3))

# ---------- Full-node update potential prediction ----------
# 注意：模型可以给全节点算概率，但后续只有 scope 内允许进入 Transform/Renewal/None 判断。
update_prob_2017_full = xgb_potential.predict_proba(X_np)[:, 1].astype(np.float32)
pred_updated_gate_2004_2017 = np.zeros(len(df_all), dtype=int)
pred_updated_gate_2004_2017[scope_mask_2004_2017] = (
    update_prob_2017_full[scope_mask_2004_2017] >= UPDATE_THRESHOLD_2017
).astype(int)

df_all["scope_2004_2017"] = scope_mask_2004_2017.astype(int)
df_all["pred_update_prob_2004_2017"] = update_prob_2017_full
df_all["pred_updated_gate_2004_2017"] = pred_updated_gate_2004_2017

print("\n[10.3] Full-node predicted updated counts, scope-limited:")
print(pd.Series(pred_updated_gate_2004_2017).value_counts().sort_index())
print("\n[10.3] Scope counts:")
print(pd.Series(np.where(scope_mask_2004_2017, "scope", "out_of_scope")).value_counts())

potential_model_path = os.path.join(DATA_DIR, "xgb_potential_2017_scope_LU_BCR_FAR20.json")
xgb_potential.save_model(potential_model_path)
print("Saved:", potential_model_path)

# %% [markdown]
# # 11、更细粒度误差分析（每类准确率 + 混淆矩阵）

# %% [markdown]
# # 12、二段式“GNN 表征 + XGBoost 解释型分类头”

# %% [markdown]
# ## 12.1) Transform-only XGB head using GNN embedding h

# %%
# 原始代码单元格索引：42
# ============================================================
# 12.1) Transform-only XGB head using GNN embedding h
# - Only train/test on transform nodes
# - Task: among true transform cells, predict LU_2017 class
# ============================================================



import numpy as np
import xgboost as xgb
import torch

model.eval()
with torch.no_grad():
    logits, bcr, hh, h = model(data.x, data.edge_index, data.edge_weight)
emb = h.cpu().numpy().astype(np.float32)

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np  = data.test_mask.cpu().numpy()
transform_np = (df_all["update_type_2004_2017"].values == "transform")
y_cls_np = data.y_cls.cpu().numpy()

idx_upd_tr = np.where(train_mask_np & transform_np)[0]
idx_upd_te = np.where(test_mask_np  & transform_np)[0]

print("[12.1 Transform-only] train transform:", len(idx_upd_tr), "| test transform:", len(idx_upd_te))

if len(idx_upd_tr) == 0 or len(idx_upd_te) == 0:
    raise RuntimeError("No transform samples in train/test split. Cannot train transform-only head.")

X_tr_upd = emb[idx_upd_tr]
y_tr_upd = y_cls_np[idx_upd_tr]
X_te_upd = emb[idx_upd_te]
y_te_upd = y_cls_np[idx_upd_te]

num_classes = len(cls_to_id)
cls_counts_upd = np.bincount(y_tr_upd, minlength=num_classes).astype(np.float32)
cls_counts_upd = np.where(cls_counts_upd == 0, 1.0, cls_counts_upd)
cls_w = 1.0 / np.sqrt(cls_counts_upd)
cls_w = cls_w / cls_w.mean()
sample_weight_upd = cls_w[y_tr_upd].astype(np.float32)

params_upd = {
    "objective": "multi:softprob",
    "num_class": num_classes,
    "max_depth": 5,
    "eta": 0.08,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist"
}

dtr_upd = xgb.DMatrix(X_tr_upd, label=y_tr_upd, weight=sample_weight_upd)
dte_upd = xgb.DMatrix(X_te_upd, label=y_te_upd)

clf_upd = xgb.train(
    params_upd,
    dtr_upd,
    num_boost_round=300,
    evals=[(dtr_upd, "train"), (dte_upd, "test")],
    verbose_eval=False
)

probs_upd = clf_upd.predict(dte_upd)
preds_upd = probs_upd.argmax(axis=1)
acc_upd_only = (preds_upd == y_te_upd).mean()

print("[12.1 Transform-only] XGB head (using GNN embeddings)")
print(f"Transform-only Accuracy={acc_upd_only:.3f}")

# %% [markdown]
# ## 12.2 用“h + 原始可解释特征 X”重训一个 XGBoost，便于解释（把 h 和 X 拼接，既保留 GNN 的空间表征，又有可读的特征名）

# %%
# 原始代码单元格索引：44
# ============================================================
# 12.2) Build interpretable Z = [h || X], transform-only version
# Output:
#   Z_full, Z, feat_names
#   Z_tr_upd, Z_te_upd, y_tr_upd, y_te_upd
#   clf2_upd
# ============================================================

import numpy as np
import xgboost as xgb
import pandas as pd
import torch

model.eval()
with torch.no_grad():
    logits, bcr, hh, h = model(data.x, data.edge_index, data.edge_weight)
emb = h.cpu().numpy().astype(np.float32)

X_dedup = X.copy()
X_dedup.columns = X_dedup.columns.map(str)
X_dedup = X_dedup.loc[:, ~pd.Index(X_dedup.columns).duplicated(keep="last")].copy()

Z_X = X_dedup.values.astype(np.float32)
Z_full = np.hstack([emb, Z_X]).astype(np.float32)
Z_full = np.nan_to_num(Z_full, nan=0.0, posinf=0.0, neginf=0.0)

# 兼容后面旧代码里可能引用 Z
Z = Z_full

emb_names = [f"emb_{i}" for i in range(emb.shape[1])]
x_names = list(X_dedup.columns)
feat_names = emb_names + x_names

if len(set(feat_names)) != len(feat_names):
    seen = set()
    new_names = []
    for n in feat_names:
        if n not in seen:
            new_names.append(n)
            seen.add(n)
        else:
            k = 1
            nn = f"{n}__{k}"
            while nn in seen:
                k += 1
                nn = f"{n}__{k}"
            new_names.append(nn)
            seen.add(nn)
    feat_names = new_names

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np  = data.test_mask.cpu().numpy()
transform_np = (df_all["update_type_2004_2017"].values == "transform")
y_all = data.y_cls.cpu().numpy()

idx_upd_tr = np.where(train_mask_np & transform_np)[0]
idx_upd_te = np.where(test_mask_np  & transform_np)[0]

Z_tr_upd = Z_full[idx_upd_tr]
y_tr_upd = y_all[idx_upd_tr]
Z_te_upd = Z_full[idx_upd_te]
y_te_upd = y_all[idx_upd_te]

print("[12.2 Transform-only] Z_tr_upd:", Z_tr_upd.shape, "| Z_te_upd:", Z_te_upd.shape)

num_classes = len(cls_to_id)
cls_counts_upd = np.bincount(y_tr_upd, minlength=num_classes).astype(np.float32)
cls_counts_upd = np.where(cls_counts_upd == 0, 1.0, cls_counts_upd)
cls_w = 1.0 / np.sqrt(cls_counts_upd)
cls_w = cls_w / cls_w.mean()
w_tr_upd = cls_w[y_tr_upd].astype(np.float32)

params_upd = {
    "objective": "multi:softprob",
    "num_class": num_classes,
    "max_depth": 5,
    "eta": 0.08,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist"
}

dtr_upd = xgb.DMatrix(Z_tr_upd, label=y_tr_upd, weight=w_tr_upd, feature_names=feat_names)
dte_upd = xgb.DMatrix(Z_te_upd, label=y_te_upd, feature_names=feat_names)

clf2_upd = xgb.train(
    params_upd,
    dtr_upd,
    num_boost_round=300,
    evals=[(dtr_upd, "train"), (dte_upd, "test")],
    verbose_eval=False
)

probs2_upd = clf2_upd.predict(dte_upd)
preds2_upd = probs2_upd.argmax(axis=1)
acc_upd_only = (preds2_upd == y_te_upd).mean()

print(f"[12.2 Transform-only] XGB(h+X) transform-only | Accuracy={acc_upd_only:.3f}")

# %% [markdown]
# ## 12.3“h+X” 模型详细表现（分用地类型）

# %% [markdown]
# 用 sklearn 接口重训一份 XGBClassifier （方便 SHAP）

# %%
# 原始代码单元格索引：47
# ============================================================
# 12.3) sklearn XGBClassifier on Z=[h||X], transform-only version
# Output: clf2_skl_upd
# ============================================================

from xgboost import XGBClassifier
import numpy as np

clf2_skl_upd = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    num_class=num_classes,
    tree_method="hist",
    eval_metric="mlogloss",
    n_jobs=-1,
    random_state=42
)

clf2_skl_upd.fit(Z_tr_upd, y_tr_upd, sample_weight=w_tr_upd)
preds2_skl_upd = clf2_skl_upd.predict(Z_te_upd)
acc_upd_only = (preds2_skl_upd == y_te_upd).mean()

print(f"[12.3 Transform-only] XGBClassifier(h+X) transform-only | Accuracy={acc_upd_only:.3f}")

# 可选兼容：如果后面旧代码还写 clf2_skl，可先指向 transform-only 分类头。
# 注意：新逻辑中它只应该在 transform 候选格子上使用。
clf2_skl = clf2_skl_upd

# %% [markdown]
# ## 12.4 补 FAR 预测导出

# %%
# 原始代码单元格索引：49
# ============================================================
# 12.4) FAR + BCR regression heads trained on 2017
# Output:
#   far_reg_2017, bcr_reg_2017
#   far_pred_2017_full, bcr_pred_2017_full
# ============================================================

from xgboost import XGBRegressor
import numpy as np

assert "df_all" in globals() and "FAR_2017" in df_all.columns and "BCR_2017" in df_all.columns
assert "Z_full" in globals(), "Need Z_full from 12.2"

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np  = data.test_mask.cpu().numpy()

Z_tr_full = Z_full[train_mask_np]
Z_te_full = Z_full[test_mask_np]

upd_np = data.updated.cpu().numpy()
w_tr_reg = np.ones(int(train_mask_np.sum()), dtype=np.float32)
w_tr_reg[upd_np[train_mask_np] == 1] = 2.0

# FAR
y_far_all = df_all["FAR_2017"].values.astype(np.float32)
far_reg_2017 = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)
far_reg_2017.fit(Z_tr_full, y_far_all[train_mask_np], sample_weight=w_tr_reg)
far_pred_2017_full = far_reg_2017.predict(Z_full).astype(np.float32)
pred_far_te = far_reg_2017.predict(Z_te_full).astype(np.float32)
mse_far = float(np.mean((pred_far_te - y_far_all[test_mask_np]) ** 2))
mae_far = float(np.mean(np.abs(pred_far_te - y_far_all[test_mask_np])))

# BCR
y_bcr_all = df_all["BCR_2017"].values.astype(np.float32)
bcr_reg_2017 = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)
bcr_reg_2017.fit(Z_tr_full, y_bcr_all[train_mask_np], sample_weight=w_tr_reg)
bcr_pred_2017_full = bcr_reg_2017.predict(Z_full).astype(np.float32)
pred_bcr_te = bcr_reg_2017.predict(Z_te_full).astype(np.float32)
mse_bcr = float(np.mean((pred_bcr_te - y_bcr_all[test_mask_np]) ** 2))
mae_bcr = float(np.mean(np.abs(pred_bcr_te - y_bcr_all[test_mask_np])))

print(f"[FAR-2017 head] Test MSE={mse_far:.4f} | MAE={mae_far:.4f}")
print(f"[BCR-2017 head] Test MSE={mse_bcr:.4f} | MAE={mae_bcr:.4f}")
print("[FAR range]:", float(far_pred_2017_full.min()), float(far_pred_2017_full.max()))
print("[BCR range]:", float(bcr_pred_2017_full.min()), float(bcr_pred_2017_full.max()))

# %% [markdown]
# ## 12.5 统一评估：Transform 用模型预测，Renewal/None 继承 2004

# %%
# 原始代码单元格索引：51
# ============================================================
# 12.5) Full evaluation under revised two-line logic, scope-limited
# Research scope:
# - Only cells with LU_2004 and LU_2017 both in six lineage classes are evaluated.
# - Out-of-scope cells are assigned "out_of_scope" and excluded from metrics.
#
# Prediction logic within scope:
# 1) Update potential model predicts Updated.
# 2) For predicted Updated cells:
#    - if predicted LU != base LU: predicted Transform
#    - if predicted LU == base LU and predicted FAR/BCR change >= 20%: predicted Renewal
#    - otherwise: predicted None
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score

UPDATE_TAU_2017 = globals().get("UPDATE_TAU", 0.20)
UPDATE_THRESHOLD_2017 = globals().get("UPDATE_THRESHOLD_2017", 0.50)

need_vars = [
    "xgb_potential", "X_np", "Z_full", "clf2_skl_upd",
    "far_pred_2017_full", "bcr_pred_2017_full",
    "df_all", "data", "cls_to_id"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}")

id_to_cls = {v: k for k, v in cls_to_id.items()}

# ---------- Scope ----------
scope_mask_2004_2017 = (df_all["valid_2004_2017"].values == 1)
df_all["scope_2004_2017"] = scope_mask_2004_2017.astype(int)

# ---------- True labels ----------
y_true_all = data.y_cls.cpu().numpy().astype(int)
true_update_type_all = np.array(["out_of_scope"] * len(df_all), dtype=object)
true_update_type_all[scope_mask_2004_2017] = df_all.loc[scope_mask_2004_2017, "update_type_2004_2017"].astype(str).values
true_updated_any_all = np.isin(true_update_type_all, ["transform", "renewal"]).astype(int)

# ---------- Base LU ----------
base_lu_2004 = df_all["LU_2004"].astype(str).values
base_id_2004 = df_all["LU_2004"].map(lambda x: cls_to_id.get(x, -1)).astype(int).values

# ---------- 1) Predict Updated by update-potential model ----------
update_prob_2017_full = xgb_potential.predict_proba(X_np)[:, 1].astype(np.float32)

pred_updated_gate_2004_2017 = np.zeros(len(df_all), dtype=int)
pred_updated_gate_2004_2017[scope_mask_2004_2017] = (
    update_prob_2017_full[scope_mask_2004_2017] >= UPDATE_THRESHOLD_2017
).astype(int)

# ---------- 2) Predict LU for predicted-updated cells, scope only ----------
# Default: inherit 2004 LU
pred_lu_id_2017 = base_id_2004.copy()

mask_gate_updated = pred_updated_gate_2004_2017.astype(bool)
mask_predict_lu = scope_mask_2004_2017 & mask_gate_updated

if mask_predict_lu.sum() > 0:
    pred_lu_id_2017[mask_predict_lu] = clf2_skl_upd.predict(Z_full[mask_predict_lu]).astype(int)

pred_lu_cls_2017 = np.array([
    id_to_cls.get(int(i), "缺失") if int(i) >= 0 else "缺失"
    for i in pred_lu_id_2017
], dtype=object)

# ---------- 3) Predict FAR/BCR change ----------
far_base_2004 = df_all["FAR_2004"].values.astype(np.float32)
bcr_base_2004 = df_all["BCR_2004"].values.astype(np.float32)

pred_far_2017 = far_pred_2017_full.astype(np.float32)
pred_bcr_2017 = bcr_pred_2017_full.astype(np.float32)

pred_far_ratio_2004_2017 = np.abs(pred_far_2017 - far_base_2004) / (np.abs(far_base_2004) + 1e-6)
pred_bcr_ratio_2004_2017 = np.abs(pred_bcr_2017 - bcr_base_2004) / (np.abs(bcr_base_2004) + 1e-6)

pred_intensity_changed_2004_2017 = (
    (pred_far_ratio_2004_2017 >= UPDATE_TAU_2017)
    | (pred_bcr_ratio_2004_2017 >= UPDATE_TAU_2017)
)

# ---------- 4) Derive predicted update type, scope-limited ----------
valid_lu_pred = (base_id_2004 >= 0) & (pred_lu_id_2017 >= 0)
pred_lu_changed_2004_2017 = valid_lu_pred & (pred_lu_id_2017 != base_id_2004)

pred_update_type_2004_2017 = np.array(["out_of_scope"] * len(df_all), dtype=object)
pred_update_type_2004_2017[scope_mask_2004_2017] = "none"

pred_update_type_2004_2017[
    scope_mask_2004_2017
    & mask_gate_updated
    & pred_lu_changed_2004_2017
] = "transform"

pred_update_type_2004_2017[
    scope_mask_2004_2017
    & mask_gate_updated
    & (~pred_lu_changed_2004_2017)
    & pred_intensity_changed_2004_2017
] = "renewal"

pred_updated_final_2004_2017 = np.isin(pred_update_type_2004_2017, ["transform", "renewal"]).astype(int)

gate_positive_but_final_none = int((
    scope_mask_2004_2017
    & (pred_updated_gate_2004_2017 == 1)
    & (pred_updated_final_2004_2017 == 0)
).sum())

# ---------- 5) Build output table ----------
pred_df_2017 = pd.DataFrame({
    "cell_id": df_all["cell_id"].values,

    "scope_2004_2017": scope_mask_2004_2017.astype(int),

    "pred_update_prob_2004_2017": update_prob_2017_full,
    "pred_updated_gate_2004_2017": pred_updated_gate_2004_2017,
    "pred_updated_final_2004_2017": pred_updated_final_2004_2017,
    "pred_update_type_2004_2017": pred_update_type_2004_2017,

    "true_updated_2004_2017": true_updated_any_all,
    "true_update_type_2004_2017": true_update_type_all,

    "base_LU_2004": base_lu_2004,
    "pred_LU_2017": pred_lu_cls_2017,
    "pred_LU_2017_id": pred_lu_id_2017.astype(int),

    "pred_FAR_2017": pred_far_2017,
    "pred_BCR_2017": pred_bcr_2017,
    "pred_far_ratio_2004_2017": pred_far_ratio_2004_2017.astype(np.float32),
    "pred_bcr_ratio_2004_2017": pred_bcr_ratio_2004_2017.astype(np.float32),
    "pred_intensity_changed_2004_2017": pred_intensity_changed_2004_2017.astype(int),

    "true_far_ratio_2004_2017": df_all["far_ratio_2004_2017"].values.astype(np.float32),
    "true_bcr_ratio_2004_2017": df_all["bcr_ratio_2004_2017"].values.astype(np.float32),
})

# 兼容后续旧变量名
pred_df = pred_df_2017.copy()

df_all["pred_update_prob_2004_2017"] = update_prob_2017_full
df_all["pred_updated_gate_2004_2017"] = pred_updated_gate_2004_2017
df_all["pred_updated_final_2004_2017"] = pred_updated_final_2004_2017
df_all["pred_update_type_2004_2017"] = pred_update_type_2004_2017
df_all["pred_LU_2017"] = pred_lu_cls_2017
df_all["pred_LU_2017_id"] = pred_lu_id_2017.astype(int)
df_all["pred_far_ratio_2004_2017"] = pred_far_ratio_2004_2017.astype(np.float32)
df_all["pred_bcr_ratio_2004_2017"] = pred_bcr_ratio_2004_2017.astype(np.float32)

# ---------- 6) Test-set evaluation, scope only ----------
test_mask_np = data.test_mask.cpu().numpy()
idx_te_eval = np.where(test_mask_np & scope_mask_2004_2017)[0]

y_true_te = y_true_all[idx_te_eval]
y_pred_te = pred_lu_id_2017[idx_te_eval]

valid_eval = (y_true_te >= 0) & (y_pred_te >= 0)
idx_te_valid = idx_te_eval[valid_eval]
y_true_te = y_true_te[valid_eval]
y_pred_te = y_pred_te[valid_eval]

true_type_te = true_update_type_all[idx_te_valid]
pred_type_te = pred_update_type_2004_2017[idx_te_valid]

true_updated_te = np.isin(true_type_te, ["transform", "renewal"]).astype(int)
pred_updated_gate_te = pred_updated_gate_2004_2017[idx_te_valid].astype(int)
pred_updated_final_te = np.isin(pred_type_te, ["transform", "renewal"]).astype(int)

# LU accuracy: overall and by true update type
acc_lu_all = float((y_true_te == y_pred_te).mean()) if len(y_true_te) else np.nan

mask_true_transform = (true_type_te == "transform")
mask_true_renewal = (true_type_te == "renewal")
mask_true_none = (true_type_te == "none")

acc_lu_transform = float((y_true_te[mask_true_transform] == y_pred_te[mask_true_transform]).mean()) if mask_true_transform.sum() > 0 else np.nan
acc_lu_renewal = float((y_true_te[mask_true_renewal] == y_pred_te[mask_true_renewal]).mean()) if mask_true_renewal.sum() > 0 else np.nan
acc_lu_none = float((y_true_te[mask_true_none] == y_pred_te[mask_true_none]).mean()) if mask_true_none.sum() > 0 else np.nan

# Updated detection
acc_updated_gate = accuracy_score(true_updated_te, pred_updated_gate_te) if len(true_updated_te) else np.nan
acc_updated_final = accuracy_score(true_updated_te, pred_updated_final_te) if len(true_updated_te) else np.nan

labels_update_type = ["none", "transform", "renewal"]
report_update_type = classification_report(
    true_type_te,
    pred_type_te,
    labels=labels_update_type,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0
)

cm_update_type = pd.DataFrame(
    confusion_matrix(true_type_te, pred_type_te, labels=labels_update_type),
    index=[f"True_{x}" for x in labels_update_type],
    columns=[f"Pred_{x}" for x in labels_update_type],
)

prec, rec, f1, sup = precision_recall_fscore_support(
    true_type_te,
    pred_type_te,
    labels=labels_update_type,
    zero_division=0
)
metric_by_type = pd.DataFrame({
    "type": labels_update_type,
    "precision": prec,
    "recall": rec,
    "f1": f1,
    "support": sup,
})

print("===== Suzhou 2004 -> 2017 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_mask_2004_2017.sum())} / {len(df_all)}")
print(f"Update threshold        = {UPDATE_THRESHOLD_2017:.2f}")
print(f"FAR/BCR change threshold= {UPDATE_TAU_2017:.2f}")

print("\n[LU prediction accuracy, scope test only]")
print(f"Overall LU Acc                  = {acc_lu_all:.4f}")
print(f"Transform target-LU Acc          = {acc_lu_transform:.4f}")
print(f"Renewal LU-inheritance Acc       = {acc_lu_renewal:.4f}  <-- 仅作参考，不作为 Renewal 模型准确率")
print(f"Non-updated LU-inheritance Acc   = {acc_lu_none:.4f}  <-- 仅作参考")

print("\n[Updated detection, scope test only]")
print(f"Potential-gate Updated Acc       = {acc_updated_gate:.4f}")
print(f"Final-rule Updated Acc           = {acc_updated_final:.4f}")
print(f"Gate positive but final none     = {gate_positive_but_final_none}")

print("\n[Update type classification: None / Transform / Renewal, scope test only]")
print(report_update_type)
print(cm_update_type)

print("\n[Metric by update type]")
print(metric_by_type)

print("\n[Test counts: true type]")
print(pd.Series(true_type_te).value_counts())

print("\n[Test counts: predicted type]")
print(pd.Series(pred_type_te).value_counts())

print("\n[Full-node predicted type counts, with out_of_scope]")
print(pd.Series(pred_update_type_2004_2017).value_counts())

print("\npred_df_2017:", pred_df_2017.shape)

# %% [markdown]
# # 保存模型

# %%
# 原始代码单元格索引：53
import os, torch

CACHE_DIR = os.path.join(DATA_DIR, "Cache_2035")
os.makedirs(CACHE_DIR, exist_ok=True)
MODEL_FILE = os.path.join(CACHE_DIR, "gnn_2017_state.pt")

# 你需要把这些超参数/结构信息一起存下来，方便轻量版重建模型
model_pack = {
    "state_dict": model.state_dict(),
    "in_dim": int(X.shape[1]),                 # 输入维度（训练时的 X 列数）
    "hid": 128,                                # 你训练时用的 hidden dim（按你代码改）
    "num_classes": int(len(cls_to_id)),        # 类别数
    "use_edge_weight": True,                   # 你是否用 edge_weight（建议记录）
}

torch.save(model_pack, MODEL_FILE)
print("[SAVE] GNN state saved to:", MODEL_FILE)

# %% [markdown]
# # 13、预测结果可视化

# %% [markdown]
# ## 13.1 预测结果可视化

# %%
# 原始代码单元格索引：56
# ============================================================
# 13.1) Scope-limited revised two-line visualization for Suzhou 2004 -> 2017
# Research scope:
# - Only LU_2004 and LU_2017 both in six lineage classes are evaluated / visualized as update types.
# - Out-of-scope cells are shown separately and are not counted as Transform/Renewal/None.
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import cm
from matplotlib.colors import Normalize
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR = os.path.join(DATA_DIR, "Exports/revised_two_line_2017_scope")
os.makedirs(EXPORT_DIR, exist_ok=True)

need_vars = [
    "grid_clipped", "df_all", "LANDUSE_FULL", "cls_to_id",
    "far_pred_2017_full", "bcr_pred_2017_full"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}")

if "pred_df_2017" in globals():
    pred_src_2017 = pred_df_2017.copy()
elif "pred_df" in globals() and "pred_update_type_2004_2017" in pred_df.columns:
    pred_src_2017 = pred_df.copy()
else:
    raise RuntimeError("Missing pred_df_2017. Please run the revised scope-limited Section 12.5 first.")

assert "pred_update_type_2004_2017" in pred_src_2017.columns
assert "true_update_type_2004_2017" in pred_src_2017.columns
assert "scope_2004_2017" in pred_src_2017.columns

# ---------- Plot helper ----------
def place_legend_below(fig, ax, legend_items, ncol=3, y=-0.002, fontsize=11, bottom=0.03):
    fig.subplots_adjust(bottom=bottom)
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.95,
        columnspacing=0.9,
        handletextpad=0.28,
        borderaxespad=0.0
    )

def save_map(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

SIX_COLORS_CN = {
    "居住类":       rgb_to_hex(255, 255, 45),
    "商业类":       rgb_to_hex(255,   0,  0),
    "公服设施类":   rgb_to_hex(255, 159, 127),
    "公共空间类":   rgb_to_hex(  0, 255,  0),
    "基础设施类":   rgb_to_hex(  0,  99, 128),
    "工业类":       rgb_to_hex(187, 150, 116),
}

OTHER_COLORS_CN = {
    "农林用地":     rgb_to_hex(245, 248, 220),
    "村镇":         rgb_to_hex(255, 211, 128),
    "水域":         rgb_to_hex( 51, 142, 192),
    "预留用地":     rgb_to_hex(255, 255, 255),
    "特殊用地":     rgb_to_hex(133, 145,  86),
    "道路用地":     rgb_to_hex(183, 183, 183),
    "缺失":         rgb_to_hex(230, 230, 230),
}

CN2EN = {
    "居住类": "Residential",
    "商业类": "Commercial",
    "公服设施类": "Public Services",
    "公共空间类": "Public Space",
    "基础设施类": "Infrastructure",
    "工业类": "Industrial",
    "农林用地": "Agriculture / Forest",
    "村镇": "Village / Township",
    "水域": "Water",
    "预留用地": "Reserved",
    "特殊用地": "Special",
    "道路用地": "Road",
    "缺失": "Missing",
}

ALL_COLORS_CN = {}
ALL_COLORS_CN.update(OTHER_COLORS_CN)
ALL_COLORS_CN.update(SIX_COLORS_CN)

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

# ---------- Raw class mapping ----------
def map_to_vis_class(v):
    if v is None:
        return "缺失"
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN"]:
        return "缺失"

    if s in ["工业", "工业用地", "工业类"]:
        return "工业类"
    if s in ["公共服务用地", "公共管理与公共服务用地", "公服用地", "公服设施用地", "公服设施类"]:
        return "公服设施类"
    if s in ["公用设施用地", "交通场站用地", "基础设施用地", "市政设施用地", "基础设施类"]:
        return "基础设施类"
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类", "公共空间", "公园绿地类"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类"]:
        return "商业类"

    if "道路" in s:
        return "道路用地"
    if any(k in s for k in ["水域", "河", "湖", "水面", "滩"]):
        return "水域"
    if any(k in s for k in ["村镇", "乡村", "城镇", "村庄", "建制镇"]):
        return "村镇"
    if any(k in s for k in ["农林", "耕地", "林地", "农业", "园地", "草地"]):
        return "农林用地"
    if "预留" in s:
        return "预留用地"
    if "特殊" in s:
        return "特殊用地"

    return "缺失"

def majority_by_area_to_grid(grid_gdf, land_gdf, class_col, out_col, fill_value="缺失"):
    land_small = land_gdf[["geometry", class_col]].copy()
    inter = gpd.overlay(grid_gdf[["cell_id", "geometry"]], land_small, how="intersection")

    if inter.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            out_col: [fill_value] * len(grid_gdf)
        })

    inter["_A_"] = inter.geometry.area.astype("float64")
    best = inter.loc[
        inter.groupby("cell_id")["_A_"].idxmax(),
        ["cell_id", class_col]
    ].rename(columns={class_col: out_col})

    out = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values}).merge(best, on="cell_id", how="left")
    out[out_col] = out[out_col].fillna(fill_value)
    return out

# ---------- 1) Build 2004 raw visual baseline ----------
cand_cols = ["六大类", "用地性", "分类", "landuse", "LU", "Type", "NEW_LU"]

lu2004_raw = gpd.read_file(LANDUSE_FULL[2004])
if lu2004_raw.crs is None:
    lu2004_raw = lu2004_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu2004_raw.crs) != str(grid_clipped.crs):
    lu2004_raw = lu2004_raw.to_crs(grid_clipped.crs)

lu2004_col = next((c for c in cand_cols if c in lu2004_raw.columns), None)
if lu2004_col is None:
    raise ValueError(f"2004 landuse: cannot find class column. Columns={lu2004_raw.columns[:20].tolist()}")

lu2004_raw["RAW_VIS_2004"] = lu2004_raw[lu2004_col].apply(map_to_vis_class)
vis2004_tbl = majority_by_area_to_grid(
    grid_clipped,
    lu2004_raw[["geometry", "RAW_VIS_2004"]],
    "RAW_VIS_2004",
    "RAW_VIS_2004",
    fill_value="缺失"
)

# ---------- 2) Build observed 2017 class for correctness ----------
lu2017_raw = gpd.read_file(LANDUSE_FULL[2017])
if lu2017_raw.crs is None:
    lu2017_raw = lu2017_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu2017_raw.crs) != str(grid_clipped.crs):
    lu2017_raw = lu2017_raw.to_crs(grid_clipped.crs)

lu2017_col = next((c for c in cand_cols if c in lu2017_raw.columns), None)
if lu2017_col is None:
    raise ValueError(f"2017 landuse: cannot find class column. Columns={lu2017_raw.columns[:20].tolist()}")

lu2017_raw["OBS_VIS_2017"] = lu2017_raw[lu2017_col].apply(map_to_vis_class)
obs2017_tbl = majority_by_area_to_grid(
    grid_clipped,
    lu2017_raw[["geometry", "OBS_VIS_2017"]],
    "OBS_VIS_2017",
    "OBS_VIS_2017",
    fill_value="缺失"
)

# ---------- 3) Assemble visualization GeoDataFrame ----------
keep_cols = [
    "cell_id",
    "scope_2004_2017",
    "pred_update_prob_2004_2017",
    "pred_updated_gate_2004_2017",
    "pred_updated_final_2004_2017",
    "pred_update_type_2004_2017",
    "true_updated_2004_2017",
    "true_update_type_2004_2017",
    "pred_LU_2017",
    "pred_LU_2017_id",
    "pred_FAR_2017",
    "pred_BCR_2017",
    "pred_far_ratio_2004_2017",
    "pred_bcr_ratio_2004_2017",
    "pred_intensity_changed_2004_2017",
    "true_far_ratio_2004_2017",
    "true_bcr_ratio_2004_2017",
]
keep_cols = [c for c in keep_cols if c in pred_src_2017.columns]

full_gdf = (
    grid_clipped[["cell_id", "geometry"]]
    .merge(vis2004_tbl, on="cell_id", how="left")
    .merge(obs2017_tbl, on="cell_id", how="left")
    .merge(pred_src_2017[keep_cols], on="cell_id", how="left")
)

for c in ["FAR_2004", "BCR_2004", "FAR_2017", "BCR_2017"]:
    if c in df_all.columns and c not in full_gdf.columns:
        full_gdf = full_gdf.merge(df_all[["cell_id", c]], on="cell_id", how="left")

full_gdf["RAW_VIS_2004"] = full_gdf["RAW_VIS_2004"].fillna("缺失")
full_gdf["OBS_VIS_2017"] = full_gdf["OBS_VIS_2017"].fillna("缺失")
full_gdf["pred_LU_2017"] = full_gdf["pred_LU_2017"].fillna(full_gdf["RAW_VIS_2004"])

full_gdf["scope_2004_2017"] = full_gdf["scope_2004_2017"].fillna(0).astype(int)
full_gdf["pred_update_type_2004_2017"] = full_gdf["pred_update_type_2004_2017"].fillna("out_of_scope")
full_gdf["true_update_type_2004_2017"] = full_gdf["true_update_type_2004_2017"].fillna("out_of_scope")

full_gdf["is_scope_2004_2017"] = full_gdf["scope_2004_2017"].astype(bool)

full_gdf["is_pred_transform_2004_2017"] = (full_gdf["pred_update_type_2004_2017"] == "transform")
full_gdf["is_pred_renewal_2004_2017"] = (full_gdf["pred_update_type_2004_2017"] == "renewal")
full_gdf["is_pred_updated_any_2004_2017"] = full_gdf["pred_update_type_2004_2017"].isin(["transform", "renewal"])

full_gdf["is_true_transform_2004_2017"] = (full_gdf["true_update_type_2004_2017"] == "transform")
full_gdf["is_true_renewal_2004_2017"] = (full_gdf["true_update_type_2004_2017"] == "renewal")
full_gdf["is_true_updated_any_2004_2017"] = full_gdf["true_update_type_2004_2017"].isin(["transform", "renewal"])

# Full LU display:
# - in-scope predicted transform: predicted LU
# - in-scope predicted renewal / none: inherit 2004 visual class
# - out-of-scope: displayed as "Out of scope" for update maps; final LU keeps baseline but color is light grey in scope maps.
full_gdf["final_LU_2017_map"] = full_gdf["RAW_VIS_2004"].astype(str)
full_gdf.loc[full_gdf["is_pred_transform_2004_2017"], "final_LU_2017_map"] = (
    full_gdf.loc[full_gdf["is_pred_transform_2004_2017"], "pred_LU_2017"].astype(str)
)

full_gdf["plot_color_full_lu"] = full_gdf["final_LU_2017_map"].map(lambda k: ALL_COLORS_CN.get(k, FALLBACK))
full_gdf.loc[~full_gdf["is_scope_2004_2017"], "plot_color_full_lu"] = OUT_SCOPE_GREY

# ---------- 4) Map A: Predicted Transform-only LU, scope only ----------
plotA = full_gdf.copy()
plotA["plot_color"] = OUT_SCOPE_GREY
plotA.loc[plotA["is_scope_2004_2017"], "plot_color"] = GREY
plotA.loc[plotA["is_pred_transform_2004_2017"], "plot_color"] = (
    plotA.loc[plotA["is_pred_transform_2004_2017"], "pred_LU_2017"].map(lambda k: SIX_COLORS_CN.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA.plot(color=plotA["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2017) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present_transform = [
    c for c in SIX_COLORS_CN.keys()
    if ((plotA["is_pred_transform_2004_2017"]) & (plotA["pred_LU_2017"] == c)).any()
]
legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=SIX_COLORS_CN[c], edgecolor="none", label=CN2EN.get(c, c))
    for c in present_transform
]
place_legend_below(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR, "map_2017_scope_pred_transform_only_LU.png")
save_map(fig, outA)

# ---------- 5) Map B: Full extent LU, scope highlighted ----------
plotB = full_gdf.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB.plot(color=plotB["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2017) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=2004 Baseline", fontsize=14)
ax.set_axis_off()

present_all = [
    c for c in list(SIX_COLORS_CN.keys()) + list(OTHER_COLORS_CN.keys())
    if (plotB.loc[plotB["is_scope_2004_2017"], "final_LU_2017_map"] == c).any()
]
legend_items = [
    Patch(facecolor=ALL_COLORS_CN.get(c, FALLBACK), edgecolor="none", label=CN2EN.get(c, c))
    for c in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR, "map_2017_scope_full_extent_predicted_two_line_LU.png")
save_map(fig, outB)

# ---------- 6) Map C: Predicted-updated FAR, scope only ----------
plotC = full_gdf.copy()
mask_pred_updated_any = plotC["is_pred_updated_any_2004_2017"].astype(bool).values
plotC["far_show"] = np.nan
plotC.loc[mask_pred_updated_any, "far_show"] = plotC.loc[mask_pred_updated_any, "pred_FAR_2017"].astype(float)

vals_far = plotC["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC.loc[plotC["is_scope_2004_2017"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2017) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR, "map_2017_scope_pred_updated_pred_FAR.png")
    save_map(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- 7) Map D: Predicted-updated BCR, scope only ----------
plotD = full_gdf.copy()
plotD["bcr_show"] = np.nan
plotD.loc[mask_pred_updated_any, "bcr_show"] = plotD.loc[mask_pred_updated_any, "pred_BCR_2017"].astype(float)

vals_bcr = plotD["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD.loc[plotD["is_scope_2004_2017"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2017) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR, "map_2017_scope_pred_updated_pred_BCR.png")
    save_map(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- 8) Map E: Predicted update type, scope only ----------
plotE = full_gdf.copy()
UPDATE_TYPE_COLORS = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE["plot_color_update_type"] = plotE["pred_update_type_2004_2017"].map(lambda k: UPDATE_TYPE_COLORS.get(k, OUT_SCOPE_GREY))

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE.plot(color=plotE["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (2004-2017)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR, "map_2017_scope_pred_update_type_transform_renewal.png")
save_map(fig, outE)

# ---------- 9) Map F: Update type correctness, scope only ----------
plotF = full_gdf.copy()
plotF["type_correct_2004_2017"] = (
    plotF["pred_update_type_2004_2017"].astype(str)
    == plotF["true_update_type_2004_2017"].astype(str)
)

mask_scope = plotF["is_scope_2004_2017"].astype(bool).values
mask_relevant = (
    mask_scope
    & (
        plotF["true_update_type_2004_2017"].isin(["transform", "renewal"])
        | plotF["pred_update_type_2004_2017"].isin(["transform", "renewal"])
    ).values
)

plotF["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF.loc[mask_scope, "plot_color_type_correct"] = GREY
plotF.loc[mask_relevant & (plotF["type_correct_2004_2017"] == True), "plot_color_type_correct"] = GREEN
plotF.loc[mask_relevant & (plotF["type_correct_2004_2017"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF.plot(color=plotF["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR, "map_2017_scope_update_type_correct_wrong.png")
save_map(fig, outF)

# ---------- 10) Map G: True-transform target LU correctness, scope only ----------
plotG = full_gdf.copy()
mask_true_transform = plotG["is_true_transform_2004_2017"].astype(bool).values

plotG["is_correct_true_transform_LU_2017"] = np.nan
plotG.loc[mask_true_transform, "is_correct_true_transform_LU_2017"] = (
    (plotG.loc[mask_true_transform, "pred_update_type_2004_2017"].astype(str).values == "transform")
    & (
        plotG.loc[mask_true_transform, "pred_LU_2017"].astype(str).values
        == plotG.loc[mask_true_transform, "OBS_VIS_2017"].astype(str).values
    )
)

plotG["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG.loc[plotG["is_scope_2004_2017"], "plot_color_transform_lu_correct"] = GREY
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2017"] == True), "plot_color_transform_lu_correct"] = GREEN
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2017"] == False), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG.plot(color=plotG["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR, "map_2017_scope_true_transform_LU_correct_wrong.png")
save_map(fig, outG)

# ---------- 11) Stats + export ----------
scope_gdf = full_gdf.loc[full_gdf["is_scope_2004_2017"]].copy()

labels_update_type = ["none", "transform", "renewal"]

true_type_scope = scope_gdf["true_update_type_2004_2017"].astype(str).values
pred_type_scope = scope_gdf["pred_update_type_2004_2017"].astype(str).values

report_df = pd.DataFrame(
    classification_report(
        true_type_scope,
        pred_type_scope,
        labels=labels_update_type,
        target_names=["None", "Transform", "Renewal"],
        output_dict=True,
        zero_division=0
    )
).transpose()

cm_df = pd.DataFrame(
    confusion_matrix(true_type_scope, pred_type_scope, labels=labels_update_type),
    index=[f"True_{x}" for x in labels_update_type],
    columns=[f"Pred_{x}" for x in labels_update_type],
)

n_pred_transform = int((scope_gdf["pred_update_type_2004_2017"] == "transform").sum())
n_pred_renewal = int((scope_gdf["pred_update_type_2004_2017"] == "renewal").sum())
n_pred_none = int((scope_gdf["pred_update_type_2004_2017"] == "none").sum())

n_true_transform = int((scope_gdf["true_update_type_2004_2017"] == "transform").sum())
n_true_renewal = int((scope_gdf["true_update_type_2004_2017"] == "renewal").sum())
n_true_none = int((scope_gdf["true_update_type_2004_2017"] == "none").sum())

n_true_transform_correct = int((mask_true_transform & (plotG["is_correct_true_transform_LU_2017"] == True)).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2017 map stats =====")
print("Scope cells:", int(full_gdf["is_scope_2004_2017"].sum()))
print("Out-of-scope cells:", int((~full_gdf["is_scope_2004_2017"]).sum()))

print("\n[Predicted update type, scope only]")
print("Pred Transform:", n_pred_transform)
print("Pred Renewal:", n_pred_renewal)
print("Pred None:", n_pred_none)

print("\n[True update type, scope only]")
print("True Transform:", n_true_transform)
print("True Renewal:", n_true_renewal)
print("True None:", n_true_none)

print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

print("\n[Update type classification report: scope only]")
print(report_df)

print("\n[Update type confusion matrix: scope only]")
print(cm_df)

print("\nFinal LU top, scope only:")
print(scope_gdf["final_LU_2017_map"].value_counts().head(20))

print("\nAll predicted update type counts, including out_of_scope:")
print(full_gdf["pred_update_type_2004_2017"].value_counts())

out_gpkg = os.path.join(EXPORT_DIR, "suzhou_2017_scope_revised_two_line_visualization.gpkg")
full_gdf.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR, "suzhou_2017_scope_revised_two_line_attributes.csv")
full_gdf.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR, "update_type_classification_report_2017_scope.csv")
report_df.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR, "update_type_confusion_matrix_2017_scope.csv")
cm_df.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

# %% [markdown]
# ## 13.2 强度变化识别正确/错误图

# %%
# 原始代码单元格索引：58
# ============================================================
# 13.2) FAR/BCR intensity-change correctness map
# Scope:
# - Only evaluate cells with LU_2004 and LU_2017 both in six lineage classes
# Definition:
# - True intensity change = true FAR ratio >= 20% OR true BCR ratio >= 20%
# - Pred intensity change = pred FAR ratio >= 20% OR pred BCR ratio >= 20%
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_INTENSITY_2017 = globals().get(
    "EXPORT_DIR",
    os.path.join(DATA_DIR, "Exports/revised_two_line_2017_scope")
)
os.makedirs(EXPORT_DIR_INTENSITY_2017, exist_ok=True)

need_vars = ["full_gdf"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run Section 13.1 first.")

need_cols = [
    "scope_2004_2017",
    "true_far_ratio_2004_2017",
    "true_bcr_ratio_2004_2017",
    "pred_far_ratio_2004_2017",
    "pred_bcr_ratio_2004_2017",
]
missing_cols = [c for c in need_cols if c not in full_gdf.columns]
if missing_cols:
    raise RuntimeError(f"Missing required columns in full_gdf: {missing_cols}. Please run revised Section 12.5 and 13.1 first.")

INTENSITY_TAU_2017 = globals().get("UPDATE_TAU", 0.20)

GREEN = "#2ca02c"
RED = "#d62728"
GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
BLUE = "#1f77b4"
ORANGE = "#ff7f0e"

def place_legend_below_intensity(fig, ax, legend_items, ncol=1, y=-0.012, fontsize=11, bottom=0.08):
    fig.subplots_adjust(bottom=bottom)
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.95,
        columnspacing=0.9,
        handletextpad=0.28,
        borderaxespad=0.0
    )

def save_map_intensity(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

plotI = full_gdf.copy()

scope_mask = plotI["scope_2004_2017"].fillna(0).astype(int).astype(bool).values

true_far_ratio = pd.to_numeric(plotI["true_far_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio = pd.to_numeric(plotI["true_bcr_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio = pd.to_numeric(plotI["pred_far_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio = pd.to_numeric(plotI["pred_bcr_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change = (true_far_ratio >= INTENSITY_TAU_2017) | (true_bcr_ratio >= INTENSITY_TAU_2017)
pred_intensity_change = (pred_far_ratio >= INTENSITY_TAU_2017) | (pred_bcr_ratio >= INTENSITY_TAU_2017)

plotI["true_intensity_change_2004_2017"] = np.where(scope_mask, true_intensity_change.astype(int), -1)
plotI["pred_intensity_change_2004_2017"] = np.where(scope_mask, pred_intensity_change.astype(int), -1)

plotI["far_ratio_abs_error_2004_2017"] = np.nan
plotI["bcr_ratio_abs_error_2004_2017"] = np.nan
plotI.loc[scope_mask, "far_ratio_abs_error_2004_2017"] = np.abs(pred_far_ratio[scope_mask] - true_far_ratio[scope_mask])
plotI.loc[scope_mask, "bcr_ratio_abs_error_2004_2017"] = np.abs(pred_bcr_ratio[scope_mask] - true_bcr_ratio[scope_mask])

# ---------- Metrics ----------
y_true_int = true_intensity_change[scope_mask].astype(int)
y_pred_int = pred_intensity_change[scope_mask].astype(int)

acc_int = accuracy_score(y_true_int, y_pred_int) if len(y_true_int) else np.nan
report_int = classification_report(
    y_true_int,
    y_pred_int,
    labels=[0, 1],
    target_names=["No intensity change", "Intensity change >=20%"],
    digits=4,
    zero_division=0
)

cm_int = pd.DataFrame(
    confusion_matrix(y_true_int, y_pred_int, labels=[0, 1]),
    index=["True_no_change", "True_change"],
    columns=["Pred_no_change", "Pred_change"]
)

far_ratio_mae = float(np.nanmean(plotI.loc[scope_mask, "far_ratio_abs_error_2004_2017"]))
bcr_ratio_mae = float(np.nanmean(plotI.loc[scope_mask, "bcr_ratio_abs_error_2004_2017"]))

print("\n===== FAR/BCR intensity-change evaluation | 2004 -> 2017 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_2017:.2f}")
print(f"Intensity-change Accuracy = {acc_int:.4f}")
print(f"FAR change-ratio MAE      = {far_ratio_mae:.4f}")
print(f"BCR change-ratio MAE      = {bcr_ratio_mae:.4f}")
print("\n[Classification report]")
print(report_int)
print("\n[Confusion matrix]")
print(cm_int)

print("\n[Counts]")
print("Scope cells:", int(scope_mask.sum()))
print("True intensity changed:", int(y_true_int.sum()))
print("Pred intensity changed:", int(y_pred_int.sum()))

# ---------- Map A: Correct / wrong ----------
plotI["intensity_correct_2004_2017"] = np.nan
plotI.loc[scope_mask, "intensity_correct_2004_2017"] = (
    y_true_int == y_pred_int
)

plotI["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI.loc[scope_mask, "plot_color_intensity_correct"] = GREY
plotI.loc[scope_mask & (plotI["intensity_correct_2004_2017"] == True), "plot_color_intensity_correct"] = GREEN
plotI.loc[scope_mask & (plotI["intensity_correct_2004_2017"] == False), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI.plot(color=plotI["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (2004-2017)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_intensity(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_INTENSITY_2017, "map_2017_scope_intensity_change_correct_wrong.png")
save_map_intensity(fig, outA)

# ---------- Map B: Error type ----------
# 0 True Negative: true no change, pred no change
# 1 False Positive: true no change, pred change
# 2 False Negative: true change, pred no change
# 3 True Positive: true change, pred change
plotI["intensity_error_type_2004_2017"] = "out_of_scope"
plotI.loc[scope_mask & (~true_intensity_change) & (~pred_intensity_change), "intensity_error_type_2004_2017"] = "true_negative"
plotI.loc[scope_mask & (~true_intensity_change) & ( pred_intensity_change), "intensity_error_type_2004_2017"] = "false_positive"
plotI.loc[scope_mask & ( true_intensity_change) & (~pred_intensity_change), "intensity_error_type_2004_2017"] = "false_negative"
plotI.loc[scope_mask & ( true_intensity_change) & ( pred_intensity_change), "intensity_error_type_2004_2017"] = "true_positive"

ERROR_COLORS = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI["plot_color_intensity_error_type"] = plotI["intensity_error_type_2004_2017"].map(ERROR_COLORS)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI.plot(color=plotI["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (2004-2017)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_intensity(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outB = os.path.join(EXPORT_DIR_INTENSITY_2017, "map_2017_scope_intensity_change_error_type.png")
save_map_intensity(fig, outB)

# ---------- Export metrics and attributes ----------
out_report = os.path.join(EXPORT_DIR_INTENSITY_2017, "intensity_change_classification_report_2017_scope.txt")
with open(out_report, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2017:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae:.4f}\n\n")
    f.write(report_int)
    f.write("\n\n")
    f.write(cm_int.to_string())

print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_INTENSITY_2017, "intensity_change_confusion_matrix_2017_scope.csv")
cm_int.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_csv = os.path.join(EXPORT_DIR_INTENSITY_2017, "intensity_change_attributes_2017_scope.csv")
plotI.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

# Keep for later use
intensity_gdf_2017 = plotI.copy()

# %% [markdown]
# ## 13.3 成本收益

# %%
# 原始代码单元格索引：60
# ============================================================
# 13.3) Cost-benefit evaluation for Suzhou 2004 -> 2017
# Scope-limited revised two-line logic:
# - Only scope cells are considered:
#   LU_2004 and LU_2017 both in six lineage classes
# - Uses predicted update type: pred_update_type_2004_2017
# - out_of_scope cells are excluded from cost-benefit calculation
# ============================================================

import os
import numpy as np
import pandas as pd

EXPORT_DIR_CB_2017 = globals().get(
    "EXPORT_DIR",
    os.path.join(DATA_DIR, "Exports/revised_two_line_2017_scope")
)
os.makedirs(EXPORT_DIR_CB_2017, exist_ok=True)

need_vars = ["full_gdf", "df_all"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run the revised scope-limited Section 13.1 first.")

if "pred_update_type_2004_2017" not in full_gdf.columns:
    raise RuntimeError("full_gdf does not contain pred_update_type_2004_2017. Please run revised Section 13.1.")

if "scope_2004_2017" not in full_gdf.columns and "is_scope_2004_2017" not in full_gdf.columns:
    raise RuntimeError("full_gdf does not contain scope flag. Please run revised scope-limited Section 13.1.")

def _pick_first_existing_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _is_residential_class(s):
    s = str(s)
    return ("居住" in s) or ("Residential" in s)

def _is_commercial_class(s):
    s = str(s)
    return ("商业" in s) or ("Commercial" in s)

def _is_industrial_class(s):
    s = str(s)
    return ("工业" in s) or ("Industrial" in s)

def _is_infra_class(s):
    s = str(s)
    return ("基础设施" in s) or ("Infrastructure" in s) or ("Road" in s) or ("道路" in s)

def _is_public_class(s):
    s = str(s)
    return ("公服" in s) or ("公共服务" in s) or ("公共空间" in s) or ("Public" in s)

def _construction_unit_cost(lu):
    if _is_residential_class(lu):
        return 8500.0
    if _is_commercial_class(lu):
        return 9000.0
    if _is_industrial_class(lu):
        return 5000.0
    if _is_infra_class(lu):
        return 7000.0
    if _is_public_class(lu):
        return 6500.0
    return 4500.0

def _renovation_unit_cost(lu):
    if _is_residential_class(lu):
        return 1250.0
    if _is_commercial_class(lu):
        return 1800.0
    if _is_industrial_class(lu):
        return 2000.0
    if _is_infra_class(lu):
        return 2000.0
    if _is_public_class(lu):
        return 1800.0
    return 1000.0

def _demolition_unit_cost(lu):
    if _is_residential_class(lu):
        return 80.0
    if _is_industrial_class(lu):
        return 100.0
    return 50.0

def _compensation_unit_cost(lu):
    if _is_residential_class(lu):
        return 22000.0
    if _is_commercial_class(lu):
        return 20000.0
    if _is_industrial_class(lu):
        return 3000.0
    if _is_infra_class(lu):
        return 2800.0
    return 2500.0

def _land_revenue_unit_price(lu):
    if _is_residential_class(lu):
        return 18000.0
    if _is_commercial_class(lu):
        return 22000.0
    if _is_industrial_class(lu):
        return 3500.0
    return 0.0

def _renewal_value_unit_price(lu):
    if _is_residential_class(lu):
        return 3500.0
    if _is_commercial_class(lu):
        return 4500.0
    if _is_industrial_class(lu):
        return 1800.0
    if _is_public_class(lu):
        return 1200.0
    return 800.0

def evaluate_cost_benefit_scope_revised_two_line(
    gdf,
    base_lu_col,
    final_lu_col,
    pred_update_type_col,
    base_far_col,
    final_far_col,
    export_dir,
    tag,
):
    cb = gdf.copy()

    if "is_scope_2004_2017" in cb.columns:
        cb["_is_scope_"] = cb["is_scope_2004_2017"].astype(bool)
    elif "scope_2004_2017" in cb.columns:
        cb["_is_scope_"] = cb["scope_2004_2017"].astype(int).astype(bool)
    else:
        cb["_is_scope_"] = True

    cb["_is_transform_"] = cb["_is_scope_"] & cb[pred_update_type_col].astype(str).eq("transform")
    cb["_is_renewal_"] = cb["_is_scope_"] & cb[pred_update_type_col].astype(str).eq("renewal")
    cb["_is_updated_any_"] = cb["_is_transform_"] | cb["_is_renewal_"]

    cb["land_area_m2"] = cb.geometry.area.astype(float)

    cb[base_far_col] = pd.to_numeric(cb[base_far_col], errors="coerce").fillna(0).clip(lower=0)
    cb[final_far_col] = pd.to_numeric(cb[final_far_col], errors="coerce").fillna(cb[base_far_col]).clip(lower=0)

    cb["bld_area_base_m2"] = cb["land_area_m2"] * cb[base_far_col]
    cb["bld_area_final_m2"] = cb["land_area_m2"] * cb[final_far_col]
    cb["bld_area_delta_m2"] = cb["bld_area_final_m2"] - cb["bld_area_base_m2"]
    cb["bld_area_changed_abs_m2"] = cb["bld_area_delta_m2"].abs()

    base_lu = cb[base_lu_col].astype(str)
    final_lu = cb[final_lu_col].astype(str)

    demol_unit = base_lu.map(_demolition_unit_cost).astype(float)
    comp_unit = base_lu.map(_compensation_unit_cost).astype(float)
    cons_unit = final_lu.map(_construction_unit_cost).astype(float)
    renov_unit = final_lu.map(_renovation_unit_cost).astype(float)
    land_rev_unit = final_lu.map(_land_revenue_unit_price).astype(float)
    renewal_value_unit = final_lu.map(_renewal_value_unit_price).astype(float)

    cb["cost_demolition"] = np.where(cb["_is_transform_"], cb["bld_area_base_m2"] * demol_unit, 0.0)
    cb["cost_compensation"] = np.where(cb["_is_transform_"], cb["bld_area_base_m2"] * comp_unit, 0.0)
    cb["cost_construction"] = np.where(cb["_is_transform_"], cb["bld_area_final_m2"] * cons_unit, 0.0)
    cb["cost_renovation"] = np.where(cb["_is_renewal_"], cb["bld_area_changed_abs_m2"] * renov_unit, 0.0)

    cb["cost_green"] = np.where(
        cb["_is_transform_"],
        cb["land_area_m2"] * 0.04 * 600.0,
        np.where(cb["_is_renewal_"], cb["land_area_m2"] * 0.015 * 600.0, 0.0)
    )
    cb["cost_road"] = np.where(
        cb["_is_transform_"],
        cb["land_area_m2"] * 0.08 * 900.0,
        np.where(cb["_is_renewal_"], cb["land_area_m2"] * 0.02 * 900.0, 0.0)
    )

    cb["cost_total"] = (
        cb["cost_demolition"]
        + cb["cost_compensation"]
        + cb["cost_construction"]
        + cb["cost_renovation"]
        + cb["cost_green"]
        + cb["cost_road"]
    )

    cb["benefit_land_revenue"] = np.where(cb["_is_transform_"], cb["land_area_m2"] * land_rev_unit, 0.0)
    cb["benefit_renewal_value"] = np.where(cb["_is_renewal_"], cb["bld_area_changed_abs_m2"] * renewal_value_unit, 0.0)
    cb["benefit_total_gov"] = cb["benefit_land_revenue"] + cb["benefit_renewal_value"]

    cb["net_benefit_gov"] = cb["benefit_total_gov"] - cb["cost_total"]
    cb["roi_gov"] = np.where(cb["cost_total"] > 0, cb["net_benefit_gov"] / cb["cost_total"], np.nan)

    summary_rows = []
    for name, mask in {
        "Scope cells": cb["_is_scope_"],
        "Predicted Updated Any": cb["_is_updated_any_"],
        "Predicted Transform": cb["_is_transform_"],
        "Predicted Renewal": cb["_is_renewal_"],
    }.items():
        sub = cb.loc[mask]
        cost_sum = float(sub["cost_total"].sum())
        net_sum = float(sub["net_benefit_gov"].sum())
        summary_rows.append({
            "group": name,
            "n_cells": int(len(sub)),
            "land_area_m2": float(sub["land_area_m2"].sum()),
            "cost_total": cost_sum,
            "benefit_total_gov": float(sub["benefit_total_gov"].sum()),
            "net_benefit_gov": net_sum,
            "roi_gov": float(net_sum / cost_sum) if cost_sum > 0 else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows)

    out_summary = os.path.join(export_dir, f"cost_benefit_summary_{tag}.csv")
    out_cells = os.path.join(export_dir, f"predicted_updated_cells_cost_benefit_{tag}.csv")

    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    cb.loc[cb["_is_updated_any_"]].drop(columns="geometry").to_csv(out_cells, index=False, encoding="utf-8-sig")

    print(f"\n===== Cost-benefit summary | {tag} =====")
    print(summary_df)
    print("Saved summary:", out_summary)
    print("Saved predicted updated cells:", out_cells)

    return cb, summary_df

# ---------- Prepare input ----------
cb_input_2017 = full_gdf.copy()

base_far_col_2017 = _pick_first_existing_col(cb_input_2017, ["FAR_2004", "far_2004", "FAR2004"])
if base_far_col_2017 is None:
    src_far_col = _pick_first_existing_col(df_all, ["FAR_2004", "far_2004", "FAR2004"])
    if src_far_col is None:
        raise RuntimeError("Cannot find 2004 FAR column in full_gdf or df_all.")
    cb_input_2017 = cb_input_2017.merge(
        df_all[["cell_id", src_far_col]].rename(columns={src_far_col: "FAR_2004"}),
        on="cell_id",
        how="left"
    )
    base_far_col_2017 = "FAR_2004"

if "pred_FAR_2017" not in cb_input_2017.columns:
    raise RuntimeError("Cannot find pred_FAR_2017. Please run revised Section 13.1 first.")

cost_benefit_gdf_2017, cost_benefit_summary_2017 = evaluate_cost_benefit_scope_revised_two_line(
    gdf=cb_input_2017,
    base_lu_col="RAW_VIS_2004",
    final_lu_col="final_LU_2017_map",
    pred_update_type_col="pred_update_type_2004_2017",
    base_far_col=base_far_col_2017,
    final_far_col="pred_FAR_2017",
    export_dir=EXPORT_DIR_CB_2017,
    tag="scope_revised_two_line_2017"
)

# %% [markdown]
# # 14、SHAP（仅更新区域）

# %%
# 原始代码单元格索引：62
# ============================================================
# 14) SHAP analysis (Transform-only, Test set)
# - classifier: clf2_skl_upd
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR = os.path.join(DATA_DIR, "Exports/revised_two_line_2017_scope/SHAP_transform_only")
os.makedirs(EXPORT_DIR, exist_ok=True)

test_mask_np = data.test_mask.cpu().numpy()
transform_test = (df_all["update_type_2004_2017"].values[test_mask_np] == "transform")

Z_te_all = Z_full[test_mask_np]
y_te_all = data.y_cls.cpu().numpy()[test_mask_np]

Z_te_upd_full = Z_te_all[transform_test]
y_te_upd = y_te_all[transform_test]

if len(Z_te_upd_full) == 0:
    print("[Skip] No transform samples in test set.")
else:
    id_to_cls = {v: k for k, v in cls_to_id.items()}
    CN2EN_CLASS = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }
    class_names_en = [CN2EN_CLASS.get(id_to_cls[i], id_to_cls[i]) for i in range(num_classes)]

    y_pred_upd = clf2_skl_upd.predict(Z_te_upd_full)

    report_df = pd.DataFrame(
        classification_report(
            y_te_upd, y_pred_upd,
            labels=list(range(num_classes)),
            target_names=class_names_en,
            output_dict=True,
            zero_division=0
        )
    ).transpose()
    report_df.to_csv(os.path.join(EXPORT_DIR, "transform_only_classification_report_EN.csv"))

    cm = confusion_matrix(y_te_upd, y_pred_upd, labels=list(range(num_classes)))
    pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in class_names_en],
        columns=[f"Pred_{c}" for c in class_names_en],
    ).to_csv(os.path.join(EXPORT_DIR, "transform_only_confusion_matrix_EN.csv"))

    def pred_contribs(Zmat):
        d = xgb.DMatrix(Zmat, feature_names=feat_names)
        return clf2_skl_upd.get_booster().predict(d, pred_contribs=True)

    def normalize_multiclass_contribs(contribs, n_features_total, n_classes):
        arr = np.asarray(contribs)
        F = n_features_total
        C = n_classes
        Fp1 = F + 1

        if arr.ndim == 3:
            N, A, B = arr.shape
            if A == C and B == Fp1:
                return np.transpose(arr[:, :, :F], (0, 2, 1))
            if A == Fp1 and B == C:
                return arr[:, :F, :]
            if A == C and B == F:
                return np.transpose(arr, (0, 2, 1))
            if A == F and B == C:
                return arr
            raise ValueError(f"Unexpected SHAP shape: {arr.shape}")

        if arr.ndim == 2:
            N, M = arr.shape
            if M == Fp1 * C:
                resh = arr.reshape(N, C, Fp1)
                return np.transpose(resh[:, :, :F], (0, 2, 1))
            raise ValueError(f"Unexpected SHAP shape: {arr.shape}")

        raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

    x_idx = [i for i, n in enumerate(feat_names) if not n.startswith("emb_")]
    Z_te_upd = Z_te_upd_full[:, x_idx]
    x_feat_names = [feat_names[i] for i in x_idx]

    def feature_name_en(n):
        if n.startswith("LU"):
            year, cls = n.split("_", 1)
            return f"{year} land-use = {CN2EN_CLASS.get(cls, cls)}"
        if n.startswith("nbr") and "_cnt_" in n:
            year, rest = n.split("_cnt_", 1)
            return f"{year} neighbors ({CN2EN_CLASS.get(rest, rest)})"
        return n

    x_feat_names_en = [feature_name_en(n) for n in x_feat_names]

    contribs_full = pred_contribs(Z_te_upd_full)
    shap_full = normalize_multiclass_contribs(
        contribs_full,
        n_features_total=len(feat_names),
        n_classes=num_classes
    )
    shap_x = shap_full[:, x_idx, :]

    for c in range(num_classes):
        shap.summary_plot(
            shap_x[:, :, c],
            Z_te_upd,
            feature_names=x_feat_names_en,
            show=False,
            max_display=25,
            plot_size=(12, 6)
        )
        plt.title(f"SHAP Beeswarm — Transform-only — {class_names_en[c]}", fontsize=13)
        plt.tight_layout()
        safe_name = class_names_en[c].replace("/", "_").replace(" ", "_")
        plt.savefig(
            os.path.join(EXPORT_DIR, f"shap_beeswarm_transform_only_{safe_name}.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    print("Step 14 completed: Transform-only SHAP (English, emb removed)")

# %% [markdown]
# # 15、预测2024

# %% [markdown]
# ## 15.1 2024 任务配置 + 六大谱系映射

# %%
# 原始代码单元格索引：65
# 2024 Prediction Config (no pollution)
# Input: 1995/2004/2017 real data -> predict 2024 LU + FAR

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import math
import torch
import torch.nn.functional as F
from shapely.geometry import Point
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# ---- sanity (must exist from your earlier sections)
_need_2024 = ["grid_clipped", "res", "DATA_DIR"]
_missing_2024 = [k for k in _need_2024 if k not in globals()]
if _missing_2024:
    raise RuntimeError(f"Missing prerequisites: {_missing_2024}")

DATA_DIR_2024 = DATA_DIR  # reuse your base dir

REF_YEARS_2024 = [1995, 2004, 2017]
PRED_YEAR_2024 = 2024

# landuse gpkg
LANDUSE_GPKG_2024 = {
    1995: os.path.join(DATA_DIR_2024, "newlanduse1995.gpkg"),
    2004: os.path.join(DATA_DIR_2024, "newlanduse2004.gpkg"),
    2017: os.path.join(DATA_DIR_2024, "newlanduse2017.gpkg"),
    2024: os.path.join(DATA_DIR_2024, "newlanduse2024.gpkg"),
}

# syntax gpkg
SYNTAX_GPKG_2024 = {
    1995: os.path.join(DATA_DIR_2024, "spacesyntax1995.gpkg"),
    2004: os.path.join(DATA_DIR_2024, "spacesyntax2004.gpkg"),
    2017: os.path.join(DATA_DIR_2024, "spacesyntax2017.gpkg"),
}

# GHSL tifs for FAR
# - 1995 -> 1995
# - 2004 -> 2005
# - 2017 -> 2015
# - 2024 -> 2025 (approx)
SURFACE_TIF_2024 = {
    1995: os.path.join(DATA_DIR_2024, "Suzhou_Built_Surface_1995_UTM51N.tif"),
    2004: os.path.join(DATA_DIR_2024, "Suzhou_Built_Surface_2005_UTM51N.tif"),
    2017: os.path.join(DATA_DIR_2024, "Suzhou_Built_Surface_2015_UTM51N.tif"),
    2024: os.path.join(DATA_DIR_2024, "Suzhou_Built_Surface_2025_UTM51N.tif"),
}
VOLUME_TIF_2024 = {
    1995: os.path.join(DATA_DIR_2024, "Suzhou_Built_Volume_1995_UTM51N.tif"),
    2004: os.path.join(DATA_DIR_2024, "Suzhou_Built_Volume_2005_UTM51N.tif"),
    2017: os.path.join(DATA_DIR_2024, "Suzhou_Built_Volume_2015_UTM51N.tif"),
    2024: os.path.join(DATA_DIR_2024, "Suzhou_Built_Volume_2025_UTM51N.tif"),
}

def _exists(p):
    return (p is not None) and os.path.exists(p)

print("[15.1] Checking key files...")
for y in REF_YEARS_2024 + [2024]:
    for p in [LANDUSE_GPKG_2024[y], SURFACE_TIF_2024[y], VOLUME_TIF_2024[y]]:
        if not _exists(p):
            print("[Warn] missing:", p)

for y in REF_YEARS_2024:
    if not _exists(SYNTAX_GPKG_2024[y]):
        print("[Warn] missing syntax:", SYNTAX_GPKG_2024[y])

print("[15.1] Ready | grid:", len(grid_clipped), "| years:", REF_YEARS_2024, "->", PRED_YEAR_2024)

# %% [markdown]
# ## 15.2 格网主导用地表 lu_all_2024（1995/2004/2017/2024，六大谱系；其他=Missing）

# %%
# 原始代码单元格索引：67
# Six-lineage mapping (2024) — prefer “谱系分”, fallback “用地性”
# Missing token统一为中文“缺失”

SIX_CN_2024 = ["工业类","公服设施类","基础设施类","公共空间类","居住类","商业类"]
MISSING_TOKEN_2024 = "缺失"

def normalize_six_label_2024(v: str) -> str:
    if v is None:
        return MISSING_TOKEN_2024
    s = str(v).strip()
    if s == "" or s in ["None","未知","nan","NaN","Missing"]:
        return MISSING_TOKEN_2024

    # already normalized
    if s in SIX_CN_2024:
        return s

    # tolerant normalization
    if s in ["工业","工业用地","工业类"]:
        return "工业类"
    if s in ["公共服务用地","公共管理与公共服务用地","公服用地","公服设施用地","公服设施类","公服","公服设施"]:
        return "公服设施类"
    if s in ["公用设施用地","交通场站用地","基础设施用地","市政设施用地","基础设施类","基础设施","交通场站","公用设施"]:
        return "基础设施类"
    if s in ["公园绿地","绿地与开敞空间用地","绿地","开敞空间","公共空间类","公共空间","公园绿地类"]:
        return "公共空间类"
    if s in ["居住","居住用地","住宅用地","居住类"]:
        return "居住类"
    if s in ["商业","商业用地","商服用地","商服","商业类"]:
        return "商业类"

    return MISSING_TOKEN_2024

def pick_landuse_col_2024(gdf: gpd.GeoDataFrame) -> str:
    # prefer “谱系分”
    if "谱系分" in gdf.columns:
        return "谱系分"
    # then “用地性”
    if "用地性" in gdf.columns:
        return "用地性"
    # fallback candidates
    for c in ["六大类","分类","landuse","LU","Type","NEW_LU"]:
        if c in gdf.columns:
            return c
    raise ValueError(f"[15.2] cannot find landuse column. cols={gdf.columns.tolist()[:50]}")

def light_fix_geom_2024(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

def load_landuse_2024(path, target_crs):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs, allow_override=True)
    elif str(gdf.crs) != str(target_crs):
        gdf = gdf.to_crs(target_crs)
    gdf["geometry"] = gdf.geometry.apply(light_fix_geom_2024)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    return gdf

# %% [markdown]
# ## 15.3 GHSL 采样 → FAR（1995/2004/2017/2024真实 FAR）

# %%
# 原始代码单元格索引：69
# Majority LU on grid (1995/2004/2017/2024) — six classes + “缺失”
# Output: lu_all_2024 (cell_id + LU_YYYY + has_LU_YYYY)
def majority_landuse_area_max_allow_empty_2024(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry","NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id","geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": [MISSING_TOKEN_2024]*len(grid_gdf),
            f"has_LU_{year}": [0]*len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    best = ov.loc[ov.groupby("cell_id")["__area__"].idxmax(), ["cell_id","NEW_LU"]]
    best = best.rename(columns={"NEW_LU": f"LU_{year}"})
    best[f"has_LU_{year}"] = 1

    out = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values}).merge(best, on="cell_id", how="left")
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna(MISSING_TOKEN_2024)
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    return out

lu_all_2024 = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values})

for y in REF_YEARS_2024 + [2024]:
    gdf_y = load_landuse_2024(LANDUSE_GPKG_2024[y], grid_clipped.crs)
    col_y = pick_landuse_col_2024(gdf_y)
    gdf_y["NEW_LU"] = gdf_y[col_y].apply(normalize_six_label_2024)

    print(f"[15.3] year={y} use_col={col_y}")
    print(gdf_y["NEW_LU"].value_counts().head(10))

    tbl = majority_landuse_area_max_allow_empty_2024(grid_clipped, gdf_y[["geometry","NEW_LU"]], y)
    lu_all_2024 = lu_all_2024.merge(tbl, on="cell_id", how="left")

# 强制统一缺失 token（防止历史残留 “Missing”）
for y in REF_YEARS_2024 + [2024]:
    lu_all_2024[f"LU_{y}"] = lu_all_2024[f"LU_{y}"].replace({"Missing": MISSING_TOKEN_2024}).fillna(MISSING_TOKEN_2024)

print("[15.3] lu_all_2024:", lu_all_2024.shape)
print(lu_all_2024[[f"LU_{y}" for y in REF_YEARS_2024 + [2024]]].head())
print("[15.3] LU_2024 counts:", lu_all_2024["LU_2024"].value_counts().head(15).to_dict())

# %% [markdown]
# ## 15.4 构造 df_all_2024 + y（LU_2024 / FAR_2024）+ updated_2017_2024

# %%
# 原始代码单元格索引：71
# ============================================================
# 15.4) 构造 df_all_2024 + y
# Joint-update version:
# - Update = LU change OR FAR/BCR change
# - Transform = LU changes
# - Renewal = LU unchanged but FAR/BCR changes
# ============================================================

def sample_raster_values_2024(tif_path, xs, ys):
    with rasterio.open(tif_path) as src:
        nd = src.nodata
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))), dtype=np.float64, count=len(xs))
        vals = np.where(np.isnan(vals), 0.0, vals)
        if nd is not None:
            vals = np.where(vals == nd, 0.0, vals)
        vals = np.where(vals < 0, 0.0, vals)
        return vals

CELL_SIZE_2024 = float(res)
A_CELL_2024 = CELL_SIZE_2024 * CELL_SIZE_2024
H_STOREY_2024 = 3.3

UPDATE_TAU_2024 = 0.20
LINEAGE_SET_2024 = set(SIX_CN_2024)

xs_ = grid_clipped.geometry.centroid.x.values
ys_ = grid_clipped.geometry.centroid.y.values

ghsl_tbl_2024 = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values})
for y in REF_YEARS_2024 + [2024]:
    s = sample_raster_values_2024(SURFACE_TIF_2024[y], xs_, ys_)  # m2
    v = sample_raster_values_2024(VOLUME_TIF_2024[y], xs_, ys_)   # m3

    bcr = np.clip(s / A_CELL_2024, 0.0, 1.0)
    far = v / (A_CELL_2024 * H_STOREY_2024)

    ghsl_tbl_2024[f"BCR_{y}"] = bcr.astype(np.float32)
    ghsl_tbl_2024[f"FAR_{y}"] = far.astype(np.float32)

df_all_2024 = lu_all_2024.merge(ghsl_tbl_2024, on="cell_id", how="inner").copy()
N_2024 = len(df_all_2024)

labeled_mask_np_2024 = df_all_2024["LU_2024"].isin(LINEAGE_SET_2024).values

def compute_update_flags_2024(df, tau=0.20):
    valid = df["LU_2017"].isin(LINEAGE_SET_2024) & df["LU_2024"].isin(LINEAGE_SET_2024)
    lu_change = (df["LU_2017"] != df["LU_2024"]).values

    far_base = df["FAR_2017"].abs().values.astype(np.float32)
    far_next = df["FAR_2024"].abs().values.astype(np.float32)
    bcr_base = df["BCR_2017"].abs().values.astype(np.float32)
    bcr_next = df["BCR_2024"].abs().values.astype(np.float32)

    far_ratio = np.abs(far_next - far_base) / (far_base + 1e-6)
    bcr_ratio = np.abs(bcr_next - bcr_base) / (bcr_base + 1e-6)

    density_change = (far_ratio >= tau) | (bcr_ratio >= tau)
    updated = (valid.values & (lu_change | density_change)).astype(int)

    update_type = np.where(
        valid.values & lu_change, "transform",
        np.where(valid.values & density_change, "renewal", "none")
    )

    return updated, update_type, far_ratio, bcr_ratio, valid.values

updated_flag_2024, update_type_2024, far_ratio_1724, bcr_ratio_1724, valid_1724 = compute_update_flags_2024(
    df_all_2024,
    tau=UPDATE_TAU_2024
)

df_all_2024["updated_2017_2024"] = updated_flag_2024.astype(int)
df_all_2024["update_type_2017_2024"] = update_type_2024
df_all_2024["far_ratio_2017_2024"] = far_ratio_1724.astype(np.float32)
df_all_2024["bcr_ratio_2017_2024"] = bcr_ratio_1724.astype(np.float32)
df_all_2024["valid_2017_2024"] = valid_1724.astype(int)

updated_flag_2024 = df_all_2024["updated_2017_2024"].astype(int).values
y_far_2024 = df_all_2024["FAR_2024"].astype(np.float32).values
y_bcr_2024 = df_all_2024["BCR_2024"].astype(np.float32).values

print(f"[15.4] N={N_2024} | labeled(2024 six)={int(labeled_mask_np_2024.sum())}")
print("[15.4] updated counts:", pd.Series(updated_flag_2024).value_counts().to_dict())
print("[15.4] update type counts:")
print(df_all_2024["update_type_2017_2024"].value_counts())
print("[15.4] LU_2024 counts:", df_all_2024["LU_2024"].value_counts().head(12).to_dict())
print("[15.4] FAR/BCR columns ready:", [c for c in df_all_2024.columns if c.startswith("FAR_") or c.startswith("BCR_")])

# %% [markdown]
# ## 15.5 构造 X_2024（输入 1995/2004/2017：LU one-hot + FAR；先给最小可跑版）

# %%
# 原始代码单元格索引：73
# Build X_2024 (inputs: 1995/2004/2017)
# Output: X_2024 (DataFrame), y_land_2024 (np), cls_to_id_2024/id_to_cls_2024

def onehot_2024(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

# ---- y (固定六类字典，不再从出现类别推断)
cls_to_id_2024 = {k:i for i,k in enumerate(SIX_CN_2024)}
id_to_cls_2024 = {i:k for k,i in cls_to_id_2024.items()}
y_land_2024 = df_all_2024["LU_2024"].map(lambda x: cls_to_id_2024.get(x, -1)).astype(int).values

# ---- X parts
X_parts_2024 = []

# 1) history LU one-hot (1995/2004/2017)
for y in REF_YEARS_2024:
    X_parts_2024.append(onehot_2024(df_all_2024[f"LU_{y}"], f"LU{y}"))

# 2) history FAR numeric (1995/2004/2017)
X_parts_2024.append(df_all_2024[[f"FAR_{y}" for y in REF_YEARS_2024]].astype(np.float32))

# -------------------------------------------------
# 3) nbr counts on 8-neighborhood (1995/2004/2017, Missing not counted)
# -------------------------------------------------
minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)
cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})
pos_map = {(r,c): cid for cid,r,c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all_2024["cell_id"].values
cid_to_idx = {cid:i for i,cid in enumerate(cid_order)}
cid_to_rc  = {cid:(r,c) for cid,r,c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

X_nbr_list_2024 = []
for y in REF_YEARS_2024:
    s = df_all_2024[f"LU_{y}"].astype(str).values
    cats = [c for c in SIX_CN_2024 if c in set(s)]  # only six; keep stable order
    cls2id = {k:i for i,k in enumerate(cats)}
    K = len(cats)

    lab = np.array([cls2id.get(v, -1) for v in s], dtype=int)
    counts = np.zeros((len(df_all_2024), K), dtype=np.float32)

    for i, cid in enumerate(cid_order):
        r,c = cid_to_rc[cid]
        for dr,dc in DIRS:
            nbr = pos_map.get((r+dr, c+dc))
            if nbr is None:
                continue
            j = cid_to_idx.get(nbr, None)
            if j is None:
                continue
            k = lab[j]
            if k >= 0:
                counts[i,k] += 1.0

    cols_cnt = [f"nbr{y}_cnt_{name}" for name in cats]
    X_nbr_list_2024.append(pd.DataFrame(counts, columns=cols_cnt).astype(np.float32))

X_parts_2024.append(pd.concat(X_nbr_list_2024, axis=1))

# -------------------------------------------------
# 4) syntax features (1995/2004/2017) from gpkg -> grid
# -------------------------------------------------
def syntax_from_gpkg_for_year_2024(year):
    path = SYNTAX_GPKG_2024.get(year, None)
    if path is None or (not os.path.exists(path)):
        return pd.DataFrame({"cell_id": cid_order})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(grid_clipped.crs, allow_override=True)
    elif str(ss.crs) != str(grid_clipped.crs):
        ss = ss.to_crs(grid_clipped.crs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": cid_order})

    numeric_cols = [c for c in ss.columns if c!="geometry" and np.issubdtype(ss[c].dtype, np.number)]
    if not numeric_cols:
        return pd.DataFrame({"cell_id": cid_order})

    ss2 = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss2, grid_clipped[["cell_id","geometry"]], how="intersection")
        inter["wlen"] = inter.geometry.length.astype("float64")
    except Exception:
        ss2["centroid"] = ss2.geometry.centroid
        pts = ss2.set_geometry("centroid")
        inter = gpd.sjoin(pts, grid_clipped[["cell_id","geometry"]], how="inner", predicate="within")
        inter["wlen"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": cid_order})

    def agg(g):
        L = g["wlen"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["wlen"]) if L>0 else g[c].mean()
        return pd.Series(out)

    aggdf = inter.groupby("cell_id").apply(agg).reset_index()
    aggdf = aggdf.rename(columns={c: f"{c}_{year}" for c in numeric_cols})
    out = pd.DataFrame({"cell_id": cid_order}).merge(aggdf, on="cell_id", how="left").fillna(0.0)
    return out

X_syn_list_2024 = []
for y in REF_YEARS_2024:
    tmp = syntax_from_gpkg_for_year_2024(y)
    X_syn_list_2024.append(tmp.drop(columns=["cell_id"]).astype(np.float32))
X_parts_2024.append(pd.concat(X_syn_list_2024, axis=1))

# -------------------------------------------------
# 5) distance features (1995/2004/2017) + dist_center
# -------------------------------------------------
def to_points_any(gdf):
    if gdf is None or len(gdf)==0:
        return gpd.GeoDataFrame(geometry=[], crs=grid_clipped.crs)
    pts = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        gt = g.geom_type
        if gt in ["Polygon","MultiPolygon"]:
            pts.append(g.centroid)
        elif gt in ["LineString","MultiLineString"]:
            pts.append(g.interpolate(0.5, normalized=True))
        else:
            pts.append(g.representative_point())
    return gpd.GeoDataFrame(geometry=pts, crs=gdf.crs)

def nearest_dist(query_xy, ref_pts):
    if ref_pts is None or len(ref_pts)==0:
        return np.full((len(query_xy),), 10000.0, dtype=np.float32)
    ref_xy = np.c_[ref_pts.geometry.x.values, ref_pts.geometry.y.values]
    kd = KDTree(ref_xy)
    d,_ = kd.query(query_xy, k=1)
    return d[:,0].astype(np.float32)

cent_xy = np.c_[cent.x.values, cent.y.values].astype(np.float64)

dist_parts = []
for y in REF_YEARS_2024:
    gdf_full = load_landuse_2024(LANDUSE_GPKG_2024[y], grid_clipped.crs)
    col_y = pick_landuse_col_2024(gdf_full)
    gdf_full["NEW_LU"] = gdf_full[col_y].apply(normalize_six_label_2024)

    trans = gdf_full[gdf_full["NEW_LU"]=="基础设施类"]
    pub   = gdf_full[gdf_full["NEW_LU"]=="公服设施类"]

    d_trans = nearest_dist(cent_xy, to_points_any(trans))
    d_pub   = nearest_dist(cent_xy, to_points_any(pub))

    dist_parts.append(pd.DataFrame({f"dist_trans_{y}": d_trans, f"dist_public_{y}": d_pub}).astype(np.float32))

center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped.crs).iloc[0]
dist_center = np.sqrt((cent_xy[:,0]-center_pt.x)**2 + (cent_xy[:,1]-center_pt.y)**2).astype(np.float32)

X_parts_2024.append(pd.concat(dist_parts + [pd.DataFrame({"dist_center": dist_center})], axis=1).astype(np.float32))

# ---- final X_2024
X_2024 = pd.concat(X_parts_2024, axis=1).fillna(0.0).astype(np.float32)
X_2024.columns = X_2024.columns.map(str)
X_2024 = X_2024.loc[:, ~pd.Index(X_2024.columns).duplicated(keep="last")].copy()

print("[15.5] X_2024:", X_2024.shape, "| labeled y:", int((y_land_2024>=0).sum()))

# %% [markdown]
# ## 15.6 构图 + 训练 GNN 多任务（分类 LU_2024 + 回归 FAR_2024）

# %%
# 原始代码单元格索引：75
# ============================================================
# 15.6) GNN multitask for 2024
# Joint-update aligned:
# - split by update_type: transform / renewal / none
# - GNN still learns representation on all labeled cells
# - downstream LU classifier is transform-only in 15.7
# ============================================================

USE_EDGE_WEIGHTS_2024 = True
ALPHA_2024 = 1.5
BETA_FAR_2024 = 0.25

edges, weights = [], []
rc_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

for r, c, cid in zip(rc_df["r"], rc_df["c"], rc_df["cell_id"]):
    for dr, dc in DIRS:
        nbr = rc_map.get((r + dr, c + dc))
        if nbr is None:
            continue
        edges.append([cid, nbr])
        dist = math.sqrt(dr * dr + dc * dc)
        w = (1.0 / dist) if USE_EDGE_WEIGHTS_2024 else 1.0
        weights.append(w)

edges = np.array(edges, dtype=np.int64).T
edge_weight = np.array(weights, dtype=np.float32)

cid_order_2024 = df_all_2024["cell_id"].values
id2idx_2024 = {cid: i for i, cid in enumerate(cid_order_2024)}

edge_index_np = np.vectorize(lambda x: id2idx_2024.get(x, -1))(edges)
mask_ok = (edge_index_np[0] >= 0) & (edge_index_np[1] >= 0)

edge_index_2024 = torch.tensor(edge_index_np[:, mask_ok], dtype=torch.long)
edge_weight_2024 = torch.tensor(edge_weight[mask_ok], dtype=torch.float32)

x = torch.tensor(X_2024.values, dtype=torch.float32)
y_cls = torch.tensor(y_land_2024, dtype=torch.long)
y_far = torch.tensor(y_far_2024, dtype=torch.float32).unsqueeze(1)
upd = torch.tensor(updated_flag_2024, dtype=torch.long)

update_type_np_2024 = df_all_2024["update_type_2017_2024"].astype(str).values
update_type_code_2024 = np.full(len(df_all_2024), -1, dtype=np.int64)
update_type_code_2024[update_type_np_2024 == "none"] = 0
update_type_code_2024[update_type_np_2024 == "renewal"] = 1
update_type_code_2024[update_type_np_2024 == "transform"] = 2
update_type_code_2024 = torch.tensor(update_type_code_2024, dtype=torch.long)

data_2024 = Data(x=x, edge_index=edge_index_2024, edge_weight=edge_weight_2024)
data_2024.y_cls = y_cls
data_2024.y_far = y_far
data_2024.updated = upd
data_2024.update_type = update_type_code_2024

# ---- split by update_type: transform / renewal / none
rng = np.random.default_rng(42)
idx_all = np.where(labeled_mask_np_2024)[0]
type_all = update_type_np_2024[idx_all]

idx_tr, idx_te = [], []
for g in ["transform", "renewal", "none"]:
    grp = idx_all[type_all == g]
    if len(grp) == 0:
        continue
    perm = rng.permutation(grp)
    n_te = max(1, int(0.2 * len(grp))) if len(grp) >= 5 else max(1, int(0.2 * len(grp)))
    idx_te.append(perm[:n_te])
    idx_tr.append(perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

N = len(df_all_2024)
train_mask_2024 = torch.zeros(N, dtype=torch.bool)
test_mask_2024 = torch.zeros(N, dtype=torch.bool)
train_mask_2024[idx_tr] = True
test_mask_2024[idx_te] = True

data_2024.train_mask = train_mask_2024
data_2024.test_mask = test_mask_2024

print(f"[15.6] N={N} | labeled={len(idx_all)} | classes={len(SIX_CN_2024)}")
print(f"[15.6 Split] Train={train_mask_2024.sum().item()} | Test={test_mask_2024.sum().item()}")
for g in ["transform", "renewal", "none"]:
    print(f"[15.6 Split] {g}: train={int(np.sum(update_type_np_2024[idx_tr] == g))} | test={int(np.sum(update_type_np_2024[idx_te] == g))}")

# ---- scaling
binary_cols_2024 = [c for c in X_2024.columns if c.startswith(("LU1995_", "LU2004_", "LU2017_"))]
cont_cols_2024 = [c for c in X_2024.columns if c not in set(binary_cols_2024)]

scaler_2024 = StandardScaler()
scaler_2024.fit(X_2024.loc[idx_tr, cont_cols_2024])

X_scaled = X_2024.copy()
X_scaled.loc[:, cont_cols_2024] = scaler_2024.transform(X_scaled[cont_cols_2024])
X_2024 = X_scaled.astype(np.float32)
data_2024.x = torch.tensor(X_2024.values, dtype=torch.float32)

print(f"[15.6 Scaling] binary={len(binary_cols_2024)} | continuous={len(cont_cols_2024)}")

# ---- class weights
y_train_np = y_land_2024[idx_tr]
counts = np.bincount(y_train_np, minlength=len(SIX_CN_2024))
counts = np.where(counts == 0, 1, counts)
w = 1.0 / (np.sqrt(counts) + 1e-6)
w = w / np.mean(w)
cls_weights_2024 = torch.tensor(w.astype(np.float32))

def focal_loss(logits, targets, class_weight=None, gamma=1.8):
    log_prob = F.log_softmax(logits, dim=1)
    prob = torch.exp(log_prob)
    pt = prob[range(len(targets)), targets]
    fl = -(1 - pt) ** gamma * log_prob[range(len(targets)), targets]
    if class_weight is not None:
        fl = fl * class_weight[targets]
    return fl.mean()

class MultiTaskGCN_2024(torch.nn.Module):
    def __init__(self, in_dim, hid=128, num_classes=6):
        super().__init__()
        self.g1 = GCNConv(in_dim, hid)
        self.g2 = GCNConv(hid, hid)
        self.cls = torch.nn.Linear(hid, num_classes)
        self.far = torch.nn.Linear(hid, 1)
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight):
        h = torch.relu(self.g1(x, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        h = torch.relu(self.g2(h, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        return self.cls(h), self.far(h), h

model_2024 = MultiTaskGCN_2024(data_2024.x.shape[1], hid=128, num_classes=len(SIX_CN_2024))
opt_2024 = torch.optim.Adam(model_2024.parameters(), lr=1e-3, weight_decay=5e-4)
mse_2024 = torch.nn.MSELoss()

@torch.no_grad()
def eval_groups_2024():
    model_2024.eval()
    logits, far_hat, _ = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

    test_ids = torch.where(data_2024.test_mask)[0]
    if len(test_ids) == 0:
        return {"acc_all": np.nan, "mse_far": np.nan, "acc_upd": np.nan, "acc_nup": np.nan, "acc_transform": np.nan, "acc_renewal": np.nan, "acc_none": np.nan, "hm": np.nan}

    pred = logits[test_ids].argmax(dim=1)
    true = data_2024.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()
    mse_far = mse_2024(far_hat[test_ids], data_2024.y_far[test_ids]).item()

    upd_mask = data_2024.updated[test_ids] == 1
    nup_mask = data_2024.updated[test_ids] == 0
    transform_mask = data_2024.update_type[test_ids] == 2
    renewal_mask = data_2024.update_type[test_ids] == 1
    none_mask = data_2024.update_type[test_ids] == 0

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        return (pred[mask] == true[mask]).float().mean().item()

    acc_upd = acc(upd_mask)
    acc_nup = acc(nup_mask)
    acc_transform = acc(transform_mask)
    acc_renewal = acc(renewal_mask)
    acc_none = acc(none_mask)

    if np.isnan(acc_upd) and np.isnan(acc_nup):
        hm = np.nan
    elif np.isnan(acc_upd):
        hm = acc_nup
    elif np.isnan(acc_nup):
        hm = acc_upd
    else:
        hm = 2 * acc_upd * acc_nup / (acc_upd + acc_nup + 1e-9)

    return {
        "acc_all": acc_all,
        "mse_far": mse_far,
        "acc_upd": acc_upd,
        "acc_nup": acc_nup,
        "acc_transform": acc_transform,
        "acc_renewal": acc_renewal,
        "acc_none": acc_none,
        "hm": hm,
    }

best_2024 = {"score": -1e9, "state": None}

for epoch in range(1, 151):
    model_2024.train()
    opt_2024.zero_grad()

    logits, far_hat, _ = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

    loss_cls = focal_loss(
        logits[data_2024.train_mask],
        data_2024.y_cls[data_2024.train_mask],
        class_weight=cls_weights_2024
    )
    loss_far = mse_2024(
        far_hat[data_2024.train_mask],
        data_2024.y_far[data_2024.train_mask]
    )

    loss = ALPHA_2024 * loss_cls + BETA_FAR_2024 * loss_far
    loss.backward()
    opt_2024.step()

    if epoch % 10 == 0:
        met = eval_groups_2024()
        print(
            f"Ep{epoch:03d} loss={loss:.4f} acc={met['acc_all']:.3f} "
            f"transform={met['acc_transform']} renewal={met['acc_renewal']} none={met['acc_none']} "
            f"HM={met['hm']} | MSE_FAR={met['mse_far']:.4f}"
        )

        score = met["hm"] if not np.isnan(met["hm"]) else met["acc_all"]
        if best_2024["state"] is None or score > best_2024["score"]:
            best_2024["score"] = score
            best_2024["state"] = {k: v.detach().cpu().clone() for k, v in model_2024.state_dict().items()}

model_2024.load_state_dict(best_2024["state"])
met = eval_groups_2024()

print("\n===== 15.6 Best (joint-update aligned) =====")
print(f"Acc={met['acc_all']:.3f} | Updated={met['acc_upd']} | Non-updated={met['acc_nup']} | HM={met['hm']}")
print(f"Transform={met['acc_transform']} | Renewal={met['acc_renewal']} | None={met['acc_none']} | MSE_FAR={met['mse_far']:.4f}")

# %% [markdown]
# ## 15.7  取 GNN embedding + 拼接 Z_2024=[h||X]

# %%
# 原始代码单元格索引：77
# ============================================================
# 15.7) 2024 aligned pipeline, scope-limited
# Scope:
# - Only cells with LU_2017 and LU_2024 both in six lineage classes
# - Update potential model: Updated = Transform OR Renewal, scope only
# - Transform-only XGB classifier on Z=[h||X]
# - FAR + BCR regressors
# ============================================================



from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import pandas as pd
import torch
import os

UPDATE_THRESHOLD_2024 = 0.50
UPDATE_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)

# ---------- A) GNN embedding / Z=[h||X] ----------
model_2024.eval()
with torch.no_grad():
    logits, far_hat, h = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

emb_2024 = h.cpu().numpy().astype(np.float32)
far_pred_2024_gnn = far_hat.squeeze(1).cpu().numpy().astype(np.float32)

Z_full_2024 = np.hstack([emb_2024, X_2024.values.astype(np.float32)]).astype(np.float32)
Z_full_2024 = np.nan_to_num(Z_full_2024, nan=0.0, posinf=0.0, neginf=0.0)

emb_names_2024 = [f"emb_{i}" for i in range(emb_2024.shape[1])]
x_feat_names_2024 = list(X_2024.columns.map(str))
feat_names_2024 = emb_names_2024 + x_feat_names_2024

train_mask_np_2024 = data_2024.train_mask.cpu().numpy()
test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
y_all_2024 = data_2024.y_cls.cpu().numpy()

# ---------- B) Update potential model, scope only ----------
X_np_2024 = X_2024.values.astype(np.float32)
y_upd_all_2024 = df_all_2024["updated_2017_2024"].values.astype(int)

scope_mask_2017_2024 = (df_all_2024["valid_2017_2024"].values == 1)
df_all_2024["scope_2017_2024"] = scope_mask_2017_2024.astype(int)

idx_tr2_2024 = np.array([i for i in np.where(train_mask_np_2024)[0] if scope_mask_2017_2024[i]], dtype=int)
idx_te2_2024 = np.array([i for i in np.where(test_mask_np_2024)[0] if scope_mask_2017_2024[i]], dtype=int)

X_train_2024 = X_np_2024[idx_tr2_2024]
X_test_2024 = X_np_2024[idx_te2_2024]
y_train_2024 = y_upd_all_2024[idx_tr2_2024]
y_test_2024 = y_upd_all_2024[idx_te2_2024]

print("[15.7][UpdatePotential] Scope cells:", int(scope_mask_2017_2024.sum()), "/", len(df_all_2024))
print("[15.7][UpdatePotential] X_train:", X_train_2024.shape, "| X_test:", X_test_2024.shape)
print("[15.7][UpdatePotential] y_train pos-ratio:", y_train_2024.mean() if len(y_train_2024) else None)

pos_ratio_2024 = float(y_train_2024.mean()) if len(y_train_2024) and y_train_2024.mean() > 0 else 0.1
w_pos_2024 = 0.5 / max(pos_ratio_2024, 1e-6)
w_neg_2024 = 0.5 / max(1 - pos_ratio_2024, 1e-6)
sample_weight_2024 = np.where(y_train_2024 == 1, w_pos_2024, w_neg_2024).astype(np.float32)

xgb_potential_2024 = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

xgb_potential_2024.fit(
    X_train_2024,
    y_train_2024,
    sample_weight=sample_weight_2024,
    eval_set=[(X_train_2024, y_train_2024), (X_test_2024, y_test_2024)],
    verbose=False
)

y_prob_test_2024 = xgb_potential_2024.predict_proba(X_test_2024)[:, 1] if len(X_test_2024) else np.array([])
y_pred_test_2024 = (y_prob_test_2024 >= UPDATE_THRESHOLD_2024).astype(int) if len(y_prob_test_2024) else np.array([])

acc_upd_model_2024 = accuracy_score(y_test_2024, y_pred_test_2024) if len(y_test_2024) else np.nan
auc_upd_model_2024 = roc_auc_score(y_test_2024, y_prob_test_2024) if len(np.unique(y_test_2024)) > 1 else float("nan")

print("\n[15.7][更新潜力模型 2017->2024 | Scope: 六大 -> 六大 | LU+FAR/BCR] 测试集：")
print(f"Threshold={UPDATE_THRESHOLD_2024:.2f}")
print(f"Accuracy={acc_upd_model_2024:.3f} | AUC={auc_upd_model_2024:.3f}")
if len(y_test_2024):
    print(classification_report(y_test_2024, y_pred_test_2024, digits=3))

update_prob_2024_full = xgb_potential_2024.predict_proba(X_np_2024)[:, 1].astype(np.float32)
pred_updated_gate_2017_2024 = np.zeros(len(df_all_2024), dtype=int)
pred_updated_gate_2017_2024[scope_mask_2017_2024] = (
    update_prob_2024_full[scope_mask_2017_2024] >= UPDATE_THRESHOLD_2024
).astype(int)

df_all_2024["pred_update_prob_2017_2024"] = update_prob_2024_full
df_all_2024["pred_updated_gate_2017_2024"] = pred_updated_gate_2017_2024

print("\n[15.7] Full-node predicted updated counts, scope-limited:")
print(pd.Series(pred_updated_gate_2017_2024).value_counts().sort_index())
print("\n[15.7] Scope counts:")
print(pd.Series(np.where(scope_mask_2017_2024, "scope", "out_of_scope")).value_counts())

potential_model_path_2024 = os.path.join(DATA_DIR_2024, "xgb_potential_2024_scope_LU_BCR_FAR20.json")
xgb_potential_2024.save_model(potential_model_path_2024)
print("Saved:", potential_model_path_2024)

# ---------- C) Transform-only classifier ----------
transform_np_2024 = (
    scope_mask_2017_2024
    & (df_all_2024["update_type_2017_2024"].astype(str).values == "transform")
)

idx_upd_tr_2024 = np.where(train_mask_np_2024 & transform_np_2024)[0]
idx_upd_te_2024 = np.where(test_mask_np_2024 & transform_np_2024)[0]

print("\n[15.7][Transform-only] train transform:", len(idx_upd_tr_2024), "| test transform:", len(idx_upd_te_2024))

if len(idx_upd_tr_2024) == 0 or len(idx_upd_te_2024) == 0:
    raise RuntimeError("[15.7] No transform samples in train/test split. Cannot train transform-only head.")

Z_tr_upd_2024 = Z_full_2024[idx_upd_tr_2024]
Z_te_upd_2024 = Z_full_2024[idx_upd_te_2024]

y_tr_upd_2024_global = y_all_2024[idx_upd_tr_2024]
y_te_upd_2024_global = y_all_2024[idx_upd_te_2024]

present_global_classes_2024 = sorted(np.unique(y_tr_upd_2024_global).tolist())
global_to_local_2024 = {g: i for i, g in enumerate(present_global_classes_2024)}
local_to_global_2024 = {i: g for g, i in global_to_local_2024.items()}

y_tr_upd_2024 = np.array([global_to_local_2024[g] for g in y_tr_upd_2024_global], dtype=int)
y_te_upd_2024 = np.array([global_to_local_2024.get(g, -1) for g in y_te_upd_2024_global], dtype=int)

num_local_classes_2024 = len(present_global_classes_2024)

print("[15.7][Transform-only] present_global_classes_2024:", present_global_classes_2024)
print("[15.7][Transform-only] local class count:", num_local_classes_2024)

cls_counts_upd_2024 = np.bincount(y_tr_upd_2024, minlength=num_local_classes_2024).astype(np.float32)
cls_counts_upd_2024 = np.where(cls_counts_upd_2024 == 0, 1.0, cls_counts_upd_2024)
cls_w_2024 = 1.0 / np.sqrt(cls_counts_upd_2024)
cls_w_2024 = cls_w_2024 / cls_w_2024.mean()
w_tr_upd_2024 = cls_w_2024[y_tr_upd_2024].astype(np.float32)

clf2_skl_2024 = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    num_class=num_local_classes_2024,
    tree_method="hist",
    eval_metric="mlogloss",
    n_jobs=-1,
    random_state=42
)

clf2_skl_2024.fit(Z_tr_upd_2024, y_tr_upd_2024, sample_weight=w_tr_upd_2024)

pred_te_upd_2024_local = clf2_skl_2024.predict(Z_te_upd_2024).astype(int)
pred_te_upd_2024_global = np.array([local_to_global_2024[i] for i in pred_te_upd_2024_local], dtype=int)

valid_mask_te_2024 = y_te_upd_2024 >= 0
acc_transform_only_2024 = (
    (pred_te_upd_2024_global[valid_mask_te_2024] == y_te_upd_2024_global[valid_mask_te_2024]).mean()
    if valid_mask_te_2024.sum() > 0 else float("nan")
)

print(f"[15.7][Transform-only] XGB(h+X) | Accuracy={acc_transform_only_2024:.3f}")

# ---------- D) FAR + BCR regressors ----------
Z_tr_full_2024 = Z_full_2024[train_mask_np_2024]
Z_te_full_2024 = Z_full_2024[test_mask_np_2024]

y_far_all_2024 = df_all_2024["FAR_2024"].values.astype(np.float32)
far_reg_2024 = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)
far_reg_2024.fit(Z_tr_full_2024, y_far_all_2024[train_mask_np_2024])
far_pred_2024_full = far_reg_2024.predict(Z_full_2024).astype(np.float32)
far_pred_2024_full = np.clip(far_pred_2024_full, 0, None)

pred_far_te_2024 = far_reg_2024.predict(Z_te_full_2024).astype(np.float32) if len(Z_te_full_2024) else np.array([])
pred_far_te_2024 = np.clip(pred_far_te_2024, 0, None)
mse_far_2024 = float(np.mean((pred_far_te_2024 - y_far_all_2024[test_mask_np_2024]) ** 2)) if len(pred_far_te_2024) else np.nan
mae_far_2024 = float(np.mean(np.abs(pred_far_te_2024 - y_far_all_2024[test_mask_np_2024]))) if len(pred_far_te_2024) else np.nan

y_bcr_all_2024 = df_all_2024["BCR_2024"].values.astype(np.float32)
bcr_reg_2024 = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)
bcr_reg_2024.fit(Z_tr_full_2024, y_bcr_all_2024[train_mask_np_2024])
bcr_pred_2024_full = bcr_reg_2024.predict(Z_full_2024).astype(np.float32)
bcr_pred_2024_full = np.clip(bcr_pred_2024_full, 0, 1)

pred_bcr_te_2024 = bcr_reg_2024.predict(Z_te_full_2024).astype(np.float32) if len(Z_te_full_2024) else np.array([])
pred_bcr_te_2024 = np.clip(pred_bcr_te_2024, 0, 1)
mse_bcr_2024 = float(np.mean((pred_bcr_te_2024 - y_bcr_all_2024[test_mask_np_2024]) ** 2)) if len(pred_bcr_te_2024) else np.nan
mae_bcr_2024 = float(np.mean(np.abs(pred_bcr_te_2024 - y_bcr_all_2024[test_mask_np_2024]))) if len(pred_bcr_te_2024) else np.nan

print(f"[15.7][FAR-2024 head] Test MSE={mse_far_2024:.4f} | MAE={mae_far_2024:.4f}")
print(f"[15.7][BCR-2024 head] Test MSE={mse_bcr_2024:.4f} | MAE={mae_bcr_2024:.4f}")
print("[15.7][FAR range]:", float(far_pred_2024_full.min()), float(far_pred_2024_full.max()))
print("[15.7][BCR range]:", float(bcr_pred_2024_full.min()), float(bcr_pred_2024_full.max()))

# %% [markdown]
# ## 15.8 全节点预测（pred_LU_2024 / pred_conf_2024 / pred_FAR_2024）

# %%
# 原始代码单元格索引：79
# ============================================================
# 15.8) Full-node prediction under revised two-line logic, scope-limited
# Research scope:
# - Only cells with LU_2017 and LU_2024 both in six lineage classes are evaluated.
# - Out-of-scope cells are assigned "out_of_scope" and excluded from metrics.
#
# Prediction logic within scope:
# 1) Update potential model predicts Updated.
# 2) For predicted Updated cells:
#    - if predicted LU != 2017 LU: predicted Transform
#    - if predicted LU == 2017 LU and predicted FAR/BCR change >= 20%: predicted Renewal
#    - otherwise: predicted None
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score

UPDATE_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)
UPDATE_THRESHOLD_2024 = globals().get("UPDATE_THRESHOLD_2024", 0.50)

need_vars = [
    "xgb_potential_2024", "X_np_2024", "Z_full_2024", "clf2_skl_2024",
    "far_pred_2024_full", "bcr_pred_2024_full",
    "df_all_2024", "data_2024", "cls_to_id_2024",
    "local_to_global_2024"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}")

node_cids_2024 = df_all_2024["cell_id"].values
id_to_cls_2024 = {i: k for k, i in cls_to_id_2024.items()}

# ---------- Scope ----------
scope_mask_2017_2024 = (df_all_2024["valid_2017_2024"].values == 1)
df_all_2024["scope_2017_2024"] = scope_mask_2017_2024.astype(int)

# ---------- True labels ----------
y_true_all_2024 = data_2024.y_cls.cpu().numpy().astype(int)

true_update_type_all_2024 = np.array(["out_of_scope"] * len(df_all_2024), dtype=object)
true_update_type_all_2024[scope_mask_2017_2024] = (
    df_all_2024.loc[scope_mask_2017_2024, "update_type_2017_2024"].astype(str).values
)
true_updated_any_all_2024 = np.isin(true_update_type_all_2024, ["transform", "renewal"]).astype(int)

# ---------- Base LU ----------
base_lu_2017 = df_all_2024["LU_2017"].astype(str).values
base_id_2017 = df_all_2024["LU_2017"].map(lambda x: cls_to_id_2024.get(x, -1)).astype(int).values

# ---------- 1) Predict Updated by update-potential model ----------
update_prob_2024_full = xgb_potential_2024.predict_proba(X_np_2024)[:, 1].astype(np.float32)

pred_updated_gate_2017_2024 = np.zeros(len(df_all_2024), dtype=int)
pred_updated_gate_2017_2024[scope_mask_2017_2024] = (
    update_prob_2024_full[scope_mask_2017_2024] >= UPDATE_THRESHOLD_2024
).astype(int)

# ---------- 2) Predict LU for predicted-updated cells, scope only ----------
pred_lu_id_2024 = base_id_2017.copy()

mask_gate_updated_2024 = pred_updated_gate_2017_2024.astype(bool)
mask_predict_lu_2024 = scope_mask_2017_2024 & mask_gate_updated_2024

pred_conf_final_2024 = np.ones(len(df_all_2024), dtype=np.float32)

if mask_predict_lu_2024.sum() > 0:
    pred_lu_local_2024 = clf2_skl_2024.predict(Z_full_2024[mask_predict_lu_2024]).astype(int)
    pred_lu_global_2024 = np.array([local_to_global_2024[i] for i in pred_lu_local_2024], dtype=int)
    pred_lu_id_2024[mask_predict_lu_2024] = pred_lu_global_2024

    pred_conf_final_2024[mask_predict_lu_2024] = clf2_skl_2024.predict_proba(
        Z_full_2024[mask_predict_lu_2024]
    ).max(axis=1).astype(np.float32)

pred_lu_cls_2024 = np.array([
    id_to_cls_2024.get(int(i), MISSING_TOKEN_2024) if int(i) >= 0 else MISSING_TOKEN_2024
    for i in pred_lu_id_2024
], dtype=object)

# ---------- 3) Predict FAR/BCR change ----------
far_base_2017 = df_all_2024["FAR_2017"].values.astype(np.float32)
bcr_base_2017 = df_all_2024["BCR_2017"].values.astype(np.float32)

pred_far_2024 = np.clip(far_pred_2024_full.astype(np.float32), 0, None)
pred_bcr_2024 = np.clip(bcr_pred_2024_full.astype(np.float32), 0, 1)

pred_far_ratio_2017_2024 = np.abs(pred_far_2024 - far_base_2017) / (np.abs(far_base_2017) + 1e-6)
pred_bcr_ratio_2017_2024 = np.abs(pred_bcr_2024 - bcr_base_2017) / (np.abs(bcr_base_2017) + 1e-6)

pred_intensity_changed_2017_2024 = (
    (pred_far_ratio_2017_2024 >= UPDATE_TAU_2024)
    | (pred_bcr_ratio_2017_2024 >= UPDATE_TAU_2024)
)

# ---------- 4) Derive predicted update type, scope-limited ----------
valid_lu_pred_2024 = (base_id_2017 >= 0) & (pred_lu_id_2024 >= 0)
pred_lu_changed_2017_2024 = valid_lu_pred_2024 & (pred_lu_id_2024 != base_id_2017)

pred_update_type_2017_2024 = np.array(["out_of_scope"] * len(df_all_2024), dtype=object)
pred_update_type_2017_2024[scope_mask_2017_2024] = "none"

pred_update_type_2017_2024[
    scope_mask_2017_2024
    & mask_gate_updated_2024
    & pred_lu_changed_2017_2024
] = "transform"

pred_update_type_2017_2024[
    scope_mask_2017_2024
    & mask_gate_updated_2024
    & (~pred_lu_changed_2017_2024)
    & pred_intensity_changed_2017_2024
] = "renewal"

pred_updated_final_2017_2024 = np.isin(pred_update_type_2017_2024, ["transform", "renewal"]).astype(int)

gate_positive_but_final_none_2024 = int((
    scope_mask_2017_2024
    & (pred_updated_gate_2017_2024 == 1)
    & (pred_updated_final_2017_2024 == 0)
).sum())

# ---------- 5) Build output table ----------
pred_df_full_2024 = pd.DataFrame({
    "cell_id": node_cids_2024,

    "scope_2017_2024": scope_mask_2017_2024.astype(int),

    "pred_update_prob_2017_2024": update_prob_2024_full,
    "pred_updated_gate_2017_2024": pred_updated_gate_2017_2024,
    "pred_updated_final_2017_2024": pred_updated_final_2017_2024,
    "pred_update_type_2017_2024": pred_update_type_2017_2024,

    "true_updated_2017_2024": true_updated_any_all_2024,
    "true_update_type_2017_2024": true_update_type_all_2024,

    "base_LU_2017": base_lu_2017,
    "pred_LU_2024": pred_lu_cls_2024,
    "pred_LU_2024_id": pred_lu_id_2024.astype(int),
    "pred_conf_2024": pred_conf_final_2024,

    "pred_FAR_2024": pred_far_2024.astype(np.float32),
    "pred_BCR_2024": pred_bcr_2024.astype(np.float32),
    "pred_far_ratio_2017_2024": pred_far_ratio_2017_2024.astype(np.float32),
    "pred_bcr_ratio_2017_2024": pred_bcr_ratio_2017_2024.astype(np.float32),
    "pred_intensity_changed_2017_2024": pred_intensity_changed_2017_2024.astype(int),

    "true_far_ratio_2017_2024": df_all_2024["far_ratio_2017_2024"].values.astype(np.float32),
    "true_bcr_ratio_2017_2024": df_all_2024["bcr_ratio_2017_2024"].values.astype(np.float32),
})

# 兼容后续可能引用的变量名
pred_df_2024 = pred_df_full_2024.copy()

df_all_2024["pred_update_prob_2017_2024"] = update_prob_2024_full
df_all_2024["pred_updated_gate_2017_2024"] = pred_updated_gate_2017_2024
df_all_2024["pred_updated_final_2017_2024"] = pred_updated_final_2017_2024
df_all_2024["pred_update_type_2017_2024"] = pred_update_type_2017_2024
df_all_2024["pred_LU_2024"] = pred_lu_cls_2024
df_all_2024["pred_LU_2024_id"] = pred_lu_id_2024.astype(int)
df_all_2024["pred_far_ratio_2017_2024"] = pred_far_ratio_2017_2024.astype(np.float32)
df_all_2024["pred_bcr_ratio_2017_2024"] = pred_bcr_ratio_2017_2024.astype(np.float32)

# ---------- 6) Test-set evaluation, scope only ----------
test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
idx_te_eval_2024 = np.where(test_mask_np_2024 & scope_mask_2017_2024)[0]

y_true_te_2024 = y_true_all_2024[idx_te_eval_2024]
y_pred_te_2024 = pred_lu_id_2024[idx_te_eval_2024]

valid_eval_2024 = (y_true_te_2024 >= 0) & (y_pred_te_2024 >= 0)
idx_te_valid_2024 = idx_te_eval_2024[valid_eval_2024]
y_true_te_2024 = y_true_te_2024[valid_eval_2024]
y_pred_te_2024 = y_pred_te_2024[valid_eval_2024]

true_type_te_2024 = true_update_type_all_2024[idx_te_valid_2024]
pred_type_te_2024 = pred_update_type_2017_2024[idx_te_valid_2024]

true_updated_te_2024 = np.isin(true_type_te_2024, ["transform", "renewal"]).astype(int)
pred_updated_gate_te_2024 = pred_updated_gate_2017_2024[idx_te_valid_2024].astype(int)
pred_updated_final_te_2024 = np.isin(pred_type_te_2024, ["transform", "renewal"]).astype(int)

acc_lu_all_2024 = float((y_true_te_2024 == y_pred_te_2024).mean()) if len(y_true_te_2024) else np.nan

mask_true_transform_2024 = (true_type_te_2024 == "transform")
mask_true_renewal_2024 = (true_type_te_2024 == "renewal")
mask_true_none_2024 = (true_type_te_2024 == "none")

acc_lu_transform_2024 = float((y_true_te_2024[mask_true_transform_2024] == y_pred_te_2024[mask_true_transform_2024]).mean()) if mask_true_transform_2024.sum() > 0 else np.nan
acc_lu_renewal_2024 = float((y_true_te_2024[mask_true_renewal_2024] == y_pred_te_2024[mask_true_renewal_2024]).mean()) if mask_true_renewal_2024.sum() > 0 else np.nan
acc_lu_none_2024 = float((y_true_te_2024[mask_true_none_2024] == y_pred_te_2024[mask_true_none_2024]).mean()) if mask_true_none_2024.sum() > 0 else np.nan

acc_updated_gate_2024 = accuracy_score(true_updated_te_2024, pred_updated_gate_te_2024) if len(true_updated_te_2024) else np.nan
acc_updated_final_2024 = accuracy_score(true_updated_te_2024, pred_updated_final_te_2024) if len(true_updated_te_2024) else np.nan

labels_update_type_2024 = ["none", "transform", "renewal"]
report_update_type_2024 = classification_report(
    true_type_te_2024,
    pred_type_te_2024,
    labels=labels_update_type_2024,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0
)

cm_update_type_2024 = pd.DataFrame(
    confusion_matrix(true_type_te_2024, pred_type_te_2024, labels=labels_update_type_2024),
    index=[f"True_{x}" for x in labels_update_type_2024],
    columns=[f"Pred_{x}" for x in labels_update_type_2024],
)

prec_2024, rec_2024, f1_2024, sup_2024 = precision_recall_fscore_support(
    true_type_te_2024,
    pred_type_te_2024,
    labels=labels_update_type_2024,
    zero_division=0
)
metric_by_type_2024 = pd.DataFrame({
    "type": labels_update_type_2024,
    "precision": prec_2024,
    "recall": rec_2024,
    "f1": f1_2024,
    "support": sup_2024,
})

print("===== Suzhou 2017 -> 2024 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_mask_2017_2024.sum())} / {len(df_all_2024)}")
print(f"Update threshold        = {UPDATE_THRESHOLD_2024:.2f}")
print(f"FAR/BCR change threshold= {UPDATE_TAU_2024:.2f}")

print("\n[LU prediction accuracy, scope test only]")
print(f"Overall LU Acc                  = {acc_lu_all_2024:.4f}")
print(f"Transform target-LU Acc          = {acc_lu_transform_2024:.4f}")
print(f"Renewal LU-inheritance Acc       = {acc_lu_renewal_2024:.4f}  <-- 仅作参考，不作为 Renewal 模型准确率")
print(f"Non-updated LU-inheritance Acc   = {acc_lu_none_2024:.4f}  <-- 仅作参考")

print("\n[Updated detection, scope test only]")
print(f"Potential-gate Updated Acc       = {acc_updated_gate_2024:.4f}")
print(f"Final-rule Updated Acc           = {acc_updated_final_2024:.4f}")
print(f"Gate positive but final none     = {gate_positive_but_final_none_2024}")

print("\n[Update type classification: None / Transform / Renewal, scope test only]")
print(report_update_type_2024)
print(cm_update_type_2024)

print("\n[Metric by update type]")
print(metric_by_type_2024)

print("\n[Test counts: true type]")
print(pd.Series(true_type_te_2024).value_counts())

print("\n[Test counts: predicted type]")
print(pd.Series(pred_type_te_2024).value_counts())

print("\n[Full-node predicted type counts, with out_of_scope]")
print(pd.Series(pred_update_type_2017_2024).value_counts())

print("\n[15.8] pred_df_full_2024:", pred_df_full_2024.shape)
print(pred_df_full_2024["pred_update_type_2017_2024"].value_counts())

# %% [markdown]
# # 16、预测及可视化结果输出

# %% [markdown]
# ## 16.1 SHAP

# %%
# 原始代码单元格索引：82
# ============================================================
# 16.1) SHAP analysis for 2024 transform-only classifier
# Compatible with local class mapping from 15.7:
# - clf2_skl_2024 outputs local classes
# - local_to_global_2024 maps local -> global six-class id
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_2024_SHAP = os.path.join(DATA_DIR_2024, "Exports_2024", "SHAP_transform_only")
os.makedirs(EXPORT_DIR_2024_SHAP, exist_ok=True)

need_vars = [
    "clf2_skl_2024", "Z_full_2024", "feat_names_2024",
    "local_to_global_2024", "global_to_local_2024",
    "num_local_classes_2024", "id_to_cls_2024"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing variables from 15.7: {missing}")

test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
transform_test_2024 = df_all_2024["update_type_2017_2024"].values[test_mask_np_2024] == "transform"

Z_te_all_2024 = Z_full_2024[test_mask_np_2024]
y_te_all_2024_global = data_2024.y_cls.cpu().numpy()[test_mask_np_2024]

Z_te_upd_full_2024 = Z_te_all_2024[transform_test_2024]
y_te_upd_global_2024 = y_te_all_2024_global[transform_test_2024]

if len(Z_te_upd_full_2024) == 0:
    print("[Skip] No transform samples in 2024 test set.")
else:
    CN2EN_CLASS_2024 = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }

    local_class_ids_2024 = list(range(num_local_classes_2024))
    local_class_names_en_2024 = [
        CN2EN_CLASS_2024.get(id_to_cls_2024[local_to_global_2024[i]], id_to_cls_2024[local_to_global_2024[i]])
        for i in local_class_ids_2024
    ]

    # Convert y_true global -> local; if a test class was absent in train, mark as -1
    y_te_upd_local_2024 = np.array(
        [global_to_local_2024.get(int(g), -1) for g in y_te_upd_global_2024],
        dtype=int
    )

    y_pred_upd_local_2024 = clf2_skl_2024.predict(Z_te_upd_full_2024).astype(int)

    valid_mask = y_te_upd_local_2024 >= 0
    if valid_mask.sum() == 0:
        print("[Warn] Transform test classes were absent from transform train classes; skip report and SHAP.")
    else:
        report_df = pd.DataFrame(
            classification_report(
                y_te_upd_local_2024[valid_mask],
                y_pred_upd_local_2024[valid_mask],
                labels=local_class_ids_2024,
                target_names=local_class_names_en_2024,
                output_dict=True,
                zero_division=0
            )
        ).transpose()
        report_df.to_csv(os.path.join(EXPORT_DIR_2024_SHAP, "transform_only_classification_report_EN.csv"))

        cm = confusion_matrix(
            y_te_upd_local_2024[valid_mask],
            y_pred_upd_local_2024[valid_mask],
            labels=local_class_ids_2024
        )
        pd.DataFrame(
            cm,
            index=[f"True_{c}" for c in local_class_names_en_2024],
            columns=[f"Pred_{c}" for c in local_class_names_en_2024],
        ).to_csv(os.path.join(EXPORT_DIR_2024_SHAP, "transform_only_confusion_matrix_EN.csv"))

        def pred_contribs_2024(Zmat):
            d = xgb.DMatrix(Zmat, feature_names=feat_names_2024)
            return clf2_skl_2024.get_booster().predict(d, pred_contribs=True)

        def normalize_multiclass_contribs_local(contribs, n_features_total, n_classes_local):
            """
            Normalize XGBoost pred_contribs output to (N, F, C_local), bias removed.
            Supports:
            - (N, C, F+1)
            - (N, F+1, C)
            - (N, (F+1)*C)
            """
            arr = np.asarray(contribs)
            F = n_features_total
            C = n_classes_local
            Fp1 = F + 1

            if arr.ndim == 3:
                N, A, B = arr.shape

                # Your current case: (N, C, F+1), e.g. (13, 4, 274)
                if A == C and B == Fp1:
                    return np.transpose(arr[:, :, :F], (0, 2, 1))

                if A == Fp1 and B == C:
                    return arr[:, :F, :]

                if A == C and B == F:
                    return np.transpose(arr, (0, 2, 1))

                if A == F and B == C:
                    return arr

                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected C={C}, F+1={Fp1}")

            if arr.ndim == 2:
                N, M = arr.shape
                if M == Fp1 * C:
                    resh = arr.reshape(N, C, Fp1)
                    return np.transpose(resh[:, :, :F], (0, 2, 1))
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected M={(Fp1 * C)}")

            raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

        x_idx = [i for i, n in enumerate(feat_names_2024) if not n.startswith("emb_")]
        Z_te_upd_2024 = Z_te_upd_full_2024[:, x_idx]
        x_feat_names_2024_only = [feat_names_2024[i] for i in x_idx]

        def feature_name_en_2024(n):
            if n.startswith("LU"):
                year, cls = n.split("_", 1)
                return f"{year} origin land-use = {CN2EN_CLASS_2024.get(cls, cls)}"
            if n.startswith("nbr") and "_cnt_" in n:
                year, rest = n.split("_cnt_", 1)
                return f"{year} neighbors ({CN2EN_CLASS_2024.get(rest, rest)})"
            return n

        x_feat_names_en_2024 = [feature_name_en_2024(n) for n in x_feat_names_2024_only]

        contribs_full_2024 = pred_contribs_2024(Z_te_upd_full_2024)
        shap_full_2024 = normalize_multiclass_contribs_local(
            contribs_full_2024,
            n_features_total=len(feat_names_2024),
            n_classes_local=num_local_classes_2024
        )

        shap_x_2024 = shap_full_2024[:, x_idx, :]  # (N, Fx, C_local)

        for local_c in range(num_local_classes_2024):
            global_c = local_to_global_2024[local_c]
            class_name_en = CN2EN_CLASS_2024.get(id_to_cls_2024[global_c], id_to_cls_2024[global_c])

            shap.summary_plot(
                shap_x_2024[:, :, local_c],
                Z_te_upd_2024,
                feature_names=x_feat_names_en_2024,
                show=False,
                max_display=25,
                plot_size=(12, 6)
            )
            plt.title(f"SHAP Beeswarm — 2024 Transform-only — {class_name_en}", fontsize=13)
            plt.tight_layout()
            safe_name = class_name_en.replace("/", "_").replace(" ", "_")
            plt.savefig(
                os.path.join(EXPORT_DIR_2024_SHAP, f"shap_beeswarm_2024_transform_only_{safe_name}.png"),
                dpi=300,
                bbox_inches="tight"
            )
            plt.close()

        print("Step 16.1 completed: 2024 Transform-only SHAP")
        print("Output:", EXPORT_DIR_2024_SHAP)
        print("Local classes:", local_class_names_en_2024)

# %% [markdown]
# ## 16.2 可视化预测结果

# %%
# 原始代码单元格索引：84
# ============================================================
# 16.2) Scope-limited revised two-line visualization for Suzhou 2017 -> 2024
# Research scope:
# - Only LU_2017 and LU_2024 both in six lineage classes are evaluated / visualized as update types.
# - Out-of-scope cells are shown separately and are not counted as Transform/Renewal/None.
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import cm
from matplotlib.colors import Normalize
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_2024 = os.path.join(DATA_DIR_2024, "Exports_2024", "revised_two_line_2024_scope")
os.makedirs(EXPORT_DIR_2024, exist_ok=True)

need_vars = [
    "grid_clipped", "df_all_2024", "LANDUSE_GPKG_2024", "pred_df_full_2024"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run Sections 15.7 and 15.8 first.")

need_cols = ["scope_2017_2024", "pred_update_type_2017_2024", "true_update_type_2017_2024"]
missing_cols = [c for c in need_cols if c not in pred_df_full_2024.columns]
if missing_cols:
    raise RuntimeError(f"pred_df_full_2024 missing columns: {missing_cols}. Please run revised Section 15.8 first.")

# ---------- Plot helper ----------
def place_legend_below(
    fig,
    ax,
    legend_items,
    ncol=3,
    y=-0.002,
    fontsize=11,
    bottom=0.03
):
    fig.subplots_adjust(bottom=bottom)
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.95,
        columnspacing=0.9,
        handletextpad=0.28,
        borderaxespad=0.0
    )

def save_map(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN = {
    "居住类":       rgb_to_hex(255, 255, 45),
    "商业类":       rgb_to_hex(255,   0,  0),
    "公服设施类":   rgb_to_hex(255, 159, 127),
    "公共空间类":   rgb_to_hex(  0, 255,  0),
    "基础设施类":   rgb_to_hex(  0,  99, 128),
    "工业类":       rgb_to_hex(187, 150, 116),
    "农林用地":     rgb_to_hex(245, 248, 220),
    "村镇":         rgb_to_hex(255, 211, 128),
    "水域":         rgb_to_hex( 51, 142, 192),
    "预留用地":     rgb_to_hex(255, 255, 255),
    "特殊用地":     rgb_to_hex(133, 145,  86),
    "道路用地":     rgb_to_hex(183, 183, 183),
    "缺失":         rgb_to_hex(230, 230, 230),
}

CN2EN = {
    "居住类": "Residential",
    "商业类": "Commercial",
    "公服设施类": "Public Services",
    "公共空间类": "Public Space",
    "基础设施类": "Infrastructure",
    "工业类": "Industrial",
    "农林用地": "Agriculture / Forest",
    "村镇": "Village / Township",
    "水域": "Water",
    "预留用地": "Reserved",
    "特殊用地": "Special",
    "道路用地": "Road",
    "缺失": "Missing",
}

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"

def map_to_raw_2024_vis(v):
    if v is None:
        return "缺失"
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN", "Missing"]:
        return "缺失"

    if s in ["工业", "工业用地", "工业类"]:
        return "工业类"
    if s in ["公共服务用地", "公共管理与公共服务用地", "公服用地", "公服设施用地", "公服设施类"]:
        return "公服设施类"
    if s in ["公用设施用地", "交通场站用地", "基础设施用地", "市政设施用地", "基础设施类"]:
        return "基础设施类"
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类", "公园绿地类", "公共空间"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类", "商贸"]:
        return "商业类"

    if any(k in s for k in ["农林", "耕地", "林地", "园地", "草地"]):
        return "农林用地"
    if any(k in s for k in ["村镇", "乡村", "村庄", "建制镇", "城镇"]):
        return "村镇"
    if any(k in s for k in ["水域", "河", "湖", "塘", "溪"]):
        return "水域"
    if "预留" in s:
        return "预留用地"
    if "特殊" in s:
        return "特殊用地"
    if any(k in s for k in ["道路", "路", "交通"]):
        return "道路用地"

    return "缺失"

def majority_by_area_2024_vis(grid_gdf, land_gdf, land_col, out_col, fallback="缺失"):
    land_small = land_gdf[["geometry", land_col]].copy()
    inter = gpd.overlay(grid_gdf[["cell_id", "geometry"]], land_small, how="intersection")

    if inter.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            out_col: [fallback] * len(grid_gdf)
        })

    inter["A"] = inter.geometry.area.astype("float64")
    best = inter.loc[
        inter.groupby("cell_id")["A"].idxmax(),
        ["cell_id", land_col]
    ].rename(columns={land_col: out_col})

    out = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values}).merge(best, on="cell_id", how="left")
    out[out_col] = out[out_col].fillna(fallback)
    return out

# ---------- 1) 2017 raw baseline ----------
lu2017_raw = gpd.read_file(LANDUSE_GPKG_2024[2017])
if lu2017_raw.crs is None:
    lu2017_raw = lu2017_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu2017_raw.crs) != str(grid_clipped.crs):
    lu2017_raw = lu2017_raw.to_crs(grid_clipped.crs)

col_2017_raw = "用地性" if "用地性" in lu2017_raw.columns else pick_landuse_col_2024(lu2017_raw)
lu2017_raw["RAW_2017"] = lu2017_raw[col_2017_raw].apply(map_to_raw_2024_vis)
raw2017_tbl = majority_by_area_2024_vis(
    grid_clipped,
    lu2017_raw,
    "RAW_2017",
    "RAW_2017",
    fallback="缺失"
)

# ---------- 2) Observed 2024 raw/six for correctness ----------
lu2024_raw = gpd.read_file(LANDUSE_GPKG_2024[2024])
if lu2024_raw.crs is None:
    lu2024_raw = lu2024_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu2024_raw.crs) != str(grid_clipped.crs):
    lu2024_raw = lu2024_raw.to_crs(grid_clipped.crs)

col_2024_raw = "用地性" if "用地性" in lu2024_raw.columns else pick_landuse_col_2024(lu2024_raw)
lu2024_raw["OBS_2024"] = lu2024_raw[col_2024_raw].apply(map_to_raw_2024_vis)
obs2024_tbl = majority_by_area_2024_vis(
    grid_clipped,
    lu2024_raw,
    "OBS_2024",
    "OBS_2024",
    fallback="缺失"
)

# ---------- 3) Assemble visualization GeoDataFrame ----------
gdf_map_2024 = (
    grid_clipped[["cell_id", "geometry"]]
    .merge(raw2017_tbl, on="cell_id", how="left")
    .merge(obs2024_tbl, on="cell_id", how="left")
    .merge(pred_df_full_2024, on="cell_id", how="left")
)

for c in ["FAR_2017", "BCR_2017", "FAR_2024", "BCR_2024"]:
    if c in df_all_2024.columns and c not in gdf_map_2024.columns:
        gdf_map_2024 = gdf_map_2024.merge(df_all_2024[["cell_id", c]], on="cell_id", how="left")

gdf_map_2024["RAW_2017"] = gdf_map_2024["RAW_2017"].fillna("缺失")
gdf_map_2024["OBS_2024"] = gdf_map_2024["OBS_2024"].fillna("缺失")
gdf_map_2024["pred_LU_2024"] = gdf_map_2024["pred_LU_2024"].fillna(gdf_map_2024["RAW_2017"])

gdf_map_2024["scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].fillna(0).astype(int)
gdf_map_2024["pred_update_type_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].fillna("out_of_scope")
gdf_map_2024["true_update_type_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].fillna("out_of_scope")

gdf_map_2024["is_scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].astype(bool)

gdf_map_2024["is_pred_transform_2017_2024"] = (gdf_map_2024["pred_update_type_2017_2024"] == "transform")
gdf_map_2024["is_pred_renewal_2017_2024"] = (gdf_map_2024["pred_update_type_2017_2024"] == "renewal")
gdf_map_2024["is_pred_updated_any_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].isin(["transform", "renewal"])

gdf_map_2024["is_true_transform_2017_2024"] = (gdf_map_2024["true_update_type_2017_2024"] == "transform")
gdf_map_2024["is_true_renewal_2017_2024"] = (gdf_map_2024["true_update_type_2017_2024"] == "renewal")
gdf_map_2024["is_true_updated_any_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].isin(["transform", "renewal"])

gdf_map_2024["final_LU_2024_map"] = gdf_map_2024["RAW_2017"].astype(str)
gdf_map_2024.loc[gdf_map_2024["is_pred_transform_2017_2024"], "final_LU_2024_map"] = (
    gdf_map_2024.loc[gdf_map_2024["is_pred_transform_2017_2024"], "pred_LU_2024"].astype(str)
)

gdf_map_2024["plot_color_full_lu"] = gdf_map_2024["final_LU_2024_map"].map(lambda k: COLORS_CN.get(k, FALLBACK))
gdf_map_2024.loc[~gdf_map_2024["is_scope_2017_2024"], "plot_color_full_lu"] = OUT_SCOPE_GREY

# 兼容后续成本收益可能引用
full_gdf_2024 = gdf_map_2024.copy()

# ---------- Map A: Predicted Transform-only LU ----------
plotA = gdf_map_2024.copy()
plotA["plot_color"] = OUT_SCOPE_GREY
plotA.loc[plotA["is_scope_2017_2024"], "plot_color"] = GREY
plotA.loc[plotA["is_pred_transform_2017_2024"], "plot_color"] = (
    plotA.loc[plotA["is_pred_transform_2017_2024"], "pred_LU_2024"].map(lambda k: COLORS_CN.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA.plot(color=plotA["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2024) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present = plotA.loc[plotA["is_pred_transform_2017_2024"], "pred_LU_2024"].dropna().unique().tolist()
present = [k for k in SIX_CN_2024 if k in present]

legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=COLORS_CN[k], edgecolor="none", label=CN2EN.get(k, k))
    for k in present
]
place_legend_below(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_transform_only_LU.png")
save_map(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB = gdf_map_2024.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB.plot(color=plotB["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2024) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=2017 Baseline", fontsize=14)
ax.set_axis_off()

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]
present_all = set(plotB.loc[plotB["is_scope_2017_2024"], "final_LU_2024_map"].dropna().unique().tolist())

legend_items = [
    Patch(facecolor=COLORS_CN.get(k, FALLBACK), edgecolor="none", label=CN2EN.get(k, k))
    for k in six_order + non_order
    if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR_2024, "map_2024_scope_full_extent_predicted_two_line_LU.png")
save_map(fig, outB)

# ---------- Map C: Predicted-updated FAR ----------
plotC = gdf_map_2024.copy()
mask_pred_updated_any = plotC["is_pred_updated_any_2017_2024"].astype(bool).values
plotC["far_show"] = np.nan
plotC.loc[mask_pred_updated_any, "far_show"] = plotC.loc[mask_pred_updated_any, "pred_FAR_2024"].astype(float)

vals_far = plotC["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC.loc[plotC["is_scope_2017_2024"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2024) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_updated_pred_FAR.png")
    save_map(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- Map D: Predicted-updated BCR ----------
plotD = gdf_map_2024.copy()
plotD["bcr_show"] = np.nan
plotD.loc[mask_pred_updated_any, "bcr_show"] = plotD.loc[mask_pred_updated_any, "pred_BCR_2024"].astype(float)

vals_bcr = plotD["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD.loc[plotD["is_scope_2017_2024"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2024) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_updated_pred_BCR.png")
    save_map(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- Map E: Predicted update type ----------
plotE = gdf_map_2024.copy()
UPDATE_TYPE_COLORS = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE["plot_color_update_type"] = plotE["pred_update_type_2017_2024"].map(lambda k: UPDATE_TYPE_COLORS.get(k, OUT_SCOPE_GREY))

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE.plot(color=plotE["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (2017-2024)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_update_type_transform_renewal.png")
save_map(fig, outE)

# ---------- Map F: Update type correctness ----------
plotF = gdf_map_2024.copy()
plotF["type_correct_2017_2024"] = (
    plotF["pred_update_type_2017_2024"].astype(str)
    == plotF["true_update_type_2017_2024"].astype(str)
)

mask_scope = plotF["is_scope_2017_2024"].astype(bool).values
mask_relevant = (
    mask_scope
    & (
        plotF["true_update_type_2017_2024"].isin(["transform", "renewal"])
        | plotF["pred_update_type_2017_2024"].isin(["transform", "renewal"])
    ).values
)

plotF["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF.loc[mask_scope, "plot_color_type_correct"] = GREY
plotF.loc[mask_relevant & (plotF["type_correct_2017_2024"] == True), "plot_color_type_correct"] = GREEN
plotF.loc[mask_relevant & (plotF["type_correct_2017_2024"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF.plot(color=plotF["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR_2024, "map_2024_scope_update_type_correct_wrong.png")
save_map(fig, outF)

# ---------- Map G: True-transform target LU correctness ----------
plotG = gdf_map_2024.copy()
mask_true_transform = plotG["is_true_transform_2017_2024"].astype(bool).values

plotG["is_correct_true_transform_LU_2024"] = np.nan
plotG.loc[mask_true_transform, "is_correct_true_transform_LU_2024"] = (
    (plotG.loc[mask_true_transform, "pred_update_type_2017_2024"].astype(str).values == "transform")
    & (
        plotG.loc[mask_true_transform, "pred_LU_2024"].astype(str).values
        == plotG.loc[mask_true_transform, "OBS_2024"].astype(str).values
    )
)

plotG["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG.loc[plotG["is_scope_2017_2024"], "plot_color_transform_lu_correct"] = GREY
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2024"] == True), "plot_color_transform_lu_correct"] = GREEN
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2024"] == False), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG.plot(color=plotG["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness (2024)\nScope: six-lineage to six-lineage", fontsize=13)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR_2024, "map_2024_scope_true_transform_LU_correct_wrong.png")
save_map(fig, outG)

# ---------- Stats + export ----------
scope_gdf_2024 = gdf_map_2024.loc[gdf_map_2024["is_scope_2017_2024"]].copy()

labels_update_type_2024 = ["none", "transform", "renewal"]

true_type_scope_2024 = scope_gdf_2024["true_update_type_2017_2024"].astype(str).values
pred_type_scope_2024 = scope_gdf_2024["pred_update_type_2017_2024"].astype(str).values

report_df_2024 = pd.DataFrame(
    classification_report(
        true_type_scope_2024,
        pred_type_scope_2024,
        labels=labels_update_type_2024,
        target_names=["None", "Transform", "Renewal"],
        output_dict=True,
        zero_division=0
    )
).transpose()

cm_df_2024 = pd.DataFrame(
    confusion_matrix(true_type_scope_2024, pred_type_scope_2024, labels=labels_update_type_2024),
    index=[f"True_{x}" for x in labels_update_type_2024],
    columns=[f"Pred_{x}" for x in labels_update_type_2024],
)

n_pred_transform = int((scope_gdf_2024["pred_update_type_2017_2024"] == "transform").sum())
n_pred_renewal = int((scope_gdf_2024["pred_update_type_2017_2024"] == "renewal").sum())
n_pred_none = int((scope_gdf_2024["pred_update_type_2017_2024"] == "none").sum())

n_true_transform = int((scope_gdf_2024["true_update_type_2017_2024"] == "transform").sum())
n_true_renewal = int((scope_gdf_2024["true_update_type_2017_2024"] == "renewal").sum())
n_true_none = int((scope_gdf_2024["true_update_type_2017_2024"] == "none").sum())

n_true_transform_correct = int((mask_true_transform & (plotG["is_correct_true_transform_LU_2024"] == True)).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2024 map stats =====")
print("Scope cells:", int(gdf_map_2024["is_scope_2017_2024"].sum()))
print("Out-of-scope cells:", int((~gdf_map_2024["is_scope_2017_2024"]).sum()))

print("\n[Predicted update type, scope only]")
print("Pred Transform:", n_pred_transform)
print("Pred Renewal:", n_pred_renewal)
print("Pred None:", n_pred_none)

print("\n[True update type, scope only]")
print("True Transform:", n_true_transform)
print("True Renewal:", n_true_renewal)
print("True None:", n_true_none)

print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

print("\n[Update type classification report: scope only]")
print(report_df_2024)

print("\n[Update type confusion matrix: scope only]")
print(cm_df_2024)

print("\nFinal LU top, scope only:")
print(scope_gdf_2024["final_LU_2024_map"].value_counts().head(20))

print("\nAll predicted update type counts, including out_of_scope:")
print(gdf_map_2024["pred_update_type_2017_2024"].value_counts())

out_gpkg = os.path.join(EXPORT_DIR_2024, "suzhou_2024_scope_revised_two_line_visualization.gpkg")
gdf_map_2024.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR_2024, "suzhou_2024_scope_revised_two_line_attributes.csv")
gdf_map_2024.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR_2024, "update_type_classification_report_2024_scope.csv")
report_df_2024.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_2024, "update_type_confusion_matrix_2024_scope.csv")
cm_df_2024.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

print("All outputs in:", EXPORT_DIR_2024)

# %% [markdown]
# ## 16.3 成本收益

# %%
# 原始代码单元格索引：86
# ============================================================
# 16.4) Cost-benefit evaluation for Suzhou 2017 -> 2024
# Scope-limited revised two-line logic:
# - Only scope cells are considered:
#   LU_2017 and LU_2024 both in six lineage classes
# - Uses predicted update type: pred_update_type_2017_2024
# - out_of_scope cells are excluded from cost-benefit calculation
# ============================================================

import os
import numpy as np
import pandas as pd

EXPORT_DIR_CB_2024 = globals().get(
    "EXPORT_DIR_2024",
    os.path.join(DATA_DIR_2024, "Exports_2024", "revised_two_line_2024_scope")
)
os.makedirs(EXPORT_DIR_CB_2024, exist_ok=True)

need_vars = ["gdf_map_2024", "df_all_2024"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run revised Section 16.2 first.")

if "pred_update_type_2017_2024" not in gdf_map_2024.columns:
    raise RuntimeError("gdf_map_2024 does not contain pred_update_type_2017_2024. Please run revised Section 16.2.")

def _pick_first_existing_col_2024_cb(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _is_residential_class_2024_cb(s):
    s = str(s)
    return ("居住" in s) or ("Residential" in s)

def _is_commercial_class_2024_cb(s):
    s = str(s)
    return ("商业" in s) or ("Commercial" in s)

def _is_industrial_class_2024_cb(s):
    s = str(s)
    return ("工业" in s) or ("Industrial" in s)

def _is_infra_class_2024_cb(s):
    s = str(s)
    return ("基础设施" in s) or ("Infrastructure" in s) or ("Road" in s) or ("道路" in s)

def _is_public_class_2024_cb(s):
    s = str(s)
    return ("公服" in s) or ("公共服务" in s) or ("公共空间" in s) or ("Public" in s)

def _construction_unit_cost_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 8500.0
    if _is_commercial_class_2024_cb(lu):
        return 9000.0
    if _is_industrial_class_2024_cb(lu):
        return 5000.0
    if _is_infra_class_2024_cb(lu):
        return 7000.0
    if _is_public_class_2024_cb(lu):
        return 6500.0
    return 4500.0

def _renovation_unit_cost_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 1250.0
    if _is_commercial_class_2024_cb(lu):
        return 1800.0
    if _is_industrial_class_2024_cb(lu):
        return 2000.0
    if _is_infra_class_2024_cb(lu):
        return 2000.0
    if _is_public_class_2024_cb(lu):
        return 1800.0
    return 1000.0

def _demolition_unit_cost_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 80.0
    if _is_industrial_class_2024_cb(lu):
        return 100.0
    return 50.0

def _compensation_unit_cost_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 22000.0
    if _is_commercial_class_2024_cb(lu):
        return 20000.0
    if _is_industrial_class_2024_cb(lu):
        return 3000.0
    if _is_infra_class_2024_cb(lu):
        return 2800.0
    return 2500.0

def _land_revenue_unit_price_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 18000.0
    if _is_commercial_class_2024_cb(lu):
        return 22000.0
    if _is_industrial_class_2024_cb(lu):
        return 3500.0
    return 0.0

def _renewal_value_unit_price_2024_cb(lu):
    if _is_residential_class_2024_cb(lu):
        return 3500.0
    if _is_commercial_class_2024_cb(lu):
        return 4500.0
    if _is_industrial_class_2024_cb(lu):
        return 1800.0
    if _is_public_class_2024_cb(lu):
        return 1200.0
    return 800.0

def evaluate_cost_benefit_scope_revised_two_line_2024(
    gdf,
    base_lu_col,
    final_lu_col,
    pred_update_type_col,
    base_far_col,
    final_far_col,
    export_dir,
    tag,
):
    cb = gdf.copy()

    if "is_scope_2017_2024" in cb.columns:
        cb["_is_scope_"] = cb["is_scope_2017_2024"].astype(bool)
    elif "scope_2017_2024" in cb.columns:
        cb["_is_scope_"] = cb["scope_2017_2024"].astype(int).astype(bool)
    else:
        cb["_is_scope_"] = True

    cb["_is_transform_"] = cb["_is_scope_"] & cb[pred_update_type_col].astype(str).eq("transform")
    cb["_is_renewal_"] = cb["_is_scope_"] & cb[pred_update_type_col].astype(str).eq("renewal")
    cb["_is_updated_any_"] = cb["_is_transform_"] | cb["_is_renewal_"]

    cb["land_area_m2"] = cb.geometry.area.astype(float)

    cb[base_far_col] = pd.to_numeric(cb[base_far_col], errors="coerce").fillna(0).clip(lower=0)
    cb[final_far_col] = pd.to_numeric(cb[final_far_col], errors="coerce").fillna(cb[base_far_col]).clip(lower=0)

    cb["bld_area_base_m2"] = cb["land_area_m2"] * cb[base_far_col]
    cb["bld_area_final_m2"] = cb["land_area_m2"] * cb[final_far_col]
    cb["bld_area_delta_m2"] = cb["bld_area_final_m2"] - cb["bld_area_base_m2"]
    cb["bld_area_changed_abs_m2"] = cb["bld_area_delta_m2"].abs()

    base_lu = cb[base_lu_col].astype(str)
    final_lu = cb[final_lu_col].astype(str)

    demol_unit = base_lu.map(_demolition_unit_cost_2024_cb).astype(float)
    comp_unit = base_lu.map(_compensation_unit_cost_2024_cb).astype(float)
    cons_unit = final_lu.map(_construction_unit_cost_2024_cb).astype(float)
    renov_unit = final_lu.map(_renovation_unit_cost_2024_cb).astype(float)
    land_rev_unit = final_lu.map(_land_revenue_unit_price_2024_cb).astype(float)
    renewal_value_unit = final_lu.map(_renewal_value_unit_price_2024_cb).astype(float)

    cb["cost_demolition"] = np.where(cb["_is_transform_"], cb["bld_area_base_m2"] * demol_unit, 0.0)
    cb["cost_compensation"] = np.where(cb["_is_transform_"], cb["bld_area_base_m2"] * comp_unit, 0.0)
    cb["cost_construction"] = np.where(cb["_is_transform_"], cb["bld_area_final_m2"] * cons_unit, 0.0)
    cb["cost_renovation"] = np.where(cb["_is_renewal_"], cb["bld_area_changed_abs_m2"] * renov_unit, 0.0)

    cb["cost_green"] = np.where(
        cb["_is_transform_"],
        cb["land_area_m2"] * 0.04 * 600.0,
        np.where(cb["_is_renewal_"], cb["land_area_m2"] * 0.015 * 600.0, 0.0)
    )
    cb["cost_road"] = np.where(
        cb["_is_transform_"],
        cb["land_area_m2"] * 0.08 * 900.0,
        np.where(cb["_is_renewal_"], cb["land_area_m2"] * 0.02 * 900.0, 0.0)
    )

    cb["cost_total"] = (
        cb["cost_demolition"]
        + cb["cost_compensation"]
        + cb["cost_construction"]
        + cb["cost_renovation"]
        + cb["cost_green"]
        + cb["cost_road"]
    )

    cb["benefit_land_revenue"] = np.where(cb["_is_transform_"], cb["land_area_m2"] * land_rev_unit, 0.0)
    cb["benefit_renewal_value"] = np.where(cb["_is_renewal_"], cb["bld_area_changed_abs_m2"] * renewal_value_unit, 0.0)
    cb["benefit_total_gov"] = cb["benefit_land_revenue"] + cb["benefit_renewal_value"]

    cb["net_benefit_gov"] = cb["benefit_total_gov"] - cb["cost_total"]
    cb["roi_gov"] = np.where(cb["cost_total"] > 0, cb["net_benefit_gov"] / cb["cost_total"], np.nan)

    summary_rows = []
    for name, mask in {
        "Scope cells": cb["_is_scope_"],
        "Predicted Updated Any": cb["_is_updated_any_"],
        "Predicted Transform": cb["_is_transform_"],
        "Predicted Renewal": cb["_is_renewal_"],
    }.items():
        sub = cb.loc[mask]
        cost_sum = float(sub["cost_total"].sum())
        net_sum = float(sub["net_benefit_gov"].sum())
        summary_rows.append({
            "group": name,
            "n_cells": int(len(sub)),
            "land_area_m2": float(sub["land_area_m2"].sum()),
            "cost_total": cost_sum,
            "benefit_total_gov": float(sub["benefit_total_gov"].sum()),
            "net_benefit_gov": net_sum,
            "roi_gov": float(net_sum / cost_sum) if cost_sum > 0 else np.nan,
        })

    summary_df = pd.DataFrame(summary_rows)

    out_summary = os.path.join(export_dir, f"cost_benefit_summary_{tag}.csv")
    out_cells = os.path.join(export_dir, f"predicted_updated_cells_cost_benefit_{tag}.csv")

    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    cb.loc[cb["_is_updated_any_"]].drop(columns="geometry").to_csv(out_cells, index=False, encoding="utf-8-sig")

    print(f"\n===== Cost-benefit summary | {tag} =====")
    print(summary_df)
    print("Saved summary:", out_summary)
    print("Saved predicted updated cells:", out_cells)

    return cb, summary_df

# ---------- Prepare input ----------
cb_input_2024 = gdf_map_2024.copy()

if "RAW_VIS_2017" not in cb_input_2024.columns:
    if "RAW_2017" in cb_input_2024.columns:
        cb_input_2024["RAW_VIS_2017"] = cb_input_2024["RAW_2017"].astype(str)
    elif "base_LU_2017" in cb_input_2024.columns:
        cb_input_2024["RAW_VIS_2017"] = cb_input_2024["base_LU_2017"].astype(str)
    elif "LU_2017" in cb_input_2024.columns:
        cb_input_2024["RAW_VIS_2017"] = cb_input_2024["LU_2017"].astype(str)
    else:
        cb_input_2024 = cb_input_2024.merge(
            df_all_2024[["cell_id", "LU_2017"]],
            on="cell_id",
            how="left"
        )
        cb_input_2024["RAW_VIS_2017"] = cb_input_2024["LU_2017"].astype(str)

if "final_LU_2024_map" not in cb_input_2024.columns:
    cb_input_2024["final_LU_2024_map"] = cb_input_2024["RAW_VIS_2017"].astype(str)
    mask_transform_2024 = cb_input_2024["pred_update_type_2017_2024"].astype(str).eq("transform")
    cb_input_2024.loc[mask_transform_2024, "final_LU_2024_map"] = (
        cb_input_2024.loc[mask_transform_2024, "pred_LU_2024"].astype(str)
    )

base_far_col_2024 = _pick_first_existing_col_2024_cb(cb_input_2024, ["FAR_2017", "far_2017", "FAR2017"])
if base_far_col_2024 is None:
    src_far_col = _pick_first_existing_col_2024_cb(df_all_2024, ["FAR_2017", "far_2017", "FAR2017"])
    if src_far_col is None:
        raise RuntimeError("Cannot find 2017 FAR column in cb_input_2024 or df_all_2024.")
    cb_input_2024 = cb_input_2024.merge(
        df_all_2024[["cell_id", src_far_col]].rename(columns={src_far_col: "FAR_2017"}),
        on="cell_id",
        how="left"
    )
    base_far_col_2024 = "FAR_2017"

if "pred_FAR_2024" not in cb_input_2024.columns:
    raise RuntimeError("Cannot find pred_FAR_2024. Please run revised Section 16.2 first.")

cost_benefit_gdf_2024, cost_benefit_summary_2024 = evaluate_cost_benefit_scope_revised_two_line_2024(
    gdf=cb_input_2024,
    base_lu_col="RAW_VIS_2017",
    final_lu_col="final_LU_2024_map",
    pred_update_type_col="pred_update_type_2017_2024",
    base_far_col=base_far_col_2024,
    final_far_col="pred_FAR_2024",
    export_dir=EXPORT_DIR_CB_2024,
    tag="scope_revised_two_line_2024"
)

# %% [markdown]
# ## 16.4 FAR/BCR 强度变化正确/错误图

# %%
# 原始代码单元格索引：88
# ============================================================
# 16.5) FAR/BCR intensity-change correctness map for 2017 -> 2024
# Scope:
# - Only evaluate cells with LU_2017 and LU_2024 both in six lineage classes.
# Definition:
# - True intensity change = true FAR ratio >= 20% OR true BCR ratio >= 20%
# - Pred intensity change = pred FAR ratio >= 20% OR pred BCR ratio >= 20%
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_INTENSITY_2024 = globals().get(
    "EXPORT_DIR_2024",
    os.path.join(DATA_DIR_2024, "Exports_2024", "revised_two_line_2024_scope")
)
os.makedirs(EXPORT_DIR_INTENSITY_2024, exist_ok=True)

need_vars = ["gdf_map_2024"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run Section 16.2 first.")

need_cols = [
    "scope_2017_2024",
    "true_far_ratio_2017_2024",
    "true_bcr_ratio_2017_2024",
    "pred_far_ratio_2017_2024",
    "pred_bcr_ratio_2017_2024",
]
missing_cols = [c for c in need_cols if c not in gdf_map_2024.columns]
if missing_cols:
    raise RuntimeError(f"Missing required columns in gdf_map_2024: {missing_cols}. Please run revised Sections 15.8 and 16.2 first.")

INTENSITY_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)

GREEN = "#2ca02c"
RED = "#d62728"
GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
BLUE = "#1f77b4"
ORANGE = "#ff7f0e"

def place_legend_below_intensity_2024(fig, ax, legend_items, ncol=1, y=-0.012, fontsize=11, bottom=0.08):
    fig.subplots_adjust(bottom=bottom)
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.95,
        columnspacing=0.9,
        handletextpad=0.28,
        borderaxespad=0.0
    )

def save_map_intensity_2024(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

plotI_2024 = gdf_map_2024.copy()

scope_mask_2024 = plotI_2024["scope_2017_2024"].fillna(0).astype(int).astype(bool).values

true_far_ratio_2024 = pd.to_numeric(plotI_2024["true_far_ratio_2017_2024"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio_2024 = pd.to_numeric(plotI_2024["true_bcr_ratio_2017_2024"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio_2024 = pd.to_numeric(plotI_2024["pred_far_ratio_2017_2024"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio_2024 = pd.to_numeric(plotI_2024["pred_bcr_ratio_2017_2024"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change_2024 = (true_far_ratio_2024 >= INTENSITY_TAU_2024) | (true_bcr_ratio_2024 >= INTENSITY_TAU_2024)
pred_intensity_change_2024 = (pred_far_ratio_2024 >= INTENSITY_TAU_2024) | (pred_bcr_ratio_2024 >= INTENSITY_TAU_2024)

plotI_2024["true_intensity_change_2017_2024"] = np.where(scope_mask_2024, true_intensity_change_2024.astype(int), -1)
plotI_2024["pred_intensity_change_2017_2024"] = np.where(scope_mask_2024, pred_intensity_change_2024.astype(int), -1)

plotI_2024["far_ratio_abs_error_2017_2024"] = np.nan
plotI_2024["bcr_ratio_abs_error_2017_2024"] = np.nan
plotI_2024.loc[scope_mask_2024, "far_ratio_abs_error_2017_2024"] = np.abs(pred_far_ratio_2024[scope_mask_2024] - true_far_ratio_2024[scope_mask_2024])
plotI_2024.loc[scope_mask_2024, "bcr_ratio_abs_error_2017_2024"] = np.abs(pred_bcr_ratio_2024[scope_mask_2024] - true_bcr_ratio_2024[scope_mask_2024])

# ---------- Metrics ----------
y_true_int_2024 = true_intensity_change_2024[scope_mask_2024].astype(int)
y_pred_int_2024 = pred_intensity_change_2024[scope_mask_2024].astype(int)

acc_int_2024 = accuracy_score(y_true_int_2024, y_pred_int_2024) if len(y_true_int_2024) else np.nan
report_int_2024 = classification_report(
    y_true_int_2024,
    y_pred_int_2024,
    labels=[0, 1],
    target_names=["No intensity change", "Intensity change >=20%"],
    digits=4,
    zero_division=0
)

cm_int_2024 = pd.DataFrame(
    confusion_matrix(y_true_int_2024, y_pred_int_2024, labels=[0, 1]),
    index=["True_no_change", "True_change"],
    columns=["Pred_no_change", "Pred_change"]
)

far_ratio_mae_2024 = float(np.nanmean(plotI_2024.loc[scope_mask_2024, "far_ratio_abs_error_2017_2024"]))
bcr_ratio_mae_2024 = float(np.nanmean(plotI_2024.loc[scope_mask_2024, "bcr_ratio_abs_error_2017_2024"]))

print("\n===== FAR/BCR intensity-change evaluation | 2017 -> 2024 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_2024:.2f}")
print(f"Intensity-change Accuracy = {acc_int_2024:.4f}")
print(f"FAR change-ratio MAE      = {far_ratio_mae_2024:.4f}")
print(f"BCR change-ratio MAE      = {bcr_ratio_mae_2024:.4f}")
print("\n[Classification report]")
print(report_int_2024)
print("\n[Confusion matrix]")
print(cm_int_2024)

print("\n[Counts]")
print("Scope cells:", int(scope_mask_2024.sum()))
print("True intensity changed:", int(y_true_int_2024.sum()))
print("Pred intensity changed:", int(y_pred_int_2024.sum()))

# ---------- Map A: Correct / wrong ----------
plotI_2024["intensity_correct_2017_2024"] = np.nan
plotI_2024.loc[scope_mask_2024, "intensity_correct_2017_2024"] = (
    y_true_int_2024 == y_pred_int_2024
)

plotI_2024["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2024.loc[scope_mask_2024, "plot_color_intensity_correct"] = GREY
plotI_2024.loc[scope_mask_2024 & (plotI_2024["intensity_correct_2017_2024"] == True), "plot_color_intensity_correct"] = GREEN
plotI_2024.loc[scope_mask_2024 & (plotI_2024["intensity_correct_2017_2024"] == False), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_intensity_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_INTENSITY_2024, "map_2024_scope_intensity_change_correct_wrong.png")
save_map_intensity_2024(fig, outA)

# ---------- Map B: Error type ----------
plotI_2024["intensity_error_type_2017_2024"] = "out_of_scope"
plotI_2024.loc[scope_mask_2024 & (~true_intensity_change_2024) & (~pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "true_negative"
plotI_2024.loc[scope_mask_2024 & (~true_intensity_change_2024) & ( pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "false_positive"
plotI_2024.loc[scope_mask_2024 & ( true_intensity_change_2024) & (~pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "false_negative"
plotI_2024.loc[scope_mask_2024 & ( true_intensity_change_2024) & ( pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "true_positive"

ERROR_COLORS = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_2024["plot_color_intensity_error_type"] = plotI_2024["intensity_error_type_2017_2024"].map(ERROR_COLORS)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_intensity_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outB = os.path.join(EXPORT_DIR_INTENSITY_2024, "map_2024_scope_intensity_change_error_type.png")
save_map_intensity_2024(fig, outB)

# ---------- Export metrics and attributes ----------
out_report = os.path.join(EXPORT_DIR_INTENSITY_2024, "intensity_change_classification_report_2024_scope.txt")
with open(out_report, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2024:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_2024:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_2024:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_2024:.4f}\n\n")
    f.write(report_int_2024)
    f.write("\n\n")
    f.write(cm_int_2024.to_string())

print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_INTENSITY_2024, "intensity_change_confusion_matrix_2024_scope.csv")
cm_int_2024.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_csv = os.path.join(EXPORT_DIR_INTENSITY_2024, "intensity_change_attributes_2024_scope.csv")
plotI_2024.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

intensity_gdf_2024 = plotI_2024.copy()

# %% [markdown]
# # 17、预测2035

# %% [markdown]
# ## 17.0 2035 推理的路径与年份设置

# %%
# 原始代码单元格索引：92
# ============================================================
# 17) 2035 Scenario Prediction — Joint-update version
# Future scenario, no ground-truth accuracy evaluation
#
# Trained 2024 model:
#   1995 + 2004 + 2017 -> 2024
#
# Scenario inference:
#   real 2004 + real 2017 + real 2024 -> 2035
#
# Slot mapping:
#   training slot 1995 <- real 2004
#   training slot 2004 <- real 2017
#   training slot 2017 <- real 2024
#
# Logic:
# - Update potential: xgb_potential_2024
# - Transform LU classifier: clf2_skl_2024, local class output
# - FAR/BCR regressors: far_reg_2024, bcr_reg_2024
# - Transform: selected and pred_LU != base_LU_2024
# - Renewal: selected and pred_LU == base_LU_2024 and FAR/BCR change >= 20%
# - None: not selected, or selected but no LU/density change
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import torch
from shapely.geometry import Point
from sklearn.neighbors import KDTree
from torch_geometric.data import Data
from matplotlib import cm
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# 17.0 Config + prerequisites
# ============================================================

DATA_DIR_2035 = DATA_DIR_2024 if "DATA_DIR_2024" in globals() else DATA_DIR
EXPORT_DIR_2035 = os.path.join(DATA_DIR_2035, "Exports_2035", "joint_update_2035")
os.makedirs(EXPORT_DIR_2035, exist_ok=True)

REF_YEARS_2035_REAL = [2004, 2017, 2024]
TRAIN_SLOT_YEARS_2035 = [1995, 2004, 2017]
SLOT_TO_REAL_2035 = {1995: 2004, 2004: 2017, 2017: 2024}

PRED_YEAR_2035 = 2035
UPDATE_TAU_2035 = 0.20
DEFAULT_RENEWAL_RATIO_2035 = 0.05
CONF_TH_2035 = 0.55

need_vars_2035 = [
    "grid_clipped", "res",
    "X_2024", "model_2024", "data_2024",
    "xgb_potential_2024", "clf2_skl_2024",
    "far_reg_2024", "bcr_reg_2024",
    "local_to_global_2024", "id_to_cls_2024",
    "SIX_CN_2024"
]
missing = [v for v in need_vars_2035 if v not in globals()]
if missing:
    raise RuntimeError(f"[17.0] Missing variables from 2024 pipeline: {missing}")

LANDUSE_GPKG_2035 = {
    2004: os.path.join(DATA_DIR_2035, "newlanduse2004.gpkg"),
    2017: os.path.join(DATA_DIR_2035, "newlanduse2017.gpkg"),
    2024: os.path.join(DATA_DIR_2035, "newlanduse2024.gpkg"),
}
SYNTAX_GPKG_2035 = {
    2004: os.path.join(DATA_DIR_2035, "spacesyntax2004.gpkg"),
    2017: os.path.join(DATA_DIR_2035, "spacesyntax2017.gpkg"),
    2024: os.path.join(DATA_DIR_2035, "spacesyntax2024.gpkg"),
}

def _exists_2035(p):
    return p is not None and os.path.exists(p)

print("[17.0] Checking key files...")
for y in REF_YEARS_2035_REAL:
    for p in [LANDUSE_GPKG_2035[y], SYNTAX_GPKG_2035[y]]:
        if not _exists_2035(p):
            print("[Warn] missing:", p)

print("[17.0] Ready")
print(" - real years:", REF_YEARS_2035_REAL, "-> 2035")
print(" - slot mapping:", SLOT_TO_REAL_2035)
print(" - grid:", len(grid_clipped))
print(" - X_2024 train columns:", X_2024.shape[1])

# %% [markdown]
# ## 17.1 六大谱系保留，其它全部映射为 Missing（保证全域节点）

# %%
# 原始代码单元格索引：94
# ============================================================
# 17.1 Mapping helpers
# ============================================================

SIX_CN_2035 = list(SIX_CN_2024)
SIX_SET_2035 = set(SIX_CN_2035)
MISSING_TOKEN_2035 = "缺失"

def normalize_six_label_2035(v: str) -> str:
    if v is None:
        return MISSING_TOKEN_2035
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN", "Missing"]:
        return MISSING_TOKEN_2035

    if s in SIX_SET_2035:
        return s

    if s in ["工业", "工业用地", "工业类"] or "工业" in s or "仓储" in s:
        return "工业类"
    if s in ["公共服务用地", "公共管理与公共服务用地", "公服用地", "公服设施用地", "公服设施类"] or "公共服务" in s or "公共管理" in s or "公服" in s or "教育" in s or "医疗" in s:
        return "公服设施类"
    if s in ["公用设施用地", "交通场站用地", "基础设施用地", "市政设施用地", "基础设施类"] or "公用设施" in s or "交通" in s or "市政" in s or "场站" in s:
        return "基础设施类"
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类", "公共空间", "公园绿地类"] or "公园" in s or "绿地" in s or "开敞空间" in s:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"] or "居住" in s or "住宅" in s:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类"] or "商业" in s or "商服" in s or "商贸" in s:
        return "商业类"

    return MISSING_TOKEN_2035

def map_to_raw_vis_2035(v: str) -> str:
    if v is None:
        return "缺失"
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN", "Missing"]:
        return "缺失"

    six = normalize_six_label_2035(s)
    if six != MISSING_TOKEN_2035:
        return six

    if "道路" in s or "路" in s:
        return "道路用地"
    if any(k in s for k in ["水域", "河", "湖", "塘", "溪", "水面"]):
        return "水域"
    if any(k in s for k in ["村镇", "乡村", "村庄", "建制镇", "城镇"]):
        return "村镇"
    if any(k in s for k in ["农林", "耕地", "林地", "农业", "园地", "草地"]):
        return "农林用地"
    if "预留" in s:
        return "预留用地"
    if "特殊" in s:
        return "特殊用地"

    return "缺失"

def pick_landuse_col_2035(gdf):
    if "谱系分" in gdf.columns:
        return "谱系分"
    if "用地性" in gdf.columns:
        return "用地性"
    for c in ["六大类", "分类", "landuse", "LU", "Type", "NEW_LU"]:
        if c in gdf.columns:
            return c
    raise ValueError(f"cannot find landuse column. cols={gdf.columns.tolist()[:50]}")

def light_fix_2035(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

def load_landuse_2035(path, target_crs):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs, allow_override=True)
    elif str(gdf.crs) != str(target_crs):
        gdf = gdf.to_crs(target_crs)
    gdf["geometry"] = gdf.geometry.apply(light_fix_2035)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    return gdf

def majority_by_area_2035(grid_gdf, land_gdf, class_col, out_col, fill_value="缺失"):
    land_small = land_gdf[["geometry", class_col]].copy()
    inter = gpd.overlay(grid_gdf[["cell_id", "geometry"]], land_small, how="intersection")

    if inter.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            out_col: [fill_value] * len(grid_gdf)
        })

    inter["_A_"] = inter.geometry.area.astype("float64")
    best = inter.loc[
        inter.groupby("cell_id")["_A_"].idxmax(),
        ["cell_id", class_col]
    ].rename(columns={class_col: out_col})

    out = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values}).merge(best, on="cell_id", how="left")
    out[out_col] = out[out_col].fillna(fill_value)
    return out

# %% [markdown]
# ## 17.2 读取 2004/2017/2024 用地并映射到格网 LU_YYYY + has_LU_YYYY（全域）

# %%
# 原始代码单元格索引：96
# ============================================================
# 17.2 LU table in training slot space + 2024 raw baseline
# ============================================================

lu_all_2035 = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values})
raw2024_tbl_2035 = None

for slot_y, real_y in SLOT_TO_REAL_2035.items():
    gdf_lu_real = load_landuse_2035(LANDUSE_GPKG_2035[real_y], grid_clipped.crs)
    col = pick_landuse_col_2035(gdf_lu_real)

    gdf_lu_real["NEW_LU"] = gdf_lu_real[col].apply(normalize_six_label_2035)

    tbl = majority_by_area_2035(
        grid_clipped,
        gdf_lu_real[["geometry", "NEW_LU"]],
        "NEW_LU",
        f"LU_{slot_y}",
        fill_value=MISSING_TOKEN_2035
    )
    tbl[f"has_LU_{slot_y}"] = (tbl[f"LU_{slot_y}"] != MISSING_TOKEN_2035).astype(int)
    lu_all_2035 = lu_all_2035.merge(tbl, on="cell_id", how="left")

    if real_y == 2024:
        gdf_lu_real["RAW_VIS_2024"] = gdf_lu_real[col].apply(map_to_raw_vis_2035)
        raw2024_tbl_2035 = majority_by_area_2035(
            grid_clipped,
            gdf_lu_real[["geometry", "RAW_VIS_2024"]],
            "RAW_VIS_2024",
            "LU_2024_raw",
            fill_value="缺失"
        )

for y in TRAIN_SLOT_YEARS_2035:
    lu_all_2035[f"LU_{y}"] = lu_all_2035[f"LU_{y}"].replace({"Missing": MISSING_TOKEN_2035}).fillna(MISSING_TOKEN_2035)
    lu_all_2035[f"has_LU_{y}"] = lu_all_2035[f"has_LU_{y}"].fillna(0).astype(int)

if raw2024_tbl_2035 is None:
    raise RuntimeError("raw2024_tbl_2035 not built. Check LANDUSE_GPKG_2035[2024].")

print("[17.2] lu_all_2035:", lu_all_2035.shape)
print(lu_all_2035[[f"LU_{y}" for y in TRAIN_SLOT_YEARS_2035]].head())
print("[17.2] 2024 baseline top:", raw2024_tbl_2035["LU_2024_raw"].value_counts().head(12).to_dict())

# %% [markdown]
# ## 17.3 邻域构成（计数 cnt_，排除 Missing）

# %%
# 原始代码单元格索引：98
# ============================================================
# 17.3 Neighbor features
# ============================================================

minx_2035, miny_2035, maxx_2035, maxy_2035 = grid_clipped.total_bounds
cell_size_2035 = float(res)

cent_2035 = grid_clipped.geometry.centroid
cols_2035 = np.round((cent_2035.x.values - minx_2035) / cell_size_2035).astype(int)
rows_2035 = np.round((cent_2035.y.values - miny_2035) / cell_size_2035).astype(int)

rc_df_2035 = pd.DataFrame({
    "cell_id": grid_clipped["cell_id"].values,
    "r": rows_2035,
    "c": cols_2035
})

pos_map_2035 = {(r, c): cid for cid, r, c in zip(rc_df_2035["cell_id"], rc_df_2035["r"], rc_df_2035["c"])}
cid_order_2035 = grid_clipped["cell_id"].values
cid_to_idx_2035 = {cid: i for i, cid in enumerate(cid_order_2035)}
cid_to_rc_2035 = {cid: (r, c) for cid, r, c in zip(rc_df_2035["cell_id"], rc_df_2035["r"], rc_df_2035["c"])}

DIRS_2035 = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

X_nbr_parts_2035 = []
for y in TRAIN_SLOT_YEARS_2035:
    lu_series = (
        lu_all_2035.set_index("cell_id")[f"LU_{y}"]
        .reindex(cid_order_2035)
        .fillna(MISSING_TOKEN_2035)
    )

    cats = [c for c in SIX_CN_2035 if c in set(lu_series.values)]
    cls2id = {k: i for i, k in enumerate(cats)}
    K = len(cats)

    lab = lu_series.map(lambda x: cls2id.get(x, -1)).astype(int).values
    counts = np.zeros((len(cid_order_2035), K), dtype=np.float32)

    for i, cid in enumerate(cid_order_2035):
        r, c = cid_to_rc_2035[cid]
        for dr, dc in DIRS_2035:
            nbr = pos_map_2035.get((r + dr, c + dc))
            if nbr is None:
                continue
            j = cid_to_idx_2035[nbr]
            k = lab[j]
            if k >= 0:
                counts[i, k] += 1.0

    cols_cnt = [f"nbr{y}_cnt_{name}" for name in cats]
    X_nbr_parts_2035.append(pd.DataFrame(counts, columns=cols_cnt).astype(np.float32))

X_nbr_2035 = pd.concat(X_nbr_parts_2035, axis=1) if X_nbr_parts_2035 else pd.DataFrame(index=np.arange(len(grid_clipped)))
print("[17.3] nbr features:", X_nbr_2035.shape)

# %% [markdown]
# ## 17.4 空间句法（overlay 到格网，长度加权）

# %%
# 原始代码单元格索引：100
# ============================================================
# 17.4 Syntax features
# ============================================================

def syntax_from_gpkg_for_year_2035(real_year, slot_year):
    path = SYNTAX_GPKG_2035.get(real_year, None)
    if path is None or not os.path.exists(path):
        print(f"[17.4][Warn] missing syntax {real_year} -> zeros")
        return pd.DataFrame({"cell_id": cid_order_2035})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(grid_clipped.crs, allow_override=True)
    elif str(ss.crs) != str(grid_clipped.crs):
        ss = ss.to_crs(grid_clipped.crs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": cid_order_2035})

    numeric_cols = [c for c in ss.columns if c != "geometry" and np.issubdtype(ss[c].dtype, np.number)]
    if not numeric_cols:
        return pd.DataFrame({"cell_id": cid_order_2035})

    ss2 = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss2, grid_clipped[["cell_id", "geometry"]], how="intersection")
        inter["wlen"] = inter.geometry.length.astype("float64")
    except Exception:
        ss2["centroid"] = ss2.geometry.centroid
        pts = ss2.set_geometry("centroid")
        inter = gpd.sjoin(pts, grid_clipped[["cell_id", "geometry"]], how="inner", predicate="within")
        inter["wlen"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": cid_order_2035})

    def agg(g):
        L = g["wlen"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["wlen"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    aggdf = inter.groupby("cell_id").apply(agg).reset_index()
    aggdf = aggdf.rename(columns={c: f"{c}_{slot_year}" for c in numeric_cols})

    out = pd.DataFrame({"cell_id": cid_order_2035}).merge(aggdf, on="cell_id", how="left").fillna(0.0)
    return out

X_syntax_list_2035 = []
for slot_y, real_y in SLOT_TO_REAL_2035.items():
    tmp = syntax_from_gpkg_for_year_2035(real_y, slot_y)
    X_syntax_list_2035.append(tmp.drop(columns=["cell_id"]).astype(np.float32))

X_syntax_2035 = pd.concat(X_syntax_list_2035, axis=1).astype(np.float32)
print("[17.4] syntax features:", X_syntax_2035.shape)

# %% [markdown]
# ## 17.5 距离（交通/公服 + 市中心）

# %%
# 原始代码单元格索引：102
# ============================================================
# 17.5 Distance features
# ============================================================

def to_points_2035(gdf):
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=grid_clipped.crs)
    pts = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        gt = g.geom_type
        if gt in ["Polygon", "MultiPolygon"]:
            pts.append(g.centroid)
        elif gt in ["LineString", "MultiLineString"]:
            pts.append(g.interpolate(0.5, normalized=True))
        else:
            pts.append(g.representative_point())
    return gpd.GeoDataFrame(geometry=pts, crs=gdf.crs)

def nearest_dist_2035(query_xy, ref_pts):
    if ref_pts is None or len(ref_pts) == 0:
        return np.full((len(query_xy),), 10000.0, dtype=np.float32)
    ref_xy = np.c_[ref_pts.geometry.x.values, ref_pts.geometry.y.values]
    kd = KDTree(ref_xy)
    d, _ = kd.query(query_xy, k=1)
    return d[:, 0].astype(np.float32)

cent_xy_2035 = np.c_[cent_2035.x.values, cent_2035.y.values].astype(np.float64)

X_dist_parts_2035 = []
for slot_y, real_y in SLOT_TO_REAL_2035.items():
    gdf_full_y = load_landuse_2035(LANDUSE_GPKG_2035[real_y], grid_clipped.crs)
    col = pick_landuse_col_2035(gdf_full_y)
    gdf_full_y["NEW_LU"] = gdf_full_y[col].apply(normalize_six_label_2035)

    trans = gdf_full_y[gdf_full_y["NEW_LU"] == "基础设施类"]
    pub = gdf_full_y[gdf_full_y["NEW_LU"] == "公服设施类"]

    d_trans = nearest_dist_2035(cent_xy_2035, to_points_2035(trans))
    d_pub = nearest_dist_2035(cent_xy_2035, to_points_2035(pub))

    X_dist_parts_2035.append(pd.DataFrame({
        f"dist_trans_{slot_y}": d_trans,
        f"dist_public_{slot_y}": d_pub,
    }).astype(np.float32))

center_lon, center_lat = 120.6167, 31.3167
center_pt_2035 = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped.crs).iloc[0]
dist_center_2035 = np.sqrt((cent_xy_2035[:, 0] - center_pt_2035.x) ** 2 + (cent_xy_2035[:, 1] - center_pt_2035.y) ** 2).astype(np.float32)

X_dist_2035 = pd.concat(
    X_dist_parts_2035 + [pd.DataFrame({"dist_center": dist_center_2035})],
    axis=1
).astype(np.float32)
print("[17.5] dist features:", X_dist_2035.shape)

# %% [markdown]
# ## 17.6 GHSL（按质心采样）→ FAR_2004/FAR_2017/FAR_2024

# %%
# 原始代码单元格索引：104
# ============================================================
# 17.6 GHSL -> FAR/BCR in slot years + real 2024 baseline
# ============================================================

def _find_best_ghsl_tif(data_dir, kind="Surface", target_year=2024):
    import re
    pat = re.compile(rf"Suzhou_Built_{kind}_(\d{{4}})_UTM51N\.tif$", re.I)
    candidates = []
    for fn in os.listdir(data_dir):
        m = pat.match(fn)
        if m:
            y = int(m.group(1))
            candidates.append((abs(y - target_year), y, os.path.join(data_dir, fn)))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: (x[0], x[1]))
    _, ybest, pbest = candidates[0]
    return ybest, pbest

def sample_raster_values_2035(tif_path, xs, ys):
    with rasterio.open(tif_path) as src:
        nd = src.nodata
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))), dtype=np.float64, count=len(xs))
        vals = np.where(np.isnan(vals), 0.0, vals)
        if nd is not None:
            vals = np.where(vals == nd, 0.0, vals)
        vals = np.where(vals < 0, 0.0, vals)
        return vals

CELL_SIZE_2035 = float(res)
A_CELL_2035 = CELL_SIZE_2035 * CELL_SIZE_2035
H_STOREY_2035 = 3.3

xs_2035 = grid_clipped.geometry.centroid.x.values
ys_2035 = grid_clipped.geometry.centroid.y.values

ghsl_df_2035 = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values})
tif_used_2035 = {}

for slot_y, real_y in SLOT_TO_REAL_2035.items():
    target_ghsl_year = 2025 if real_y == 2024 else real_y

    y_s, p_s = _find_best_ghsl_tif(DATA_DIR_2035, kind="Surface", target_year=target_ghsl_year)
    y_v, p_v = _find_best_ghsl_tif(DATA_DIR_2035, kind="Volume", target_year=target_ghsl_year)

    if p_s is None or p_v is None:
        raise FileNotFoundError(f"Missing GHSL Surface/Volume tif for target year {target_ghsl_year}")

    tif_used_2035[real_y] = {
        "surface_year": y_s,
        "surface_path": p_s,
        "volume_year": y_v,
        "volume_path": p_v,
    }

    s = sample_raster_values_2035(p_s, xs_2035, ys_2035)
    v = sample_raster_values_2035(p_v, xs_2035, ys_2035)

    bcr = np.clip(s / A_CELL_2035, 0.0, 1.0)
    far = v / (A_CELL_2035 * H_STOREY_2035)

    ghsl_df_2035[f"BCR_{slot_y}"] = bcr.astype(np.float32)
    ghsl_df_2035[f"FAR_{slot_y}"] = far.astype(np.float32)

    if real_y == 2024:
        ghsl_df_2035["BCR_2024_base"] = bcr.astype(np.float32)
        ghsl_df_2035["FAR_2024_base"] = far.astype(np.float32)

print("[17.6] GHSL tif used:")
for real_y, u in tif_used_2035.items():
    print(f"  real={real_y} | Surface={u['surface_year']} | Volume={u['volume_year']}")

print("[17.6] GHSL columns:", [c for c in ghsl_df_2035.columns if c.startswith("FAR_") or c.startswith("BCR_")])

# %% [markdown]
# ## 17.7 把所有 2035 输入特征拼成 X_raw_2035，并做 one-hot（LU2004/LU2017/LU2024）

# %%
# 原始代码单元格索引：106
# ============================================================
# 17.7 Assemble X_raw_2035
# ============================================================

def onehot_2035(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

cid_order_2035 = grid_clipped["cell_id"].values
lu_df_2035 = lu_all_2035.set_index("cell_id").reindex(cid_order_2035).reset_index()

X_parts_2035 = []

for y in TRAIN_SLOT_YEARS_2035:
    X_parts_2035.append(onehot_2035(lu_df_2035[f"LU_{y}"], f"LU{y}"))

# match 2024 training: FAR only for REF_YEARS_2024
X_parts_2035.append(
    ghsl_df_2035.set_index("cell_id").reindex(cid_order_2035)[
        [f"FAR_{y}" for y in TRAIN_SLOT_YEARS_2035]
    ].reset_index(drop=True).astype(np.float32)
)

X_parts_2035.append(X_nbr_2035.reset_index(drop=True))
X_parts_2035.append(X_syntax_2035.reset_index(drop=True))
X_parts_2035.append(X_dist_2035.reset_index(drop=True))

X_raw_2035 = pd.concat(X_parts_2035, axis=1).fillna(0.0).astype(np.float32)
X_raw_2035.columns = X_raw_2035.columns.map(str)
X_raw_2035 = X_raw_2035.loc[:, ~pd.Index(X_raw_2035.columns).duplicated(keep="last")].copy()

print("[17.7] X_raw_2035:", X_raw_2035.shape)

# %% [markdown]
# ## 17.8 严格对齐训练 X 的列，并做同口径缩放（不改 X 本体）

# %%
# 原始代码单元格索引：108
# ============================================================
# 17.8 Align to X_2024 training schema + scaling
# ============================================================

X_2035 = X_raw_2035.reindex(columns=list(X_2024.columns), fill_value=0.0).astype(np.float32)

if "cont_cols_2024" in globals() and "scaler_2024" in globals():
    X_2035.loc[:, cont_cols_2024] = scaler_2024.transform(X_2035[cont_cols_2024])
    print("[17.8] Scaling reused from 2024 model:", len(cont_cols_2024))
else:
    print("[17.8][Warn] scaler_2024/cont_cols_2024 missing. X_2035 will not be rescaled here.")

X_2035_np = np.nan_to_num(X_2035.values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
print("[17.8] X_2035 aligned:", X_2035.shape)

# %% [markdown]
# ## 17.9 构图（全节点）→ GNN 得到 embedding h → XGB(h+X) 输出 2035

# %%
# 原始代码单元格索引：110
# ============================================================
# 17.9) Scenario inference for 2035, scope-limited
# Future scenario:
# - No true 2035 LU, so scope cannot be "2024 and 2035 both six-lineage".
# - Scope is defined by baseline 2024 LU:
#   only LU_2024 in six lineage classes can enter Transform/Renewal/None scenario.
# - Out-of-scope cells are assigned "out_of_scope" and excluded from scenario update.
#
# Prediction logic within scope:
# 1) Update potential model predicts Updated by probability threshold.
# 2) For predicted Updated cells:
#    - if predicted LU != 2024 LU and confidence >= threshold: Transform
#    - if not Transform and predicted FAR/BCR change >= 20%: Renewal
#    - otherwise: None
# ============================================================

import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from torch_geometric.data import Data

UPDATE_THRESHOLD_2035 = globals().get("UPDATE_THRESHOLD_2024", 0.50)
UPDATE_TAU_2035 = globals().get("UPDATE_TAU_2035", 0.20)
CONF_TH_2035 = globals().get("CONF_TH_2035", 0.55)

# ---- reorder X to data_2024 graph node order
node_cids_2035 = np.asarray(df_all_2024["cell_id"].values) if "df_all_2024" in globals() else np.asarray(grid_clipped["cell_id"].values)

X2035_df = X_2035.copy()
X2035_df["cell_id"] = np.asarray(grid_clipped["cell_id"].values)
X2035_df = X2035_df.set_index("cell_id").reindex(node_cids_2035).fillna(0.0)
X2035_np_graph = X2035_df.values.astype(np.float32)

data_2035 = Data(
    x=torch.tensor(X2035_np_graph, dtype=torch.float32),
    edge_index=data_2024.edge_index,
    edge_weight=data_2024.edge_weight
)

model_2024.eval()
with torch.no_grad():
    logits_2035, far_hat_2035, h_2035 = model_2024(
        data_2035.x,
        data_2035.edge_index,
        data_2035.edge_weight
    )

emb_2035 = h_2035.detach().cpu().numpy().astype(np.float32)
Z_full_2035 = np.hstack([emb_2035, X2035_np_graph]).astype(np.float32)
Z_full_2035 = np.nan_to_num(Z_full_2035, nan=0.0, posinf=0.0, neginf=0.0)

# ---------- Base tables aligned to graph order ----------
base_tbl_2035 = (
    pd.DataFrame({"cell_id": node_cids_2035})
    .merge(raw2024_tbl_2035, on="cell_id", how="left")
    .merge(ghsl_df_2035[["cell_id", "FAR_2024_base", "BCR_2024_base"]], on="cell_id", how="left")
)

base_tbl_2035["LU_2024_raw"] = base_tbl_2035["LU_2024_raw"].fillna("缺失")
base_tbl_2035["FAR_2024_base"] = base_tbl_2035["FAR_2024_base"].fillna(0.0).astype(np.float32)
base_tbl_2035["BCR_2024_base"] = base_tbl_2035["BCR_2024_base"].fillna(0.0).astype(np.float32)

base_lu_2024 = base_tbl_2035["LU_2024_raw"].astype(str).values
base_far_2024 = base_tbl_2035["FAR_2024_base"].astype(np.float32).values
base_bcr_2024 = base_tbl_2035["BCR_2024_base"].astype(np.float32).values

# Future scope:
# only baseline 2024 six-lineage built-up classes are candidates for urban renewal.
scope_mask_2024_2035 = np.isin(base_lu_2024, list(SIX_SET_2035))

# ---------- 1) Update potential ----------
p_update_2035 = xgb_potential_2024.predict_proba(X2035_np_graph)[:, 1].astype(np.float32)

selected_2035 = np.zeros(len(base_tbl_2035), dtype=bool)
selected_2035[scope_mask_2024_2035] = (
    p_update_2035[scope_mask_2024_2035] >= UPDATE_THRESHOLD_2035
)

# ---------- 2) Transform LU prediction ----------
pred_local_2035 = clf2_skl_2024.predict(Z_full_2035).astype(int)
pred_global_2035 = np.array([local_to_global_2024[i] for i in pred_local_2035], dtype=int)
pred_lu_2035 = np.array([id_to_cls_2024[int(i)] for i in pred_global_2035], dtype=object)

pred_conf_2035 = clf2_skl_2024.predict_proba(Z_full_2035).max(axis=1).astype(np.float32)

# ---------- 3) FAR/BCR predictions ----------
pred_far_2035 = np.clip(far_reg_2024.predict(Z_full_2035).astype(np.float32), 0.0, None)
pred_bcr_2035 = np.clip(bcr_reg_2024.predict(Z_full_2035).astype(np.float32), 0.0, 1.0)

far_ratio_2035 = np.abs(pred_far_2035 - base_far_2024) / (np.abs(base_far_2024) + 1e-6)
bcr_ratio_2035 = np.abs(pred_bcr_2035 - base_bcr_2024) / (np.abs(base_bcr_2024) + 1e-6)
density_change_2035 = (far_ratio_2035 >= UPDATE_TAU_2035) | (bcr_ratio_2035 >= UPDATE_TAU_2035)

# ---------- 4) Scenario update type, scope-limited ----------
pred_transform_2035 = (
    scope_mask_2024_2035
    & selected_2035
    & (pred_conf_2035 >= CONF_TH_2035)
    & (pred_lu_2035 != base_lu_2024)
)

pred_renewal_2035 = (
    scope_mask_2024_2035
    & selected_2035
    & (~pred_transform_2035)
    & density_change_2035
)

pred_update_type_2035 = np.full(len(base_tbl_2035), "out_of_scope", dtype=object)
pred_update_type_2035[scope_mask_2024_2035] = "none"
pred_update_type_2035[pred_renewal_2035] = "renewal"
pred_update_type_2035[pred_transform_2035] = "transform"

# ---------- 5) Final scenario LU/FAR/BCR ----------
final_lu_2035 = base_lu_2024.copy()
final_lu_2035[pred_transform_2035] = pred_lu_2035[pred_transform_2035]

final_far_2035 = base_far_2024.copy()
final_bcr_2035 = base_bcr_2024.copy()

mask_density_apply = pred_transform_2035 | pred_renewal_2035
final_far_2035[mask_density_apply] = pred_far_2035[mask_density_apply]
final_bcr_2035[mask_density_apply] = pred_bcr_2035[mask_density_apply]

# ---------- 6) Assemble scenario GeoDataFrame ----------
gdf_vis_2035 = (
    grid_clipped[["cell_id", "geometry"]]
    .merge(base_tbl_2035, on="cell_id", how="left")
)

gdf_vis_2035["scope_2024_2035"] = scope_mask_2024_2035.astype(int)
gdf_vis_2035["update_prob_2035"] = p_update_2035
gdf_vis_2035["selected_2035"] = selected_2035.astype(int)

gdf_vis_2035["pred_LU_2035"] = pred_lu_2035
gdf_vis_2035["pred_conf_2035"] = pred_conf_2035
gdf_vis_2035["pred_FAR_2035"] = pred_far_2035
gdf_vis_2035["pred_BCR_2035"] = pred_bcr_2035

gdf_vis_2035["far_ratio_2035"] = far_ratio_2035.astype(np.float32)
gdf_vis_2035["bcr_ratio_2035"] = bcr_ratio_2035.astype(np.float32)
gdf_vis_2035["pred_intensity_changed_2035"] = density_change_2035.astype(int)

gdf_vis_2035["pred_update_type_2035"] = pred_update_type_2035
gdf_vis_2035["final_LU_2035"] = final_lu_2035
gdf_vis_2035["final_FAR_2035"] = final_far_2035.astype(np.float32)
gdf_vis_2035["final_BCR_2035"] = final_bcr_2035.astype(np.float32)

# Compatibility columns for cost-benefit section
gdf_vis_2035["FAR_2024"] = gdf_vis_2035["FAR_2024_base"].astype(np.float32)
gdf_vis_2035["BCR_2024"] = gdf_vis_2035["BCR_2024_base"].astype(np.float32)

print("[17.9] gdf_vis_2035 ready for scope-limited scenario visualization.")
print("N total:", len(gdf_vis_2035))
print("Scope cells, 2024 six-lineage:", int(scope_mask_2024_2035.sum()))
print("Out-of-scope cells:", int((~scope_mask_2024_2035).sum()))
print("Selected by update threshold:", int(selected_2035.sum()))
print("Selected ratio in scope:", float(selected_2035.sum() / max(scope_mask_2024_2035.sum(), 1)))
print("Update threshold:", UPDATE_THRESHOLD_2035)
print("FAR/BCR threshold:", UPDATE_TAU_2035)
print("Transform confidence threshold:", CONF_TH_2035)

print("\nPredicted update type counts:")
print(pd.Series(pred_update_type_2035).value_counts())

print("\nSelected baseline LU counts:")
print(pd.Series(base_lu_2024[selected_2035]).value_counts().head(12))

print("\nFinal LU counts:")
print(pd.Series(final_lu_2035).value_counts().head(12))

print("\nFAR/BCR stats:")
print(
    gdf_vis_2035[
        ["FAR_2024", "pred_FAR_2035", "final_FAR_2035", "BCR_2024", "pred_BCR_2035", "final_BCR_2035"]
    ].describe().loc[["mean", "min", "max"]]
)

# %% [markdown]
# ## 17.9.1 LU-FAR/BCR consistency constraint for 2035 scenario

# %%
# 原始代码单元格索引：112
# ============================================================
# 17.9.1 LU-FAR/BCR consistency constraint for 2035 scenario
# 目的：
# - 不改变 LU 与 FAR/BCR “两条线分别预测”的模型逻辑
# - 只在 2035 情境推演最终输出前，加入规划合理性约束
# - 重点修正：公共空间类不应出现高 FAR/BCR
#
# 放置位置：
# - 放在 17.9 之后
# - 放在 17.10 成本收益 和 18 可视化 之前
# ============================================================

import numpy as np
import pandas as pd

print("\n[17.9.1] Applying LU-FAR/BCR consistency constraint for 2035 scenario...")

need_vars = [
    "gdf_vis_2035",
    "UPDATE_TAU_2035",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[17.9.1] Missing required variables: {missing}. Please run Section 17.9 first.")

need_cols = [
    "cell_id",
    "final_LU_2035",
    "final_FAR_2035",
    "final_BCR_2035",
    "FAR_2024",
    "BCR_2024",
    "pred_update_type_2035",
]
missing_cols = [c for c in need_cols if c not in gdf_vis_2035.columns]
if missing_cols:
    raise RuntimeError(f"[17.9.1] gdf_vis_2035 missing columns: {missing_cols}")

# ---------- 1) Preserve raw model outputs ----------
if "raw_final_FAR_2035" not in gdf_vis_2035.columns:
    gdf_vis_2035["raw_final_FAR_2035"] = gdf_vis_2035["final_FAR_2035"].astype(np.float32)

if "raw_final_BCR_2035" not in gdf_vis_2035.columns:
    gdf_vis_2035["raw_final_BCR_2035"] = gdf_vis_2035["final_BCR_2035"].astype(np.float32)

if "raw_pred_update_type_2035" not in gdf_vis_2035.columns:
    gdf_vis_2035["raw_pred_update_type_2035"] = gdf_vis_2035["pred_update_type_2035"].astype(str)

# ---------- 2) Build empirical caps from historical data if available ----------
# 公共空间类：硬约束，FAR/BCR 不应高。
# 基础设施类：BCR 可较高，按老师意见上限放宽到 0.80。
# 公服设施类：采用历史分布 P95 + 经验上限。
# 居住、商业、工业不强行压低。

def _collect_hist_intensity():
    parts = []

    if "df_all_2024" in globals():
        for yr in [2017, 2024]:
            lu_col = f"LU_{yr}"
            far_col = f"FAR_{yr}"
            bcr_col = f"BCR_{yr}"
            if all(c in df_all_2024.columns for c in [lu_col, far_col, bcr_col]):
                tmp = df_all_2024[[lu_col, far_col, bcr_col]].copy()
                tmp.columns = ["LU", "FAR", "BCR"]
                tmp["year"] = yr
                parts.append(tmp)

    if "df_all" in globals():
        for yr in [2004, 2017]:
            lu_col = f"LU_{yr}"
            far_col = f"FAR_{yr}"
            bcr_col = f"BCR_{yr}"
            if all(c in df_all.columns for c in [lu_col, far_col, bcr_col]):
                tmp = df_all[[lu_col, far_col, bcr_col]].copy()
                tmp.columns = ["LU", "FAR", "BCR"]
                tmp["year"] = yr
                parts.append(tmp)

    if not parts:
        return pd.DataFrame(columns=["LU", "FAR", "BCR", "year"])

    hist = pd.concat(parts, axis=0, ignore_index=True)
    hist["LU"] = hist["LU"].astype(str)
    hist["FAR"] = pd.to_numeric(hist["FAR"], errors="coerce").clip(lower=0)
    hist["BCR"] = pd.to_numeric(hist["BCR"], errors="coerce").clip(lower=0, upper=1)
    hist = hist.dropna(subset=["LU", "FAR", "BCR"])
    return hist

hist_intensity_2035 = _collect_hist_intensity()

def _q95_or_default(hist, lu_name, col, default_value):
    vals = hist.loc[hist["LU"] == lu_name, col].dropna().values
    if len(vals) == 0:
        return float(default_value)
    return float(np.percentile(vals, 95))

# 专家约束 + 历史分布约束
far_cap_public_space = 0.20
bcr_cap_public_space = 0.20

far_cap_infra = min(_q95_or_default(hist_intensity_2035, "基础设施类", "FAR", 1.20), 1.20)
bcr_cap_infra = min(_q95_or_default(hist_intensity_2035, "基础设施类", "BCR", 0.80), 0.80)

far_cap_public_service = min(_q95_or_default(hist_intensity_2035, "公服设施类", "FAR", 3.50), 3.50)
bcr_cap_public_service = min(_q95_or_default(hist_intensity_2035, "公服设施类", "BCR", 0.65), 0.65)

LU_INTENSITY_CAPS_2035 = {
    "公共空间类": {
        "FAR_max": far_cap_public_space,
        "BCR_max": bcr_cap_public_space,
        "reason": "hard planning constraint: public space should not have high intensity",
    },
    "基础设施类": {
        "FAR_max": far_cap_infra,
        "BCR_max": bcr_cap_infra,
        "reason": "empirical P95 + planning cap for infrastructure; BCR cap allows up to 0.80",
    },
    "公服设施类": {
        "FAR_max": far_cap_public_service,
        "BCR_max": bcr_cap_public_service,
        "reason": "empirical P95 + planning cap for public services",
    },
}

print("[17.9.1] Intensity caps:")
for lu_name, caps in LU_INTENSITY_CAPS_2035.items():
    print(
        f"  {lu_name}: FAR <= {caps['FAR_max']:.3f}, "
        f"BCR <= {caps['BCR_max']:.3f} | {caps['reason']}"
    )

# ---------- 3) Apply caps to final FAR/BCR ----------
final_lu = gdf_vis_2035["final_LU_2035"].astype(str).values

far_before = pd.to_numeric(gdf_vis_2035["final_FAR_2035"], errors="coerce").fillna(0).clip(lower=0).values.astype(np.float32)
bcr_before = pd.to_numeric(gdf_vis_2035["final_BCR_2035"], errors="coerce").fillna(0).clip(lower=0, upper=1).values.astype(np.float32)

far_after = far_before.copy()
bcr_after = bcr_before.copy()

gdf_vis_2035["intensity_constraint_applied_2035"] = False
gdf_vis_2035["intensity_constraint_reason_2035"] = ""

for lu_name, caps in LU_INTENSITY_CAPS_2035.items():
    mask_lu = final_lu == lu_name

    far_cap = float(caps["FAR_max"])
    bcr_cap = float(caps["BCR_max"])

    mask_far_clip = mask_lu & (far_after > far_cap)
    mask_bcr_clip = mask_lu & (bcr_after > bcr_cap)
    mask_clip = mask_far_clip | mask_bcr_clip

    far_after[mask_far_clip] = far_cap
    bcr_after[mask_bcr_clip] = bcr_cap

    gdf_vis_2035.loc[mask_clip, "intensity_constraint_applied_2035"] = True
    gdf_vis_2035.loc[mask_clip, "intensity_constraint_reason_2035"] = (
        f"{lu_name}: FAR/BCR clipped by LU-intensity consistency rule"
    )

gdf_vis_2035["final_FAR_2035"] = far_after.astype(np.float32)
gdf_vis_2035["final_BCR_2035"] = bcr_after.astype(np.float32)

gdf_vis_2035["constrained_final_FAR_2035"] = gdf_vis_2035["final_FAR_2035"].astype(np.float32)
gdf_vis_2035["constrained_final_BCR_2035"] = gdf_vis_2035["final_BCR_2035"].astype(np.float32)

# ---------- 4) Recompute FAR/BCR change after constraint ----------
base_far = pd.to_numeric(gdf_vis_2035["FAR_2024"], errors="coerce").fillna(0).clip(lower=0).values.astype(np.float32)
base_bcr = pd.to_numeric(gdf_vis_2035["BCR_2024"], errors="coerce").fillna(0).clip(lower=0, upper=1).values.astype(np.float32)

far_ratio_constrained = np.abs(far_after - base_far) / (np.abs(base_far) + 1e-6)
bcr_ratio_constrained = np.abs(bcr_after - base_bcr) / (np.abs(base_bcr) + 1e-6)
density_change_constrained = (far_ratio_constrained >= UPDATE_TAU_2035) | (bcr_ratio_constrained >= UPDATE_TAU_2035)

gdf_vis_2035["far_ratio_2035_constrained"] = far_ratio_constrained.astype(np.float32)
gdf_vis_2035["bcr_ratio_2035_constrained"] = bcr_ratio_constrained.astype(np.float32)
gdf_vis_2035["density_change_2035_constrained"] = density_change_constrained.astype(bool)

# ---------- 5) Update predicted type only where needed ----------
# Transform：只要 LU 变化，仍然是 Transform。
# Renewal：必须在约束后仍满足 FAR/BCR 变化 >= 20%，否则降为 None。
# out_of_scope：保持 out_of_scope。
ptype = gdf_vis_2035["pred_update_type_2035"].astype(str).values.copy()

mask_raw_transform = ptype == "transform"
mask_raw_renewal = ptype == "renewal"
mask_out_scope = ptype == "out_of_scope"

ptype[mask_raw_renewal & (~density_change_constrained)] = "none"
ptype[mask_raw_transform] = "transform"
ptype[mask_out_scope] = "out_of_scope"

gdf_vis_2035["pred_update_type_2035"] = ptype
gdf_vis_2035["selected_2035"] = np.isin(ptype, ["transform", "renewal"])

pred_update_type_2035 = gdf_vis_2035["pred_update_type_2035"].astype(str).values
selected_2035 = gdf_vis_2035["selected_2035"].astype(bool).values
final_far_2035 = gdf_vis_2035["final_FAR_2035"].astype(np.float32).values
final_bcr_2035 = gdf_vis_2035["final_BCR_2035"].astype(np.float32).values

# ---------- 6) Report ----------
n_clip = int(gdf_vis_2035["intensity_constraint_applied_2035"].sum())
n_public_space_clip = int(
    ((gdf_vis_2035["final_LU_2035"].astype(str) == "公共空间类")
     & (gdf_vis_2035["intensity_constraint_applied_2035"])).sum()
)
n_infra_clip = int(
    ((gdf_vis_2035["final_LU_2035"].astype(str) == "基础设施类")
     & (gdf_vis_2035["intensity_constraint_applied_2035"])).sum()
)

print("\n[17.9.1] Constraint summary:")
print("Cells with intensity constraint applied:", n_clip)
print("  Public Space clipped cells:", n_public_space_clip)
print("  Infrastructure clipped cells:", n_infra_clip)

print("\n[17.9.1] Update type before constraint:")
print(gdf_vis_2035["raw_pred_update_type_2035"].value_counts(dropna=False))

print("\n[17.9.1] Update type after constraint:")
print(gdf_vis_2035["pred_update_type_2035"].value_counts(dropna=False))

print("\n[17.9.1] FAR/BCR before vs after constraint:")
print(pd.DataFrame({
    "raw_final_FAR_2035": gdf_vis_2035["raw_final_FAR_2035"],
    "final_FAR_2035": gdf_vis_2035["final_FAR_2035"],
    "raw_final_BCR_2035": gdf_vis_2035["raw_final_BCR_2035"],
    "final_BCR_2035": gdf_vis_2035["final_BCR_2035"],
}).describe().loc[["mean", "min", "max"]])

print("\n[17.9.1] Public Space FAR/BCR after constraint:")
mask_ps = gdf_vis_2035["final_LU_2035"].astype(str) == "公共空间类"
if mask_ps.any():
    print(gdf_vis_2035.loc[mask_ps, ["final_FAR_2035", "final_BCR_2035"]].describe().loc[["mean", "min", "max"]])
else:
    print("No Public Space cells in final_LU_2035.")

print("\n[17.9.1] Infrastructure FAR/BCR after constraint:")
mask_infra = gdf_vis_2035["final_LU_2035"].astype(str) == "基础设施类"
if mask_infra.any():
    print(gdf_vis_2035.loc[mask_infra, ["final_FAR_2035", "final_BCR_2035"]].describe().loc[["mean", "min", "max"]])
else:
    print("No Infrastructure cells in final_LU_2035.")

print("\n[17.9.1] Done. Please rerun Section 17.10 and Section 18 after this cell.")

# %% [markdown]
# ## 17.10 成本-收益估算（2035）

# %%
# 原始代码单元格索引：114
# ============================================================
# 17.10) Cost & Benefit estimation for 2035 joint-update scenario
#
# Joint-update logic:
# - Transform: LU changes
#   -> demolition + compensation + reconstruction + green/road cost
# - Renewal: LU unchanged but FAR/BCR changes
#   -> light renovation / redevelopment cost, no full relocation compensation by default
# - None:
#   -> no cost / no benefit
#
# Required:
# - gdf_vis_2035 from Section 17
# Required columns:
# - selected_2035
# - pred_update_type_2035
# - LU_2024_raw
# - final_LU_2035
# - FAR_2024
# - final_FAR_2035
# - final_BCR_2035
# ============================================================

import os
import numpy as np
import pandas as pd

assert "gdf_vis_2035" in globals(), "Missing gdf_vis_2035. Run Section 17 first."

def _ensure_cn_baseline_classes_2035(gdf):
    """If LU labels are in English, map them to Chinese; if already Chinese, no-op."""
    EN2CN = {
        "Residential": "居住类",
        "Commercial": "商业类",
        "Public Services": "公服设施类",
        "Infrastructure": "基础设施类",
        "Public Space": "公共空间类",
        "Industrial": "工业类",
        "Agriculture/Forest": "农林用地",
        "Village/Town": "村镇",
        "Water": "水域",
        "Reserved": "预留用地",
        "Special Use": "特殊用地",
        "Road": "道路用地",
        "Other/Unknown": "缺失",
        "Missing": "缺失",
    }

    out = gdf.copy()
    for col in ["LU_2024_raw", "final_LU_2035", "pred_LU_2035"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: EN2CN.get(v, v))
    return out

def evaluate_cost_benefit_2035_joint(
    gdf_vis_2035,

    # =========================
    # Transform cost parameters
    # =========================
    # demolition, yuan / m2 existing building floor area
    demol_cost_res=80.0,
    demol_cost_ind=100.0,
    demol_cost_other=50.0,

    # external compensation, yuan / m2 existing building floor area
    comp_res=22000.0,
    comp_com=20000.0,
    comp_ind=3000.0,
    comp_infra=2800.0,

    # reconstruction, yuan / m2 new building floor area
    cons_res_rebuild=8500.0,
    cons_com_rebuild=9000.0,
    cons_ind_rebuild=5000.0,
    cons_infra_rebuild=7000.0,
    cons_public_rebuild=6500.0,

    # =========================
    # Renewal cost parameters
    # =========================
    # light renovation / internal renewal, yuan / m2 changed floor area
    renov_res=1250.0,
    renov_com=1800.0,
    renov_ind=2000.0,
    renov_infra=2000.0,
    renov_public=1800.0,
    renov_other=1000.0,

    # for renewal, only charge cost on changed floor area by default
    renewal_cost_on="changed_floor_area",  # "changed_floor_area" or "new_floor_area"

    # =========================
    # Land-based public costs
    # =========================
    green_cost_per_m2_land=200.0,
    green_share_transform=0.04,
    green_share_renewal=0.015,

    road_cost_major=5000.0,
    road_cost_minor=3000.0,
    road_cost_block=1500.0,
    road_share_transform=0.08,
    road_share_renewal=0.02,
    road_mix=(0.3, 0.4, 0.3),

    # =========================
    # Benefits
    # =========================
    # land revenue, yuan / m2 land area, only for transform into revenue-generating classes
    land_rev_res=25000.0,
    land_rev_com=25000.0,
    land_rev_ind=2000.0,

    # renewal benefit proxy, yuan / m2 increased building floor area
    renewal_value_res=3000.0,
    renewal_value_com=3500.0,
    renewal_value_ind=2500.0,
    renewal_value_infra=1500.0,
    renewal_value_public=1500.0,
    renewal_value_other=1000.0,

    # city-level tax increment, default not spatially allocated
    tax_allocate_mode="none",  # "none" or "proportional_to_industrial_area"
    tax_growth_rate=0.03,
    tax_base_2024_yuan=5.414e9,
    tax_horizon_years=11,
):
    gdf = _ensure_cn_baseline_classes_2035(gdf_vis_2035)

    need = [
        "geometry",
        "selected_2035",
        "pred_update_type_2035",
        "LU_2024_raw",
        "final_LU_2035",
        "FAR_2024",
        "final_FAR_2035",
    ]
    miss = [c for c in need if c not in gdf.columns]
    if miss:
        raise RuntimeError(f"gdf_vis_2035 missing required columns for cost-benefit: {miss}")

    # Optional BCR columns
    if "BCR_2024" not in gdf.columns:
        gdf["BCR_2024"] = 0.0
    if "final_BCR_2035" not in gdf.columns:
        gdf["final_BCR_2035"] = gdf["BCR_2024"].astype(float)

    land_area = gdf.geometry.area.astype(float).values

    far_old = gdf["FAR_2024"].astype(float).fillna(0.0).values
    far_new = gdf["final_FAR_2035"].astype(float).fillna(0.0).values

    bcr_old = gdf["BCR_2024"].astype(float).fillna(0.0).values
    bcr_new = gdf["final_BCR_2035"].astype(float).fillna(0.0).values

    bld_area_old = np.maximum(0.0, far_old) * land_area
    bld_area_new = np.maximum(0.0, far_new) * land_area
    bld_area_delta = np.maximum(0.0, bld_area_new - bld_area_old)
    bld_area_changed_abs = np.abs(bld_area_new - bld_area_old)

    sel = gdf["selected_2035"].astype(bool).values
    update_type = gdf["pred_update_type_2035"].astype(str).values

    is_transform = sel & (update_type == "transform")
    is_renewal = sel & (update_type == "renewal")
    is_updated = is_transform | is_renewal

    base_cls = gdf["LU_2024_raw"].astype(str).values
    final_cls = gdf["final_LU_2035"].astype(str).values

    def _is_res(cn):
        return cn in ["居住类"]

    def _is_com(cn):
        return cn in ["商业类"]

    def _is_ind(cn):
        return cn in ["工业类"]

    def _is_infra(cn):
        return cn in ["基础设施类"]

    def _is_public(cn):
        return cn in ["公服设施类", "公共空间类"]

    def _is_other(cn):
        return cn in ["农林用地", "村镇", "水域", "道路用地", "预留用地", "特殊用地", "缺失"]

    base_is_res = np.array([_is_res(x) for x in base_cls])
    base_is_com = np.array([_is_com(x) for x in base_cls])
    base_is_ind = np.array([_is_ind(x) for x in base_cls])
    base_is_infra = np.array([_is_infra(x) for x in base_cls])
    base_is_public = np.array([_is_public(x) for x in base_cls])

    final_is_res = np.array([_is_res(x) for x in final_cls])
    final_is_com = np.array([_is_com(x) for x in final_cls])
    final_is_ind = np.array([_is_ind(x) for x in final_cls])
    final_is_infra = np.array([_is_infra(x) for x in final_cls])
    final_is_public = np.array([_is_public(x) for x in final_cls])

    # =====================================================
    # Costs: Transform
    # =====================================================
    demol_rate = np.full(len(gdf), demol_cost_other, dtype=float)
    demol_rate[base_is_res] = demol_cost_res
    demol_rate[base_is_ind] = demol_cost_ind
    demol_cost = np.where(is_transform, demol_rate * bld_area_old, 0.0)

    comp_rate = np.zeros(len(gdf), dtype=float)
    comp_rate[base_is_res] = comp_res
    comp_rate[base_is_com] = comp_com
    comp_rate[base_is_ind] = comp_ind
    comp_rate[base_is_infra | base_is_public] = comp_infra
    comp_cost = np.where(is_transform, comp_rate * bld_area_old, 0.0)

    cons_rate = np.full(len(gdf), cons_public_rebuild, dtype=float)
    cons_rate[final_is_res] = cons_res_rebuild
    cons_rate[final_is_com] = cons_com_rebuild
    cons_rate[final_is_ind] = cons_ind_rebuild
    cons_rate[final_is_infra] = cons_infra_rebuild
    cons_rate[final_is_public] = cons_public_rebuild
    cons_cost = np.where(is_transform, cons_rate * bld_area_new, 0.0)

    # =====================================================
    # Costs: Renewal
    # =====================================================
    renov_rate = np.full(len(gdf), renov_other, dtype=float)
    renov_rate[base_is_res] = renov_res
    renov_rate[base_is_com] = renov_com
    renov_rate[base_is_ind] = renov_ind
    renov_rate[base_is_infra] = renov_infra
    renov_rate[base_is_public] = renov_public

    if renewal_cost_on == "new_floor_area":
        renewal_base_area = bld_area_new
    else:
        renewal_base_area = np.maximum(bld_area_changed_abs, 0.10 * bld_area_old)

    renov_cost = np.where(is_renewal, renov_rate * renewal_base_area, 0.0)

    # =====================================================
    # Public land-based costs
    # =====================================================
    road_unit = (
        road_mix[0] * road_cost_major
        + road_mix[1] * road_cost_minor
        + road_mix[2] * road_cost_block
    )

    green_cost = np.zeros(len(gdf), dtype=float)
    green_cost += np.where(is_transform, green_cost_per_m2_land * green_share_transform * land_area, 0.0)
    green_cost += np.where(is_renewal, green_cost_per_m2_land * green_share_renewal * land_area, 0.0)

    road_cost = np.zeros(len(gdf), dtype=float)
    road_cost += np.where(is_transform, road_share_transform * land_area * road_unit, 0.0)
    road_cost += np.where(is_renewal, road_share_renewal * land_area * road_unit, 0.0)

    total_cost = demol_cost + comp_cost + cons_cost + renov_cost + green_cost + road_cost

    # =====================================================
    # Benefits: Transform
    # =====================================================
    land_rev_rate = np.zeros(len(gdf), dtype=float)
    land_rev_rate[final_is_res] = land_rev_res
    land_rev_rate[final_is_com] = land_rev_com
    land_rev_rate[final_is_ind] = land_rev_ind

    land_revenue = np.where(is_transform, land_rev_rate * land_area, 0.0)

    # =====================================================
    # Benefits: Renewal
    # =====================================================
    renewal_value_rate = np.full(len(gdf), renewal_value_other, dtype=float)
    renewal_value_rate[base_is_res] = renewal_value_res
    renewal_value_rate[base_is_com] = renewal_value_com
    renewal_value_rate[base_is_ind] = renewal_value_ind
    renewal_value_rate[base_is_infra] = renewal_value_infra
    renewal_value_rate[base_is_public] = renewal_value_public

    renewal_benefit = np.where(is_renewal, renewal_value_rate * bld_area_delta, 0.0)

    # =====================================================
    # Optional tax allocation
    # =====================================================
    tax_alloc = np.zeros(len(gdf), dtype=float)
    tax_total_increment = 0.0

    if tax_allocate_mode == "proportional_to_industrial_area":
        tax_total_increment = float(tax_base_2024_yuan * ((1 + tax_growth_rate) ** tax_horizon_years - 1))
        ind_sel = is_updated & final_is_ind
        denom = float(np.sum(land_area[ind_sel])) if np.any(ind_sel) else 0.0
        if denom > 0:
            tax_alloc[ind_sel] = tax_total_increment * (land_area[ind_sel] / denom)

    total_benefit_gov = land_revenue + renewal_benefit + tax_alloc

    # =====================================================
    # Write back
    # =====================================================
    out = gdf.copy()

    out["land_area_m2"] = land_area.astype(np.float32)
    out["bld_area_2024_m2"] = bld_area_old.astype(np.float32)
    out["bld_area_2035_m2"] = bld_area_new.astype(np.float32)
    out["bld_area_delta_m2"] = bld_area_delta.astype(np.float32)
    out["bld_area_changed_abs_m2"] = bld_area_changed_abs.astype(np.float32)

    out["is_transform_2035"] = is_transform.astype(int)
    out["is_renewal_2035"] = is_renewal.astype(int)
    out["is_updated_any_2035"] = is_updated.astype(int)

    out["cost_demolition"] = demol_cost.astype(np.float64)
    out["cost_compensation"] = comp_cost.astype(np.float64)
    out["cost_construction"] = cons_cost.astype(np.float64)
    out["cost_renovation"] = renov_cost.astype(np.float64)
    out["cost_green"] = green_cost.astype(np.float64)
    out["cost_road"] = road_cost.astype(np.float64)
    out["cost_total"] = total_cost.astype(np.float64)

    out["benefit_land_revenue"] = land_revenue.astype(np.float64)
    out["benefit_renewal_value"] = renewal_benefit.astype(np.float64)
    out["benefit_tax_alloc"] = tax_alloc.astype(np.float64)
    out["benefit_total_gov"] = total_benefit_gov.astype(np.float64)

    out["net_benefit_gov"] = out["benefit_total_gov"] - out["cost_total"]
    out["roi_gov"] = np.nan
    mask_roi = is_updated & (out["cost_total"].values > 0)
    out.loc[mask_roi, "roi_gov"] = (
        out.loc[mask_roi, "benefit_total_gov"].values
        / out.loc[mask_roi, "cost_total"].values
    )

    def _sum(mask, col):
        return float(out.loc[mask, col].sum())

    rows = []
    masks = {
        "Updated Any": is_updated,
        "Transform": is_transform,
        "Renewal": is_renewal,
    }

    cost_cols = [
        "cost_demolition",
        "cost_compensation",
        "cost_construction",
        "cost_renovation",
        "cost_green",
        "cost_road",
        "cost_total",
    ]

    benefit_cols = [
        "benefit_land_revenue",
        "benefit_renewal_value",
        "benefit_tax_alloc",
        "benefit_total_gov",
        "net_benefit_gov",
    ]

    for group_name, mask in masks.items():
        rows.append({"Group": group_name, "Item": "N cells", "Value": int(mask.sum())})
        rows.append({"Group": group_name, "Item": "Land area m2", "Value": float(out.loc[mask, "land_area_m2"].sum())})
        rows.append({"Group": group_name, "Item": "Building area 2024 m2", "Value": float(out.loc[mask, "bld_area_2024_m2"].sum())})
        rows.append({"Group": group_name, "Item": "Building area 2035 m2", "Value": float(out.loc[mask, "bld_area_2035_m2"].sum())})

        for col in cost_cols:
            rows.append({"Group": group_name, "Item": col, "Value": _sum(mask, col)})

        for col in benefit_cols:
            rows.append({"Group": group_name, "Item": col, "Value": _sum(mask, col)})

        roi_vals = pd.to_numeric(out.loc[mask, "roi_gov"], errors="coerce").dropna()
        rows.append({
            "Group": group_name,
            "Item": "roi_gov_mean",
            "Value": float(roi_vals.mean()) if len(roi_vals) else np.nan
        })

    rows.append({"Group": "Meta", "Item": "N_total", "Value": int(len(out))})
    rows.append({"Group": "Meta", "Item": "N_selected", "Value": int(sel.sum())})
    rows.append({"Group": "Meta", "Item": "N_transform", "Value": int(is_transform.sum())})
    rows.append({"Group": "Meta", "Item": "N_renewal", "Value": int(is_renewal.sum())})
    rows.append({"Group": "Meta", "Item": "N_none", "Value": int((update_type == "none").sum())})
    rows.append({"Group": "Meta", "Item": "tax_allocate_mode", "Value": str(tax_allocate_mode)})
    rows.append({"Group": "Meta", "Item": "tax_total_increment_city_level", "Value": float(tax_total_increment)})

    summary_df = pd.DataFrame(rows)

    return out, summary_df

# ---- Run cost-benefit ----
gdf_vis_2035, cost_benefit_summary_df = evaluate_cost_benefit_2035_joint(
    gdf_vis_2035,
    tax_allocate_mode="none"
)

print("✅ [17.10] Joint-update cost-benefit computed and written to gdf_vis_2035.")
print(cost_benefit_summary_df.head(40))

# ---- Export immediately to the same 2035 folder if available ----
if "EXPORT_DIR_2035" in globals():
    os.makedirs(EXPORT_DIR_2035, exist_ok=True)

    out_sum = os.path.join(EXPORT_DIR_2035, "cost_benefit_summary_joint_update_2035.csv")
    cost_benefit_summary_df.to_csv(out_sum, index=False, encoding="utf-8-sig")
    print("Saved:", out_sum)

    out_cells = os.path.join(EXPORT_DIR_2035, "selected_cells_cost_benefit_joint_update_2035.csv")
    cols_keep = [
        "cell_id",
        "selected_2035",
        "pred_update_type_2035",
        "LU_2024_raw",
        "final_LU_2035",
        "FAR_2024",
        "final_FAR_2035",
        "BCR_2024",
        "final_BCR_2035",
        "cost_total",
        "benefit_total_gov",
        "net_benefit_gov",
        "roi_gov",
    ]
    keep_existing = [c for c in cols_keep if c in gdf_vis_2035.columns]
    gdf_vis_2035.loc[gdf_vis_2035["selected_2035"].astype(bool), keep_existing].to_csv(
        out_cells,
        index=False,
        encoding="utf-8-sig"
    )
    print("Saved:", out_cells)

# %% [markdown]
# # 18、输出 gdf_2035 并导出 GPKG/CSV

# %%
# 原始代码单元格索引：116
# ============================================================
# 18) 2035 Scenario Visualization
# Scope-limited future scenario:
# - Scope = 2024 baseline LU is six-lineage built-up class
# - Out-of-scope cells shown separately
# - No accuracy evaluation because 2035 is future scenario
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import cm
from matplotlib.colors import Normalize

assert "gdf_vis_2035" in globals(), "Missing gdf_vis_2035. Run Section 17.9 first."

EXPORT_DIR = EXPORT_DIR_2035
os.makedirs(EXPORT_DIR, exist_ok=True)

def place_legend_below(fig, ax, legend_items, ncol=3, y=-0.002, fontsize=11, bottom=0.03):
    fig.subplots_adjust(bottom=bottom)
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        handlelength=0.95,
        columnspacing=0.9,
        handletextpad=0.28,
        borderaxespad=0.0
    )

def save_map(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN = {
    "居住类":       rgb_to_hex(255, 255, 45),
    "商业类":       rgb_to_hex(255,   0,  0),
    "公服设施类":   rgb_to_hex(255, 159, 127),
    "公共空间类":   rgb_to_hex(  0, 255,  0),
    "基础设施类":   rgb_to_hex(  0,  99, 128),
    "工业类":       rgb_to_hex(187, 150, 116),
    "农林用地":     rgb_to_hex(245, 248, 220),
    "村镇":         rgb_to_hex(255, 211, 128),
    "水域":         rgb_to_hex( 51, 142, 192),
    "预留用地":     rgb_to_hex(255, 255, 255),
    "特殊用地":     rgb_to_hex(133, 145,  86),
    "道路用地":     rgb_to_hex(183, 183, 183),
    "缺失":         rgb_to_hex(230, 230, 230),
}

CN2EN = {
    "居住类": "Residential",
    "商业类": "Commercial",
    "公服设施类": "Public Services",
    "公共空间类": "Public Space",
    "基础设施类": "Infrastructure",
    "工业类": "Industrial",
    "农林用地": "Agriculture / Forest",
    "村镇": "Village / Township",
    "水域": "Water",
    "预留用地": "Reserved",
    "特殊用地": "Special",
    "道路用地": "Road",
    "缺失": "Missing",
}

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
RED = "#d62728"
ORANGE = "#ff7f0e"

gdf_map_2035 = gdf_vis_2035.copy()

if "scope_2024_2035" not in gdf_map_2035.columns:
    gdf_map_2035["scope_2024_2035"] = gdf_map_2035["LU_2024_raw"].astype(str).isin(list(SIX_SET_2035)).astype(int)

scope_mask = gdf_map_2035["scope_2024_2035"].astype(int).astype(bool).values
mask_sel = gdf_map_2035["selected_2035"].astype(bool).values
mask_transform = (gdf_map_2035["pred_update_type_2035"].astype(str).values == "transform")
mask_renewal = (gdf_map_2035["pred_update_type_2035"].astype(str).values == "renewal")
mask_updated_any = mask_transform | mask_renewal

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]

# ---------- Map A: Predicted Transform-only LU ----------
plotA = gdf_map_2035.copy()
plotA["plot_color"] = OUT_SCOPE_GREY
plotA.loc[scope_mask, "plot_color"] = GREY
plotA.loc[mask_transform, "plot_color"] = plotA.loc[mask_transform, "final_LU_2035"].map(lambda k: COLORS_CN.get(k, FALLBACK))

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA.plot(color=plotA["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2035) — Predicted Transform Cells Only\nScope: 2024 six-lineage baseline", fontsize=14)
ax.set_axis_off()

present = plotA.loc[mask_transform, "final_LU_2035"].dropna().unique().tolist()
present = [k for k in six_order if k in present]
legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [Patch(facecolor=COLORS_CN.get(k, FALLBACK), edgecolor="none", label=CN2EN.get(k, k)) for k in present]
place_legend_below(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR, "map_2035_scope_pred_transform_only_LU.png")
save_map(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB = gdf_map_2035.copy()
plotB["plot_color"] = plotB["final_LU_2035"].map(lambda k: COLORS_CN.get(k, FALLBACK))
plotB.loc[~scope_mask, "plot_color"] = OUT_SCOPE_GREY

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB.plot(color=plotB["plot_color"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2035) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=2024 Baseline", fontsize=14)
ax.set_axis_off()

present_all = set(plotB.loc[scope_mask, "final_LU_2035"].dropna().unique().tolist())
legend_items = [
    Patch(facecolor=COLORS_CN.get(k, FALLBACK), edgecolor="none", label=CN2EN.get(k, k))
    for k in six_order + non_order if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR, "map_2035_scope_full_extent_LU.png")
save_map(fig, outB)

# ---------- Map C: Update type ----------
plotC = gdf_map_2035.copy()
UPDATE_TYPE_COLORS = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotC["plot_color"] = plotC["pred_update_type_2035"].map(lambda k: UPDATE_TYPE_COLORS.get(k, OUT_SCOPE_GREY))

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotC.plot(color=plotC["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type Scenario (2035)\nScope: 2024 six-lineage baseline", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outC = os.path.join(EXPORT_DIR, "map_2035_scope_update_type_transform_renewal.png")
save_map(fig, outC)

# ---------- Map D: Updated-any FAR ----------
plotD = gdf_map_2035.copy()
plotD["far_show"] = np.nan
plotD.loc[mask_updated_any, "far_show"] = plotD.loc[mask_updated_any, "final_FAR_2035"].astype(float)

vals_far = plotD["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD.loc[scope_mask].plot(color=GREY, linewidth=0, ax=ax)
    plotD.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2035) — Predicted Updated Cells Only\nTransform + Renewal", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outD = os.path.join(EXPORT_DIR, "map_2035_scope_updated_any_FAR.png")
    save_map(fig, outD)
else:
    print("[Skip] No updated-any FAR values to plot.")

# ---------- Map E: Updated-any BCR ----------
plotE = gdf_map_2035.copy()
plotE["bcr_show"] = np.nan
plotE.loc[mask_updated_any, "bcr_show"] = plotE.loc[mask_updated_any, "final_BCR_2035"].astype(float)

vals_bcr = plotE["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotE.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotE.loc[scope_mask].plot(color=GREY, linewidth=0, ax=ax)
    plotE.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2035) — Predicted Updated Cells Only\nTransform + Renewal", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outE = os.path.join(EXPORT_DIR, "map_2035_scope_updated_any_BCR.png")
    save_map(fig, outE)
else:
    print("[Skip] No updated-any BCR values to plot.")

# ---------- Export ----------
out_gpkg = os.path.join(EXPORT_DIR, "suzhou_2035_scope_revised_two_line_scenario.gpkg")
gdf_map_2035.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR, "suzhou_2035_scope_revised_two_line_scenario_attributes.csv")
gdf_map_2035.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

print("\n===== 2035 Scope-limited Scenario Stats =====")
print("Scope cells:", int(scope_mask.sum()))
print("Out-of-scope cells:", int((~scope_mask).sum()))
print("Selected cells:", int(mask_sel.sum()))
print("Transform cells:", int(mask_transform.sum()))
print("Renewal cells:", int(mask_renewal.sum()))
print("Updated-any cells:", int(mask_updated_any.sum()))

print("\nUpdate type counts:")
print(gdf_map_2035["pred_update_type_2035"].value_counts())

print("\nFinal LU top, scope only:")
print(gdf_map_2035.loc[scope_mask, "final_LU_2035"].value_counts().head(20))

print("\nAll outputs saved to:", EXPORT_DIR)
