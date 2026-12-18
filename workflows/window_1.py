"""Local research workflow. Launch through run.py."""
import os
import torch

if "DATA_DIR" not in globals():
    raise SystemExit("Use run.py from the repository root.")


LANDUSE_DIR = DATA_DIR
GHSL_DIR    = DATA_DIR
ROAD_DIR    = DATA_DIR

# 用地：一推一只需要 85（输入）+ 95（label & AOI）
LANDUSE_FULL = {
    1985: os.path.join(LANDUSE_DIR, "newlanduse1985.gpkg"),
    1995: os.path.join(LANDUSE_DIR, "newlanduse1995.gpkg"),
}

# 空间句法（只需要 85）
SYNTAX_GPKG = {
    1985: os.path.join(DATA_DIR, "spacesyntax1985.gpkg"),
}

# GHSL 栅格（需要 85/95）
SURFACE_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1995_UTM51N.tif"),
}
VOLUME_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1995_UTM51N.tif"),
}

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
for y, p in SYNTAX_GPKG.items():
    if not exists(p): missing.append(p)

if missing:
    print("以下文件未找到，请检查：")
    for p in missing:
        print(" -", p)
else:
    print("1-to-1 required files all found.")

# %% [markdown]
# # 2、读取 landuse + 六大谱系映射 + 通用修复函数

# %%
# 原始代码单元格索引：5
# ============================================================
# 2) Install deps + imports
# ============================================================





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
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree

print("所有依赖加载完成")

# %% [markdown]
# # 3、读取 FULL 用地 + 映射到六大谱系（others -> 缺失）

# %%
# 原始代码单元格索引：7
# ============================================================
# 3) Load FULL landuse + map to six-lineage (others -> 缺失)
# ============================================================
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

def map_to_new_classes(v: str) -> str:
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
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类"]:
        return "商业类"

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
for year in [1985, 1995]:
    gdf_full = load_landuse(LANDUSE_FULL[year], target_crs)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_unified[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"{year} FULL loaded: {len(gdf_full)} | 六类+缺失分布：")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# # 4、按 GHSL 栅格建立对齐网格（100m/取决于 tif 分辨率）

# %%
# 原始代码单元格索引：9
# ============================================================
# 4) Build aligned grid based on GHSL tif (use 1985 as ref)
# ============================================================
import rasterio

reference_tif = SURFACE_TIFS[1985]
with rasterio.open(reference_tif) as src:
    transform = src.transform
    width, height = src.width, src.height
    bounds = src.bounds
    res = float(transform.a)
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
# # 5、按 AOI 裁剪网格 + 采样 GHSL（85/95）

# %%
# 原始代码单元格索引：11
# ============================================================
# 5) Clip grid to AOI + sample GHSL features (85/95)
# ============================================================
import rasterio
from shapely.ops import unary_union

# AOI 用 1995 FULL 用地并集（1-to-1 目标年为1995）
aoi_1995_full = gdfs_full_unified[1995].copy()
if str(aoi_1995_full.crs) != str(aligned_grid_gdf.crs):
    aoi_1995_full = aoi_1995_full.to_crs(aligned_grid_gdf.crs)

AOI = unary_union(aoi_1995_full.geometry)
aoi_gdf = gpd.GeoDataFrame(geometry=[AOI], crs=aligned_grid_gdf.crs)

cent = aligned_grid_gdf.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped = aligned_grid_gdf[cent["centroid"].within(aoi_gdf.iloc[0].geometry)].copy()

grid_clipped = grid_clipped.reset_index(drop=True)
grid_clipped["cell_id"] = np.arange(len(grid_clipped))
grid_clipped = grid_clipped[["cell_id","geometry"]]
print("grid_clipped:", len(grid_clipped))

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
for year in [1985, 1995]:
    print("GHSL:", year)
    s_vals = sample_raster_values(SURFACE_TIFS[year], xs, ys)
    v_vals = sample_raster_values(VOLUME_TIFS[year], xs, ys)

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
# # 6、每格主导用地（最大相交面积）+ dom_ratio（85/95）

# %%
# 原始代码单元格索引：13
# ============================================================
# 6) Dominant LU class in each cell by max intersection area
# + dominance ratio (max_area / total_intersection_area)
# ============================================================

def majority_landuse_area_max_allow_empty(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry","NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id","geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"]*len(grid_gdf),
            f"has_LU_{year}": [0]*len(grid_gdf),
            f"dom_ratio_{year}": [0.0]*len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    tot = ov.groupby("cell_id")["__area__"].sum().rename("A_tot")
    idx = ov.groupby("cell_id")["__area__"].idxmax()

    best = ov.loc[idx, ["cell_id","NEW_LU","__area__"]].rename(
        columns={"NEW_LU": f"LU_{year}", "__area__":"A_max"}
    )
    best[f"has_LU_{year}"] = 1
    best = best.merge(tot, on="cell_id", how="left")
    best[f"dom_ratio_{year}"] = (best["A_max"] / best["A_tot"]).fillna(0.0)

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(
        best[["cell_id", f"LU_{year}", f"has_LU_{year}", f"dom_ratio_{year}"]],
        on="cell_id", how="left"
    )
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    out[f"dom_ratio_{year}"] = out[f"dom_ratio_{year}"].fillna(0.0).astype(float)
    return out

lu_tables = []
for yr in [1985, 1995]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped, gdfs_full_unified[yr], yr)
    lu_tables.append(tbl)

lu_all = lu_tables[0]
for t in lu_tables[1:]:
    lu_all = lu_all.merge(t, on="cell_id", how="inner")

print("lu_all:", lu_all.shape)
print(lu_all[[f"LU_{y}" for y in [1985,1995]]].head())
print("dom_ratio head:", lu_all[[f"dom_ratio_{y}" for y in [1985,1995]]].head())

# %% [markdown]
# # 7、合并 GHSL + LU 到 df_all + 定义 trainable / updated（1985→1995）

# %%
# 原始代码单元格索引：15
# ============================================================
# 7) Merge GHSL + LU to df_all
# Revised scope-limited two-line labels for 1985 -> 1995:
# - scope: LU_1985 and LU_1995 both in six lineage classes
# - transform: LU changed
# - renewal: LU unchanged, but FAR or BCR changed >= 20%
# - none: LU unchanged and FAR/BCR both stable
# - out_of_scope: excluded from core update metrics, retained as graph nodes
# ============================================================

import numpy as np
import pandas as pd

df_all = features_ghsl.merge(lu_all, on="cell_id", how="inner").copy()
N = len(df_all)
print("df_all(all nodes):", df_all.shape)

SIX_CLASSES_CN = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
SIX_SET = set(SIX_CLASSES_CN)
UPDATE_TAU_1995 = 0.20

in_six85 = df_all["LU_1985"].isin(SIX_CLASSES_CN).values
in_six95 = df_all["LU_1995"].isin(SIX_CLASSES_CN).values

scope_1985_1995 = in_six85 & in_six95
valid_1985_1995 = scope_1985_1995.copy()

# 目标年 1995 属于六大类即可作为 GNN 分类监督样本
labeled_mask_np = in_six95.copy()

# 更新潜力 / 更新类型训练池：只在 scope 内评价
pool_trainable = scope_1985_1995.copy()

def safe_ratio_change_1995(new_v, old_v, eps=1e-6):
    old_v = np.asarray(old_v, dtype=np.float32)
    new_v = np.asarray(new_v, dtype=np.float32)
    return np.abs(new_v - old_v) / np.maximum(np.abs(old_v), eps)

far_ratio_1985_1995 = safe_ratio_change_1995(
    df_all["FAR_1995"].values,
    df_all["FAR_1985"].values
)

bcr_ratio_1985_1995 = safe_ratio_change_1995(
    df_all["BCR_1995"].values,
    df_all["BCR_1985"].values
)

lu_changed_1985_1995 = (
    scope_1985_1995
    & (df_all["LU_1985"].astype(str).values != df_all["LU_1995"].astype(str).values)
)

intensity_changed_1985_1995 = (
    scope_1985_1995
    & (~lu_changed_1985_1995)
    & (
        (far_ratio_1985_1995 >= UPDATE_TAU_1995)
        | (bcr_ratio_1985_1995 >= UPDATE_TAU_1995)
    )
)

update_type_1985_1995 = np.full(N, "out_of_scope", dtype=object)
update_type_1985_1995[scope_1985_1995] = "none"
update_type_1985_1995[lu_changed_1985_1995] = "transform"
update_type_1985_1995[intensity_changed_1985_1995] = "renewal"

updated_flag = np.zeros(N, dtype=int)
updated_flag[np.isin(update_type_1985_1995, ["transform", "renewal"])] = 1

df_all["valid_1985_1995"] = valid_1985_1995.astype(int)
df_all["scope_1985_1995"] = scope_1985_1995.astype(int)
df_all["is_scope_1985_1995"] = scope_1985_1995.astype(bool)
df_all["far_ratio_1985_1995"] = far_ratio_1985_1995.astype(np.float32)
df_all["bcr_ratio_1985_1995"] = bcr_ratio_1985_1995.astype(np.float32)
df_all["lu_changed_1985_1995"] = lu_changed_1985_1995.astype(int)
df_all["intensity_changed_1985_1995"] = intensity_changed_1985_1995.astype(int)
df_all["update_type_1985_1995"] = update_type_1985_1995
df_all["updated_1985_1995"] = updated_flag.astype(int)
df_all["trainable_1985_1995"] = pool_trainable.astype(int)

print(f"[Pool] N(all)={N}")
print("  labeled_mask_np (1995 six):", int(labeled_mask_np.sum()))
print("  scope_1985_1995:", int(scope_1985_1995.sum()))
print("  updated count within scope:", int(updated_flag[scope_1985_1995].sum()))
print("\nupdate_type counts:")
print(pd.Series(update_type_1985_1995).value_counts())

# %% [markdown]
# # 8、构建 X（只用 1985 特征）+ y（1995：六类，缺失=-1）+ 回归头标签（BCR/Hmean）

# %%
# 原始代码单元格索引：17
# ============================================================
# 8) Build X(all nodes) and y (missing=-1)
#   - 1-to-1: X uses 1985 only; y is 1995
# ============================================================
def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# 历史 LU one-hot（含缺失）: 1985
X_parts.append(onehot(df_all["LU_1985"], "LU1985"))

# 历史数值：BCR/FAR/Hmean in 1985
num_cols = [f"BCR_1985", f"FAR_1985", f"Hmean_1985"]
X_parts.append(df_all[num_cols].astype(np.float32))

X = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y: 1995 六类（缺失=-1）
cats_1995 = df_all["LU_1995"].astype("category")
valid_classes = [c for c in cats_1995.cat.categories if c != "缺失"]
cls_to_id = {k:i for i,k in enumerate(valid_classes)}
id_to_cls = {v:k for k,v in cls_to_id.items()}

y_land = df_all["LU_1995"].map(lambda x: cls_to_id.get(x, -1)).astype(int).values

y_density = df_all["BCR_1995"].astype(np.float32).values
y_height  = df_all["Hmean_1995"].astype(np.float32).values

assert X.shape[0] == len(df_all) == len(y_land) == len(y_density) == len(y_height)

print("X:", X.shape, "| classes:", len(cls_to_id), "| labeled y:", int((y_land>=0).sum()))

# %% [markdown]
# # 9、邻域用地构成（只做 1985）

# %%
# 原始代码单元格索引：19
# ============================================================
# 9) Neighborhood LU composition (all nodes; Missing excluded)
# Output: X adds nbr1985_cnt_*, nbr1985_prp_*
# ============================================================

import numpy as np
import pandas as pd

REF_YEAR = 1985

minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)

cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

cats = df_all[f"LU_{REF_YEAR}"].astype("category")
cats_list = [c for c in cats.cat.categories if c != "缺失"]
cls2id = {k:i for i,k in enumerate(cats_list)}
K = len(cls2id)

lab = df_all[f"LU_{REF_YEAR}"].map(lambda x: cls2id.get(x, -1)).astype(int).values

hist_counts = np.zeros((len(df_all), K), dtype=np.float32)

for i, cid in enumerate(cid_order):
    r, c = cid_to_rc[cid]
    for dr, dc in DIRS:
        nbr = pos_map.get((r + dr, c + dc))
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

hist_cols_cnt = [f"nbr{REF_YEAR}_cnt_{name}" for name in cats_list]
hist_cols_prp = [f"nbr{REF_YEAR}_prp_{name}" for name in cats_list]

X_nbr = pd.DataFrame(
    np.hstack([hist_counts, hist_props]),
    columns=hist_cols_cnt + hist_cols_prp
).astype(np.float32)

X = pd.concat([X, X_nbr], axis=1).fillna(0.0).astype(np.float32)
print("加入邻域构成后 X:", X.shape)

# %% [markdown]
# ## 9.1 空间句法映射（只做 1985）

# %%
# 原始代码单元格索引：21
# ============================================================
# 9.1) Space syntax mapping (gpkg -> grid, all nodes)
# Output: X adds syntax cols *_1985
# ============================================================

import os
import geopandas as gpd
import numpy as np
import pandas as pd

REF_YEAR = 1985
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

print("map syntax:", REF_YEAR)
xs = syntax_from_gpkg_for_year(REF_YEAR)

X = pd.concat([X, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1).fillna(0.0).astype(np.float32)
print("加入句法后 X:", X.shape)

# %% [markdown]
# ## 9.2 距离特征（只做 1985）+ dist_center

# %%
# 原始代码单元格索引：23
# ============================================================
# 9.2) Distance features (all nodes): dist_trans/dist_public + dist_center
# Output: X adds distance cols for 1985 + dist_center
# ============================================================

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEAR = 1985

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

full = gdfs_full_unified[REF_YEAR]
trans = full[full["NEW_LU"]=="基础设施类"].copy()
pub   = full[full["NEW_LU"]=="公服设施类"].copy()

trans_points = to_points(trans.to_crs(grid_clipped.crs))
pub_points   = to_points(pub.to_crs(grid_clipped.crs))

dist_trans = nearest_dist_matrix(cent_arr, trans_points)
dist_pub   = nearest_dist_matrix(cent_arr, pub_points)

X = pd.concat([X, pd.DataFrame({
    f"dist_trans_{REF_YEAR}": dist_trans,
    f"dist_public_{REF_YEAR}": dist_pub
}).astype(np.float32)], axis=1)

# 市中心固定点（同二推一）
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)
X = pd.concat([X, pd.DataFrame({"dist_center": dist_center})], axis=1)

X = X.fillna(0.0).astype(np.float32)
print("加入距离后 X:", X.shape)

# %% [markdown]
# # 10.1) X whitelist cleaning (all nodes) -- 1-to-1 version

# %% [markdown]
# ## 10.1 X 白名单清理（1-to-1 版本）

# %%
# 原始代码单元格索引：26
# ============================================================
# 10.1) X whitelist cleaning (all nodes) -- 1-to-1 version
# ============================================================

import pandas as pd
import numpy as np

KEEP_X_COLS = [
    # syntax 1985
    'Int_1985','Int1000_1985','Int2000_1985','Int500_1985',
    'NACH_1985','NACH500_1985','NACH1000_1985','NACH2000_1985',
    'NAIN_1985','NAIN500_1985','NAIN1000_1985','NAIN2000_1985',

    # distances
    'dist_trans_1985','dist_public_1985','dist_center',

    # LU one-hot（含缺失）
    'LU1985_公共空间类','LU1985_公服设施类','LU1985_商业类','LU1985_基础设施类','LU1985_居住类','LU1985_工业类','LU1985_缺失',

    # FAR/BCR/Hmean as numeric inputs (1985)
    'BCR_1985','FAR_1985','Hmean_1985',

    # nbr cnt only (1985) ——如果你想保留 prp，也可加进来
    'nbr1985_cnt_公共空间类','nbr1985_cnt_公服设施类','nbr1985_cnt_商业类',
    'nbr1985_cnt_基础设施类','nbr1985_cnt_居住类','nbr1985_cnt_工业类',
]

X = X.copy()
X.columns = X.columns.map(str)
X = X.loc[:, ~pd.Index(X.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS if c in X.columns]
missing = [c for c in KEEP_X_COLS if c not in X.columns]

print(f"[X-Clean] before={X.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("缺失白名单列（常见原因：spacesyntax 字段名不一致，或 one-hot 类别名不同）：")
    for c in missing[:120]:
        print(" -", c)

X = X.loc[:, present].fillna(0.0).astype(np.float32)
assert X.shape[0] == len(df_all)
print("[X-Clean] final X:", X.shape)

# %% [markdown]
# ## 10.2 GNN 多任务训练（all nodes 图；监督在 train_mask 上）

# %%
# 原始代码单元格索引：28
# ============================================================
# 10.2) GNN multi-task (all nodes graph; supervise on TRAINABLE pool only)
#   - 1-to-1: 1985 -> 1995
# Output: data, train_mask/test_mask, trained model
# ============================================================

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler

USE_EDGE_WEIGHTS = True
ALPHA = 1.5
BETA_BCR = 0.3
BETA_H = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 10.2.1 Build adjacency graph (all nodes) ----------
minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)

cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})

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

cid_order = df_all["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all)
assert X.shape[0] == N

# ---------- 10.2.2 Assemble data ----------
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

# ---------- 10.2.3 train/test split on TRAINABLE only (robust) ----------
rng = np.random.default_rng(42)

pool = (df_all["trainable_1985_1995"].values == 1)
idx_all = np.where(pool)[0]
upd_sub = updated_flag[idx_all]

idx_tr, idx_te = [], []
for g in [0, 1]:
    grp = idx_all[upd_sub == g]
    grp_perm = rng.permutation(grp)
    n_te = int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask = torch.zeros(N, dtype=torch.bool)
test_mask  = torch.zeros(N, dtype=torch.bool)
train_mask[idx_tr] = True
test_mask[idx_te]  = True

data.train_mask = train_mask
data.test_mask  = test_mask

print(f"[Split-Trainable] N(all)={N} | pool={len(idx_all)} | Train={train_mask.sum().item()} | Test={test_mask.sum().item()}")
print("  updated ratio in pool:", float(updated_flag[idx_all].mean()) if len(idx_all) else None)

# ---------- 10.2.4 feature scaling: one-hot not scaled ----------
binary_cols = [c for c in X.columns if c.startswith(("LU1985_",))]
cont_cols = [c for c in X.columns if c not in set(binary_cols)]

scaler = StandardScaler()
scaler.fit(X.loc[idx_tr, cont_cols])

X_scaled = X.copy()
X_scaled.loc[:, cont_cols] = scaler.transform(X[cont_cols])
X = X_scaled.astype(np.float32)

data.x = torch.tensor(X.values, dtype=torch.float32)

print(f"[Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---------- 10.2.5 class weights on train ----------
y_train_np = y_land[idx_tr]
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

# ---------- 10.2.6 model ----------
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

model = MultiTaskGCN(data.x.shape[1], hid=128, num_classes=len(cls_to_id)).to(device)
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

data = data.to(device)
cls_weights = cls_weights.to(device)

@torch.no_grad()
def eval_groups():
    model.eval()
    logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    test_ids = torch.where(data.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data.y_cls[test_ids]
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

best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    fl = focal_loss(logits[data.train_mask], data.y_cls[data.train_mask], class_weight=cls_weights)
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
# ## 10.3 更新潜力 XGBoost（0/1）— TRAINABLE pool only（1985→1995）

# %%
# 原始代码单元格索引：30
# ============================================================
# 10.3) Update potential XGBoost for 1985 -> 1995
# Target: updated_1985_1995 = transform + renewal
# Scope-limited revised two-line logic
# ============================================================

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import os

need = ["df_all", "X", "idx_tr", "idx_te", "DATA_DIR"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[10.3] Missing vars: {missing}")

X_np = X.values.astype(np.float32)
y_upd_all = df_all["updated_1985_1995"].values.astype(int)

mask_upd_trainable = df_all["scope_1985_1995"].values.astype(int) == 1

idx_tr2 = np.array([i for i in idx_tr if mask_upd_trainable[i]], dtype=int)
idx_te2 = np.array([i for i in idx_te if mask_upd_trainable[i]], dtype=int)

X_train = X_np[idx_tr2]
X_test = X_np[idx_te2]
y_train = y_upd_all[idx_tr2]
y_test = y_upd_all[idx_te2]

print("[10.3][UpdatePotential] X_train:", X_train.shape, "| X_test:", X_test.shape)
print("[10.3][UpdatePotential] y_train pos-ratio:", float(y_train.mean()) if len(y_train) else None)

pos_ratio = float(y_train.mean()) if len(y_train) and y_train.mean() > 0 else 0.1
w_pos = 0.5 / max(pos_ratio, 1e-6)
w_neg = 0.5 / max(1 - pos_ratio, 1e-6)
sample_weight = np.where(y_train == 1, w_pos, w_neg).astype(np.float32)

xgb_potential = XGBClassifier(
    n_estimators=800,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

xgb_potential.fit(
    X_train,
    y_train,
    sample_weight=sample_weight,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_prob_test = xgb_potential.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred_test)
auc = roc_auc_score(y_test, y_prob_test) if len(np.unique(y_test)) > 1 else float("nan")

print("\n[10.3][更新潜力模型 1985->1995 | revised two-line] 测试集：")
print(f"Accuracy={acc:.3f} | AUC={auc:.3f}")
print(classification_report(y_test, y_pred_test, digits=3, zero_division=0))

CACHE_DIR = os.path.join(DATA_DIR, "Cache_1995")
os.makedirs(CACHE_DIR, exist_ok=True)

potential_model_path = os.path.join(
    CACHE_DIR,
    "xgb_potential_1995_revised_two_line_scope.json"
)
xgb_potential.save_model(potential_model_path)
print("Saved:", potential_model_path)

# %% [markdown]
# # 11、提取 GNN embedding + XGBoost 多分类头（用 Z=[h||X]）

# %% [markdown]
# ## 11.1 GNN embedding h + XGBoost multiclass head（train/test mask）

# %%
# 原始代码单元格索引：33
# ============================================================
# 11.1) GNN embedding h + XGBoost multiclass head (train/test mask)
#   - 1-to-1: predict 1995
# ============================================================



import numpy as np
import xgboost as xgb
import torch

model.eval()
with torch.no_grad():
    logits, bcr, hh, h = model(data.x, data.edge_index, data.edge_weight)

emb = h.detach().cpu().numpy().astype(np.float32)  # (N_all, hid)

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np  = data.test_mask.cpu().numpy()

y_cls_np = data.y_cls.cpu().numpy()  # train/test mask 内不应包含 -1
X_tr, y_tr = emb[train_mask_np], y_cls_np[train_mask_np]
X_te, y_te = emb[test_mask_np],  y_cls_np[test_mask_np]

upd_np = data.updated.cpu().numpy()
w_tr = np.ones_like(y_tr, dtype=np.float32)
w_tr[upd_np[train_mask_np] == 1] = 2.0

num_classes = len(cls_to_id)
params = {
    "objective": "multi:softprob",
    "num_class": num_classes,
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist"
}

dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
dte = xgb.DMatrix(X_te, label=y_te)

clf = xgb.train(params, dtr, num_boost_round=300, evals=[(dtr,"train")], verbose_eval=False)

probs = clf.predict(dte)
preds = probs.argmax(axis=1)

acc_all = float((preds == y_te).mean())

upd_te = upd_np[test_mask_np]
mask_upd = (upd_te == 1)
mask_nup = (upd_te == 0)

acc_upd = float((preds[mask_upd] == y_te[mask_upd]).mean()) if mask_upd.any() else float("nan")
acc_nup = float((preds[mask_nup] == y_te[mask_nup]).mean()) if mask_nup.any() else float("nan")
hm = 2*acc_upd*acc_nup/(acc_upd+acc_nup+1e-9)

print("XGB 头（用 GNN 表征 h）测试表现：")
print(f"Overall={acc_all:.3f} | Updated={acc_upd:.3f} | Non-updated={acc_nup:.3f} | HM={hm:.3f}")

# %% [markdown]
# ## 11.2 Build Z=[h||X] 并训练 XGB（SHAP-ready）

# %%
# 原始代码单元格索引：35
# ============================================================
# 11.2 / 11.3) Build Z=[h||X] + Transform-only XGBClassifier
# Classification stage trains ONLY on true transform cells
# Important:
# - clf2_skl outputs local classes.
# - local_to_global_1995 maps local -> global six-class id.
# ============================================================

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import classification_report

need_vars = ["model", "data", "X", "df_all", "cls_to_id"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[11.2/11.3] Missing required variables: {missing}")

# ---------- 1) node embedding h ----------
model.eval()
with torch.no_grad():
    out = model(data.x, data.edge_index, data.edge_weight)

if isinstance(out, tuple) and len(out) == 4:
    _, _, _, h = out
elif isinstance(out, tuple) and len(out) == 3:
    _, _, h = out
else:
    raise RuntimeError(f"[11.2/11.3] Unexpected model output format: {type(out)}")

emb = h.detach().cpu().numpy().astype(np.float32)

# ---------- 2) X dedup aligned with graph rows ----------
X_dedup = X.copy()
X_dedup.columns = X_dedup.columns.map(str)
X_dedup = X_dedup.loc[:, ~pd.Index(X_dedup.columns).duplicated(keep="last")].copy()

Z_X = X_dedup.values.astype(np.float32)
Z = np.hstack([emb, Z_X]).astype(np.float32)
Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
Z_full_1995 = Z.copy()

emb_names = [f"emb_{i}" for i in range(emb.shape[1])]
x_names = list(X_dedup.columns)
feat_names = emb_names + x_names
feat_names_1995 = feat_names.copy()

if len(set(feat_names)) != len(feat_names):
    seen = set()
    fixed = []
    for n in feat_names:
        if n not in seen:
            fixed.append(n)
            seen.add(n)
        else:
            k = 1
            nn = f"{n}__{k}"
            while nn in seen:
                k += 1
                nn = f"{n}__{k}"
            fixed.append(nn)
            seen.add(nn)
    feat_names = fixed
    feat_names_1995 = fixed.copy()

# ---------- 3) train/test masks ----------
train_mask_np = data.train_mask.cpu().numpy()
test_mask_np = data.test_mask.cpu().numpy()
y_all_global = data.y_cls.cpu().numpy().astype(int)

Z_tr = Z[train_mask_np]
Z_te = Z[test_mask_np]
y_tr = y_all_global[train_mask_np]
y_te = y_all_global[test_mask_np]

update_type_all = df_all["update_type_1985_1995"].astype(str).values
transform_mask_all = update_type_all == "transform"

idx_transform_tr = np.where(train_mask_np & transform_mask_all)[0]
idx_transform_te = np.where(test_mask_np & transform_mask_all)[0]

print("[11.2/11.3][Transform-only] train transform:", len(idx_transform_tr), "| test transform:", len(idx_transform_te))

if len(idx_transform_tr) == 0:
    raise RuntimeError("[11.2/11.3] No transform samples in train set. Cannot train transform-only classifier.")

Z_transform_tr = Z[idx_transform_tr].astype(np.float32, copy=False)
y_transform_tr_global = y_all_global[idx_transform_tr].astype(int, copy=False)

Z_transform_te = Z[idx_transform_te].astype(np.float32, copy=False)
y_transform_te_global = y_all_global[idx_transform_te].astype(int, copy=False)

id_to_cls = {v: k for k, v in cls_to_id.items()}

# ---------- 4) local class mapping ----------
train_global_classes = sorted(np.unique(y_transform_tr_global).astype(int).tolist())

local_to_global_1995 = {i: int(g) for i, g in enumerate(train_global_classes)}
global_to_local_1995 = {int(g): i for i, g in local_to_global_1995.items()}
num_local_classes_1995 = len(local_to_global_1995)

y_transform_tr_local = np.array(
    [global_to_local_1995[int(g)] for g in y_transform_tr_global],
    dtype=int
)

y_transform_te_local = np.array(
    [global_to_local_1995.get(int(g), -1) for g in y_transform_te_global],
    dtype=int
)

print("[11.2/11.3][Transform-only] local classes:")
for local_i, global_i in local_to_global_1995.items():
    print(f"  local {local_i} -> global {global_i} -> {id_to_cls.get(global_i, global_i)}")

print("[11.2/11.3][Transform-only] train global class counts:")
print(pd.Series([id_to_cls.get(int(g), int(g)) for g in y_transform_tr_global]).value_counts())

if len(y_transform_te_global) > 0:
    print("[11.2/11.3][Transform-only] test global class counts:")
    print(pd.Series([id_to_cls.get(int(g), int(g)) for g in y_transform_te_global]).value_counts())

# ---------- 5) class weights ----------
counts = np.bincount(y_transform_tr_local, minlength=num_local_classes_1995)
w_cls = 1.0 / (np.sqrt(counts) + 1e-6)
w_cls = w_cls / np.mean(w_cls[w_cls > 0])
w_transform_tr = w_cls[y_transform_tr_local].astype(np.float32)

dtr_transform = xgb.DMatrix(
    Z_transform_tr,
    label=y_transform_tr_local,
    weight=w_transform_tr,
    feature_names=feat_names
)

valid_te_local_mask = y_transform_te_local >= 0
dte_transform = None
if valid_te_local_mask.sum() > 0:
    dte_transform = xgb.DMatrix(
        Z_transform_te[valid_te_local_mask],
        label=y_transform_te_local[valid_te_local_mask],
        feature_names=feat_names
    )

params_transform = {
    "objective": "multi:softprob",
    "num_class": num_local_classes_1995,
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "seed": 42,
}

evals_transform = [(dtr_transform, "train_transform")]
if dte_transform is not None:
    evals_transform.append((dte_transform, "test_transform"))

clf2_booster = xgb.train(
    params_transform,
    dtr_transform,
    num_boost_round=1200,
    evals=evals_transform,
    verbose_eval=False
)

class TransformBoosterWrapper1995:
    def __init__(self, booster, feature_names):
        self.booster = booster
        self.feature_names = feature_names

    def predict_proba(self, Zmat):
        d = xgb.DMatrix(
            Zmat.astype(np.float32, copy=False),
            feature_names=self.feature_names
        )
        return self.booster.predict(d)

    def predict(self, Zmat):
        prob = self.predict_proba(Zmat)
        return prob.argmax(axis=1).astype(int)

    def get_booster(self):
        return self.booster

clf2_skl = TransformBoosterWrapper1995(clf2_booster, feat_names)
clf2_skl_upd = clf2_skl
clf_transform_1995 = clf2_skl

# ---------- 6) evaluation ----------
if valid_te_local_mask.sum() > 0:
    pred_transform_te_local = clf2_skl.predict(
        Z_transform_te[valid_te_local_mask]
    )

    y_true_eval_local = y_transform_te_local[valid_te_local_mask]

    acc_transform = float((pred_transform_te_local == y_true_eval_local).mean())
    print(f"[11.2/11.3][Transform-only] Transform LU local accuracy = {acc_transform:.4f}")

    local_class_names = [
        id_to_cls[local_to_global_1995[i]]
        for i in range(num_local_classes_1995)
    ]

    print(classification_report(
        y_true_eval_local,
        pred_transform_te_local,
        labels=list(range(num_local_classes_1995)),
        target_names=local_class_names,
        zero_division=0,
        digits=3
    ))

    print("[11.2/11.3][Transform-only] predicted local class counts on transform test:")
    print(pd.Series([
        id_to_cls[local_to_global_1995[int(i)]]
        for i in pred_transform_te_local
    ]).value_counts())
else:
    print("[11.2/11.3][Transform-only] No valid transform test samples after local mapping. Skip transform accuracy.")

# %% [markdown]
# ## 11.3 FAR 回归头（目标年 1995）

# %%
# 原始代码单元格索引：37
# ============================================================
# 11.4) FAR + BCR regression heads trained on 1995
# Output:
# - far_reg_1995, bcr_reg_1995
# - far_pred_1995_full, bcr_pred_1995_full
# - Z_full_1995
# ============================================================

from xgboost import XGBRegressor
import numpy as np

need = ["df_all", "data", "Z_tr", "Z_te", "Z_full_1995"]
missing = [v for v in need if v not in globals()]
if missing:
    raise RuntimeError(f"[11.4] Missing required variables: {missing}")

assert "FAR_1995" in df_all.columns, "df_all must contain FAR_1995"
assert "BCR_1995" in df_all.columns, "df_all must contain BCR_1995"

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np = data.test_mask.cpu().numpy()

y_far_all = df_all["FAR_1995"].values.astype(np.float32)
y_bcr_all = df_all["BCR_1995"].values.astype(np.float32)

y_far_tr = y_far_all[train_mask_np]
y_far_te = y_far_all[test_mask_np]

y_bcr_tr = y_bcr_all[train_mask_np]
y_bcr_te = y_bcr_all[test_mask_np]

upd_np = df_all["updated_1985_1995"].values.astype(int)

w_tr_reg = np.ones_like(y_far_tr, dtype=np.float32)
w_tr_reg[upd_np[train_mask_np] == 1] = 4.0

far_reg_1995 = XGBRegressor(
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

bcr_reg_1995 = XGBRegressor(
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

far_reg_1995.fit(Z_tr, y_far_tr, sample_weight=w_tr_reg)
bcr_reg_1995.fit(Z_tr, y_bcr_tr, sample_weight=w_tr_reg)

pred_far_te = far_reg_1995.predict(Z_te).astype(np.float32)
pred_bcr_te = bcr_reg_1995.predict(Z_te).astype(np.float32)

mse_far = float(np.mean((pred_far_te - y_far_te) ** 2))
mae_far = float(np.mean(np.abs(pred_far_te - y_far_te)))

mse_bcr = float(np.mean((pred_bcr_te - y_bcr_te) ** 2))
mae_bcr = float(np.mean(np.abs(pred_bcr_te - y_bcr_te)))

print(f"[FAR-1995 head] Test MSE={mse_far:.4f} | MAE={mae_far:.4f}")
print(f"[BCR-1995 head] Test MSE={mse_bcr:.4f} | MAE={mae_bcr:.4f}")

far_pred_1995_full = far_reg_1995.predict(Z_full_1995).astype(np.float32)
bcr_pred_1995_full = bcr_reg_1995.predict(Z_full_1995).astype(np.float32)

far_pred_1995_full = np.clip(far_pred_1995_full, 0.0, None)
bcr_pred_1995_full = np.clip(bcr_pred_1995_full, 0.0, 1.0)

print("[FAR-1995 head] far_pred_1995_full:", far_pred_1995_full.shape,
      "range:", float(far_pred_1995_full.min()), float(far_pred_1995_full.max()))
print("[BCR-1995 head] bcr_pred_1995_full:", bcr_pred_1995_full.shape,
      "range:", float(bcr_pred_1995_full.min()), float(bcr_pred_1995_full.max()))

# %% [markdown]
# ## 11.4 Two-stage gating（1985→1995）

# %%
# 原始代码单元格索引：39
# ============================================================
# 11.4) Revised two-line inference for 1985 -> 1995
# Final logic:
# 1) Update potential model predicts whether a cell is updated.
# 2) If updated:
#    - transform if predicted LU differs from LU_1985
#    - renewal if LU unchanged but predicted FAR/BCR change >= 20%
#    - otherwise none
# 3) Out-of-scope cells are retained but excluded from core metrics.
# Output:
# - pred_df_all_1995
# - pred_df_1995
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

need_vars = [
    "df_all",
    "X",
    "Z_full_1995",
    "xgb_potential",
    "clf2_skl",
    "cls_to_id",
    "local_to_global_1995",
    "far_pred_1995_full",
    "bcr_pred_1995_full",
    "data"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[11.35] Missing required variables: {missing}")

UPDATE_THRESHOLD_1995 = globals().get("UPDATE_THRESHOLD_1995", 0.50)
UPDATE_TAU_1995 = globals().get("UPDATE_TAU_1995", 0.20)

id_to_cls = {v: k for k, v in cls_to_id.items()}

X_np = X.values.astype(np.float32)

scope_mask = df_all["scope_1985_1995"].values.astype(bool)
base_lu_1985 = df_all["LU_1985"].astype(str).values
true_lu_1995 = df_all["LU_1995"].astype(str).values

base_far_1985 = df_all["FAR_1985"].values.astype(np.float32)
base_bcr_1985 = df_all["BCR_1985"].values.astype(np.float32)

p_update_1995 = xgb_potential.predict_proba(X_np)[:, 1].astype(np.float32)

selected_1995 = np.zeros(len(df_all), dtype=bool)
selected_1995[scope_mask] = p_update_1995[scope_mask] >= UPDATE_THRESHOLD_1995

# ---------- Transform LU prediction with local -> global mapping ----------
pred_transform_local_1995 = clf2_skl.predict(Z_full_1995).astype(int)

pred_transform_global_1995 = np.array([
    local_to_global_1995.get(int(local_id), -1)
    for local_id in pred_transform_local_1995
], dtype=int)

fallback_global_1995 = int(
    pd.Series(df_all.loc[df_all["LU_1995"].isin(list(cls_to_id.keys())), "LU_1995"])
    .map(cls_to_id)
    .dropna()
    .astype(int)
    .mode()
    .iloc[0]
)

pred_transform_global_1995[pred_transform_global_1995 < 0] = fallback_global_1995

pred_lu_transform_1995 = np.array([
    id_to_cls.get(int(i), "缺失")
    for i in pred_transform_global_1995
], dtype=object)

print("\n[11.35] Transform classifier raw predicted LU counts, all cells:")
print(pd.Series(pred_lu_transform_1995).value_counts())

# ---------- FAR/BCR predictions ----------
pred_far_1995 = np.asarray(far_pred_1995_full, dtype=np.float32)
pred_bcr_1995 = np.asarray(bcr_pred_1995_full, dtype=np.float32)

pred_far_1995 = np.clip(pred_far_1995, 0.0, None)
pred_bcr_1995 = np.clip(pred_bcr_1995, 0.0, 1.0)

far_ratio_pred_1985_1995 = np.abs(pred_far_1995 - base_far_1985) / (np.abs(base_far_1985) + 1e-6)
bcr_ratio_pred_1985_1995 = np.abs(pred_bcr_1995 - base_bcr_1985) / (np.abs(base_bcr_1985) + 1e-6)

# ---------- Revised two-line final type ----------
pred_update_type_1985_1995 = np.full(len(df_all), "out_of_scope", dtype=object)
pred_update_type_1985_1995[scope_mask] = "none"

pred_final_lu_1995 = base_lu_1985.copy()

pred_is_transform_1995 = (
    selected_1995
    & scope_mask
    & (pred_lu_transform_1995.astype(str) != base_lu_1985.astype(str))
)

pred_update_type_1985_1995[pred_is_transform_1995] = "transform"
pred_final_lu_1995[pred_is_transform_1995] = pred_lu_transform_1995[pred_is_transform_1995]

pred_intensity_changed_1995 = (
    selected_1995
    & scope_mask
    & (~pred_is_transform_1995)
    & (
        (far_ratio_pred_1985_1995 >= UPDATE_TAU_1995)
        | (bcr_ratio_pred_1985_1995 >= UPDATE_TAU_1995)
    )
)

pred_update_type_1985_1995[pred_intensity_changed_1995] = "renewal"

pred_updated_1985_1995 = np.isin(
    pred_update_type_1985_1995,
    ["transform", "renewal"]
).astype(int)

true_update_type_1985_1995 = df_all["update_type_1985_1995"].astype(str).values
true_updated_1985_1995 = df_all["updated_1985_1995"].values.astype(int)

pred_df_all_1995 = pd.DataFrame({
    "cell_id": df_all["cell_id"].values,
    "LU_1985": base_lu_1985,
    "LU_1995": true_lu_1995,
    "pred_LU_1995": pred_final_lu_1995,
    "pred_transform_LU_1995": pred_lu_transform_1995,
    "pred_transform_local_1995": pred_transform_local_1995,
    "pred_transform_global_1995": pred_transform_global_1995,
    "FAR_1985": base_far_1985,
    "BCR_1985": base_bcr_1985,
    "FAR_1995": df_all["FAR_1995"].values.astype(np.float32),
    "BCR_1995": df_all["BCR_1995"].values.astype(np.float32),
    "pred_FAR_1995": pred_far_1995,
    "pred_BCR_1995": pred_bcr_1995,
    "scope_1985_1995": scope_mask.astype(int),
    "is_scope_1985_1995": scope_mask.astype(bool),
    "p_update_1995": p_update_1995,
    "selected_1995": selected_1995.astype(int),
    "true_update_type_1985_1995": true_update_type_1985_1995,
    "pred_update_type_1985_1995": pred_update_type_1985_1995,
    "updated_1985_1995": true_updated_1985_1995,
    "pred_updated_1985_1995": pred_updated_1985_1995,
    "far_ratio_1985_1995": df_all["far_ratio_1985_1995"].values.astype(np.float32),
    "bcr_ratio_1985_1995": df_all["bcr_ratio_1985_1995"].values.astype(np.float32),
    "pred_far_ratio_1985_1995": far_ratio_pred_1985_1995.astype(np.float32),
    "pred_bcr_ratio_1985_1995": bcr_ratio_pred_1985_1995.astype(np.float32),
})

pred_df_full_1995 = pred_df_all_1995.copy()
pred_df_1995 = pred_df_all_1995.loc[pred_df_all_1995["scope_1985_1995"] == 1].copy()

# 兼容旧变量名
pred_df_all = pred_df_all_1995.copy()

# ---------- Evaluation ----------
test_mask_np = data.test_mask.cpu().numpy()
test_scope_mask = test_mask_np & scope_mask

eval_df_1995 = pred_df_all_1995.loc[test_scope_mask].copy()

print("\n===== Suzhou 1985 -> 1995 | Revised Two-line Inference =====")
print("UPDATE_THRESHOLD_1995 =", UPDATE_THRESHOLD_1995)
print("UPDATE_TAU_1995       =", UPDATE_TAU_1995)
print("scope cells           =", int(scope_mask.sum()))
print("test scope cells      =", int(test_scope_mask.sum()))

print("\n[Final predicted update type counts, scope only]")
print(pred_df_1995["pred_update_type_1985_1995"].value_counts())

print("\n[Final predicted LU counts among predicted transform cells]")
print(
    pred_df_1995.loc[
        pred_df_1995["pred_update_type_1985_1995"].eq("transform"),
        "pred_LU_1995"
    ].value_counts()
)

if len(eval_df_1995) > 0:
    print("\n[Update potential on scope test]")
    print(classification_report(
        eval_df_1995["updated_1985_1995"],
        eval_df_1995["pred_updated_1985_1995"],
        digits=3,
        zero_division=0
    ))

    print("\n[Update type on scope test]")
    labels_update_type_1995 = ["none", "renewal", "transform"]
    print(classification_report(
        eval_df_1995["true_update_type_1985_1995"],
        eval_df_1995["pred_update_type_1985_1995"],
        labels=labels_update_type_1995,
        digits=3,
        zero_division=0
    ))

    cm_1995 = confusion_matrix(
        eval_df_1995["true_update_type_1985_1995"],
        eval_df_1995["pred_update_type_1985_1995"],
        labels=labels_update_type_1995
    )
    print("\nConfusion matrix labels:", labels_update_type_1995)
    print(cm_1995)

    lu_acc_all_scope_1995 = accuracy_score(
        eval_df_1995["LU_1995"],
        eval_df_1995["pred_LU_1995"]
    )

    transform_eval_1995 = eval_df_1995["true_update_type_1985_1995"].eq("transform")
    if transform_eval_1995.sum() > 0:
        lu_acc_transform_1995 = accuracy_score(
            eval_df_1995.loc[transform_eval_1995, "LU_1995"],
            eval_df_1995.loc[transform_eval_1995, "pred_LU_1995"]
        )
    else:
        lu_acc_transform_1995 = np.nan

    print("\n[LU final accuracy on scope test]")
    print("All scope LU Acc       =", float(lu_acc_all_scope_1995))
    print("True transform LU Acc  =", float(lu_acc_transform_1995))
else:
    print("[11.35] No test scope cells. Skip evaluation.")

print("\npred_df_all_1995:", pred_df_all_1995.shape)

# %% [markdown]
# # 保存 GNN state（Cache_1995）

# %%
# 原始代码单元格索引：41
# ============================================================
# SAVE GNN state (1995)
# ============================================================
import os, torch

CACHE_DIR = os.path.join(DATA_DIR, "Cache_1995")
os.makedirs(CACHE_DIR, exist_ok=True)
MODEL_FILE = os.path.join(CACHE_DIR, "gnn_1995_state.pt")

model_pack = {
    "state_dict": model.state_dict(),
    "in_dim": int(X.shape[1]),
    "hid": 128,
    "num_classes": int(len(cls_to_id)),
    "use_edge_weight": True,
}
torch.save(model_pack, MODEL_FILE)
print("[SAVE] GNN state saved to:", MODEL_FILE)

# %% [markdown]
# # 12、可视化

# %% [markdown]
# ## 12.1 图

# %%
# 原始代码单元格索引：44
# ============================================================
# 12) Scope-limited revised two-line visualization for Suzhou 1985 -> 1995
# Research scope:
# - Only LU_1985 and LU_1995 both in six lineage classes are evaluated / visualized as update types.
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_1995 = os.path.join(DATA_DIR, "Exports_1995", "revised_two_line_1995_scope")
os.makedirs(EXPORT_DIR_1995, exist_ok=True)

need_vars = [
    "grid_clipped",
    "df_all",
    "pred_df_all_1995",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[12] Missing required variables: {missing}. Please run revised Sections 7-11.35 first.")

grid_vis_1995 = grid_clipped.copy()
pred_vis_1995 = pred_df_all_1995.copy()

grid_vis_1995["cell_id"] = grid_vis_1995["cell_id"].astype(int)
df_all["cell_id"] = df_all["cell_id"].astype(int)
pred_vis_1995["cell_id"] = pred_vis_1995["cell_id"].astype(int)

print("[12 spatial sanity]")
print("grid_clipped:", len(grid_vis_1995))
print("df_all:", len(df_all))
print("pred_df_all_1995:", len(pred_vis_1995))

grid_ids_1995 = set(grid_vis_1995["cell_id"].tolist())
df_ids_1995 = set(df_all["cell_id"].tolist())
pred_ids_1995 = set(pred_vis_1995["cell_id"].tolist())

print("grid ids not in df_all:", len(grid_ids_1995 - df_ids_1995))
print("grid ids not in pred_df_all_1995:", len(grid_ids_1995 - pred_ids_1995))

if len(grid_ids_1995 - df_ids_1995) > 0:
    raise RuntimeError("[12] grid_clipped and df_all are not aligned. Please rerun Sections 5-7.")
if len(grid_ids_1995 - pred_ids_1995) > 0:
    raise RuntimeError("[12] grid_clipped and pred_df_all_1995 are not aligned. Please rerun Section 11.35.")

def place_legend_below_1995(
    fig,
    ax,
    legend_items,
    ncol=3,
    y=-0.012,
    fontsize=11,
    bottom=0.08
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

def save_map_1995(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex_1995(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN_1995 = {
    "居住类":       rgb_to_hex_1995(255, 255, 45),
    "商业类":       rgb_to_hex_1995(255,   0,  0),
    "公服设施类":   rgb_to_hex_1995(255, 159, 127),
    "公共空间类":   rgb_to_hex_1995(  0, 255,  0),
    "基础设施类":   rgb_to_hex_1995(  0,  99, 128),
    "工业类":       rgb_to_hex_1995(187, 150, 116),
    "农林用地":     rgb_to_hex_1995(245, 248, 220),
    "村镇":         rgb_to_hex_1995(255, 211, 128),
    "水域":         rgb_to_hex_1995( 51, 142, 192),
    "预留用地":     rgb_to_hex_1995(255, 255, 255),
    "特殊用地":     rgb_to_hex_1995(133, 145,  86),
    "道路用地":     rgb_to_hex_1995(183, 183, 183),
    "缺失":         rgb_to_hex_1995(230, 230, 230),
}

CN2EN_1995 = {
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

SIX_CN_1995 = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

base_cols_1995 = [
    "cell_id",
    "LU_1985",
    "LU_1995",
    "FAR_1985",
    "BCR_1985",
    "FAR_1995",
    "BCR_1995",
    "scope_1985_1995",
    "is_scope_1985_1995",
    "updated_1985_1995",
    "update_type_1985_1995",
    "far_ratio_1985_1995",
    "bcr_ratio_1985_1995",
]
base_cols_1995 = [c for c in base_cols_1995 if c in df_all.columns]

gdf_map_1995 = (
    grid_vis_1995[["cell_id", "geometry"]]
    .merge(df_all[base_cols_1995], on="cell_id", how="left")
    .merge(pred_vis_1995, on="cell_id", how="left", suffixes=("", "_predtbl"))
)

for c in list(gdf_map_1995.columns):
    if c.endswith("_predtbl"):
        base_c = c.replace("_predtbl", "")
        if base_c not in gdf_map_1995.columns:
            gdf_map_1995[base_c] = gdf_map_1995[c]
        else:
            gdf_map_1995[base_c] = gdf_map_1995[base_c].combine_first(gdf_map_1995[c])
        gdf_map_1995 = gdf_map_1995.drop(columns=[c])

gdf_map_1995["scope_1985_1995"] = gdf_map_1995["scope_1985_1995"].fillna(0).astype(int)
gdf_map_1995["is_scope_1985_1995"] = gdf_map_1995["scope_1985_1995"].astype(bool)

if "true_update_type_1985_1995" not in gdf_map_1995.columns:
    gdf_map_1995["true_update_type_1985_1995"] = gdf_map_1995["update_type_1985_1995"]

gdf_map_1995["true_update_type_1985_1995"] = gdf_map_1995["true_update_type_1985_1995"].fillna("out_of_scope")
gdf_map_1995["pred_update_type_1985_1995"] = gdf_map_1995["pred_update_type_1985_1995"].fillna("out_of_scope")

gdf_map_1995["RAW_1985"] = gdf_map_1995["LU_1985"].fillna("缺失").astype(str)
gdf_map_1995["OBS_1995"] = gdf_map_1995["LU_1995"].fillna("缺失").astype(str)
gdf_map_1995["pred_LU_1995"] = gdf_map_1995["pred_LU_1995"].fillna(gdf_map_1995["RAW_1985"])

gdf_map_1995["true_far_ratio_1985_1995"] = gdf_map_1995["far_ratio_1985_1995"]
gdf_map_1995["true_bcr_ratio_1985_1995"] = gdf_map_1995["bcr_ratio_1985_1995"]

gdf_map_1995["is_pred_transform_1985_1995"] = gdf_map_1995["pred_update_type_1985_1995"].eq("transform")
gdf_map_1995["is_pred_renewal_1985_1995"] = gdf_map_1995["pred_update_type_1985_1995"].eq("renewal")
gdf_map_1995["is_pred_updated_any_1985_1995"] = gdf_map_1995["pred_update_type_1985_1995"].isin(["transform", "renewal"])

gdf_map_1995["is_true_transform_1985_1995"] = gdf_map_1995["true_update_type_1985_1995"].eq("transform")
gdf_map_1995["is_true_renewal_1985_1995"] = gdf_map_1995["true_update_type_1985_1995"].eq("renewal")
gdf_map_1995["is_true_updated_any_1985_1995"] = gdf_map_1995["true_update_type_1985_1995"].isin(["transform", "renewal"])

gdf_map_1995["final_LU_1995_map"] = gdf_map_1995["RAW_1985"].astype(str)
gdf_map_1995.loc[gdf_map_1995["is_pred_transform_1985_1995"], "final_LU_1995_map"] = (
    gdf_map_1995.loc[gdf_map_1995["is_pred_transform_1985_1995"], "pred_LU_1995"].astype(str)
)

gdf_map_1995["plot_color_full_lu"] = gdf_map_1995["final_LU_1995_map"].map(lambda k: COLORS_CN_1995.get(k, FALLBACK))
gdf_map_1995.loc[~gdf_map_1995["is_scope_1985_1995"], "plot_color_full_lu"] = OUT_SCOPE_GREY

full_gdf_1995 = gdf_map_1995.copy()

# ---------- Map A: Predicted Transform-only LU ----------
plotA_1995 = gdf_map_1995.copy()
plotA_1995["plot_color"] = OUT_SCOPE_GREY
plotA_1995.loc[plotA_1995["is_scope_1985_1995"], "plot_color"] = GREY
plotA_1995.loc[plotA_1995["is_pred_transform_1985_1995"], "plot_color"] = (
    plotA_1995.loc[plotA_1995["is_pred_transform_1985_1995"], "pred_LU_1995"]
    .map(lambda k: COLORS_CN_1995.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA_1995.plot(color=plotA_1995["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (1995) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present = plotA_1995.loc[plotA_1995["is_pred_transform_1985_1995"], "pred_LU_1995"].dropna().unique().tolist()
present = [k for k in SIX_CN_1995 if k in present]

legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=COLORS_CN_1995[k], edgecolor="none", label=CN2EN_1995.get(k, k))
    for k in present
]
place_legend_below_1995(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_1995, "map_1995_scope_pred_transform_only_LU.png")
save_map_1995(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB_1995 = gdf_map_1995.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB_1995.plot(color=plotB_1995["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (1995) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=1985 Baseline", fontsize=14)
ax.set_axis_off()

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]
present_all = set(plotB_1995.loc[plotB_1995["is_scope_1985_1995"], "final_LU_1995_map"].dropna().unique().tolist())

legend_items = [
    Patch(facecolor=COLORS_CN_1995.get(k, FALLBACK), edgecolor="none", label=CN2EN_1995.get(k, k))
    for k in six_order + non_order
    if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below_1995(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR_1995, "map_1995_scope_full_extent_predicted_two_line_LU.png")
save_map_1995(fig, outB)

# ---------- Map C: Predicted-updated FAR ----------
plotC_1995 = gdf_map_1995.copy()
mask_pred_updated_any_1995 = plotC_1995["is_pred_updated_any_1985_1995"].astype(bool).values
plotC_1995["far_show"] = np.nan
plotC_1995.loc[mask_pred_updated_any_1995, "far_show"] = plotC_1995.loc[mask_pred_updated_any_1995, "pred_FAR_1995"].astype(float)

vals_far = plotC_1995["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC_1995.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC_1995.loc[plotC_1995["is_scope_1985_1995"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC_1995.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (1995) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR_1995, "map_1995_scope_pred_updated_pred_FAR.png")
    save_map_1995(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- Map D: Predicted-updated BCR ----------
plotD_1995 = gdf_map_1995.copy()
plotD_1995["bcr_show"] = np.nan
plotD_1995.loc[mask_pred_updated_any_1995, "bcr_show"] = plotD_1995.loc[mask_pred_updated_any_1991995 if False else mask_pred_updated_any_1995, "pred_BCR_1995"].astype(float)

vals_bcr = plotD_1995["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD_1995.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD_1995.loc[plotD_1995["is_scope_1985_1995"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD_1995.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (1995) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR_1995, "map_1995_scope_pred_updated_pred_BCR.png")
    save_map_1995(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- Map E: Predicted update type ----------
plotE_1995 = gdf_map_1995.copy()
UPDATE_TYPE_COLORS_1995 = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE_1995["plot_color_update_type"] = plotE_1995["pred_update_type_1985_1995"].map(
    lambda k: UPDATE_TYPE_COLORS_1995.get(k, OUT_SCOPE_GREY)
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE_1995.plot(color=plotE_1995["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (1985-1995)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_1995(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR_1995, "map_1995_scope_pred_update_type_transform_renewal.png")
save_map_1995(fig, outE)

# ---------- Map F: Update type correctness ----------
plotF_1995 = gdf_map_1995.copy()
plotF_1995["type_correct_1985_1995"] = (
    plotF_1995["pred_update_type_1985_1995"].astype(str)
    == plotF_1995["true_update_type_1985_1995"].astype(str)
)

mask_scope_1995 = plotF_1995["is_scope_1985_1995"].astype(bool).values
mask_relevant_1995 = (
    mask_scope_1995
    & (
        plotF_1995["true_update_type_1985_1995"].isin(["transform", "renewal"])
        | plotF_1995["pred_update_type_1985_1995"].isin(["transform", "renewal"])
    ).values
)

plotF_1995["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF_1995.loc[mask_scope_1995, "plot_color_type_correct"] = GREY
plotF_1995.loc[mask_relevant_1995 & (plotF_1995["type_correct_1985_1995"] == True), "plot_color_type_correct"] = GREEN
plotF_1995.loc[mask_relevant_1995 & (plotF_1995["type_correct_1985_1995"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF_1995.plot(color=plotF_1995["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness (1985-1995)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_1995(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR_1995, "map_1995_scope_update_type_correct_wrong.png")
save_map_1995(fig, outF)

# ---------- Map G: True-transform target LU correctness ----------
plotG_1995 = gdf_map_1995.copy()
mask_true_transform_1995 = plotG_1995["is_true_transform_1985_1995"].astype(bool).values

correct_transform_lu_1995 = np.zeros(len(plotG_1995), dtype=bool)
correct_transform_lu_1995[mask_true_transform_1995] = (
    (plotG_1995.loc[mask_true_transform_1995, "pred_update_type_1985_1995"].astype(str).values == "transform")
    & (
        plotG_1995.loc[mask_true_transform_1995, "pred_LU_1995"].astype(str).values
        == plotG_1995.loc[mask_true_transform_1995, "OBS_1995"].astype(str).values
    )
)

plotG_1995["is_correct_true_transform_LU_1995"] = pd.Series(pd.NA, index=plotG_1995.index, dtype="boolean")
plotG_1995.loc[mask_true_transform_1995, "is_correct_true_transform_LU_1995"] = correct_transform_lu_1995[mask_true_transform_1995]

plotG_1995["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG_1995.loc[plotG_1995["is_scope_1985_1995"], "plot_color_transform_lu_correct"] = GREY
plotG_1995.loc[mask_true_transform_1995 & correct_transform_lu_1995, "plot_color_transform_lu_correct"] = GREEN
plotG_1995.loc[mask_true_transform_1995 & (~correct_transform_lu_1995), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG_1995.plot(color=plotG_1995["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness (1995)\nScope: six-lineage to six-lineage", fontsize=13)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_1995(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR_1995, "map_1995_scope_true_transform_LU_correct_wrong.png")
save_map_1995(fig, outG)

# ---------- Maps H-I: FAR/BCR intensity-change correctness ----------
INTENSITY_TAU_1995 = globals().get("UPDATE_TAU_1995", 0.20)

plotI_1995 = gdf_map_1995.copy()
scope_mask_1995 = plotI_1995["scope_1985_1995"].fillna(0).astype(int).astype(bool).values

true_far_ratio_1995 = pd.to_numeric(plotI_1995["true_far_ratio_1985_1995"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio_1995 = pd.to_numeric(plotI_1995["true_bcr_ratio_1985_1995"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio_1995 = pd.to_numeric(plotI_1995["pred_far_ratio_1985_1995"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio_1995 = pd.to_numeric(plotI_1995["pred_bcr_ratio_1985_1995"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change_1995 = (true_far_ratio_1995 >= INTENSITY_TAU_1995) | (true_bcr_ratio_1995 >= INTENSITY_TAU_1995)
pred_intensity_change_1995 = (pred_far_ratio_1995 >= INTENSITY_TAU_1995) | (pred_bcr_ratio_1995 >= INTENSITY_TAU_1995)

plotI_1995["true_intensity_change_1985_1995"] = np.where(scope_mask_1995, true_intensity_change_1995.astype(int), -1)
plotI_1995["pred_intensity_change_1985_1995"] = np.where(scope_mask_1995, pred_intensity_change_1995.astype(int), -1)

plotI_1995["far_ratio_abs_error_1985_1995"] = np.nan
plotI_1995["bcr_ratio_abs_error_1985_1995"] = np.nan
plotI_1995.loc[scope_mask_1995, "far_ratio_abs_error_1985_1995"] = np.abs(pred_far_ratio_1995[scope_mask_1995] - true_far_ratio_1995[scope_mask_1995])
plotI_1995.loc[scope_mask_1995, "bcr_ratio_abs_error_1985_1995"] = np.abs(pred_bcr_ratio_1995[scope_mask_1995] - true_bcr_ratio_1995[scope_mask_1995])

y_true_int_1995 = true_intensity_change_1995[scope_mask_1995].astype(int)
y_pred_int_1995 = pred_intensity_change_1995[scope_mask_1995].astype(int)

acc_int_1995 = accuracy_score(y_true_int_1995, y_pred_int_1995) if len(y_true_int_1995) else np.nan

report_int_1995 = classification_report(
    y_true_int_1995,
    y_pred_int_1995,
    labels=[0, 1],
    target_names=["No intensity change", "Intensity change >=20%"],
    digits=4,
    zero_division=0
)

cm_int_1995 = pd.DataFrame(
    confusion_matrix(y_true_int_1995, y_pred_int_1995, labels=[0, 1]),
    index=["True_no_change", "True_change"],
    columns=["Pred_no_change", "Pred_change"]
)

far_ratio_mae_1995 = float(np.nanmean(plotI_1995.loc[scope_mask_1995, "far_ratio_abs_error_1985_1995"]))
bcr_ratio_mae_1995 = float(np.nanmean(plotI_1995.loc[scope_mask_1995, "bcr_ratio_abs_error_1985_1995"]))

print("\n===== FAR/BCR intensity-change evaluation | 1985 -> 1995 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_1995:.2f}")
print(f"Intensity-change Accuracy = {acc_int_1995:.4f}")
print(f"FAR change-ratio MAE      = {far_ratio_mae_1995:.4f}")
print(f"BCR change-ratio MAE      = {bcr_ratio_mae_1995:.4f}")
print("\n[Classification report]")
print(report_int_1995)
print("\n[Confusion matrix]")
print(cm_int_1995)

intensity_correct_1995 = np.zeros(len(plotI_1995), dtype=bool)
intensity_correct_1995[scope_mask_1995] = (
    true_intensity_change_1995[scope_mask_1995]
    == pred_intensity_change_1995[scope_mask_1995]
)

plotI_1995["intensity_correct_1985_1995"] = pd.Series(pd.NA, index=plotI_1995.index, dtype="boolean")
plotI_1995.loc[scope_mask_1995, "intensity_correct_1985_1995"] = intensity_correct_1995[scope_mask_1995]

plotI_1995["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_1995.loc[scope_mask_1995 & intensity_correct_1995, "plot_color_intensity_correct"] = GREEN
plotI_1995.loc[scope_mask_1995 & (~intensity_correct_1995), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_1995.plot(color=plotI_1995["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (1985-1995)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_1995(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outH = os.path.join(EXPORT_DIR_1995, "map_1995_scope_intensity_change_correct_wrong.png")
save_map_1995(fig, outH)

plotI_1995["intensity_error_type_1985_1995"] = "out_of_scope"
plotI_1995.loc[scope_mask_1995 & (~true_intensity_change_1995) & (~pred_intensity_change_1991995 if False else ~pred_intensity_change_1995), "intensity_error_type_1985_1995"] = "true_negative"
plotI_1995.loc[scope_mask_1995 & (~true_intensity_change_1995) & ( pred_intensity_change_1995), "intensity_error_type_1985_1995"] = "false_positive"
plotI_1995.loc[scope_mask_1995 & ( true_intensity_change_1995) & (~pred_intensity_change_1995), "intensity_error_type_1985_1995"] = "false_negative"
plotI_1995.loc[scope_mask_1995 & ( true_intensity_change_1995) & ( pred_intensity_change_1995), "intensity_error_type_1985_1995"] = "true_positive"

ERROR_COLORS_1995 = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_1995["plot_color_intensity_error_type"] = plotI_1995["intensity_error_type_1985_1995"].map(ERROR_COLORS_1995)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_1995.plot(color=plotI_1995["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (1985-1995)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_1995(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outI = os.path.join(EXPORT_DIR_1995, "map_1995_scope_intensity_change_error_type.png")
save_map_1995(fig, outI)

# ---------- Stats + export ----------
scope_gdf_1995 = gdf_map_1995.loc[gdf_map_1995["is_scope_1985_1995"]].copy()

labels_update_type_1995 = ["none", "transform", "renewal"]

true_type_scope_1995 = scope_gdf_1995["true_update_type_1985_1995"].astype(str).values
pred_type_scope_1995 = scope_gdf_1995["pred_update_type_1985_1995"].astype(str).values

report_df_1995 = pd.DataFrame(
    classification_report(
        true_type_scope_1995,
        pred_type_scope_1995,
        labels=labels_update_type_1995,
        target_names=["None", "Transform", "Renewal"],
        output_dict=True,
        zero_division=0
    )
).transpose()

cm_df_1995 = pd.DataFrame(
    confusion_matrix(true_type_scope_1995, pred_type_scope_1995, labels=labels_update_type_1995),
    index=[f"True_{x}" for x in labels_update_type_1995],
    columns=[f"Pred_{x}" for x in labels_update_type_1995],
)

n_true_transform = int((scope_gdf_1995["true_update_type_1985_1995"] == "transform").sum())
n_true_transform_correct = int((mask_true_transform_1995 & correct_transform_lu_1995).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 1995 map stats =====")
print("Scope cells:", int(gdf_map_1995["is_scope_1985_1995"].sum()))
print("Out-of-scope cells:", int((~gdf_map_1995["is_scope_1985_1995"]).sum()))
print("\n[Update type classification report: scope only]")
print(report_df_1995)
print("\n[Update type confusion matrix: scope only]")
print(cm_df_1995)
print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

out_gpkg = os.path.join(EXPORT_DIR_1995, "suzhou_1995_scope_revised_two_line_visualization.gpkg")
gdf_map_1995.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR_1995, "suzhou_1995_scope_revised_two_line_attributes.csv")
gdf_map_1995.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR_1995, "update_type_classification_report_1995_scope.csv")
report_df_1995.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_1995, "update_type_confusion_matrix_1995_scope.csv")
cm_df_1995.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_report_int = os.path.join(EXPORT_DIR_1995, "intensity_change_classification_report_1995_scope.txt")
with open(out_report_int, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_1995:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_1995:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_1995:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_1995:.4f}\n\n")
    f.write(report_int_1995)
    f.write("\n\n")
    f.write(cm_int_1995.to_string())

print("Exported intensity report:", out_report_int)

out_cm_int = os.path.join(EXPORT_DIR_1995, "intensity_change_confusion_matrix_1995_scope.csv")
cm_int_1995.to_csv(out_cm_int, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_cm_int)

out_csv_int = os.path.join(EXPORT_DIR_1995, "intensity_change_attributes_1995_scope.csv")
plotI_1995.drop(columns="geometry").to_csv(out_csv_int, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_csv_int)

intensity_gdf_1995 = plotI_1995.copy()
full_gdf_1995 = gdf_map_1995.copy()

print("All outputs in:", EXPORT_DIR_1995)

# %% [markdown]
# ## 12.2 SHAP

# %%
# 原始代码单元格索引：46
# ============================================================
# 12.2) SHAP analysis for 1995 transform-only classifier
# - classifier: clf2_skl outputs local classes
# - local_to_global_1995 maps local -> global six-class id
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output: one SHAP beeswarm per local class
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_1995_SHAP = os.path.join(
    DATA_DIR,
    "Exports_1995",
    "revised_two_line_1995_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_1995_SHAP, exist_ok=True)

need_vars = [
    "clf2_skl",
    "Z_full_1995",
    "feat_names",
    "local_to_global_1995",
    "global_to_local_1995",
    "num_local_classes_1995",
    "id_to_cls",
    "data",
    "df_all"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[13] Missing required variables from revised 11.2/11.3: {missing}")

test_mask_np = data.test_mask.cpu().numpy()
transform_test_1995 = df_all["update_type_1985_1995"].values[test_mask_np] == "transform"

Z_te_all_1995 = Z_full_1995[test_mask_np]
y_te_all_1995_global = data.y_cls.cpu().numpy()[test_mask_np]

Z_te_upd_full_1995 = Z_te_all_1995[transform_test_1995]
y_te_upd_global_1995 = y_te_all_1995_global[transform_test_1995]

print("[13][SHAP] true transform samples in test:", len(Z_te_upd_full_1995))

if len(Z_te_upd_full_1995) == 0:
    print("[Skip] No transform samples in 1995 test set.")
else:
    CN2EN_CLASS_1995 = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }

    local_class_ids_1995 = list(range(num_local_classes_1995))
    local_class_names_en_1995 = [
        CN2EN_CLASS_1995.get(
            id_to_cls[local_to_global_1995[i]],
            id_to_cls[local_to_global_1995[i]]
        )
        for i in local_class_ids_1995
    ]

    y_te_upd_local_1995 = np.array(
        [global_to_local_1995.get(int(g), -1) for g in y_te_upd_global_1995],
        dtype=int
    )

    y_pred_upd_local_1995 = clf2_skl.predict(Z_te_upd_full_1995).astype(int)

    valid_mask_1995 = y_te_upd_local_1995 >= 0

    if valid_mask_1995.sum() == 0:
        print("[Warn] Transform test classes were absent from transform train classes; skip report and SHAP.")
    else:
        report_df_1995 = pd.DataFrame(
            classification_report(
                y_te_upd_local_1995[valid_mask_1995],
                y_pred_upd_local_1995[valid_mask_1995],
                labels=local_class_ids_1995,
                target_names=local_class_names_en_1995,
                output_dict=True,
                zero_division=0
            )
        ).transpose()

        report_path_1995 = os.path.join(
            EXPORT_DIR_1995_SHAP,
            "transform_only_classification_report_EN.csv"
        )
        report_df_1995.to_csv(report_path_1995, encoding="utf-8-sig")
        print("Saved:", report_path_1995)

        cm_1995 = confusion_matrix(
            y_te_upd_local_1995[valid_mask_1995],
            y_pred_upd_local_1995[valid_mask_1995],
            labels=local_class_ids_1995
        )

        cm_df_1995 = pd.DataFrame(
            cm_1995,
            index=[f"True_{c}" for c in local_class_names_en_1995],
            columns=[f"Pred_{c}" for c in local_class_names_en_1995],
        )

        cm_path_1995 = os.path.join(
            EXPORT_DIR_1995_SHAP,
            "transform_only_confusion_matrix_EN.csv"
        )
        cm_df_1995.to_csv(cm_path_1995, encoding="utf-8-sig")
        print("Saved:", cm_path_1995)

        def pred_contribs_1995(Zmat):
            d = xgb.DMatrix(
                Zmat.astype(np.float32, copy=False),
                feature_names=feat_names
            )
            return clf2_skl.get_booster().predict(d, pred_contribs=True)

        def normalize_multiclass_contribs_local_1995(contribs, n_features_total, n_classes_local):
            arr = np.asarray(contribs)
            F = n_features_total
            C = n_classes_local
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
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected C={C}, F+1={Fp1}")

            if arr.ndim == 2:
                N, M = arr.shape
                if M == Fp1 * C:
                    resh = arr.reshape(N, C, Fp1)
                    return np.transpose(resh[:, :, :F], (0, 2, 1))
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected M={(Fp1 * C)}")

            raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

        x_idx_1995 = [
            i for i, n in enumerate(feat_names)
            if not str(n).startswith("emb_")
        ]

        Z_te_upd_1995 = Z_te_upd_full_1995[:, x_idx_1995]
        x_feat_names_1995_only = [feat_names[i] for i in x_idx_1995]

        def feature_name_en_1995(n):
            n = str(n)

            if n.startswith("LU"):
                parts = n.split("_", 1)
                if len(parts) == 2:
                    year, cls = parts
                    return f"{year} land-use = {CN2EN_CLASS_1995.get(cls, cls)}"

            if n.startswith("nbr") and "_cnt_" in n:
                year, rest = n.split("_cnt_", 1)
                return f"{year} neighbors ({CN2EN_CLASS_1995.get(rest, rest)})"

            if n.startswith("nbr") and "_prp_" in n:
                year, rest = n.split("_prp_", 1)
                return f"{year} neighbor proportion ({CN2EN_CLASS_1995.get(rest, rest)})"

            return n

        x_feat_names_en_1995 = [feature_name_en_1995(n) for n in x_feat_names_1995_only]

        contribs_full_1995 = pred_contribs_1995(Z_te_upd_full_1995)

        shap_full_1995 = normalize_multiclass_contribs_local_1995(
            contribs_full_1995,
            n_features_total=len(feat_names),
            n_classes_local=num_local_classes_1995
        )

        shap_x_1995 = shap_full_1995[:, x_idx_1995, :]

        for local_c in range(num_local_classes_1995):
            global_c = local_to_global_1995[local_c]
            class_name_en = CN2EN_CLASS_1995.get(
                id_to_cls[global_c],
                id_to_cls[global_c]
            )

            shap.summary_plot(
                shap_x_1995[:, :, local_c],
                Z_te_upd_1995,
                feature_names=x_feat_names_en_1995,
                show=False,
                max_display=25,
                plot_size=(12, 6)
            )

            plt.title(f"SHAP Beeswarm — 1995 Transform-only — {class_name_en}", fontsize=13)
            plt.tight_layout()

            safe_name = class_name_en.replace("/", "_").replace(" ", "_")
            out_png = os.path.join(
                EXPORT_DIR_1995_SHAP,
                f"shap_beeswarm_1995_transform_only_{safe_name}.png"
            )
            plt.savefig(out_png, dpi=300, bbox_inches="tight")
            plt.close()

            print("Saved:", out_png)

        print("Step 13 completed: 1995 Transform-only SHAP")
        print("Output:", EXPORT_DIR_1995_SHAP)
        print("Local classes:", local_class_names_en_1995)

# %% [markdown]
# # 13、成本收益

# %%
# 原始代码单元格索引：48
# ============================================================
# 13.1) Cost-benefit evaluation for Suzhou 1985 -> 1995
# Scope-limited revised two-line logic:
# - Only scope cells are considered:
#   LU_1985 and LU_1995 both in six lineage classes
# - Uses predicted update type: pred_update_type_1985_1995
# - out_of_scope cells are excluded from cost-benefit calculation
# ============================================================

import os
import numpy as np
import pandas as pd

EXPORT_DIR_CB_1995 = globals().get(
    "EXPORT_DIR_1995",
    os.path.join(DATA_DIR, "Exports_1995", "revised_two_line_1995_scope")
)
os.makedirs(EXPORT_DIR_CB_1995, exist_ok=True)

if "gdf_map_1995" in globals():
    cb_source_gdf_1995 = gdf_map_1995.copy()
elif "full_gdf_1995" in globals():
    cb_source_gdf_1995 = full_gdf_1995.copy()
else:
    raise RuntimeError("Missing gdf_map_1995 / full_gdf_1995. Please run revised Section 12 first.")

if "df_all" not in globals():
    raise RuntimeError("Missing df_all. Please run revised Section 7 first.")

if "pred_update_type_1985_1995" not in cb_source_gdf_1995.columns:
    raise RuntimeError("cb_source_gdf_1995 does not contain pred_update_type_1985_1995. Please run revised Section 12.")

def _pick_first_existing_col_1995_cb(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _is_residential_class_1995_cb(s):
    s = str(s)
    return ("居住" in s) or ("Residential" in s)

def _is_commercial_class_1995_cb(s):
    s = str(s)
    return ("商业" in s) or ("Commercial" in s)

def _is_industrial_class_1995_cb(s):
    s = str(s)
    return ("工业" in s) or ("Industrial" in s)

def _is_infra_class_1995_cb(s):
    s = str(s)
    return ("基础设施" in s) or ("Infrastructure" in s) or ("Road" in s) or ("道路" in s)

def _is_public_class_1995_cb(s):
    s = str(s)
    return ("公服" in s) or ("公共服务" in s) or ("公共空间" in s) or ("Public" in s)

def _construction_unit_cost_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 8500.0
    if _is_commercial_class_1995_cb(lu):
        return 9000.0
    if _is_industrial_class_1995_cb(lu):
        return 5000.0
    if _is_infra_class_1995_cb(lu):
        return 7000.0
    if _is_public_class_1995_cb(lu):
        return 6500.0
    return 4500.0

def _renovation_unit_cost_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 1250.0
    if _is_commercial_class_1995_cb(lu):
        return 1800.0
    if _is_industrial_class_1995_cb(lu):
        return 2000.0
    if _is_infra_class_1995_cb(lu):
        return 2000.0
    if _is_public_class_1995_cb(lu):
        return 1800.0
    return 1000.0

def _demolition_unit_cost_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 80.0
    if _is_industrial_class_1995_cb(lu):
        return 100.0
    return 50.0

def _compensation_unit_cost_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 22000.0
    if _is_commercial_class_1995_cb(lu):
        return 20000.0
    if _is_industrial_class_1995_cb(lu):
        return 3000.0
    if _is_infra_class_1995_cb(lu):
        return 2800.0
    return 2500.0

def _land_revenue_unit_price_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 18000.0
    if _is_commercial_class_1995_cb(lu):
        return 22000.0
    if _is_industrial_class_1995_cb(lu):
        return 3500.0
    return 0.0

def _renewal_value_unit_price_1995_cb(lu):
    if _is_residential_class_1995_cb(lu):
        return 3500.0
    if _is_commercial_class_1995_cb(lu):
        return 4500.0
    if _is_industrial_class_1995_cb(lu):
        return 1800.0
    if _is_public_class_1995_cb(lu):
        return 1200.0
    return 800.0

def evaluate_cost_benefit_scope_revised_two_line_1995(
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

    if "is_scope_1985_1995" in cb.columns:
        cb["_is_scope_"] = cb["is_scope_1985_1995"].astype(bool)
    elif "scope_1985_1995" in cb.columns:
        cb["_is_scope_"] = cb["scope_1985_1995"].astype(int).astype(bool)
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

    demol_unit = base_lu.map(_demolition_unit_cost_1995_cb).astype(float)
    comp_unit = base_lu.map(_compensation_unit_cost_1995_cb).astype(float)
    cons_unit = final_lu.map(_construction_unit_cost_1995_cb).astype(float)
    renov_unit = final_lu.map(_renovation_unit_cost_1995_cb).astype(float)
    land_rev_unit = final_lu.map(_land_revenue_unit_price_1995_cb).astype(float)
    renewal_value_unit = final_lu.map(_renewal_value_unit_price_1995_cb).astype(float)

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

cb_input_1995 = cb_source_gdf_1995.copy()

base_far_col_1995 = _pick_first_existing_col_1995_cb(
    cb_input_1995,
    ["FAR_1985", "far_1985", "FAR1985"]
)
if base_far_col_1995 is None:
    raise RuntimeError("Cannot find 1985 FAR column in cb_source_gdf_1995.")

base_lu_col_1995 = _pick_first_existing_col_1995_cb(
    cb_input_1995,
    ["RAW_1985", "LU_1985", "LU_1985_raw", "base_LU_1985"]
)
if base_lu_col_1995 is None:
    raise RuntimeError("Cannot find 1985 LU column in cb_source_gdf_1995.")

final_lu_col_1995 = _pick_first_existing_col_1995_cb(
    cb_input_1995,
    ["final_LU_1995_map", "final_LU_1995", "pred_LU_1995", "pred_lu_1995"]
)
if final_lu_col_1995 is None:
    raise RuntimeError("Cannot find final / predicted 1995 LU column in cb_source_gdf_1995.")

final_far_col_1995 = _pick_first_existing_col_1995_cb(
    cb_input_1995,
    ["pred_FAR_1995", "final_FAR_1995", "FAR_1995_pred"]
)
if final_far_col_1995 is None:
    raise RuntimeError("Cannot find pred_FAR_1995. Please run revised Section 12 first.")

cost_benefit_gdf_1995, cost_benefit_summary_1995 = evaluate_cost_benefit_scope_revised_two_line_1995(
    gdf=cb_input_1995,
    base_lu_col=base_lu_col_1995,
    final_lu_col=final_lu_col_1995,
    pred_update_type_col="pred_update_type_1985_1995",
    base_far_col=base_far_col_1995,
    final_far_col=final_far_col_1995,
    export_dir=EXPORT_DIR_CB_1995,
    tag="scope_revised_two_line_1995"
)

# %% [markdown]
# # 14、1995 预测 2004

# %% [markdown]
# ## 14.1) Path update for 1995 -> 2004 (1-to-1 continue)

# %%
# 原始代码单元格索引：51
# ============================================================
# 14.1) Path update for 1995 -> 2004 (1-to-1 continue)
#   - Keep DATA_DIR same
#   - Add 2004 landuse + 2004 GHSL + 1995 space syntax
# ============================================================

REF_YEAR = 1995
TGT_YEAR = 2004
target_crs = "EPSG:32651"

# landuse: add 2004 (label & AOI)
LANDUSE_FULL.update({
    2004: os.path.join(LANDUSE_DIR, "newlanduse2004.gpkg"),
})

# space syntax: add 1995
SYNTAX_GPKG.update({
    1995: os.path.join(DATA_DIR, "spacesyntax1995.gpkg"),
})

# GHSL: add 2004
SURFACE_TIFS.update({
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_2005_UTM51N.tif"),
})
VOLUME_TIFS.update({
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_2005_UTM51N.tif"),
})

print("[14.1] File check for 95->04:")
missing = []
for y in [1995, 2004]:
    if not exists(LANDUSE_FULL.get(y, "")): missing.append(LANDUSE_FULL.get(y, ""))
    if not exists(SURFACE_TIFS.get(y, "")): missing.append(SURFACE_TIFS.get(y, ""))
    if not exists(VOLUME_TIFS.get(y, "")):  missing.append(VOLUME_TIFS.get(y, ""))
if not exists(SYNTAX_GPKG.get(1995, "")): missing.append(SYNTAX_GPKG.get(1995, ""))

missing = [p for p in missing if p]
if missing:
    print("[14.1][WARN] Missing files:")
    for p in missing:
        print(" -", p)
else:
    print("[14.1] All required files found for 95->04.")

# %% [markdown]
# ## 14.2) Load FULL landuse (1995/2004) + map to six-lineage (others -> 缺失)

# %%
# 原始代码单元格索引：53
# ============================================================
# 14.2) Load FULL landuse (1995/2004) + map to six-lineage (others -> 缺失)
#   - Reuse your light_fix / map_to_new_classes / load_landuse
# Output: gdfs_full_unified_9504
# ============================================================

gdfs_full_unified_9504 = {}

cand_cols = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]
for year in [1995, 2004]:
    gdf_full = load_landuse(LANDUSE_FULL[year], target_crs)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_unified_9504[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"[14.2] {year} FULL loaded: {len(gdf_full)} | six+missing:")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# ## 14.3) Build aligned grid based on GHSL tif (use REF_YEAR=1995 as ref)

# %%
# 原始代码单元格索引：55
# ============================================================
# 14.3) Build aligned grid based on GHSL tif (use REF_YEAR=1995 as ref)
# Output: aligned_grid_gdf_9504
# ============================================================

import rasterio
from shapely.geometry import box

reference_tif = SURFACE_TIFS[REF_YEAR]
with rasterio.open(reference_tif) as src:
    transform = src.transform
    bounds = src.bounds
    res = float(transform.a)
    crs_ghsl = src.crs

print(f"[14.3] REF TIF={REF_YEAR} | CRS={crs_ghsl} | res={res} | bounds={bounds}")

minx, miny, maxx, maxy = bounds.left, bounds.bottom, bounds.right, bounds.top
xs = np.arange(minx, maxx, res)
ys = np.arange(miny, maxy, res)

cells = []
cid = 0
for x in xs:
    for y in ys:
        cells.append({"cell_id": cid, "geometry": box(x, y, x+res, y+res)})
        cid += 1

aligned_grid_gdf_9504 = gpd.GeoDataFrame(cells, crs=crs_ghsl)
print("[14.3] aligned_grid_gdf_9504:", aligned_grid_gdf_9504.shape)

# %% [markdown]
# ## 14.4) Clip grid to AOI (use 2004 FULL union) + sample GHSL (1995/2004)

# %%
# 原始代码单元格索引：57
# ============================================================
# 14.4) Clip grid to AOI (use 2004 FULL union) + sample GHSL (1995/2004)
# Output: grid_clipped_9504, features_ghsl_9504
# ============================================================

import rasterio
from shapely.ops import unary_union

aoi_2004_full = gdfs_full_unified_9504[2004].copy()
if str(aoi_2004_full.crs) != str(aligned_grid_gdf_9504.crs):
    aoi_2004_full = aoi_2004_full.to_crs(aligned_grid_gdf_9504.crs)

AOI_2004 = unary_union(aoi_2004_full.geometry)
aoi_gdf_2004 = gpd.GeoDataFrame(geometry=[AOI_2004], crs=aligned_grid_gdf_9504.crs)

cent = aligned_grid_gdf_9504.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped_9504 = aligned_grid_gdf_9504[cent["centroid"].within(aoi_gdf_2004.iloc[0].geometry)].copy()

grid_clipped_9504 = grid_clipped_9504.reset_index(drop=True)
grid_clipped_9504["cell_id"] = np.arange(len(grid_clipped_9504))
grid_clipped_9504 = grid_clipped_9504[["cell_id","geometry"]]
print("[14.4] grid_clipped_9504:", len(grid_clipped_9504))

centroids = grid_clipped_9504.geometry.centroid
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
for year in [1995, 2004]:
    print("[14.4] GHSL:", year)
    s_vals = sample_raster_values(SURFACE_TIFS[year], xs, ys)
    v_vals = sample_raster_values(VOLUME_TIFS[year], xs, ys)

    bcr  = np.clip(s_vals / A_CELL, 0.0, 1.0)
    far  = v_vals / (A_CELL * H_STOREY)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS))

    df = pd.DataFrame({
        "cell_id": grid_clipped_9504["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records.append(df)

features_ghsl_9504 = records[0]
for k in records[1:]:
    features_ghsl_9504 = features_ghsl_9504.merge(k, on="cell_id", how="inner")

print("[14.4] features_ghsl_9504:", features_ghsl_9504.shape)

# %% [markdown]
# ## 14.5) Dominant LU in each cell (1995/2004) + dom_ratio

# %%
# 原始代码单元格索引：59
# ============================================================
# 14.5) Dominant LU in each cell (1995/2004) + dom_ratio
# Output: lu_all_9504
# ============================================================

lu_tables = []
for yr in [1995, 2004]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped_9504, gdfs_full_unified_9504[yr], yr)
    lu_tables.append(tbl)

lu_all_9504 = lu_tables[0]
for t in lu_tables[1:]:
    lu_all_9504 = lu_all_9504.merge(t, on="cell_id", how="inner")

print("[14.5] lu_all_9504:", lu_all_9504.shape)
print(lu_all_9504[[f"LU_{y}" for y in [1995,2004]]].head())
print(lu_all_9504[[f"dom_ratio_{y}" for y in [1995,2004]]].head())

# %% [markdown]
# ## 14.6 1995 -> 2004 Revised two-line labels

# %%
# 原始代码单元格索引：61
# ============================================================
# 14.6 1995 -> 2004 Revised two-line labels
# Scope: 六大类 -> 六大类
# Update type:
#   transform = LU changed
#   renewal   = LU unchanged, but FAR/BCR changed
#   none      = LU unchanged and FAR/BCR stable
#
# 注意：
#   这个旧的一年份 notebook 里，df_all_9504 本来就在 14.6 第一次创建。
#   所以这里先 merge features_ghsl_9504 + lu_all_9504。
# ============================================================

import numpy as np
import pandas as pd

UPDATE_TAU_2004 = 0.50
INTENSITY_TAU_2004 = 0.20

SIX_LINEAGE = ["居住类", "商业类", "公服设施类", "工业类", "公共空间类", "基础设施类"]
SIX_CLASSES_CN = SIX_LINEAGE

# ---- create df_all_9504 first ----
need_9504 = ["features_ghsl_9504", "lu_all_9504"]
missing_9504 = [k for k in need_9504 if k not in globals()]
if missing_9504:
    raise RuntimeError(f"[14.6] Missing required vars before this cell: {missing_9504}")

df_all_9504 = features_ghsl_9504.merge(lu_all_9504, on="cell_id", how="inner").copy()
N_9504 = len(df_all_9504)

print("[14.6] df_all_9504:", df_all_9504.shape)

# ---- standardize LU text columns ----
# 旧代码里 LU_1995 / LU_2004 是中文用地名；新版逻辑里保留 RAW_* 作为文字标签别名。
df_all_9504["LU_1995"] = df_all_9504["LU_1995"].astype(str)
df_all_9504["LU_2004"] = df_all_9504["LU_2004"].astype(str)

df_all_9504["RAW_1995"] = df_all_9504["LU_1995"]
df_all_9504["RAW_2004"] = df_all_9504["LU_2004"]

# ---- base / target LU ----
base_lu_2004 = df_all_9504["RAW_1995"].astype(str)
target_lu_2004 = df_all_9504["RAW_2004"].astype(str)

scope_1995_2004 = base_lu_2004.isin(SIX_LINEAGE) & target_lu_2004.isin(SIX_LINEAGE)
df_all_9504["scope_1995_2004"] = scope_1995_2004.astype(int)

# 兼容旧变量名：后面旧段落如果还用 labeled_mask_np_9504 / pool_trainable_9504，不会断。
labeled_mask_np_9504 = target_lu_2004.isin(SIX_LINEAGE).values
pool_trainable_9504 = scope_1995_2004.values

# ---- valid numeric intensity ----
for c in ["FAR_1995", "FAR_2004", "BCR_1995", "BCR_2004"]:
    if c not in df_all_9504.columns:
        raise RuntimeError(f"[14.6] Missing required intensity column: {c}")
    df_all_9504[c] = pd.to_numeric(df_all_9504[c], errors="coerce")

valid_intensity_1995_2004 = (
    df_all_9504["FAR_1995"].notna()
    & df_all_9504["FAR_2004"].notna()
    & df_all_9504["BCR_1995"].notna()
    & df_all_9504["BCR_2004"].notna()
)

df_all_9504["valid_1995_2004"] = (
    scope_1995_2004 & valid_intensity_1995_2004
).astype(int)

# ---- relative FAR / BCR change ----
eps = 1e-6

far_ratio_1995_2004 = (
    (df_all_9504["FAR_2004"] - df_all_9504["FAR_1995"]).abs()
    / df_all_9504["FAR_1995"].abs().clip(lower=eps)
)

bcr_ratio_1995_2004 = (
    (df_all_9504["BCR_2004"] - df_all_9504["BCR_1995"]).abs()
    / df_all_9504["BCR_1995"].abs().clip(lower=eps)
)

df_all_9504["far_ratio_1995_2004"] = far_ratio_1995_2004
df_all_9504["bcr_ratio_1995_2004"] = bcr_ratio_1995_2004

lu_changed_1995_2004 = base_lu_2004.ne(target_lu_2004)

intensity_changed_1995_2004 = (
    far_ratio_1995_2004.ge(INTENSITY_TAU_2004)
    | bcr_ratio_1995_2004.ge(INTENSITY_TAU_2004)
)

# ---- revised two-line update type ----
update_type_1995_2004 = np.full(len(df_all_9504), "out_of_scope", dtype=object)

update_type_1995_2004[
    scope_1995_2004 & (~lu_changed_1995_2004) & (~intensity_changed_1995_2004)
] = "none"

update_type_1995_2004[
    scope_1995_2004 & lu_changed_1995_2004
] = "transform"

update_type_1995_2004[
    scope_1995_2004 & (~lu_changed_1995_2004) & intensity_changed_1995_2004
] = "renewal"

df_all_9504["update_type_1995_2004"] = update_type_1995_2004
df_all_9504["updated_1995_2004"] = df_all_9504["update_type_1995_2004"].isin(["transform", "renewal"]).astype(int)
df_all_9504["trainable_1995_2004"] = df_all_9504["scope_1995_2004"].astype(int)

# 兼容旧变量名：14.13 或旧代码如果仍引用 updated_flag_9504，也能继续运行。
updated_flag_9504 = df_all_9504["updated_1995_2004"].astype(int).values

print()
print("===== 1995 -> 2004 Revised two-line label summary =====")
print(f"N(all) = {N_9504}")
print("Scope cells:", int(df_all_9504["scope_1995_2004"].sum()))
print("Valid intensity cells:", int(df_all_9504["valid_1995_2004"].sum()))
print("labeled_mask_np_9504 2004 six-lineage:", int(labeled_mask_np_9504.sum()))
print("trainable_1995_2004 scope:", int(df_all_9504["trainable_1995_2004"].sum()))
print("updated count within scope:", int(df_all_9504.loc[df_all_9504["scope_1995_2004"].eq(1), "updated_1995_2004"].sum()))

print()
print("[Update type counts]")
print(df_all_9504["update_type_1995_2004"].value_counts(dropna=False))

print()
print("[Updated binary counts, scope only]")
print(df_all_9504.loc[
    df_all_9504["scope_1995_2004"].eq(1),
    "updated_1995_2004"
].value_counts(dropna=False))

# %% [markdown]
# ## 14.7) Build X(all nodes) and y (missing=-1) for 1995 -> 2004

# %%
# 原始代码单元格索引：63
# ============================================================
# 14.7) Build X(all nodes) and y (missing=-1) for 1995 -> 2004
#   - X uses 1995 only; y is 2004
# Output: X_9504, y_land_9504, y_bcr_9504, y_h_9504, cls_to_id_9504
# ============================================================

def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# 1995 LU one-hot（含缺失）
X_parts.append(onehot(df_all_9504["LU_1995"], "LU1995"))

# 1995 GHSL numeric
num_cols = [f"BCR_1995", f"FAR_1995", f"Hmean_1995"]
X_parts.append(df_all_9504[num_cols].astype(np.float32))

X_9504 = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y: 2004 六类（缺失=-1）
cats_2004 = df_all_9504["LU_2004"].astype("category")
valid_classes_2004 = [c for c in cats_2004.cat.categories if c != "缺失"]
cls_to_id_9504 = {k:i for i,k in enumerate(valid_classes_2004)}
id_to_cls_9504 = {v:k for k,v in cls_to_id_9504.items()}

y_land_9504 = df_all_9504["LU_2004"].map(lambda x: cls_to_id_9504.get(x, -1)).astype(int).values
y_bcr_9504  = df_all_9504["BCR_2004"].astype(np.float32).values
y_h_9504    = df_all_9504["Hmean_2004"].astype(np.float32).values

assert X_9504.shape[0] == len(df_all_9504) == len(y_land_9504)

print("[14.7] X_9504:", X_9504.shape, "| classes:", len(cls_to_id_9504), "| labeled y:", int((y_land_9504>=0).sum()))

# %% [markdown]
# ## 14.8) Neighborhood LU composition (1995; Missing excluded)

# %%
# 原始代码单元格索引：65
# ============================================================
# 14.8) Neighborhood LU composition (1995; Missing excluded)
# Output: X_9504 adds nbr1995_cnt_*, nbr1995_prp_*
# ============================================================

REF_YEAR = 1995

minx, miny, maxx, maxy = grid_clipped_9504.total_bounds
cell_size = float(res)

cent = grid_clipped_9504.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped_9504["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_9504["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all_9504["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

cats = df_all_9504[f"LU_{REF_YEAR}"].astype("category")
cats_list = [c for c in cats.cat.categories if c != "缺失"]
cls2id = {k:i for i,k in enumerate(cats_list)}
K = len(cls2id)

lab = df_all_9504[f"LU_{REF_YEAR}"].map(lambda x: cls2id.get(x, -1)).astype(int).values

hist_counts = np.zeros((len(df_all_9504), K), dtype=np.float32)

for i, cid in enumerate(cid_order):
    r, c = cid_to_rc[cid]
    for dr, dc in DIRS:
        nbr = pos_map.get((r + dr, c + dc))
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

hist_cols_cnt = [f"nbr{REF_YEAR}_cnt_{name}" for name in cats_list]
hist_cols_prp = [f"nbr{REF_YEAR}_prp_{name}" for name in cats_list]

X_nbr = pd.DataFrame(
    np.hstack([hist_counts, hist_props]),
    columns=hist_cols_cnt + hist_cols_prp
).astype(np.float32)

X_9504 = pd.concat([X_9504, X_nbr], axis=1).fillna(0.0).astype(np.float32)
print("[14.8] X_9504 after neighborhood:", X_9504.shape)

# %% [markdown]
# ## 14.9) Space syntax mapping (1995 gpkg -> grid)

# %%
# 原始代码单元格索引：67
# ============================================================
# 14.9) Space syntax mapping (1995 gpkg -> grid)
# Output: X_9504 adds syntax cols *_1995
# ============================================================

REF_YEAR = 1995
aoicrs = grid_clipped_9504.crs

def syntax_from_gpkg_for_year_9504(year):
    path = SYNTAX_GPKG.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[14.9][Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all_9504["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs, allow_override=True)
    elif str(ss.crs) != str(aoicrs):
        ss = ss.to_crs(aoicrs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all_9504["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry":
            continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all_9504["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped_9504[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped_9504[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all_9504["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all_9504["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

print("[14.9] map syntax:", REF_YEAR)
xs = syntax_from_gpkg_for_year_9504(REF_YEAR)
X_9504 = pd.concat([X_9504, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1).fillna(0.0).astype(np.float32)
print("[14.9] X_9504 after syntax:", X_9504.shape)

# %% [markdown]
# ## 14.10) Distance features (1995): dist_trans/dist_public + dist_center

# %%
# 原始代码单元格索引：69
# ============================================================
# 14.10) Distance features (1995): dist_trans/dist_public + dist_center
# Output: X_9504 adds dist_trans_1995, dist_public_1995, dist_center
# ============================================================

from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEAR = 1995

def to_points(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped_9504.crs)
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

# all-node centroids (aligned with df_all_9504 order)
centroids = grid_clipped_9504.geometry.centroid
cid_to_cent = dict(zip(grid_clipped_9504["cell_id"].values, centroids.values))
C = np.array([cid_to_cent[cid] for cid in df_all_9504["cell_id"].values])
cent_arr = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

full = gdfs_full_unified_9504[REF_YEAR]
trans = full[full["NEW_LU"]=="基础设施类"].copy()
pub   = full[full["NEW_LU"]=="公服设施类"].copy()

trans_points = to_points(trans.to_crs(grid_clipped_9504.crs))
pub_points   = to_points(pub.to_crs(grid_clipped_9504.crs))

dist_trans = nearest_dist_matrix(cent_arr, trans_points)
dist_pub   = nearest_dist_matrix(cent_arr, pub_points)

X_9504 = pd.concat([X_9504, pd.DataFrame({
    f"dist_trans_{REF_YEAR}": dist_trans,
    f"dist_public_{REF_YEAR}": dist_pub
}).astype(np.float32)], axis=1)

# fixed city center (same as your previous)
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped_9504.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)

X_9504 = pd.concat([X_9504, pd.DataFrame({"dist_center": dist_center}).astype(np.float32)], axis=1)
X_9504 = X_9504.fillna(0.0).astype(np.float32)

print("[14.10] X_9504 after distances:", X_9504.shape)

# %% [markdown]
# ## 14.11 X whitelist cleaning（95→04 版）

# %%
# 原始代码单元格索引：71
# ============================================================
# 14.11) X whitelist cleaning (all nodes) -- 1995->2004 version
# Output: X_9504 cleaned
# ============================================================

import pandas as pd
import numpy as np

# NOTE:
# - syntax fields depend on your spacesyntax1995.gpkg actual column names
# - LU one-hot prefix is LU1995_
# - neighbor features are nbr1995_cnt_*
# - distances are dist_trans_1995, dist_public_1995, dist_center
# - numeric inputs are BCR_1995, FAR_1995, Hmean_1995

KEEP_X_COLS_9504 = [
    # syntax 1995 (按你 spacesyntax1995 字段实际名字写；若缺失会在 missing 里提示)
    'Int_1995','Int1000_1995','Int2000_1995','Int500_1995',
    'NACH_1995','NACH500_1995','NACH1000_1995','NACH2000_1995',
    'NAIN_1995','NAIN500_1995','NAIN1000_1995','NAIN2000_1995',

    # distances
    'dist_trans_1995','dist_public_1995','dist_center',

    # LU one-hot（含缺失）
    'LU1995_公共空间类','LU1995_公服设施类','LU1995_商业类','LU1995_基础设施类','LU1995_居住类','LU1995_工业类','LU1995_缺失',

    # numeric inputs (1995)
    'BCR_1995','FAR_1995','Hmean_1995',

    # nbr cnt only (1995) ——如要保留 prp，可把 prp_ 列也加进来
    'nbr1995_cnt_公共空间类','nbr1995_cnt_公服设施类','nbr1995_cnt_商业类',
    'nbr1995_cnt_基础设施类','nbr1995_cnt_居住类','nbr1995_cnt_工业类',
]

X_9504 = X_9504.copy()
X_9504.columns = X_9504.columns.map(str)
X_9504 = X_9504.loc[:, ~pd.Index(X_9504.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS_9504 if c in X_9504.columns]
missing = [c for c in KEEP_X_COLS_9504 if c not in X_9504.columns]

print(f"[14.11][X-Clean] before={X_9504.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("缺失白名单列（常见原因：spacesyntax 字段名不一致，或 one-hot 类别名不同）：")
    for c in missing[:200]:
        print(" -", c)

X_9504 = X_9504.loc[:, present].fillna(0.0).astype(np.float32)
assert X_9504.shape[0] == len(df_all_9504)
print("[14.11][X-Clean] final X_9504:", X_9504.shape)

# %% [markdown]
# ## 14.12 GNN multi-task（95→04；监督在 trainable pool）

# %%
# 原始代码单元格索引：73
# ============================================================
# 14.12) GNN multi-task (all nodes graph; supervise on TRAINABLE pool only)
#   - 1995 -> 2004
# Output: data_9504, train_mask_9504/test_mask_9504, trained model_9504, scaler_9504
# ============================================================

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler

USE_EDGE_WEIGHTS_9504 = True
ALPHA_9504 = 1.5
BETA_BCR_9504 = 0.3
BETA_H_9504 = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 14.12.1 Build adjacency graph (all nodes) ----------
minx, miny, maxx, maxy = grid_clipped_9504.total_bounds
cell_size = float(res)

cent = grid_clipped_9504.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped_9504["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_9504["cell_id"].tolist())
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
        w = (1.0 / dist) if USE_EDGE_WEIGHTS_9504 else 1.0
        weights.append(w)

edges = np.array(edges, dtype=np.int64).T
edge_weight = np.array(weights, dtype=np.float32)

cid_order = df_all_9504["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all_9504)
assert X_9504.shape[0] == N

# ---------- 14.12.2 Assemble data ----------
x = torch.tensor(X_9504.values, dtype=torch.float32)
y_cls = torch.tensor(y_land_9504, dtype=torch.long)                   # 缺失=-1（但 masks 里不会含 -1）
y_bcr = torch.tensor(y_bcr_9504, dtype=torch.float32).unsqueeze(1)
y_h   = torch.tensor(y_h_9504, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag_9504, dtype=torch.long)

data_9504 = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
data_9504.y_cls = y_cls
data_9504.y_bcr = y_bcr
data_9504.y_h   = y_h
data_9504.updated = updated_tensor

# ---------- 14.12.3 train/test split on TRAINABLE only (robust + stratify by updated) ----------
rng = np.random.default_rng(42)

pool = (df_all_9504["trainable_1995_2004"].values == 1)
idx_all = np.where(pool)[0]
upd_sub = updated_flag_9504[idx_all]

idx_tr, idx_te = [], []
for g in [0, 1]:
    grp = idx_all[upd_sub == g]
    grp_perm = rng.permutation(grp)
    n_te = int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask_9504 = torch.zeros(N, dtype=torch.bool)
test_mask_9504  = torch.zeros(N, dtype=torch.bool)
train_mask_9504[idx_tr] = True
test_mask_9504[idx_te]  = True

data_9504.train_mask = train_mask_9504
data_9504.test_mask  = test_mask_9504

print(f"[14.12][Split-Trainable] N(all)={N} | pool={len(idx_all)} | Train={train_mask_9504.sum().item()} | Test={test_mask_9504.sum().item()}")
print("  updated ratio in pool:", float(updated_flag_9504[idx_all].mean()) if len(idx_all) else None)

# ---------- 14.12.4 feature scaling: one-hot not scaled ----------
binary_cols = [c for c in X_9504.columns if c.startswith(("LU1995_",))]
cont_cols = [c for c in X_9504.columns if c not in set(binary_cols)]

scaler_9504 = StandardScaler()
scaler_9504.fit(X_9504.loc[idx_tr, cont_cols])

X_scaled = X_9504.copy()
X_scaled.loc[:, cont_cols] = scaler_9504.transform(X_9504[cont_cols])
X_9504 = X_scaled.astype(np.float32)

data_9504.x = torch.tensor(X_9504.values, dtype=torch.float32)

print(f"[14.12][Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---------- 14.12.5 class weights on train ----------
y_train_np = y_land_9504[idx_tr]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id_9504))
inv = 1.0 / (np.sqrt(cls_counts) + 1e-6)
inv = inv / np.mean(inv)
cls_weights = torch.tensor(inv, dtype=torch.float32)

def focal_loss(logits, targets, class_weight=None, gamma=1.8):
    log_prob = F.log_softmax(logits, dim=1)
    prob = torch.exp(log_prob)
    pt = prob[range(len(targets)), targets]
    fl = -(1 - pt) ** gamma * log_prob[range(len(targets)), targets]
    if class_weight is not None:
        fl = fl * class_weight[targets]
    return fl.mean()

# ---------- 14.12.6 model ----------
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

model_9504 = MultiTaskGCN(data_9504.x.shape[1], hid=128, num_classes=len(cls_to_id_9504)).to(device)
opt = torch.optim.Adam(model_9504.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss = torch.nn.MSELoss()

data_9504 = data_9504.to(device)
cls_weights = cls_weights.to(device)

@torch.no_grad()
def eval_groups_9504():
    model_9504.eval()
    logits, bcr, hh, _ = model_9504(data_9504.x, data_9504.edge_index, data_9504.edge_weight)

    test_ids = torch.where(data_9504.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data_9504.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()

    mse_b = mse_loss(bcr[test_ids], data_9504.y_bcr[test_ids]).item()
    mse_h = mse_loss(hh[test_ids], data_9504.y_h[test_ids]).item()

    upd_mask = data_9504.updated[test_ids] == 1
    nup_mask = data_9504.updated[test_ids] == 0

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data_9504.y_cls[idx]
        return (p == t).float().mean().item()

    return acc_all, mse_b, mse_h, acc(upd_mask), acc(nup_mask)

best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model_9504.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model_9504(data_9504.x, data_9504.edge_index, data_9504.edge_weight)

    fl = focal_loss(logits[data_9504.train_mask], data_9504.y_cls[data_9504.train_mask], class_weight=cls_weights)
    loss_b = mse_loss(bcr[data_9504.train_mask], data_9504.y_bcr[data_9504.train_mask])
    loss_h = mse_loss(hh[data_9504.train_mask],  data_9504.y_h[data_9504.train_mask])

    loss = ALPHA_9504*fl + BETA_BCR_9504*loss_b + BETA_H_9504*loss_h
    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups_9504()
        HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
        print(f"[14.12] Ep{epoch:03d} loss={loss:.4f} acc={acc_all:.3f} upd={acc_upd:.3f} nup={acc_nup:.3f} HM={HM:.3f}")
        if HM > best["score"]:
            best["score"] = HM
            best["state"] = {k: v.cpu().clone() for k, v in model_9504.state_dict().items()}

model_9504.load_state_dict(best["state"])
acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups_9504()
HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)

print("\n===== [14.12] Best HM (95->04) =====")
print(f"Acc={acc_all:.3f} | upd={acc_upd:.3f} | nup={acc_nup:.3f} | HM={HM:.3f}")

# %% [markdown]
# ## 14.13 更新潜力 XGBoost（trainable pool only）

# %%
# 原始代码单元格索引：75
# ============================================================
# 14.13 1995 -> 2004 Update-potential binary model
# Input: GNN embedding h + cleaned tabular features X_9504
# Target: updated_1995_2004 = transform or renewal
# Scope: 六大类 -> 六大类 only
#
# 适配旧的一年份 MultiTaskGCN:
#   forward(x, edge_index, edge_weight) -> ..., h
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1413 = ["data_9504", "df_all_9504", "X_9504"]
missing_1413 = [k for k in need_1413 if k not in globals()]
if missing_1413:
    raise RuntimeError(f"[14.13] Missing required vars: {missing_1413}")

# ---- pick GNN model object ----
if "model_9504" in globals():
    MODEL_OBJ_9504 = model_9504
elif "model" in globals():
    MODEL_OBJ_9504 = model
else:
    raise RuntimeError("[14.13] Missing GNN model: expected model_9504 or model.")

MODEL_OBJ_9504.eval()

# ---- get GNN embeddings from old model interface ----
with torch.no_grad():
    if hasattr(data_9504, "edge_weight") and data_9504.edge_weight is not None:
        out_9504 = MODEL_OBJ_9504(
            data_9504.x,
            data_9504.edge_index,
            data_9504.edge_weight,
        )
    else:
        # fallback，正常不会走到这里；只是为了防止某些旧段没挂 edge_weight
        out_9504 = MODEL_OBJ_9504(
            data_9504.x,
            data_9504.edge_index,
            None,
        )

    # 旧 MultiTaskGCN 通常返回：logits, bcr, hmean, h
    if isinstance(out_9504, (tuple, list)):
        h_9504 = out_9504[-1].detach().cpu().numpy().astype(np.float32)
    elif hasattr(MODEL_OBJ_9504, "embedding"):
        h_9504 = MODEL_OBJ_9504.embedding.detach().cpu().numpy().astype(np.float32)
    else:
        raise RuntimeError("[14.13] Cannot extract embedding h from model output.")

# ---- build Z = [h || X] ----
X_9504 = X_9504.copy()
X_9504.columns = X_9504.columns.map(str)
X_9504 = X_9504.loc[:, ~pd.Index(X_9504.columns).duplicated(keep="last")].copy()

X_np_9504 = X_9504.values.astype(np.float32)

if h_9504.shape[0] != X_np_9504.shape[0]:
    raise RuntimeError(
        f"[14.13] Embedding rows != X rows: h={h_9504.shape}, X={X_np_9504.shape}"
    )

Z_full_2004 = np.hstack([h_9504, X_np_9504]).astype(np.float32)
Z_full_2004 = np.nan_to_num(Z_full_2004, nan=0.0, posinf=0.0, neginf=0.0)

emb_names_9504 = [f"emb_{i}" for i in range(h_9504.shape[1])]
feat_names_2004 = emb_names_9504 + list(X_9504.columns)

# compatibility names for later SHAP cells
feat_names = feat_names_2004
Z_9504 = Z_full_2004
feat_names_9504 = feat_names_2004

# ---- train / test index from data masks ----
if hasattr(data_9504, "train_mask") and hasattr(data_9504, "test_mask"):
    train_mask_np_9504 = data_9504.train_mask.detach().cpu().numpy().astype(bool)
    test_mask_np_9504 = data_9504.test_mask.detach().cpu().numpy().astype(bool)
else:
    raise RuntimeError("[14.13] data_9504 missing train_mask / test_mask.")

idx_tr_9504_arr = np.where(train_mask_np_9504)[0]
idx_te_9504_arr = np.where(test_mask_np_9504)[0]

# compatibility names
idx_tr_9504 = idx_tr_9504_arr
idx_te_9504 = idx_te_9504_arr

scope_arr_2004 = df_all_9504["scope_1995_2004"].fillna(0).astype(int).values.astype(bool)

idx_tr_scope_2004 = idx_tr_9504_arr[scope_arr_2004[idx_tr_9504_arr]]
idx_te_scope_2004 = idx_te_9504_arr[scope_arr_2004[idx_te_9504_arr]]

y_update_2004 = df_all_9504["updated_1995_2004"].fillna(0).astype(int).values

Z_tr_update_2004 = Z_full_2004[idx_tr_scope_2004]
Z_te_update_2004 = Z_full_2004[idx_te_scope_2004]

y_tr_update_2004 = y_update_2004[idx_tr_scope_2004]
y_te_update_2004 = y_update_2004[idx_te_scope_2004]

print("[14.13] Z_full_2004:", Z_full_2004.shape)
print("[14.13] Scope train:", len(idx_tr_scope_2004), "| Scope test:", len(idx_te_scope_2004))
print("[14.13] y_train updated ratio:", float(y_tr_update_2004.mean()) if len(y_tr_update_2004) else None)

if len(np.unique(y_tr_update_2004)) < 2:
    raise RuntimeError(
        "[14.13] Update-potential training set has only one class. "
        "Please check scope/update labels in 14.6."
    )

# ---- class-balanced sample weight ----
pos_ratio_2004 = float(y_tr_update_2004.mean())
w_pos_2004 = 0.5 / max(pos_ratio_2004, 1e-6)
w_neg_2004 = 0.5 / max(1.0 - pos_ratio_2004, 1e-6)
sample_weight_2004 = np.where(
    y_tr_update_2004 == 1,
    w_pos_2004,
    w_neg_2004,
).astype(np.float32)

# ---- train update-potential model ----
xgb_potential_2004 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

xgb_potential_2004.fit(
    Z_tr_update_2004,
    y_tr_update_2004,
    sample_weight=sample_weight_2004,
    eval_set=[(Z_te_update_2004, y_te_update_2004)],
    verbose=False,
)

potential_prob_2004_test = xgb_potential_2004.predict_proba(Z_te_update_2004)[:, 1]
potential_pred_2004_test = (potential_prob_2004_test >= UPDATE_TAU_2004).astype(int)

potential_prob_2004_full = xgb_potential_2004.predict_proba(Z_full_2004)[:, 1]
potential_pred_2004_full = (potential_prob_2004_full >= UPDATE_TAU_2004).astype(int)

acc_2004 = accuracy_score(y_te_update_2004, potential_pred_2004_test)
auc_2004 = (
    roc_auc_score(y_te_update_2004, potential_prob_2004_test)
    if len(np.unique(y_te_update_2004)) > 1
    else float("nan")
)

print()
print("===== 1995 -> 2004 Update-potential model =====")
print("Update threshold:", UPDATE_TAU_2004)
print("Accuracy:", round(acc_2004, 4))
print("AUC:", round(auc_2004, 4) if np.isfinite(auc_2004) else "nan")
print()
print(classification_report(
    y_te_update_2004,
    potential_pred_2004_test,
    target_names=["not_updated", "updated"],
    digits=4,
    zero_division=0,
))
print(confusion_matrix(y_te_update_2004, potential_pred_2004_test))

# ---- save model ----
model_dir_2004 = os.path.join(DATA_DIR, "Models_2004")
os.makedirs(model_dir_2004, exist_ok=True)

potential_model_path_2004 = os.path.join(
    model_dir_2004,
    "xgb_potential_2004_revised_two_line_scope.json",
)
xgb_potential_2004.save_model(potential_model_path_2004)
print("Saved:", potential_model_path_2004)

# compatibility names for later cells
xgb_potential = xgb_potential_2004
xgb_potential_9504 = xgb_potential_2004

# %% [markdown]
# ## 14.14 Z=[h||X] + 多分类头（early stopping）+ Two-stage gating（含 Top-K）

# %%
# 原始代码单元格索引：77
# ============================================================
# 14.14 1995 -> 2004 Transform-only target LU classifier
# Train only on true transform cells in scope.
#
# 适配旧一年份代码：
#   df_all_9504["LU_2004"] 是中文类别
#   cls_to_id_9504: 中文类别 -> global class id
# ============================================================

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1414 = [
    "df_all_9504",
    "Z_full_2004",
    "idx_tr_9504_arr",
    "idx_te_9504_arr",
    "cls_to_id_9504",
]
missing_1414 = [k for k in need_1414 if k not in globals()]
if missing_1414:
    raise RuntimeError(f"[14.14] Missing required vars: {missing_1414}")

# ---- id maps ----
id_to_cls_9504 = {v: k for k, v in cls_to_id_9504.items()}

# y target: 2004 LU as global numeric id
y_lu_global_2004 = df_all_9504["LU_2004"].map(
    lambda x: cls_to_id_9504.get(x, -1)
).astype(int).values

base_lu_global_2004_for_train = df_all_9504["LU_1995"].map(
    lambda x: cls_to_id_9504.get(x, -1)
).astype(int).values

# ---- true transform cells in scope ----
transform_mask_full_2004 = (
    df_all_9504["scope_1995_2004"].eq(1)
    & df_all_9504["update_type_1995_2004"].eq("transform")
    & (y_lu_global_2004 >= 0)
).values

transform_train_idx_2004 = idx_tr_9504_arr[
    transform_mask_full_2004[idx_tr_9504_arr]
]

transform_test_idx_2004 = idx_te_9504_arr[
    transform_mask_full_2004[idx_te_9504_arr]
]

if len(transform_train_idx_2004) == 0:
    raise RuntimeError("[14.14] No transform cells in training set. Please check 14.6 labels and train split.")

# ---- local class mapping for XGBoost ----
global_classes_2004 = np.sort(np.unique(y_lu_global_2004[transform_train_idx_2004]))

local_to_global_2004 = {i: int(g) for i, g in enumerate(global_classes_2004)}
global_to_local_2004 = {int(g): i for i, g in local_to_global_2004.items()}
num_local_classes_2004 = len(local_to_global_2004)

y_tr_transform_global_2004 = y_lu_global_2004[transform_train_idx_2004]
y_te_transform_global_2004 = y_lu_global_2004[transform_test_idx_2004]

y_tr_transform_local_2004 = np.array(
    [global_to_local_2004[int(v)] for v in y_tr_transform_global_2004],
    dtype=int
)

test_known_mask_2004 = np.array(
    [int(v) in global_to_local_2004 for v in y_te_transform_global_2004],
    dtype=bool
)

Z_tr_transform_2004 = Z_full_2004[transform_train_idx_2004]
Z_te_transform_2004 = Z_full_2004[transform_test_idx_2004]

print("===== 1995 -> 2004 Transform-only LU classifier =====")
print("Transform train cells:", len(transform_train_idx_2004))
print("Transform test cells:", len(transform_test_idx_2004))
print("Global classes in train:", global_classes_2004)
print("Local -> global:", local_to_global_2004)
print("Local class names:", {k: id_to_cls_9504.get(v, str(v)) for k, v in local_to_global_2004.items()})
print()

if num_local_classes_2004 < 2:
    raise RuntimeError(
        "[14.14] Transform-only classifier has fewer than 2 target classes in training set. "
        "This stage cannot train a multiclass XGBoost model."
    )

clf_transform_2004 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="multi:softprob",
    num_class=num_local_classes_2004,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

clf_transform_2004.fit(Z_tr_transform_2004, y_tr_transform_local_2004)

pred_transform_local_2004_test = clf_transform_2004.predict(Z_te_transform_2004).astype(int)
pred_transform_global_2004_test = np.array(
    [local_to_global_2004[int(v)] for v in pred_transform_local_2004_test],
    dtype=int
)

if len(transform_test_idx_2004) > 0 and test_known_mask_2004.sum() > 0:
    print("[Transform target-LU accuracy, known classes only]")
    print(round(accuracy_score(
        y_te_transform_global_2004[test_known_mask_2004],
        pred_transform_global_2004_test[test_known_mask_2004],
    ), 4))
    print()

    label_names_2004 = [
        id_to_cls_9504.get(int(g), str(g))
        for g in global_classes_2004
    ]

    print(classification_report(
        y_te_transform_global_2004[test_known_mask_2004],
        pred_transform_global_2004_test[test_known_mask_2004],
        labels=list(global_classes_2004),
        target_names=label_names_2004,
        digits=4,
        zero_division=0,
    ))

    cm_transform_2004 = confusion_matrix(
        y_te_transform_global_2004[test_known_mask_2004],
        pred_transform_global_2004_test[test_known_mask_2004],
        labels=list(global_classes_2004),
    )

    print(pd.DataFrame(
        cm_transform_2004,
        index=[f"True_{n}" for n in label_names_2004],
        columns=[f"Pred_{n}" for n in label_names_2004],
    ))
else:
    print("No known-class transform cells in test set.")

# compatibility names for following cells
clf2_skl_2004 = clf_transform_2004
clf2_skl_upd_2004 = clf_transform_2004
clf2_skl = clf_transform_2004
clf2_skl_upd = clf_transform_2004

Z_tr = Z_tr_transform_2004
Z_te = Z_te_transform_2004

# %% [markdown]
# ## 14.15 FAR 回归头（预测 2004 FAR）

# %%
# 原始代码单元格索引：79
# ============================================================
# 14.15 1995 -> 2004 FAR / BCR regressors
# Train on scope train cells.
# Predict final FAR_2004 / BCR_2004 for all cells.
#
# 兼容旧 sklearn:
#   不使用 mean_squared_error(..., squared=False)
#   手动 sqrt(MSE) 计算 RMSE
# ============================================================

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

need_1415 = [
    "df_all_9504",
    "Z_full_2004",
    "idx_tr_scope_2004",
    "idx_te_scope_2004",
    "model_dir_2004",
]
missing_1415 = [k for k in need_1415 if k not in globals()]
if missing_1415:
    raise RuntimeError(f"[14.15] Missing required vars: {missing_1415}")

reg_train_idx_2004 = idx_tr_scope_2004
reg_test_idx_2004 = idx_te_scope_2004

y_far_2004 = df_all_9504["FAR_2004"].astype(float).values
y_bcr_2004 = df_all_9504["BCR_2004"].astype(float).values

valid_far_train_2004 = np.isfinite(y_far_2004[reg_train_idx_2004])
valid_far_test_2004 = np.isfinite(y_far_2004[reg_test_idx_2004])

valid_bcr_train_2004 = np.isfinite(y_bcr_2004[reg_train_idx_2004])
valid_bcr_test_2004 = np.isfinite(y_bcr_2004[reg_test_idx_2004])

if valid_far_train_2004.sum() == 0:
    raise RuntimeError("[14.15] No valid FAR training samples.")
if valid_bcr_train_2004.sum() == 0:
    raise RuntimeError("[14.15] No valid BCR training samples.")

far_reg_2004 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

bcr_reg_2004 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

far_reg_2004.fit(
    Z_full_2004[reg_train_idx_2004[valid_far_train_2004]],
    y_far_2004[reg_train_idx_2004[valid_far_train_2004]],
)

bcr_reg_2004.fit(
    Z_full_2004[reg_train_idx_2004[valid_bcr_train_2004]],
    y_bcr_2004[reg_train_idx_2004[valid_bcr_train_2004]],
)

far_pred_2004_full = far_reg_2004.predict(Z_full_2004)
bcr_pred_2004_full = bcr_reg_2004.predict(Z_full_2004)

far_pred_2004_full = np.clip(far_pred_2004_full, 0, None)
bcr_pred_2004_full = np.clip(bcr_pred_2004_full, 0, None)

far_pred_2004_test = far_pred_2004_full[reg_test_idx_2004]
bcr_pred_2004_test = bcr_pred_2004_full[reg_test_idx_2004]

def _rmse_compat(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

print("===== 1995 -> 2004 FAR / BCR regression =====")

print("[FAR, scope test only]")
if valid_far_test_2004.sum() > 0:
    y_far_true_test_2004 = y_far_2004[reg_test_idx_2004[valid_far_test_2004]]
    y_far_pred_test_2004 = far_pred_2004_test[valid_far_test_2004]

    print("MAE :", mean_absolute_error(y_far_true_test_2004, y_far_pred_test_2004))
    print("RMSE:", _rmse_compat(y_far_true_test_2004, y_far_pred_test_2004))
    print("R2  :", r2_score(y_far_true_test_2004, y_far_pred_test_2004))
else:
    print("No valid FAR test samples.")

print()
print("[BCR, scope test only]")
if valid_bcr_test_2004.sum() > 0:
    y_bcr_true_test_2004 = y_bcr_2004[reg_test_idx_2004[valid_bcr_test_2004]]
    y_bcr_pred_test_2004 = bcr_pred_2004_test[valid_bcr_test_2004]

    print("MAE :", mean_absolute_error(y_bcr_true_test_2004, y_bcr_pred_test_2004))
    print("RMSE:", _rmse_compat(y_bcr_true_test_2004, y_bcr_pred_test_2004))
    print("R2  :", r2_score(y_bcr_true_test_2004, y_bcr_pred_test_2004))
else:
    print("No valid BCR test samples.")

far_model_path_2004 = os.path.join(
    model_dir_2004,
    "xgb_far_2004_revised_two_line_scope.json",
)
bcr_model_path_2004 = os.path.join(
    model_dir_2004,
    "xgb_bcr_2004_revised_two_line_scope.json",
)

far_reg_2004.save_model(far_model_path_2004)
bcr_reg_2004.save_model(bcr_model_path_2004)

print()
print("Saved:", far_model_path_2004)
print("Saved:", bcr_model_path_2004)

# %% [markdown]
# ## 14.16 1995 -> 2004 Revised two-line final inference

# %%
# 原始代码单元格索引：81
# ============================================================
# 14.16 1995 -> 2004 Revised two-line final inference
# Logic:
#   1. update potential gate selects possible updated cells
#   2. transform-only LU classifier predicts target LU
#   3. if predicted LU != base LU -> transform
#   4. if predicted LU == base LU and predicted FAR/BCR changed -> renewal
#   5. otherwise none
#   6. out-of-scope remains out_of_scope
#
# 适配旧一年份代码：
#   LU_1995 / LU_2004 是中文类别，不能 astype(int)
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

need_14155 = [
    "df_all_9504",
    "Z_full_2004",
    "xgb_potential_2004",
    "clf_transform_2004",
    "local_to_global_2004",
    "cls_to_id_9504",
    "id_to_cls_9504",
    "far_pred_2004_full",
    "bcr_pred_2004_full",
    "idx_te_scope_2004",
]
missing_14155 = [k for k in need_14155 if k not in globals()]
if missing_14155:
    raise RuntimeError(f"[14.15.5] Missing required vars: {missing_14155}")

pred_df_all_2004 = df_all_9504.copy()

# ---- LU text/id mapping ----
base_lu_name_2004 = pred_df_all_2004["LU_1995"].astype(str).values
true_lu_name_2004 = pred_df_all_2004["LU_2004"].astype(str).values

base_lu_global_2004 = pred_df_all_2004["LU_1995"].map(
    lambda x: cls_to_id_9504.get(x, -1)
).astype(int).values

true_lu_global_2004 = pred_df_all_2004["LU_2004"].map(
    lambda x: cls_to_id_9504.get(x, -1)
).astype(int).values

scope_full_2004 = pred_df_all_2004["scope_1995_2004"].fillna(0).astype(int).values.astype(bool)

# ---- update gate ----
potential_prob_2004_full = xgb_potential_2004.predict_proba(Z_full_2004)[:, 1]
potential_gate_2004_full = potential_prob_2004_full >= UPDATE_TAU_2004

# ---- transform LU prediction ----
pred_transform_local_2004_full = clf_transform_2004.predict(Z_full_2004).astype(int)

pred_transform_global_2004_full = np.array(
    [local_to_global_2004[int(v)] for v in pred_transform_local_2004_full],
    dtype=int,
)

pred_transform_name_2004_full = np.array(
    [id_to_cls_9504.get(int(v), "缺失") for v in pred_transform_global_2004_full],
    dtype=object,
)

# ---- intensity prediction ----
base_far_1995 = pred_df_all_2004["FAR_1995"].astype(float).values
base_bcr_1995 = pred_df_all_2004["BCR_1995"].astype(float).values

pred_far_ratio_1995_2004 = (
    np.abs(far_pred_2004_full - base_far_1995)
    / np.maximum(np.abs(base_far_1995), 1e-6)
)

pred_bcr_ratio_1995_2004 = (
    np.abs(bcr_pred_2004_full - base_bcr_1995)
    / np.maximum(np.abs(base_bcr_1995), 1e-6)
)

pred_intensity_changed_1995_2004 = (
    (pred_far_ratio_1995_2004 >= INTENSITY_TAU_2004)
    | (pred_bcr_ratio_1995_2004 >= INTENSITY_TAU_2004)
)

# ---- final rule ----
pred_update_type_1995_2004 = np.full(len(pred_df_all_2004), "out_of_scope", dtype=object)

pred_lu_global_2004 = base_lu_global_2004.copy()
pred_lu_name_2004 = base_lu_name_2004.copy().astype(object)

in_scope_selected_2004 = scope_full_2004 & potential_gate_2004_full

# transform: selected + predicted target LU differs from base LU
pred_is_transform_2004 = (
    in_scope_selected_2004
    & (pred_transform_name_2004_full != base_lu_name_2004)
)

# renewal: selected + predicted target LU inherits base LU + FAR/BCR changed
pred_is_renewal_2004 = (
    in_scope_selected_2004
    & (pred_transform_name_2004_full == base_lu_name_2004)
    & pred_intensity_changed_1995_2004
)

pred_is_none_2004 = (
    scope_full_2004
    & (~pred_is_transform_2004)
    & (~pred_is_renewal_2004)
)

pred_update_type_1995_2004[pred_is_none_2004] = "none"
pred_update_type_1995_2004[pred_is_transform_2004] = "transform"
pred_update_type_1995_2004[pred_is_renewal_2004] = "renewal"

pred_lu_global_2004[pred_is_transform_2004] = pred_transform_global_2004_full[pred_is_transform_2004]
pred_lu_name_2004[pred_is_transform_2004] = pred_transform_name_2004_full[pred_is_transform_2004]

# ---- write prediction columns ----
pred_df_all_2004["potential_update_prob_1995_2004"] = potential_prob_2004_full
pred_df_all_2004["potential_update_gate_1995_2004"] = potential_gate_2004_full.astype(int)

pred_df_all_2004["pred_transform_LU_2004"] = pred_transform_global_2004_full
pred_df_all_2004["pred_transform_LU_2004_name"] = pred_transform_name_2004_full

pred_df_all_2004["pred_LU_2004"] = pred_lu_global_2004
pred_df_all_2004["pred_LU_2004_name"] = pred_lu_name_2004

pred_df_all_2004["pred_FAR_2004"] = far_pred_2004_full
pred_df_all_2004["pred_BCR_2004"] = bcr_pred_2004_full

pred_df_all_2004["pred_far_ratio_1995_2004"] = pred_far_ratio_1995_2004
pred_df_all_2004["pred_bcr_ratio_1995_2004"] = pred_bcr_ratio_1995_2004
pred_df_all_2004["pred_intensity_changed_1995_2004"] = pred_intensity_changed_1995_2004.astype(int)

pred_df_all_2004["true_update_type_1995_2004"] = pred_df_all_2004["update_type_1995_2004"]
pred_df_all_2004["pred_update_type_1995_2004"] = pred_update_type_1995_2004

pred_df_all_2004["base_LU_1995_map"] = base_lu_name_2004
pred_df_all_2004["true_LU_2004_map"] = true_lu_name_2004
pred_df_all_2004["pred_transform_LU_2004_map"] = pred_transform_name_2004_full
pred_df_all_2004["final_LU_2004_map"] = pred_lu_name_2004

# ---- scope test evaluation ----
test_scope_eval_idx_2004 = np.asarray(idx_te_scope_2004, dtype=int)

true_type_test_2004 = pred_df_all_2004.loc[
    test_scope_eval_idx_2004, "true_update_type_1995_2004"
].astype(str).values

pred_type_test_2004 = pred_df_all_2004.loc[
    test_scope_eval_idx_2004, "pred_update_type_1995_2004"
].astype(str).values

true_lu_test_2004 = true_lu_name_2004[test_scope_eval_idx_2004]
pred_lu_test_2004 = pred_lu_name_2004[test_scope_eval_idx_2004]

true_updated_test_2004 = pred_df_all_2004.loc[
    test_scope_eval_idx_2004, "updated_1995_2004"
].astype(int).values

final_updated_test_2004 = np.isin(pred_type_test_2004, ["transform", "renewal"]).astype(int)

transform_test_mask_2004 = true_type_test_2004 == "transform"
renewal_test_mask_2004 = true_type_test_2004 == "renewal"
none_test_mask_2004 = true_type_test_2004 == "none"

print("===== Suzhou 1995 -> 2004 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_full_2004.sum())} / {len(pred_df_all_2004)}")
print(f"Update threshold        = {UPDATE_TAU_2004:.2f}")
print(f"FAR/BCR change threshold= {INTENSITY_TAU_2004:.2f}")
print()

print("[LU prediction accuracy, scope test only]")
print("Overall LU Acc                  =", round(accuracy_score(true_lu_test_2004, pred_lu_test_2004), 4))

if transform_test_mask_2004.sum() > 0:
    print("Transform target-LU Acc          =", round(accuracy_score(
        true_lu_test_2004[transform_test_mask_2004],
        pred_lu_test_2004[transform_test_mask_2004],
    ), 4))
else:
    print("Transform target-LU Acc          = NA")

if renewal_test_mask_2004.sum() > 0:
    print("Renewal LU-inheritance Acc       =", round(accuracy_score(
        true_lu_test_2004[renewal_test_mask_2004],
        pred_lu_test_2004[renewal_test_mask_2004],
    ), 4), " <-- 仅作参考，不作为 Renewal 模型准确率")
else:
    print("Renewal LU-inheritance Acc       = NA  <-- 仅作参考，不作为 Renewal 模型准确率")

if none_test_mask_2004.sum() > 0:
    print("Non-updated LU-inheritance Acc   =", round(accuracy_score(
        true_lu_test_2004[none_test_mask_2004],
        pred_lu_test_2004[none_test_mask_2004],
    ), 4), " <-- 仅作参考")
else:
    print("Non-updated LU-inheritance Acc   = NA  <-- 仅作参考")

print()
print("[Updated detection, scope test only]")
print("Potential-gate Updated Acc       =", round(accuracy_score(
    true_updated_test_2004,
    potential_gate_2004_full[test_scope_eval_idx_2004].astype(int),
), 4))
print("Final-rule Updated Acc           =", round(accuracy_score(
    true_updated_test_2004,
    final_updated_test_2004,
), 4))
print("Gate positive but final none     =", int((
    potential_gate_2004_full[test_scope_eval_idx_2004]
    & (pred_type_test_2004 == "none")
).sum()))

print()
print("[Update type classification: None / Transform / Renewal, scope test only]")
labels_type_2004 = ["none", "transform", "renewal"]

print(classification_report(
    true_type_test_2004,
    pred_type_test_2004,
    labels=labels_type_2004,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0,
))

cm_2004 = confusion_matrix(
    true_type_test_2004,
    pred_type_test_2004,
    labels=labels_type_2004,
)

cm_2004_df = pd.DataFrame(
    cm_2004,
    index=["True_none", "True_transform", "True_renewal"],
    columns=["Pred_none", "Pred_transform", "Pred_renewal"],
)

print(cm_2004_df)

report_2004 = classification_report(
    true_type_test_2004,
    pred_type_test_2004,
    labels=labels_type_2004,
    target_names=["none", "transform", "renewal"],
    output_dict=True,
    zero_division=0,
)

metric_by_type_2004 = pd.DataFrame([
    {
        "type": k,
        "precision": report_2004[k]["precision"],
        "recall": report_2004[k]["recall"],
        "f1": report_2004[k]["f1-score"],
        "support": report_2004[k]["support"],
    }
    for k in ["none", "transform", "renewal"]
])

print()
print("[Metric by update type]")
print(metric_by_type_2004)

print()
print("[Test counts: true type]")
print(pd.Series(true_type_test_2004).value_counts())

print()
print("[Test counts: predicted type]")
print(pd.Series(pred_type_test_2004).value_counts())

print()
print("[Full-node predicted type counts, with out_of_scope]")
print(pred_df_all_2004["pred_update_type_1995_2004"].value_counts())

pred_df_full_2004 = pred_df_all_2004.copy()
pred_df_2004 = pred_df_all_2004.loc[test_scope_eval_idx_2004].copy()

# compatibility names
pred_df_all = pred_df_all_2004

print()
print("pred_df_2004:", pred_df_2004.shape)

# %% [markdown]
# ## 保存动作

# %%
# 原始代码单元格索引：83
# ============================================================
# SAVE GNN state (2004 round: 95->04)
# ============================================================
import os, torch

CACHE_DIR_2004 = os.path.join(DATA_DIR, "Cache_2004")
os.makedirs(CACHE_DIR_2004, exist_ok=True)
MODEL_FILE_2004 = os.path.join(CACHE_DIR_2004, "gnn_2004_state_95to04.pt")

model_pack_2004 = {
    "state_dict": model_9504.state_dict(),
    "in_dim": int(X_9504.shape[1]),
    "hid": 128,
    "num_classes": int(len(cls_to_id_9504)),
    "use_edge_weight": True,
}
torch.save(model_pack_2004, MODEL_FILE_2004)
print("[SAVE] GNN state saved to:", MODEL_FILE_2004)

# %% [markdown]
# ## 14.17 可视化

# %%
# 原始代码单元格索引：85
# ============================================================
# 14.17) Scope-limited revised two-line visualization for Suzhou 1995 -> 2004
# Research scope:
# - Only LU_1995 and LU_2004 both in six lineage classes are evaluated / visualized as update types.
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_2004 = os.path.join(DATA_DIR, "Exports_2004", "revised_two_line_2004_scope")
os.makedirs(EXPORT_DIR_2004, exist_ok=True)

need_vars = [
    "grid_clipped_9504",
    "df_all_9504",
    "pred_df_all_2004",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[14.16] Missing required variables: {missing}. Please run revised Sections 14.6-14.15.5 first.")

grid_vis_2004 = grid_clipped_9504.copy()
pred_vis_2004 = pred_df_all_2004.copy()

grid_vis_2004["cell_id"] = grid_vis_2004["cell_id"].astype(int)
df_all_9504["cell_id"] = df_all_9504["cell_id"].astype(int)
pred_vis_2004["cell_id"] = pred_vis_2004["cell_id"].astype(int)

print("[14.16 spatial sanity]")
print("grid_clipped_9504:", len(grid_vis_2004))
print("df_all_9504:", len(df_all_9504))
print("pred_df_all_2004:", len(pred_vis_2004))

grid_ids_2004 = set(grid_vis_2004["cell_id"].tolist())
df_ids_2004 = set(df_all_9504["cell_id"].tolist())
pred_ids_2004 = set(pred_vis_2004["cell_id"].tolist())

print("grid ids not in df_all_9504:", len(grid_ids_2004 - df_ids_2004))
print("grid ids not in pred_df_all_2004:", len(grid_ids_2004 - pred_ids_2004))

if len(grid_ids_2004 - df_ids_2004) > 0:
    raise RuntimeError("[14.16] grid_clipped_9504 and df_all_9504 are not aligned. Please rerun Sections 5-7.")
if len(grid_ids_2004 - pred_ids_2004) > 0:
    raise RuntimeError("[14.16] grid_clipped_9504 and pred_df_all_2004 are not aligned. Please rerun Section 14.15.5.")

def place_legend_below_2004(
    fig,
    ax,
    legend_items,
    ncol=3,
    y=-0.012,
    fontsize=11,
    bottom=0.08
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

def save_map_2004(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex_2004(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN_2004 = {
    "居住类":       rgb_to_hex_2004(255, 255, 45),
    "商业类":       rgb_to_hex_2004(255,   0,  0),
    "公服设施类":   rgb_to_hex_2004(255, 159, 127),
    "公共空间类":   rgb_to_hex_2004(  0, 255,  0),
    "基础设施类":   rgb_to_hex_2004(  0,  99, 128),
    "工业类":       rgb_to_hex_2004(187, 150, 116),
    "农林用地":     rgb_to_hex_2004(245, 248, 220),
    "村镇":         rgb_to_hex_2004(255, 211, 128),
    "水域":         rgb_to_hex_2004( 51, 142, 192),
    "预留用地":     rgb_to_hex_2004(255, 255, 255),
    "特殊用地":     rgb_to_hex_2004(133, 145,  86),
    "道路用地":     rgb_to_hex_2004(183, 183, 183),
    "缺失":         rgb_to_hex_2004(230, 230, 230),
}

CN2EN_2004 = {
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

SIX_CN_2004 = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

base_cols_2004 = [
    "cell_id",
    "LU_1995",
    "LU_2004",
    "FAR_1995",
    "BCR_1995",
    "FAR_2004",
    "BCR_2004",
    "scope_1995_2004",
    "is_scope_1995_2004",
    "updated_1995_2004",
    "update_type_1995_2004",
    "far_ratio_1995_2004",
    "bcr_ratio_1995_2004",
]
base_cols_2004 = [c for c in base_cols_2004 if c in df_all_9504.columns]

gdf_map_2004 = (
    grid_vis_2004[["cell_id", "geometry"]]
    .merge(df_all_9504[base_cols_2004], on="cell_id", how="left")
    .merge(pred_vis_2004, on="cell_id", how="left", suffixes=("", "_predtbl"))
)

for c in list(gdf_map_2004.columns):
    if c.endswith("_predtbl"):
        base_c = c.replace("_predtbl", "")
        if base_c not in gdf_map_2004.columns:
            gdf_map_2004[base_c] = gdf_map_2004[c]
        else:
            gdf_map_2004[base_c] = gdf_map_2004[base_c].combine_first(gdf_map_2004[c])
        gdf_map_2004 = gdf_map_2004.drop(columns=[c])

gdf_map_2004["scope_1995_2004"] = gdf_map_2004["scope_1995_2004"].fillna(0).astype(int)
gdf_map_2004["is_scope_1995_2004"] = gdf_map_2004["scope_1995_2004"].astype(bool)

if "true_update_type_1995_2004" not in gdf_map_2004.columns:
    gdf_map_2004["true_update_type_1995_2004"] = gdf_map_2004["update_type_1995_2004"]

gdf_map_2004["true_update_type_1995_2004"] = gdf_map_2004["true_update_type_1995_2004"].fillna("out_of_scope")
gdf_map_2004["pred_update_type_1995_2004"] = gdf_map_2004["pred_update_type_1995_2004"].fillna("out_of_scope")

gdf_map_2004["RAW_1995"] = gdf_map_2004["LU_1995"].fillna("缺失").astype(str)
gdf_map_2004["OBS_2004"] = gdf_map_2004["LU_2004"].fillna("缺失").astype(str)
gdf_map_2004["pred_LU_2004"] = gdf_map_2004["pred_LU_2004"].fillna(gdf_map_2004["RAW_1995"])

if "pred_LU_2004_name" in gdf_map_2004.columns:
    gdf_map_2004["pred_LU_2004"] = gdf_map_2004["pred_LU_2004_name"].fillna(gdf_map_2004["RAW_1995"]).astype(str)

gdf_map_2004["true_far_ratio_1995_2004"] = gdf_map_2004["far_ratio_1995_2004"]
gdf_map_2004["true_bcr_ratio_1995_2004"] = gdf_map_2004["bcr_ratio_1995_2004"]

gdf_map_2004["is_pred_transform_1995_2004"] = gdf_map_2004["pred_update_type_1995_2004"].eq("transform")
gdf_map_2004["is_pred_renewal_1995_2004"] = gdf_map_2004["pred_update_type_1995_2004"].eq("renewal")
gdf_map_2004["is_pred_updated_any_1995_2004"] = gdf_map_2004["pred_update_type_1995_2004"].isin(["transform", "renewal"])

gdf_map_2004["is_true_transform_1995_2004"] = gdf_map_2004["true_update_type_1995_2004"].eq("transform")
gdf_map_2004["is_true_renewal_1995_2004"] = gdf_map_2004["true_update_type_1995_2004"].eq("renewal")
gdf_map_2004["is_true_updated_any_1995_2004"] = gdf_map_2004["true_update_type_1995_2004"].isin(["transform", "renewal"])

gdf_map_2004["final_LU_2004_map"] = gdf_map_2004["RAW_1995"].astype(str)
gdf_map_2004.loc[gdf_map_2004["is_pred_transform_1995_2004"], "final_LU_2004_map"] = (
    gdf_map_2004.loc[gdf_map_2004["is_pred_transform_1995_2004"], "pred_LU_2004"].astype(str)
)

gdf_map_2004["plot_color_full_lu"] = gdf_map_2004["final_LU_2004_map"].map(lambda k: COLORS_CN_2004.get(k, FALLBACK))
gdf_map_2004.loc[~gdf_map_2004["is_scope_1995_2004"], "plot_color_full_lu"] = OUT_SCOPE_GREY

full_gdf_2004 = gdf_map_2004.copy()

# ---------- Map A: Predicted Transform-only LU ----------
plotA_2004 = gdf_map_2004.copy()
plotA_2004["plot_color"] = OUT_SCOPE_GREY
plotA_2004.loc[plotA_2004["is_scope_1995_2004"], "plot_color"] = GREY
plotA_2004.loc[plotA_2004["is_pred_transform_1995_2004"], "plot_color"] = (
    plotA_2004.loc[plotA_2004["is_pred_transform_1995_2004"], "pred_LU_2004"]
    .map(lambda k: COLORS_CN_2004.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA_2004.plot(color=plotA_2004["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2004) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present = plotA_2004.loc[plotA_2004["is_pred_transform_1995_2004"], "pred_LU_2004"].dropna().unique().tolist()
present = [k for k in SIX_CN_2004 if k in present]

legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=COLORS_CN_2004[k], edgecolor="none", label=CN2EN_2004.get(k, k))
    for k in present
]
place_legend_below_2004(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_2004, "map_2004_scope_pred_transform_only_LU.png")
save_map_2004(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB_2004 = gdf_map_2004.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB_2004.plot(color=plotB_2004["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2004) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=1995 Baseline", fontsize=14)
ax.set_axis_off()

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]
present_all = set(plotB_2004.loc[plotB_2004["is_scope_1995_2004"], "final_LU_2004_map"].dropna().unique().tolist())

legend_items = [
    Patch(facecolor=COLORS_CN_2004.get(k, FALLBACK), edgecolor="none", label=CN2EN_2004.get(k, k))
    for k in six_order + non_order
    if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below_2004(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR_2004, "map_2004_scope_full_extent_predicted_two_line_LU.png")
save_map_2004(fig, outB)

# ---------- Map C: Predicted-updated FAR ----------
plotC_2004 = gdf_map_2004.copy()
mask_pred_updated_any_2004 = plotC_2004["is_pred_updated_any_1995_2004"].astype(bool).values
plotC_2004["far_show"] = np.nan
plotC_2004.loc[mask_pred_updated_any_2004, "far_show"] = plotC_2004.loc[mask_pred_updated_any_2004, "pred_FAR_2004"].astype(float)

vals_far = plotC_2004["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC_2004.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC_2004.loc[plotC_2004["is_scope_1995_2004"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC_2004.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2004) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR_2004, "map_2004_scope_pred_updated_pred_FAR.png")
    save_map_2004(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- Map D: Predicted-updated BCR ----------
plotD_2004 = gdf_map_2004.copy()
plotD_2004["bcr_show"] = np.nan
plotD_2004.loc[mask_pred_updated_any_2004, "bcr_show"] = plotD_2004.loc[mask_pred_updated_any_2004, "pred_BCR_2004"].astype(float)

vals_bcr = plotD_2004["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD_2004.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD_2004.loc[plotD_2004["is_scope_1995_2004"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD_2004.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2004) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR_2004, "map_2004_scope_pred_updated_pred_BCR.png")
    save_map_2004(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- Map E: Predicted update type ----------
plotE_2004 = gdf_map_2004.copy()
UPDATE_TYPE_COLORS_2004 = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE_2004["plot_color_update_type"] = plotE_2004["pred_update_type_1995_2004"].map(
    lambda k: UPDATE_TYPE_COLORS_2004.get(k, OUT_SCOPE_GREY)
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE_2004.plot(color=plotE_2004["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (1995-2004)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2004(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR_2004, "map_2004_scope_pred_update_type_transform_renewal.png")
save_map_2004(fig, outE)

# ---------- Map F: Update type correctness ----------
plotF_2004 = gdf_map_2004.copy()
plotF_2004["type_correct_1995_2004"] = (
    plotF_2004["pred_update_type_1995_2004"].astype(str)
    == plotF_2004["true_update_type_1995_2004"].astype(str)
)

mask_scope_2004 = plotF_2004["is_scope_1995_2004"].astype(bool).values
mask_relevant_2004 = (
    mask_scope_2004
    & (
        plotF_2004["true_update_type_1995_2004"].isin(["transform", "renewal"])
        | plotF_2004["pred_update_type_1995_2004"].isin(["transform", "renewal"])
    ).values
)

plotF_2004["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF_2004.loc[mask_scope_2004, "plot_color_type_correct"] = GREY
plotF_2004.loc[mask_relevant_2004 & (plotF_2004["type_correct_1995_2004"] == True), "plot_color_type_correct"] = GREEN
plotF_2004.loc[mask_relevant_2004 & (plotF_2004["type_correct_1995_2004"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF_2004.plot(color=plotF_2004["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness (1995-2004)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2004(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR_2004, "map_2004_scope_update_type_correct_wrong.png")
save_map_2004(fig, outF)

# ---------- Map G: True-transform target LU correctness ----------
plotG_2004 = gdf_map_2004.copy()
mask_true_transform_2004 = plotG_2004["is_true_transform_1995_2004"].astype(bool).values

correct_transform_lu_2004 = np.zeros(len(plotG_2004), dtype=bool)
correct_transform_lu_2004[mask_true_transform_2004] = (
    (plotG_2004.loc[mask_true_transform_2004, "pred_update_type_1995_2004"].astype(str).values == "transform")
    & (
        plotG_2004.loc[mask_true_transform_2004, "pred_LU_2004"].astype(str).values
        == plotG_2004.loc[mask_true_transform_2004, "OBS_2004"].astype(str).values
    )
)

plotG_2004["is_correct_true_transform_LU_2004"] = pd.Series(pd.NA, index=plotG_2004.index, dtype="boolean")
plotG_2004.loc[mask_true_transform_2004, "is_correct_true_transform_LU_2004"] = correct_transform_lu_2004[mask_true_transform_2004]

plotG_2004["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG_2004.loc[plotG_2004["is_scope_1995_2004"], "plot_color_transform_lu_correct"] = GREY
plotG_2004.loc[mask_true_transform_2004 & correct_transform_lu_2004, "plot_color_transform_lu_correct"] = GREEN
plotG_2004.loc[mask_true_transform_2004 & (~correct_transform_lu_2004), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG_2004.plot(color=plotG_2004["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness (2004)\nScope: six-lineage to six-lineage", fontsize=13)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2004(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR_2004, "map_2004_scope_true_transform_LU_correct_wrong.png")
save_map_2004(fig, outG)

# ---------- Maps H-I: FAR/BCR intensity-change correctness ----------
INTENSITY_TAU_2004 = globals().get("UPDATE_TAU_2004", 0.20)

plotI_2004 = gdf_map_2004.copy()
scope_mask_2004 = plotI_2004["scope_1995_2004"].fillna(0).astype(int).astype(bool).values

true_far_ratio_2004 = pd.to_numeric(plotI_2004["true_far_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio_2004 = pd.to_numeric(plotI_2004["true_bcr_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio_2004 = pd.to_numeric(plotI_2004["pred_far_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio_2004 = pd.to_numeric(plotI_2004["pred_bcr_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change_2004 = (true_far_ratio_2004 >= INTENSITY_TAU_2004) | (true_bcr_ratio_2004 >= INTENSITY_TAU_2004)
pred_intensity_change_2004 = (pred_far_ratio_2004 >= INTENSITY_TAU_2004) | (pred_bcr_ratio_2004 >= INTENSITY_TAU_2004)

plotI_2004["true_intensity_change_1995_2004"] = np.where(scope_mask_2004, true_intensity_change_2004.astype(int), -1)
plotI_2004["pred_intensity_change_1995_2004"] = np.where(scope_mask_2004, pred_intensity_change_2004.astype(int), -1)

plotI_2004["far_ratio_abs_error_1995_2004"] = np.nan
plotI_2004["bcr_ratio_abs_error_1995_2004"] = np.nan
plotI_2004.loc[scope_mask_2004, "far_ratio_abs_error_1995_2004"] = np.abs(pred_far_ratio_2004[scope_mask_2004] - true_far_ratio_2004[scope_mask_2004])
plotI_2004.loc[scope_mask_2004, "bcr_ratio_abs_error_1995_2004"] = np.abs(pred_bcr_ratio_2004[scope_mask_2004] - true_bcr_ratio_2004[scope_mask_2004])

y_true_int_2004 = true_intensity_change_2004[scope_mask_2004].astype(int)
y_pred_int_2004 = pred_intensity_change_2004[scope_mask_2004].astype(int)

acc_int_2004 = accuracy_score(y_true_int_2004, y_pred_int_2004) if len(y_true_int_2004) else np.nan

report_int_2004 = classification_report(
    y_true_int_2004,
    y_pred_int_2004,
    labels=[0, 1],
    target_names=["No intensity change", "Intensity change >=20%"],
    digits=4,
    zero_division=0
)

cm_int_2004 = pd.DataFrame(
    confusion_matrix(y_true_int_2004, y_pred_int_2004, labels=[0, 1]),
    index=["True_no_change", "True_change"],
    columns=["Pred_no_change", "Pred_change"]
)

far_ratio_mae_2004 = float(np.nanmean(plotI_2004.loc[scope_mask_2004, "far_ratio_abs_error_1995_2004"]))
bcr_ratio_mae_2004 = float(np.nanmean(plotI_2004.loc[scope_mask_2004, "bcr_ratio_abs_error_1995_2004"]))

print("\n===== FAR/BCR intensity-change evaluation | 1995 -> 2004 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_2004:.2f}")
print(f"Intensity-change Accuracy = {acc_int_2004:.4f}")
print(f"FAR change-ratio MAE      = {far_ratio_mae_2004:.4f}")
print(f"BCR change-ratio MAE      = {bcr_ratio_mae_2004:.4f}")
print("\n[Classification report]")
print(report_int_2004)
print("\n[Confusion matrix]")
print(cm_int_2004)

intensity_correct_2004 = np.zeros(len(plotI_2004), dtype=bool)
intensity_correct_2004[scope_mask_2004] = (
    true_intensity_change_2004[scope_mask_2004]
    == pred_intensity_change_2004[scope_mask_2004]
)

plotI_2004["intensity_correct_1995_2004"] = pd.Series(pd.NA, index=plotI_2004.index, dtype="boolean")
plotI_2004.loc[scope_mask_2004, "intensity_correct_1995_2004"] = intensity_correct_2004[scope_mask_2004]

plotI_2004["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2004.loc[scope_mask_2004 & intensity_correct_2004, "plot_color_intensity_correct"] = GREEN
plotI_2004.loc[scope_mask_2004 & (~intensity_correct_2004), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2004.plot(color=plotI_2004["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (1995-2004)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2004(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outH = os.path.join(EXPORT_DIR_2004, "map_2004_scope_intensity_change_correct_wrong.png")
save_map_2004(fig, outH)

plotI_2004["intensity_error_type_1995_2004"] = "out_of_scope"
plotI_2004.loc[scope_mask_2004 & (~true_intensity_change_2004) & (~pred_intensity_change_2004), "intensity_error_type_1995_2004"] = "true_negative"
plotI_2004.loc[scope_mask_2004 & (~true_intensity_change_2004) & ( pred_intensity_change_2004), "intensity_error_type_1995_2004"] = "false_positive"
plotI_2004.loc[scope_mask_2004 & ( true_intensity_change_2004) & (~pred_intensity_change_2004), "intensity_error_type_1995_2004"] = "false_negative"
plotI_2004.loc[scope_mask_2004 & ( true_intensity_change_2004) & ( pred_intensity_change_2004), "intensity_error_type_1995_2004"] = "true_positive"

ERROR_COLORS_2004 = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_2004["plot_color_intensity_error_type"] = plotI_2004["intensity_error_type_1995_2004"].map(ERROR_COLORS_2004)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2004.plot(color=plotI_2004["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (1995-2004)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2004(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outI = os.path.join(EXPORT_DIR_2004, "map_2004_scope_intensity_change_error_type.png")
save_map_2004(fig, outI)

# ---------- Stats + export ----------
scope_gdf_2004 = gdf_map_2004.loc[gdf_map_2004["is_scope_1995_2004"]].copy()

labels_update_type_2004 = ["none", "transform", "renewal"]

true_type_scope_2004 = scope_gdf_2004["true_update_type_1995_2004"].astype(str).values
pred_type_scope_2004 = scope_gdf_2004["pred_update_type_1995_2004"].astype(str).values

report_df_2004 = pd.DataFrame(
    classification_report(
        true_type_scope_2004,
        pred_type_scope_2004,
        labels=labels_update_type_2004,
        target_names=["None", "Transform", "Renewal"],
        output_dict=True,
        zero_division=0
    )
).transpose()

cm_df_2004 = pd.DataFrame(
    confusion_matrix(true_type_scope_2004, pred_type_scope_2004, labels=labels_update_type_2004),
    index=[f"True_{x}" for x in labels_update_type_2004],
    columns=[f"Pred_{x}" for x in labels_update_type_2004],
)

n_true_transform = int((scope_gdf_2004["true_update_type_1995_2004"] == "transform").sum())
n_true_transform_correct = int((mask_true_transform_2004 & correct_transform_lu_2004).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2004 map stats =====")
print("Scope cells:", int(gdf_map_2004["is_scope_1995_2004"].sum()))
print("Out-of-scope cells:", int((~gdf_map_2004["is_scope_1995_2004"]).sum()))
print("\n[Update type classification report: scope only]")
print(report_df_2004)
print("\n[Update type confusion matrix: scope only]")
print(cm_df_2004)
print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

out_gpkg = os.path.join(EXPORT_DIR_2004, "suzhou_2004_scope_revised_two_line_visualization.gpkg")
gdf_map_2004.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR_2004, "suzhou_2004_scope_revised_two_line_attributes.csv")
gdf_map_2004.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR_2004, "update_type_classification_report_2004_scope.csv")
report_df_2004.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_2004, "update_type_confusion_matrix_2004_scope.csv")
cm_df_2004.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_report_int = os.path.join(EXPORT_DIR_2004, "intensity_change_classification_report_2004_scope.txt")
with open(out_report_int, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2004:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_2004:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_2004:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_2004:.4f}\n\n")
    f.write(report_int_2004)
    f.write("\n\n")
    f.write(cm_int_2004.to_string())

print("Exported intensity report:", out_report_int)

out_cm_int = os.path.join(EXPORT_DIR_2004, "intensity_change_confusion_matrix_2004_scope.csv")
cm_int_2004.to_csv(out_cm_int, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_cm_int)

out_csv_int = os.path.join(EXPORT_DIR_2004, "intensity_change_attributes_2004_scope.csv")
plotI_2004.drop(columns="geometry").to_csv(out_csv_int, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_csv_int)

intensity_gdf_2004 = plotI_2004.copy()
full_gdf_2004 = gdf_map_2004.copy()

print("All outputs in:", EXPORT_DIR_2004)

# %% [markdown]
# ## 14.18 SHAP

# %%
# 原始代码单元格索引：87
# ============================================================
# 14.18) SHAP analysis for 2004 transform-only classifier
# - classifier: clf2_skl_2004 outputs local classes
# - local_to_global_2004 maps local -> global six-class id
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output: one SHAP beeswarm per local class
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_2004_SHAP = os.path.join(
    DATA_DIR,
    "Exports_2004",
    "revised_two_line_2004_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_2004_SHAP, exist_ok=True)

# ---- compatibility: use the same classifier name style as first stage ----
if "clf2_skl_2004" not in globals():
    if "clf_transform_2004" in globals():
        clf2_skl_2004 = clf_transform_2004
    elif "clf2_skl" in globals():
        clf2_skl_2004 = clf2_skl
    else:
        raise RuntimeError("[14.17] Missing transform-only classifier: clf2_skl_2004 / clf_transform_2004 / clf2_skl")

need_vars = [
    "clf2_skl_2004",
    "Z_full_2004",
    "feat_names_2004",
    "local_to_global_2004",
    "global_to_local_2004",
    "num_local_classes_2004",
    "id_to_cls_9504",
    "data_9504",
    "df_all_9504"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[14.17] Missing required variables from revised 14.14: {missing}")

test_mask_np_2004 = data_9504.test_mask.cpu().numpy()
transform_test_2004 = df_all_9504["update_type_1995_2004"].values[test_mask_np_2004] == "transform"

Z_te_all_2004 = Z_full_2004[test_mask_np_2004]
y_te_all_2004_global = data_9504.y_cls.cpu().numpy()[test_mask_np_2004]

Z_te_upd_full_2004 = Z_te_all_2004[transform_test_2004]
y_te_upd_global_2004 = y_te_all_2004_global[transform_test_2004]

print("[14.17][SHAP] true transform samples in test:", len(Z_te_upd_full_2004))

if len(Z_te_upd_full_2004) == 0:
    print("[Skip] No transform samples in 2004 test set.")
else:
    CN2EN_CLASS_2004 = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }

    local_class_ids_2004 = list(range(num_local_classes_2004))
    local_class_names_en_2004 = [
        CN2EN_CLASS_2004.get(
            id_to_cls_9504[local_to_global_2004[i]],
            id_to_cls_9504[local_to_global_2004[i]]
        )
        for i in local_class_ids_2004
    ]

    y_te_upd_local_2004 = np.array(
        [global_to_local_2004.get(int(g), -1) for g in y_te_upd_global_2004],
        dtype=int
    )

    y_pred_upd_local_2004 = clf2_skl_2004.predict(Z_te_upd_full_2004).astype(int)

    valid_mask_2004 = y_te_upd_local_2004 >= 0

    if valid_mask_2004.sum() == 0:
        print("[Warn] Transform test classes were absent from transform train classes; skip report and SHAP.")
    else:
        report_df_2004 = pd.DataFrame(
            classification_report(
                y_te_upd_local_2004[valid_mask_2004],
                y_pred_upd_local_2004[valid_mask_2004],
                labels=local_class_ids_2004,
                target_names=local_class_names_en_2004,
                output_dict=True,
                zero_division=0
            )
        ).transpose()

        report_path_2004 = os.path.join(
            EXPORT_DIR_2004_SHAP,
            "transform_only_classification_report_EN.csv"
        )
        report_df_2004.to_csv(report_path_2004, encoding="utf-8-sig")
        print("Saved:", report_path_2004)

        cm_2004 = confusion_matrix(
            y_te_upd_local_2004[valid_mask_2004],
            y_pred_upd_local_2004[valid_mask_2004],
            labels=local_class_ids_2004
        )

        cm_df_2004 = pd.DataFrame(
            cm_2004,
            index=[f"True_{c}" for c in local_class_names_en_2004],
            columns=[f"Pred_{c}" for c in local_class_names_en_2004],
        )

        cm_path_2004 = os.path.join(
            EXPORT_DIR_2004_SHAP,
            "transform_only_confusion_matrix_EN.csv"
        )
        cm_df_2004.to_csv(cm_path_2004, encoding="utf-8-sig")
        print("Saved:", cm_path_2004)

        def pred_contribs_2004(Zmat):
            d = xgb.DMatrix(
                Zmat.astype(np.float32, copy=False),
                feature_names=feat_names_2004
            )
            return clf2_skl_2004.get_booster().predict(d, pred_contribs=True)

        def normalize_multiclass_contribs_local_2004(contribs, n_features_total, n_classes_local):
            arr = np.asarray(contribs)
            F = n_features_total
            C = n_classes_local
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
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected C={C}, F+1={Fp1}")

            if arr.ndim == 2:
                N, M = arr.shape
                if M == Fp1 * C:
                    resh = arr.reshape(N, C, Fp1)
                    return np.transpose(resh[:, :, :F], (0, 2, 1))
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected M={(Fp1 * C)}")

            raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

        x_idx_2004 = [
            i for i, n in enumerate(feat_names_2004)
            if not str(n).startswith("emb_")
        ]

        Z_te_upd_2004 = Z_te_upd_full_2004[:, x_idx_2004]
        x_feat_names_2004_only = [feat_names_2004[i] for i in x_idx_2004]

        def feature_name_en_2004(n):
            n = str(n)

            if n.startswith("LU"):
                parts = n.split("_", 1)
                if len(parts) == 2:
                    year, cls = parts
                    return f"{year} land-use = {CN2EN_CLASS_2004.get(cls, cls)}"

            if n.startswith("nbr") and "_cnt_" in n:
                year, rest = n.split("_cnt_", 1)
                return f"{year} neighbors ({CN2EN_CLASS_2004.get(rest, rest)})"

            if n.startswith("nbr") and "_prp_" in n:
                year, rest = n.split("_prp_", 1)
                return f"{year} neighbor proportion ({CN2EN_CLASS_2004.get(rest, rest)})"

            return n

        x_feat_names_en_2004 = [feature_name_en_2004(n) for n in x_feat_names_2004_only]

        contribs_full_2004 = pred_contribs_2004(Z_te_upd_full_2004)

        shap_full_2004 = normalize_multiclass_contribs_local_2004(
            contribs_full_2004,
            n_features_total=len(feat_names_2004),
            n_classes_local=num_local_classes_2004
        )

        shap_x_2004 = shap_full_2004[:, x_idx_2004, :]

        for local_c in range(num_local_classes_2004):
            global_c = local_to_global_2004[local_c]
            class_name_en = CN2EN_CLASS_2004.get(
                id_to_cls_9504[global_c],
                id_to_cls_9504[global_c]
            )

            shap.summary_plot(
                shap_x_2004[:, :, local_c],
                Z_te_upd_2004,
                feature_names=x_feat_names_en_2004,
                show=False,
                max_display=25,
                plot_size=(12, 6)
            )

            plt.title(f"SHAP Beeswarm — 2004 Transform-only — {class_name_en}", fontsize=13)
            plt.tight_layout()

            safe_name = class_name_en.replace("/", "_").replace(" ", "_")
            out_png = os.path.join(
                EXPORT_DIR_2004_SHAP,
                f"shap_beeswarm_2004_transform_only_{safe_name}.png"
            )
            plt.savefig(out_png, dpi=300, bbox_inches="tight")
            plt.close()

            print("Saved:", out_png)

        print("Step 14.17 completed: 2004 Transform-only SHAP")
        print("Output:", EXPORT_DIR_2004_SHAP)
        print("Local classes:", local_class_names_en_2004)

# %% [markdown]
# ## 14.19 成本收益

# %%
# 原始代码单元格索引：89
# ============================================================
# 14.19 1995 -> 2004 Cost-benefit evaluation
# Based on final revised two-line prediction result.
# Output:
#   DATA_DIR/Exports_2004/revised_two_line_2004_scope
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

COST_BENEFIT_DIR_2004 = os.path.join(EXPORT_DIR_2004, "cost_benefit")
os.makedirs(COST_BENEFIT_DIR_2004, exist_ok=True)

cb_2004 = gdf_map_2004.copy()

# ---- area ----
if cb_2004.crs is not None and cb_2004.crs.is_geographic:
    cb_metric_2004 = cb_2004.to_crs(3857)
else:
    cb_metric_2004 = cb_2004.copy()

cb_2004["cell_area_m2"] = cb_metric_2004.geometry.area.values
cb_2004["cell_area_ha"] = cb_2004["cell_area_m2"] / 10000.0

# ---- basic predicted update masks ----
cb_2004["is_scope_1995_2004"] = cb_2004["scope_1995_2004"].fillna(0).astype(int)
cb_2004["is_pred_transform_1995_2004"] = cb_2004["pred_update_type_1995_2004"].astype(str).eq("transform").astype(int)
cb_2004["is_pred_renewal_1995_2004"] = cb_2004["pred_update_type_1995_2004"].astype(str).eq("renewal").astype(int)
cb_2004["is_pred_updated_1995_2004"] = cb_2004["pred_update_type_1995_2004"].astype(str).isin(["transform", "renewal"]).astype(int)

# ---- intensity benefit ----
cb_2004["base_FAR_1995"] = pd.to_numeric(cb_2004["FAR_1995"], errors="coerce")
cb_2004["pred_FAR_2004_cb"] = pd.to_numeric(cb_2004["pred_FAR_2004"], errors="coerce")

cb_2004["base_floor_area_1995"] = cb_2004["base_FAR_1995"].fillna(0) * cb_2004["cell_area_m2"]
cb_2004["pred_floor_area_2004"] = cb_2004["pred_FAR_2004_cb"].fillna(0) * cb_2004["cell_area_m2"]
cb_2004["delta_floor_area_1995_2004"] = cb_2004["pred_floor_area_2004"] - cb_2004["base_floor_area_1995"]

# ---- simple planning interpretation score ----
# keep the same conservative structure:
# benefit mainly from added floor area and public-space/public-service direction,
# cost mainly from predicted updated area.
benefit_lu_weight_2004 = {
    "公共空间类": 1.20,
    "公服设施类": 1.15,
    "基础设施类": 1.10,
    "商业类": 1.00,
    "居住类": 0.95,
    "工业类": 0.85,
    "其他": 0.80,
}

cost_update_weight_2004 = {
    "none": 0.00,
    "transform": 1.00,
    "renewal": 0.55,
    "out_of_scope": 0.00,
}

cb_2004["benefit_lu_weight_2004"] = cb_2004["final_LU_2004_map"].map(benefit_lu_weight_2004).fillna(0.80)
cb_2004["cost_update_weight_2004"] = cb_2004["pred_update_type_1995_2004"].map(cost_update_weight_2004).fillna(0.00)

positive_delta_floor_2004 = cb_2004["delta_floor_area_1995_2004"].clip(lower=0)

cb_2004["benefit_score_1995_2004"] = (
    cb_2004["is_scope_1995_2004"]
    * (
        positive_delta_floor_2004 / 1000.0
        + cb_2004["cell_area_ha"] * cb_2004["benefit_lu_weight_2004"]
    )
)

cb_2004["cost_score_1995_2004"] = (
    cb_2004["is_scope_1995_2004"]
    * cb_2004["is_pred_updated_1995_2004"]
    * cb_2004["cell_area_ha"]
    * cb_2004["cost_update_weight_2004"]
)

cb_2004["net_benefit_score_1995_2004"] = (
    cb_2004["benefit_score_1995_2004"] - cb_2004["cost_score_1995_2004"]
)

# ---- classify cost-benefit type ----
cb_2004["cost_benefit_type_1995_2004"] = "out_of_scope"

scope_cb_mask_2004 = cb_2004["is_scope_1995_2004"].eq(1)

q_low_2004 = cb_2004.loc[scope_cb_mask_2004, "net_benefit_score_1995_2004"].quantile(0.33)
q_high_2004 = cb_2004.loc[scope_cb_mask_2004, "net_benefit_score_1995_2004"].quantile(0.67)

cb_2004.loc[
    scope_cb_mask_2004 & cb_2004["net_benefit_score_1995_2004"].ge(q_high_2004),
    "cost_benefit_type_1995_2004"
] = "high_net_benefit"

cb_2004.loc[
    scope_cb_mask_2004
    & cb_2004["net_benefit_score_1995_2004"].lt(q_high_2004)
    & cb_2004["net_benefit_score_1995_2004"].ge(q_low_2004),
    "cost_benefit_type_1995_2004"
] = "medium_net_benefit"

cb_2004.loc[
    scope_cb_mask_2004 & cb_2004["net_benefit_score_1995_2004"].lt(q_low_2004),
    "cost_benefit_type_1995_2004"
] = "low_net_benefit"

cost_benefit_color_map_2004 = {
    "high_net_benefit": "#2ca25f",
    "medium_net_benefit": "#fee08b",
    "low_net_benefit": "#d73027",
    "out_of_scope": "#eeeeee",
}

fig, ax = plt.subplots(figsize=(9, 11))
cb_2004.plot(
    color=cb_2004["cost_benefit_type_1995_2004"].map(cost_benefit_color_map_2004).fillna("#eeeeee"),
    linewidth=0,
    ax=ax,
)
ax.set_title(
    "Cost-benefit Evaluation of Predicted Updates (1995–2004)\nScope: six-lineage to six-lineage",
    fontsize=16,
)
ax.set_axis_off()

handles = [
    mpatches.Patch(color=cost_benefit_color_map_2004["high_net_benefit"], label="High net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2004["medium_net_benefit"], label="Medium net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2004["low_net_benefit"], label="Low net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2004["out_of_scope"], label="Out of scope"),
]
ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=2,
    frameon=False,
    fontsize=11,
)

cost_benefit_png_2004 = os.path.join(
    COST_BENEFIT_DIR_2004,
    "map_2004_scope_cost_benefit_net_score.png",
)
plt.savefig(cost_benefit_png_2004, dpi=300, bbox_inches="tight")
plt.close()
print("Saved:", cost_benefit_png_2004)

# ---- exports ----
cost_benefit_gpkg_2004 = os.path.join(
    COST_BENEFIT_DIR_2004,
    "suzhou_2004_scope_cost_benefit.gpkg",
)
cost_benefit_csv_2004 = os.path.join(
    COST_BENEFIT_DIR_2004,
    "suzhou_2004_scope_cost_benefit.csv",
)
cost_benefit_summary_2004 = os.path.join(
    COST_BENEFIT_DIR_2004,
    "cost_benefit_summary_2004.csv",
)

cb_2004.to_file(cost_benefit_gpkg_2004, driver="GPKG")
cb_2004.drop(columns="geometry").to_csv(cost_benefit_csv_2004, index=False, encoding="utf-8-sig")

summary_2004 = cb_2004.loc[scope_cb_mask_2004].groupby("cost_benefit_type_1995_2004").agg(
    cells=("cost_benefit_type_1995_2004", "size"),
    area_ha=("cell_area_ha", "sum"),
    benefit_score=("benefit_score_1995_2004", "sum"),
    cost_score=("cost_score_1995_2004", "sum"),
    net_benefit_score=("net_benefit_score_1995_2004", "sum"),
    mean_net_benefit_score=("net_benefit_score_1995_2004", "mean"),
).reset_index()

summary_2004.to_csv(cost_benefit_summary_2004, index=False, encoding="utf-8-sig")

print("Exported GPKG:", cost_benefit_gpkg_2004)
print("Exported CSV:", cost_benefit_csv_2004)
print("Exported summary:", cost_benefit_summary_2004)

print()
print("===== Cost-benefit summary 1995 -> 2004 =====")
print(summary_2004)

cost_benefit_gdf_2004 = cb_2004.copy()

# %% [markdown]
# # 15、2004 预测 2017

# %% [markdown]
# ## 15.0 路径定义（04→17 + GHSL 替代年映射）

# %%
# 原始代码单元格索引：92
# ============================================================
# 15.0) Paths for 2004 -> 2017 (GHSL substitution: 2004->2002, 2017->2015)
# ============================================================

import os

DATA_DIR_0417 = DATA_DIR  # reuse same root

LANDUSE_0417 = {
    2004: os.path.join(DATA_DIR_0417, "newlanduse2004.gpkg"),
    2017: os.path.join(DATA_DIR_0417, "newlanduse2017.gpkg"),
}

SYNTAX_0417 = {
    2004: os.path.join(DATA_DIR_0417, "spacesyntax2004.gpkg"),
}

# GHSL substitution mapping
# 2004 uses 2002 tifs; 2017 uses 2015 tifs
GHSL_SURF_0417 = {
    2004: os.path.join(DATA_DIR_0417, "Suzhou_Built_Surface_2005_UTM51N.tif"),
    2017: os.path.join(DATA_DIR_0417, "Suzhou_Built_Surface_2015_UTM51N.tif"),
}
GHSL_VOL_0417 = {
    2004: os.path.join(DATA_DIR_0417, "Suzhou_Built_Volume_2005_UTM51N.tif"),
    2017: os.path.join(DATA_DIR_0417, "Suzhou_Built_Volume_2015_UTM51N.tif"),
}

def _exists(p):
    try: return os.path.exists(p)
    except: return False

missing = []
for d in [LANDUSE_0417, SYNTAX_0417, GHSL_SURF_0417, GHSL_VOL_0417]:
    for k, p in d.items():
        if not _exists(p):
            missing.append(p)

if missing:
    print("[15.0][Warn] Missing files:")
    for p in missing: print(" -", p)
else:
    print("[15.0] All 2004->2017 required files found.")

# %% [markdown]
# ## 15.1 读取 FULL 用地 + 六类映射（沿用你的 map_to_new_classes）

# %%
# 原始代码单元格索引：94
# ============================================================
# 15.1) Load FULL landuse + map to six-lineage (others -> 缺失)
# ============================================================

import geopandas as gpd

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

def map_to_new_classes(v: str) -> str:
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
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类"]:
        return "商业类"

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

gdfs_full_0417 = {}
cand_cols = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]

for year in [2004, 2017]:
    gdf_full = load_landuse(LANDUSE_0417[year], target_crs)
    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_0417[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"[15.1] {year} FULL loaded: {len(gdf_full)} | 六类+缺失分布：")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# ## 15.2 网格：仍复用你之前的 aligned_grid_gdf（如果存在），否则用 1985 GHSL 生成

# %%
# 原始代码单元格索引：96
# ============================================================
# 15.2) Aligned grid (reuse existing aligned_grid_gdf if present)
# ============================================================

import numpy as np
import geopandas as gpd
from shapely.geometry import box
import rasterio

if "aligned_grid_gdf" in globals() and aligned_grid_gdf is not None:
    print("[15.2] Reusing existing aligned_grid_gdf:", aligned_grid_gdf.shape, "| CRS:", aligned_grid_gdf.crs)
    res_0417 = float(res) if "res" in globals() else None
else:
    # fallback: build from 1985 surface tif as reference (same as your earlier choice)
    reference_tif = SURFACE_TIFS[1985]
    with rasterio.open(reference_tif) as src:
        transform = src.transform
        width, height = src.width, src.height
        bounds = src.bounds
        res_0417 = float(transform.a)
        crs_ghsl = src.crs

    minx, miny, maxx, maxy = bounds.left, bounds.bottom, bounds.right, bounds.top
    xs = np.arange(minx, maxx, res_0417)
    ys = np.arange(miny, maxy, res_0417)

    cells = []
    cid = 0
    for x in xs:
        for y in ys:
            cells.append({"cell_id": cid, "geometry": box(x, y, x+res_0417, y+res_0417)})
            cid += 1

    aligned_grid_gdf = gpd.GeoDataFrame(cells, crs=crs_ghsl)
    print("[15.2] Built aligned_grid_gdf:", aligned_grid_gdf.shape, "| res:", res_0417, "| CRS:", crs_ghsl)

# keep res in a unified var
if "res" in globals():
    res_0417 = float(res)
else:
    res = float(res_0417)

# %% [markdown]
# ## 15.3 Clip 网格到 AOI（用 2017 FULL 并集）

# %%
# 原始代码单元格索引：98
# ============================================================
# 15.3) Clip grid to AOI (2017 FULL union)
# ============================================================

import numpy as np
import geopandas as gpd
from shapely.ops import unary_union

aoi_2017_full = gdfs_full_0417[2017].copy()
if str(aoi_2017_full.crs) != str(aligned_grid_gdf.crs):
    aoi_2017_full = aoi_2017_full.to_crs(aligned_grid_gdf.crs)

AOI_2017 = unary_union(aoi_2017_full.geometry)
aoi_gdf_2017 = gpd.GeoDataFrame(geometry=[AOI_2017], crs=aligned_grid_gdf.crs)

cent = aligned_grid_gdf.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped_0417 = aligned_grid_gdf[cent["centroid"].within(aoi_gdf_2017.iloc[0].geometry)].copy()

grid_clipped_0417 = grid_clipped_0417.reset_index(drop=True)
grid_clipped_0417["cell_id"] = np.arange(len(grid_clipped_0417))
grid_clipped_0417 = grid_clipped_0417[["cell_id","geometry"]]

print("[15.3] grid_clipped_0417:", len(grid_clipped_0417), "| CRS:", grid_clipped_0417.crs)

# %% [markdown]
# ## 15.4 GHSL 特征采样（2004用2002，2017用2015）

# %%
# 原始代码单元格索引：100
# ============================================================
# 15.4) Sample GHSL features (2004/2017 with substitution years)
# ============================================================

import numpy as np
import pandas as pd
import rasterio

centroids = grid_clipped_0417.geometry.centroid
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
for year in [2004, 2017]:
    print("[15.4] GHSL:", year, "| surf=", os.path.basename(GHSL_SURF_0417[year]), "| vol=", os.path.basename(GHSL_VOL_0417[year]))
    s_vals = sample_raster_values(GHSL_SURF_0417[year], xs, ys)
    v_vals = sample_raster_values(GHSL_VOL_0417[year], xs, ys)

    bcr  = np.clip(s_vals / A_CELL, 0.0, 1.0)
    far  = v_vals / (A_CELL * H_STOREY)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS))

    df = pd.DataFrame({
        "cell_id": grid_clipped_0417["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records.append(df)

features_ghsl_0417 = records[0]
for k in records[1:]:
    features_ghsl_0417 = features_ghsl_0417.merge(k, on="cell_id", how="inner")

print("[15.4] features_ghsl_0417:", features_ghsl_0417.shape)

# %% [markdown]
# ## 15.5 每格 dominant LU（按最大相交面积）+ dom_ratio

# %%
# 原始代码单元格索引：102
# ============================================================
# 15.5) Dominant LU class by max intersection + dominance ratio
# ============================================================

import pandas as pd
import geopandas as gpd

def majority_landuse_area_max_allow_empty(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry","NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id","geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"]*len(grid_gdf),
            f"has_LU_{year}": [0]*len(grid_gdf),
            f"dom_ratio_{year}": [0.0]*len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    tot = ov.groupby("cell_id")["__area__"].sum().rename("A_tot")
    idx = ov.groupby("cell_id")["__area__"].idxmax()

    best = ov.loc[idx, ["cell_id","NEW_LU","__area__"]].rename(
        columns={"NEW_LU": f"LU_{year}", "__area__":"A_max"}
    )
    best[f"has_LU_{year}"] = 1
    best = best.merge(tot, on="cell_id", how="left")
    best[f"dom_ratio_{year}"] = (best["A_max"] / best["A_tot"]).fillna(0.0)

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(
        best[["cell_id", f"LU_{year}", f"has_LU_{year}", f"dom_ratio_{year}"]],
        on="cell_id", how="left"
    )
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    out[f"dom_ratio_{year}"] = out[f"dom_ratio_{year}"].fillna(0.0).astype(float)
    return out

lu_tables = []
for yr in [2004, 2017]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped_0417, gdfs_full_0417[yr], yr)
    lu_tables.append(tbl)

lu_all_0417 = lu_tables[0]
for t in lu_tables[1:]:
    lu_all_0417 = lu_all_0417.merge(t, on="cell_id", how="inner")

print("[15.5] lu_all_0417:", lu_all_0417.shape)
print(lu_all_0417[[f"LU_{y}" for y in [2004, 2017]]].head())
print("dom_ratio head:", lu_all_0417[[f"dom_ratio_{y}" for y in [2004, 2017]]].head())

# %% [markdown]
# ## 15.6 df_all_0417 + updated/trainable pool

# %%
# 原始代码单元格索引：104
# ============================================================
# 15.6 2004 -> 2017 Revised two-line labels
# Scope: 六大类 -> 六大类
# Update type:
#   transform = LU changed
#   renewal   = LU unchanged, but FAR/BCR changed
#   none      = LU unchanged and FAR/BCR stable
#
# 注意：
#   不再使用 dom_ratio >= 0.55 作为 scope / trainable 条件。
#   scope 只看 2004 和 2017 是否都属于六大类。
# ============================================================

import numpy as np
import pandas as pd

UPDATE_TAU_2017 = 0.50
INTENSITY_TAU_2017 = 0.20

SIX_LINEAGE = ["居住类", "商业类", "公服设施类", "工业类", "公共空间类", "基础设施类"]
SIX_CLASSES_CN = SIX_LINEAGE

need_1506 = ["features_ghsl_0417", "lu_all_0417"]
missing_1506 = [k for k in need_1506 if k not in globals()]
if missing_1506:
    raise RuntimeError(f"[15.6] Missing required vars before this cell: {missing_1506}")

df_all_0417 = features_ghsl_0417.merge(lu_all_0417, on="cell_id", how="inner").copy()
N_0417 = len(df_all_0417)

print("[15.6] df_all_0417:", df_all_0417.shape)

# ---- standardize LU text columns ----
df_all_0417["LU_2004"] = df_all_0417["LU_2004"].astype(str)
df_all_0417["LU_2017"] = df_all_0417["LU_2017"].astype(str)

df_all_0417["RAW_2004"] = df_all_0417["LU_2004"]
df_all_0417["RAW_2017"] = df_all_0417["LU_2017"]

# ---- base / target LU ----
base_lu_2017 = df_all_0417["RAW_2004"].astype(str)
target_lu_2017 = df_all_0417["RAW_2017"].astype(str)

scope_2004_2017 = base_lu_2017.isin(SIX_LINEAGE) & target_lu_2017.isin(SIX_LINEAGE)
df_all_0417["scope_2004_2017"] = scope_2004_2017.astype(int)
df_all_0417["is_scope_2004_2017"] = scope_2004_2017.astype(int)

# compatibility names for old downstream cells before replacement
labeled_mask_np_0417 = target_lu_2017.isin(SIX_LINEAGE).values
pool_trainable_0417 = scope_2004_2017.values

# ---- valid numeric intensity ----
for c in ["FAR_2004", "FAR_2017", "BCR_2004", "BCR_2017"]:
    if c not in df_all_0417.columns:
        raise RuntimeError(f"[15.6] Missing required intensity column: {c}")
    df_all_0417[c] = pd.to_numeric(df_all_0417[c], errors="coerce")

valid_intensity_2004_2017 = (
    df_all_0417["FAR_2004"].notna()
    & df_all_0417["FAR_2017"].notna()
    & df_all_0417["BCR_2004"].notna()
    & df_all_0417["BCR_2017"].notna()
)

df_all_0417["valid_2004_2017"] = (
    scope_2004_2017 & valid_intensity_2004_2017
).astype(int)

# ---- relative FAR / BCR change ----
eps = 1e-6

far_ratio_2004_2017 = (
    (df_all_0417["FAR_2017"] - df_all_0417["FAR_2004"]).abs()
    / df_all_0417["FAR_2004"].abs().clip(lower=eps)
)

bcr_ratio_2004_2017 = (
    (df_all_0417["BCR_2017"] - df_all_0417["BCR_2004"]).abs()
    / df_all_0417["BCR_2004"].abs().clip(lower=eps)
)

df_all_0417["far_ratio_2004_2017"] = far_ratio_2004_2017
df_all_0417["bcr_ratio_2004_2017"] = bcr_ratio_2004_2017

lu_changed_2004_2017 = base_lu_2017.ne(target_lu_2017)

intensity_changed_2004_2017 = (
    far_ratio_2004_2017.ge(INTENSITY_TAU_2017)
    | bcr_ratio_2004_2017.ge(INTENSITY_TAU_2017)
)

# ---- revised two-line update type ----
update_type_2004_2017 = np.full(len(df_all_0417), "out_of_scope", dtype=object)

update_type_2004_2017[
    scope_2004_2017 & (~lu_changed_2004_2017) & (~intensity_changed_2004_2017)
] = "none"

update_type_2004_2017[
    scope_2004_2017 & lu_changed_2004_2017
] = "transform"

update_type_2004_2017[
    scope_2004_2017 & (~lu_changed_2004_2017) & intensity_changed_2004_2017
] = "renewal"

df_all_0417["update_type_2004_2017"] = update_type_2004_2017
df_all_0417["updated_2004_2017"] = df_all_0417["update_type_2004_2017"].isin(["transform", "renewal"]).astype(int)
df_all_0417["trainable_2004_2017"] = df_all_0417["scope_2004_2017"].astype(int)

# compatibility name for GNN / old downstream code
updated_flag_0417 = df_all_0417["updated_2004_2017"].astype(int).values

print()
print("===== 2004 -> 2017 Revised two-line label summary =====")
print(f"N(all) = {N_0417}")
print("Scope cells:", int(df_all_0417["scope_2004_2017"].sum()))
print("Valid intensity cells:", int(df_all_0417["valid_2004_2017"].sum()))
print("labeled_mask_np_0417 2017 six-lineage:", int(labeled_mask_np_0417.sum()))
print("trainable_2004_2017 scope:", int(df_all_0417["trainable_2004_2017"].sum()))
print("updated count within scope:", int(df_all_0417.loc[df_all_0417["scope_2004_2017"].eq(1), "updated_2004_2017"].sum()))

print()
print("[Update type counts]")
print(df_all_0417["update_type_2004_2017"].value_counts(dropna=False))

print()
print("[Updated binary counts, scope only]")
print(df_all_0417.loc[
    df_all_0417["scope_2004_2017"].eq(1),
    "updated_2004_2017"
].value_counts(dropna=False))

# %% [markdown]
# ## 15.7 X_0417 + y（X 用 2004；y 用 2017）

# %%
# 原始代码单元格索引：106
# ============================================================
# 15.7) Build X_0417 (2004) and y_0417 (2017), missing=-1
# ============================================================

import numpy as np
import pandas as pd

def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# LU one-hot: 2004
X_parts.append(onehot(df_all_0417["LU_2004"], "LU2004"))

# numeric (2004)
num_cols = [f"BCR_2004", f"FAR_2004", f"Hmean_2004"]
X_parts.append(df_all_0417[num_cols].astype(np.float32))

X_0417 = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y: 2017 six (missing=-1)
cats_2017 = df_all_0417["LU_2017"].astype("category")
valid_classes_2017 = [c for c in cats_2017.cat.categories if c != "缺失"]
cls_to_id_0417 = {k:i for i,k in enumerate(valid_classes_2017)}
id_to_cls_0417 = {v:k for k,v in cls_to_id_0417.items()}

y_land_0417 = df_all_0417["LU_2017"].map(lambda x: cls_to_id_0417.get(x, -1)).astype(int).values
y_bcr_0417  = df_all_0417["BCR_2017"].astype(np.float32).values
y_h_0417    = df_all_0417["Hmean_2017"].astype(np.float32).values

assert X_0417.shape[0] == len(df_all_0417) == len(y_land_0417) == len(y_bcr_0417) == len(y_h_0417)

print("[15.7] X_0417:", X_0417.shape, "| classes:", len(cls_to_id_0417), "| labeled y:", int((y_land_0417>=0).sum()))

# %% [markdown]
# ## 15.8 邻域构成（2004）

# %%
# 原始代码单元格索引：108
# ============================================================
# 15.8) Neighborhood LU composition (based on 2004), all nodes
# ============================================================

import numpy as np
import pandas as pd

REF_YEAR = 2004

minx, miny, maxx, maxy = grid_clipped_0417.total_bounds
cell_size = float(res)

cent = grid_clipped_0417.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped_0417["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_0417["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all_0417["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

cats = df_all_0417[f"LU_{REF_YEAR}"].astype("category")
cats_list = [c for c in cats.cat.categories if c != "缺失"]
cls2id = {k:i for i,k in enumerate(cats_list)}
K = len(cls2id)

lab = df_all_0417[f"LU_{REF_YEAR}"].map(lambda x: cls2id.get(x, -1)).astype(int).values
hist_counts = np.zeros((len(df_all_0417), K), dtype=np.float32)

for i, cid in enumerate(cid_order):
    r, c = cid_to_rc[cid]
    for dr, dc in DIRS:
        nbr = pos_map.get((r + dr, c + dc))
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

hist_cols_cnt = [f"nbr{REF_YEAR}_cnt_{name}" for name in cats_list]
hist_cols_prp = [f"nbr{REF_YEAR}_prp_{name}" for name in cats_list]

X_nbr = pd.DataFrame(
    np.hstack([hist_counts, hist_props]),
    columns=hist_cols_cnt + hist_cols_prp
).astype(np.float32)

X_0417 = pd.concat([X_0417, X_nbr], axis=1).fillna(0.0).astype(np.float32)
print("[15.8] After neighbor features X_0417:", X_0417.shape)

# %% [markdown]
# ## 15.9 空间句法映射（2004）

# %%
# 原始代码单元格索引：110
# ============================================================
# 15.9) Space syntax mapping (2004 gpkg -> grid), all nodes
# ============================================================

import os
import geopandas as gpd
import numpy as np
import pandas as pd

REF_YEAR = 2004
aoicrs = grid_clipped_0417.crs

def syntax_from_gpkg_for_year(year):
    path = SYNTAX_0417.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all_0417["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs, allow_override=True)
    elif str(ss.crs) != str(aoicrs):
        ss = ss.to_crs(aoicrs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all_0417["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry": continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all_0417["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped_0417[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped_0417[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all_0417["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all_0417["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

print("[15.9] map syntax:", REF_YEAR)
xs = syntax_from_gpkg_for_year(REF_YEAR)

X_0417 = pd.concat([X_0417, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1).fillna(0.0).astype(np.float32)
print("[15.9] After syntax X_0417:", X_0417.shape)

# %% [markdown]
# ## 15.10 距离特征（2004 + dist_center）

# %%
# 原始代码单元格索引：112
# ============================================================
# 15.10) Distance features (2004): dist_trans/dist_public + dist_center
# ============================================================

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEAR = 2004

def to_points(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped_0417.crs)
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

centroids = grid_clipped_0417.geometry.centroid
cid_to_cent = dict(zip(grid_clipped_0417["cell_id"].values, centroids.values))
C = np.array([cid_to_cent[cid] for cid in df_all_0417["cell_id"].values])
cent_arr = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

full = gdfs_full_0417[REF_YEAR]
trans = full[full["NEW_LU"]=="基础设施类"].copy()
pub   = full[full["NEW_LU"]=="公服设施类"].copy()

trans_points = to_points(trans.to_crs(grid_clipped_0417.crs))
pub_points   = to_points(pub.to_crs(grid_clipped_0417.crs))

dist_trans = nearest_dist_matrix(cent_arr, trans_points)
dist_pub   = nearest_dist_matrix(cent_arr, pub_points)

X_0417 = pd.concat([X_0417, pd.DataFrame({
    f"dist_trans_{REF_YEAR}": dist_trans,
    f"dist_public_{REF_YEAR}": dist_pub
}).astype(np.float32)], axis=1)

# city center
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped_0417.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)

X_0417 = pd.concat([X_0417, pd.DataFrame({"dist_center": dist_center}).astype(np.float32)], axis=1)
X_0417 = X_0417.fillna(0.0).astype(np.float32)

print("[15.10] After distance X_0417:", X_0417.shape)

# %% [markdown]
# ## 15.11 白名单清理（04→17版）

# %%
# 原始代码单元格索引：114
# ============================================================
# 15.11) X whitelist cleaning (04->17)
# ============================================================

import pandas as pd
import numpy as np

KEEP_X_COLS_0417 = [
    # syntax 2004 (if exists)
    'Int_2004','Int500_2004','Int1000_2004','Int2000_2004',
    'NACH_2004','NACH500_2004','NACH1000_2004','NACH2000_2004',
    'NAIN_2004','NAIN500_2004','NAIN1000_2004','NAIN2000_2004',

    # distances
    'dist_trans_2004','dist_public_2004','dist_center',

    # LU one-hot（含缺失）
    'LU2004_公共空间类','LU2004_公服设施类','LU2004_商业类','LU2004_基础设施类','LU2004_居住类','LU2004_工业类','LU2004_缺失',

    # numeric inputs (2004)
    'BCR_2004','FAR_2004','Hmean_2004',
]

# add neighbor cnt columns dynamically (robust: keep all nbr2004_cnt_*)
KEEP_X_COLS_0417 += [c for c in X_0417.columns if str(c).startswith("nbr2004_cnt_")]

X_0417 = X_0417.copy()
X_0417.columns = X_0417.columns.map(str)
X_0417 = X_0417.loc[:, ~pd.Index(X_0417.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS_0417 if c in X_0417.columns]
missing = [c for c in KEEP_X_COLS_0417 if c not in X_0417.columns]

print(f"[15.11][X-Clean] before={X_0417.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("Missing whitelist cols (likely syntax field names differ, or LU one-hot differs):")
    for c in missing[:120]:
        print(" -", c)

X_0417 = X_0417.loc[:, present].fillna(0.0).astype(np.float32)
assert X_0417.shape[0] == len(df_all_0417)
print("[15.11][X-Clean] final X_0417:", X_0417.shape)

# %% [markdown]
# ## 15.12 GNN multi-task（全图训练，pool 内分层切分）

# %%
# 原始代码单元格索引：116
# ============================================================
# 15.12) GNN multi-task (04->17) — supervise on TRAINABLE pool only
# Output: data_0417, model_0417
# ============================================================

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler

USE_EDGE_WEIGHTS = True
ALPHA = 1.5
BETA_BCR = 0.3
BETA_H = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- adjacency (all nodes) ----
minx, miny, maxx, maxy = grid_clipped_0417.total_bounds
cell_size = float(res)

cent = grid_clipped_0417.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped_0417["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_0417["cell_id"].tolist())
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

cid_order = df_all_0417["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all_0417)
assert X_0417.shape[0] == N

# ---- assemble data ----
x = torch.tensor(X_0417.values, dtype=torch.float32)
y_cls = torch.tensor(y_land_0417, dtype=torch.long)               # missing = -1 (but excluded by pool split)
y_bcr = torch.tensor(y_bcr_0417, dtype=torch.float32).unsqueeze(1)
y_h   = torch.tensor(y_h_0417, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag_0417, dtype=torch.long)

data_0417 = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
data_0417.y_cls = y_cls
data_0417.y_bcr = y_bcr
data_0417.y_h   = y_h
data_0417.updated = updated_tensor

# ---- split on TRAINABLE pool only (stratify by updated) ----
rng = np.random.default_rng(42)
pool = (df_all_0417["trainable_2004_2017"].values == 1)
idx_all = np.where(pool)[0]
upd_sub = updated_flag_0417[idx_all]

idx_tr, idx_te = [], []
for g in [0, 1]:
    grp = idx_all[upd_sub == g]
    perm = rng.permutation(grp)
    n_te = int(0.2 * len(grp))
    idx_te.append(perm[:n_te])
    idx_tr.append(perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask = torch.zeros(N, dtype=torch.bool)
test_mask  = torch.zeros(N, dtype=torch.bool)
train_mask[idx_tr] = True
test_mask[idx_te]  = True

data_0417.train_mask = train_mask
data_0417.test_mask  = test_mask

print(f"[15.12][Split-Trainable] N={N} | pool={len(idx_all)} | Train={int(train_mask.sum())} | Test={int(test_mask.sum())}")
print("  updated ratio in pool:", float(updated_flag_0417[idx_all].mean()) if len(idx_all) else None)

# ---- scale continuous features only ----
binary_cols = [c for c in X_0417.columns if c.startswith(("LU2004_",))]
cont_cols = [c for c in X_0417.columns if c not in set(binary_cols)]

scaler = StandardScaler()
scaler.fit(X_0417.loc[idx_tr, cont_cols])

X_scaled = X_0417.copy()
X_scaled.loc[:, cont_cols] = scaler.transform(X_0417[cont_cols])
X_0417 = X_scaled.astype(np.float32)

data_0417.x = torch.tensor(X_0417.values, dtype=torch.float32)

print(f"[15.12][Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---- class weights (on train) ----
y_train_np = y_land_0417[idx_tr]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id_0417))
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

model_0417 = MultiTaskGCN(data_0417.x.shape[1], hid=128, num_classes=len(cls_to_id_0417)).to(device)
opt = torch.optim.Adam(model_0417.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss = torch.nn.MSELoss()

data_0417 = data_0417.to(device)
cls_weights = cls_weights.to(device)

@torch.no_grad()
def eval_groups_0417():
    model_0417.eval()
    logits, bcr, hh, _ = model_0417(data_0417.x, data_0417.edge_index, data_0417.edge_weight)
    test_ids = torch.where(data_0417.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data_0417.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()

    mse_b = mse_loss(bcr[test_ids], data_0417.y_bcr[test_ids]).item()
    mse_h = mse_loss(hh[test_ids], data_0417.y_h[test_ids]).item()

    upd_mask = data_0417.updated[test_ids] == 1
    nup_mask = data_0417.updated[test_ids] == 0

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data_0417.y_cls[idx]
        return (p == t).float().mean().item()

    return acc_all, mse_b, mse_h, acc(upd_mask), acc(nup_mask)

best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model_0417.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model_0417(data_0417.x, data_0417.edge_index, data_0417.edge_weight)

    fl = focal_loss(logits[data_0417.train_mask], data_0417.y_cls[data_0417.train_mask], class_weight=cls_weights)
    loss_b = mse_loss(bcr[data_0417.train_mask], data_0417.y_bcr[data_0417.train_mask])
    loss_h = mse_loss(hh[data_0417.train_mask],  data_0417.y_h[data_0417.train_mask])

    loss = ALPHA*fl + BETA_BCR*loss_b + BETA_H*loss_h
    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups_0417()
        HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
        print(f"[15.12] Ep{epoch:03d} loss={loss:.4f} acc={acc_all:.3f} upd={acc_upd:.3f} nup={acc_nup:.3f} HM={HM:.3f}")
        if HM > best["score"]:
            best["score"] = HM
            best["state"] = {k: v.cpu().clone() for k, v in model_0417.state_dict().items()}

model_0417.load_state_dict(best["state"])
acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups_0417()
HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
print("\n[15.12] ===== Best HM =====")
print(f"Acc={acc_all:.3f} | upd={acc_upd:.3f} | nup={acc_nup:.3f} | HM={HM:.3f}")

# %% [markdown]
# ## 15.13 更新潜力二分类（XGB，pool only）

# %%
# 原始代码单元格索引：118
# ============================================================
# 15.13 2004 -> 2017 Update-potential binary model
# Input: GNN embedding h + cleaned tabular features X_0417
# Target: updated_2004_2017 = transform or renewal
# Scope: 六大类 -> 六大类 only
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1513 = ["data_0417", "model_0417", "df_all_0417", "X_0417"]
missing_1513 = [k for k in need_1513 if k not in globals()]
if missing_1513:
    raise RuntimeError(f"[15.13] Missing required vars: {missing_1513}")

# ---- get GNN embeddings ----
model_0417.eval()
with torch.no_grad():
    out_0417 = model_0417(
        data_0417.x,
        data_0417.edge_index,
        data_0417.edge_weight,
    )

    # old one-year MultiTaskGCN returns (..., h)
    if isinstance(out_0417, (tuple, list)):
        h_0417 = out_0417[-1].detach().cpu().numpy().astype(np.float32)
    elif hasattr(model_0417, "embedding"):
        h_0417 = model_0417.embedding.detach().cpu().numpy().astype(np.float32)
    else:
        raise RuntimeError("[15.13] Cannot extract embedding h from model_0417 output.")

# ---- build Z = [h || X] ----
X_0417 = X_0417.copy()
X_0417.columns = X_0417.columns.map(str)
X_0417 = X_0417.loc[:, ~pd.Index(X_0417.columns).duplicated(keep="last")].copy()

X_np_0417 = X_0417.values.astype(np.float32)

if h_0417.shape[0] != X_np_0417.shape[0]:
    raise RuntimeError(
        f"[15.13] Embedding rows != X rows: h={h_0417.shape}, X={X_np_0417.shape}"
    )

Z_full_2017 = np.hstack([h_0417, X_np_0417]).astype(np.float32)
Z_full_2017 = np.nan_to_num(Z_full_2017, nan=0.0, posinf=0.0, neginf=0.0)

emb_names_0417 = [f"emb_{i}" for i in range(h_0417.shape[1])]
feat_names_2017 = emb_names_0417 + list(X_0417.columns)

# compatibility names for later SHAP / visualization
Z_0417 = Z_full_2017
feat_names_0417 = feat_names_2017

# ---- train / test index from data masks ----
train_mask_np_0417 = data_0417.train_mask.detach().cpu().numpy().astype(bool)
test_mask_np_0417 = data_0417.test_mask.detach().cpu().numpy().astype(bool)

idx_tr_0417_arr = np.where(train_mask_np_0417)[0]
idx_te_0417_arr = np.where(test_mask_np_0417)[0]

# compatibility names
idx_tr_0417 = idx_tr_0417_arr
idx_te_0417 = idx_te_0417_arr

scope_arr_2017 = df_all_0417["scope_2004_2017"].fillna(0).astype(int).values.astype(bool)

idx_tr_scope_2017 = idx_tr_0417_arr[scope_arr_2017[idx_tr_0417_arr]]
idx_te_scope_2017 = idx_te_0417_arr[scope_arr_2017[idx_te_0417_arr]]

y_update_2017 = df_all_0417["updated_2004_2017"].fillna(0).astype(int).values

Z_tr_update_2017 = Z_full_2017[idx_tr_scope_2017]
Z_te_update_2017 = Z_full_2017[idx_te_scope_2017]

y_tr_update_2017 = y_update_2017[idx_tr_scope_2017]
y_te_update_2017 = y_update_2017[idx_te_scope_2017]

print("[15.13] Z_full_2017:", Z_full_2017.shape)
print("[15.13] Scope train:", len(idx_tr_scope_2017), "| Scope test:", len(idx_te_scope_2017))
print("[15.13] y_train updated ratio:", float(y_tr_update_2017.mean()) if len(y_tr_update_2017) else None)

if len(np.unique(y_tr_update_2017)) < 2:
    raise RuntimeError(
        "[15.13] Update-potential training set has only one class. "
        "Please check scope/update labels in 15.6."
    )

# ---- class-balanced sample weight ----
pos_ratio_2017 = float(y_tr_update_2017.mean())
w_pos_2017 = 0.5 / max(pos_ratio_2017, 1e-6)
w_neg_2017 = 0.5 / max(1.0 - pos_ratio_2017, 1e-6)

sample_weight_2017 = np.where(
    y_tr_update_2017 == 1,
    w_pos_2017,
    w_neg_2017,
).astype(np.float32)

# ---- train update-potential model ----
xgb_potential_2017 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

xgb_potential_2017.fit(
    Z_tr_update_2017,
    y_tr_update_2017,
    sample_weight=sample_weight_2017,
    eval_set=[(Z_te_update_2017, y_te_update_2017)],
    verbose=False,
)

potential_prob_2017_test = xgb_potential_2017.predict_proba(Z_te_update_2017)[:, 1]
potential_pred_2017_test = (potential_prob_2017_test >= UPDATE_TAU_2017).astype(int)

potential_prob_2017_full = xgb_potential_2017.predict_proba(Z_full_2017)[:, 1]
potential_pred_2017_full = (potential_prob_2017_full >= UPDATE_TAU_2017).astype(int)

acc_2017 = accuracy_score(y_te_update_2017, potential_pred_2017_test)
auc_2017 = (
    roc_auc_score(y_te_update_2017, potential_prob_2017_test)
    if len(np.unique(y_te_update_2017)) > 1
    else float("nan")
)

print()
print("===== 2004 -> 2017 Update-potential model =====")
print("Update threshold:", UPDATE_TAU_2017)
print("Accuracy:", round(acc_2017, 4))
print("AUC:", round(auc_2017, 4) if np.isfinite(auc_2017) else "nan")
print()
print(classification_report(
    y_te_update_2017,
    potential_pred_2017_test,
    target_names=["not_updated", "updated"],
    digits=4,
    zero_division=0,
))
print(confusion_matrix(y_te_update_2017, potential_pred_2017_test))

# ---- save model ----
model_dir_2017 = os.path.join(DATA_DIR, "Models_2017")
os.makedirs(model_dir_2017, exist_ok=True)

potential_model_path_2017 = os.path.join(
    model_dir_2017,
    "xgb_potential_2017_revised_two_line_scope.json",
)
xgb_potential_2017.save_model(potential_model_path_2017)
print("Saved:", potential_model_path_2017)

# compatibility names
xgb_potential = xgb_potential_2017
xgb_potential_0417 = xgb_potential_2017

# %% [markdown]
# ## 15.14 Z=[h||X] + multiclass head (early stopping)（用于 SHAP-ready）

# %%
# 原始代码单元格索引：120
# ============================================================
# 15.14 2004 -> 2017 Transform-only target LU classifier
# Train only on true transform cells in scope.
#
# 适配旧一年份代码：
#   df_all_0417["LU_2017"] 是中文类别
#   cls_to_id_0417: 中文类别 -> global class id
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1514 = [
    "df_all_0417",
    "Z_full_2017",
    "idx_tr_0417_arr",
    "idx_te_0417_arr",
    "cls_to_id_0417",
    "id_to_cls_0417",
]
missing_1514 = [k for k in need_1514 if k not in globals()]
if missing_1514:
    raise RuntimeError(f"[15.14] Missing required vars: {missing_1514}")

# y target: 2017 LU as global numeric id
y_lu_global_2017 = df_all_0417["LU_2017"].map(
    lambda x: cls_to_id_0417.get(x, -1)
).astype(int).values

base_lu_global_2017_for_train = df_all_0417["LU_2004"].map(
    lambda x: cls_to_id_0417.get(x, -1)
).astype(int).values

# ---- true transform cells in scope ----
transform_mask_full_2017 = (
    df_all_0417["scope_2004_2017"].eq(1)
    & df_all_0417["update_type_2004_2017"].eq("transform")
    & (y_lu_global_2017 >= 0)
).values

transform_train_idx_2017 = idx_tr_0417_arr[
    transform_mask_full_2017[idx_tr_0417_arr]
]

transform_test_idx_2017 = idx_te_0417_arr[
    transform_mask_full_2017[idx_te_0417_arr]
]

if len(transform_train_idx_2017) == 0:
    raise RuntimeError("[15.14] No transform cells in training set. Please check 15.6 labels and train split.")

# ---- local class mapping for XGBoost ----
global_classes_2017 = np.sort(np.unique(y_lu_global_2017[transform_train_idx_2017]))

local_to_global_2017 = {i: int(g) for i, g in enumerate(global_classes_2017)}
global_to_local_2017 = {int(g): i for i, g in local_to_global_2017.items()}
num_local_classes_2017 = len(local_to_global_2017)

y_tr_transform_global_2017 = y_lu_global_2017[transform_train_idx_2017]
y_te_transform_global_2017 = y_lu_global_2017[transform_test_idx_2017]

y_tr_transform_local_2017 = np.array(
    [global_to_local_2017[int(v)] for v in y_tr_transform_global_2017],
    dtype=int
)

test_known_mask_2017 = np.array(
    [int(v) in global_to_local_2017 for v in y_te_transform_global_2017],
    dtype=bool
)

Z_tr_transform_2017 = Z_full_2017[transform_train_idx_2017]
Z_te_transform_2017 = Z_full_2017[transform_test_idx_2017]

print("===== 2004 -> 2017 Transform-only LU classifier =====")
print("Transform train cells:", len(transform_train_idx_2017))
print("Transform test cells:", len(transform_test_idx_2017))
print("Global classes in train:", global_classes_2017)
print("Local -> global:", local_to_global_2017)
print("Local class names:", {k: id_to_cls_0417.get(v, str(v)) for k, v in local_to_global_2017.items()})
print()

if num_local_classes_2017 < 2:
    raise RuntimeError(
        "[15.14] Transform-only classifier has fewer than 2 target classes in training set. "
        "This stage cannot train a multiclass XGBoost model."
    )

clf_transform_2017 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="multi:softprob",
    num_class=num_local_classes_2017,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

clf_transform_2017.fit(Z_tr_transform_2017, y_tr_transform_local_2017)

pred_transform_local_2017_test = clf_transform_2017.predict(Z_te_transform_2017).astype(int)
pred_transform_global_2017_test = np.array(
    [local_to_global_2017[int(v)] for v in pred_transform_local_2017_test],
    dtype=int
)

if len(transform_test_idx_2017) > 0 and test_known_mask_2017.sum() > 0:
    print("[Transform target-LU accuracy, known classes only]")
    print(round(accuracy_score(
        y_te_transform_global_2017[test_known_mask_2017],
        pred_transform_global_2017_test[test_known_mask_2017],
    ), 4))
    print()

    label_names_2017 = [
        id_to_cls_0417.get(int(g), str(g))
        for g in global_classes_2017
    ]

    print(classification_report(
        y_te_transform_global_2017[test_known_mask_2017],
        pred_transform_global_2017_test[test_known_mask_2017],
        labels=list(global_classes_2017),
        target_names=label_names_2017,
        digits=4,
        zero_division=0,
    ))

    cm_transform_2017 = confusion_matrix(
        y_te_transform_global_2017[test_known_mask_2017],
        pred_transform_global_2017_test[test_known_mask_2017],
        labels=list(global_classes_2017),
    )

    print(pd.DataFrame(
        cm_transform_2017,
        index=[f"True_{n}" for n in label_names_2017],
        columns=[f"Pred_{n}" for n in label_names_2017],
    ))
else:
    print("No known-class transform cells in test set.")

# compatibility names for following cells
clf2_skl_2017 = clf_transform_2017
clf2_skl_upd_2017 = clf_transform_2017
clf2_skl_0417 = clf_transform_2017
clf2_skl_upd_0417 = clf_transform_2017

Z_tr = Z_tr_transform_2017
Z_te = Z_te_transform_2017

# %% [markdown]
# ## 15.15 Two-stage gating

# %%
# 原始代码单元格索引：122
# ============================================================
# 15.15 2004 -> 2017 FAR / BCR regressors
# Train on scope train cells.
# Predict final FAR_2017 / BCR_2017 for all cells.
#
# 兼容旧 sklearn:
#   不使用 mean_squared_error(..., squared=False)
# ============================================================

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

need_1515 = [
    "df_all_0417",
    "Z_full_2017",
    "idx_tr_scope_2017",
    "idx_te_scope_2017",
    "model_dir_2017",
]
missing_1515 = [k for k in need_1515 if k not in globals()]
if missing_1515:
    raise RuntimeError(f"[15.15] Missing required vars: {missing_1515}")

reg_train_idx_2017 = idx_tr_scope_2017
reg_test_idx_2017 = idx_te_scope_2017

y_far_2017 = df_all_0417["FAR_2017"].astype(float).values
y_bcr_2017 = df_all_0417["BCR_2017"].astype(float).values

valid_far_train_2017 = np.isfinite(y_far_2017[reg_train_idx_2017])
valid_far_test_2017 = np.isfinite(y_far_2017[reg_test_idx_2017])

valid_bcr_train_2017 = np.isfinite(y_bcr_2017[reg_train_idx_2017])
valid_bcr_test_2017 = np.isfinite(y_bcr_2017[reg_test_idx_2017])

if valid_far_train_2017.sum() == 0:
    raise RuntimeError("[15.15] No valid FAR training samples.")
if valid_bcr_train_2017.sum() == 0:
    raise RuntimeError("[15.15] No valid BCR training samples.")

far_reg_2017 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

bcr_reg_2017 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

far_reg_2017.fit(
    Z_full_2017[reg_train_idx_2017[valid_far_train_2017]],
    y_far_2017[reg_train_idx_2017[valid_far_train_2017]],
)

bcr_reg_2017.fit(
    Z_full_2017[reg_train_idx_2017[valid_bcr_train_2017]],
    y_bcr_2017[reg_train_idx_2017[valid_bcr_train_2017]],
)

far_pred_2017_full = far_reg_2017.predict(Z_full_2017)
bcr_pred_2017_full = bcr_reg_2017.predict(Z_full_2017)

far_pred_2017_full = np.clip(far_pred_2017_full, 0, None)
bcr_pred_2017_full = np.clip(bcr_pred_2017_full, 0, None)

far_pred_2017_test = far_pred_2017_full[reg_test_idx_2017]
bcr_pred_2017_test = bcr_pred_2017_full[reg_test_idx_2017]

def _rmse_compat(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

print("===== 2004 -> 2017 FAR / BCR regression =====")

print("[FAR, scope test only]")
if valid_far_test_2017.sum() > 0:
    y_far_true_test_2017 = y_far_2017[reg_test_idx_2017[valid_far_test_2017]]
    y_far_pred_test_2017 = far_pred_2017_test[valid_far_test_2017]

    print("MAE :", mean_absolute_error(y_far_true_test_2017, y_far_pred_test_2017))
    print("RMSE:", _rmse_compat(y_far_true_test_2017, y_far_pred_test_2017))
    print("R2  :", r2_score(y_far_true_test_2017, y_far_pred_test_2017))
else:
    print("No valid FAR test samples.")

print()
print("[BCR, scope test only]")
if valid_bcr_test_2017.sum() > 0:
    y_bcr_true_test_2017 = y_bcr_2017[reg_test_idx_2017[valid_bcr_test_2017]]
    y_bcr_pred_test_2017 = bcr_pred_2017_test[valid_bcr_test_2017]

    print("MAE :", mean_absolute_error(y_bcr_true_test_2017, y_bcr_pred_test_2017))
    print("RMSE:", _rmse_compat(y_bcr_true_test_2017, y_bcr_pred_test_2017))
    print("R2  :", r2_score(y_bcr_true_test_2017, y_bcr_pred_test_2017))
else:
    print("No valid BCR test samples.")

far_model_path_2017 = os.path.join(
    model_dir_2017,
    "xgb_far_2017_revised_two_line_scope.json",
)
bcr_model_path_2017 = os.path.join(
    model_dir_2017,
    "xgb_bcr_2017_revised_two_line_scope.json",
)

far_reg_2017.save_model(far_model_path_2017)
bcr_reg_2017.save_model(bcr_model_path_2017)

print()
print("Saved:", far_model_path_2017)
print("Saved:", bcr_model_path_2017)

# %% [markdown]
# ## 15.6 2004 -> 2017 Revised two-line final inference

# %%
# 原始代码单元格索引：124
# ============================================================
# 15.6 2004 -> 2017 Revised two-line final inference
# Logic:
#   1. update potential gate selects possible updated cells
#   2. transform-only LU classifier predicts target LU
#   3. if predicted LU != base LU -> transform
#   4. if predicted LU == base LU and predicted FAR/BCR changed -> renewal
#   5. otherwise none
#   6. out-of-scope remains out_of_scope
#
# 适配旧一年份代码：
#   LU_2004 / LU_2017 是中文类别，不能 astype(int)
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

need_15155 = [
    "df_all_0417",
    "Z_full_2017",
    "xgb_potential_2017",
    "clf_transform_2017",
    "local_to_global_2017",
    "cls_to_id_0417",
    "id_to_cls_0417",
    "far_pred_2017_full",
    "bcr_pred_2017_full",
    "idx_te_scope_2017",
]
missing_15155 = [k for k in need_15155 if k not in globals()]
if missing_15155:
    raise RuntimeError(f"[15.15.5] Missing required vars: {missing_15155}")

pred_df_all_2017 = df_all_0417.copy()

# ---- LU text/id mapping ----
base_lu_name_2017 = pred_df_all_2017["LU_2004"].astype(str).values
true_lu_name_2017 = pred_df_all_2017["LU_2017"].astype(str).values

base_lu_global_2017 = pred_df_all_2017["LU_2004"].map(
    lambda x: cls_to_id_0417.get(x, -1)
).astype(int).values

true_lu_global_2017 = pred_df_all_2017["LU_2017"].map(
    lambda x: cls_to_id_0417.get(x, -1)
).astype(int).values

scope_full_2017 = pred_df_all_2017["scope_2004_2017"].fillna(0).astype(int).values.astype(bool)

# ---- update gate ----
potential_prob_2017_full = xgb_potential_2017.predict_proba(Z_full_2017)[:, 1]
potential_gate_2017_full = potential_prob_2017_full >= UPDATE_TAU_2017

# ---- transform LU prediction ----
pred_transform_local_2017_full = clf_transform_2017.predict(Z_full_2017).astype(int)

pred_transform_global_2017_full = np.array(
    [local_to_global_2017[int(v)] for v in pred_transform_local_2017_full],
    dtype=int,
)

pred_transform_name_2017_full = np.array(
    [id_to_cls_0417.get(int(v), "缺失") for v in pred_transform_global_2017_full],
    dtype=object,
)

# ---- intensity prediction ----
base_far_2004 = pred_df_all_2017["FAR_2004"].astype(float).values
base_bcr_2004 = pred_df_all_2017["BCR_2004"].astype(float).values

pred_far_ratio_2004_2017 = (
    np.abs(far_pred_2017_full - base_far_2004)
    / np.maximum(np.abs(base_far_2004), 1e-6)
)

pred_bcr_ratio_2004_2017 = (
    np.abs(bcr_pred_2017_full - base_bcr_2004)
    / np.maximum(np.abs(base_bcr_2004), 1e-6)
)

pred_intensity_changed_2004_2017 = (
    (pred_far_ratio_2004_2017 >= INTENSITY_TAU_2017)
    | (pred_bcr_ratio_2004_2017 >= INTENSITY_TAU_2017)
)

# ---- final rule ----
pred_update_type_2004_2017 = np.full(len(pred_df_all_2017), "out_of_scope", dtype=object)

pred_lu_global_2017 = base_lu_global_2017.copy()
pred_lu_name_2017 = base_lu_name_2017.copy().astype(object)

in_scope_selected_2017 = scope_full_2017 & potential_gate_2017_full

# transform: selected + predicted target LU differs from base LU
pred_is_transform_2017 = (
    in_scope_selected_2017
    & (pred_transform_name_2017_full != base_lu_name_2017)
)

# renewal: selected + predicted target LU inherits base LU + FAR/BCR changed
pred_is_renewal_2017 = (
    in_scope_selected_2017
    & (pred_transform_name_2017_full == base_lu_name_2017)
    & pred_intensity_changed_2004_2017
)

pred_is_none_2017 = (
    scope_full_2017
    & (~pred_is_transform_2017)
    & (~pred_is_renewal_2017)
)

pred_update_type_2004_2017[pred_is_none_2017] = "none"
pred_update_type_2004_2017[pred_is_transform_2017] = "transform"
pred_update_type_2004_2017[pred_is_renewal_2017] = "renewal"

pred_lu_global_2017[pred_is_transform_2017] = pred_transform_global_2017_full[pred_is_transform_2017]
pred_lu_name_2017[pred_is_transform_2017] = pred_transform_name_2017_full[pred_is_transform_2017]

# ---- write prediction columns ----
pred_df_all_2017["potential_update_prob_2004_2017"] = potential_prob_2017_full
pred_df_all_2017["potential_update_gate_2004_2017"] = potential_gate_2017_full.astype(int)

pred_df_all_2017["pred_transform_LU_2017"] = pred_transform_global_2017_full
pred_df_all_2017["pred_transform_LU_2017_name"] = pred_transform_name_2017_full

pred_df_all_2017["pred_LU_2017"] = pred_lu_global_2017
pred_df_all_2017["pred_LU_2017_name"] = pred_lu_name_2017

pred_df_all_2017["pred_FAR_2017"] = far_pred_2017_full
pred_df_all_2017["pred_BCR_2017"] = bcr_pred_2017_full

pred_df_all_2017["pred_far_ratio_2004_2017"] = pred_far_ratio_2004_2017
pred_df_all_2017["pred_bcr_ratio_2004_2017"] = pred_bcr_ratio_2004_2017
pred_df_all_2017["pred_intensity_changed_2004_2017"] = pred_intensity_changed_2004_2017.astype(int)

pred_df_all_2017["true_update_type_2004_2017"] = pred_df_all_2017["update_type_2004_2017"]
pred_df_all_2017["pred_update_type_2004_2017"] = pred_update_type_2004_2017

pred_df_all_2017["base_LU_2004_map"] = base_lu_name_2017
pred_df_all_2017["true_LU_2017_map"] = true_lu_name_2017
pred_df_all_2017["pred_transform_LU_2017_map"] = pred_transform_name_2017_full
pred_df_all_2017["final_LU_2017_map"] = pred_lu_name_2017

# ---- scope test evaluation ----
test_scope_eval_idx_2017 = np.asarray(idx_te_scope_2017, dtype=int)

true_type_test_2017 = pred_df_all_2017.loc[
    test_scope_eval_idx_2017, "true_update_type_2004_2017"
].astype(str).values

pred_type_test_2017 = pred_df_all_2017.loc[
    test_scope_eval_idx_2017, "pred_update_type_2004_2017"
].astype(str).values

true_lu_test_2017 = true_lu_name_2017[test_scope_eval_idx_2017]
pred_lu_test_2017 = pred_lu_name_2017[test_scope_eval_idx_2017]

true_updated_test_2017 = pred_df_all_2017.loc[
    test_scope_eval_idx_2017, "updated_2004_2017"
].astype(int).values

final_updated_test_2017 = np.isin(pred_type_test_2017, ["transform", "renewal"]).astype(int)

transform_test_mask_2017 = true_type_test_2017 == "transform"
renewal_test_mask_2017 = true_type_test_2017 == "renewal"
none_test_mask_2017 = true_type_test_2017 == "none"

print("===== Suzhou 2004 -> 2017 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_full_2017.sum())} / {len(pred_df_all_2017)}")
print(f"Update threshold        = {UPDATE_TAU_2017:.2f}")
print(f"FAR/BCR change threshold= {INTENSITY_TAU_2017:.2f}")
print()

print("[LU prediction accuracy, scope test only]")
print("Overall LU Acc                  =", round(accuracy_score(true_lu_test_2017, pred_lu_test_2017), 4))

if transform_test_mask_2017.sum() > 0:
    print("Transform target-LU Acc          =", round(accuracy_score(
        true_lu_test_2017[transform_test_mask_2017],
        pred_lu_test_2017[transform_test_mask_2017],
    ), 4))
else:
    print("Transform target-LU Acc          = NA")

if renewal_test_mask_2017.sum() > 0:
    print("Renewal LU-inheritance Acc       =", round(accuracy_score(
        true_lu_test_2017[renewal_test_mask_2017],
        pred_lu_test_2017[renewal_test_mask_2017],
    ), 4), " <-- 仅作参考，不作为 Renewal 模型准确率")
else:
    print("Renewal LU-inheritance Acc       = NA  <-- 仅作参考，不作为 Renewal 模型准确率")

if none_test_mask_2017.sum() > 0:
    print("Non-updated LU-inheritance Acc   =", round(accuracy_score(
        true_lu_test_2017[none_test_mask_2017],
        pred_lu_test_2017[none_test_mask_2017],
    ), 4), " <-- 仅作参考")
else:
    print("Non-updated LU-inheritance Acc   = NA  <-- 仅作参考")

print()
print("[Updated detection, scope test only]")
print("Potential-gate Updated Acc       =", round(accuracy_score(
    true_updated_test_2017,
    potential_gate_2017_full[test_scope_eval_idx_2017].astype(int),
), 4))
print("Final-rule Updated Acc           =", round(accuracy_score(
    true_updated_test_2017,
    final_updated_test_2017,
), 4))
print("Gate positive but final none     =", int((
    potential_gate_2017_full[test_scope_eval_idx_2017]
    & (pred_type_test_2017 == "none")
).sum()))

print()
print("[Update type classification: None / Transform / Renewal, scope test only]")
labels_type_2017 = ["none", "transform", "renewal"]

print(classification_report(
    true_type_test_2017,
    pred_type_test_2017,
    labels=labels_type_2017,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0,
))

cm_2017 = confusion_matrix(
    true_type_test_2017,
    pred_type_test_2017,
    labels=labels_type_2017,
)

cm_2017_df = pd.DataFrame(
    cm_2017,
    index=["True_none", "True_transform", "True_renewal"],
    columns=["Pred_none", "Pred_transform", "Pred_renewal"],
)

print(cm_2017_df)

report_2017 = classification_report(
    true_type_test_2017,
    pred_type_test_2017,
    labels=labels_type_2017,
    target_names=["none", "transform", "renewal"],
    output_dict=True,
    zero_division=0,
)

metric_by_type_2017 = pd.DataFrame([
    {
        "type": k,
        "precision": report_2017[k]["precision"],
        "recall": report_2017[k]["recall"],
        "f1": report_2017[k]["f1-score"],
        "support": report_2017[k]["support"],
    }
    for k in ["none", "transform", "renewal"]
])

print()
print("[Metric by update type]")
print(metric_by_type_2017)

print()
print("[Test counts: true type]")
print(pd.Series(true_type_test_2017).value_counts())

print()
print("[Test counts: predicted type]")
print(pd.Series(pred_type_test_2017).value_counts())

print()
print("[Full-node predicted type counts, with out_of_scope]")
print(pred_df_all_2017["pred_update_type_2004_2017"].value_counts())

pred_df_full_2017 = pred_df_all_2017.copy()
pred_df_2017 = pred_df_all_2017.loc[test_scope_eval_idx_2017].copy()

# compatibility names
pred_df_all = pred_df_all_2017

print()
print("pred_df_2017:", pred_df_2017.shape)

# %% [markdown]
# ## 15.17 可视化

# %%
# 原始代码单元格索引：126
# ============================================================
# 15.17) Scope-limited revised two-line visualization for Suzhou 2004 -> 2017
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_2017 = os.path.join(DATA_DIR, "Exports_2017", "revised_two_line_2017_scope")
os.makedirs(EXPORT_DIR_2017, exist_ok=True)

need_vars = [
    "grid_clipped_0417",
    "df_all_0417",
    "pred_df_all_2017",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.16] Missing required variables: {missing}. Please run revised Sections 15.6-15.15.5 first.")

grid_vis_2017 = grid_clipped_0417.copy()
pred_vis_2017 = pred_df_all_2017.copy()

grid_vis_2017["cell_id"] = grid_vis_2017["cell_id"].astype(int)
df_all_0417["cell_id"] = df_all_0417["cell_id"].astype(int)
pred_vis_2017["cell_id"] = pred_vis_2017["cell_id"].astype(int)

print("[15.16 spatial sanity]")
print("grid_clipped_0417:", len(grid_vis_2017))
print("df_all_0417:", len(df_all_0417))
print("pred_df_all_2017:", len(pred_vis_2017))

grid_ids_2017 = set(grid_vis_2017["cell_id"].tolist())
df_ids_2017 = set(df_all_0417["cell_id"].tolist())
pred_ids_2017 = set(pred_vis_2017["cell_id"].tolist())

print("grid ids not in df_all_0417:", len(grid_ids_2017 - df_ids_2017))
print("grid ids not in pred_df_all_2017:", len(grid_ids_2017 - pred_ids_2017))

if len(grid_ids_2017 - df_ids_2017) > 0:
    raise RuntimeError("[15.16] grid_clipped_0417 and df_all_0417 are not aligned. Please rerun Sections 15.3-15.6.")
if len(grid_ids_2017 - pred_ids_2017) > 0:
    raise RuntimeError("[15.16] grid_clipped_0417 and pred_df_all_2017 are not aligned. Please rerun Section 15.15.5.")

def place_legend_below_2017(
    fig,
    ax,
    legend_items,
    ncol=3,
    y=-0.012,
    fontsize=11,
    bottom=0.08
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

def save_map_2017(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex_2017(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN_2017 = {
    "居住类":       rgb_to_hex_2017(255, 255, 45),
    "商业类":       rgb_to_hex_2017(255,   0,  0),
    "公服设施类":   rgb_to_hex_2017(255, 159, 127),
    "公共空间类":   rgb_to_hex_2017(  0, 255,  0),
    "基础设施类":   rgb_to_hex_2017(  0,  99, 128),
    "工业类":       rgb_to_hex_2017(187, 150, 116),
    "农林用地":     rgb_to_hex_2017(245, 248, 220),
    "村镇":         rgb_to_hex_2017(255, 211, 128),
    "水域":         rgb_to_hex_2017( 51, 142, 192),
    "预留用地":     rgb_to_hex_2017(255, 255, 255),
    "特殊用地":     rgb_to_hex_2017(133, 145,  86),
    "道路用地":     rgb_to_hex_2017(183, 183, 183),
    "缺失":         rgb_to_hex_2017(230, 230, 230),
}

CN2EN_2017 = {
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

SIX_CN_2017 = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

base_cols_2017 = [
    "cell_id",
    "LU_2004",
    "LU_2017",
    "FAR_2004",
    "BCR_2004",
    "FAR_2017",
    "BCR_2017",
    "scope_2004_2017",
    "is_scope_2004_2017",
    "updated_2004_2017",
    "update_type_2004_2017",
    "far_ratio_2004_2017",
    "bcr_ratio_2004_2017",
]
base_cols_2017 = [c for c in base_cols_2017 if c in df_all_0417.columns]

gdf_map_2017 = (
    grid_vis_2017[["cell_id", "geometry"]]
    .merge(df_all_0417[base_cols_2017], on="cell_id", how="left")
    .merge(pred_vis_2017, on="cell_id", how="left", suffixes=("", "_predtbl"))
)

for c in list(gdf_map_2017.columns):
    if c.endswith("_predtbl"):
        base_c = c.replace("_predtbl", "")
        if base_c not in gdf_map_2017.columns:
            gdf_map_2017[base_c] = gdf_map_2017[c]
        else:
            gdf_map_2017[base_c] = gdf_map_2017[base_c].combine_first(gdf_map_2017[c])
        gdf_map_2017 = gdf_map_2017.drop(columns=[c])

gdf_map_2017["scope_2004_2017"] = gdf_map_2017["scope_2004_2017"].fillna(0).astype(int)
gdf_map_2017["is_scope_2004_2017"] = gdf_map_2017["scope_2004_2017"].astype(bool)

if "true_update_type_2004_2017" not in gdf_map_2017.columns:
    gdf_map_2017["true_update_type_2004_2017"] = gdf_map_2017["update_type_2004_2017"]

gdf_map_2017["true_update_type_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].fillna("out_of_scope")
gdf_map_2017["pred_update_type_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].fillna("out_of_scope")

gdf_map_2017["RAW_2004"] = gdf_map_2017["LU_2004"].fillna("缺失").astype(str)
gdf_map_2017["OBS_2017"] = gdf_map_2017["LU_2017"].fillna("缺失").astype(str)
gdf_map_2017["pred_LU_2017"] = gdf_map_2017["pred_LU_2017"].fillna(gdf_map_2017["RAW_2004"])

if "pred_LU_2017_name" in gdf_map_2017.columns:
    gdf_map_2017["pred_LU_2017"] = gdf_map_2017["pred_LU_2017_name"].fillna(gdf_map_2017["RAW_2004"]).astype(str)

gdf_map_2017["true_far_ratio_2004_2017"] = gdf_map_2017["far_ratio_2004_2017"]
gdf_map_2017["true_bcr_ratio_2004_2017"] = gdf_map_2017["bcr_ratio_2004_2017"]

gdf_map_2017["is_pred_transform_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].eq("transform")
gdf_map_2017["is_pred_renewal_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].eq("renewal")
gdf_map_2017["is_pred_updated_any_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].isin(["transform", "renewal"])

gdf_map_2017["is_true_transform_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].eq("transform")
gdf_map_2017["is_true_renewal_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].eq("renewal")
gdf_map_2017["is_true_updated_any_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].isin(["transform", "renewal"])

gdf_map_2017["final_LU_2017_map"] = gdf_map_2017["RAW_2004"].astype(str)
gdf_map_2017.loc[gdf_map_2017["is_pred_transform_2004_2017"], "final_LU_2017_map"] = (
    gdf_map_2017.loc[gdf_map_2017["is_pred_transform_2004_2017"], "pred_LU_2017"].astype(str)
)

gdf_map_2017["plot_color_full_lu"] = gdf_map_2017["final_LU_2017_map"].map(lambda k: COLORS_CN_2017.get(k, FALLBACK))
gdf_map_2017.loc[~gdf_map_2017["is_scope_2004_2017"], "plot_color_full_lu"] = OUT_SCOPE_GREY

full_gdf_2017 = gdf_map_2017.copy()

# ---------- Map A: Predicted Transform-only LU ----------
plotA_2017 = gdf_map_2017.copy()
plotA_2017["plot_color"] = OUT_SCOPE_GREY
plotA_2017.loc[plotA_2017["is_scope_2004_2017"], "plot_color"] = GREY
plotA_2017.loc[plotA_2017["is_pred_transform_2004_2017"], "plot_color"] = (
    plotA_2017.loc[plotA_2017["is_pred_transform_2004_2017"], "pred_LU_2017"]
    .map(lambda k: COLORS_CN_2017.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA_2017.plot(color=plotA_2017["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2017) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present = plotA_2017.loc[plotA_2017["is_pred_transform_2004_2017"], "pred_LU_2017"].dropna().unique().tolist()
present = [k for k in SIX_CN_2017 if k in present]

legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=COLORS_CN_2017[k], edgecolor="none", label=CN2EN_2017.get(k, k))
    for k in present
]
place_legend_below_2017(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_2017, "map_2017_scope_pred_transform_only_LU.png")
save_map_2017(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB_2017 = gdf_map_2017.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB_2017.plot(color=plotB_2017["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2017) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=2004 Baseline", fontsize=14)
ax.set_axis_off()

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]
present_all = set(plotB_2017.loc[plotB_2017["is_scope_2004_2017"], "final_LU_2017_map"].dropna().unique().tolist())

legend_items = [
    Patch(facecolor=COLORS_CN_2017.get(k, FALLBACK), edgecolor="none", label=CN2EN_2017.get(k, k))
    for k in six_order + non_order
    if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below_2017(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR_2017, "map_2017_scope_full_extent_predicted_two_line_LU.png")
save_map_2017(fig, outB)

# ---------- Map C: Predicted-updated FAR ----------
plotC_2017 = gdf_map_2017.copy()
mask_pred_updated_any_2017 = plotC_2017["is_pred_updated_any_2004_2017"].astype(bool).values
plotC_2017["far_show"] = np.nan
plotC_2017.loc[mask_pred_updated_any_2017, "far_show"] = plotC_2017.loc[mask_pred_updated_any_2017, "pred_FAR_2017"].astype(float)

vals_far = plotC_2017["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC_2017.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC_2017.loc[plotC_2017["is_scope_2004_2017"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC_2017.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2017) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR_2017, "map_2017_scope_pred_updated_pred_FAR.png")
    save_map_2017(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- Map D: Predicted-updated BCR ----------
plotD_2017 = gdf_map_2017.copy()
plotD_2017["bcr_show"] = np.nan
plotD_2017.loc[mask_pred_updated_any_2017, "bcr_show"] = plotD_2017.loc[mask_pred_updated_any_2017, "pred_BCR_2017"].astype(float)

vals_bcr = plotD_2017["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD_2017.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD_2017.loc[plotD_2017["is_scope_2004_2017"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD_2017.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2017) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR_2017, "map_2017_scope_pred_updated_pred_BCR.png")
    save_map_2017(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- Map E: Predicted update type ----------
plotE_2017 = gdf_map_2017.copy()
UPDATE_TYPE_COLORS_2017 = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE_2017["plot_color_update_type"] = plotE_2017["pred_update_type_2004_2017"].map(
    lambda k: UPDATE_TYPE_COLORS_2017.get(k, OUT_SCOPE_GREY)
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE_2017.plot(color=plotE_2017["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (2004-2017)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2017(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR_2017, "map_2017_scope_pred_update_type_transform_renewal.png")
save_map_2017(fig, outE)

# ---------- Map F: Update type correctness ----------
plotF_2017 = gdf_map_2017.copy()
plotF_2017["type_correct_2004_2017"] = (
    plotF_2017["pred_update_type_2004_2017"].astype(str)
    == plotF_2017["true_update_type_2004_2017"].astype(str)
)

mask_scope_2017 = plotF_2017["is_scope_2004_2017"].astype(bool).values
mask_relevant_2017 = (
    mask_scope_2017
    & (
        plotF_2017["true_update_type_2004_2017"].isin(["transform", "renewal"])
        | plotF_2017["pred_update_type_2004_2017"].isin(["transform", "renewal"])
    ).values
)

plotF_2017["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF_2017.loc[mask_scope_2017, "plot_color_type_correct"] = GREY
plotF_2017.loc[mask_relevant_2017 & (plotF_2017["type_correct_2004_2017"] == True), "plot_color_type_correct"] = GREEN
plotF_2017.loc[mask_relevant_2017 & (plotF_2017["type_correct_2004_2017"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF_2017.plot(color=plotF_2017["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness (2004-2017)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2017(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR_2017, "map_2017_scope_update_type_correct_wrong.png")
save_map_2017(fig, outF)

# ---------- Map G: True-transform target LU correctness ----------
plotG_2017 = gdf_map_2017.copy()
mask_true_transform_2017 = plotG_2017["is_true_transform_2004_2017"].astype(bool).values

correct_transform_lu_2017 = np.zeros(len(plotG_2017), dtype=bool)
correct_transform_lu_2017[mask_true_transform_2017] = (
    (plotG_2017.loc[mask_true_transform_2017, "pred_update_type_2004_2017"].astype(str).values == "transform")
    & (
        plotG_2017.loc[mask_true_transform_2017, "pred_LU_2017"].astype(str).values
        == plotG_2017.loc[mask_true_transform_2017, "OBS_2017"].astype(str).values
    )
)

plotG_2017["is_correct_true_transform_LU_2017"] = pd.Series(pd.NA, index=plotG_2017.index, dtype="boolean")
plotG_2017.loc[mask_true_transform_2017, "is_correct_true_transform_LU_2017"] = correct_transform_lu_2017[mask_true_transform_2017]

plotG_2017["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG_2017.loc[plotG_2017["is_scope_2004_2017"], "plot_color_transform_lu_correct"] = GREY
plotG_2017.loc[mask_true_transform_2017 & correct_transform_lu_2017, "plot_color_transform_lu_correct"] = GREEN
plotG_2017.loc[mask_true_transform_2017 & (~correct_transform_lu_2017), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG_2017.plot(color=plotG_2017["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness (2017)\nScope: six-lineage to six-lineage", fontsize=13)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2017(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR_2017, "map_2017_scope_true_transform_LU_correct_wrong.png")
save_map_2017(fig, outG)

# ---------- Maps H-I: FAR/BCR intensity-change correctness ----------
INTENSITY_TAU_2017 = globals().get("UPDATE_TAU_2017", 0.20)

plotI_2017 = gdf_map_2017.copy()
scope_mask_2017 = plotI_2017["scope_2004_2017"].fillna(0).astype(int).astype(bool).values

true_far_ratio_2017 = pd.to_numeric(plotI_2017["true_far_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio_2017 = pd.to_numeric(plotI_2017["true_bcr_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio_2017 = pd.to_numeric(plotI_2017["pred_far_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio_2017 = pd.to_numeric(plotI_2017["pred_bcr_ratio_2004_2017"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change_2017 = (true_far_ratio_2017 >= INTENSITY_TAU_2017) | (true_bcr_ratio_2017 >= INTENSITY_TAU_2017)
pred_intensity_change_2017 = (pred_far_ratio_2017 >= INTENSITY_TAU_2017) | (pred_bcr_ratio_2017 >= INTENSITY_TAU_2017)

plotI_2017["true_intensity_change_2004_2017"] = np.where(scope_mask_2017, true_intensity_change_2017.astype(int), -1)
plotI_2017["pred_intensity_change_2004_2017"] = np.where(scope_mask_2017, pred_intensity_change_2017.astype(int), -1)

plotI_2017["far_ratio_abs_error_2004_2017"] = np.nan
plotI_2017["bcr_ratio_abs_error_2004_2017"] = np.nan
plotI_2017.loc[scope_mask_2017, "far_ratio_abs_error_2004_2017"] = np.abs(pred_far_ratio_2017[scope_mask_2017] - true_far_ratio_2017[scope_mask_2017])
plotI_2017.loc[scope_mask_2017, "bcr_ratio_abs_error_2004_2017"] = np.abs(pred_bcr_ratio_2017[scope_mask_2017] - true_bcr_ratio_2017[scope_mask_2017])

y_true_int_2017 = true_intensity_change_2017[scope_mask_2017].astype(int)
y_pred_int_2017 = pred_intensity_change_2017[scope_mask_2017].astype(int)

acc_int_2017 = accuracy_score(y_true_int_2017, y_pred_int_2017) if len(y_true_int_2017) else np.nan

report_int_2017 = classification_report(
    y_true_int_2017,
    y_pred_int_2017,
    labels=[0, 1],
    target_names=["No intensity change", "Intensity change >=20%"],
    digits=4,
    zero_division=0
)

cm_int_2017 = pd.DataFrame(
    confusion_matrix(y_true_int_2017, y_pred_int_2017, labels=[0, 1]),
    index=["True_no_change", "True_change"],
    columns=["Pred_no_change", "Pred_change"]
)

far_ratio_mae_2017 = float(np.nanmean(plotI_2017.loc[scope_mask_2017, "far_ratio_abs_error_2004_2017"]))
bcr_ratio_mae_2017 = float(np.nanmean(plotI_2017.loc[scope_mask_2017, "bcr_ratio_abs_error_2004_2017"]))

print("\n===== FAR/BCR intensity-change evaluation | 2004 -> 2017 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_2017:.2f}")
print(f"Intensity-change Accuracy = {acc_int_2017:.4f}")
print(f"FAR change-ratio MAE      = {far_ratio_mae_2017:.4f}")
print(f"BCR change-ratio MAE      = {bcr_ratio_mae_2017:.4f}")
print("\n[Classification report]")
print(report_int_2017)
print("\n[Confusion matrix]")
print(cm_int_2017)

intensity_correct_2017 = np.zeros(len(plotI_2017), dtype=bool)
intensity_correct_2017[scope_mask_2017] = (
    true_intensity_change_2017[scope_mask_2017]
    == pred_intensity_change_2017[scope_mask_2017]
)

plotI_2017["intensity_correct_2004_2017"] = pd.Series(pd.NA, index=plotI_2017.index, dtype="boolean")
plotI_2017.loc[scope_mask_2017, "intensity_correct_2004_2017"] = intensity_correct_2017[scope_mask_2017]

plotI_2017["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2017.loc[scope_mask_2017 & intensity_correct_2017, "plot_color_intensity_correct"] = GREEN
plotI_2017.loc[scope_mask_2017 & (~intensity_correct_2017), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2017.plot(color=plotI_2017["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (2004-2017)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2017(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outH = os.path.join(EXPORT_DIR_2017, "map_2017_scope_intensity_change_correct_wrong.png")
save_map_2017(fig, outH)

plotI_2017["intensity_error_type_2004_2017"] = "out_of_scope"
plotI_2017.loc[scope_mask_2017 & (~true_intensity_change_2017) & (~pred_intensity_change_2017), "intensity_error_type_2004_2017"] = "true_negative"
plotI_2017.loc[scope_mask_2017 & (~true_intensity_change_2017) & ( pred_intensity_change_2017), "intensity_error_type_2004_2017"] = "false_positive"
plotI_2017.loc[scope_mask_2017 & ( true_intensity_change_2017) & (~pred_intensity_change_2017), "intensity_error_type_2004_2017"] = "false_negative"
plotI_2017.loc[scope_mask_2017 & ( true_intensity_change_2017) & ( pred_intensity_change_2017), "intensity_error_type_2004_2017"] = "true_positive"

ERROR_COLORS_2017 = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_2017["plot_color_intensity_error_type"] = plotI_2017["intensity_error_type_2004_2017"].map(ERROR_COLORS_2017)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2017.plot(color=plotI_2017["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (2004-2017)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2017(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outI = os.path.join(EXPORT_DIR_2017, "map_2017_scope_intensity_change_error_type.png")
save_map_2017(fig, outI)

# ---------- Stats + export ----------
scope_gdf_2017 = gdf_map_2017.loc[gdf_map_2017["is_scope_2004_2017"]].copy()

labels_update_type_2017 = ["none", "transform", "renewal"]

true_type_scope_2017 = scope_gdf_2017["true_update_type_2004_2017"].astype(str).values
pred_type_scope_2017 = scope_gdf_2017["pred_update_type_2004_2017"].astype(str).values

report_df_2017 = pd.DataFrame(
    classification_report(
        true_type_scope_2017,
        pred_type_scope_2017,
        labels=labels_update_type_2017,
        target_names=["None", "Transform", "Renewal"],
        output_dict=True,
        zero_division=0
    )
).transpose()

cm_df_2017 = pd.DataFrame(
    confusion_matrix(true_type_scope_2017, pred_type_scope_2017, labels=labels_update_type_2017),
    index=[f"True_{x}" for x in labels_update_type_2017],
    columns=[f"Pred_{x}" for x in labels_update_type_2017],
)

n_true_transform = int((scope_gdf_2017["true_update_type_2004_2017"] == "transform").sum())
n_true_transform_correct = int((mask_true_transform_2017 & correct_transform_lu_2017).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2017 map stats =====")
print("Scope cells:", int(gdf_map_2017["is_scope_2004_2017"].sum()))
print("Out-of-scope cells:", int((~gdf_map_2017["is_scope_2004_2017"]).sum()))
print("\n[Update type classification report: scope only]")
print(report_df_2017)
print("\n[Update type confusion matrix: scope only]")
print(cm_df_2017)
print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

out_gpkg = os.path.join(EXPORT_DIR_2017, "suzhou_2017_scope_revised_two_line_visualization.gpkg")
gdf_map_2017.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR_2017, "suzhou_2017_scope_revised_two_line_attributes.csv")
gdf_map_2017.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR_2017, "update_type_classification_report_2017_scope.csv")
report_df_2017.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR_2017, "update_type_confusion_matrix_2017_scope.csv")
cm_df_2017.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_report_int = os.path.join(EXPORT_DIR_2017, "intensity_change_classification_report_2017_scope.txt")
with open(out_report_int, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2017:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_2017:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_2017:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_2017:.4f}\n\n")
    f.write(report_int_2017)
    f.write("\n\n")
    f.write(cm_int_2017.to_string())

print("Exported intensity report:", out_report_int)

out_cm_int = os.path.join(EXPORT_DIR_2017, "intensity_change_confusion_matrix_2017_scope.csv")
cm_int_2017.to_csv(out_cm_int, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_cm_int)

out_csv_int = os.path.join(EXPORT_DIR_2017, "intensity_change_attributes_2017_scope.csv")
plotI_2017.drop(columns="geometry").to_csv(out_csv_int, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_csv_int)

intensity_gdf_2017 = plotI_2017.copy()
full_gdf_2017 = gdf_map_2017.copy()

print("All outputs in:", EXPORT_DIR_2017)

# %% [markdown]
# ## 15.18 SHAP

# %%
# 原始代码单元格索引：128
# ============================================================
# 15.18) SHAP analysis for 2017 transform-only classifier
# - classifier: clf2_skl_2017 outputs local classes
# - local_to_global_2017 maps local -> global six-class id
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output: one SHAP beeswarm per local class
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_2017_SHAP = os.path.join(
    DATA_DIR,
    "Exports_2017",
    "revised_two_line_2017_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_2017_SHAP, exist_ok=True)

# ---- compatibility: use the same classifier name style as previous stages ----
if "clf2_skl_2017" not in globals():
    if "clf_transform_2017" in globals():
        clf2_skl_2017 = clf_transform_2017
    elif "clf2_skl_0417" in globals():
        clf2_skl_2017 = clf2_skl_0417
    elif "clf2_skl" in globals():
        clf2_skl_2017 = clf2_skl
    else:
        raise RuntimeError("[15.17] Missing transform-only classifier: clf2_skl_2017 / clf_transform_2017")

need_vars = [
    "clf2_skl_2017",
    "Z_full_2017",
    "feat_names_2017",
    "local_to_global_2017",
    "global_to_local_2017",
    "num_local_classes_2017",
    "id_to_cls_0417",
    "data_0417",
    "df_all_0417"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.17] Missing required variables from revised 15.14: {missing}")

test_mask_np_2017 = data_0417.test_mask.cpu().numpy()
transform_test_2017 = df_all_0417["update_type_2004_2017"].values[test_mask_np_2017] == "transform"

Z_te_all_2017 = Z_full_2017[test_mask_np_2017]
y_te_all_2017_global = data_0417.y_cls.cpu().numpy()[test_mask_np_2017]

Z_te_upd_full_2017 = Z_te_all_2017[transform_test_2017]
y_te_upd_global_2017 = y_te_all_2017_global[transform_test_2017]

print("[15.17][SHAP] true transform samples in test:", len(Z_te_upd_full_2017))

if len(Z_te_upd_full_2017) == 0:
    print("[Skip] No transform samples in 2017 test set.")
else:
    CN2EN_CLASS_2017 = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }

    local_class_ids_2017 = list(range(num_local_classes_2017))
    local_class_names_en_2017 = [
        CN2EN_CLASS_2017.get(
            id_to_cls_0417[local_to_global_2017[i]],
            id_to_cls_0417[local_to_global_2017[i]]
        )
        for i in local_class_ids_2017
    ]

    y_te_upd_local_2017 = np.array(
        [global_to_local_2017.get(int(g), -1) for g in y_te_upd_global_2017],
        dtype=int
    )

    y_pred_upd_local_2017 = clf2_skl_2017.predict(Z_te_upd_full_2017).astype(int)

    valid_mask_2017 = y_te_upd_local_2017 >= 0

    if valid_mask_2017.sum() == 0:
        print("[Warn] Transform test classes were absent from transform train classes; skip report and SHAP.")
    else:
        report_df_2017 = pd.DataFrame(
            classification_report(
                y_te_upd_local_2017[valid_mask_2017],
                y_pred_upd_local_2017[valid_mask_2017],
                labels=local_class_ids_2017,
                target_names=local_class_names_en_2017,
                output_dict=True,
                zero_division=0
            )
        ).transpose()

        report_path_2017 = os.path.join(
            EXPORT_DIR_2017_SHAP,
            "transform_only_classification_report_EN.csv"
        )
        report_df_2017.to_csv(report_path_2017, encoding="utf-8-sig")
        print("Saved:", report_path_2017)

        cm_2017 = confusion_matrix(
            y_te_upd_local_2017[valid_mask_2017],
            y_pred_upd_local_2017[valid_mask_2017],
            labels=local_class_ids_2017
        )

        cm_df_2017 = pd.DataFrame(
            cm_2017,
            index=[f"True_{c}" for c in local_class_names_en_2017],
            columns=[f"Pred_{c}" for c in local_class_names_en_2017],
        )

        cm_path_2017 = os.path.join(
            EXPORT_DIR_2017_SHAP,
            "transform_only_confusion_matrix_EN.csv"
        )
        cm_df_2017.to_csv(cm_path_2017, encoding="utf-8-sig")
        print("Saved:", cm_path_2017)

        def pred_contribs_2017(Zmat):
            d = xgb.DMatrix(
                Zmat.astype(np.float32, copy=False),
                feature_names=feat_names_2017
            )
            return clf2_skl_2017.get_booster().predict(d, pred_contribs=True)

        def normalize_multiclass_contribs_local_2017(contribs, n_features_total, n_classes_local):
            arr = np.asarray(contribs)
            F = n_features_total
            C = n_classes_local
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
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected C={C}, F+1={Fp1}")

            if arr.ndim == 2:
                N, M = arr.shape
                if M == Fp1 * C:
                    resh = arr.reshape(N, C, Fp1)
                    return np.transpose(resh[:, :, :F], (0, 2, 1))
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected M={(Fp1 * C)}")

            raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

        x_idx_2017 = [
            i for i, n in enumerate(feat_names_2017)
            if not str(n).startswith("emb_")
        ]

        Z_te_upd_2017 = Z_te_upd_full_2017[:, x_idx_2017]
        x_feat_names_2017_only = [feat_names_2017[i] for i in x_idx_2017]

        def feature_name_en_2017(n):
            n = str(n)

            if n.startswith("LU"):
                parts = n.split("_", 1)
                if len(parts) == 2:
                    year, cls = parts
                    return f"{year} land-use = {CN2EN_CLASS_2017.get(cls, cls)}"

            if n.startswith("nbr") and "_cnt_" in n:
                year, rest = n.split("_cnt_", 1)
                return f"{year} neighbors ({CN2EN_CLASS_2017.get(rest, rest)})"

            if n.startswith("nbr") and "_prp_" in n:
                year, rest = n.split("_prp_", 1)
                return f"{year} neighbor proportion ({CN2EN_CLASS_2017.get(rest, rest)})"

            return n

        x_feat_names_en_2017 = [feature_name_en_2017(n) for n in x_feat_names_2017_only]

        contribs_full_2017 = pred_contribs_2017(Z_te_upd_full_2017)

        shap_full_2017 = normalize_multiclass_contribs_local_2017(
            contribs_full_2017,
            n_features_total=len(feat_names_2017),
            n_classes_local=num_local_classes_2017
        )

        shap_x_2017 = shap_full_2017[:, x_idx_2017, :]

        for local_c in range(num_local_classes_2017):
            global_c = local_to_global_2017[local_c]
            class_name_en = CN2EN_CLASS_2017.get(
                id_to_cls_0417[global_c],
                id_to_cls_0417[global_c]
            )

            shap.summary_plot(
                shap_x_2017[:, :, local_c],
                Z_te_upd_2017,
                feature_names=x_feat_names_en_2017,
                show=False,
                max_display=25,
                plot_size=(12, 6)
            )

            plt.title(f"SHAP Beeswarm — 2017 Transform-only — {class_name_en}", fontsize=13)
            plt.tight_layout()

            safe_name = class_name_en.replace("/", "_").replace(" ", "_")
            out_png = os.path.join(
                EXPORT_DIR_2017_SHAP,
                f"shap_beeswarm_2017_transform_only_{safe_name}.png"
            )
            plt.savefig(out_png, dpi=300, bbox_inches="tight")
            plt.close()

            print("Saved:", out_png)

        print("Step 15.17 completed: 2017 Transform-only SHAP")
        print("Output:", EXPORT_DIR_2017_SHAP)
        print("Local classes:", local_class_names_en_2017)

# %% [markdown]
# ## 15.19 成本收益

# %%
# 原始代码单元格索引：130
# ============================================================
# 15.18 2004 -> 2017 Cost-benefit evaluation
# Based on final revised two-line prediction result.
# Output:
#   DATA_DIR/Exports_2017/revised_two_line_2017_scope
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

COST_BENEFIT_DIR_2017 = os.path.join(EXPORT_DIR_2017, "cost_benefit")
os.makedirs(COST_BENEFIT_DIR_2017, exist_ok=True)

if "gdf_map_2017" in globals():
    cb_2017 = gdf_map_2017.copy()
elif "full_gdf_2017" in globals():
    cb_2017 = full_gdf_2017.copy()
else:
    raise RuntimeError("[15.18] Missing gdf_map_2017 / full_gdf_2017. Please run revised 15.16 first.")

# ---- area ----
if cb_2017.crs is not None and cb_2017.crs.is_geographic:
    cb_metric_2017 = cb_2017.to_crs(3857)
else:
    cb_metric_2017 = cb_2017.copy()

cb_2017["cell_area_m2"] = cb_metric_2017.geometry.area.values
cb_2017["cell_area_ha"] = cb_2017["cell_area_m2"] / 10000.0

# ---- basic predicted update masks ----
cb_2017["is_scope_2004_2017"] = cb_2017["scope_2004_2017"].fillna(0).astype(int)
cb_2017["is_pred_transform_2004_2017"] = cb_2017["pred_update_type_2004_2017"].astype(str).eq("transform").astype(int)
cb_2017["is_pred_renewal_2004_2017"] = cb_2017["pred_update_type_2004_2017"].astype(str).eq("renewal").astype(int)
cb_2017["is_pred_updated_2004_2017"] = cb_2017["pred_update_type_2004_2017"].astype(str).isin(["transform", "renewal"]).astype(int)

# ---- intensity benefit ----
cb_2017["base_FAR_2004"] = pd.to_numeric(cb_2017["FAR_2004"], errors="coerce")
cb_2017["pred_FAR_2017_cb"] = pd.to_numeric(cb_2017["pred_FAR_2017"], errors="coerce")

cb_2017["base_floor_area_2004"] = cb_2017["base_FAR_2004"].fillna(0) * cb_2017["cell_area_m2"]
cb_2017["pred_floor_area_2017"] = cb_2017["pred_FAR_2017_cb"].fillna(0) * cb_2017["cell_area_m2"]
cb_2017["delta_floor_area_2004_2017"] = cb_2017["pred_floor_area_2017"] - cb_2017["base_floor_area_2004"]

# ---- simple planning interpretation score ----
benefit_lu_weight_2017 = {
    "公共空间类": 1.20,
    "公服设施类": 1.15,
    "基础设施类": 1.10,
    "商业类": 1.00,
    "居住类": 0.95,
    "工业类": 0.85,
    "其他": 0.80,
    "缺失": 0.80,
}

cost_update_weight_2017 = {
    "none": 0.00,
    "transform": 1.00,
    "renewal": 0.55,
    "out_of_scope": 0.00,
}

cb_2017["benefit_lu_weight_2017"] = cb_2017["final_LU_2017_map"].map(benefit_lu_weight_2017).fillna(0.80)
cb_2017["cost_update_weight_2017"] = cb_2017["pred_update_type_2004_2017"].map(cost_update_weight_2017).fillna(0.00)

positive_delta_floor_2017 = cb_2017["delta_floor_area_2004_2017"].clip(lower=0)

cb_2017["benefit_score_2004_2017"] = (
    cb_2017["is_scope_2004_2017"]
    * (
        positive_delta_floor_2017 / 1000.0
        + cb_2017["cell_area_ha"] * cb_2017["benefit_lu_weight_2017"]
    )
)

cb_2017["cost_score_2004_2017"] = (
    cb_2017["is_scope_2004_2017"]
    * cb_2017["is_pred_updated_2004_2017"]
    * cb_2017["cell_area_ha"]
    * cb_2017["cost_update_weight_2017"]
)

cb_2017["net_benefit_score_2004_2017"] = (
    cb_2017["benefit_score_2004_2017"] - cb_2017["cost_score_2004_2017"]
)

# ---- classify cost-benefit type ----
cb_2017["cost_benefit_type_2004_2017"] = "out_of_scope"

scope_cb_mask_2017 = cb_2017["is_scope_2004_2017"].eq(1)

q_low_2017 = cb_2017.loc[scope_cb_mask_2017, "net_benefit_score_2004_2017"].quantile(0.33)
q_high_2017 = cb_2017.loc[scope_cb_mask_2017, "net_benefit_score_2004_2017"].quantile(0.67)

cb_2017.loc[
    scope_cb_mask_2017 & cb_2017["net_benefit_score_2004_2017"].ge(q_high_2017),
    "cost_benefit_type_2004_2017"
] = "high_net_benefit"

cb_2017.loc[
    scope_cb_mask_2017
    & cb_2017["net_benefit_score_2004_2017"].lt(q_high_2017)
    & cb_2017["net_benefit_score_2004_2017"].ge(q_low_2017),
    "cost_benefit_type_2004_2017"
] = "medium_net_benefit"

cb_2017.loc[
    scope_cb_mask_2017 & cb_2017["net_benefit_score_2004_2017"].lt(q_low_2017),
    "cost_benefit_type_2004_2017"
] = "low_net_benefit"

cost_benefit_color_map_2017 = {
    "high_net_benefit": "#2ca25f",
    "medium_net_benefit": "#fee08b",
    "low_net_benefit": "#d73027",
    "out_of_scope": "#eeeeee",
}

fig, ax = plt.subplots(figsize=(9, 11))
cb_2017.plot(
    color=cb_2017["cost_benefit_type_2004_2017"].map(cost_benefit_color_map_2017).fillna("#eeeeee"),
    linewidth=0,
    ax=ax,
)
ax.set_title(
    "Cost-benefit Evaluation of Predicted Updates (2004–2017)\nScope: six-lineage to six-lineage",
    fontsize=16,
)
ax.set_axis_off()

handles = [
    mpatches.Patch(color=cost_benefit_color_map_2017["high_net_benefit"], label="High net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2017["medium_net_benefit"], label="Medium net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2017["low_net_benefit"], label="Low net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2017["out_of_scope"], label="Out of scope"),
]
ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=2,
    frameon=False,
    fontsize=11,
)

cost_benefit_png_2017 = os.path.join(
    COST_BENEFIT_DIR_2017,
    "map_2017_scope_cost_benefit_net_score.png",
)
plt.savefig(cost_benefit_png_2017, dpi=300, bbox_inches="tight")
plt.close()
print("Saved:", cost_benefit_png_2017)

# ---- exports ----
cost_benefit_gpkg_2017 = os.path.join(
    COST_BENEFIT_DIR_2017,
    "suzhou_2017_scope_cost_benefit.gpkg",
)
cost_benefit_csv_2017 = os.path.join(
    COST_BENEFIT_DIR_2017,
    "suzhou_2017_scope_cost_benefit.csv",
)
cost_benefit_summary_2017 = os.path.join(
    COST_BENEFIT_DIR_2017,
    "cost_benefit_summary_2017.csv",
)

cb_2017.to_file(cost_benefit_gpkg_2017, driver="GPKG")
cb_2017.drop(columns="geometry").to_csv(cost_benefit_csv_2017, index=False, encoding="utf-8-sig")

summary_2017 = cb_2017.loc[scope_cb_mask_2017].groupby("cost_benefit_type_2004_2017").agg(
    cells=("cost_benefit_type_2004_2017", "size"),
    area_ha=("cell_area_ha", "sum"),
    benefit_score=("benefit_score_2004_2017", "sum"),
    cost_score=("cost_score_2004_2017", "sum"),
    net_benefit_score=("net_benefit_score_2004_2017", "sum"),
    mean_net_benefit_score=("net_benefit_score_2004_2017", "mean"),
).reset_index()

summary_2017.to_csv(cost_benefit_summary_2017, index=False, encoding="utf-8-sig")

print("Exported GPKG:", cost_benefit_gpkg_2017)
print("Exported CSV:", cost_benefit_csv_2017)
print("Exported summary:", cost_benefit_summary_2017)

print()
print("===== Cost-benefit summary 2004 -> 2017 =====")
print(summary_2017)

cost_benefit_gdf_2017 = cb_2017.copy()

# %% [markdown]
# # 16、2017 预测 2024

# %% [markdown]
# ## 16.1 Paths + load FULL landuse (2017/2024) + map to six-lineage

# %%
# 原始代码单元格索引：133
# ============================================================
# 16.1) Paths + Load FULL landuse (2017/2024) + map to six-lineage
#   - This stage: 2017 -> 2024
#   - GHSL substitution: 2017 uses 2015; 2024 uses 2025
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd

target_crs = "EPSG:32651"

# ---- ensure LANDUSE_FULL has 2017/2024 ----
if "LANDUSE_FULL" not in globals():
    raise RuntimeError("[16.1] LANDUSE_FULL not found. You should have it from earlier path blocks.")

if 2017 not in LANDUSE_FULL:
    LANDUSE_FULL[2017] = os.path.join(DATA_DIR, "newlanduse2017.gpkg")
if 2024 not in LANDUSE_FULL:
    LANDUSE_FULL[2024] = os.path.join(DATA_DIR, "newlanduse2024.gpkg")

# ---- syntax gpkg for 2017 (optional but recommended) ----
if "SYNTAX_GPKG_CHAIN" in globals():
    # if you had chain dict earlier
    SYNTAX_GPKG_1724 = {2017: SYNTAX_GPKG_CHAIN.get(2017, os.path.join(DATA_DIR, "spacesyntax2017.gpkg"))}
else:
    # fallback
    SYNTAX_GPKG_1724 = {2017: os.path.join(DATA_DIR, "spacesyntax2017.gpkg")}

# ---- GHSL substitution ----
SURFACE_TIFS_1724 = {
    2017: os.path.join(DATA_DIR, "Suzhou_Built_Surface_2015_UTM51N.tif"),  # substitute
    2024: os.path.join(DATA_DIR, "Suzhou_Built_Surface_2025_UTM51N.tif"),  # substitute
}
VOLUME_TIFS_1724 = {
    2017: os.path.join(DATA_DIR, "Suzhou_Built_Volume_2015_UTM51N.tif"),   # substitute
    2024: os.path.join(DATA_DIR, "Suzhou_Built_Volume_2025_UTM51N.tif"),   # substitute
}

def exists(p):
    try:
        return os.path.exists(p)
    except:
        return False

missing = []
for y in [2017, 2024]:
    if not exists(LANDUSE_FULL[y]): missing.append(LANDUSE_FULL[y])
for y in [2017, 2024]:
    if not exists(SURFACE_TIFS_1724[y]): missing.append(SURFACE_TIFS_1724[y])
for y in [2017, 2024]:
    if not exists(VOLUME_TIFS_1724[y]): missing.append(VOLUME_TIFS_1724[y])

if missing:
    print("[16.1][Warn] Missing files:")
    for p in missing: print(" -", p)
else:
    print("[16.1] All required files found for 2017->2024 stage.")

def light_fix(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

def map_to_new_classes(v: str) -> str:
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
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类"]:
        return "商业类"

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

gdfs_full_unified_1724 = {}

cand_cols = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]
for year in [2017, 2024]:
    gdf_full = load_landuse(LANDUSE_FULL[year], target_crs)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_unified_1724[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"[16.1] {year} FULL loaded: {len(gdf_full)} | NEW_LU dist:")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# ## 16.2 Build / reuse aligned grid (use 2017 GHSL as ref if missing)

# %%
# 原始代码单元格索引：135
# ============================================================
# 16.2) Build aligned grid (reuse if exists; else from 2017 ref GHSL)
# ============================================================

import rasterio
import numpy as np
import geopandas as gpd
from shapely.geometry import box

if "aligned_grid_gdf" in globals() and "res" in globals():
    print("[16.2] Reuse existing aligned_grid_gdf & res =", float(res))
else:
    reference_tif = SURFACE_TIFS_1724[2017]
    with rasterio.open(reference_tif) as src:
        transform = src.transform
        width, height = src.width, src.height
        bounds = src.bounds
        res = float(transform.a)
        crs_ghsl = src.crs

    print(f"[16.2] Ref TIF | CRS={crs_ghsl} | res={res} | bounds={bounds}")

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
    print("[16.2] aligned_grid_gdf:", aligned_grid_gdf.shape)

# %% [markdown]
# ## 16.3 Clip grid to AOI (2024 FULL union) + sample GHSL features (2017/2024)

# %%
# 原始代码单元格索引：137
# ============================================================
# 16.3) Clip grid to AOI (2024 FULL union) + sample GHSL features (2017/2024)
# ============================================================

import rasterio
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union

# AOI = 2024 FULL union
aoi_2024_full = gdfs_full_unified_1724[2024].copy()
if str(aoi_2024_full.crs) != str(aligned_grid_gdf.crs):
    aoi_2024_full = aoi_2024_full.to_crs(aligned_grid_gdf.crs)

AOI_2024 = unary_union(aoi_2024_full.geometry)
aoi_gdf_2024 = gpd.GeoDataFrame(geometry=[AOI_2024], crs=aligned_grid_gdf.crs)

cent = aligned_grid_gdf.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped_1724 = aligned_grid_gdf[cent["centroid"].within(aoi_gdf_2024.iloc[0].geometry)].copy()

grid_clipped_1724 = grid_clipped_1724.reset_index(drop=True)
grid_clipped_1724["cell_id"] = np.arange(len(grid_clipped_1724))
grid_clipped_1724 = grid_clipped_1724[["cell_id","geometry"]]
print("[16.3] grid_clipped_1724:", len(grid_clipped_1724))

centroids = grid_clipped_1724.geometry.centroid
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
for year in [2017, 2024]:
    print("[16.3] GHSL:", year)
    s_vals = sample_raster_values(SURFACE_TIFS_1724[year], xs, ys)
    v_vals = sample_raster_values(VOLUME_TIFS_1724[year], xs, ys)

    bcr  = np.clip(s_vals / A_CELL, 0.0, 1.0)
    far  = v_vals / (A_CELL * H_STOREY)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS))

    df = pd.DataFrame({
        "cell_id": grid_clipped_1724["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records.append(df)

features_ghsl_1724 = records[0]
for k in records[1:]:
    features_ghsl_1724 = features_ghsl_1724.merge(k, on="cell_id", how="inner")

print("[16.3] features_ghsl_1724:", features_ghsl_1724.shape)

# %% [markdown]
# ## 16.4 Dominant LU per cell (2017/2024) + dom_ratio

# %%
# 原始代码单元格索引：139
# ============================================================
# 16.4) Dominant LU per cell (max intersection area) + dom_ratio
# ============================================================

import pandas as pd
import geopandas as gpd

def majority_landuse_area_max_allow_empty(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry","NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id","geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"]*len(grid_gdf),
            f"has_LU_{year}": [0]*len(grid_gdf),
            f"dom_ratio_{year}": [0.0]*len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    tot = ov.groupby("cell_id")["__area__"].sum().rename("A_tot")
    idx = ov.groupby("cell_id")["__area__"].idxmax()

    best = ov.loc[idx, ["cell_id","NEW_LU","__area__"]].rename(
        columns={"NEW_LU": f"LU_{year}", "__area__":"A_max"}
    )
    best[f"has_LU_{year}"] = 1
    best = best.merge(tot, on="cell_id", how="left")
    best[f"dom_ratio_{year}"] = (best["A_max"] / best["A_tot"]).fillna(0.0)

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(
        best[["cell_id", f"LU_{year}", f"has_LU_{year}", f"dom_ratio_{year}"]],
        on="cell_id", how="left"
    )
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    out[f"dom_ratio_{year}"] = out[f"dom_ratio_{year}"].fillna(0.0).astype(float)
    return out

lu_tables = []
for yr in [2017, 2024]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped_1724, gdfs_full_unified_1724[yr], yr)
    lu_tables.append(tbl)

lu_all_1724 = lu_tables[0]
for t in lu_tables[1:]:
    lu_all_1724 = lu_all_1724.merge(t, on="cell_id", how="inner")

print("[16.4] lu_all_1724:", lu_all_1724.shape)
print(lu_all_1724[[f"LU_{y}" for y in [2017, 2024]]].head())
print("dom_ratio head:", lu_all_1724[[f"dom_ratio_{y}" for y in [2017, 2024]]].head())

# %% [markdown]
# ## 16.5 Merge to df_all_1724 + updated/trainable pool

# %%
# 原始代码单元格索引：141
# ============================================================
# 16.5 2017 -> 2024 Revised two-line labels
# Scope: 六大类 -> 六大类
# Update type:
#   transform = LU changed
#   renewal   = LU unchanged, but FAR/BCR changed
#   none      = LU unchanged and FAR/BCR stable
#
# 注意：
#   不再使用 dom_ratio >= 0.55 作为 scope / trainable 条件。
#   scope 只看 2017 和 2024 是否都属于六大类。
# ============================================================

import numpy as np
import pandas as pd

UPDATE_TAU_2024 = 0.50
INTENSITY_TAU_2024 = 0.20

SIX_LINEAGE = ["居住类", "商业类", "公服设施类", "工业类", "公共空间类", "基础设施类"]
SIX_CLASSES_CN = SIX_LINEAGE

need_1605 = ["features_ghsl_1724", "lu_all_1724"]
missing_1605 = [k for k in need_1605 if k not in globals()]
if missing_1605:
    raise RuntimeError(f"[16.5] Missing required vars before this cell: {missing_1605}")

df_all_1724 = features_ghsl_1724.merge(lu_all_1724, on="cell_id", how="inner").copy()
N_1724 = len(df_all_1724)

print("[16.5] df_all_1724:", df_all_1724.shape)

# ---- standardize LU text columns ----
df_all_1724["LU_2017"] = df_all_1724["LU_2017"].astype(str)
df_all_1724["LU_2024"] = df_all_1724["LU_2024"].astype(str)

df_all_1724["RAW_2017"] = df_all_1724["LU_2017"]
df_all_1724["RAW_2024"] = df_all_1724["LU_2024"]

# ---- base / target LU ----
base_lu_2024 = df_all_1724["RAW_2017"].astype(str)
target_lu_2024 = df_all_1724["RAW_2024"].astype(str)

scope_2017_2024 = base_lu_2024.isin(SIX_LINEAGE) & target_lu_2024.isin(SIX_LINEAGE)
df_all_1724["scope_2017_2024"] = scope_2017_2024.astype(int)
df_all_1724["is_scope_2017_2024"] = scope_2017_2024.astype(int)

# compatibility names for old downstream cells before replacement
labeled_mask_np_1724 = target_lu_2024.isin(SIX_LINEAGE).values
pool_trainable_1724 = scope_2017_2024.values

# ---- valid numeric intensity ----
for c in ["FAR_2017", "FAR_2024", "BCR_2017", "BCR_2024"]:
    if c not in df_all_1724.columns:
        raise RuntimeError(f"[16.5] Missing required intensity column: {c}")
    df_all_1724[c] = pd.to_numeric(df_all_1724[c], errors="coerce")

valid_intensity_2017_2024 = (
    df_all_1724["FAR_2017"].notna()
    & df_all_1724["FAR_2024"].notna()
    & df_all_1724["BCR_2017"].notna()
    & df_all_1724["BCR_2024"].notna()
)

df_all_1724["valid_2017_2024"] = (
    scope_2017_2024 & valid_intensity_2017_2024
).astype(int)

# ---- relative FAR / BCR change ----
eps = 1e-6

far_ratio_2017_2024 = (
    (df_all_1724["FAR_2024"] - df_all_1724["FAR_2017"]).abs()
    / df_all_1724["FAR_2017"].abs().clip(lower=eps)
)

bcr_ratio_2017_2024 = (
    (df_all_1724["BCR_2024"] - df_all_1724["BCR_2017"]).abs()
    / df_all_1724["BCR_2017"].abs().clip(lower=eps)
)

df_all_1724["far_ratio_2017_2024"] = far_ratio_2017_2024
df_all_1724["bcr_ratio_2017_2024"] = bcr_ratio_2017_2024

lu_changed_2017_2024 = base_lu_2024.ne(target_lu_2024)

intensity_changed_2017_2024 = (
    far_ratio_2017_2024.ge(INTENSITY_TAU_2024)
    | bcr_ratio_2017_2024.ge(INTENSITY_TAU_2024)
)

# ---- revised two-line update type ----
update_type_2017_2024 = np.full(len(df_all_1724), "out_of_scope", dtype=object)

update_type_2017_2024[
    scope_2017_2024 & (~lu_changed_2017_2024) & (~intensity_changed_2017_2024)
] = "none"

update_type_2017_2024[
    scope_2017_2024 & lu_changed_2017_2024
] = "transform"

update_type_2017_2024[
    scope_2017_2024 & (~lu_changed_2017_2024) & intensity_changed_2017_2024
] = "renewal"

df_all_1724["update_type_2017_2024"] = update_type_2017_2024
df_all_1724["updated_2017_2024"] = df_all_1724["update_type_2017_2024"].isin(["transform", "renewal"]).astype(int)
df_all_1724["trainable_2017_2024"] = df_all_1724["scope_2017_2024"].astype(int)

# compatibility name for GNN / old downstream code
updated_flag_1724 = df_all_1724["updated_2017_2024"].astype(int).values

print()
print("===== 2017 -> 2024 Revised two-line label summary =====")
print(f"N(all) = {N_1724}")
print("Scope cells:", int(df_all_1724["scope_2017_2024"].sum()))
print("Valid intensity cells:", int(df_all_1724["valid_2017_2024"].sum()))
print("labeled_mask_np_1724 2024 six-lineage:", int(labeled_mask_np_1724.sum()))
print("trainable_2017_2024 scope:", int(df_all_1724["trainable_2017_2024"].sum()))
print("updated count within scope:", int(df_all_1724.loc[df_all_1724["scope_2017_2024"].eq(1), "updated_2017_2024"].sum()))

print()
print("[Update type counts]")
print(df_all_1724["update_type_2017_2024"].value_counts(dropna=False))

print()
print("[Updated binary counts, scope only]")
print(df_all_1724.loc[
    df_all_1724["scope_2017_2024"].eq(1),
    "updated_2017_2024"
].value_counts(dropna=False))

# %% [markdown]
# ## 16.6 Build X_1724 and y_1724 (2017→2024)

# %%
# 原始代码单元格索引：143
# ============================================================
# 16.6) Build X_1724 (2017 only) and y_1724 (2024), missing=-1
# ============================================================

def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# 2017 LU one-hot (incl Missing)
X_parts.append(onehot(df_all_1724["LU_2017"], "LU2017"))

# numeric inputs from 2017
num_cols = [f"BCR_2017", f"FAR_2017", f"Hmean_2017"]
X_parts.append(df_all_1724[num_cols].astype(np.float32))

X_1724 = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y: 2024 classes (missing=-1)
cats_2024 = df_all_1724["LU_2024"].astype("category")
valid_classes_2024 = [c for c in cats_2024.cat.categories if c != "缺失"]
cls_to_id_1724 = {k:i for i,k in enumerate(valid_classes_2024)}
id_to_cls_1724 = {v:k for k,v in cls_to_id_1724.items()}

y_land_1724 = df_all_1724["LU_2024"].map(lambda x: cls_to_id_1724.get(x, -1)).astype(int).values

y_bcr_1724 = df_all_1724["BCR_2024"].astype(np.float32).values
y_h_1724   = df_all_1724["Hmean_2024"].astype(np.float32).values
y_far_1724 = df_all_1724["FAR_2024"].astype(np.float32).values

assert X_1724.shape[0] == len(df_all_1724) == len(y_land_1724)

print("[16.6] X_1724:", X_1724.shape, "| classes:", len(cls_to_id_1724), "| labeled y:", int((y_land_1724>=0).sum()))

# %% [markdown]
# ## 16.7 Neighborhood composition (2017)

# %%
# 原始代码单元格索引：145
# ============================================================
# 16.7) Neighborhood LU composition (2017) -> add nbr2017_cnt/prp_*
# ============================================================

import numpy as np
import pandas as pd

REF_YEAR = 2017
grid_use = grid_clipped_1724

minx, miny, maxx, maxy = grid_use.total_bounds
cell_size = float(res)

cent = grid_use.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_use["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_1724["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all_1724["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

cats = df_all_1724[f"LU_{REF_YEAR}"].astype("category")
cats_list = [c for c in cats.cat.categories if c != "缺失"]
cls2id = {k:i for i,k in enumerate(cats_list)}
K = len(cls2id)

lab = df_all_1724[f"LU_{REF_YEAR}"].map(lambda x: cls2id.get(x, -1)).astype(int).values

hist_counts = np.zeros((len(df_all_1724), K), dtype=np.float32)

for i, cid in enumerate(cid_order):
    r, c = cid_to_rc[cid]
    for dr, dc in DIRS:
        nbr = pos_map.get((r + dr, c + dc))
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

hist_cols_cnt = [f"nbr{REF_YEAR}_cnt_{name}" for name in cats_list]
hist_cols_prp = [f"nbr{REF_YEAR}_prp_{name}" for name in cats_list]

X_nbr = pd.DataFrame(
    np.hstack([hist_counts, hist_props]),
    columns=hist_cols_cnt + hist_cols_prp
).astype(np.float32)

X_1724 = pd.concat([X_1724, X_nbr], axis=1).fillna(0.0).astype(np.float32)
print("[16.7] After nbr features X_1724:", X_1724.shape)

# %% [markdown]
# ## 16.8 Space syntax mapping (2017 -> grid)

# %%
# 原始代码单元格索引：147
# ============================================================
# 16.8) Space syntax mapping (2017 gpkg -> grid) -> add *_2017
# ============================================================

import os
import geopandas as gpd
import numpy as np
import pandas as pd

REF_YEAR = 2017
aoicrs = grid_clipped_1724.crs

def syntax_from_gpkg_for_year(year):
    path = SYNTAX_GPKG_1724.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[16.8][Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all_1724["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs, allow_override=True)
    elif str(ss.crs) != str(aoicrs):
        ss = ss.to_crs(aoicrs)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all_1724["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry":
            continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all_1724["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped_1724[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped_1724[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all_1724["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all_1724["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

print("[16.8] map syntax:", REF_YEAR)
xs = syntax_from_gpkg_for_year(REF_YEAR)

X_1724 = pd.concat([X_1724, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1).fillna(0.0).astype(np.float32)
print("[16.8] After syntax X_1724:", X_1724.shape)

# %% [markdown]
# ## 16.9 Distance features (2017 dist_trans/dist_public + dist_center)

# %%
# 原始代码单元格索引：149
# ============================================================
# 16.9) Distance features (2017): dist_trans/dist_public + dist_center
# ============================================================

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEAR = 2017

def to_points(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped_1724.crs)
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

# centroids aligned with df_all_1724 order
centroids = grid_clipped_1724.geometry.centroid
cid_to_cent = dict(zip(grid_clipped_1724["cell_id"].values, centroids.values))
C = np.array([cid_to_cent[cid] for cid in df_all_1724["cell_id"].values])
cent_arr = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

full = gdfs_full_unified_1724[REF_YEAR]
trans = full[full["NEW_LU"]=="基础设施类"].copy()
pub   = full[full["NEW_LU"]=="公服设施类"].copy()

trans_points = to_points(trans.to_crs(grid_clipped_1724.crs))
pub_points   = to_points(pub.to_crs(grid_clipped_1724.crs))

dist_trans = nearest_dist_matrix(cent_arr, trans_points)
dist_pub   = nearest_dist_matrix(cent_arr, pub_points)

X_1724 = pd.concat([X_1724, pd.DataFrame({
    f"dist_trans_{REF_YEAR}": dist_trans,
    f"dist_public_{REF_YEAR}": dist_pub
}).astype(np.float32)], axis=1)

# fixed city center
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped_1724.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)

X_1724 = pd.concat([X_1724, pd.DataFrame({"dist_center": dist_center}).astype(np.float32)], axis=1)
X_1724 = X_1724.fillna(0.0).astype(np.float32)

print("[16.9] After distances X_1724:", X_1724.shape)

# %% [markdown]
# ## 16.10 X whitelist cleaning (2017 version)

# %%
# 原始代码单元格索引：151
# ============================================================
# 16.10) X whitelist cleaning (2017 version)
# ============================================================

import pandas as pd
import numpy as np

KEEP_X_COLS_1724 = [
    # syntax 2017 (names must match your spacesyntax2017 fields)
    'Int_2017','Int1000_2017','Int2000_2017','Int500_2017',
    'NACH_2017','NACH500_2017','NACH1000_2017','NACH2000_2017',
    'NAIN_2017','NAIN500_2017','NAIN1000_2017','NAIN2000_2017',

    # distances
    'dist_trans_2017','dist_public_2017','dist_center',

    # LU one-hot (incl missing)
    'LU2017_公共空间类','LU2017_公服设施类','LU2017_商业类','LU2017_基础设施类','LU2017_居住类','LU2017_工业类','LU2017_缺失',

    # numeric inputs (2017)
    'BCR_2017','FAR_2017','Hmean_2017',

    # neighbor cnt only (2017) (if you want prp, add them)
    'nbr2017_cnt_公共空间类','nbr2017_cnt_公服设施类','nbr2017_cnt_商业类',
    'nbr2017_cnt_基础设施类','nbr2017_cnt_居住类','nbr2017_cnt_工业类',
]

X_1724 = X_1724.copy()
X_1724.columns = X_1724.columns.map(str)
X_1724 = X_1724.loc[:, ~pd.Index(X_1724.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS_1724 if c in X_1724.columns]
missing = [c for c in KEEP_X_COLS_1724 if c not in X_1724.columns]

print(f"[16.10][X-Clean] before={X_1724.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("[16.10] Missing whitelist cols (often: syntax field mismatch or one-hot category mismatch):")
    for c in missing[:200]:
        print(" -", c)

X_1724 = X_1724.loc[:, present].fillna(0.0).astype(np.float32)
assert X_1724.shape[0] == len(df_all_1724)

print("[16.10][X-Clean] final X_1724:", X_1724.shape)

# %% [markdown]
# ## 16.11 GNN multi-task (train/test on trainable pool only)

# %%
# 原始代码单元格索引：153
# ============================================================
# 16.11) GNN multi-task (all nodes graph; supervise on TRAINABLE pool only)
#   - 2017 -> 2024
# Output: data_1724, train_mask/test_mask, trained model_1724
# ============================================================

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler

USE_EDGE_WEIGHTS = True
ALPHA = 1.5
BETA_BCR = 0.3
BETA_H = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- build adjacency (8-neighborhood) ----
grid_use = grid_clipped_1724
minx, miny, maxx, maxy = grid_use.total_bounds
cell_size = float(res)

cent = grid_use.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_use["cell_id"].values, "r": rows, "c": cols})
id_set = set(df_all_1724["cell_id"].tolist())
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

cid_order = df_all_1724["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all_1724)
assert X_1724.shape[0] == N

# ---- assemble data ----
x = torch.tensor(X_1724.values, dtype=torch.float32)
y_cls = torch.tensor(y_land_1724, dtype=torch.long)                 # missing=-1 (should not appear in pool split)
y_bcr = torch.tensor(y_bcr_1724, dtype=torch.float32).unsqueeze(1)
y_h   = torch.tensor(y_h_1724, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag_1724, dtype=torch.long)

data_1724 = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
data_1724.y_cls = y_cls
data_1724.y_bcr = y_bcr
data_1724.y_h   = y_h
data_1724.updated = updated_tensor

# ---- split train/test on TRAINABLE pool (stratify by updated) ----
rng = np.random.default_rng(42)
pool = (df_all_1724["trainable_2017_2024"].values == 1)
idx_all = np.where(pool)[0]
upd_sub = updated_flag_1724[idx_all]

idx_tr, idx_te = [], []
for g in [0, 1]:
    grp = idx_all[upd_sub == g]
    grp_perm = rng.permutation(grp)
    n_te = int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask = torch.zeros(N, dtype=torch.bool)
test_mask  = torch.zeros(N, dtype=torch.bool)
train_mask[idx_tr] = True
test_mask[idx_te]  = True

data_1724.train_mask = train_mask
data_1724.test_mask  = test_mask

print(f"[16.11][Split-Trainable] N(all)={N} | pool={len(idx_all)} | Train={train_mask.sum().item()} | Test={test_mask.sum().item()}")
print("  updated ratio in pool:", float(updated_flag_1724[idx_all].mean()) if len(idx_all) else None)

# ---- scaling: one-hot not scaled ----
binary_cols = [c for c in X_1724.columns if c.startswith(("LU2017_",))]
cont_cols = [c for c in X_1724.columns if c not in set(binary_cols)]

scaler_1724 = StandardScaler()
scaler_1724.fit(X_1724.loc[idx_tr, cont_cols])

X_scaled = X_1724.copy()
X_scaled.loc[:, cont_cols] = scaler_1724.transform(X_1724[cont_cols])
X_1724 = X_scaled.astype(np.float32)

data_1724.x = torch.tensor(X_1724.values, dtype=torch.float32)

print(f"[16.11][Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---- class weights ----
y_train_np = y_land_1724[idx_tr]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id_1724))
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

# ---- model ----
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

model_1724 = MultiTaskGCN(data_1724.x.shape[1], hid=128, num_classes=len(cls_to_id_1724)).to(device)
opt = torch.optim.Adam(model_1724.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss = torch.nn.MSELoss()

data_1724 = data_1724.to(device)
cls_weights = cls_weights.to(device)

@torch.no_grad()
def eval_groups():
    model_1724.eval()
    logits, bcr, hh, _ = model_1724(data_1724.x, data_1724.edge_index, data_1724.edge_weight)

    test_ids = torch.where(data_1724.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data_1724.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()

    mse_b = mse_loss(bcr[test_ids], data_1724.y_bcr[test_ids]).item()
    mse_h = mse_loss(hh[test_ids], data_1724.y_h[test_ids]).item()

    upd_mask = data_1724.updated[test_ids] == 1
    nup_mask = data_1724.updated[test_ids] == 0

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data_1724.y_cls[idx]
        return (p == t).float().mean().item()

    return acc_all, mse_b, mse_h, acc(upd_mask), acc(nup_mask)

best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model_1724.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model_1724(data_1724.x, data_1724.edge_index, data_1724.edge_weight)

    fl = focal_loss(logits[data_1724.train_mask], data_1724.y_cls[data_1724.train_mask], class_weight=cls_weights)
    loss_b = mse_loss(bcr[data_1724.train_mask], data_1724.y_bcr[data_1724.train_mask])
    loss_h = mse_loss(hh[data_1724.train_mask],  data_1724.y_h[data_1724.train_mask])

    loss = ALPHA*fl + BETA_BCR*loss_b + BETA_H*loss_h
    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups()
        HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
        print(f"[16.11] Ep{epoch:03d} loss={loss:.4f} acc={acc_all:.3f} upd={acc_upd:.3f} nup={acc_nup:.3f} HM={HM:.3f}")
        if HM > best["score"]:
            best["score"] = HM
            best["state"] = {k: v.cpu().clone() for k, v in model_1724.state_dict().items()}

model_1724.load_state_dict(best["state"])
acc_all, mse_b, mse_h, acc_upd, acc_nup = eval_groups()
HM = (2*acc_upd*acc_nup)/(acc_upd+acc_nup+1e-9)
print("\n===== [16.11] Best HM =====")
print(f"Acc={acc_all:.3f} | upd={acc_upd:.3f} | nup={acc_nup:.3f} | HM={HM:.3f}")

# %% [markdown]
# ## 16.12 2017 -> 2024 Update-potential binary model

# %%
# 原始代码单元格索引：155
# ============================================================
# 16.12 2017 -> 2024 Update-potential binary model
# Input: GNN embedding h + cleaned tabular features X_1724
# Target: updated_2017_2024 = transform or renewal
# Scope: 六大类 -> 六大类 only
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1612 = ["data_1724", "model_1724", "df_all_1724", "X_1724"]
missing_1612 = [k for k in need_1612 if k not in globals()]
if missing_1612:
    raise RuntimeError(f"[16.12] Missing required vars: {missing_1612}")

# ---- get GNN embeddings ----
model_1724.eval()
with torch.no_grad():
    out_1724 = model_1724(
        data_1724.x,
        data_1724.edge_index,
        data_1724.edge_weight,
    )

    if isinstance(out_1724, (tuple, list)):
        h_1724 = out_1724[-1].detach().cpu().numpy().astype(np.float32)
    elif hasattr(model_1724, "embedding"):
        h_1724 = model_1724.embedding.detach().cpu().numpy().astype(np.float32)
    else:
        raise RuntimeError("[16.12] Cannot extract embedding h from model_1724 output.")

# ---- build Z = [h || X] ----
X_1724 = X_1724.copy()
X_1724.columns = X_1724.columns.map(str)
X_1724 = X_1724.loc[:, ~pd.Index(X_1724.columns).duplicated(keep="last")].copy()

X_np_1724 = X_1724.values.astype(np.float32)

if h_1724.shape[0] != X_np_1724.shape[0]:
    raise RuntimeError(
        f"[16.12] Embedding rows != X rows: h={h_1724.shape}, X={X_np_1724.shape}"
    )

Z_full_2024 = np.hstack([h_1724, X_np_1724]).astype(np.float32)
Z_full_2024 = np.nan_to_num(Z_full_2024, nan=0.0, posinf=0.0, neginf=0.0)

emb_names_1724 = [f"emb_{i}" for i in range(h_1724.shape[1])]
feat_names_2024 = emb_names_1724 + list(X_1724.columns)

# compatibility names
Z_1724 = Z_full_2024
feat_names_1724 = feat_names_2024

# ---- train / test index from data masks ----
train_mask_np_1724 = data_1724.train_mask.detach().cpu().numpy().astype(bool)
test_mask_np_1724 = data_1724.test_mask.detach().cpu().numpy().astype(bool)

idx_tr_1724_arr = np.where(train_mask_np_1724)[0]
idx_te_1724_arr = np.where(test_mask_np_1724)[0]

idx_tr_1724 = idx_tr_1724_arr
idx_te_1724 = idx_te_1724_arr

scope_arr_2024 = df_all_1724["scope_2017_2024"].fillna(0).astype(int).values.astype(bool)

idx_tr_scope_2024 = idx_tr_1724_arr[scope_arr_2024[idx_tr_1724_arr]]
idx_te_scope_2024 = idx_te_1724_arr[scope_arr_2024[idx_te_1724_arr]]

y_update_2024 = df_all_1724["updated_2017_2024"].fillna(0).astype(int).values

Z_tr_update_2024 = Z_full_2024[idx_tr_scope_2024]
Z_te_update_2024 = Z_full_2024[idx_te_scope_2024]

y_tr_update_2024 = y_update_2024[idx_tr_scope_2024]
y_te_update_2024 = y_update_2024[idx_te_scope_2024]

print("[16.12] Z_full_2024:", Z_full_2024.shape)
print("[16.12] Scope train:", len(idx_tr_scope_2024), "| Scope test:", len(idx_te_scope_2024))
print("[16.12] y_train updated ratio:", float(y_tr_update_2024.mean()) if len(y_tr_update_2024) else None)

if len(np.unique(y_tr_update_2024)) < 2:
    raise RuntimeError(
        "[16.12] Update-potential training set has only one class. "
        "Please check scope/update labels in 16.5."
    )

# ---- class-balanced sample weight ----
pos_ratio_2024 = float(y_tr_update_2024.mean())
w_pos_2024 = 0.5 / max(pos_ratio_2024, 1e-6)
w_neg_2024 = 0.5 / max(1.0 - pos_ratio_2024, 1e-6)

sample_weight_2024 = np.where(
    y_tr_update_2024 == 1,
    w_pos_2024,
    w_neg_2024,
).astype(np.float32)

# ---- train update-potential model ----
xgb_potential_2024 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

xgb_potential_2024.fit(
    Z_tr_update_2024,
    y_tr_update_2024,
    sample_weight=sample_weight_2024,
    eval_set=[(Z_te_update_2024, y_te_update_2024)],
    verbose=False,
)

potential_prob_2024_test = xgb_potential_2024.predict_proba(Z_te_update_2024)[:, 1]
potential_pred_2024_test = (potential_prob_2024_test >= UPDATE_TAU_2024).astype(int)

potential_prob_2024_full = xgb_potential_2024.predict_proba(Z_full_2024)[:, 1]
potential_pred_2024_full = (potential_prob_2024_full >= UPDATE_TAU_2024).astype(int)

acc_2024 = accuracy_score(y_te_update_2024, potential_pred_2024_test)
auc_2024 = (
    roc_auc_score(y_te_update_2024, potential_prob_2024_test)
    if len(np.unique(y_te_update_2024)) > 1
    else float("nan")
)

print()
print("===== 2017 -> 2024 Update-potential model =====")
print("Update threshold:", UPDATE_TAU_2024)
print("Accuracy:", round(acc_2024, 4))
print("AUC:", round(auc_2024, 4) if np.isfinite(auc_2024) else "nan")
print()
print(classification_report(
    y_te_update_2024,
    potential_pred_2024_test,
    target_names=["not_updated", "updated"],
    digits=4,
    zero_division=0,
))
print(confusion_matrix(y_te_update_2024, potential_pred_2024_test))

# ---- save model ----
model_dir_2024 = os.path.join(DATA_DIR, "Models_2024")
os.makedirs(model_dir_2024, exist_ok=True)

potential_model_path_2024 = os.path.join(
    model_dir_2024,
    "xgb_potential_2024_revised_two_line_scope.json",
)
xgb_potential_2024.save_model(potential_model_path_2024)
print("Saved:", potential_model_path_2024)

# compatibility names
xgb_potential = xgb_potential_2024
xgb_potential_1724 = xgb_potential_2024

# %% [markdown]
# ## 16.13 2017 -> 2024 Transform-only target LU classifier

# %%
# 原始代码单元格索引：157
# ============================================================
# 16.13 2017 -> 2024 Transform-only target LU classifier
# Train only on true transform cells in scope.
#
# 适配旧一年份代码：
#   df_all_1724["LU_2024"] 是中文类别
#   cls_to_id_1724: 中文类别 -> global class id
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

need_1613 = [
    "df_all_1724",
    "Z_full_2024",
    "idx_tr_1724_arr",
    "idx_te_1724_arr",
    "cls_to_id_1724",
    "id_to_cls_1724",
]
missing_1613 = [k for k in need_1613 if k not in globals()]
if missing_1613:
    raise RuntimeError(f"[16.13] Missing required vars: {missing_1613}")

# y target: 2024 LU as global numeric id
y_lu_global_2024 = df_all_1724["LU_2024"].map(
    lambda x: cls_to_id_1724.get(x, -1)
).astype(int).values

base_lu_global_2024_for_train = df_all_1724["LU_2017"].map(
    lambda x: cls_to_id_1724.get(x, -1)
).astype(int).values

# ---- true transform cells in scope ----
transform_mask_full_2024 = (
    df_all_1724["scope_2017_2024"].eq(1)
    & df_all_1724["update_type_2017_2024"].eq("transform")
    & (y_lu_global_2024 >= 0)
).values

transform_train_idx_2024 = idx_tr_1724_arr[
    transform_mask_full_2024[idx_tr_1724_arr]
]

transform_test_idx_2024 = idx_te_1724_arr[
    transform_mask_full_2024[idx_te_1724_arr]
]

if len(transform_train_idx_2024) == 0:
    raise RuntimeError("[16.13] No transform cells in training set. Please check 16.5 labels and train split.")

# ---- local class mapping for XGBoost ----
global_classes_2024 = np.sort(np.unique(y_lu_global_2024[transform_train_idx_2024]))

local_to_global_2024 = {i: int(g) for i, g in enumerate(global_classes_2024)}
global_to_local_2024 = {int(g): i for i, g in local_to_global_2024.items()}
num_local_classes_2024 = len(local_to_global_2024)

y_tr_transform_global_2024 = y_lu_global_2024[transform_train_idx_2024]
y_te_transform_global_2024 = y_lu_global_2024[transform_test_idx_2024]

y_tr_transform_local_2024 = np.array(
    [global_to_local_2024[int(v)] for v in y_tr_transform_global_2024],
    dtype=int
)

test_known_mask_2024 = np.array(
    [int(v) in global_to_local_2024 for v in y_te_transform_global_2024],
    dtype=bool
)

Z_tr_transform_2024 = Z_full_2024[transform_train_idx_2024]
Z_te_transform_2024 = Z_full_2024[transform_test_idx_2024]

print("===== 2017 -> 2024 Transform-only LU classifier =====")
print("Transform train cells:", len(transform_train_idx_2024))
print("Transform test cells:", len(transform_test_idx_2024))
print("Global classes in train:", global_classes_2024)
print("Local -> global:", local_to_global_2024)
print("Local class names:", {k: id_to_cls_1724.get(v, str(v)) for k, v in local_to_global_2024.items()})
print()

if num_local_classes_2024 < 2:
    raise RuntimeError(
        "[16.13] Transform-only classifier has fewer than 2 target classes in training set. "
        "This stage cannot train a multiclass XGBoost model."
    )

clf_transform_2024 = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="multi:softprob",
    num_class=num_local_classes_2024,
    eval_metric="mlogloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

clf_transform_2024.fit(Z_tr_transform_2024, y_tr_transform_local_2024)

pred_transform_local_2024_test = clf_transform_2024.predict(Z_te_transform_2024).astype(int)
pred_transform_global_2024_test = np.array(
    [local_to_global_2024[int(v)] for v in pred_transform_local_2024_test],
    dtype=int
)

if len(transform_test_idx_2024) > 0 and test_known_mask_2024.sum() > 0:
    print("[Transform target-LU accuracy, known classes only]")
    print(round(accuracy_score(
        y_te_transform_global_2024[test_known_mask_2024],
        pred_transform_global_2024_test[test_known_mask_2024],
    ), 4))
    print()

    label_names_2024 = [
        id_to_cls_1724.get(int(g), str(g))
        for g in global_classes_2024
    ]

    print(classification_report(
        y_te_transform_global_2024[test_known_mask_2024],
        pred_transform_global_2024_test[test_known_mask_2024],
        labels=list(global_classes_2024),
        target_names=label_names_2024,
        digits=4,
        zero_division=0,
    ))

    cm_transform_2024 = confusion_matrix(
        y_te_transform_global_2024[test_known_mask_2024],
        pred_transform_global_2024_test[test_known_mask_2024],
        labels=list(global_classes_2024),
    )

    print(pd.DataFrame(
        cm_transform_2024,
        index=[f"True_{n}" for n in label_names_2024],
        columns=[f"Pred_{n}" for n in label_names_2024],
    ))
else:
    print("No known-class transform cells in test set.")

# compatibility names for following cells
clf2_skl_2024 = clf_transform_2024
clf2_skl_upd_2024 = clf_transform_2024
clf2_skl_1724 = clf_transform_2024
clf2_skl_upd_1724 = clf_transform_2024

Z_tr = Z_tr_transform_2024
Z_te = Z_te_transform_2024

# %% [markdown]
# ## 16.14 2017 -> 2024 FAR / BCR regressors

# %%
# 原始代码单元格索引：159
# ============================================================
# 16.14 2017 -> 2024 FAR / BCR regressors
# Train on scope train cells.
# Predict final FAR_2024 / BCR_2024 for all cells.
#
# 兼容旧 sklearn:
#   不使用 mean_squared_error(..., squared=False)
# ============================================================

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

need_1614 = [
    "df_all_1724",
    "Z_full_2024",
    "idx_tr_scope_2024",
    "idx_te_scope_2024",
    "model_dir_2024",
]
missing_1614 = [k for k in need_1614 if k not in globals()]
if missing_1614:
    raise RuntimeError(f"[16.14] Missing required vars: {missing_1614}")

reg_train_idx_2024 = idx_tr_scope_2024
reg_test_idx_2024 = idx_te_scope_2024

y_far_2024 = df_all_1724["FAR_2024"].astype(float).values
y_bcr_2024 = df_all_1724["BCR_2024"].astype(float).values

valid_far_train_2024 = np.isfinite(y_far_2024[reg_train_idx_2024])
valid_far_test_2024 = np.isfinite(y_far_2024[reg_test_idx_2024])

valid_bcr_train_2024 = np.isfinite(y_bcr_2024[reg_train_idx_2024])
valid_bcr_test_2024 = np.isfinite(y_bcr_2024[reg_test_idx_2024])

if valid_far_train_2024.sum() == 0:
    raise RuntimeError("[16.14] No valid FAR training samples.")
if valid_bcr_train_2024.sum() == 0:
    raise RuntimeError("[16.14] No valid BCR training samples.")

far_reg_2024 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

bcr_reg_2024 = XGBRegressor(
    n_estimators=700,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)

far_reg_2024.fit(
    Z_full_2024[reg_train_idx_2024[valid_far_train_2024]],
    y_far_2024[reg_train_idx_2024[valid_far_train_2024]],
)

bcr_reg_2024.fit(
    Z_full_2024[reg_train_idx_2024[valid_bcr_train_2024]],
    y_bcr_2024[reg_train_idx_2024[valid_bcr_train_2024]],
)

far_pred_2024_full = far_reg_2024.predict(Z_full_2024)
bcr_pred_2024_full = bcr_reg_2024.predict(Z_full_2024)

far_pred_2024_full = np.clip(far_pred_2024_full, 0, None)
bcr_pred_2024_full = np.clip(bcr_pred_2024_full, 0, None)

far_pred_2024_test = far_pred_2024_full[reg_test_idx_2024]
bcr_pred_2024_test = bcr_pred_2024_full[reg_test_idx_2024]

def _rmse_compat(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

print("===== 2017 -> 2024 FAR / BCR regression =====")

print("[FAR, scope test only]")
if valid_far_test_2024.sum() > 0:
    y_far_true_test_2024 = y_far_2024[reg_test_idx_2024[valid_far_test_2024]]
    y_far_pred_test_2024 = far_pred_2024_test[valid_far_test_2024]

    print("MAE :", mean_absolute_error(y_far_true_test_2024, y_far_pred_test_2024))
    print("RMSE:", _rmse_compat(y_far_true_test_2024, y_far_pred_test_2024))
    print("R2  :", r2_score(y_far_true_test_2024, y_far_pred_test_2024))
else:
    print("No valid FAR test samples.")

print()
print("[BCR, scope test only]")
if valid_bcr_test_2024.sum() > 0:
    y_bcr_true_test_2024 = y_bcr_2024[reg_test_idx_2024[valid_bcr_test_2024]]
    y_bcr_pred_test_2024 = bcr_pred_2024_test[valid_bcr_test_2024]

    print("MAE :", mean_absolute_error(y_bcr_true_test_2024, y_bcr_pred_test_2024))
    print("RMSE:", _rmse_compat(y_bcr_true_test_2024, y_bcr_pred_test_2024))
    print("R2  :", r2_score(y_bcr_true_test_2024, y_bcr_pred_test_2024))
else:
    print("No valid BCR test samples.")

far_model_path_2024 = os.path.join(
    model_dir_2024,
    "xgb_far_2024_revised_two_line_scope.json",
)
bcr_model_path_2024 = os.path.join(
    model_dir_2024,
    "xgb_bcr_2024_revised_two_line_scope.json",
)

far_reg_2024.save_model(far_model_path_2024)
bcr_reg_2024.save_model(bcr_model_path_2024)

print()
print("Saved:", far_model_path_2024)
print("Saved:", bcr_model_path_2024)

# %% [markdown]
# ## 16.15 2017 -> 2024 Revised two-line final inference

# %%
# 原始代码单元格索引：161
# ============================================================
# 16.15 2017 -> 2024 Revised two-line final inference
# Logic:
#   1. update potential gate selects possible updated cells
#   2. transform-only LU classifier predicts target LU
#   3. if predicted LU != base LU -> transform
#   4. if predicted LU == base LU and predicted FAR/BCR changed -> renewal
#   5. otherwise none
#   6. out-of-scope remains out_of_scope
#
# 适配旧一年份代码：
#   LU_2017 / LU_2024 是中文类别，不能 astype(int)
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

need_16145 = [
    "df_all_1724",
    "Z_full_2024",
    "xgb_potential_2024",
    "clf_transform_2024",
    "local_to_global_2024",
    "cls_to_id_1724",
    "id_to_cls_1724",
    "far_pred_2024_full",
    "bcr_pred_2024_full",
    "idx_te_scope_2024",
]
missing_16145 = [k for k in need_16145 if k not in globals()]
if missing_16145:
    raise RuntimeError(f"[16.14.5] Missing required vars: {missing_16145}")

pred_df_all_2024 = df_all_1724.copy()

# ---- LU text/id mapping ----
base_lu_name_2024 = pred_df_all_2024["LU_2017"].astype(str).values
true_lu_name_2024 = pred_df_all_2024["LU_2024"].astype(str).values

base_lu_global_2024 = pred_df_all_2024["LU_2017"].map(
    lambda x: cls_to_id_1724.get(x, -1)
).astype(int).values

true_lu_global_2024 = pred_df_all_2024["LU_2024"].map(
    lambda x: cls_to_id_1724.get(x, -1)
).astype(int).values

scope_full_2024 = pred_df_all_2024["scope_2017_2024"].fillna(0).astype(int).values.astype(bool)

# ---- update gate ----
potential_prob_2024_full = xgb_potential_2024.predict_proba(Z_full_2024)[:, 1]
potential_gate_2024_full = potential_prob_2024_full >= UPDATE_TAU_2024

# ---- transform LU prediction ----
pred_transform_local_2024_full = clf_transform_2024.predict(Z_full_2024).astype(int)

pred_transform_global_2024_full = np.array(
    [local_to_global_2024[int(v)] for v in pred_transform_local_2024_full],
    dtype=int,
)

pred_transform_name_2024_full = np.array(
    [id_to_cls_1724.get(int(v), "缺失") for v in pred_transform_global_2024_full],
    dtype=object,
)

# ---- intensity prediction ----
base_far_2017 = pred_df_all_2024["FAR_2017"].astype(float).values
base_bcr_2017 = pred_df_all_2024["BCR_2017"].astype(float).values

pred_far_ratio_2017_2024 = (
    np.abs(far_pred_2024_full - base_far_2017)
    / np.maximum(np.abs(base_far_2017), 1e-6)
)

pred_bcr_ratio_2017_2024 = (
    np.abs(bcr_pred_2024_full - base_bcr_2017)
    / np.maximum(np.abs(base_bcr_2017), 1e-6)
)

pred_intensity_changed_2017_2024 = (
    (pred_far_ratio_2017_2024 >= INTENSITY_TAU_2024)
    | (pred_bcr_ratio_2017_2024 >= INTENSITY_TAU_2024)
)

# ---- final rule ----
pred_update_type_2017_2024 = np.full(len(pred_df_all_2024), "out_of_scope", dtype=object)

pred_lu_global_2024 = base_lu_global_2024.copy()
pred_lu_name_2024 = base_lu_name_2024.copy().astype(object)

in_scope_selected_2024 = scope_full_2024 & potential_gate_2024_full

pred_is_transform_2024 = (
    in_scope_selected_2024
    & (pred_transform_name_2024_full != base_lu_name_2024)
)

pred_is_renewal_2024 = (
    in_scope_selected_2024
    & (pred_transform_name_2024_full == base_lu_name_2024)
    & pred_intensity_changed_2017_2024
)

pred_is_none_2024 = (
    scope_full_2024
    & (~pred_is_transform_2024)
    & (~pred_is_renewal_2024)
)

pred_update_type_2017_2024[pred_is_none_2024] = "none"
pred_update_type_2017_2024[pred_is_transform_2024] = "transform"
pred_update_type_2017_2024[pred_is_renewal_2024] = "renewal"

pred_lu_global_2024[pred_is_transform_2024] = pred_transform_global_2024_full[pred_is_transform_2024]
pred_lu_name_2024[pred_is_transform_2024] = pred_transform_name_2024_full[pred_is_transform_2024]

# ---- write prediction columns ----
pred_df_all_2024["potential_update_prob_2017_2024"] = potential_prob_2024_full
pred_df_all_2024["potential_update_gate_2017_2024"] = potential_gate_2024_full.astype(int)

pred_df_all_2024["pred_transform_LU_2024"] = pred_transform_global_2024_full
pred_df_all_2024["pred_transform_LU_2024_name"] = pred_transform_name_2024_full

pred_df_all_2024["pred_LU_2024"] = pred_lu_global_2024
pred_df_all_2024["pred_LU_2024_name"] = pred_lu_name_2024

pred_df_all_2024["pred_FAR_2024"] = far_pred_2024_full
pred_df_all_2024["pred_BCR_2024"] = bcr_pred_2024_full

pred_df_all_2024["pred_far_ratio_2017_2024"] = pred_far_ratio_2017_2024
pred_df_all_2024["pred_bcr_ratio_2017_2024"] = pred_bcr_ratio_2017_2024
pred_df_all_2024["pred_intensity_changed_2017_2024"] = pred_intensity_changed_2017_2024.astype(int)

pred_df_all_2024["true_update_type_2017_2024"] = pred_df_all_2024["update_type_2017_2024"]
pred_df_all_2024["pred_update_type_2017_2024"] = pred_update_type_2017_2024

pred_df_all_2024["base_LU_2017_map"] = base_lu_name_2024
pred_df_all_2024["true_LU_2024_map"] = true_lu_name_2024
pred_df_all_2024["pred_transform_LU_2024_map"] = pred_transform_name_2024_full
pred_df_all_2024["final_LU_2024_map"] = pred_lu_name_2024

# ---- scope test evaluation ----
test_scope_eval_idx_2024 = np.asarray(idx_te_scope_2024, dtype=int)

true_type_test_2024 = pred_df_all_2024.loc[
    test_scope_eval_idx_2024, "true_update_type_2017_2024"
].astype(str).values

pred_type_test_2024 = pred_df_all_2024.loc[
    test_scope_eval_idx_2024, "pred_update_type_2017_2024"
].astype(str).values

true_lu_test_2024 = true_lu_name_2024[test_scope_eval_idx_2024]
pred_lu_test_2024 = pred_lu_name_2024[test_scope_eval_idx_2024]

true_updated_test_2024 = pred_df_all_2024.loc[
    test_scope_eval_idx_2024, "updated_2017_2024"
].astype(int).values

final_updated_test_2024 = np.isin(pred_type_test_2024, ["transform", "renewal"]).astype(int)

transform_test_mask_2024 = true_type_test_2024 == "transform"
renewal_test_mask_2024 = true_type_test_2024 == "renewal"
none_test_mask_2024 = true_type_test_2024 == "none"

print("===== Suzhou 2017 -> 2024 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_full_2024.sum())} / {len(pred_df_all_2024)}")
print(f"Update threshold        = {UPDATE_TAU_2024:.2f}")
print(f"FAR/BCR change threshold= {INTENSITY_TAU_2024:.2f}")
print()

print("[LU prediction accuracy, scope test only]")
print("Overall LU Acc                  =", round(accuracy_score(true_lu_test_2024, pred_lu_test_2024), 4))

if transform_test_mask_2024.sum() > 0:
    print("Transform target-LU Acc          =", round(accuracy_score(
        true_lu_test_2024[transform_test_mask_2024],
        pred_lu_test_2024[transform_test_mask_2024],
    ), 4))
else:
    print("Transform target-LU Acc          = NA")

if renewal_test_mask_2024.sum() > 0:
    print("Renewal LU-inheritance Acc       =", round(accuracy_score(
        true_lu_test_2024[renewal_test_mask_2024],
        pred_lu_test_2024[renewal_test_mask_2024],
    ), 4), " <-- 仅作参考，不作为 Renewal 模型准确率")
else:
    print("Renewal LU-inheritance Acc       = NA  <-- 仅作参考，不作为 Renewal 模型准确率")

if none_test_mask_2024.sum() > 0:
    print("Non-updated LU-inheritance Acc   =", round(accuracy_score(
        true_lu_test_2024[none_test_mask_2024],
        pred_lu_test_2024[none_test_mask_2024],
    ), 4), " <-- 仅作参考")
else:
    print("Non-updated LU-inheritance Acc   = NA  <-- 仅作参考")

print()
print("[Updated detection, scope test only]")
print("Potential-gate Updated Acc       =", round(accuracy_score(
    true_updated_test_2024,
    potential_gate_2024_full[test_scope_eval_idx_2024].astype(int),
), 4))
print("Final-rule Updated Acc           =", round(accuracy_score(
    true_updated_test_2024,
    final_updated_test_2024,
), 4))
print("Gate positive but final none     =", int((
    potential_gate_2024_full[test_scope_eval_idx_2024]
    & (pred_type_test_2024 == "none")
).sum()))

print()
print("[Update type classification: None / Transform / Renewal, scope test only]")
labels_type_2024 = ["none", "transform", "renewal"]

print(classification_report(
    true_type_test_2024,
    pred_type_test_2024,
    labels=labels_type_2024,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0,
))

cm_2024 = confusion_matrix(
    true_type_test_2024,
    pred_type_test_2024,
    labels=labels_type_2024,
)

cm_2024_df = pd.DataFrame(
    cm_2024,
    index=["True_none", "True_transform", "True_renewal"],
    columns=["Pred_none", "Pred_transform", "Pred_renewal"],
)

print(cm_2024_df)

report_2024 = classification_report(
    true_type_test_2024,
    pred_type_test_2024,
    labels=labels_type_2024,
    target_names=["none", "transform", "renewal"],
    output_dict=True,
    zero_division=0,
)

metric_by_type_2024 = pd.DataFrame([
    {
        "type": k,
        "precision": report_2024[k]["precision"],
        "recall": report_2024[k]["recall"],
        "f1": report_2024[k]["f1-score"],
        "support": report_2024[k]["support"],
    }
    for k in ["none", "transform", "renewal"]
])

print()
print("[Metric by update type]")
print(metric_by_type_2024)

print()
print("[Test counts: true type]")
print(pd.Series(true_type_test_2024).value_counts())

print()
print("[Test counts: predicted type]")
print(pd.Series(pred_type_test_2024).value_counts())

print()
print("[Full-node predicted type counts, with out_of_scope]")
print(pred_df_all_2024["pred_update_type_2017_2024"].value_counts())

pred_df_full_2024 = pred_df_all_2024.copy()
pred_df_2024 = pred_df_all_2024.loc[test_scope_eval_idx_2024].copy()

# compatibility names
pred_df_all = pred_df_all_2024

print()
print("pred_df_2024:", pred_df_2024.shape)

# %% [markdown]
# ## 16.16 Visualization (2 maps + FAR map) for 2024 prediction

# %%
# 原始代码单元格索引：163
# ============================================================
# 16.16) Scope-limited revised two-line visualization for Suzhou 2017 -> 2024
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_2024 = os.path.join(DATA_DIR, "Exports_2024", "revised_two_line_2024_scope")
os.makedirs(EXPORT_DIR_2024, exist_ok=True)

need_vars = [
    "grid_clipped_1724",
    "df_all_1724",
    "pred_df_all_2024",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[16.16] Missing required variables: {missing}. Please run revised Sections 16.5-16.14.5 first.")

grid_vis_2024 = grid_clipped_1724.copy()
pred_vis_2024 = pred_df_all_2024.copy()

grid_vis_2024["cell_id"] = grid_vis_2024["cell_id"].astype(int)
df_all_1724["cell_id"] = df_all_1724["cell_id"].astype(int)
pred_vis_2024["cell_id"] = pred_vis_2024["cell_id"].astype(int)

print("[16.16 spatial sanity]")
print("grid_clipped_1724:", len(grid_vis_2024))
print("df_all_1724:", len(df_all_1724))
print("pred_df_all_2024:", len(pred_vis_2024))

grid_ids_2024 = set(grid_vis_2024["cell_id"].tolist())
df_ids_2024 = set(df_all_1724["cell_id"].tolist())
pred_ids_2024 = set(pred_vis_2024["cell_id"].tolist())

print("grid ids not in df_all_1724:", len(grid_ids_2024 - df_ids_2024))
print("grid ids not in pred_df_all_2024:", len(grid_ids_2024 - pred_ids_2024))

if len(grid_ids_2024 - df_ids_2024) > 0:
    raise RuntimeError("[16.16] grid_clipped_1724 and df_all_1724 are not aligned. Please rerun Sections 16.3-16.5.")
if len(grid_ids_2024 - pred_ids_2024) > 0:
    raise RuntimeError("[16.16] grid_clipped_1724 and pred_df_all_2024 are not aligned. Please rerun Section 16.14.5.")

def place_legend_below_2024(
    fig,
    ax,
    legend_items,
    ncol=3,
    y=-0.012,
    fontsize=11,
    bottom=0.08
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

def save_map_2024(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

def rgb_to_hex_2024(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

COLORS_CN_2024 = {
    "居住类":       rgb_to_hex_2024(255, 255, 45),
    "商业类":       rgb_to_hex_2024(255,   0,  0),
    "公服设施类":   rgb_to_hex_2024(255, 159, 127),
    "公共空间类":   rgb_to_hex_2024(  0, 255,  0),
    "基础设施类":   rgb_to_hex_2024(  0,  99, 128),
    "工业类":       rgb_to_hex_2024(187, 150, 116),
    "农林用地":     rgb_to_hex_2024(245, 248, 220),
    "村镇":         rgb_to_hex_2024(255, 211, 128),
    "水域":         rgb_to_hex_2024( 51, 142, 192),
    "预留用地":     rgb_to_hex_2024(255, 255, 255),
    "特殊用地":     rgb_to_hex_2024(133, 145,  86),
    "道路用地":     rgb_to_hex_2024(183, 183, 183),
    "缺失":         rgb_to_hex_2024(230, 230, 230),
}

CN2EN_2024 = {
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

SIX_CN_2024 = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

base_cols_2024 = [
    "cell_id",
    "LU_2017",
    "LU_2024",
    "FAR_2017",
    "BCR_2017",
    "FAR_2024",
    "BCR_2024",
    "scope_2017_2024",
    "is_scope_2017_2024",
    "updated_2017_2024",
    "update_type_2017_2024",
    "far_ratio_2017_2024",
    "bcr_ratio_2017_2024",
]
base_cols_2024 = [c for c in base_cols_2024 if c in df_all_1724.columns]

gdf_map_2024 = (
    grid_vis_2024[["cell_id", "geometry"]]
    .merge(df_all_1724[base_cols_2024], on="cell_id", how="left")
    .merge(pred_vis_2024, on="cell_id", how="left", suffixes=("", "_predtbl"))
)

for c in list(gdf_map_2024.columns):
    if c.endswith("_predtbl"):
        base_c = c.replace("_predtbl", "")
        if base_c not in gdf_map_2024.columns:
            gdf_map_2024[base_c] = gdf_map_2024[c]
        else:
            gdf_map_2024[base_c] = gdf_map_2024[base_c].combine_first(gdf_map_2024[c])
        gdf_map_2024 = gdf_map_2024.drop(columns=[c])

gdf_map_2024["scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].fillna(0).astype(int)
gdf_map_2024["is_scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].astype(bool)

if "true_update_type_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["true_update_type_2017_2024"] = gdf_map_2024["update_type_2017_2024"]

gdf_map_2024["true_update_type_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].fillna("out_of_scope")
gdf_map_2024["pred_update_type_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].fillna("out_of_scope")

gdf_map_2024["RAW_2017"] = gdf_map_2024["LU_2017"].fillna("缺失").astype(str)
gdf_map_2024["OBS_2024"] = gdf_map_2024["LU_2024"].fillna("缺失").astype(str)
gdf_map_2024["pred_LU_2024"] = gdf_map_2024["pred_LU_2024"].fillna(gdf_map_2024["RAW_2017"])

if "pred_LU_2024_name" in gdf_map_2024.columns:
    gdf_map_2024["pred_LU_2024"] = gdf_map_2024["pred_LU_2024_name"].fillna(gdf_map_2024["RAW_2017"]).astype(str)

gdf_map_2024["true_far_ratio_2017_2024"] = gdf_map_2024["far_ratio_2017_2024"]
gdf_map_2024["true_bcr_ratio_2017_2024"] = gdf_map_2024["bcr_ratio_2017_2024"]

gdf_map_2024["is_pred_transform_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].eq("transform")
gdf_map_2024["is_pred_renewal_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].eq("renewal")
gdf_map_2024["is_pred_updated_any_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].isin(["transform", "renewal"])

gdf_map_2024["is_true_transform_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].eq("transform")
gdf_map_2024["is_true_renewal_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].eq("renewal")
gdf_map_2024["is_true_updated_any_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].isin(["transform", "renewal"])

gdf_map_2024["final_LU_2024_map"] = gdf_map_2024["RAW_2017"].astype(str)
gdf_map_2024.loc[gdf_map_2024["is_pred_transform_2017_2024"], "final_LU_2024_map"] = (
    gdf_map_2024.loc[gdf_map_2024["is_pred_transform_2017_2024"], "pred_LU_2024"].astype(str)
)

gdf_map_2024["plot_color_full_lu"] = gdf_map_2024["final_LU_2024_map"].map(lambda k: COLORS_CN_2024.get(k, FALLBACK))
gdf_map_2024.loc[~gdf_map_2024["is_scope_2017_2024"], "plot_color_full_lu"] = OUT_SCOPE_GREY

full_gdf_2024 = gdf_map_2024.copy()

# ---------- Map A: Predicted Transform-only LU ----------
plotA_2024 = gdf_map_2024.copy()
plotA_2024["plot_color"] = OUT_SCOPE_GREY
plotA_2024.loc[plotA_2024["is_scope_2017_2024"], "plot_color"] = GREY
plotA_2024.loc[plotA_2024["is_pred_transform_2017_2024"], "plot_color"] = (
    plotA_2024.loc[plotA_2024["is_pred_transform_2017_2024"], "pred_LU_2024"]
    .map(lambda k: COLORS_CN_2024.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA_2024.plot(color=plotA_2024["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2024) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present = plotA_2024.loc[plotA_2024["is_pred_transform_2017_2024"], "pred_LU_2024"].dropna().unique().tolist()
present = [k for k in SIX_CN_2024 if k in present]

legend_items = [
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-predicted-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
legend_items += [
    Patch(facecolor=COLORS_CN_2024[k], edgecolor="none", label=CN2EN_2024.get(k, k))
    for k in present
]
place_legend_below_2024(fig, ax, legend_items, ncol=3, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_transform_only_LU.png")
save_map_2024(fig, outA)

# ---------- Map B: Full extent LU ----------
plotB_2024 = gdf_map_2024.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB_2024.plot(color=plotB_2024["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2024) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=2017 Baseline", fontsize=14)
ax.set_axis_off()

six_order = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
non_order = ["农林用地", "村镇", "水域", "道路用地", "特殊用地", "预留用地", "缺失"]
present_all = set(plotB_2024.loc[plotB_2024["is_scope_2017_2024"], "final_LU_2024_map"].dropna().unique().tolist())

legend_items = [
    Patch(facecolor=COLORS_CN_2024.get(k, FALLBACK), edgecolor="none", label=CN2EN_2024.get(k, k))
    for k in six_order + non_order
    if k in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below_2024(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR_2024, "map_2024_scope_full_extent_predicted_two_line_LU.png")
save_map_2024(fig, outB)

# ---------- Map C: Predicted-updated FAR ----------
plotC_2024 = gdf_map_2024.copy()
mask_pred_updated_any_2024 = plotC_2024["is_pred_updated_any_2017_2024"].astype(bool).values
plotC_2024["far_show"] = np.nan
plotC_2024.loc[mask_pred_updated_any_2024, "far_show"] = plotC_2024.loc[mask_pred_updated_any_2024, "pred_FAR_2024"].astype(float)

vals_far = plotC_2024["far_show"].dropna().values
if len(vals_far) > 0:
    vmin = float(np.percentile(vals_far, 2))
    vmax = float(np.percentile(vals_far, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.viridis_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotC_2024.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotC_2024.loc[plotC_2024["is_scope_2017_2024"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC_2024.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2024) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_updated_pred_FAR.png")
    save_map_2024(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- Map D: Predicted-updated BCR ----------
plotD_2024 = gdf_map_2024.copy()
plotD_2024["bcr_show"] = np.nan
plotD_2024.loc[mask_pred_updated_any_2024, "bcr_show"] = plotD_2024.loc[mask_pred_updated_any_2024, "pred_BCR_2024"].astype(float)

vals_bcr = plotD_2024["bcr_show"].dropna().values
if len(vals_bcr) > 0:
    vmin = float(np.percentile(vals_bcr, 2))
    vmax = float(np.percentile(vals_bcr, 98))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.magma_r

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
    plotD_2024.plot(color=OUT_SCOPE_GREY, linewidth=0, ax=ax)
    plotD_2024.loc[plotD_2024["is_scope_2017_2024"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD_2024.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2024) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_updated_pred_BCR.png")
    save_map_2024(fig, outD)
else:
    print("[Skip] No predicted-updated BCR values to plot.")

# ---------- Map E: Predicted update type ----------
plotE_2024 = gdf_map_2024.copy()
UPDATE_TYPE_COLORS_2024 = {
    "transform": RED,
    "renewal": ORANGE,
    "none": GREY,
    "out_of_scope": OUT_SCOPE_GREY,
}
plotE_2024["plot_color_update_type"] = plotE_2024["pred_update_type_2017_2024"].map(
    lambda k: UPDATE_TYPE_COLORS_2024.get(k, OUT_SCOPE_GREY)
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE_2024.plot(color=plotE_2024["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (2017-2024)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR_2024, "map_2024_scope_pred_update_type_transform_renewal.png")
save_map_2024(fig, outE)

# ---------- Map F: Update type correctness ----------
plotF_2024 = gdf_map_2024.copy()
plotF_2024["type_correct_2017_2024"] = (
    plotF_2024["pred_update_type_2017_2024"].astype(str)
    == plotF_2024["true_update_type_2017_2024"].astype(str)
)

mask_scope_2024 = plotF_2024["is_scope_2017_2024"].astype(bool).values
mask_relevant_2024 = (
    mask_scope_2024
    & (
        plotF_2024["true_update_type_2017_2024"].isin(["transform", "renewal"])
        | plotF_2024["pred_update_type_2017_2024"].isin(["transform", "renewal"])
    ).values
)

plotF_2024["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF_2024.loc[mask_scope_2024, "plot_color_type_correct"] = GREY
plotF_2024.loc[mask_relevant_2024 & (plotF_2024["type_correct_2017_2024"] == True), "plot_color_type_correct"] = GREEN
plotF_2024.loc[mask_relevant_2024 & (plotF_2024["type_correct_2017_2024"] == False), "plot_color_type_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotF_2024.plot(color=plotF_2024["plot_color_type_correct"], linewidth=0, ax=ax)
ax.set_title("Update Type Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct update type"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong update type"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope true None and predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outF = os.path.join(EXPORT_DIR_2024, "map_2024_scope_update_type_correct_wrong.png")
save_map_2024(fig, outF)

# ---------- Map G: True-transform target LU correctness ----------
plotG_2024 = gdf_map_2024.copy()
mask_true_transform_2024 = plotG_2024["is_true_transform_2017_2024"].astype(bool).values

correct_transform_lu_2024 = np.zeros(len(plotG_2024), dtype=bool)
correct_transform_lu_2024[mask_true_transform_2024] = (
    (plotG_2024.loc[mask_true_transform_2024, "pred_update_type_2017_2024"].astype(str).values == "transform")
    & (
        plotG_2024.loc[mask_true_transform_2024, "pred_LU_2024"].astype(str).values
        == plotG_2024.loc[mask_true_transform_2024, "OBS_2024"].astype(str).values
    )
)

plotG_2024["is_correct_true_transform_LU_2024"] = pd.Series(pd.NA, index=plotG_2024.index, dtype="boolean")
plotG_2024.loc[mask_true_transform_2024, "is_correct_true_transform_LU_2024"] = correct_transform_lu_2024[mask_true_transform_2024]

plotG_2024["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG_2024.loc[plotG_2024["is_scope_2017_2024"], "plot_color_transform_lu_correct"] = GREY
plotG_2024.loc[mask_true_transform_2024 & correct_transform_lu_2024, "plot_color_transform_lu_correct"] = GREEN
plotG_2024.loc[mask_true_transform_2024 & (~correct_transform_lu_2024), "plot_color_transform_lu_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotG_2024.plot(color=plotG_2024["plot_color_transform_lu_correct"], linewidth=0, ax=ax)
ax.set_title("True Transform Cells — Target LU Prediction Correctness (2024)\nScope: six-lineage to six-lineage", fontsize=13)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct Transform target LU"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong or missed Transform"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope non-true-transform"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outG = os.path.join(EXPORT_DIR_2024, "map_2024_scope_true_transform_LU_correct_wrong.png")
save_map_2024(fig, outG)

# ---------- Maps H-I: FAR/BCR intensity-change correctness ----------
INTENSITY_TAU_2024 = globals().get("INTENSITY_TAU_2024", 0.20)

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

intensity_correct_2024 = np.zeros(len(plotI_2024), dtype=bool)
intensity_correct_2024[scope_mask_2024] = (
    true_intensity_change_2024[scope_mask_2024]
    == pred_intensity_change_2024[scope_mask_2024]
)

plotI_2024["intensity_correct_2017_2024"] = pd.Series(pd.NA, index=plotI_2024.index, dtype="boolean")
plotI_2024.loc[scope_mask_2024, "intensity_correct_2017_2024"] = intensity_correct_2024[scope_mask_2024]

plotI_2024["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2024.loc[scope_mask_2024 & intensity_correct_2024, "plot_color_intensity_correct"] = GREEN
plotI_2024.loc[scope_mask_2024 & (~intensity_correct_2024), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outH = os.path.join(EXPORT_DIR_2024, "map_2024_scope_intensity_change_correct_wrong.png")
save_map_2024(fig, outH)

plotI_2024["intensity_error_type_2017_2024"] = "out_of_scope"
plotI_2024.loc[scope_mask_2024 & (~true_intensity_change_2024) & (~pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "true_negative"
plotI_2024.loc[scope_mask_2024 & (~true_intensity_change_2024) & ( pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "false_positive"
plotI_2024.loc[scope_mask_2024 & ( true_intensity_change_2024) & (~pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "false_negative"
plotI_2024.loc[scope_mask_2024 & ( true_intensity_change_2024) & ( pred_intensity_change_2024), "intensity_error_type_2017_2024"] = "true_positive"

ERROR_COLORS_2024 = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_2024["plot_color_intensity_error_type"] = plotI_2024["intensity_error_type_2017_2024"].map(ERROR_COLORS_2024)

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
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outI = os.path.join(EXPORT_DIR_2024, "map_2024_scope_intensity_change_error_type.png")
save_map_2024(fig, outI)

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

n_true_transform = int((scope_gdf_2024["true_update_type_2017_2024"] == "transform").sum())
n_true_transform_correct = int((mask_true_transform_2024 & correct_transform_lu_2024).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2024 map stats =====")
print("Scope cells:", int(gdf_map_2024["is_scope_2017_2024"].sum()))
print("Out-of-scope cells:", int((~gdf_map_2024["is_scope_2017_2024"]).sum()))
print("\n[Update type classification report: scope only]")
print(report_df_2024)
print("\n[Update type confusion matrix: scope only]")
print(cm_df_2024)
print(f"\nTrue-transform target LU accuracy: {acc_true_transform_lu:.4f} ({n_true_transform_correct}/{n_true_transform})")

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

out_report_int = os.path.join(EXPORT_DIR_2024, "intensity_change_classification_report_2024_scope.txt")
with open(out_report_int, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2024:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_2024:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_2024:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_2024:.4f}\n\n")
    f.write(report_int_2024)
    f.write("\n\n")
    f.write(cm_int_2024.to_string())

print("Exported intensity report:", out_report_int)

out_cm_int = os.path.join(EXPORT_DIR_2024, "intensity_change_confusion_matrix_2024_scope.csv")
cm_int_2024.to_csv(out_cm_int, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_cm_int)

out_csv_int = os.path.join(EXPORT_DIR_2024, "intensity_change_attributes_2024_scope.csv")
plotI_2024.drop(columns="geometry").to_csv(out_csv_int, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_csv_int)

intensity_gdf_2024 = plotI_2024.copy()
full_gdf_2024 = gdf_map_2024.copy()

print("All outputs in:", EXPORT_DIR_2024)

# %% [markdown]
# ## 16.17 SHAP analysis (Updated-only, TEST set) — 2017→2024（English, emb removed）

# %%
# 原始代码单元格索引：165
# ============================================================
# 16.17) SHAP analysis for 2024 transform-only classifier
# - classifier: clf2_skl_2024 outputs local classes
# - local_to_global_2024 maps local -> global six-class id
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output: one SHAP beeswarm per local class
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_2024_SHAP = os.path.join(
    DATA_DIR,
    "Exports_2024",
    "revised_two_line_2024_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_2024_SHAP, exist_ok=True)

# ---- compatibility: use the same classifier name style as previous stages ----
if "clf2_skl_2024" not in globals():
    if "clf_transform_2024" in globals():
        clf2_skl_2024 = clf_transform_2024
    elif "clf2_skl_1724" in globals():
        clf2_skl_2024 = clf2_skl_1724
    elif "clf2_skl" in globals():
        clf2_skl_2024 = clf2_skl
    else:
        raise RuntimeError("[16.17] Missing transform-only classifier: clf2_skl_2024 / clf_transform_2024")

need_vars = [
    "clf2_skl_2024",
    "Z_full_2024",
    "feat_names_2024",
    "local_to_global_2024",
    "global_to_local_2024",
    "num_local_classes_2024",
    "id_to_cls_1724",
    "data_1724",
    "df_all_1724"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[16.17] Missing required variables from revised 16.13: {missing}")

test_mask_np_2024 = data_1724.test_mask.cpu().numpy()
transform_test_2024 = df_all_1724["update_type_2017_2024"].values[test_mask_np_2024] == "transform"

Z_te_all_2024 = Z_full_2024[test_mask_np_2024]
y_te_all_2024_global = data_1724.y_cls.cpu().numpy()[test_mask_np_2024]

Z_te_upd_full_2024 = Z_te_all_2024[transform_test_2024]
y_te_upd_global_2024 = y_te_all_2024_global[transform_test_2024]

print("[16.17][SHAP] true transform samples in test:", len(Z_te_upd_full_2024))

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
        CN2EN_CLASS_2024.get(
            id_to_cls_1724[local_to_global_2024[i]],
            id_to_cls_1724[local_to_global_2024[i]]
        )
        for i in local_class_ids_2024
    ]

    y_te_upd_local_2024 = np.array(
        [global_to_local_2024.get(int(g), -1) for g in y_te_upd_global_2024],
        dtype=int
    )

    y_pred_upd_local_2024 = clf2_skl_2024.predict(Z_te_upd_full_2024).astype(int)

    valid_mask_2024 = y_te_upd_local_2024 >= 0

    if valid_mask_2024.sum() == 0:
        print("[Warn] Transform test classes were absent from transform train classes; skip report and SHAP.")
    else:
        report_df_2024 = pd.DataFrame(
            classification_report(
                y_te_upd_local_2024[valid_mask_2024],
                y_pred_upd_local_2024[valid_mask_2024],
                labels=local_class_ids_2024,
                target_names=local_class_names_en_2024,
                output_dict=True,
                zero_division=0
            )
        ).transpose()

        report_path_2024 = os.path.join(
            EXPORT_DIR_2024_SHAP,
            "transform_only_classification_report_EN.csv"
        )
        report_df_2024.to_csv(report_path_2024, encoding="utf-8-sig")
        print("Saved:", report_path_2024)

        cm_2024 = confusion_matrix(
            y_te_upd_local_2024[valid_mask_2024],
            y_pred_upd_local_2024[valid_mask_2024],
            labels=local_class_ids_2024
        )

        cm_df_2024 = pd.DataFrame(
            cm_2024,
            index=[f"True_{c}" for c in local_class_names_en_2024],
            columns=[f"Pred_{c}" for c in local_class_names_en_2024],
        )

        cm_path_2024 = os.path.join(
            EXPORT_DIR_2024_SHAP,
            "transform_only_confusion_matrix_EN.csv"
        )
        cm_df_2024.to_csv(cm_path_2024, encoding="utf-8-sig")
        print("Saved:", cm_path_2024)

        def pred_contribs_2024(Zmat):
            d = xgb.DMatrix(
                Zmat.astype(np.float32, copy=False),
                feature_names=feat_names_2024
            )
            return clf2_skl_2024.get_booster().predict(d, pred_contribs=True)

        def normalize_multiclass_contribs_local_2024(contribs, n_features_total, n_classes_local):
            arr = np.asarray(contribs)
            F = n_features_total
            C = n_classes_local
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
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected C={C}, F+1={Fp1}")

            if arr.ndim == 2:
                N, M = arr.shape
                if M == Fp1 * C:
                    resh = arr.reshape(N, C, Fp1)
                    return np.transpose(resh[:, :, :F], (0, 2, 1))
                raise ValueError(f"Unexpected SHAP shape: {arr.shape}; expected M={(Fp1 * C)}")

            raise ValueError(f"Unexpected SHAP ndim: {arr.ndim}")

        x_idx_2024 = [
            i for i, n in enumerate(feat_names_2024)
            if not str(n).startswith("emb_")
        ]

        Z_te_upd_2024 = Z_te_upd_full_2024[:, x_idx_2024]
        x_feat_names_2024_only = [feat_names_2024[i] for i in x_idx_2024]

        def feature_name_en_2024(n):
            n = str(n)

            if n.startswith("LU"):
                parts = n.split("_", 1)
                if len(parts) == 2:
                    year, cls = parts
                    return f"{year} land-use = {CN2EN_CLASS_2024.get(cls, cls)}"

            if n.startswith("nbr") and "_cnt_" in n:
                year, rest = n.split("_cnt_", 1)
                return f"{year} neighbors ({CN2EN_CLASS_2024.get(rest, rest)})"

            if n.startswith("nbr") and "_prp_" in n:
                year, rest = n.split("_prp_", 1)
                return f"{year} neighbor proportion ({CN2EN_CLASS_2024.get(rest, rest)})"

            return n

        x_feat_names_en_2024 = [feature_name_en_2024(n) for n in x_feat_names_2024_only]

        contribs_full_2024 = pred_contribs_2024(Z_te_upd_full_2024)

        shap_full_2024 = normalize_multiclass_contribs_local_2024(
            contribs_full_2024,
            n_features_total=len(feat_names_2024),
            n_classes_local=num_local_classes_2024
        )

        shap_x_2024 = shap_full_2024[:, x_idx_2024, :]

        for local_c in range(num_local_classes_2024):
            global_c = local_to_global_2024[local_c]
            class_name_en = CN2EN_CLASS_2024.get(
                id_to_cls_1724[global_c],
                id_to_cls_1724[global_c]
            )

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
            out_png = os.path.join(
                EXPORT_DIR_2024_SHAP,
                f"shap_beeswarm_2024_transform_only_{safe_name}.png"
            )
            plt.savefig(out_png, dpi=300, bbox_inches="tight")
            plt.close()

            print("Saved:", out_png)

        print("Step 16.17 completed: 2024 Transform-only SHAP")
        print("Output:", EXPORT_DIR_2024_SHAP)
        print("Local classes:", local_class_names_en_2024)

# %% [markdown]
# ## 16.18 成本收益

# %%
# 原始代码单元格索引：167
# ============================================================
# 16.18 2017 -> 2024 Cost-benefit evaluation
# Based on final revised two-line prediction result.
# Output:
#   DATA_DIR/Exports_2024/revised_two_line_2024_scope
# ============================================================

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

COST_BENEFIT_DIR_2024 = os.path.join(EXPORT_DIR_2024, "cost_benefit")
os.makedirs(COST_BENEFIT_DIR_2024, exist_ok=True)

if "gdf_map_2024" in globals():
    cb_2024 = gdf_map_2024.copy()
elif "full_gdf_2024" in globals():
    cb_2024 = full_gdf_2024.copy()
else:
    raise RuntimeError("[16.18] Missing gdf_map_2024 / full_gdf_2024. Please run revised 16.16 first.")

# ---- area ----
if cb_2024.crs is not None and cb_2024.crs.is_geographic:
    cb_metric_2024 = cb_2024.to_crs(3857)
else:
    cb_metric_2024 = cb_2024.copy()

cb_2024["cell_area_m2"] = cb_metric_2024.geometry.area.values
cb_2024["cell_area_ha"] = cb_2024["cell_area_m2"] / 10000.0

# ---- basic predicted update masks ----
cb_2024["is_scope_2017_2024"] = cb_2024["scope_2017_2024"].fillna(0).astype(int)
cb_2024["is_pred_transform_2017_2024"] = cb_2024["pred_update_type_2017_2024"].astype(str).eq("transform").astype(int)
cb_2024["is_pred_renewal_2017_2024"] = cb_2024["pred_update_type_2017_2024"].astype(str).eq("renewal").astype(int)
cb_2024["is_pred_updated_2017_2024"] = cb_2024["pred_update_type_2017_2024"].astype(str).isin(["transform", "renewal"]).astype(int)

# ---- intensity benefit ----
cb_2024["base_FAR_2017"] = pd.to_numeric(cb_2024["FAR_2017"], errors="coerce")
cb_2024["pred_FAR_2024_cb"] = pd.to_numeric(cb_2024["pred_FAR_2024"], errors="coerce")

cb_2024["base_floor_area_2017"] = cb_2024["base_FAR_2017"].fillna(0) * cb_2024["cell_area_m2"]
cb_2024["pred_floor_area_2024"] = cb_2024["pred_FAR_2024_cb"].fillna(0) * cb_2024["cell_area_m2"]
cb_2024["delta_floor_area_2017_2024"] = cb_2024["pred_floor_area_2024"] - cb_2024["base_floor_area_2017"]

# ---- simple planning interpretation score ----
benefit_lu_weight_2024 = {
    "公共空间类": 1.20,
    "公服设施类": 1.15,
    "基础设施类": 1.10,
    "商业类": 1.00,
    "居住类": 0.95,
    "工业类": 0.85,
    "其他": 0.80,
    "缺失": 0.80,
}

cost_update_weight_2024 = {
    "none": 0.00,
    "transform": 1.00,
    "renewal": 0.55,
    "out_of_scope": 0.00,
}

cb_2024["benefit_lu_weight_2024"] = cb_2024["final_LU_2024_map"].map(benefit_lu_weight_2024).fillna(0.80)
cb_2024["cost_update_weight_2024"] = cb_2024["pred_update_type_2017_2024"].map(cost_update_weight_2024).fillna(0.00)

positive_delta_floor_2024 = cb_2024["delta_floor_area_2017_2024"].clip(lower=0)

cb_2024["benefit_score_2017_2024"] = (
    cb_2024["is_scope_2017_2024"]
    * (
        positive_delta_floor_2024 / 1000.0
        + cb_2024["cell_area_ha"] * cb_2024["benefit_lu_weight_2024"]
    )
)

cb_2024["cost_score_2017_2024"] = (
    cb_2024["is_scope_2017_2024"]
    * cb_2024["is_pred_updated_2017_2024"]
    * cb_2024["cell_area_ha"]
    * cb_2024["cost_update_weight_2024"]
)

cb_2024["net_benefit_score_2017_2024"] = (
    cb_2024["benefit_score_2017_2024"] - cb_2024["cost_score_2017_2024"]
)

# ---- classify cost-benefit type ----
cb_2024["cost_benefit_type_2017_2024"] = "out_of_scope"

scope_cb_mask_2024 = cb_2024["is_scope_2017_2024"].eq(1)

q_low_2024 = cb_2024.loc[scope_cb_mask_2024, "net_benefit_score_2017_2024"].quantile(0.33)
q_high_2024 = cb_2024.loc[scope_cb_mask_2024, "net_benefit_score_2017_2024"].quantile(0.67)

cb_2024.loc[
    scope_cb_mask_2024 & cb_2024["net_benefit_score_2017_2024"].ge(q_high_2024),
    "cost_benefit_type_2017_2024"
] = "high_net_benefit"

cb_2024.loc[
    scope_cb_mask_2024
    & cb_2024["net_benefit_score_2017_2024"].lt(q_high_2024)
    & cb_2024["net_benefit_score_2017_2024"].ge(q_low_2024),
    "cost_benefit_type_2017_2024"
] = "medium_net_benefit"

cb_2024.loc[
    scope_cb_mask_2024 & cb_2024["net_benefit_score_2017_2024"].lt(q_low_2024),
    "cost_benefit_type_2017_2024"
] = "low_net_benefit"

cost_benefit_color_map_2024 = {
    "high_net_benefit": "#2ca25f",
    "medium_net_benefit": "#fee08b",
    "low_net_benefit": "#d73027",
    "out_of_scope": "#eeeeee",
}

fig, ax = plt.subplots(figsize=(9, 11))
cb_2024.plot(
    color=cb_2024["cost_benefit_type_2017_2024"].map(cost_benefit_color_map_2024).fillna("#eeeeee"),
    linewidth=0,
    ax=ax,
)
ax.set_title(
    "Cost-benefit Evaluation of Predicted Updates (2017–2024)\nScope: six-lineage to six-lineage",
    fontsize=16,
)
ax.set_axis_off()

handles = [
    mpatches.Patch(color=cost_benefit_color_map_2024["high_net_benefit"], label="High net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2024["medium_net_benefit"], label="Medium net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2024["low_net_benefit"], label="Low net benefit"),
    mpatches.Patch(color=cost_benefit_color_map_2024["out_of_scope"], label="Out of scope"),
]
ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=2,
    frameon=False,
    fontsize=11,
)

cost_benefit_png_2024 = os.path.join(
    COST_BENEFIT_DIR_2024,
    "map_2024_scope_cost_benefit_net_score.png",
)
plt.savefig(cost_benefit_png_2024, dpi=300, bbox_inches="tight")
plt.close()
print("Saved:", cost_benefit_png_2024)

# ---- exports ----
cost_benefit_gpkg_2024 = os.path.join(
    COST_BENEFIT_DIR_2024,
    "suzhou_2024_scope_cost_benefit.gpkg",
)
cost_benefit_csv_2024 = os.path.join(
    COST_BENEFIT_DIR_2024,
    "suzhou_2024_scope_cost_benefit.csv",
)
cost_benefit_summary_2024 = os.path.join(
    COST_BENEFIT_DIR_2024,
    "cost_benefit_summary_2024.csv",
)

cb_2024.to_file(cost_benefit_gpkg_2024, driver="GPKG")
cb_2024.drop(columns="geometry").to_csv(cost_benefit_csv_2024, index=False, encoding="utf-8-sig")

summary_2024 = cb_2024.loc[scope_cb_mask_2024].groupby("cost_benefit_type_2017_2024").agg(
    cells=("cost_benefit_type_2017_2024", "size"),
    area_ha=("cell_area_ha", "sum"),
    benefit_score=("benefit_score_2017_2024", "sum"),
    cost_score=("cost_score_2017_2024", "sum"),
    net_benefit_score=("net_benefit_score_2017_2024", "sum"),
    mean_net_benefit_score=("net_benefit_score_2017_2024", "mean"),
).reset_index()

summary_2024.to_csv(cost_benefit_summary_2024, index=False, encoding="utf-8-sig")

print("Exported GPKG:", cost_benefit_gpkg_2024)
print("Exported CSV:", cost_benefit_csv_2024)
print("Exported summary:", cost_benefit_summary_2024)

print()
print("===== Cost-benefit summary 2017 -> 2024 =====")
print(summary_2024)

cost_benefit_gdf_2024 = cb_2024.copy()
