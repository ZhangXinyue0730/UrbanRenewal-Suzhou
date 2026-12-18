"""Local research workflow. Launch through run.py."""
import os
import torch

if "DATA_DIR" not in globals():
    raise SystemExit("Use run.py from the repository root.")


LANDUSE_DIR = DATA_DIR
GHSL_DIR    = DATA_DIR
ROAD_DIR    = DATA_DIR

# 用地：完整版本（三期，用于 85/95 作为输入，04 作为 label）
LANDUSE_FULL = {
    1985: os.path.join(LANDUSE_DIR, "newlanduse1985.gpkg"),
    1995: os.path.join(LANDUSE_DIR, "newlanduse1995.gpkg"),
    2004: os.path.join(LANDUSE_DIR, "newlanduse2004.gpkg"),
}

# 空间句法（只需要 85/95）
SYNTAX_GPKG = {
    1985: os.path.join(DATA_DIR, "spacesyntax1985.gpkg"),
    1995: os.path.join(DATA_DIR, "spacesyntax1995.gpkg"),
}

# GHSL 栅格（只需要 85/95/04）
SURFACE_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Surface_2005_UTM51N.tif"),  # 近似
}
VOLUME_TIFS = {
    1985: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1985_UTM51N.tif"),
    1995: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR, "Suzhou_Built_Volume_2005_UTM51N.tif"),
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
    print("2-to-1 required files all found.")

# %% [markdown]
# # 2、依赖安装与导入

# %%
# 原始代码单元格索引：5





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
# # 3、加载 FULL 用地（三期）+ 六类映射（其他→缺失）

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
for year in [1985, 1995, 2004]:
    gdf_full = load_landuse(LANDUSE_FULL[year], target_crs)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes)
    gdfs_full_unified[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"{year} FULL loaded: {len(gdf_full)} | 六类+缺失分布：")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# # 4、生成与 GHSL 对齐的 100m 网格 aligned_grid_gdf

# %%
# 原始代码单元格索引：9
# ============================================================
# 4) Build aligned 100m grid based on GHSL tif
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
# # 5、裁剪网格到 AOI + 采样 GHSL 指标（85/95/04）

# %%
# 原始代码单元格索引：11
# ============================================================
# 5) Clip grid to AOI + sample GHSL features (85/95/04)
# ============================================================
import rasterio
from shapely.ops import unary_union

# AOI 用 2004 FULL 用地并集（2-to-1版本目标年为2004）
aoi_2004_full = gdfs_full_unified[2004].copy()
if str(aoi_2004_full.crs) != str(aligned_grid_gdf.crs):
    aoi_2004_full = aoi_2004_full.to_crs(aligned_grid_gdf.crs)

AOI = unary_union(aoi_2004_full.geometry)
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
for year in [1985, 1995, 2004]:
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
# # 6、FULL 用地主导类（面积最大；非六类=缺失）（85/95/04）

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
for yr in [1985, 1995, 2004]:
    tbl = majority_landuse_area_max_allow_empty(grid_clipped, gdfs_full_unified[yr], yr)
    lu_tables.append(tbl)

lu_all = lu_tables[0]
for t in lu_tables[1:]:
    lu_all = lu_all.merge(t, on="cell_id", how="inner")

print("lu_all:", lu_all.shape)
print(lu_all[[f"LU_{y}" for y in [1985,1995,2004]]].head())
print("dom_ratio head:", lu_all[[f"dom_ratio_{y}" for y in [1985,1995,2004]]].head())

# %% [markdown]
# # 7、合并 GHSL + LU，构造全节点 df_all

# %%
# 原始代码单元格索引：15
# ============================================================
# 7) 合并 GHSL + LU，构造 df_all
# Suzhou joint-update version, aligned with final 3-to-1 logic:
# - Scope / valid = LU_1995 and LU_2004 are both in six lineage classes
# - Update = LU change OR FAR/BCR change >= 20%
# - Transform = LU changes
# - Renewal = LU unchanged but FAR/BCR changes
# - Out-of-scope cells are retained as graph nodes but excluded from core metrics
# ============================================================

import pandas as pd
import numpy as np

UPDATE_TAU = 0.20
SIX_CLASSES_CN = ["工业类", "公服设施类", "基础设施类", "公共空间类", "居住类", "商业类"]
LINEAGE_SET = set(SIX_CLASSES_CN)

df_all = features_ghsl.merge(lu_all, on="cell_id", how="inner").copy()
N = len(df_all)
print("df_all(all nodes):", df_all.shape)

# 目标年 2004 属于六大谱系即可作为分类监督样本
labeled_mask_np = df_all["LU_2004"].isin(LINEAGE_SET).values

# 研究范围：1995 与 2004 都属于六大谱系
valid_1995_2004 = (
    df_all["LU_1995"].isin(LINEAGE_SET)
    & df_all["LU_2004"].isin(LINEAGE_SET)
).values

lu_change_1995_2004 = (
    df_all["LU_1995"].values != df_all["LU_2004"].values
)

far_base = df_all["FAR_1995"].abs().values.astype(np.float32)
far_next = df_all["FAR_2004"].abs().values.astype(np.float32)
bcr_base = df_all["BCR_1995"].abs().values.astype(np.float32)
bcr_next = df_all["BCR_2004"].abs().values.astype(np.float32)

far_ratio_1995_2004 = np.abs(far_next - far_base) / (far_base + 1e-6)
bcr_ratio_1995_2004 = np.abs(bcr_next - bcr_base) / (bcr_base + 1e-6)

density_change_1995_2004 = (
    (far_ratio_1995_2004 >= UPDATE_TAU)
    | (bcr_ratio_1995_2004 >= UPDATE_TAU)
)

updated_flag = (
    valid_1995_2004
    & (lu_change_1995_2004 | density_change_1995_2004)
).astype(int)

update_type_1995_2004 = np.where(
    valid_1995_2004 & lu_change_1995_2004,
    "transform",
    np.where(
        valid_1995_2004 & density_change_1995_2004,
        "renewal",
        "none"
    )
)

df_all["valid_1995_2004"] = valid_1995_2004.astype(int)
df_all["scope_1995_2004"] = valid_1995_2004.astype(int)
df_all["updated_1995_2004"] = updated_flag.astype(int)
df_all["update_type_1995_2004"] = update_type_1995_2004
df_all["far_ratio_1995_2004"] = far_ratio_1995_2004.astype(np.float32)
df_all["bcr_ratio_1995_2004"] = bcr_ratio_1995_2004.astype(np.float32)

# 兼容旧代码：后续 GNN split 仍然读取 trainable_1995_2004
df_all["trainable_1995_2004"] = valid_1995_2004.astype(int)

print(f"N(all)={N} | labeled(2004六类)={int(labeled_mask_np.sum())}")
print(f"Scope cells 1995->2004 = {int(valid_1995_2004.sum())} / {N}")
print("updated counts:", pd.Series(updated_flag).value_counts().sort_index().to_dict())
print("update type counts:")
print(df_all["update_type_1995_2004"].value_counts())

# %% [markdown]
# # 8、构造 X（全节点）与 y（缺失=-1）

# %%
# 原始代码单元格索引：17
# ============================================================
# 8) Build X(all nodes) and y (missing=-1)
# ============================================================
def onehot(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts = []

# 历史 LU one-hot（含缺失）: 1985/1995
for yr in [1985, 1995]:
    X_parts.append(onehot(df_all[f"LU_{yr}"], f"LU{yr}"))

# 历史数值：BCR/FAR/Hmean in 1985/1995
num_cols = []
for yr in [1985, 1995]:
    num_cols += [f"BCR_{yr}", f"FAR_{yr}", f"Hmean_{yr}"]
X_parts.append(df_all[num_cols].astype(np.float32))

X = pd.concat(X_parts, axis=1).fillna(0.0).astype(np.float32)

# y: 2004 六类（缺失=-1）
cats_2004 = df_all["LU_2004"].astype("category")
valid_classes = [c for c in cats_2004.cat.categories if c != "缺失"]
cls_to_id = {k:i for i,k in enumerate(valid_classes)}
id_to_cls = {v:k for k,v in cls_to_id.items()}

y_land = df_all["LU_2004"].map(lambda x: cls_to_id.get(x, -1)).astype(int).values

y_density = df_all["BCR_2004"].astype(np.float32).values
y_height  = df_all["Hmean_2004"].astype(np.float32).values

assert X.shape[0] == len(df_all) == len(y_land) == len(y_density) == len(y_height)

print("X:", X.shape, "| classes:", len(cls_to_id), "| labeled y:", int((y_land>=0).sum()))

# %% [markdown]
# # 9、邻域用地构成（全节点；缺失不计）— 1985 / 1995

# %%
# 原始代码单元格索引：19
# ============================================================
# 9) Neighborhood LU composition (all nodes; Missing excluded)
# Output: X adds nbrYYYY_cnt_*, nbrYYYY_prp_*
# ============================================================

import numpy as np
import pandas as pd

REF_YEARS = [1985, 1995]

# --- derive rc index from centroid + res (same as 3->1) ---
minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)

cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_df = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})

# 只用 df_all 里存在的 cell_id（全节点应该一致，但保守写法）
id_set = set(df_all["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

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
# ## 9.1 空间句法映射（预计算 gpkg → 全节点格网）— 1985 / 1995

# %%
# 原始代码单元格索引：21
# ============================================================
# 9.1) Space syntax mapping (gpkg -> grid, all nodes)
# Output: X adds syntax cols *_1985, *_1995
# ============================================================

import os
import geopandas as gpd
import numpy as np
import pandas as pd

REF_YEARS = [1985, 1995]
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
# ## 9.2 dist_trans/dist_public + dist_center（全节点）— 1985 / 1995

# %%
# 原始代码单元格索引：23
# ============================================================
# 9.2) Distance features (all nodes): dist_trans/dist_public + dist_center
# Output: X adds distance cols for 1985/1995 + dist_center
# ============================================================

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEARS = [1985, 1995]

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

# 市中心固定点（同三推一）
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
# # 10) X whitelist cleaning (all nodes) -- 2-to-1 version

# %% [markdown]
# ## 10.1 X 白名单清理（全节点）— 2-to-1 版

# %%
# 原始代码单元格索引：26
# ============================================================
# 10) X whitelist cleaning (all nodes) -- 2-to-1 version
# ============================================================

import pandas as pd
import numpy as np

# 三推一的句法字段白名单（这里保留 1985/1995 两期）
KEEP_X_COLS = [
    # syntax 1985
    'Int_1985','Int1000_1985','Int2000_1985','Int500_1985','NACH_1985','NACH500_1985','NACH1000_1985','NACH2000_1985',
    'NAIN_1985','NAIN500_1985','NAIN1000_1985','NAIN2000_1985',
    # syntax 1995
    'Int_1995','Int1000_1995','Int2000_1995','Int500_1995','NACH_1995','NACH500_1995','NACH1000_1995','NACH2000_1995',
    'NAIN_1995','NAIN500_1995','NAIN1000_1995','NAIN2000_1995',

    # distances
    'dist_trans_1985','dist_public_1985','dist_trans_1995','dist_public_1995','dist_center',

    # LU one-hot（含缺失）
    'LU1985_公共空间类','LU1985_公服设施类','LU1985_商业类','LU1985_基础设施类','LU1985_居住类','LU1985_工业类','LU1985_缺失',
    'LU1995_公共空间类','LU1995_公服设施类','LU1995_商业类','LU1995_基础设施类','LU1995_居住类','LU1995_工业类','LU1995_缺失',

    # FAR
    'FAR_1985','FAR_1995',

    # nbr cnt only (1985/1995)
    'nbr1985_cnt_公共空间类','nbr1985_cnt_公服设施类','nbr1985_cnt_商业类','nbr1985_cnt_基础设施类','nbr1985_cnt_居住类','nbr1985_cnt_工业类',
    'nbr1995_cnt_公共空间类','nbr1995_cnt_公服设施类','nbr1995_cnt_商业类','nbr1995_cnt_基础设施类','nbr1995_cnt_居住类','nbr1995_cnt_工业类',
]

X = X.copy()
X.columns = X.columns.map(str)
X = X.loc[:, ~pd.Index(X.columns).duplicated(keep="last")].copy()

present = [c for c in KEEP_X_COLS if c in X.columns]
missing = [c for c in KEEP_X_COLS if c not in X.columns]

print(f"[X-Clean] before={X.shape[1]} | keep={len(present)} | missing={len(missing)}")
if missing:
    print("缺失白名单列（多半是 spacesyntax 字段名不一致）：")
    for c in missing[:80]:
        print(" -", c)

X = X.loc[:, present].fillna(0.0).astype(np.float32)

assert X.shape[0] == len(df_all)
print("[X-Clean] final X:", X.shape)

# %% [markdown]
# ## 10.2 GNN 多任务（全节点图；监督仅在 labeled 节点）— 预测 2004

# %%
# 原始代码单元格索引：28
# ============================================================
# 10.2) GNN multi-task (all nodes graph; joint-update split)
# Supervise on trainable 1995->2004 pool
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

# ---------- Build adjacency graph ----------
minx, miny, maxx, maxy = grid_clipped.total_bounds
cell_size = float(res)

cent = grid_clipped.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped["cell_id"].values, "r": rows, "c": cols})
id_set = set(df_all["cell_id"].tolist())
rc = rc[rc["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc["cell_id"], rc["r"], rc["c"])}
cid_order = df_all["cell_id"].values
id2idx = {cid: i for i, cid in enumerate(cid_order)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

edges, weights = [], []
for r, c, cid in zip(rc["r"], rc["c"], rc["cell_id"]):
    for dr, dc in DIRS:
        nbr = pos_map.get((r + dr, c + dc))
        if nbr is None:
            continue
        edges.append([cid, nbr])
        dist = math.sqrt(dr * dr + dc * dc)
        weights.append((1.0 / dist) if USE_EDGE_WEIGHTS else 1.0)

edges = np.array(edges, dtype=np.int64).T
edge_weight = np.array(weights, dtype=np.float32)

edge_index = np.vectorize(lambda x: id2idx.get(x, -1))(edges)
mask_valid = (edge_index[0] >= 0) & (edge_index[1] >= 0)
edge_index = torch.tensor(edge_index[:, mask_valid], dtype=torch.long)
edge_weight = torch.tensor(edge_weight[mask_valid], dtype=torch.float32)

N = len(df_all)
assert X.shape[0] == N

# ---------- Assemble data ----------
x = torch.tensor(X.values, dtype=torch.float32)
y_cls = torch.tensor(y_land, dtype=torch.long)
y_bcr = torch.tensor(y_density, dtype=torch.float32).unsqueeze(1)
y_h = torch.tensor(y_height, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag, dtype=torch.long)

update_type_codes = {"none": 0, "renewal": 1, "transform": 2}
update_type_np = df_all["update_type_1995_2004"].map(update_type_codes).fillna(0).astype(int).values
update_type_tensor = torch.tensor(update_type_np, dtype=torch.long)

data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
data.y_cls = y_cls
data.y_bcr = y_bcr
data.y_h = y_h
data.updated = updated_tensor
data.update_type = update_type_tensor

# ---------- Train/test split on trainable pool, stratified by update_type ----------
rng = np.random.default_rng(42)

pool = (df_all["trainable_1995_2004"].values == 1)
idx_all = np.where(pool)[0]
type_sub = df_all.loc[idx_all, "update_type_1995_2004"].astype(str).values

idx_tr, idx_te = [], []
for g in ["none", "renewal", "transform"]:
    grp = idx_all[type_sub == g]
    if len(grp) == 0:
        continue
    grp_perm = rng.permutation(grp)
    n_te = max(1, int(0.2 * len(grp))) if len(grp) >= 5 else int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask = torch.zeros(N, dtype=torch.bool)
test_mask = torch.zeros(N, dtype=torch.bool)
train_mask[idx_tr] = True
test_mask[idx_te] = True

data.train_mask = train_mask
data.test_mask = test_mask

print(f"[Split-Trainable] N(all)={N} | pool={len(idx_all)} | Train={train_mask.sum().item()} | Test={test_mask.sum().item()}")
print(df_all.loc[idx_te, "update_type_1995_2004"].value_counts())

# ---------- Scaling ----------
X = X.copy()
X.columns = X.columns.map(str)
X = X.loc[:, ~pd.Index(X.columns).duplicated(keep="last")].copy()

binary_cols = [c for c in X.columns if c.startswith(("LU1985_", "LU1995_"))]
cont_cols = [c for c in X.columns if c not in set(binary_cols)]

scaler = StandardScaler()
scaler.fit(X.loc[idx_tr, cont_cols])

X_scaled = X.copy()
X_scaled.loc[:, cont_cols] = scaler.transform(X.loc[:, cont_cols])
X = X_scaled.astype(np.float32)

data.x = torch.tensor(X.values, dtype=torch.float32)

print(f"[Scaling] binary={len(binary_cols)} | continuous={len(cont_cols)}")

# ---------- Class weights ----------
y_train_np = y_land[idx_tr]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id))
cls_weights = torch.tensor(
    (1.0 / (np.sqrt(cls_counts) + 1e-6)) / np.mean(1.0 / (np.sqrt(cls_counts) + 1e-6)),
    dtype=torch.float32
).to(device)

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
        self.hh = torch.nn.Linear(hid, 1)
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

data = data.to(device)

opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss = torch.nn.MSELoss()

def eval_groups():
    model.eval()
    with torch.no_grad():
        logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    test_ids = torch.where(data.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data.y_cls[test_ids]

    acc_all = (pred == true).float().mean().item()

    upd_mask = data.updated[test_ids] == 1
    nup_mask = data.updated[test_ids] == 0
    transform_mask = data.update_type[test_ids] == 2
    renewal_mask = data.update_type[test_ids] == 1

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data.y_cls[idx]
        return (p == t).float().mean().item()

    mse_b = mse_loss(bcr[test_ids], data.y_bcr[test_ids]).item()
    mse_h = mse_loss(hh[test_ids], data.y_h[test_ids]).item()

    return {
        "acc_all": acc_all,
        "mse_b": mse_b,
        "mse_h": mse_h,
        "acc_updated": acc(upd_mask),
        "acc_none": acc(nup_mask),
        "acc_transform": acc(transform_mask),
        "acc_renewal": acc(renewal_mask),
    }

best = {"score": -1, "state": None}

for epoch in range(1, 151):
    model.train()
    opt.zero_grad()

    logits, bcr, hh, _ = model(data.x, data.edge_index, data.edge_weight)

    fl = focal_loss(logits[data.train_mask], data.y_cls[data.train_mask], class_weight=cls_weights)
    loss_b = mse_loss(bcr[data.train_mask], data.y_bcr[data.train_mask])
    loss_h = mse_loss(hh[data.train_mask], data.y_h[data.train_mask])

    loss = ALPHA * fl + BETA_BCR * loss_b + BETA_H * loss_h
    loss.backward()
    opt.step()

    if epoch % 10 == 0:
        ev = eval_groups()
        hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)
        print(
            f"Ep{epoch:03d} loss={loss:.4f} acc={ev['acc_all']:.3f} "
            f"upd={ev['acc_updated']:.3f} none={ev['acc_none']:.3f} "
            f"transform={ev['acc_transform']:.3f} renewal={ev['acc_renewal']:.3f} HM={hm:.3f}"
        )
        if hm > best["score"]:
            best["score"] = hm
            best["state"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best["state"])
ev = eval_groups()
hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)

print("\n===== Best HM | Joint Update 1995 -> 2004 =====")
print(
    f"Acc={ev['acc_all']:.3f} | Updated={ev['acc_updated']:.3f} | None={ev['acc_none']:.3f} | "
    f"Transform={ev['acc_transform']:.3f} | Renewal={ev['acc_renewal']:.3f} | HM={hm:.3f}"
)

# %% [markdown]
# ## 10.3 更新潜力 XGBoost（0/1）— 训练 updated_1995_2004

# %%
# 原始代码单元格索引：30
# ============================================================
# 10.3) 更新潜力 XGBoost（1995 -> 2004）
# Scope-limited version:
# - Research scope = LU_1995 and LU_2004 are both in six lineage classes
# - Label = Updated = Transform OR Renewal, only within valid_1995_2004
# - Out-of-scope cells are not used for training / evaluation
# ============================================================

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import pandas as pd
import os

UPDATE_THRESHOLD_2004 = 0.50

X_np = X.values.astype(np.float32)
y_upd_all = df_all["updated_1995_2004"].values.astype(int)

scope_mask_1995_2004 = df_all["valid_1995_2004"].values.astype(bool)

idx_tr2 = np.array([i for i in idx_tr if scope_mask_1995_2004[i]], dtype=int)
idx_te2 = np.array([i for i in idx_te if scope_mask_1995_2004[i]], dtype=int)

X_train = X_np[idx_tr2]
X_test = X_np[idx_te2]
y_train = y_upd_all[idx_tr2]
y_test = y_upd_all[idx_te2]

print("[10.3] Scope cells:", int(scope_mask_1995_2004.sum()), "/", len(df_all))
print("[10.3] X_train:", X_train.shape, "| X_test:", X_test.shape)
print("[10.3] y_train pos-ratio:", float(y_train.mean()) if len(y_train) else None)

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
    X_train,
    y_train,
    sample_weight=sample_weight,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)

y_prob_test = xgb_potential.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= UPDATE_THRESHOLD_2004).astype(int)

acc = accuracy_score(y_test, y_pred_test)
auc = roc_auc_score(y_test, y_prob_test) if len(np.unique(y_test)) > 1 else float("nan")

print("\n[10.3][更新潜力模型 | Scope: 六大 -> 六大 | LU+FAR/BCR] 测试集：")
print(f"Threshold={UPDATE_THRESHOLD_2004:.2f}")
print(f"Accuracy={acc:.3f} | AUC={auc:.3f}")
print(classification_report(y_test, y_pred_test, digits=3, zero_division=0))

update_prob_2004_full = xgb_potential.predict_proba(X_np)[:, 1].astype(np.float32)

pred_updated_gate_1995_2004 = np.zeros(len(df_all), dtype=int)
pred_updated_gate_1995_2004[scope_mask_1995_2004] = (
    update_prob_2004_full[scope_mask_1995_2004] >= UPDATE_THRESHOLD_2004
).astype(int)

df_all["scope_1995_2004"] = scope_mask_1995_2004.astype(int)
df_all["pred_update_prob_1995_2004"] = update_prob_2004_full
df_all["pred_updated_gate_1995_2004"] = pred_updated_gate_1995_2004

print("\n[10.3] Full-node predicted updated counts, scope-limited:")
print(pd.Series(pred_updated_gate_1995_2004).value_counts().sort_index())

print("\n[10.3] Scope counts:")
print(pd.Series(np.where(scope_mask_1995_2004, "scope", "out_of_scope")).value_counts())

CACHE_DIR = os.path.join(DATA_DIR, "Cache_2004")
os.makedirs(CACHE_DIR, exist_ok=True)
potential_model_path = os.path.join(CACHE_DIR, "xgb_potential_2004_scope_LU_BCR_FAR20.json")
xgb_potential.save_model(potential_model_path)
print("Saved:", potential_model_path)

# %% [markdown]
# # 12.1) GNN embedding h + XGBoost multiclass head (train/test mask)

# %% [markdown]
# ## 11.1 GNN embedding h + XGBoost 多分类头（只在 train/test mask）

# %%
# 原始代码单元格索引：33
# ============================================================
# 12.1) GNN embedding h + XGBoost multiclass head (train/test mask)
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

y_cls_np = data.y_cls.cpu().numpy()  # 缺失=-1，但 train/test mask 不会包含 -1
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

print("XGB 头（用 GNN 表征）测试表现：")
print(f"Overall={acc_all:.3f} | Updated={acc_upd:.3f} | Non-updated={acc_nup:.3f} | HM={hm:.3f}")

# %% [markdown]
# ## 11.2 拼接可解释特征 Z=[h || X]，重训 XGB（便于 SHAP）

# %%
# 原始代码单元格索引：35
# ============================================================
# 11.2) Build interpretable Z = [h || X]
# Output:
#   Z_full, Z, feat_names
#   train/test masks and transform indices for later heads
# ============================================================

import numpy as np
import pandas as pd
import torch

model.eval()
with torch.no_grad():
    logits, bcr, hh, h = model(data.x, data.edge_index, data.edge_weight)

emb = h.detach().cpu().numpy().astype(np.float32)

X_dedup = X.copy()
X_dedup.columns = X_dedup.columns.map(str)
X_dedup = X_dedup.loc[:, ~pd.Index(X_dedup.columns).duplicated(keep="last")].copy()

Z_X = X_dedup.values.astype(np.float32)
Z_full = np.hstack([emb, Z_X]).astype(np.float32)
Z_full = np.nan_to_num(Z_full, nan=0.0, posinf=0.0, neginf=0.0)

# 兼容旧变量名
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
test_mask_np = data.test_mask.cpu().numpy()
y_all = data.y_cls.cpu().numpy()

transform_np = df_all["update_type_1995_2004"].values == "transform"

idx_transform_tr = np.where(train_mask_np & transform_np)[0]
idx_transform_te = np.where(test_mask_np & transform_np)[0]

print("[11.2] Z_full:", Z_full.shape)
print("[11.2] train transform:", len(idx_transform_tr), "| test transform:", len(idx_transform_te))

# %% [markdown]
# ## 11.3 sklearn 接口重训 XGBClassifier（Z=[h||X]）

# %%
# 原始代码单元格索引：37
# ============================================================
# 11.3) Transform-only XGB head using Z=[h||X]
# - Only train/test on true transform cells
# - Task: among transform cells, predict target LU_2004 class
# ============================================================

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report

num_classes = len(cls_to_id)
id_to_cls = {v: k for k, v in cls_to_id.items()}

if len(idx_transform_tr) == 0:
    raise RuntimeError("[11.3] No transform samples in train set. Cannot train transform-only classifier.")

Z_transform_tr = Z_full[idx_transform_tr].astype(np.float32, copy=False)
y_transform_tr = y_all[idx_transform_tr].astype(int, copy=False)

Z_transform_te = Z_full[idx_transform_te].astype(np.float32, copy=False)
y_transform_te = y_all[idx_transform_te].astype(int, copy=False)

cls_counts = np.bincount(y_transform_tr, minlength=num_classes).astype(np.float32)
cls_counts = np.where(cls_counts == 0, 1.0, cls_counts)

cls_w = 1.0 / np.sqrt(cls_counts)
cls_w = cls_w / cls_w.mean()
w_transform_tr = cls_w[y_transform_tr].astype(np.float32)

dtr_transform = xgb.DMatrix(
    Z_transform_tr,
    label=y_transform_tr,
    weight=w_transform_tr,
    feature_names=feat_names
)

dte_transform = xgb.DMatrix(
    Z_transform_te,
    label=y_transform_te,
    feature_names=feat_names
) if len(y_transform_te) else None

params_transform = {
    "objective": "multi:softprob",
    "num_class": num_classes,
    "max_depth": 5,
    "eta": 0.08,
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
    num_boost_round=300,
    evals=evals_transform,
    verbose_eval=False
)

class TransformBoosterWrapper:
    def __init__(self, booster, feature_names=None):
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

clf2_skl = TransformBoosterWrapper(clf2_booster, feature_names=feat_names)
clf2_skl_upd = clf2_skl
clf_transform_2004 = clf2_skl

if len(idx_transform_te) > 0:
    pred_transform_te = clf2_skl.predict(Z_transform_te)
    acc_transform = float((pred_transform_te == y_transform_te).mean())

    print("[11.3 Transform-only] XGB(h+X)")
    print(f"Transform-only Accuracy={acc_transform:.4f}")

    print(classification_report(
        y_transform_te,
        pred_transform_te,
        labels=list(range(num_classes)),
        target_names=[id_to_cls[i] for i in range(num_classes)],
        digits=3,
        zero_division=0
    ))
else:
    print("[11.3] No transform samples in test set. Skip transform accuracy.")

# %% [markdown]
# ## 11.4 FAR regression head trained on 2004 (for export + later inference)

# %%
# 原始代码单元格索引：39
# ============================================================
# 11.4) FAR + BCR regression heads trained on 2004
# Output:
#   far_reg_2004, bcr_reg_2004
#   far_pred_2004_full, bcr_pred_2004_full
# ============================================================

from xgboost import XGBRegressor
import numpy as np

assert "df_all" in globals()
assert "Z_full" in globals()
assert "FAR_2004" in df_all.columns
assert "BCR_2004" in df_all.columns

train_mask_np = data.train_mask.cpu().numpy()
test_mask_np = data.test_mask.cpu().numpy()

Z_tr_full = Z_full[train_mask_np]
Z_te_full = Z_full[test_mask_np]

upd_np = data.updated.cpu().numpy()

w_tr_reg = np.ones(int(train_mask_np.sum()), dtype=np.float32)
w_tr_reg[upd_np[train_mask_np] == 1] = 2.0

# FAR
y_far_all = df_all["FAR_2004"].values.astype(np.float32)

far_reg_2004 = XGBRegressor(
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

far_reg_2004.fit(
    Z_tr_full,
    y_far_all[train_mask_np],
    sample_weight=w_tr_reg
)

far_pred_2004_full = far_reg_2004.predict(Z_full).astype(np.float32)
far_pred_2004_full = np.clip(far_pred_2004_full, 0.0, None)

pred_far_te = far_reg_2004.predict(Z_te_full).astype(np.float32)
mse_far = float(np.mean((pred_far_te - y_far_all[test_mask_np]) ** 2))
mae_far = float(np.mean(np.abs(pred_far_te - y_far_all[test_mask_np])))

# BCR
y_bcr_all = df_all["BCR_2004"].values.astype(np.float32)

bcr_reg_2004 = XGBRegressor(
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

bcr_reg_2004.fit(
    Z_tr_full,
    y_bcr_all[train_mask_np],
    sample_weight=w_tr_reg
)

bcr_pred_2004_full = bcr_reg_2004.predict(Z_full).astype(np.float32)
bcr_pred_2004_full = np.clip(bcr_pred_2004_full, 0.0, 1.0)

pred_bcr_te = bcr_reg_2004.predict(Z_te_full).astype(np.float32)
mse_bcr = float(np.mean((pred_bcr_te - y_bcr_all[test_mask_np]) ** 2))
mae_bcr = float(np.mean(np.abs(pred_bcr_te - y_bcr_all[test_mask_np])))

print(f"[FAR-2004 head] Test MSE={mse_far:.4f} | MAE={mae_far:.4f}")
print(f"[BCR-2004 head] Test MSE={mse_bcr:.4f} | MAE={mae_bcr:.4f}")
print("[FAR range]:", float(far_pred_2004_full.min()), float(far_pred_2004_full.max()))
print("[BCR range]:", float(bcr_pred_2004_full.min()), float(bcr_pred_2004_full.max()))

# 兼容旧变量名
Z_full_2004 = Z_full

# %% [markdown]
# ## 11.35 仅更新格 Updated-only classifier + gating 推理）

# %%
# 原始代码单元格索引：41
# ============================================================
# 11.35) Full evaluation under revised two-line logic, scope-limited
# 1995 -> 2004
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
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score
)

UPDATE_THRESHOLD_2004 = globals().get("UPDATE_THRESHOLD_2004", 0.50)
UPDATE_TAU_2004 = globals().get("UPDATE_TAU", 0.20)

need_vars = [
    "xgb_potential",
    "X_np",
    "Z_full",
    "clf2_skl",
    "far_pred_2004_full",
    "bcr_pred_2004_full",
    "df_all",
    "data",
    "cls_to_id"
]

missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[11.35] Missing required variables: {missing}")

id_to_cls = {v: k for k, v in cls_to_id.items()}

scope_mask_1995_2004 = df_all["valid_1995_2004"].values.astype(bool)
df_all["scope_1995_2004"] = scope_mask_1995_2004.astype(int)

# ---------- True labels ----------
y_true_all = data.y_cls.cpu().numpy().astype(int)

true_update_type_all = np.array(["out_of_scope"] * len(df_all), dtype=object)
true_update_type_all[scope_mask_1995_2004] = (
    df_all.loc[scope_mask_1995_2004, "update_type_1995_2004"]
    .astype(str)
    .values
)

true_updated_any_all = np.isin(
    true_update_type_all,
    ["transform", "renewal"]
).astype(int)

# ---------- Base LU ----------
base_lu_1995 = df_all["LU_1995"].astype(str).values
base_id_1995 = (
    df_all["LU_1995"]
    .map(lambda x: cls_to_id.get(x, -1))
    .astype(int)
    .values
)

# ---------- 1) Predict Updated ----------
update_prob_2004_full = xgb_potential.predict_proba(X_np)[:, 1].astype(np.float32)

pred_updated_gate_1995_2004 = np.zeros(len(df_all), dtype=int)
pred_updated_gate_1995_2004[scope_mask_1995_2004] = (
    update_prob_2004_full[scope_mask_1995_2004] >= UPDATE_THRESHOLD_2004
).astype(int)

# ---------- 2) Predict LU for predicted-updated cells ----------
pred_lu_id_2004 = base_id_1995.copy()

mask_gate_updated = pred_updated_gate_1995_2004.astype(bool)
mask_predict_lu = scope_mask_1995_2004 & mask_gate_updated

if mask_predict_lu.sum() > 0:
    pred_lu_id_2004[mask_predict_lu] = (
        clf2_skl.predict(Z_full[mask_predict_lu]).astype(int)
    )

pred_lu_cls_2004 = np.array([
    id_to_cls.get(int(i), "缺失") if int(i) >= 0 else "缺失"
    for i in pred_lu_id_2004
], dtype=object)

# ---------- 3) Predict FAR/BCR change ----------
far_base_1995 = df_all["FAR_1995"].values.astype(np.float32)
bcr_base_1995 = df_all["BCR_1995"].values.astype(np.float32)

pred_far_2004 = np.clip(far_pred_2004_full.astype(np.float32), 0.0, None)
pred_bcr_2004 = np.clip(bcr_pred_2004_full.astype(np.float32), 0.0, 1.0)

pred_far_ratio_1995_2004 = (
    np.abs(pred_far_2004 - far_base_1995)
    / (np.abs(far_base_1995) + 1e-6)
)

pred_bcr_ratio_1995_2004 = (
    np.abs(pred_bcr_2004 - bcr_base_1995)
    / (np.abs(bcr_base_1995) + 1e-6)
)

pred_intensity_changed_1995_2004 = (
    (pred_far_ratio_1995_2004 >= UPDATE_TAU_2004)
    | (pred_bcr_ratio_1995_2004 >= UPDATE_TAU_2004)
)

# ---------- 4) Derive predicted update type ----------
valid_lu_pred = (base_id_1995 >= 0) & (pred_lu_id_2004 >= 0)
pred_lu_changed_1995_2004 = valid_lu_pred & (pred_lu_id_2004 != base_id_1995)

pred_update_type_1995_2004 = np.array(["out_of_scope"] * len(df_all), dtype=object)
pred_update_type_1995_2004[scope_mask_1995_2004] = "none"

pred_update_type_1995_2004[
    scope_mask_1995_2004
    & mask_gate_updated
    & pred_lu_changed_1995_2004
] = "transform"

pred_update_type_1995_2004[
    scope_mask_1995_2004
    & mask_gate_updated
    & (~pred_lu_changed_1995_2004)
    & pred_intensity_changed_1995_2004
] = "renewal"

pred_updated_final_1995_2004 = np.isin(
    pred_update_type_1995_2004,
    ["transform", "renewal"]
).astype(int)

gate_positive_but_final_none = int((
    scope_mask_1995_2004
    & (pred_updated_gate_1995_2004 == 1)
    & (pred_updated_final_1995_2004 == 0)
).sum())

# ---------- 5) Build output table ----------
pred_df_2004 = pd.DataFrame({
    "cell_id": df_all["cell_id"].values,

    "scope_1995_2004": scope_mask_1995_2004.astype(int),

    "pred_update_prob_1995_2004": update_prob_2004_full,
    "pred_updated_gate_1995_2004": pred_updated_gate_1995_2004,
    "pred_updated_final_1995_2004": pred_updated_final_1995_2004,
    "pred_update_type_1995_2004": pred_update_type_1995_2004,

    "true_updated_1995_2004": true_updated_any_all,
    "true_update_type_1995_2004": true_update_type_all,

    "base_LU_1995": base_lu_1995,
    "pred_LU_2004": pred_lu_cls_2004,
    "pred_LU_2004_id": pred_lu_id_2004.astype(int),

    "pred_FAR_2004": pred_far_2004.astype(np.float32),
    "pred_BCR_2004": pred_bcr_2004.astype(np.float32),
    "pred_far_ratio_1995_2004": pred_far_ratio_1995_2004.astype(np.float32),
    "pred_bcr_ratio_1995_2004": pred_bcr_ratio_1995_2004.astype(np.float32),
    "pred_intensity_changed_1995_2004": pred_intensity_changed_1995_2004.astype(int),

    "true_far_ratio_1995_2004": df_all["far_ratio_1995_2004"].values.astype(np.float32),
    "true_bcr_ratio_1995_2004": df_all["bcr_ratio_1995_2004"].values.astype(np.float32),
})

# 兼容旧变量名
pred_df_all = pred_df_2004.copy()

df_all["pred_update_prob_1995_2004"] = update_prob_2004_full
df_all["pred_updated_gate_1995_2004"] = pred_updated_gate_1995_2004
df_all["pred_updated_final_1995_2004"] = pred_updated_final_1995_2004
df_all["pred_update_type_1995_2004"] = pred_update_type_1995_2004
df_all["pred_LU_2004"] = pred_lu_cls_2004
df_all["pred_LU_2004_id"] = pred_lu_id_2004.astype(int)
df_all["pred_far_ratio_1995_2004"] = pred_far_ratio_1995_2004.astype(np.float32)
df_all["pred_bcr_ratio_1995_2004"] = pred_bcr_ratio_1995_2004.astype(np.float32)

# ---------- 6) Test-set evaluation, scope only ----------
test_mask_np = data.test_mask.cpu().numpy()
idx_te_eval = np.where(test_mask_np & scope_mask_1995_2004)[0]

y_true_te = y_true_all[idx_te_eval]
y_pred_te = pred_lu_id_2004[idx_te_eval]

valid_eval = (y_true_te >= 0) & (y_pred_te >= 0)
idx_te_valid = idx_te_eval[valid_eval]
y_true_te = y_true_te[valid_eval]
y_pred_te = y_pred_te[valid_eval]

true_type_te = true_update_type_all[idx_te_valid]
pred_type_te = pred_update_type_1995_2004[idx_te_valid]

true_updated_te = np.isin(true_type_te, ["transform", "renewal"]).astype(int)
pred_updated_gate_te = pred_updated_gate_1995_2004[idx_te_valid].astype(int)
pred_updated_final_te = np.isin(pred_type_te, ["transform", "renewal"]).astype(int)

acc_lu_all = float((y_true_te == y_pred_te).mean()) if len(y_true_te) else np.nan

mask_true_transform = true_type_te == "transform"
mask_true_renewal = true_type_te == "renewal"
mask_true_none = true_type_te == "none"

acc_lu_transform = (
    float((y_true_te[mask_true_transform] == y_pred_te[mask_true_transform]).mean())
    if mask_true_transform.sum() > 0 else np.nan
)

acc_lu_renewal = (
    float((y_true_te[mask_true_renewal] == y_pred_te[mask_true_renewal]).mean())
    if mask_true_renewal.sum() > 0 else np.nan
)

acc_lu_none = (
    float((y_true_te[mask_true_none] == y_pred_te[mask_true_none]).mean())
    if mask_true_none.sum() > 0 else np.nan
)

acc_updated_gate = (
    accuracy_score(true_updated_te, pred_updated_gate_te)
    if len(true_updated_te) else np.nan
)

acc_updated_final = (
    accuracy_score(true_updated_te, pred_updated_final_te)
    if len(true_updated_te) else np.nan
)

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

print("===== Suzhou 1995 -> 2004 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_mask_1995_2004.sum())} / {len(df_all)}")
print(f"Update threshold        = {UPDATE_THRESHOLD_2004:.2f}")
print(f"FAR/BCR change threshold= {UPDATE_TAU_2004:.2f}")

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
print(pd.Series(pred_update_type_1995_2004).value_counts())

print("\npred_df_2004:", pred_df_2004.shape)

# %% [markdown]
# ## 保存动作（GNN state）

# %%
# 原始代码单元格索引：43
import os, torch

CACHE_DIR = os.path.join(DATA_DIR, "Cache_2004")
os.makedirs(CACHE_DIR, exist_ok=True)
MODEL_FILE = os.path.join(CACHE_DIR, "gnn_2004_state.pt")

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
# # 12、Visualization（2 maps + FAR map）— 预测 2004

# %%
# 原始代码单元格索引：45
# ============================================================
# 12) Scope-limited revised two-line visualization for Suzhou 1995 -> 2004
# Aligned with final 3-to-1 visualization logic.
#
# Research scope:
# - Only LU_1995 and LU_2004 both in six lineage classes are evaluated / visualized as update types.
# - Out-of-scope cells are shown separately and are not counted as Transform/Renewal/None.
#
# Outputs:
# - Predicted Transform-only LU map
# - Full extent predicted LU map
# - Predicted-updated FAR map
# - Predicted-updated BCR map
# - Predicted update type map
# - Update type correct / wrong map
# - True-transform target LU correct / wrong map
# - FAR/BCR intensity-change correct / wrong map
# - FAR/BCR intensity-change error type map
# - GPKG / CSV / report exports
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

EXPORT_DIR = os.path.join(DATA_DIR, "Exports_2004", "revised_two_line_2004_scope")
os.makedirs(EXPORT_DIR, exist_ok=True)

need_vars = [
    "grid_clipped", "df_all", "LANDUSE_FULL", "cls_to_id",
    "far_pred_2004_full", "bcr_pred_2004_full"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}")

if "pred_df_2004" in globals():
    pred_src_2004 = pred_df_2004.copy()
elif "pred_df_all" in globals() and "pred_update_type_1995_2004" in pred_df_all.columns:
    pred_src_2004 = pred_df_all.copy()
elif "pred_df" in globals() and "pred_update_type_1995_2004" in pred_df.columns:
    pred_src_2004 = pred_df.copy()
else:
    raise RuntimeError("Missing pred_df_2004 / pred_df_all. Please run the revised scope-limited inference cell first.")

assert "pred_update_type_1995_2004" in pred_src_2004.columns
assert "true_update_type_1995_2004" in pred_src_2004.columns
assert "scope_1995_2004" in pred_src_2004.columns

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

# ---------- 1) Build 1995 raw visual baseline ----------
cand_cols = ["六大类", "用地性", "分类", "landuse", "LU", "Type", "NEW_LU"]

lu1995_raw = gpd.read_file(LANDUSE_FULL[1995])
if lu1995_raw.crs is None:
    lu1995_raw = lu1995_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu1995_raw.crs) != str(grid_clipped.crs):
    lu1995_raw = lu1995_raw.to_crs(grid_clipped.crs)

lu1995_col = next((c for c in cand_cols if c in lu1995_raw.columns), None)
if lu1995_col is None:
    raise ValueError(f"1995 landuse: cannot find class column. Columns={lu1995_raw.columns[:20].tolist()}")

lu1995_raw["RAW_VIS_1995"] = lu1995_raw[lu1995_col].apply(map_to_vis_class)
vis1995_tbl = majority_by_area_to_grid(
    grid_clipped,
    lu1995_raw[["geometry", "RAW_VIS_1995"]],
    "RAW_VIS_1995",
    "RAW_VIS_1995",
    fill_value="缺失"
)

# ---------- 2) Build observed 2004 class for correctness ----------
lu2004_raw = gpd.read_file(LANDUSE_FULL[2004])
if lu2004_raw.crs is None:
    lu2004_raw = lu2004_raw.set_crs(grid_clipped.crs, allow_override=True)
elif str(lu2004_raw.crs) != str(grid_clipped.crs):
    lu2004_raw = lu2004_raw.to_crs(grid_clipped.crs)

lu2004_col = next((c for c in cand_cols if c in lu2004_raw.columns), None)
if lu2004_col is None:
    raise ValueError(f"2004 landuse: cannot find class column. Columns={lu2004_raw.columns[:20].tolist()}")

lu2004_raw["OBS_VIS_2004"] = lu2004_raw[lu2004_col].apply(map_to_vis_class)
obs2004_tbl = majority_by_area_to_grid(
    grid_clipped,
    lu2004_raw[["geometry", "OBS_VIS_2004"]],
    "OBS_VIS_2004",
    "OBS_VIS_2004",
    fill_value="缺失"
)

# ---------- 3) Assemble visualization GeoDataFrame ----------
keep_cols = [
    "cell_id",
    "scope_1995_2004",
    "pred_update_prob_1995_2004",
    "pred_updated_gate_1995_2004",
    "pred_updated_final_1995_2004",
    "pred_update_type_1995_2004",
    "true_updated_1995_2004",
    "true_update_type_1995_2004",
    "pred_LU_2004",
    "pred_LU_2004_id",
    "pred_FAR_2004",
    "pred_BCR_2004",
    "pred_far_ratio_1995_2004",
    "pred_bcr_ratio_1995_2004",
    "pred_intensity_changed_1995_2004",
    "true_far_ratio_1995_2004",
    "true_bcr_ratio_1995_2004",
]
keep_cols = [c for c in keep_cols if c in pred_src_2004.columns]

full_gdf = (
    grid_clipped[["cell_id", "geometry"]]
    .merge(vis1995_tbl, on="cell_id", how="left")
    .merge(obs2004_tbl, on="cell_id", how="left")
    .merge(pred_src_2004[keep_cols], on="cell_id", how="left")
)

for c in ["FAR_1995", "BCR_1995", "FAR_2004", "BCR_2004"]:
    if c in df_all.columns and c not in full_gdf.columns:
        full_gdf = full_gdf.merge(df_all[["cell_id", c]], on="cell_id", how="left")

full_gdf["RAW_VIS_1995"] = full_gdf["RAW_VIS_1995"].fillna("缺失")
full_gdf["OBS_VIS_2004"] = full_gdf["OBS_VIS_2004"].fillna("缺失")
full_gdf["pred_LU_2004"] = full_gdf["pred_LU_2004"].fillna(full_gdf["RAW_VIS_1995"])

full_gdf["scope_1995_2004"] = full_gdf["scope_1995_2004"].fillna(0).astype(int)
full_gdf["pred_update_type_1995_2004"] = full_gdf["pred_update_type_1995_2004"].fillna("out_of_scope")
full_gdf["true_update_type_1995_2004"] = full_gdf["true_update_type_1995_2004"].fillna("out_of_scope")

full_gdf["is_scope_1995_2004"] = full_gdf["scope_1995_2004"].astype(bool)

full_gdf["is_pred_transform_1995_2004"] = (full_gdf["pred_update_type_1995_2004"] == "transform")
full_gdf["is_pred_renewal_1995_2004"] = (full_gdf["pred_update_type_1995_2004"] == "renewal")
full_gdf["is_pred_updated_any_1995_2004"] = full_gdf["pred_update_type_1995_2004"].isin(["transform", "renewal"])

full_gdf["is_true_transform_1995_2004"] = (full_gdf["true_update_type_1995_2004"] == "transform")
full_gdf["is_true_renewal_1995_2004"] = (full_gdf["true_update_type_1995_2004"] == "renewal")
full_gdf["is_true_updated_any_1995_2004"] = full_gdf["true_update_type_1995_2004"].isin(["transform", "renewal"])

# Full LU display:
# - in-scope predicted transform: predicted LU
# - in-scope predicted renewal / none: inherit 1995 visual class
# - out-of-scope: displayed as "Out of scope" for update maps; final LU keeps baseline but color is light grey in scope maps.
full_gdf["final_LU_2004_map"] = full_gdf["RAW_VIS_1995"].astype(str)
full_gdf.loc[full_gdf["is_pred_transform_1995_2004"], "final_LU_2004_map"] = (
    full_gdf.loc[full_gdf["is_pred_transform_1995_2004"], "pred_LU_2004"].astype(str)
)

full_gdf["plot_color_full_lu"] = full_gdf["final_LU_2004_map"].map(lambda k: ALL_COLORS_CN.get(k, FALLBACK))
full_gdf.loc[~full_gdf["is_scope_1995_2004"], "plot_color_full_lu"] = OUT_SCOPE_GREY

# ---------- 4) Map A: Predicted Transform-only LU, scope only ----------
plotA = full_gdf.copy()
plotA["plot_color"] = OUT_SCOPE_GREY
plotA.loc[plotA["is_scope_1995_2004"], "plot_color"] = GREY
plotA.loc[plotA["is_pred_transform_1995_2004"], "plot_color"] = (
    plotA.loc[plotA["is_pred_transform_1995_2004"], "pred_LU_2004"].map(lambda k: SIX_COLORS_CN.get(k, FALLBACK))
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotA.plot(color=plotA["plot_color"], linewidth=0, ax=ax)
ax.set_title("Predicted Land Use (2004) — Predicted Transform Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

present_transform = [
    c for c in SIX_COLORS_CN.keys()
    if ((plotA["is_pred_transform_1995_2004"]) & (plotA["pred_LU_2004"] == c)).any()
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

outA = os.path.join(EXPORT_DIR, "map_2004_scope_pred_transform_only_LU.png")
save_map(fig, outA)

# ---------- 5) Map B: Full extent LU, scope highlighted ----------
plotB = full_gdf.copy()

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotB.plot(color=plotB["plot_color_full_lu"], linewidth=0, ax=ax)
ax.set_title("Land Use Scenario (2004) — Scope-limited\nPredicted Transform=Predicted LU, Renewal/None=1995 Baseline", fontsize=14)
ax.set_axis_off()

present_all = [
    c for c in list(SIX_COLORS_CN.keys()) + list(OTHER_COLORS_CN.keys())
    if (plotB.loc[plotB["is_scope_1995_2004"], "final_LU_2004_map"] == c).any()
]
legend_items = [
    Patch(facecolor=ALL_COLORS_CN.get(c, FALLBACK), edgecolor="none", label=CN2EN.get(c, c))
    for c in present_all
]
legend_items += [Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope")]
place_legend_below(fig, ax, legend_items, ncol=4, y=-0.012, bottom=0.09)

outB = os.path.join(EXPORT_DIR, "map_2004_scope_full_extent_predicted_two_line_LU.png")
save_map(fig, outB)

# ---------- 6) Map C: Predicted-updated FAR, scope only ----------
plotC = full_gdf.copy()
mask_pred_updated_any = plotC["is_pred_updated_any_1995_2004"].astype(bool).values
plotC["far_show"] = np.nan
plotC.loc[mask_pred_updated_any, "far_show"] = plotC.loc[mask_pred_updated_any, "pred_FAR_2004"].astype(float)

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
    plotC.loc[plotC["is_scope_1995_2004"]].plot(color=GREY, linewidth=0, ax=ax)
    plotC.dropna(subset=["far_show"]).plot(column="far_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted FAR (2004) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("FAR", fontsize=9)

    outC = os.path.join(EXPORT_DIR, "map_2004_scope_pred_updated_pred_FAR.png")
    save_map(fig, outC)
else:
    print("[Skip] No predicted-updated FAR values to plot.")

# ---------- 7) Map D: Predicted-updated BCR, scope only ----------
plotD = full_gdf.copy()
plotD["bcr_show"] = np.nan
plotD.loc[mask_pred_updated_any, "bcr_show"] = plotD.loc[mask_pred_updated_any, "pred_BCR_2004"].astype(float)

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
    plotD.loc[plotD["is_scope_1995_2004"]].plot(color=GREY, linewidth=0, ax=ax)
    plotD.dropna(subset=["bcr_show"]).plot(column="bcr_show", cmap=cmap, norm=norm, linewidth=0, ax=ax)
    ax.set_title("Predicted BCR (2004) — Predicted Updated Cells Only\nScope: six-lineage to six-lineage", fontsize=14)
    ax.set_axis_off()

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("BCR", fontsize=9)

    outD = os.path.join(EXPORT_DIR, "map_2004_scope_pred_updated_pred_BCR.png")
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
plotE["plot_color_update_type"] = plotE["pred_update_type_1995_2004"].map(lambda k: UPDATE_TYPE_COLORS.get(k, OUT_SCOPE_GREY))

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotE.plot(color=plotE["plot_color_update_type"], linewidth=0, ax=ax)
ax.set_title("Predicted Update Type (1995-2004)\nScope: six-lineage to six-lineage", fontsize=15)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=RED, edgecolor="none", label="Predicted Transform: LU conversion"),
    Patch(facecolor=ORANGE, edgecolor="none", label="Predicted Renewal: intensity change"),
    Patch(facecolor=GREY, edgecolor="none", label="Predicted None"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outE = os.path.join(EXPORT_DIR, "map_2004_scope_pred_update_type_transform_renewal.png")
save_map(fig, outE)

# ---------- 9) Map F: Update type correctness, scope only ----------
plotF = full_gdf.copy()
plotF["type_correct_1995_2004"] = (
    plotF["pred_update_type_1995_2004"].astype(str)
    == plotF["true_update_type_1995_2004"].astype(str)
)

mask_scope = plotF["is_scope_1995_2004"].astype(bool).values
mask_relevant = (
    mask_scope
    & (
        plotF["true_update_type_1995_2004"].isin(["transform", "renewal"])
        | plotF["pred_update_type_1995_2004"].isin(["transform", "renewal"])
    ).values
)

plotF["plot_color_type_correct"] = OUT_SCOPE_GREY
plotF.loc[mask_scope, "plot_color_type_correct"] = GREY
plotF.loc[mask_relevant & (plotF["type_correct_1995_2004"] == True), "plot_color_type_correct"] = GREEN
plotF.loc[mask_relevant & (plotF["type_correct_1995_2004"] == False), "plot_color_type_correct"] = RED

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

outF = os.path.join(EXPORT_DIR, "map_2004_scope_update_type_correct_wrong.png")
save_map(fig, outF)

# ---------- 10) Map G: True-transform target LU correctness, scope only ----------
plotG = full_gdf.copy()
mask_true_transform = plotG["is_true_transform_1995_2004"].astype(bool).values

plotG["is_correct_true_transform_LU_2004"] = np.nan
plotG.loc[mask_true_transform, "is_correct_true_transform_LU_2004"] = (
    (plotG.loc[mask_true_transform, "pred_update_type_1995_2004"].astype(str).values == "transform")
    & (
        plotG.loc[mask_true_transform, "pred_LU_2004"].astype(str).values
        == plotG.loc[mask_true_transform, "OBS_VIS_2004"].astype(str).values
    )
)

plotG["plot_color_transform_lu_correct"] = OUT_SCOPE_GREY
plotG.loc[plotG["is_scope_1995_2004"], "plot_color_transform_lu_correct"] = GREY
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2004"] == True), "plot_color_transform_lu_correct"] = GREEN
plotG.loc[mask_true_transform & (plotG["is_correct_true_transform_LU_2004"] == False), "plot_color_transform_lu_correct"] = RED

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

outG = os.path.join(EXPORT_DIR, "map_2004_scope_true_transform_LU_correct_wrong.png")
save_map(fig, outG)

# ---------- 11) Update type stats ----------
scope_gdf = full_gdf.loc[full_gdf["is_scope_1995_2004"]].copy()

labels_update_type = ["none", "transform", "renewal"]

true_type_scope = scope_gdf["true_update_type_1995_2004"].astype(str).values
pred_type_scope = scope_gdf["pred_update_type_1995_2004"].astype(str).values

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

n_pred_transform = int((scope_gdf["pred_update_type_1995_2004"] == "transform").sum())
n_pred_renewal = int((scope_gdf["pred_update_type_1995_2004"] == "renewal").sum())
n_pred_none = int((scope_gdf["pred_update_type_1995_2004"] == "none").sum())

n_true_transform = int((scope_gdf["true_update_type_1995_2004"] == "transform").sum())
n_true_renewal = int((scope_gdf["true_update_type_1995_2004"] == "renewal").sum())
n_true_none = int((scope_gdf["true_update_type_1995_2004"] == "none").sum())

n_true_transform_correct = int((mask_true_transform & (plotG["is_correct_true_transform_LU_2004"] == True)).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2004 map stats =====")
print("Scope cells:", int(full_gdf["is_scope_1995_2004"].sum()))
print("Out-of-scope cells:", int((~full_gdf["is_scope_1995_2004"]).sum()))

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
print(scope_gdf["final_LU_2004_map"].value_counts().head(20))

print("\nAll predicted update type counts, including out_of_scope:")
print(full_gdf["pred_update_type_1995_2004"].value_counts())

# ---------- 12) FAR/BCR intensity-change correctness ----------
INTENSITY_TAU_2004 = globals().get("UPDATE_TAU", 0.20)

plotI = full_gdf.copy()
scope_mask = plotI["scope_1995_2004"].fillna(0).astype(int).astype(bool).values

true_far_ratio = pd.to_numeric(plotI["true_far_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
true_bcr_ratio = pd.to_numeric(plotI["true_bcr_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
pred_far_ratio = pd.to_numeric(plotI["pred_far_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)
pred_bcr_ratio = pd.to_numeric(plotI["pred_bcr_ratio_1995_2004"], errors="coerce").fillna(0).values.astype(np.float32)

true_intensity_change = (true_far_ratio >= INTENSITY_TAU_2004) | (true_bcr_ratio >= INTENSITY_TAU_2004)
pred_intensity_change = (pred_far_ratio >= INTENSITY_TAU_2004) | (pred_bcr_ratio >= INTENSITY_TAU_2004)

plotI["true_intensity_change_1995_2004"] = np.where(scope_mask, true_intensity_change.astype(int), -1)
plotI["pred_intensity_change_1995_2004"] = np.where(scope_mask, pred_intensity_change.astype(int), -1)

plotI["far_ratio_abs_error_1995_2004"] = np.nan
plotI["bcr_ratio_abs_error_1995_2004"] = np.nan
plotI.loc[scope_mask, "far_ratio_abs_error_1995_2004"] = np.abs(pred_far_ratio[scope_mask] - true_far_ratio[scope_mask])
plotI.loc[scope_mask, "bcr_ratio_abs_error_1995_2004"] = np.abs(pred_bcr_ratio[scope_mask] - true_bcr_ratio[scope_mask])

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

far_ratio_mae = float(np.nanmean(plotI.loc[scope_mask, "far_ratio_abs_error_1995_2004"]))
bcr_ratio_mae = float(np.nanmean(plotI.loc[scope_mask, "bcr_ratio_abs_error_1995_2004"]))

print("\n===== FAR/BCR intensity-change evaluation | 1995 -> 2004 | Scope only =====")
print(f"Threshold = {INTENSITY_TAU_2004:.2f}")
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

# Map H: intensity correct / wrong
plotI["intensity_correct_1995_2004"] = np.nan
plotI.loc[scope_mask, "intensity_correct_1995_2004"] = (
    y_true_int == y_pred_int
)

plotI["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI.loc[scope_mask, "plot_color_intensity_correct"] = GREY
plotI.loc[scope_mask & (plotI["intensity_correct_1995_2004"] == True), "plot_color_intensity_correct"] = GREEN
plotI.loc[scope_mask & (plotI["intensity_correct_1995_2004"] == False), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI.plot(color=plotI["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (1995-2004)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outH = os.path.join(EXPORT_DIR, "map_2004_scope_intensity_change_correct_wrong.png")
save_map(fig, outH)

# Map I: intensity error type
plotI["intensity_error_type_1995_2004"] = "out_of_scope"
plotI.loc[scope_mask & (~true_intensity_change) & (~pred_intensity_change), "intensity_error_type_1995_2004"] = "true_negative"
plotI.loc[scope_mask & (~true_intensity_change) & ( pred_intensity_change), "intensity_error_type_1995_2004"] = "false_positive"
plotI.loc[scope_mask & ( true_intensity_change) & (~pred_intensity_change), "intensity_error_type_1995_2004"] = "false_negative"
plotI.loc[scope_mask & ( true_intensity_change) & ( pred_intensity_change), "intensity_error_type_1995_2004"] = "true_positive"

ERROR_COLORS = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI["plot_color_intensity_error_type"] = plotI["intensity_error_type_1995_2004"].map(ERROR_COLORS)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI.plot(color=plotI["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Error Types (1995-2004)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outI = os.path.join(EXPORT_DIR, "map_2004_scope_intensity_change_error_type.png")
save_map(fig, outI)

# ---------- 13) Exports ----------
out_gpkg = os.path.join(EXPORT_DIR, "suzhou_2004_scope_revised_two_line_visualization.gpkg")
full_gdf.to_file(out_gpkg, driver="GPKG")
print("Exported GPKG:", out_gpkg)

out_csv = os.path.join(EXPORT_DIR, "suzhou_2004_scope_revised_two_line_attributes.csv")
full_gdf.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported CSV:", out_csv)

out_report = os.path.join(EXPORT_DIR, "update_type_classification_report_2004_scope.csv")
report_df.to_csv(out_report, encoding="utf-8-sig")
print("Exported report:", out_report)

out_cm = os.path.join(EXPORT_DIR, "update_type_confusion_matrix_2004_scope.csv")
cm_df.to_csv(out_cm, encoding="utf-8-sig")
print("Exported confusion matrix:", out_cm)

out_int_report = os.path.join(EXPORT_DIR, "intensity_change_classification_report_2004_scope.txt")
with open(out_int_report, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2004:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae:.4f}\n\n")
    f.write(report_int)
    f.write("\n\n")
    f.write(cm_int.to_string())

print("Exported intensity report:", out_int_report)

out_int_cm = os.path.join(EXPORT_DIR, "intensity_change_confusion_matrix_2004_scope.csv")
cm_int.to_csv(out_int_cm, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_int_cm)

out_int_csv = os.path.join(EXPORT_DIR, "intensity_change_attributes_2004_scope.csv")
plotI.drop(columns="geometry").to_csv(out_int_csv, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_int_csv)

# Keep for later use
intensity_gdf_2004 = plotI.copy()

print("\nAll outputs saved to:", EXPORT_DIR)

# %% [markdown]
# # 13、SHAP analysis（Selected/Updated-only, Test set）

# %%
# 原始代码单元格索引：47
# ============================================================
# 13) SHAP analysis (Transform-only, Test set)
# - classifier: clf2_skl_upd
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output path: DATA_DIR / Exports_2004 / revised_two_line_2004_scope / SHAP_transform_only
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_SHAP = os.path.join(
    DATA_DIR,
    "Exports_2004",
    "revised_two_line_2004_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_SHAP, exist_ok=True)

need_vars = [
    "df_all",
    "data",
    "Z_full",
    "feat_names",
    "cls_to_id",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables for SHAP: {missing}")

if "clf2_skl_upd" not in globals():
    if "clf2_skl" in globals():
        clf2_skl_upd = clf2_skl
    else:
        raise RuntimeError("Missing Transform-only classifier: clf2_skl_upd / clf2_skl")

if "num_classes" not in globals():
    num_classes = len(cls_to_id)

test_mask_np = data.test_mask.cpu().numpy()
transform_test = (df_all["update_type_1995_2004"].values[test_mask_np] == "transform")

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
    report_df.to_csv(
        os.path.join(EXPORT_DIR_SHAP, "transform_only_classification_report_EN.csv"),
        encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_te_upd, y_pred_upd, labels=list(range(num_classes)))
    pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in class_names_en],
        columns=[f"Pred_{c}" for c in class_names_en],
    ).to_csv(
        os.path.join(EXPORT_DIR_SHAP, "transform_only_confusion_matrix_EN.csv"),
        encoding="utf-8-sig"
    )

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

    # Save SHAP input sample table
    shap_sample_df = pd.DataFrame({
        "cell_id": df_all.loc[test_mask_np].loc[transform_test, "cell_id"].values,
        "LU_1995": df_all.loc[test_mask_np].loc[transform_test, "LU_1995"].values,
        "LU_2004": df_all.loc[test_mask_np].loc[transform_test, "LU_2004"].values,
        "true_y_id": y_te_upd,
        "pred_y_id": y_pred_upd,
        "true_y_name": [class_names_en[i] for i in y_te_upd],
        "pred_y_name": [class_names_en[i] for i in y_pred_upd],
    })
    shap_sample_df.to_csv(
        os.path.join(EXPORT_DIR_SHAP, "transform_only_shap_samples.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # Save per-class SHAP beeswarm plots, with emb_* removed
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
            os.path.join(EXPORT_DIR_SHAP, f"shap_beeswarm_transform_only_{safe_name}.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    # Save feature importance table, matching the emb-removed visualization space
    importance_records = []
    for c in range(num_classes):
        mean_abs = np.abs(shap_x[:, :, c]).mean(axis=0)
        imp = pd.DataFrame({
            "class_id": c,
            "class_name": class_names_en[c],
            "feature": x_feat_names_en,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False)
        importance_records.append(imp)

        imp.to_csv(
            os.path.join(EXPORT_DIR_SHAP, f"shap_importance_transform_only_{class_names_en[c].replace('/', '_').replace(' ', '_')}.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    importance_all = pd.concat(importance_records, axis=0, ignore_index=True)
    importance_all.to_csv(
        os.path.join(EXPORT_DIR_SHAP, "shap_importance_transform_only_all_classes.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("Step 13 completed: Transform-only SHAP (English, emb removed)")
    print("Output:", EXPORT_DIR_SHAP)

# %% [markdown]
# ## 13.1 成本收益

# %%
# 原始代码单元格索引：49
# ============================================================
# 13.1) Cost-benefit evaluation for Suzhou 1995 -> 2004
# Scope-limited revised two-line logic:
# - Only scope cells are considered:
#   LU_1995 and LU_2004 both in six lineage classes
# - Uses predicted update type: pred_update_type_1995_2004
# - out_of_scope cells are excluded from cost-benefit calculation
# ============================================================

import os
import numpy as np
import pandas as pd

EXPORT_DIR_CB_2004 = globals().get(
    "EXPORT_DIR_2004",
    os.path.join(DATA_DIR, "Exports_2004", "revised_two_line_2004_scope")
)
os.makedirs(EXPORT_DIR_CB_2004, exist_ok=True)

# ---------- Pick visualization GeoDataFrame from revised Section 12 ----------
if "gdf_map_2004" in globals():
    cb_source_gdf_2004 = gdf_map_2004.copy()
elif "full_gdf_2004" in globals():
    cb_source_gdf_2004 = full_gdf_2004.copy()
elif "full_gdf" in globals():
    cb_source_gdf_2004 = full_gdf.copy()
else:
    raise RuntimeError("Missing gdf_map_2004 / full_gdf_2004 / full_gdf. Please run revised Section 12 first.")

if "df_all_2004" in globals():
    cb_source_df_2004 = df_all_2004.copy()
elif "df_all" in globals():
    cb_source_df_2004 = df_all.copy()
else:
    raise RuntimeError("Missing df_all_2004 / df_all. Please run revised label/model sections for 2004 first.")

if "pred_update_type_1995_2004" not in cb_source_gdf_2004.columns:
    raise RuntimeError("cb_source_gdf_2004 does not contain pred_update_type_1995_2004. Please run revised Section 12 first.")

if "scope_1995_2004" not in cb_source_gdf_2004.columns and "is_scope_1995_2004" not in cb_source_gdf_2004.columns:
    raise RuntimeError("cb_source_gdf_2004 does not contain scope_1995_2004 / is_scope_1995_2004. Please run revised Section 12 first.")

def _pick_first_existing_col_2004_cb(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _is_residential_class_2004_cb(s):
    s = str(s)
    return ("居住" in s) or ("Residential" in s)

def _is_commercial_class_2004_cb(s):
    s = str(s)
    return ("商业" in s) or ("Commercial" in s)

def _is_industrial_class_2004_cb(s):
    s = str(s)
    return ("工业" in s) or ("Industrial" in s)

def _is_infra_class_2004_cb(s):
    s = str(s)
    return ("基础设施" in s) or ("Infrastructure" in s) or ("Road" in s) or ("道路" in s)

def _is_public_class_2004_cb(s):
    s = str(s)
    return ("公服" in s) or ("公共服务" in s) or ("公共空间" in s) or ("Public" in s)

def _construction_unit_cost_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 8500.0
    if _is_commercial_class_2004_cb(lu):
        return 9000.0
    if _is_industrial_class_2004_cb(lu):
        return 5000.0
    if _is_infra_class_2004_cb(lu):
        return 7000.0
    if _is_public_class_2004_cb(lu):
        return 6500.0
    return 4500.0

def _renovation_unit_cost_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 1250.0
    if _is_commercial_class_2004_cb(lu):
        return 1800.0
    if _is_industrial_class_2004_cb(lu):
        return 2000.0
    if _is_infra_class_2004_cb(lu):
        return 2000.0
    if _is_public_class_2004_cb(lu):
        return 1800.0
    return 1000.0

def _demolition_unit_cost_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 80.0
    if _is_industrial_class_2004_cb(lu):
        return 100.0
    return 50.0

def _compensation_unit_cost_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 22000.0
    if _is_commercial_class_2004_cb(lu):
        return 20000.0
    if _is_industrial_class_2004_cb(lu):
        return 3000.0
    if _is_infra_class_2004_cb(lu):
        return 2800.0
    return 2500.0

def _land_revenue_unit_price_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 18000.0
    if _is_commercial_class_2004_cb(lu):
        return 22000.0
    if _is_industrial_class_2004_cb(lu):
        return 3500.0
    return 0.0

def _renewal_value_unit_price_2004_cb(lu):
    if _is_residential_class_2004_cb(lu):
        return 3500.0
    if _is_commercial_class_2004_cb(lu):
        return 4500.0
    if _is_industrial_class_2004_cb(lu):
        return 1800.0
    if _is_public_class_2004_cb(lu):
        return 1200.0
    return 800.0

def evaluate_cost_benefit_scope_revised_two_line_2004(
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

    if "is_scope_1995_2004" in cb.columns:
        cb["_is_scope_"] = cb["is_scope_1995_2004"].astype(bool)
    elif "scope_1995_2004" in cb.columns:
        cb["_is_scope_"] = cb["scope_1995_2004"].astype(int).astype(bool)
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

    demol_unit = base_lu.map(_demolition_unit_cost_2004_cb).astype(float)
    comp_unit = base_lu.map(_compensation_unit_cost_2004_cb).astype(float)
    cons_unit = final_lu.map(_construction_unit_cost_2004_cb).astype(float)
    renov_unit = final_lu.map(_renovation_unit_cost_2004_cb).astype(float)
    land_rev_unit = final_lu.map(_land_revenue_unit_price_2004_cb).astype(float)
    renewal_value_unit = final_lu.map(_renewal_value_unit_price_2004_cb).astype(float)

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
cb_input_2004 = cb_source_gdf_2004.copy()

base_far_col_2004 = _pick_first_existing_col_2004_cb(
    cb_input_2004,
    ["FAR_1995", "far_1995", "FAR1995"]
)

if base_far_col_2004 is None:
    src_far_col_2004 = _pick_first_existing_col_2004_cb(
        cb_source_df_2004,
        ["FAR_1995", "far_1995", "FAR1995"]
    )
    if src_far_col_2004 is None:
        raise RuntimeError("Cannot find 1995 FAR column in cb_source_gdf_2004 or cb_source_df_2004.")
    cb_input_2004 = cb_input_2004.merge(
        cb_source_df_2004[["cell_id", src_far_col_2004]].rename(columns={src_far_col_2004: "FAR_1995"}),
        on="cell_id",
        how="left"
    )
    base_far_col_2004 = "FAR_1995"

base_lu_col_2004 = _pick_first_existing_col_2004_cb(
    cb_input_2004,
    ["RAW_VIS_1995", "RAW_1995", "LU_1995", "LU_1995_raw", "base_LU_1995"]
)
if base_lu_col_2004 is None:
    raise RuntimeError("Cannot find 1995 LU column in cb_source_gdf_2004.")

final_lu_col_2004 = _pick_first_existing_col_2004_cb(
    cb_input_2004,
    ["final_LU_2004_map", "final_LU_2004", "pred_LU_2004", "pred_lu_2004"]
)
if final_lu_col_2004 is None:
    raise RuntimeError("Cannot find final / predicted 2004 LU column in cb_source_gdf_2004.")

final_far_col_2004 = _pick_first_existing_col_2004_cb(
    cb_input_2004,
    ["pred_FAR_2004", "final_FAR_2004", "FAR_2004_pred"]
)
if final_far_col_2004 is None:
    raise RuntimeError("Cannot find pred_FAR_2004. Please run revised Section 12 first.")

cost_benefit_gdf_2004, cost_benefit_summary_2004 = evaluate_cost_benefit_scope_revised_two_line_2004(
    gdf=cb_input_2004,
    base_lu_col=base_lu_col_2004,
    final_lu_col=final_lu_col_2004,
    pred_update_type_col="pred_update_type_1995_2004",
    base_far_col=base_far_col_2004,
    final_far_col=final_far_col_2004,
    export_dir=EXPORT_DIR_CB_2004,
    tag="scope_revised_two_line_2004"
)

# %% [markdown]
# # 14、预测2017

# %% [markdown]
# ## 14.1 路径依赖

# %%
# 原始代码单元格索引：52
# ============================================================
# 14.1) 95+04 -> 17 : Path settings (suffix _2017)
# ============================================================
import os

# 沿用你前面已经 mount 的 DATA_DIR（不重新 mount）
assert "DATA_DIR" in globals(), "DATA_DIR not found, use run.py."

LANDUSE_DIR_2017 = DATA_DIR
GHSL_DIR_2017    = DATA_DIR
SYNTAX_DIR_2017  = DATA_DIR

# --- Landuse FULL (95/04 as inputs, 17 as label) ---
LANDUSE_FULL_2017 = {
    1995: os.path.join(LANDUSE_DIR_2017, "newlanduse1995.gpkg"),
    2004: os.path.join(LANDUSE_DIR_2017, "newlanduse2004.gpkg"),
    2017: os.path.join(LANDUSE_DIR_2017, "newlanduse2017.gpkg"),  # 你需要准备这个
}

# --- Space syntax (need 95/04) ---
SYNTAX_GPKG_2017 = {
    1995: os.path.join(SYNTAX_DIR_2017, "spacesyntax1995.gpkg"),
    2004: os.path.join(SYNTAX_DIR_2017, "spacesyntax2004.gpkg"),  # 你需要准备这个（或改成你真实文件名）
}

# --- GHSL rasters (need 95/04/17; 04 用 2005 近似，17 可用 2015 近似) ---
SURFACE_TIFS_2017 = {
    1995: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Surface_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Surface_2005_UTM51N.tif"),
    2017: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Surface_2015_UTM51N.tif"),  # 近似
}
VOLUME_TIFS_2017 = {
    1995: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Volume_1995_UTM51N.tif"),
    2004: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Volume_2005_UTM51N.tif"),
    2017: os.path.join(GHSL_DIR_2017, "Suzhou_Built_Volume_2015_UTM51N.tif"),
}

def _exists(p):
    try:
        return os.path.exists(p)
    except:
        return False

missing_2017 = []
for y, p in LANDUSE_FULL_2017.items():
    if not _exists(p): missing_2017.append(p)
for y, p in SURFACE_TIFS_2017.items():
    if not _exists(p): missing_2017.append(p)
for y, p in VOLUME_TIFS_2017.items():
    if not _exists(p): missing_2017.append(p)
for y, p in SYNTAX_GPKG_2017.items():
    if not _exists(p): missing_2017.append(p)

print("14.1 paths check:")
if missing_2017:
    print("⚠️ Missing files:")
    for p in missing_2017:
        print(" -", p)
else:
    print("✅ 95+04->17 required files all found.")

# %% [markdown]
# ## 14.2) Load FULL landuse (95/04/17) + map to six-lineage (others -> 缺失) [suffix _2017]

# %%
# 原始代码单元格索引：54
# ============================================================
# 14.2) Load FULL landuse (95/04/17) + map to six-lineage (others -> 缺失)  [suffix _2017]
# ============================================================
import geopandas as gpd
import numpy as np
import pandas as pd

target_crs_2017 = "EPSG:32651"

def light_fix_2017(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

def map_to_new_classes_2017(v: str) -> str:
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

def load_landuse_2017(path, crs=target_crs_2017):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(crs, allow_override=True)
    elif str(gdf.crs).upper() != crs:
        gdf = gdf.to_crs(crs)
    gdf["geometry"] = gdf.geometry.apply(light_fix_2017)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    return gdf

gdfs_full_unified_2017 = {}

cand_cols = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]
for year in [1995, 2004, 2017]:
    gdf_full = load_landuse_2017(LANDUSE_FULL_2017[year], target_crs_2017)

    col = next((c for c in cand_cols if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_new_classes_2017)
    gdfs_full_unified_2017[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"{year} FULL loaded: {len(gdf_full)} | 六类+缺失分布：")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# ## 14.3) Build aligned 100m grid based on GHSL tif (reference=1995) [suffix _2017]

# %%
# 原始代码单元格索引：56
# ============================================================
# 14.3) Build aligned 100m grid based on GHSL tif (reference=1995)  [suffix _2017]
# ============================================================
import rasterio
from shapely.geometry import box

reference_tif_2017 = SURFACE_TIFS_2017[1995]
with rasterio.open(reference_tif_2017) as src:
    transform_2017 = src.transform
    width_2017, height_2017 = src.width, src.height
    bounds_2017 = src.bounds
    res_2017 = float(transform_2017.a)
    crs_ghsl_2017 = src.crs

print(f"参考 TIF(1995) | CRS={crs_ghsl_2017} | res={res_2017} | bounds={bounds_2017}")

minx, miny, maxx, maxy = bounds_2017.left, bounds_2017.bottom, bounds_2017.right, bounds_2017.top
xs = np.arange(minx, maxx, res_2017)
ys = np.arange(miny, maxy, res_2017)

cells = []
cid = 0
for x in xs:
    for y in ys:
        cells.append({"cell_id": cid, "geometry": box(x, y, x+res_2017, y+res_2017)})
        cid += 1

aligned_grid_gdf_2017 = gpd.GeoDataFrame(cells, crs=crs_ghsl_2017)
print("aligned_grid_gdf_2017:", aligned_grid_gdf_2017.shape)

# %% [markdown]
# ## 14.4) Clip grid to AOI + sample GHSL features (95/04/17) [suffix _2017]

# %%
# 原始代码单元格索引：58
# ============================================================
# 14.4) Clip grid to AOI + sample GHSL features (95/04/17)  [suffix _2017]
# AOI 用 2017 FULL 用地并集（label 年）——保证预测与评估同域
# ============================================================
import rasterio
from shapely.ops import unary_union

aoi_2017_full = gdfs_full_unified_2017[2017].copy()
if str(aoi_2017_full.crs) != str(aligned_grid_gdf_2017.crs):
    aoi_2017_full = aoi_2017_full.to_crs(aligned_grid_gdf_2017.crs)

AOI_2017 = unary_union(aoi_2017_full.geometry)
aoi_gdf_2017 = gpd.GeoDataFrame(geometry=[AOI_2017], crs=aligned_grid_gdf_2017.crs)

cent = aligned_grid_gdf_2017.copy()
cent["centroid"] = cent.geometry.centroid
grid_clipped_2017 = aligned_grid_gdf_2017[cent["centroid"].within(aoi_gdf_2017.iloc[0].geometry)].copy()

grid_clipped_2017 = grid_clipped_2017.reset_index(drop=True)
grid_clipped_2017["cell_id"] = np.arange(len(grid_clipped_2017))
grid_clipped_2017 = grid_clipped_2017[["cell_id","geometry"]]
print("grid_clipped_2017:", len(grid_clipped_2017))

centroids = grid_clipped_2017.geometry.centroid
xs = centroids.x.values
ys = centroids.y.values

def sample_raster_values_2017(tif_path, xs, ys):
    with rasterio.open(tif_path) as src:
        nd = src.nodata
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))),
                           dtype=np.float64, count=len(xs))
        vals = np.where(np.isnan(vals), 0.0, vals)
        if nd is not None:
            vals = np.where(vals == nd, 0.0, vals)
        vals = np.where(vals < 0, 0.0, vals)
        return vals

CELL_SIZE_2017 = float(res_2017)
A_CELL_2017 = CELL_SIZE_2017 * CELL_SIZE_2017
H_STOREY_2017 = 3.3
EPS_2017 = 1.0

records = []
for year in [1995, 2004, 2017]:
    print("GHSL:", year)
    s_vals = sample_raster_values_2017(SURFACE_TIFS_2017[year], xs, ys)
    v_vals = sample_raster_values_2017(VOLUME_TIFS_2017[year], xs, ys)

    bcr  = np.clip(s_vals / A_CELL_2017, 0.0, 1.0)
    far  = v_vals / (A_CELL_2017 * H_STOREY_2017)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS_2017))

    df = pd.DataFrame({
        "cell_id": grid_clipped_2017["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records.append(df)

features_ghsl_2017 = records[0]
for k in records[1:]:
    features_ghsl_2017 = features_ghsl_2017.merge(k, on="cell_id", how="inner")

print("features_ghsl_2017:", features_ghsl_2017.shape)

# %% [markdown]
# ## 14.5) Dominant LU class in each cell by max intersection area (95/04/17)

# %%
# 原始代码单元格索引：60
# ============================================================
# 14.5) Dominant LU class in each cell by max intersection area (95/04/17)
# + dominance ratio (max_area / total_intersection_area)
# ============================================================

def majority_landuse_area_max_allow_empty_2017(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry", "NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id", "geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"] * len(grid_gdf),
            f"has_LU_{year}": [0] * len(grid_gdf),
            f"dom_ratio_{year}": [0.0] * len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    tot = ov.groupby("cell_id")["__area__"].sum().rename("A_tot")
    idx = ov.groupby("cell_id")["__area__"].idxmax()

    best = ov.loc[idx, ["cell_id", "NEW_LU", "__area__"]].rename(
        columns={"NEW_LU": f"LU_{year}", "__area__": "A_max"}
    )
    best[f"has_LU_{year}"] = 1
    best = best.merge(tot, on="cell_id", how="left")
    best[f"dom_ratio_{year}"] = (best["A_max"] / best["A_tot"]).fillna(0.0)

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(
        best[["cell_id", f"LU_{year}", f"has_LU_{year}", f"dom_ratio_{year}"]],
        on="cell_id",
        how="left"
    )
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    out[f"dom_ratio_{year}"] = out[f"dom_ratio_{year}"].fillna(0.0).astype(float)
    return out

lu_tables_2017 = []
for yr in [1995, 2004, 2017]:
    tbl = majority_landuse_area_max_allow_empty_2017(grid_clipped_2017, gdfs_full_unified_2017[yr], yr)
    lu_tables_2017.append(tbl)

lu_all_2017 = lu_tables_2017[0]
for t in lu_tables_2017[1:]:
    lu_all_2017 = lu_all_2017.merge(t, on="cell_id", how="inner")

print("lu_all_2017:", lu_all_2017.shape)
print(lu_all_2017[[f"LU_{y}" for y in [1995, 2004, 2017]]].head())
print("dom_ratio head:", lu_all_2017[[f"dom_ratio_{y}" for y in [1995, 2004, 2017]]].head())

# %% [markdown]
# ## 14.6) 构造 df_all_2017

# %%
# 原始代码单元格索引：62
# ============================================================
# 14.6) 构造 df_all_2017
# Suzhou joint-update version, aligned with final 3-to-1 logic:
# - Scope / valid = LU_2004 and LU_2017 are both in six lineage classes
# - Update = LU change OR FAR/BCR change >= 20%
# - Transform = LU changes
# - Renewal = LU unchanged but FAR/BCR changes
# - Out-of-scope cells are retained as graph nodes but excluded from core metrics
# ============================================================

import pandas as pd
import numpy as np

UPDATE_TAU_2017 = 0.20
SIX_CN_2017 = ["工业类", "公服设施类", "基础设施类", "公共空间类", "居住类", "商业类"]
LINEAGE_SET_2017 = set(SIX_CN_2017)

df_all_2017 = features_ghsl_2017.merge(lu_all_2017, on="cell_id", how="inner").copy()
N_2017 = len(df_all_2017)
print("df_all_2017(all nodes):", df_all_2017.shape)

# 目标年 2017 属于六大谱系即可作为分类监督样本
labeled_mask_np_2017 = df_all_2017["LU_2017"].isin(LINEAGE_SET_2017).values

# 研究范围：2004 与 2017 都属于六大谱系
valid_2004_2017 = (
    df_all_2017["LU_2004"].isin(LINEAGE_SET_2017)
    & df_all_2017["LU_2017"].isin(LINEAGE_SET_2017)
).values

lu_change_2004_2017 = (
    df_all_2017["LU_2004"].values != df_all_2017["LU_2017"].values
)

far_base = df_all_2017["FAR_2004"].abs().values.astype(np.float32)
far_next = df_all_2017["FAR_2017"].abs().values.astype(np.float32)
bcr_base = df_all_2017["BCR_2004"].abs().values.astype(np.float32)
bcr_next = df_all_2017["BCR_2017"].abs().values.astype(np.float32)

far_ratio_2004_2017 = np.abs(far_next - far_base) / (far_base + 1e-6)
bcr_ratio_2004_2017 = np.abs(bcr_next - bcr_base) / (bcr_base + 1e-6)

density_change_2004_2017 = (
    (far_ratio_2004_2017 >= UPDATE_TAU_2017)
    | (bcr_ratio_2004_2017 >= UPDATE_TAU_2017)
)

updated_flag_2017 = (
    valid_2004_2017
    & (lu_change_2004_2017 | density_change_2004_2017)
).astype(int)

update_type_2004_2017 = np.where(
    valid_2004_2017 & lu_change_2004_2017,
    "transform",
    np.where(
        valid_2004_2017 & density_change_2004_2017,
        "renewal",
        "none"
    )
)

df_all_2017["valid_2004_2017"] = valid_2004_2017.astype(int)
df_all_2017["scope_2004_2017"] = valid_2004_2017.astype(int)
df_all_2017["updated_2004_2017"] = updated_flag_2017.astype(int)
df_all_2017["update_type_2004_2017"] = update_type_2004_2017
df_all_2017["far_ratio_2004_2017"] = far_ratio_2004_2017.astype(np.float32)
df_all_2017["bcr_ratio_2004_2017"] = bcr_ratio_2004_2017.astype(np.float32)

# 兼容旧代码：后续 GNN split 仍然读取 trainable_2004_2017
df_all_2017["trainable_2004_2017"] = valid_2004_2017.astype(int)

print(f"N(all)={N_2017} | labeled(2017六类)={int(labeled_mask_np_2017.sum())}")
print(f"Scope cells 2004->2017 = {int(valid_2004_2017.sum())} / {N_2017}")
print("updated counts:", pd.Series(updated_flag_2017).value_counts().sort_index().to_dict())
print("update type counts:")
print(df_all_2017["update_type_2004_2017"].value_counts())

# %% [markdown]
# ## 14.7) Build X_2017(all nodes) and y_2017 (missing=-1)

# %%
# 原始代码单元格索引：64
# ============================================================
# 14.7) Build X_2017(all nodes) and y_2017 (missing=-1)
# - history LU: 1995/2004 one-hot (include missing)
# - numeric: BCR/FAR/Hmean in 1995/2004
# - y: LU_2017, FAR_2017 (and optional BCR/Hmean as aux)
# ============================================================
def onehot_2017(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts_2017 = []

for yr in [1995, 2004]:
    X_parts_2017.append(onehot_2017(df_all_2017[f"LU_{yr}"], f"LU{yr}"))

num_cols_2017 = []
for yr in [1995, 2004]:
    num_cols_2017 += [f"BCR_{yr}", f"FAR_{yr}", f"Hmean_{yr}"]
X_parts_2017.append(df_all_2017[num_cols_2017].astype(np.float32))

X_2017 = pd.concat(X_parts_2017, axis=1).fillna(0.0).astype(np.float32)

cats_2017 = df_all_2017["LU_2017"].astype("category")
valid_classes_2017 = [c for c in cats_2017.cat.categories if c != "缺失"]
cls_to_id_2017 = {k:i for i,k in enumerate(valid_classes_2017)}
id_to_cls_2017 = {v:k for k,v in cls_to_id_2017.items()}

y_land_2017 = df_all_2017["LU_2017"].map(lambda x: cls_to_id_2017.get(x, -1)).astype(int).values

# regression labels
y_far_2017 = df_all_2017["FAR_2017"].astype(np.float32).values
y_bcr_2017 = df_all_2017["BCR_2017"].astype(np.float32).values
y_h_2017   = df_all_2017["Hmean_2017"].astype(np.float32).values

assert X_2017.shape[0] == len(df_all_2017) == len(y_land_2017)

print("X_2017:", X_2017.shape, "| classes:", len(cls_to_id_2017), "| labeled y:", int((y_land_2017>=0).sum()))

# %% [markdown]
# ## 14.8) Neighborhood LU composition (all nodes; Missing excluded) [suffix _2017]

# %%
# 原始代码单元格索引：66
# ============================================================
# 14.8) Neighborhood LU composition (all nodes; Missing excluded)  [suffix _2017]
# - REF_YEARS = [1995, 2004]
# Output: X_2017 adds nbrYYYY_cnt_*, nbrYYYY_prp_*
# ============================================================
import numpy as np
import pandas as pd

REF_YEARS_2017 = [1995, 2004]

minx, miny, maxx, maxy = grid_clipped_2017.total_bounds
cell_size = float(res_2017)

cent = grid_clipped_2017.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)
rc_df = pd.DataFrame({"cell_id": grid_clipped_2017["cell_id"].values, "r": rows, "c": cols})

id_set = set(df_all_2017["cell_id"].tolist())
rc_df = rc_df[rc_df["cell_id"].isin(id_set)].reset_index(drop=True)

pos_map = {(r, c): cid for cid, r, c in zip(rc_df["cell_id"], rc_df["r"], rc_df["c"])}

cid_order = df_all_2017["cell_id"].values
cid_to_idx = {cid: i for i, cid in enumerate(cid_order)}
cid_to_rc  = {row.cell_id: (row.r, row.c) for row in rc_df.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

X_nbr_all_2017 = []
for ref_year in REF_YEARS_2017:
    cats = df_all_2017[f"LU_{ref_year}"].astype("category")
    cats_list = [c for c in cats.cat.categories if c != "缺失"]
    cls2id = {k:i for i,k in enumerate(cats_list)}
    K = len(cls2id)

    lab = df_all_2017[f"LU_{ref_year}"].map(lambda x: cls2id.get(x, -1)).astype(int).values
    hist_counts = np.zeros((len(df_all_2017), K), dtype=np.float32)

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

    hist_cols_cnt = [f"nbr{ref_year}_cnt_{name}" for name in cats_list]
    hist_cols_prp = [f"nbr{ref_year}_prp_{name}" for name in cats_list]

    X_nbr = pd.DataFrame(
        np.hstack([hist_counts, hist_props]),
        columns=hist_cols_cnt + hist_cols_prp
    ).astype(np.float32)

    X_nbr_all_2017.append(X_nbr)

X_2017 = pd.concat([X_2017] + X_nbr_all_2017, axis=1).fillna(0.0).astype(np.float32)
print("加入邻域构成后 X_2017:", X_2017.shape)

# %% [markdown]
# ## 14.9) Space syntax mapping (gpkg -> grid, all nodes) [suffix _2017]

# %%
# 原始代码单元格索引：68
# ============================================================
# 14.9) Space syntax mapping (gpkg -> grid, all nodes)  [suffix _2017]
# - REF_YEARS = [1995, 2004]
# Output: X_2017 adds syntax cols *_1995, *_2004
# ============================================================
import geopandas as gpd
import numpy as np
import pandas as pd
import os

REF_YEARS_2017 = [1995, 2004]
aoicrs_2017 = grid_clipped_2017.crs

def syntax_from_gpkg_for_year_2017(year):
    path = SYNTAX_GPKG_2017.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all_2017["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs_2017, allow_override=True)
    elif str(ss.crs) != str(aoicrs_2017):
        ss = ss.to_crs(aoicrs_2017)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all_2017["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry":
            continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all_2017["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped_2017[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped_2017[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all_2017["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all_2017["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

X_syntax_all_2017 = []
for y in REF_YEARS_2017:
    print("map syntax:", y)
    xs = syntax_from_gpkg_for_year_2017(y)
    X_syntax_all_2017.append(xs)

for xs in X_syntax_all_2017:
    X_2017 = pd.concat([X_2017, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1)

X_2017 = X_2017.fillna(0.0).astype(np.float32)
print("加入句法后 X_2017:", X_2017.shape)

# %% [markdown]
# ## 14.10) Distance features (all nodes): dist_trans/dist_public + dist_center [suffix _2017]

# %%
# 原始代码单元格索引：70
# ============================================================
# 14.10) Distance features (all nodes): dist_trans/dist_public + dist_center  [suffix _2017]
# - based on LU categories in 1995/2004
# ============================================================
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from sklearn.neighbors import KDTree

REF_YEARS_2017 = [1995, 2004]

def to_points_2017(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped_2017.crs)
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

def nearest_dist_matrix_2017(query_xy, ref_points_gdf):
    if len(ref_points_gdf) == 0:
        return np.full((len(query_xy),), 10000.0, dtype=np.float32)
    ref_xy = np.c_[ref_points_gdf.geometry.x.values, ref_points_gdf.geometry.y.values]
    kd = KDTree(ref_xy)
    d, _ = kd.query(query_xy, k=1)
    return d[:,0].astype(np.float32)

centroids = grid_clipped_2017.geometry.centroid
cid_to_cent = dict(zip(grid_clipped_2017["cell_id"].values, centroids.values))
C = np.array([cid_to_cent[cid] for cid in df_all_2017["cell_id"].values])
cent_arr = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

X_dist_all_2017 = []
for yr in REF_YEARS_2017:
    full = gdfs_full_unified_2017[yr]
    trans = full[full["NEW_LU"]=="基础设施类"].copy()
    pub   = full[full["NEW_LU"]=="公服设施类"].copy()

    trans_points = to_points_2017(trans.to_crs(grid_clipped_2017.crs))
    pub_points   = to_points_2017(pub.to_crs(grid_clipped_2017.crs))

    dist_trans = nearest_dist_matrix_2017(cent_arr, trans_points)
    dist_pub   = nearest_dist_matrix_2017(cent_arr, pub_points)

    X_dist_all_2017.append(pd.DataFrame({
        f"dist_trans_{yr}": dist_trans,
        f"dist_public_{yr}": dist_pub
    }).astype(np.float32))

# 市中心固定点（同你原来）
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped_2017.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center_2017 = np.sqrt((cent_arr[:,0]-cx0)**2 + (cent_arr[:,1]-cy0)**2).astype(np.float32)
X_center_2017 = pd.DataFrame({"dist_center": dist_center_2017})

for xd in X_dist_all_2017:
    X_2017 = pd.concat([X_2017, xd], axis=1)

X_2017 = pd.concat([X_2017, X_center_2017], axis=1).fillna(0.0).astype(np.float32)
print("加入距离后 X_2017:", X_2017.shape)

# %% [markdown]
# ## 14.11) X whitelist cleaning (all nodes) -- 1995+2004 -> 2017

# %%
# 原始代码单元格索引：72
# ============================================================
# 14.11) X whitelist cleaning (all nodes) -- 1995+2004 -> 2017
# Strictly aligned with final three-year feature whitelist:
# - Keep only selected syntax fields: Int / NACH / NAIN series
# - Drop Ch / logCh / NC / TD / code / Shape_* and other non-whitelisted syntax fields
# ============================================================

import pandas as pd
import numpy as np
import re

KEEP_X_COLS_2017 = [
    # syntax 1995
    'Int_1995','Int1000_1995','Int2000_1995','Int500_1995',
    'NACH_1995','NACH500_1995','NACH1000_1995','NACH2000_1995',
    'NAIN_1995','NAIN500_1995','NAIN1000_1995','NAIN2000_1995',

    # syntax 2004
    'Int_2004','Int1000_2004','Int2000_2004','Int500_2004',
    'NACH_2004','NACH500_2004','NACH1000_2004','NACH2000_2004',
    'NAIN_2004','NAIN500_2004','NAIN1000_2004','NAIN2000_2004',

    # distances
    'dist_trans_1995','dist_public_1995',
    'dist_trans_2004','dist_public_2004',
    'dist_center',

    # LU one-hot
    'LU1995_公共空间类','LU1995_公服设施类','LU1995_商业类','LU1995_基础设施类','LU1995_居住类','LU1995_工业类','LU1995_缺失',
    'LU2004_公共空间类','LU2004_公服设施类','LU2004_商业类','LU2004_基础设施类','LU2004_居住类','LU2004_工业类','LU2004_缺失',

    # FAR history
    'FAR_1995','FAR_2004',

    # neighborhood LU count only
    'nbr1995_cnt_公共空间类','nbr1995_cnt_公服设施类','nbr1995_cnt_商业类','nbr1995_cnt_基础设施类','nbr1995_cnt_居住类','nbr1995_cnt_工业类',
    'nbr2004_cnt_公共空间类','nbr2004_cnt_公服设施类','nbr2004_cnt_商业类','nbr2004_cnt_基础设施类','nbr2004_cnt_居住类','nbr2004_cnt_工业类',
]

X_2017 = X_2017.copy()
X_2017.columns = X_2017.columns.map(str)
X_2017 = X_2017.loc[:, ~pd.Index(X_2017.columns).duplicated(keep="last")].copy()

present_2017 = [c for c in KEEP_X_COLS_2017 if c in X_2017.columns]
missing_2017 = [c for c in KEEP_X_COLS_2017 if c not in X_2017.columns]

# ---------- Diagnostic: dropped syntax fields ----------
syntax_suffixes_2017 = ("_1995", "_2004")
allowed_syntax_prefixes_2017 = (
    "Int_", "Int500_", "Int1000_", "Int2000_",
    "NACH_", "NACH500_", "NACH1000_", "NACH2000_",
    "NAIN_", "NAIN500_", "NAIN1000_", "NAIN2000_",
)

syntax_like_cols_2017 = [
    c for c in X_2017.columns
    if c.endswith(syntax_suffixes_2017)
    and not c.startswith(("FAR_", "BCR_", "Hmean_", "dist_"))
    and not c.startswith(("LU1995_", "LU2004_"))
    and not c.startswith(("nbr1995_", "nbr2004_"))
]

dropped_syntax_cols_2017 = [
    c for c in syntax_like_cols_2017
    if c not in present_2017
    and not c.startswith(allowed_syntax_prefixes_2017)
]

print(f"[X-Clean-2017] before={X_2017.shape[1]} | keep={len(present_2017)} | missing={len(missing_2017)}")

if missing_2017:
    print("[X-Clean-2017] Missing whitelist columns:")
    for c in missing_2017[:120]:
        print(" -", c)

if dropped_syntax_cols_2017:
    print("[X-Clean-2017] Dropped non-whitelisted syntax columns:")
    for c in dropped_syntax_cols_2017[:120]:
        print(" -", c)

X_2017 = X_2017.loc[:, present_2017].fillna(0.0).astype(np.float32)

assert X_2017.shape[0] == len(df_all_2017)

# 精确检查 Ch / logCh / lgCH，不误伤 NACH
leaked_ch_cols_2017 = []
for c in X_2017.columns:
    s = str(c)
    m = re.match(r"^(.+)_(1995|2004)$", s)
    if not m:
        continue

    base = m.group(1).lower()

    if re.match(r"^(ch|lgch|logch)(500|1000|2000|1k|2k)?$", base):
        leaked_ch_cols_2017.append(c)

if leaked_ch_cols_2017:
    raise AssertionError(f"Ch / logCh / lgCH leaked into X_2017: {leaked_ch_cols_2017}")

print("[X-Clean-2017] final X_2017:", X_2017.shape)
print("[X-Clean-2017] final columns:")
print(list(X_2017.columns))

# %% [markdown]
# ## 14.12) GNN multi-task for 1995+2004 -> 2017

# %%
# 原始代码单元格索引：74
# ============================================================
# 14.12) GNN multi-task for 1995+2004 -> 2017
# Joint-update split: none / renewal / transform
# ============================================================

import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler

need = ["grid_clipped_2017", "df_all_2017", "X_2017", "y_land_2017",
        "y_bcr_2017", "y_h_2017", "updated_flag_2017", "cls_to_id_2017"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[14.12] Missing vars: {missing}")

USE_EDGE_WEIGHTS_2017 = True
ALPHA_2017 = 1.5
BETA_BCR_2017 = 0.3
BETA_H_2017 = 0.2

device_2017 = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Build adjacency graph ----------
minx, miny, maxx, maxy = grid_clipped_2017.total_bounds
cell_size_2017 = float(res_2017)

cent = grid_clipped_2017.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size_2017).astype(int)
rows = np.round((cent.y.values - miny) / cell_size_2017).astype(int)

rc = pd.DataFrame({"cell_id": grid_clipped_2017["cell_id"].values, "r": rows, "c": cols})
id_set = set(df_all_2017["cell_id"].tolist())
rc = rc[rc["cell_id"].isin(id_set)].reset_index(drop=True)

rc_map = {(r, c): cid for cid, r, c in zip(rc["cell_id"], rc["r"], rc["c"])}
DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

edges, weights = [], []
for r, c, cid in zip(rc["r"], rc["c"], rc["cell_id"]):
    for dr, dc in DIRS:
        nbr = rc_map.get((r + dr, c + dc))
        if nbr is None:
            continue
        edges.append([cid, nbr])
        dist = math.sqrt(dr * dr + dc * dc)
        weights.append((1.0 / dist) if USE_EDGE_WEIGHTS_2017 else 1.0)

edges = np.array(edges, dtype=np.int64).T
edge_weight_2017 = np.array(weights, dtype=np.float32)

cid_order_2017 = df_all_2017["cell_id"].values
id2idx_2017 = {cid: i for i, cid in enumerate(cid_order_2017)}

edge_index_2017 = np.vectorize(lambda x: id2idx_2017.get(x, -1))(edges)
mask_valid = (edge_index_2017[0] >= 0) & (edge_index_2017[1] >= 0)
edge_index_2017 = torch.tensor(edge_index_2017[:, mask_valid], dtype=torch.long)
edge_weight_2017 = torch.tensor(edge_weight_2017[mask_valid], dtype=torch.float32)

N_2017 = len(df_all_2017)
assert X_2017.shape[0] == N_2017

# ---------- Assemble data ----------
x = torch.tensor(X_2017.values, dtype=torch.float32)
y_cls = torch.tensor(y_land_2017, dtype=torch.long)
y_bcr = torch.tensor(y_bcr_2017, dtype=torch.float32).unsqueeze(1)
y_h = torch.tensor(y_h_2017, dtype=torch.float32).unsqueeze(1)
updated_tensor = torch.tensor(updated_flag_2017, dtype=torch.long)

update_type_codes_2017 = {"none": 0, "renewal": 1, "transform": 2}
update_type_np_2017 = df_all_2017["update_type_2004_2017"].map(update_type_codes_2017).fillna(0).astype(int).values
update_type_tensor = torch.tensor(update_type_np_2017, dtype=torch.long)

data_2017 = Data(x=x, edge_index=edge_index_2017, edge_weight=edge_weight_2017)
data_2017.y_cls = y_cls
data_2017.y_bcr = y_bcr
data_2017.y_h = y_h
data_2017.updated = updated_tensor
data_2017.update_type = update_type_tensor

# ---------- Train/test split on trainable pool ----------
rng = np.random.default_rng(42)

pool_2017 = (df_all_2017["trainable_2004_2017"].values == 1)
idx_all = np.where(pool_2017)[0]
type_sub = df_all_2017.loc[idx_all, "update_type_2004_2017"].astype(str).values

idx_tr, idx_te = [], []
for g in ["none", "renewal", "transform"]:
    grp = idx_all[type_sub == g]
    if len(grp) == 0:
        continue
    grp_perm = rng.permutation(grp)
    n_te = max(1, int(0.2 * len(grp))) if len(grp) >= 5 else int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te_2017 = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr_2017 = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask_2017 = torch.zeros(N_2017, dtype=torch.bool)
test_mask_2017 = torch.zeros(N_2017, dtype=torch.bool)
train_mask_2017[idx_tr_2017] = True
test_mask_2017[idx_te_2017] = True

data_2017.train_mask = train_mask_2017
data_2017.test_mask = test_mask_2017

print(f"[Split-2017] N(all)={N_2017} | pool={len(idx_all)} | Train={train_mask_2017.sum().item()} | Test={test_mask_2017.sum().item()}")
print(df_all_2017.loc[idx_te_2017, "update_type_2004_2017"].value_counts())

# ---------- Scaling ----------
X_2017 = X_2017.copy()
X_2017.columns = X_2017.columns.map(str)
X_2017 = X_2017.loc[:, ~pd.Index(X_2017.columns).duplicated(keep="last")].copy()

binary_cols_2017 = [c for c in X_2017.columns if c.startswith(("LU1995_", "LU2004_"))]
cont_cols_2017 = [c for c in X_2017.columns if c not in set(binary_cols_2017)]

scaler_2017 = StandardScaler()
scaler_2017.fit(X_2017.loc[idx_tr_2017, cont_cols_2017])

X_scaled_2017 = X_2017.copy()
X_scaled_2017.loc[:, cont_cols_2017] = scaler_2017.transform(X_2017.loc[:, cont_cols_2017])
X_2017 = X_scaled_2017.astype(np.float32)

data_2017.x = torch.tensor(X_2017.values, dtype=torch.float32)

print(f"[Scaling-2017] binary={len(binary_cols_2017)} | continuous={len(cont_cols_2017)}")

# ---------- Model ----------
y_train_np = y_land_2017[idx_tr_2017]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id_2017))
cls_weights_2017 = torch.tensor(
    (1.0 / (np.sqrt(cls_counts) + 1e-6)) / np.mean(1.0 / (np.sqrt(cls_counts) + 1e-6)),
    dtype=torch.float32
).to(device_2017)

def focal_loss_2017(logits, targets, class_weight=None, gamma=1.8):
    log_prob = F.log_softmax(logits, dim=1)
    prob = torch.exp(log_prob)
    pt = prob[range(len(targets)), targets]
    fl = -(1 - pt) ** gamma * log_prob[range(len(targets)), targets]
    if class_weight is not None:
        fl = fl * class_weight[targets]
    return fl.mean()

class MultiTaskGCN_2017(torch.nn.Module):
    def __init__(self, in_dim, hid=128, num_classes=0):
        super().__init__()
        self.g1 = GCNConv(in_dim, hid)
        self.g2 = GCNConv(hid, hid)
        self.cls = torch.nn.Linear(hid, num_classes)
        self.bcr = torch.nn.Linear(hid, 1)
        self.hh = torch.nn.Linear(hid, 1)
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight):
        h = torch.relu(self.g1(x, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        h = torch.relu(self.g2(h, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        return self.cls(h), self.bcr(h), self.hh(h), h

model_2017 = MultiTaskGCN_2017(data_2017.x.shape[1], hid=128, num_classes=len(cls_to_id_2017)).to(device_2017)
data_2017 = data_2017.to(device_2017)

opt_2017 = torch.optim.Adam(model_2017.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss_2017 = torch.nn.MSELoss()

def eval_groups_2017():
    model_2017.eval()
    with torch.no_grad():
        logits, bcr, hh, _ = model_2017(data_2017.x, data_2017.edge_index, data_2017.edge_weight)

    test_ids = torch.where(data_2017.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data_2017.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()

    upd_mask = data_2017.updated[test_ids] == 1
    nup_mask = data_2017.updated[test_ids] == 0
    transform_mask = data_2017.update_type[test_ids] == 2
    renewal_mask = data_2017.update_type[test_ids] == 1

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data_2017.y_cls[idx]
        return (p == t).float().mean().item()

    mse_b = mse_loss_2017(bcr[test_ids], data_2017.y_bcr[test_ids]).item()
    mse_h = mse_loss_2017(hh[test_ids], data_2017.y_h[test_ids]).item()

    return {
        "acc_all": acc_all,
        "mse_b": mse_b,
        "mse_h": mse_h,
        "acc_updated": acc(upd_mask),
        "acc_none": acc(nup_mask),
        "acc_transform": acc(transform_mask),
        "acc_renewal": acc(renewal_mask),
    }

best_2017 = {"score": -1, "state": None}

for epoch in range(1, 151):
    model_2017.train()
    opt_2017.zero_grad()

    logits, bcr, hh, _ = model_2017(data_2017.x, data_2017.edge_index, data_2017.edge_weight)

    fl = focal_loss_2017(logits[data_2017.train_mask], data_2017.y_cls[data_2017.train_mask], class_weight=cls_weights_2017)
    loss_b = mse_loss_2017(bcr[data_2017.train_mask], data_2017.y_bcr[data_2017.train_mask])
    loss_h = mse_loss_2017(hh[data_2017.train_mask], data_2017.y_h[data_2017.train_mask])

    loss = ALPHA_2017 * fl + BETA_BCR_2017 * loss_b + BETA_H_2017 * loss_h
    loss.backward()
    opt_2017.step()

    if epoch % 10 == 0:
        ev = eval_groups_2017()
        hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)
        print(
            f"Ep{epoch:03d} loss={loss:.4f} acc={ev['acc_all']:.3f} "
            f"upd={ev['acc_updated']:.3f} none={ev['acc_none']:.3f} "
            f"transform={ev['acc_transform']:.3f} renewal={ev['acc_renewal']:.3f} HM={hm:.3f}"
        )
        if hm > best_2017["score"]:
            best_2017["score"] = hm
            best_2017["state"] = {k: v.cpu().clone() for k, v in model_2017.state_dict().items()}

model_2017.load_state_dict(best_2017["state"])
ev = eval_groups_2017()
hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)

print("\n===== Best HM | Joint Update 2004 -> 2017 =====")
print(
    f"Acc={ev['acc_all']:.3f} | Updated={ev['acc_updated']:.3f} | None={ev['acc_none']:.3f} | "
    f"Transform={ev['acc_transform']:.3f} | Renewal={ev['acc_renewal']:.3f} | HM={hm:.3f}"
)

# %% [markdown]
# ## 14.13) 更新潜力 XGBoost（2004 -> 2017）

# %%
# 原始代码单元格索引：76
# ============================================================
# 14.13) 更新潜力 XGBoost（2004 -> 2017）
# Scope-limited version:
# - Research scope = LU_2004 and LU_2017 are both in six lineage classes
# - Label = Updated = Transform OR Renewal, only within valid_2004_2017
# - Out-of-scope cells are not used for training / evaluation
# ============================================================

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import pandas as pd
import os

UPDATE_THRESHOLD_2017 = 0.50

need = ["df_all_2017", "X_2017", "idx_tr_2017", "idx_te_2017", "DATA_DIR"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[14.13] Missing vars: {missing}")

X_np_2017 = X_2017.values.astype(np.float32)
y_upd_all_2017 = df_all_2017["updated_2004_2017"].values.astype(int)

scope_mask_2004_2017 = df_all_2017["valid_2004_2017"].values.astype(bool)

idx_tr2_2017 = np.array([i for i in idx_tr_2017 if scope_mask_2004_2017[i]], dtype=int)
idx_te2_2017 = np.array([i for i in idx_te_2017 if scope_mask_2004_2017[i]], dtype=int)

X_train_2017 = X_np_2017[idx_tr2_2017]
X_test_2017 = X_np_2017[idx_te2_2017]
y_train_2017 = y_upd_all_2017[idx_tr2_2017]
y_test_2017 = y_upd_all_2017[idx_te2_2017]

print("[14.13] Scope cells:", int(scope_mask_2004_2017.sum()), "/", len(df_all_2017))
print("[14.13] X_train_2017:", X_train_2017.shape, "| X_test_2017:", X_test_2017.shape)
print("[14.13] y_train pos-ratio:", float(y_train_2017.mean()) if len(y_train_2017) else None)

pos_ratio_2017 = float(y_train_2017.mean()) if len(y_train_2017) and y_train_2017.mean() > 0 else 0.1
w_pos_2017 = 0.5 / max(pos_ratio_2017, 1e-6)
w_neg_2017 = 0.5 / max(1 - pos_ratio_2017, 1e-6)
sample_weight_2017 = np.where(y_train_2017 == 1, w_pos_2017, w_neg_2017).astype(np.float32)

xgb_potential_2017 = XGBClassifier(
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

xgb_potential_2017.fit(
    X_train_2017,
    y_train_2017,
    sample_weight=sample_weight_2017,
    eval_set=[(X_train_2017, y_train_2017), (X_test_2017, y_test_2017)],
    verbose=False
)

y_prob_test_2017 = xgb_potential_2017.predict_proba(X_test_2017)[:, 1]
y_pred_test_2017 = (y_prob_test_2017 >= UPDATE_THRESHOLD_2017).astype(int)

acc_2017 = accuracy_score(y_test_2017, y_pred_test_2017)
auc_2017 = roc_auc_score(y_test_2017, y_prob_test_2017) if len(np.unique(y_test_2017)) > 1 else float("nan")

print("\n[14.13][更新潜力模型 | Scope: 六大 -> 六大 | LU+FAR/BCR] 测试集：")
print(f"Threshold={UPDATE_THRESHOLD_2017:.2f}")
print(f"Accuracy={acc_2017:.3f} | AUC={auc_2017:.3f}")
print(classification_report(y_test_2017, y_pred_test_2017, digits=3, zero_division=0))

update_prob_2017_full = xgb_potential_2017.predict_proba(X_np_2017)[:, 1].astype(np.float32)

pred_updated_gate_2004_2017 = np.zeros(len(df_all_2017), dtype=int)
pred_updated_gate_2004_2017[scope_mask_2004_2017] = (
    update_prob_2017_full[scope_mask_2004_2017] >= UPDATE_THRESHOLD_2017
).astype(int)

df_all_2017["scope_2004_2017"] = scope_mask_2004_2017.astype(int)
df_all_2017["pred_update_prob_2004_2017"] = update_prob_2017_full
df_all_2017["pred_updated_gate_2004_2017"] = pred_updated_gate_2004_2017

print("\n[14.13] Full-node predicted updated counts, scope-limited:")
print(pd.Series(pred_updated_gate_2004_2017).value_counts().sort_index())

print("\n[14.13] Scope counts:")
print(pd.Series(np.where(scope_mask_2004_2017, "scope", "out_of_scope")).value_counts())

CACHE_DIR_2017 = os.path.join(DATA_DIR, "Cache_2017")
os.makedirs(CACHE_DIR_2017, exist_ok=True)
potential_model_path_2017 = os.path.join(CACHE_DIR_2017, "xgb_potential_2017_scope_LU_BCR_FAR20.json")
xgb_potential_2017.save_model(potential_model_path_2017)
print("Saved:", potential_model_path_2017)

# %% [markdown]
# ## 14.14) GNN embedding h_2017 + build Z_2017 = [h||X]

# %%
# 原始代码单元格索引：78
# ============================================================
# 14.14) GNN embedding h_2017 + build Z_2017 = [h||X]
# Output:
#   Z_full_2017, Z_2017, feat_names_2017
# ============================================================

import numpy as np
import pandas as pd
import torch

need = ["model_2017", "data_2017", "X_2017", "cls_to_id_2017", "df_all_2017"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[14.14] Missing vars: {missing}")

model_2017.eval()
with torch.no_grad():
    logits_2017, bcr_2017, hh_2017, h_2017 = model_2017(
        data_2017.x,
        data_2017.edge_index,
        data_2017.edge_weight
    )

emb_2017 = h_2017.detach().cpu().numpy().astype(np.float32)

X_dedup_2017 = X_2017.copy()
X_dedup_2017.columns = X_dedup_2017.columns.map(str)
X_dedup_2017 = X_dedup_2017.loc[:, ~pd.Index(X_dedup_2017.columns).duplicated(keep="last")].copy()

Z_X_2017 = X_dedup_2017.values.astype(np.float32)
Z_full_2017 = np.hstack([emb_2017, Z_X_2017]).astype(np.float32)
Z_full_2017 = np.nan_to_num(Z_full_2017, nan=0.0, posinf=0.0, neginf=0.0)

# 兼容旧变量名
Z_2017 = Z_full_2017

emb_names_2017 = [f"emb_{i}" for i in range(emb_2017.shape[1])]
x_names_2017 = list(X_dedup_2017.columns)
feat_names_2017 = emb_names_2017 + x_names_2017

if len(set(feat_names_2017)) != len(feat_names_2017):
    seen = set()
    new_names = []
    for n in feat_names_2017:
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
    feat_names_2017 = new_names

train_mask_np_2017 = data_2017.train_mask.cpu().numpy()
test_mask_np_2017 = data_2017.test_mask.cpu().numpy()
y_all_2017 = data_2017.y_cls.cpu().numpy()

transform_np_2017 = df_all_2017["update_type_2004_2017"].values == "transform"

idx_transform_tr_2017 = np.where(train_mask_np_2017 & transform_np_2017)[0]
idx_transform_te_2017 = np.where(test_mask_np_2017 & transform_np_2017)[0]

Z_tr_2017 = Z_full_2017[train_mask_np_2017]
Z_te_2017 = Z_full_2017[test_mask_np_2017]
y_tr_2017 = y_all_2017[train_mask_np_2017]
y_te_2017 = y_all_2017[test_mask_np_2017]

print("[14.14] Z_full_2017:", Z_full_2017.shape)
print("[14.14] train transform:", len(idx_transform_tr_2017), "| test transform:", len(idx_transform_te_2017))

# %% [markdown]
# ## 14.15) Transform-only XGB head using Z_2017=[h||X]

# %%
# 原始代码单元格索引：80
# ============================================================
# 14.15) Transform-only XGB head using Z_2017=[h||X]
# - Only train/test on true transform cells
# - Task: among transform cells, predict target LU_2017 class
# ============================================================

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report

need = ["Z_full_2017", "data_2017", "df_all_2017", "cls_to_id_2017", "feat_names_2017"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[14.15] Missing vars: {missing}")

num_classes_2017 = len(cls_to_id_2017)
id_to_cls_2017 = {v: k for k, v in cls_to_id_2017.items()}

if len(idx_transform_tr_2017) == 0:
    raise RuntimeError("[14.15] No transform samples in train set. Cannot train transform-only classifier.")

Z_transform_tr_2017 = Z_full_2017[idx_transform_tr_2017].astype(np.float32, copy=False)
y_transform_tr_2017 = y_all_2017[idx_transform_tr_2017].astype(int, copy=False)

Z_transform_te_2017 = Z_full_2017[idx_transform_te_2017].astype(np.float32, copy=False)
y_transform_te_2017 = y_all_2017[idx_transform_te_2017].astype(int, copy=False)

cls_counts_2017 = np.bincount(y_transform_tr_2017, minlength=num_classes_2017).astype(np.float32)
cls_counts_2017 = np.where(cls_counts_2017 == 0, 1.0, cls_counts_2017)

cls_w_2017 = 1.0 / np.sqrt(cls_counts_2017)
cls_w_2017 = cls_w_2017 / cls_w_2017.mean()
w_transform_tr_2017 = cls_w_2017[y_transform_tr_2017].astype(np.float32)

dtr_transform_2017 = xgb.DMatrix(
    Z_transform_tr_2017,
    label=y_transform_tr_2017,
    weight=w_transform_tr_2017,
    feature_names=feat_names_2017
)

dte_transform_2017 = xgb.DMatrix(
    Z_transform_te_2017,
    label=y_transform_te_2017,
    feature_names=feat_names_2017
) if len(y_transform_te_2017) else None

params_transform_2017 = {
    "objective": "multi:softprob",
    "num_class": num_classes_2017,
    "max_depth": 5,
    "eta": 0.08,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "seed": 42,
}

evals_transform_2017 = [(dtr_transform_2017, "train_transform")]
if dte_transform_2017 is not None:
    evals_transform_2017.append((dte_transform_2017, "test_transform"))

clf2_booster_2017 = xgb.train(
    params_transform_2017,
    dtr_transform_2017,
    num_boost_round=300,
    evals=evals_transform_2017,
    verbose_eval=False
)

class TransformBoosterWrapper2017:
    def __init__(self, booster, feature_names=None):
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

clf2_skl_2017 = TransformBoosterWrapper2017(clf2_booster_2017, feature_names=feat_names_2017)
clf2_skl_upd_2017 = clf2_skl_2017
clf_transform_2017 = clf2_skl_2017

if len(idx_transform_te_2017) > 0:
    pred_transform_te_2017 = clf2_skl_2017.predict(Z_transform_te_2017)
    acc_transform_2017 = float((pred_transform_te_2017 == y_transform_te_2017).mean())

    print("[14.15 Transform-only] XGB(h+X)")
    print(f"Transform-only Accuracy={acc_transform_2017:.4f}")

    print(classification_report(
        y_transform_te_2017,
        pred_transform_te_2017,
        labels=list(range(num_classes_2017)),
        target_names=[id_to_cls_2017[i] for i in range(num_classes_2017)],
        digits=3,
        zero_division=0
    ))
else:
    print("[14.15] No transform samples in test set. Skip transform accuracy.")

# %% [markdown]
# ## 14.16) FAR + BCR regression heads trained on 2017

# %%
# 原始代码单元格索引：82
# ============================================================
# 14.16) FAR + BCR regression heads trained on 2017
# Output:
#   far_reg_2017, bcr_reg_2017
#   far_pred_2017_full, bcr_pred_2017_full
# ============================================================

from xgboost import XGBRegressor
import numpy as np

need = ["df_all_2017", "data_2017", "Z_full_2017"]
missing = [v for v in need if v not in globals()]
if missing:
    raise RuntimeError(f"[14.16] Missing required variables: {missing}")

assert "FAR_2017" in df_all_2017.columns
assert "BCR_2017" in df_all_2017.columns

train_mask_np_2017 = data_2017.train_mask.cpu().numpy()
test_mask_np_2017 = data_2017.test_mask.cpu().numpy()

Z_tr_full_2017 = Z_full_2017[train_mask_np_2017]
Z_te_full_2017 = Z_full_2017[test_mask_np_2017]

upd_np_2017 = data_2017.updated.cpu().numpy()

w_tr_reg_2017 = np.ones(int(train_mask_np_2017.sum()), dtype=np.float32)
w_tr_reg_2017[upd_np_2017[train_mask_np_2017] == 1] = 2.0

# FAR
y_far_all_2017 = df_all_2017["FAR_2017"].values.astype(np.float32)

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

far_reg_2017.fit(
    Z_tr_full_2017,
    y_far_all_2017[train_mask_np_2017],
    sample_weight=w_tr_reg_2017
)

far_pred_2017_full = far_reg_2017.predict(Z_full_2017).astype(np.float32)
far_pred_2017_full = np.clip(far_pred_2017_full, 0.0, None)

pred_far_te_2017 = far_reg_2017.predict(Z_te_full_2017).astype(np.float32)
mse_far_2017 = float(np.mean((pred_far_te_2017 - y_far_all_2017[test_mask_np_2017]) ** 2))
mae_far_2017 = float(np.mean(np.abs(pred_far_te_2017 - y_far_all_2017[test_mask_np_2017])))

# BCR
y_bcr_all_2017 = df_all_2017["BCR_2017"].values.astype(np.float32)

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

bcr_reg_2017.fit(
    Z_tr_full_2017,
    y_bcr_all_2017[train_mask_np_2017],
    sample_weight=w_tr_reg_2017
)

bcr_pred_2017_full = bcr_reg_2017.predict(Z_full_2017).astype(np.float32)
bcr_pred_2017_full = np.clip(bcr_pred_2017_full, 0.0, 1.0)

pred_bcr_te_2017 = bcr_reg_2017.predict(Z_te_full_2017).astype(np.float32)
mse_bcr_2017 = float(np.mean((pred_bcr_te_2017 - y_bcr_all_2017[test_mask_np_2017]) ** 2))
mae_bcr_2017 = float(np.mean(np.abs(pred_bcr_te_2017 - y_bcr_all_2017[test_mask_np_2017])))

print(f"[FAR-2017 head] Test MSE={mse_far_2017:.4f} | MAE={mae_far_2017:.4f}")
print(f"[BCR-2017 head] Test MSE={mse_bcr_2017:.4f} | MAE={mae_bcr_2017:.4f}")
print("[FAR range]:", float(far_pred_2017_full.min()), float(far_pred_2017_full.max()))
print("[BCR range]:", float(bcr_pred_2017_full.min()), float(bcr_pred_2017_full.max()))

# %% [markdown]
# ## 14.17) Full evaluation under revised two-line logic, scope-limited

# %%
# 原始代码单元格索引：84
# ============================================================
# 14.17) Full evaluation under revised two-line logic, scope-limited
# 2004 -> 2017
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
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score
)

UPDATE_THRESHOLD_2017 = globals().get("UPDATE_THRESHOLD_2017", 0.50)
UPDATE_TAU_2017 = globals().get("UPDATE_TAU_2017", 0.20)

need_vars = [
    "xgb_potential_2017",
    "X_np_2017",
    "Z_full_2017",
    "clf2_skl_2017",
    "far_pred_2017_full",
    "bcr_pred_2017_full",
    "df_all_2017",
    "data_2017",
    "cls_to_id_2017"
]

missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[14.17] Missing required variables: {missing}")

id_to_cls_2017 = {v: k for k, v in cls_to_id_2017.items()}

scope_mask_2004_2017 = df_all_2017["valid_2004_2017"].values.astype(bool)
df_all_2017["scope_2004_2017"] = scope_mask_2004_2017.astype(int)

# ---------- True labels ----------
y_true_all_2017 = data_2017.y_cls.cpu().numpy().astype(int)

true_update_type_all_2017 = np.array(["out_of_scope"] * len(df_all_2017), dtype=object)
true_update_type_all_2017[scope_mask_2004_2017] = (
    df_all_2017.loc[scope_mask_2004_2017, "update_type_2004_2017"]
    .astype(str)
    .values
)

true_updated_any_all_2017 = np.isin(
    true_update_type_all_2017,
    ["transform", "renewal"]
).astype(int)

# ---------- Base LU ----------
base_lu_2004 = df_all_2017["LU_2004"].astype(str).values
base_id_2004 = (
    df_all_2017["LU_2004"]
    .map(lambda x: cls_to_id_2017.get(x, -1))
    .astype(int)
    .values
)

# ---------- 1) Predict Updated ----------
update_prob_2017_full = xgb_potential_2017.predict_proba(X_np_2017)[:, 1].astype(np.float32)

pred_updated_gate_2004_2017 = np.zeros(len(df_all_2017), dtype=int)
pred_updated_gate_2004_2017[scope_mask_2004_2017] = (
    update_prob_2017_full[scope_mask_2004_2017] >= UPDATE_THRESHOLD_2017
).astype(int)

# ---------- 2) Predict LU for predicted-updated cells ----------
pred_lu_id_2017 = base_id_2004.copy()

mask_gate_updated_2017 = pred_updated_gate_2004_2017.astype(bool)
mask_predict_lu_2017 = scope_mask_2004_2017 & mask_gate_updated_2017

if mask_predict_lu_2017.sum() > 0:
    pred_lu_id_2017[mask_predict_lu_2017] = (
        clf2_skl_2017.predict(Z_full_2017[mask_predict_lu_2017]).astype(int)
    )

pred_lu_cls_2017 = np.array([
    id_to_cls_2017.get(int(i), "缺失") if int(i) >= 0 else "缺失"
    for i in pred_lu_id_2017
], dtype=object)

# ---------- 3) Predict FAR/BCR change ----------
far_base_2004 = df_all_2017["FAR_2004"].values.astype(np.float32)
bcr_base_2004 = df_all_2017["BCR_2004"].values.astype(np.float32)

pred_far_2017 = np.clip(far_pred_2017_full.astype(np.float32), 0.0, None)
pred_bcr_2017 = np.clip(bcr_pred_2017_full.astype(np.float32), 0.0, 1.0)

pred_far_ratio_2004_2017 = (
    np.abs(pred_far_2017 - far_base_2004)
    / (np.abs(far_base_2004) + 1e-6)
)

pred_bcr_ratio_2004_2017 = (
    np.abs(pred_bcr_2017 - bcr_base_2004)
    / (np.abs(bcr_base_2004) + 1e-6)
)

pred_intensity_changed_2004_2017 = (
    (pred_far_ratio_2004_2017 >= UPDATE_TAU_2017)
    | (pred_bcr_ratio_2004_2017 >= UPDATE_TAU_2017)
)

# ---------- 4) Derive predicted update type ----------
valid_lu_pred_2017 = (base_id_2004 >= 0) & (pred_lu_id_2017 >= 0)
pred_lu_changed_2004_2017 = valid_lu_pred_2017 & (pred_lu_id_2017 != base_id_2004)

pred_update_type_2004_2017 = np.array(["out_of_scope"] * len(df_all_2017), dtype=object)
pred_update_type_2004_2017[scope_mask_2004_2017] = "none"

pred_update_type_2004_2017[
    scope_mask_2004_2017
    & mask_gate_updated_2017
    & pred_lu_changed_2004_2017
] = "transform"

pred_update_type_2004_2017[
    scope_mask_2004_2017
    & mask_gate_updated_2017
    & (~pred_lu_changed_2004_2017)
    & pred_intensity_changed_2004_2017
] = "renewal"

pred_updated_final_2004_2017 = np.isin(
    pred_update_type_2004_2017,
    ["transform", "renewal"]
).astype(int)

gate_positive_but_final_none_2017 = int((
    scope_mask_2004_2017
    & (pred_updated_gate_2004_2017 == 1)
    & (pred_updated_final_2004_2017 == 0)
).sum())

# ---------- 5) Build output table ----------
pred_df_2017 = pd.DataFrame({
    "cell_id": df_all_2017["cell_id"].values,

    "scope_2004_2017": scope_mask_2004_2017.astype(int),

    "pred_update_prob_2004_2017": update_prob_2017_full,
    "pred_updated_gate_2004_2017": pred_updated_gate_2004_2017,
    "pred_updated_final_2004_2017": pred_updated_final_2004_2017,
    "pred_update_type_2004_2017": pred_update_type_2004_2017,

    "true_updated_2004_2017": true_updated_any_all_2017,
    "true_update_type_2004_2017": true_update_type_all_2017,

    "base_LU_2004": base_lu_2004,
    "pred_LU_2017": pred_lu_cls_2017,
    "pred_LU_2017_id": pred_lu_id_2017.astype(int),

    "pred_FAR_2017": pred_far_2017.astype(np.float32),
    "pred_BCR_2017": pred_bcr_2017.astype(np.float32),
    "pred_far_ratio_2004_2017": pred_far_ratio_2004_2017.astype(np.float32),
    "pred_bcr_ratio_2004_2017": pred_bcr_ratio_2004_2017.astype(np.float32),
    "pred_intensity_changed_2004_2017": pred_intensity_changed_2004_2017.astype(int),

    "true_far_ratio_2004_2017": df_all_2017["far_ratio_2004_2017"].values.astype(np.float32),
    "true_bcr_ratio_2004_2017": df_all_2017["bcr_ratio_2004_2017"].values.astype(np.float32),
})

# 兼容旧变量名
pred_df_all_2017 = pred_df_2017.copy()

df_all_2017["pred_update_prob_2004_2017"] = update_prob_2017_full
df_all_2017["pred_updated_gate_2004_2017"] = pred_updated_gate_2004_2017
df_all_2017["pred_updated_final_2004_2017"] = pred_updated_final_2004_2017
df_all_2017["pred_update_type_2004_2017"] = pred_update_type_2004_2017
df_all_2017["pred_LU_2017"] = pred_lu_cls_2017
df_all_2017["pred_LU_2017_id"] = pred_lu_id_2017.astype(int)
df_all_2017["pred_far_ratio_2004_2017"] = pred_far_ratio_2004_2017.astype(np.float32)
df_all_2017["pred_bcr_ratio_2004_2017"] = pred_bcr_ratio_2004_2017.astype(np.float32)

# ---------- 6) Test-set evaluation, scope only ----------
test_mask_np_2017 = data_2017.test_mask.cpu().numpy()
idx_te_eval_2017 = np.where(test_mask_np_2017 & scope_mask_2004_2017)[0]

y_true_te_2017 = y_true_all_2017[idx_te_eval_2017]
y_pred_te_2017 = pred_lu_id_2017[idx_te_eval_2017]

valid_eval_2017 = (y_true_te_2017 >= 0) & (y_pred_te_2017 >= 0)
idx_te_valid_2017 = idx_te_eval_2017[valid_eval_2017]
y_true_te_2017 = y_true_te_2017[valid_eval_2017]
y_pred_te_2017 = y_pred_te_2017[valid_eval_2017]

true_type_te_2017 = true_update_type_all_2017[idx_te_valid_2017]
pred_type_te_2017 = pred_update_type_2004_2017[idx_te_valid_2017]

true_updated_te_2017 = np.isin(true_type_te_2017, ["transform", "renewal"]).astype(int)
pred_updated_gate_te_2017 = pred_updated_gate_2004_2017[idx_te_valid_2017].astype(int)
pred_updated_final_te_2017 = np.isin(pred_type_te_2017, ["transform", "renewal"]).astype(int)

acc_lu_all_2017 = float((y_true_te_2017 == y_pred_te_2017).mean()) if len(y_true_te_2017) else np.nan

mask_true_transform_2017 = true_type_te_2017 == "transform"
mask_true_renewal_2017 = true_type_te_2017 == "renewal"
mask_true_none_2017 = true_type_te_2017 == "none"

acc_lu_transform_2017 = (
    float((y_true_te_2017[mask_true_transform_2017] == y_pred_te_2017[mask_true_transform_2017]).mean())
    if mask_true_transform_2017.sum() > 0 else np.nan
)

acc_lu_renewal_2017 = (
    float((y_true_te_2017[mask_true_renewal_2017] == y_pred_te_2017[mask_true_renewal_2017]).mean())
    if mask_true_renewal_2017.sum() > 0 else np.nan
)

acc_lu_none_2017 = (
    float((y_true_te_2017[mask_true_none_2017] == y_pred_te_2017[mask_true_none_2017]).mean())
    if mask_true_none_2017.sum() > 0 else np.nan
)

acc_updated_gate_2017 = (
    accuracy_score(true_updated_te_2017, pred_updated_gate_te_2017)
    if len(true_updated_te_2017) else np.nan
)

acc_updated_final_2017 = (
    accuracy_score(true_updated_te_2017, pred_updated_final_te_2017)
    if len(true_updated_te_2017) else np.nan
)

labels_update_type = ["none", "transform", "renewal"]

report_update_type_2017 = classification_report(
    true_type_te_2017,
    pred_type_te_2017,
    labels=labels_update_type,
    target_names=["None", "Transform", "Renewal"],
    digits=4,
    zero_division=0
)

cm_update_type_2017 = pd.DataFrame(
    confusion_matrix(true_type_te_2017, pred_type_te_2017, labels=labels_update_type),
    index=[f"True_{x}" for x in labels_update_type],
    columns=[f"Pred_{x}" for x in labels_update_type],
)

prec, rec, f1, sup = precision_recall_fscore_support(
    true_type_te_2017,
    pred_type_te_2017,
    labels=labels_update_type,
    zero_division=0
)

metric_by_type_2017 = pd.DataFrame({
    "type": labels_update_type,
    "precision": prec,
    "recall": rec,
    "f1": f1,
    "support": sup,
})

print("===== Suzhou 2004 -> 2017 | Revised Two-line Update Evaluation | Scope: 六大 -> 六大 =====")
print(f"Scope cells             = {int(scope_mask_2004_2017.sum())} / {len(df_all_2017)}")
print(f"Update threshold        = {UPDATE_THRESHOLD_2017:.2f}")
print(f"FAR/BCR change threshold= {UPDATE_TAU_2017:.2f}")

print("\n[LU prediction accuracy, scope test only]")
print(f"Overall LU Acc                  = {acc_lu_all_2017:.4f}")
print(f"Transform target-LU Acc          = {acc_lu_transform_2017:.4f}")
print(f"Renewal LU-inheritance Acc       = {acc_lu_renewal_2017:.4f}  <-- 仅作参考，不作为 Renewal 模型准确率")
print(f"Non-updated LU-inheritance Acc   = {acc_lu_none_2017:.4f}  <-- 仅作参考")

print("\n[Updated detection, scope test only]")
print(f"Potential-gate Updated Acc       = {acc_updated_gate_2017:.4f}")
print(f"Final-rule Updated Acc           = {acc_updated_final_2017:.4f}")
print(f"Gate positive but final none     = {gate_positive_but_final_none_2017}")

print("\n[Update type classification: None / Transform / Renewal, scope test only]")
print(report_update_type_2017)
print(cm_update_type_2017)

print("\n[Metric by update type]")
print(metric_by_type_2017)

print("\n[Test counts: true type]")
print(pd.Series(true_type_te_2017).value_counts())

print("\n[Test counts: predicted type]")
print(pd.Series(pred_type_te_2017).value_counts())

print("\n[Full-node predicted type counts, with out_of_scope]")
print(pd.Series(pred_update_type_2004_2017).value_counts())

print("\npred_df_2017:", pred_df_2017.shape)

# %% [markdown]
# ## 14.18) Scope-limited revised two-line visualization for Suzhou 2004 -> 2017

# %%
# 原始代码单元格索引：86
# ============================================================
# 14.18) Scope-limited revised two-line visualization for Suzhou 2004 -> 2017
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

# ---------- Pick existing variables ----------
if "pred_df_full_2017" in globals():
    pred_vis_2017 = pred_df_full_2017.copy()
elif "pred_df_all_2017" in globals():
    pred_vis_2017 = pred_df_all_2017.copy()
elif "pred_df_2017" in globals():
    pred_vis_2017 = pred_df_2017.copy()
else:
    raise RuntimeError("Missing pred_df_full_2017 / pred_df_all_2017 / pred_df_2017. Please run revised Section 14.17 first.")

if "grid_clipped_2017" in globals():
    grid_vis_2017 = grid_clipped_2017.copy()
elif "grid_clipped" in globals():
    grid_vis_2017 = grid_clipped.copy()
else:
    raise RuntimeError("Missing grid_clipped_2017 / grid_clipped.")

need_vars = ["df_all_2017", "pred_vis_2017", "grid_vis_2017"]
missing = [v for v in need_vars if v not in globals() and v not in locals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}")

# ---------- Plot helper ----------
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

# ---------- Assemble visualization GeoDataFrame ----------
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

base_cols_2017 = [c for c in base_cols_2017 if c in df_all_2017.columns]

gdf_map_2017 = (
    grid_vis_2017[["cell_id", "geometry"]]
    .merge(df_all_2017[base_cols_2017], on="cell_id", how="left")
    .merge(pred_vis_2017, on="cell_id", how="left", suffixes=("", "_predtbl"))
)

# ---------- Clean possible duplicate columns ----------
for c in list(gdf_map_2017.columns):
    if c.endswith("_predtbl"):
        base_c = c.replace("_predtbl", "")
        if base_c not in gdf_map_2017.columns:
            gdf_map_2017[base_c] = gdf_map_2017[c]
        else:
            gdf_map_2017[base_c] = gdf_map_2017[base_c].combine_first(gdf_map_2017[c])
        gdf_map_2017 = gdf_map_2017.drop(columns=[c])

# ---------- Required columns ----------
if "scope_2004_2017" not in gdf_map_2017.columns:
    if "is_scope_2004_2017" in gdf_map_2017.columns:
        gdf_map_2017["scope_2004_2017"] = gdf_map_2017["is_scope_2004_2017"].astype(int)
    else:
        gdf_map_2017["scope_2004_2017"] = (
            gdf_map_2017["LU_2004"].isin(SIX_CN_2017)
            & gdf_map_2017["LU_2017"].isin(SIX_CN_2017)
        ).astype(int)

gdf_map_2017["scope_2004_2017"] = gdf_map_2017["scope_2004_2017"].fillna(0).astype(int)
gdf_map_2017["is_scope_2004_2017"] = gdf_map_2017["scope_2004_2017"].astype(bool)

if "true_update_type_2004_2017" not in gdf_map_2017.columns:
    if "update_type_2004_2017" in gdf_map_2017.columns:
        gdf_map_2017["true_update_type_2004_2017"] = gdf_map_2017["update_type_2004_2017"]
    else:
        gdf_map_2017["true_update_type_2004_2017"] = "out_of_scope"

if "pred_update_type_2004_2017" not in gdf_map_2017.columns:
    raise RuntimeError("Missing pred_update_type_2004_2017. Please run revised Section 14.17 first.")

gdf_map_2017["true_update_type_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].fillna("out_of_scope")
gdf_map_2017["pred_update_type_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].fillna("out_of_scope")

if "RAW_VIS_2004" not in gdf_map_2017.columns:
    gdf_map_2017["RAW_VIS_2004"] = gdf_map_2017["LU_2004"].fillna("缺失").astype(str)

if "OBS_2017" not in gdf_map_2017.columns:
    gdf_map_2017["OBS_2017"] = gdf_map_2017["LU_2017"].fillna("缺失").astype(str)

if "pred_LU_2017" not in gdf_map_2017.columns:
    if "pred_lu_2017" in gdf_map_2017.columns:
        gdf_map_2017["pred_LU_2017"] = gdf_map_2017["pred_lu_2017"]
    else:
        gdf_map_2017["pred_LU_2017"] = gdf_map_2017["RAW_VIS_2004"]

if "pred_FAR_2017" not in gdf_map_2017.columns:
    if "far_pred_2017_full" in globals():
        far_tbl_2017 = pd.DataFrame({
            "cell_id": df_all_2017["cell_id"].values,
            "pred_FAR_2017": far_pred_2017_full
        })
        gdf_map_2017 = gdf_map_2017.merge(far_tbl_2017, on="cell_id", how="left")
    else:
        raise RuntimeError("Missing pred_FAR_2017 / far_pred_2017_full.")

if "pred_BCR_2017" not in gdf_map_2017.columns:
    if "bcr_pred_2017_full" in globals():
        bcr_tbl_2017 = pd.DataFrame({
            "cell_id": df_all_2017["cell_id"].values,
            "pred_BCR_2017": bcr_pred_2017_full
        })
        gdf_map_2017 = gdf_map_2017.merge(bcr_tbl_2017, on="cell_id", how="left")
    else:
        raise RuntimeError("Missing pred_BCR_2017 / bcr_pred_2017_full.")

# ---------- Ratio columns ----------
if "far_ratio_2004_2017" not in gdf_map_2017.columns:
    gdf_map_2017["far_ratio_2004_2017"] = (
        np.abs(gdf_map_2017["FAR_2017"].astype(float) - gdf_map_2017["FAR_2004"].astype(float))
        / (np.abs(gdf_map_2017["FAR_2004"].astype(float)) + 1e-6)
    )

if "bcr_ratio_2004_2017" not in gdf_map_2017.columns:
    gdf_map_2017["bcr_ratio_2004_2017"] = (
        np.abs(gdf_map_2017["BCR_2017"].astype(float) - gdf_map_2017["BCR_2004"].astype(float))
        / (np.abs(gdf_map_2017["BCR_2004"].astype(float)) + 1e-6)
    )

if "pred_far_ratio_2004_2017" not in gdf_map_2017.columns:
    gdf_map_2017["pred_far_ratio_2004_2017"] = (
        np.abs(gdf_map_2017["pred_FAR_2017"].astype(float) - gdf_map_2017["FAR_2004"].astype(float))
        / (np.abs(gdf_map_2017["FAR_2004"].astype(float)) + 1e-6)
    )

if "pred_bcr_ratio_2004_2017" not in gdf_map_2017.columns:
    gdf_map_2017["pred_bcr_ratio_2004_2017"] = (
        np.abs(gdf_map_2017["pred_BCR_2017"].astype(float) - gdf_map_2017["BCR_2004"].astype(float))
        / (np.abs(gdf_map_2017["BCR_2004"].astype(float)) + 1e-6)
    )

gdf_map_2017["true_far_ratio_2004_2017"] = gdf_map_2017["far_ratio_2004_2017"]
gdf_map_2017["true_bcr_ratio_2004_2017"] = gdf_map_2017["bcr_ratio_2004_2017"]

# ---------- Flags ----------
gdf_map_2017["is_pred_transform_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].eq("transform")
gdf_map_2017["is_pred_renewal_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].eq("renewal")
gdf_map_2017["is_pred_updated_any_2004_2017"] = gdf_map_2017["pred_update_type_2004_2017"].isin(["transform", "renewal"])

gdf_map_2017["is_true_transform_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].eq("transform")
gdf_map_2017["is_true_renewal_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].eq("renewal")
gdf_map_2017["is_true_updated_any_2004_2017"] = gdf_map_2017["true_update_type_2004_2017"].isin(["transform", "renewal"])

gdf_map_2017["final_LU_2017_map"] = gdf_map_2017["RAW_VIS_2004"].astype(str)
gdf_map_2017.loc[gdf_map_2017["is_pred_transform_2004_2017"], "final_LU_2017_map"] = (
    gdf_map_2017.loc[gdf_map_2017["is_pred_transform_2004_2017"], "pred_LU_2017"].astype(str)
)

gdf_map_2017["plot_color_full_lu"] = gdf_map_2017["final_LU_2017_map"].map(lambda k: COLORS_CN_2017.get(k, FALLBACK))
gdf_map_2017.loc[~gdf_map_2017["is_scope_2004_2017"], "plot_color_full_lu"] = OUT_SCOPE_GREY

# 兼容后续 SHAP / 成本收益
full_gdf_2017 = gdf_map_2017.copy()

# ============================================================
# Maps A-G
# ============================================================

# ---------- Map A: Predicted Transform-only LU ----------
plotA_2017 = gdf_map_2017.copy()
plotA_2017["plot_color"] = OUT_SCOPE_GREY
plotA_2017.loc[plotA_2017["is_scope_2004_2017"], "plot_color"] = GREY
plotA_2017.loc[plotA_2017["is_pred_transform_2004_2017"], "plot_color"] = (
    plotA_2017.loc[plotA_2017["is_pred_transform_2004_2017"], "pred_LU_2017"].map(lambda k: COLORS_CN_2017.get(k, FALLBACK))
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
plotE_2017["plot_color_update_type"] = plotE_2017["pred_update_type_2004_2017"].map(lambda k: UPDATE_TYPE_COLORS_2017.get(k, OUT_SCOPE_GREY))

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

# ============================================================
# Maps H-I: FAR/BCR intensity-change correctness
# ============================================================

INTENSITY_TAU_2017 = globals().get("UPDATE_TAU_2017", globals().get("UPDATE_TAU", 0.20))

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

plotI_2017.loc[scope_mask_2017, "far_ratio_abs_error_2004_2017"] = np.abs(
    pred_far_ratio_2017[scope_mask_2017] - true_far_ratio_2017[scope_mask_2017]
)

plotI_2017.loc[scope_mask_2017, "bcr_ratio_abs_error_2004_2017"] = np.abs(
    pred_bcr_ratio_2017[scope_mask_2017] - true_bcr_ratio_2017[scope_mask_2017]
)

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

# ---------- Map H: Correct / wrong ----------
intensity_correct_2017 = np.zeros(len(plotI_2017), dtype=bool)
intensity_correct_2017[scope_mask_2017] = (
    y_true_int_2017 == y_pred_int_2017
)

plotI_2017["intensity_correct_2004_2017"] = pd.Series(pd.NA, index=plotI_2017.index, dtype="boolean")
plotI_2017.loc[scope_mask_2017, "intensity_correct_2004_2017"] = intensity_correct_2017[scope_mask_2017]

plotI_2017["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2017.loc[scope_mask_2017, "plot_color_intensity_correct"] = GREY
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

# ---------- Map I: Error type ----------
plotI_2017["intensity_error_type_2004_2017"] = "out_of_scope"

plotI_2017.loc[
    scope_mask_2017 & (~true_intensity_change_2017) & (~pred_intensity_change_2017),
    "intensity_error_type_2004_2017"
] = "true_negative"

plotI_2017.loc[
    scope_mask_2017 & (~true_intensity_change_2017) & (pred_intensity_change_2017),
    "intensity_error_type_2004_2017"
] = "false_positive"

plotI_2017.loc[
    scope_mask_2017 & (true_intensity_change_2017) & (~pred_intensity_change_2017),
    "intensity_error_type_2004_2017"
] = "false_negative"

plotI_2017.loc[
    scope_mask_2017 & (true_intensity_change_2017) & (pred_intensity_change_2017),
    "intensity_error_type_2004_2017"
] = "true_positive"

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

# ============================================================
# Stats + export
# ============================================================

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

n_pred_transform = int((scope_gdf_2017["pred_update_type_2004_2017"] == "transform").sum())
n_pred_renewal = int((scope_gdf_2017["pred_update_type_2004_2017"] == "renewal").sum())
n_pred_none = int((scope_gdf_2017["pred_update_type_2004_2017"] == "none").sum())

n_true_transform = int((scope_gdf_2017["true_update_type_2004_2017"] == "transform").sum())
n_true_renewal = int((scope_gdf_2017["true_update_type_2004_2017"] == "renewal").sum())
n_true_none = int((scope_gdf_2017["true_update_type_2004_2017"] == "none").sum())

n_true_transform_correct = int((mask_true_transform_2017 & correct_transform_lu_2017).sum())
acc_true_transform_lu = n_true_transform_correct / n_true_transform if n_true_transform > 0 else np.nan

print("\n===== Scope-limited revised two-line 2017 map stats =====")
print("Scope cells:", int(gdf_map_2017["is_scope_2004_2017"].sum()))
print("Out-of-scope cells:", int((~gdf_map_2017["is_scope_2004_2017"]).sum()))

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
print(report_df_2017)

print("\n[Update type confusion matrix: scope only]")
print(cm_df_2017)

print("\nFinal LU top, scope only:")
print(scope_gdf_2017["final_LU_2017_map"].value_counts().head(20))

print("\nAll predicted update type counts, including out_of_scope:")
print(gdf_map_2017["pred_update_type_2004_2017"].value_counts())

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
# ## 14.19) SHAP analysis (Transform-only, Test set)

# %%
# 原始代码单元格索引：88
# ============================================================
# 14.19) SHAP analysis (Transform-only, Test set)
# - classifier: clf2_skl_upd_2017
# - samples: true transform cells in test set
# - emb_* excluded from visualization
# - output path: DATA_DIR / Exports_2017 / revised_two_line_2017_scope / SHAP_transform_only
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

EXPORT_DIR_SHAP_2017 = os.path.join(
    DATA_DIR,
    "Exports_2017",
    "revised_two_line_2017_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_SHAP_2017, exist_ok=True)

need_vars = [
    "df_all_2017",
    "data_2017",
    "Z_full_2017",
    "feat_names_2017",
    "cls_to_id_2017",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables for SHAP: {missing}")

if "clf2_skl_upd_2017" not in globals():
    if "clf2_skl_2017" in globals():
        clf2_skl_upd_2017 = clf2_skl_2017
    else:
        raise RuntimeError("Missing Transform-only classifier: clf2_skl_upd_2017 / clf2_skl_2017")

if "num_classes_2017" not in globals():
    num_classes_2017 = len(cls_to_id_2017)

test_mask_np_2017 = data_2017.test_mask.cpu().numpy()
transform_test_2017 = (
    df_all_2017["update_type_2004_2017"].values[test_mask_np_2017] == "transform"
)

Z_te_all_2017 = Z_full_2017[test_mask_np_2017]
y_te_all_2017 = data_2017.y_cls.cpu().numpy()[test_mask_np_2017]

Z_te_upd_full_2017 = Z_te_all_2017[transform_test_2017]
y_te_upd_2017 = y_te_all_2017[transform_test_2017]

if len(Z_te_upd_full_2017) == 0:
    print("[Skip] No transform samples in test set.")
else:
    id_to_cls_2017 = {v: k for k, v in cls_to_id_2017.items()}
    CN2EN_CLASS = {
        "居住类": "Residential",
        "商业类": "Commercial",
        "公服设施类": "Public Services",
        "公共空间类": "Public Space",
        "基础设施类": "Infrastructure",
        "工业类": "Industrial",
        "缺失": "Missing",
    }
    class_names_en_2017 = [
        CN2EN_CLASS.get(id_to_cls_2017[i], id_to_cls_2017[i])
        for i in range(num_classes_2017)
    ]

    y_pred_upd_2017 = clf2_skl_upd_2017.predict(Z_te_upd_full_2017)

    report_df_2017 = pd.DataFrame(
        classification_report(
            y_te_upd_2017,
            y_pred_upd_2017,
            labels=list(range(num_classes_2017)),
            target_names=class_names_en_2017,
            output_dict=True,
            zero_division=0
        )
    ).transpose()
    report_df_2017.to_csv(
        os.path.join(EXPORT_DIR_SHAP_2017, "transform_only_classification_report_EN.csv"),
        encoding="utf-8-sig"
    )

    cm_2017 = confusion_matrix(
        y_te_upd_2017,
        y_pred_upd_2017,
        labels=list(range(num_classes_2017))
    )
    pd.DataFrame(
        cm_2017,
        index=[f"True_{c}" for c in class_names_en_2017],
        columns=[f"Pred_{c}" for c in class_names_en_2017],
    ).to_csv(
        os.path.join(EXPORT_DIR_SHAP_2017, "transform_only_confusion_matrix_EN.csv"),
        encoding="utf-8-sig"
    )

    def pred_contribs_2017(Zmat):
        d = xgb.DMatrix(Zmat, feature_names=feat_names_2017)
        return clf2_skl_upd_2017.get_booster().predict(d, pred_contribs=True)

    def normalize_multiclass_contribs_2017(contribs, n_features_total, n_classes):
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

    x_idx_2017 = [i for i, n in enumerate(feat_names_2017) if not n.startswith("emb_")]
    Z_te_upd_2017 = Z_te_upd_full_2017[:, x_idx_2017]
    x_feat_names_2017 = [feat_names_2017[i] for i in x_idx_2017]

    def feature_name_en_2017(n):
        if n.startswith("LU"):
            year, cls = n.split("_", 1)
            return f"{year} land-use = {CN2EN_CLASS.get(cls, cls)}"
        if n.startswith("nbr") and "_cnt_" in n:
            year, rest = n.split("_cnt_", 1)
            return f"{year} neighbors ({CN2EN_CLASS.get(rest, rest)})"
        return n

    x_feat_names_en_2017 = [
        feature_name_en_2017(n)
        for n in x_feat_names_2017
    ]

    contribs_full_2017 = pred_contribs_2017(Z_te_upd_full_2017)
    shap_full_2017 = normalize_multiclass_contribs_2017(
        contribs_full_2017,
        n_features_total=len(feat_names_2017),
        n_classes=num_classes_2017
    )
    shap_x_2017 = shap_full_2017[:, x_idx_2017, :]

    # Save SHAP input sample table
    shap_sample_df_2017 = pd.DataFrame({
        "cell_id": df_all_2017.loc[test_mask_np_2017].loc[transform_test_2017, "cell_id"].values,
        "LU_2004": df_all_2017.loc[test_mask_np_2017].loc[transform_test_2017, "LU_2004"].values,
        "LU_2017": df_all_2017.loc[test_mask_np_2017].loc[transform_test_2017, "LU_2017"].values,
        "true_y_id": y_te_upd_2017,
        "pred_y_id": y_pred_upd_2017,
        "true_y_name": [class_names_en_2017[i] for i in y_te_upd_2017],
        "pred_y_name": [class_names_en_2017[i] for i in y_pred_upd_2017],
    })
    shap_sample_df_2017.to_csv(
        os.path.join(EXPORT_DIR_SHAP_2017, "transform_only_shap_samples.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # Save per-class SHAP beeswarm plots, with emb_* removed
    for c in range(num_classes_2017):
        shap.summary_plot(
            shap_x_2017[:, :, c],
            Z_te_upd_2017,
            feature_names=x_feat_names_en_2017,
            show=False,
            max_display=25,
            plot_size=(12, 6)
        )
        plt.title(f"SHAP Beeswarm — Transform-only — {class_names_en_2017[c]}", fontsize=13)
        plt.tight_layout()
        safe_name = class_names_en_2017[c].replace("/", "_").replace(" ", "_")
        plt.savefig(
            os.path.join(EXPORT_DIR_SHAP_2017, f"shap_beeswarm_transform_only_{safe_name}.png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    # Save feature importance table, matching the emb-removed visualization space
    importance_records_2017 = []
    for c in range(num_classes_2017):
        mean_abs = np.abs(shap_x_2017[:, :, c]).mean(axis=0)
        imp = pd.DataFrame({
            "class_id": c,
            "class_name": class_names_en_2017[c],
            "feature": x_feat_names_en_2017,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False)
        importance_records_2017.append(imp)

        safe_name = class_names_en_2017[c].replace("/", "_").replace(" ", "_")
        imp.to_csv(
            os.path.join(EXPORT_DIR_SHAP_2017, f"shap_importance_transform_only_{safe_name}.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    importance_all_2017 = pd.concat(importance_records_2017, axis=0, ignore_index=True)
    importance_all_2017.to_csv(
        os.path.join(EXPORT_DIR_SHAP_2017, "shap_importance_transform_only_all_classes.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("Step 14.19 completed: Transform-only SHAP (English, emb removed)")
    print("Output:", EXPORT_DIR_SHAP_2017)

# %% [markdown]
# ## 14.20 成本收益

# %%
# 原始代码单元格索引：90
# ============================================================
# 14.20) Cost-benefit evaluation for Suzhou 2004 -> 2017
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
    "EXPORT_DIR_2017",
    os.path.join(DATA_DIR, "Exports_2017", "revised_two_line_2017_scope")
)
os.makedirs(EXPORT_DIR_CB_2017, exist_ok=True)

need_vars = ["full_gdf_2017", "df_all_2017"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"Missing required variables: {missing}. Please run revised Section 14.18 first.")

if "pred_update_type_2004_2017" not in full_gdf_2017.columns:
    raise RuntimeError("full_gdf_2017 does not contain pred_update_type_2004_2017. Please run revised Section 14.18.")

if "scope_2004_2017" not in full_gdf_2017.columns and "is_scope_2004_2017" not in full_gdf_2017.columns:
    raise RuntimeError("full_gdf_2017 does not contain scope flag. Please run revised scope-limited Section 14.18.")

def _pick_first_existing_col_2017_cb(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _is_residential_class_2017_cb(s):
    s = str(s)
    return ("居住" in s) or ("Residential" in s)

def _is_commercial_class_2017_cb(s):
    s = str(s)
    return ("商业" in s) or ("Commercial" in s)

def _is_industrial_class_2017_cb(s):
    s = str(s)
    return ("工业" in s) or ("Industrial" in s)

def _is_infra_class_2017_cb(s):
    s = str(s)
    return ("基础设施" in s) or ("Infrastructure" in s) or ("Road" in s) or ("道路" in s)

def _is_public_class_2017_cb(s):
    s = str(s)
    return ("公服" in s) or ("公共服务" in s) or ("公共空间" in s) or ("Public" in s)

def _construction_unit_cost_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 8500.0
    if _is_commercial_class_2017_cb(lu):
        return 9000.0
    if _is_industrial_class_2017_cb(lu):
        return 5000.0
    if _is_infra_class_2017_cb(lu):
        return 7000.0
    if _is_public_class_2017_cb(lu):
        return 6500.0
    return 4500.0

def _renovation_unit_cost_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 1250.0
    if _is_commercial_class_2017_cb(lu):
        return 1800.0
    if _is_industrial_class_2017_cb(lu):
        return 2000.0
    if _is_infra_class_2017_cb(lu):
        return 2000.0
    if _is_public_class_2017_cb(lu):
        return 1800.0
    return 1000.0

def _demolition_unit_cost_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 80.0
    if _is_industrial_class_2017_cb(lu):
        return 100.0
    return 50.0

def _compensation_unit_cost_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 22000.0
    if _is_commercial_class_2017_cb(lu):
        return 20000.0
    if _is_industrial_class_2017_cb(lu):
        return 3000.0
    if _is_infra_class_2017_cb(lu):
        return 2800.0
    return 2500.0

def _land_revenue_unit_price_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 18000.0
    if _is_commercial_class_2017_cb(lu):
        return 22000.0
    if _is_industrial_class_2017_cb(lu):
        return 3500.0
    return 0.0

def _renewal_value_unit_price_2017_cb(lu):
    if _is_residential_class_2017_cb(lu):
        return 3500.0
    if _is_commercial_class_2017_cb(lu):
        return 4500.0
    if _is_industrial_class_2017_cb(lu):
        return 1800.0
    if _is_public_class_2017_cb(lu):
        return 1200.0
    return 800.0

def evaluate_cost_benefit_scope_revised_two_line_2017_cb(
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

    demol_unit = base_lu.map(_demolition_unit_cost_2017_cb).astype(float)
    comp_unit = base_lu.map(_compensation_unit_cost_2017_cb).astype(float)
    cons_unit = final_lu.map(_construction_unit_cost_2017_cb).astype(float)
    renov_unit = final_lu.map(_renovation_unit_cost_2017_cb).astype(float)
    land_rev_unit = final_lu.map(_land_revenue_unit_price_2017_cb).astype(float)
    renewal_value_unit = final_lu.map(_renewal_value_unit_price_2017_cb).astype(float)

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
cb_input_2017 = full_gdf_2017.copy()

base_far_col_2017_cb = _pick_first_existing_col_2017_cb(
    cb_input_2017,
    ["FAR_2004", "far_2004", "FAR2004"]
)
if base_far_col_2017_cb is None:
    src_far_col_2017_cb = _pick_first_existing_col_2017_cb(
        df_all_2017,
        ["FAR_2004", "far_2004", "FAR2004"]
    )
    if src_far_col_2017_cb is None:
        raise RuntimeError("Cannot find 2004 FAR column in full_gdf_2017 or df_all_2017.")
    cb_input_2017 = cb_input_2017.merge(
        df_all_2017[["cell_id", src_far_col_2017_cb]].rename(columns={src_far_col_2017_cb: "FAR_2004"}),
        on="cell_id",
        how="left"
    )
    base_far_col_2017_cb = "FAR_2004"

base_lu_col_2017_cb = _pick_first_existing_col_2017_cb(
    cb_input_2017,
    ["RAW_VIS_2004", "LU_2004", "LU_2004_raw", "base_LU_2004"]
)
if base_lu_col_2017_cb is None:
    raise RuntimeError("Cannot find 2004 LU column in full_gdf_2017.")

final_lu_col_2017_cb = _pick_first_existing_col_2017_cb(
    cb_input_2017,
    ["final_LU_2017_map", "final_LU_2017", "pred_LU_2017", "pred_lu_2017"]
)
if final_lu_col_2017_cb is None:
    raise RuntimeError("Cannot find final / predicted 2017 LU column in full_gdf_2017.")

final_far_col_2017_cb = _pick_first_existing_col_2017_cb(
    cb_input_2017,
    ["pred_FAR_2017", "final_FAR_2017", "FAR_2017_pred"]
)
if final_far_col_2017_cb is None:
    raise RuntimeError("Cannot find pred_FAR_2017. Please run revised Section 14.18 first.")

cost_benefit_gdf_2017, cost_benefit_summary_2017 = evaluate_cost_benefit_scope_revised_two_line_2017_cb(
    gdf=cb_input_2017,
    base_lu_col=base_lu_col_2017_cb,
    final_lu_col=final_lu_col_2017_cb,
    pred_update_type_col="pred_update_type_2004_2017",
    base_far_col=base_far_col_2017_cb,
    final_far_col=final_far_col_2017_cb,
    export_dir=EXPORT_DIR_CB_2017,
    tag="scope_revised_two_line_2017"
)

# %% [markdown]
# # 15、预测2024

# %% [markdown]
# ## 15.0) (Optional) deps check (skip if already installed)

# %%
# 原始代码单元格索引：93
# ============================================================
# 15.0) (Optional) deps check (skip if already installed)
# ============================================================


import os, math
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from shapely.geometry import box, Point
from shapely.ops import unary_union
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree
from xgboost import XGBClassifier, XGBRegressor

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

print("✅ deps ready")

# %% [markdown]
# ## 15.1) Path settings (2004+2017 -> 2024)

# %%
# 原始代码单元格索引：95
# ============================================================
# 15.1) Path settings (2004+2017 -> 2024)
# - All vars with _2024 suffix
# ============================================================

DATA_DIR_2024 = DATA_DIR  # 按你实际目录改
LANDUSE_DIR_2024 = DATA_DIR_2024
GHSL_DIR_2024    = DATA_DIR_2024

# 用地：输入 2004/2017，标签 2024
LANDUSE_FULL_2024 = {
    2004: os.path.join(LANDUSE_DIR_2024, "newlanduse2004.gpkg"),
    2017: os.path.join(LANDUSE_DIR_2024, "newlanduse2017.gpkg"),
    2024: os.path.join(LANDUSE_DIR_2024, "newlanduse2024.gpkg"),
}

# 空间句法：只需要输入年（2004/2017）——若没有就自动置零
SYNTAX_GPKG_2024 = {
    2004: os.path.join(DATA_DIR_2024, "spacesyntax2004.gpkg"),
    2017: os.path.join(DATA_DIR_2024, "spacesyntax2017.gpkg"),
}

# GHSL：只需要输入年 + 标签年（若 2024 没有就用 2020/2025近似亦可）
SURFACE_TIFS_2024 = {
    2004: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Surface_2005_UTM51N.tif"),  # 近似2004
    2017: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Surface_2015_UTM51N.tif"),  # 近似2017
    2024: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Surface_2025_UTM51N.tif"),  # 如无可改/注释
}
VOLUME_TIFS_2024 = {
    2004: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Volume_2005_UTM51N.tif"),
    2017: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Volume_2015_UTM51N.tif"),
    2024: os.path.join(GHSL_DIR_2024, "Suzhou_Built_Volume_2025_UTM51N.tif"),
}

def _exists(p):
    try:
        return os.path.exists(p)
    except:
        return False

missing_2024 = []
for y,p in LANDUSE_FULL_2024.items():
    if not _exists(p): missing_2024.append(p)
for y,p in SURFACE_TIFS_2024.items():
    if not _exists(p): print("[Warn] surface tif missing:", p)
for y,p in VOLUME_TIFS_2024.items():
    if not _exists(p): print("[Warn] volume tif missing:", p)
for y,p in SYNTAX_GPKG_2024.items():
    if not _exists(p): print("[Warn] syntax gpkg missing:", p)

if missing_2024:
    print("❌ Missing landuse files:")
    for p in missing_2024: print(" -", p)
else:
    print("✅ landuse paths OK (2004/2017/2024)")

# %% [markdown]
# ## 15.2) Load FULL landuse + map to six-lineage (others -> 缺失)

# %%
# 原始代码单元格索引：97
# ============================================================
# 15.2) Load FULL landuse + map to six-lineage (others -> 缺失)
# ============================================================

target_crs_2024 = "EPSG:32651"

def light_fix_2024(geom):
    if geom is None:
        return None
    if not geom.is_valid:
        try:
            return geom.buffer(0)
        except Exception:
            return geom
    return geom

def map_to_six_2024(v: str) -> str:
    if v is None:
        return "缺失"
    s = str(v).strip()
    if s == "" or s in ["None", "未知", "nan", "NaN"]:
        return "缺失"

    if s in ["工业", "工业用地", "工业类", "仓储", "仓储用地"]:
        return "工业类"
    if s in ["公共服务用地", "公共管理与公共服务用地", "公服用地", "公服设施用地", "公服设施类", "教育", "医疗", "文化"]:
        return "公服设施类"
    if s in ["公用设施用地", "交通场站用地", "基础设施用地", "市政设施用地", "基础设施类", "交通", "场站"]:
        return "基础设施类"
    if s in ["公园绿地", "绿地与开敞空间用地", "绿地", "开敞空间", "公共空间类", "公共空间", "广场"]:
        return "公共空间类"
    if s in ["居住", "居住用地", "住宅用地", "居住类", "住宅"]:
        return "居住类"
    if s in ["商业", "商业用地", "商服用地", "商服", "商业类", "商务", "商贸"]:
        return "商业类"

    return "缺失"

def load_landuse_2024(path, crs=target_crs_2024):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(crs, allow_override=True)
    elif str(gdf.crs).upper() != crs:
        gdf = gdf.to_crs(crs)

    gdf["geometry"] = gdf.geometry.apply(light_fix_2024)
    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    return gdf

gdfs_full_unified_2024 = {}

cand_cols_2024 = ["六大类","用地性","分类","landuse","LU","Type","NEW_LU"]
for year in [2004, 2017, 2024]:
    gdf_full = load_landuse_2024(LANDUSE_FULL_2024[year], target_crs_2024)

    col = next((c for c in cand_cols_2024 if c in gdf_full.columns), None)
    if col is None:
        raise ValueError(f"{year} FULL：未找到分类字段。列示例={gdf_full.columns[:12].tolist()}")

    gdf_full["NEW_LU"] = gdf_full[col].apply(map_to_six_2024)
    gdfs_full_unified_2024[year] = gdf_full[["geometry","NEW_LU"]].copy()

    print(f"{year} FULL loaded: {len(gdf_full)} | six+missing dist:")
    print(gdf_full["NEW_LU"].value_counts())

# %% [markdown]
# ## 15.3) Build aligned grid based on GHSL tif (use 2004 as reference)

# %%
# 原始代码单元格索引：99
# ============================================================
# 15.3) Build aligned grid based on GHSL tif (use 2004 as reference)
# ============================================================

reference_tif_2024 = SURFACE_TIFS_2024[2004]
with rasterio.open(reference_tif_2024) as src:
    transform_2024 = src.transform
    width_2024, height_2024 = src.width, src.height
    bounds_2024 = src.bounds
    res_2024 = float(transform_2024.a)
    crs_ghsl_2024 = src.crs

print(f"Ref TIF(2004) | CRS={crs_ghsl_2024} | res={res_2024} | bounds={bounds_2024}")

minx_2024, miny_2024, maxx_2024, maxy_2024 = bounds_2024.left, bounds_2024.bottom, bounds_2024.right, bounds_2024.top
xs_2024 = np.arange(minx_2024, maxx_2024, res_2024)
ys_2024 = np.arange(miny_2024, maxy_2024, res_2024)

cells_2024 = []
cid = 0
for x in xs_2024:
    for y in ys_2024:
        cells_2024.append({"cell_id": cid, "geometry": box(x, y, x+res_2024, y+res_2024)})
        cid += 1

aligned_grid_gdf_2024 = gpd.GeoDataFrame(cells_2024, crs=crs_ghsl_2024)
print("aligned_grid_gdf_2024:", aligned_grid_gdf_2024.shape)

# %% [markdown]
# ## 15.4) Clip grid to AOI + sample GHSL features (2004/2017/2024)

# %%
# 原始代码单元格索引：101
# ============================================================
# 15.4) Clip grid to AOI + sample GHSL features (2004/2017/2024)
# - AOI uses 2024 FULL union (label year)
# ============================================================

aoi_2024_full_2024 = gdfs_full_unified_2024[2024].copy()
if str(aoi_2024_full_2024.crs) != str(aligned_grid_gdf_2024.crs):
    aoi_2024_full_2024 = aoi_2024_full_2024.to_crs(aligned_grid_gdf_2024.crs)

AOI_2024 = unary_union(aoi_2024_full_2024.geometry)
aoi_gdf_2024 = gpd.GeoDataFrame(geometry=[AOI_2024], crs=aligned_grid_gdf_2024.crs)

cent_tmp_2024 = aligned_grid_gdf_2024.copy()
cent_tmp_2024["centroid"] = cent_tmp_2024.geometry.centroid
grid_clipped_2024 = aligned_grid_gdf_2024[cent_tmp_2024["centroid"].within(aoi_gdf_2024.iloc[0].geometry)].copy()

grid_clipped_2024 = grid_clipped_2024.reset_index(drop=True)
grid_clipped_2024["cell_id"] = np.arange(len(grid_clipped_2024))
grid_clipped_2024 = grid_clipped_2024[["cell_id","geometry"]]
print("grid_clipped_2024:", len(grid_clipped_2024))

centroids_2024 = grid_clipped_2024.geometry.centroid
xs = centroids_2024.x.values
ys = centroids_2024.y.values

def sample_raster_values_2024(tif_path, xs, ys):
    if (tif_path is None) or (not os.path.exists(tif_path)):
        return np.zeros((len(xs),), dtype=np.float64)
    with rasterio.open(tif_path) as src:
        nd = src.nodata
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))),
                           dtype=np.float64, count=len(xs))
        vals = np.where(np.isnan(vals), 0.0, vals)
        if nd is not None:
            vals = np.where(vals == nd, 0.0, vals)
        vals = np.where(vals < 0, 0.0, vals)
        return vals

CELL_SIZE_2024 = float(res_2024)
A_CELL_2024 = CELL_SIZE_2024 * CELL_SIZE_2024
H_STOREY_2024 = 3.3
EPS_2024 = 1.0

records_2024 = []
for year in [2004, 2017, 2024]:
    print("GHSL:", year)
    s_vals = sample_raster_values_2024(SURFACE_TIFS_2024.get(year, None), xs, ys)
    v_vals = sample_raster_values_2024(VOLUME_TIFS_2024.get(year, None), xs, ys)

    bcr  = np.clip(s_vals / A_CELL_2024, 0.0, 1.0)
    far  = v_vals / (A_CELL_2024 * H_STOREY_2024)
    hbar = np.divide(v_vals, np.maximum(s_vals, EPS_2024))

    df = pd.DataFrame({
        "cell_id": grid_clipped_2024["cell_id"].values,
        f"S_{year}": s_vals,
        f"V_{year}": v_vals,
        f"BCR_{year}": bcr,
        f"FAR_{year}": far,
        f"Hmean_{year}": hbar,
    })
    records_2024.append(df)

features_ghsl_2024 = records_2024[0]
for k in records_2024[1:]:
    features_ghsl_2024 = features_ghsl_2024.merge(k, on="cell_id", how="inner")

print("features_ghsl_2024:", features_ghsl_2024.shape)

# %% [markdown]
# ## 15.5) Dominant LU class in each cell by max intersection area

# %%
# 原始代码单元格索引：103
# ============================================================
# 15.5) Dominant LU class in each cell by max intersection area
# + dominance ratio (max_area / total_intersection_area)
# ============================================================

def majority_landuse_area_max_allow_empty_2024(grid_gdf, land_gdf, year):
    land_small = land_gdf[["geometry", "NEW_LU"]].copy()
    ov = gpd.overlay(grid_gdf[["cell_id", "geometry"]], land_small, how="intersection")

    if ov.empty:
        return pd.DataFrame({
            "cell_id": grid_gdf["cell_id"].values,
            f"LU_{year}": ["缺失"] * len(grid_gdf),
            f"has_LU_{year}": [0] * len(grid_gdf),
            f"dom_ratio_{year}": [0.0] * len(grid_gdf),
        })

    ov["__area__"] = ov.geometry.area.astype("float64")
    tot = ov.groupby("cell_id")["__area__"].sum().rename("A_tot")
    idx = ov.groupby("cell_id")["__area__"].idxmax()

    best = ov.loc[idx, ["cell_id", "NEW_LU", "__area__"]].rename(
        columns={"NEW_LU": f"LU_{year}", "__area__": "A_max"}
    )
    best[f"has_LU_{year}"] = 1
    best = best.merge(tot, on="cell_id", how="left")
    best[f"dom_ratio_{year}"] = (best["A_max"] / best["A_tot"]).fillna(0.0)

    all_ids = pd.DataFrame({"cell_id": grid_gdf["cell_id"].values})
    out = all_ids.merge(
        best[["cell_id", f"LU_{year}", f"has_LU_{year}", f"dom_ratio_{year}"]],
        on="cell_id",
        how="left"
    )
    out[f"LU_{year}"] = out[f"LU_{year}"].fillna("缺失")
    out[f"has_LU_{year}"] = out[f"has_LU_{year}"].fillna(0).astype(int)
    out[f"dom_ratio_{year}"] = out[f"dom_ratio_{year}"].fillna(0.0).astype(float)
    return out

lu_tables_2024 = []
for yr in [2004, 2017, 2024]:
    tbl = majority_landuse_area_max_allow_empty_2024(grid_clipped_2024, gdfs_full_unified_2024[yr], yr)
    lu_tables_2024.append(tbl)

lu_all_2024 = lu_tables_2024[0]
for t in lu_tables_2024[1:]:
    lu_all_2024 = lu_all_2024.merge(t, on="cell_id", how="inner")

print("lu_all_2024:", lu_all_2024.shape)
print(lu_all_2024[[f"LU_{y}" for y in [2004, 2017, 2024]]].head())
print("dom_ratio head:", lu_all_2024[[f"dom_ratio_{y}" for y in [2004, 2017, 2024]]].head())

# %% [markdown]
# ## 15.6) Merge GHSL + LU to df_all_2024

# %%
# 原始代码单元格索引：105
# ============================================================
# 15.6) Merge GHSL + LU to df_all_2024
# Revised scope-limited two-line labels for 2017 -> 2024:
# - scope: LU_2017 and LU_2024 both in six lineage classes
# - transform: LU changed
# - renewal: LU unchanged, but FAR or BCR changed >= 20%
# - none: LU unchanged and FAR/BCR both stable
# - out_of_scope: excluded from core update metrics, retained as graph nodes
# ============================================================

import numpy as np
import pandas as pd

df_all_2024 = features_ghsl_2024.merge(lu_all_2024, on="cell_id", how="inner").copy()
N_2024 = len(df_all_2024)
print("df_all_2024:", df_all_2024.shape)

SIX_CLASSES_CN_2024 = ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
SIX_SET_2024 = set(SIX_CLASSES_CN_2024)
UPDATE_TAU_2024 = 0.20

in_six17_2024 = df_all_2024["LU_2017"].isin(SIX_CLASSES_CN_2024).values
in_six24_2024 = df_all_2024["LU_2024"].isin(SIX_CLASSES_CN_2024).values

scope_2017_2024 = in_six17_2024 & in_six24_2024
valid_2017_2024 = scope_2017_2024.copy()

labeled_mask_np_2024 = in_six24_2024.copy()
pool_trainable_2024 = scope_2017_2024.copy()

def safe_ratio_change_2024(new_v, old_v, eps=1e-6):
    old_v = np.asarray(old_v, dtype=np.float32)
    new_v = np.asarray(new_v, dtype=np.float32)
    return np.abs(new_v - old_v) / np.maximum(np.abs(old_v), eps)

far_ratio_2017_2024 = safe_ratio_change_2024(
    df_all_2024["FAR_2024"].values,
    df_all_2024["FAR_2017"].values
)

bcr_ratio_2017_2024 = safe_ratio_change_2024(
    df_all_2024["BCR_2024"].values,
    df_all_2024["BCR_2017"].values
)

lu_changed_2017_2024 = (
    scope_2017_2024
    & (df_all_2024["LU_2017"].astype(str).values != df_all_2024["LU_2024"].astype(str).values)
)

intensity_changed_2017_2024 = (
    scope_2017_2024
    & (~lu_changed_2017_2024)
    & (
        (far_ratio_2017_2024 >= UPDATE_TAU_2024)
        | (bcr_ratio_2017_2024 >= UPDATE_TAU_2024)
    )
)

update_type_2017_2024 = np.full(N_2024, "out_of_scope", dtype=object)
update_type_2017_2024[scope_2017_2024] = "none"
update_type_2017_2024[lu_changed_2017_2024] = "transform"
update_type_2017_2024[intensity_changed_2017_2024] = "renewal"

updated_flag_2024 = np.zeros(N_2024, dtype=int)
updated_flag_2024[np.isin(update_type_2017_2024, ["transform", "renewal"])] = 1

df_all_2024["valid_2017_2024"] = valid_2017_2024.astype(int)
df_all_2024["scope_2017_2024"] = scope_2017_2024.astype(int)
df_all_2024["is_scope_2017_2024"] = scope_2017_2024.astype(bool)
df_all_2024["far_ratio_2017_2024"] = far_ratio_2017_2024.astype(np.float32)
df_all_2024["bcr_ratio_2017_2024"] = bcr_ratio_2017_2024.astype(np.float32)
df_all_2024["lu_changed_2017_2024"] = lu_changed_2017_2024.astype(int)
df_all_2024["intensity_changed_2017_2024"] = intensity_changed_2017_2024.astype(int)
df_all_2024["update_type_2017_2024"] = update_type_2017_2024
df_all_2024["updated_2017_2024"] = updated_flag_2024.astype(int)
df_all_2024["trainable_2017_2024"] = pool_trainable_2024.astype(int)

print(f"N(all)={N_2024}")
print("scope_2017_2024:", int(scope_2017_2024.sum()))
print("labeled_mask_np_2024:", int(labeled_mask_np_2024.sum()))
print("updated counts:", pd.Series(updated_flag_2024[scope_2017_2024]).value_counts().to_dict())
print("update_type counts:")
print(pd.Series(update_type_2017_2024).value_counts())

# %% [markdown]
# ## 15.7) Build X_2024 and y_2024 (missing=-1)

# %%
# 原始代码单元格索引：107
# ============================================================
# 15.7) Build X_2024 and y_2024 (missing=-1)
# - X uses LU_2004/LU_2017 one-hot + numeric in 2004/2017
# - y: LU_2024 (six classes; missing=-1)
# ============================================================

def onehot_2024(series, prefix):
    s = series.astype("category")
    return pd.get_dummies(s, prefix=prefix, dtype=np.float32)

X_parts_2024 = []

# LU one-hot (含缺失): 2004/2017
for yr in [2004, 2017]:
    X_parts_2024.append(onehot_2024(df_all_2024[f"LU_{yr}"], f"LU{yr}"))

# numeric: BCR/FAR/Hmean in 2004/2017
num_cols_2024 = []
for yr in [2004, 2017]:
    num_cols_2024 += [f"BCR_{yr}", f"FAR_{yr}", f"Hmean_{yr}"]
X_parts_2024.append(df_all_2024[num_cols_2024].astype(np.float32))

X_2024 = pd.concat(X_parts_2024, axis=1).fillna(0.0).astype(np.float32)

# y: 2024 LU six classes
cats_2024 = df_all_2024["LU_2024"].astype("category")
valid_classes_2024 = [c for c in cats_2024.cat.categories if c != "缺失"]
cls_to_id_2024 = {k:i for i,k in enumerate(valid_classes_2024)}
id_to_cls_2024 = {v:k for k,v in cls_to_id_2024.items()}

y_land_2024 = df_all_2024["LU_2024"].map(lambda x: cls_to_id_2024.get(x, -1)).astype(int).values
y_bcr_2024  = df_all_2024["BCR_2024"].astype(np.float32).values
y_h_2024    = df_all_2024["Hmean_2024"].astype(np.float32).values
y_far_2024  = df_all_2024["FAR_2024"].astype(np.float32).values

assert X_2024.shape[0] == len(df_all_2024) == len(y_land_2024)
print("X_2024:", X_2024.shape, "| classes:", len(cls_to_id_2024), "| labeled y:", int((y_land_2024>=0).sum()))

# %% [markdown]
# ## 15.8) Neighborhood LU composition (all nodes; Missing excluded)

# %%
# 原始代码单元格索引：109
# ============================================================
# 15.8) Neighborhood LU composition (all nodes; Missing excluded)
# - Use 2004/2017
# Output: X_2024 adds nbrYYYY_cnt_*, nbrYYYY_prp_*
# ============================================================

REF_YEARS_NBR_2024 = [2004, 2017]

minx, miny, maxx, maxy = grid_clipped_2024.total_bounds
cell_size = float(res_2024)

cent = grid_clipped_2024.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)
rc_df_2024 = pd.DataFrame({"cell_id": grid_clipped_2024["cell_id"].values, "r": rows, "c": cols})

id_set_2024 = set(df_all_2024["cell_id"].tolist())
rc_df_2024 = rc_df_2024[rc_df_2024["cell_id"].isin(id_set_2024)].reset_index(drop=True)

pos_map_2024 = {(r, c): cid for cid, r, c in zip(rc_df_2024["cell_id"], rc_df_2024["r"], rc_df_2024["c"])}

cid_order_2024 = df_all_2024["cell_id"].values
cid_to_idx_2024 = {cid: i for i, cid in enumerate(cid_order_2024)}
cid_to_rc_2024  = {row.cell_id: (row.r, row.c) for row in rc_df_2024.itertuples(index=False)}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

X_nbr_all_2024 = []
for ref_year in REF_YEARS_NBR_2024:
    cats = df_all_2024[f"LU_{ref_year}"].astype("category")
    cats_list = [c for c in cats.cat.categories if c != "缺失"]
    cls2id = {k:i for i,k in enumerate(cats_list)}
    K = len(cls2id)

    lab = df_all_2024[f"LU_{ref_year}"].map(lambda x: cls2id.get(x, -1)).astype(int).values
    hist_counts = np.zeros((len(df_all_2024), K), dtype=np.float32)

    for i, cid in enumerate(cid_order_2024):
        r, c = cid_to_rc_2024[cid]
        for dr, dc in DIRS:
            nbr = pos_map_2024.get((r + dr, c + dc))
            if nbr is None:
                continue
            j = cid_to_idx_2024.get(nbr, None)
            if j is None:
                continue
            k = lab[j]
            if k >= 0:
                hist_counts[i, k] += 1.0

    hist_sums = hist_counts.sum(axis=1, keepdims=True)
    hist_props = hist_counts / np.maximum(hist_sums, 1e-6)

    hist_cols_cnt = [f"nbr{ref_year}_cnt_{name}" for name in cats_list]
    hist_cols_prp = [f"nbr{ref_year}_prp_{name}" for name in cats_list]

    X_nbr = pd.DataFrame(np.hstack([hist_counts, hist_props]),
                         columns=hist_cols_cnt + hist_cols_prp).astype(np.float32)
    X_nbr_all_2024.append(X_nbr)

X_2024 = pd.concat([X_2024] + X_nbr_all_2024, axis=1).fillna(0.0).astype(np.float32)
print("加入邻域构成后 X_2024:", X_2024.shape)

# %% [markdown]
# ## 15.9) Space syntax mapping (gpkg -> grid, all nodes)

# %%
# 原始代码单元格索引：111
# ============================================================
# 15.9) Space syntax mapping (gpkg -> grid, all nodes)
# Output: X_2024 adds syntax cols *_2004, *_2017
# ============================================================

REF_YEARS_SYN_2024 = [2004, 2017]
aoicrs_2024 = grid_clipped_2024.crs

def syntax_from_gpkg_for_year_2024(year):
    path = SYNTAX_GPKG_2024.get(year, None)
    if path is None or (not os.path.exists(path)):
        print(f"[Warn] spacesyntax {year} missing -> zeros")
        return pd.DataFrame({"cell_id": df_all_2024["cell_id"].values})

    ss = gpd.read_file(path)
    if ss.crs is None:
        ss = ss.set_crs(aoicrs_2024, allow_override=True)
    elif str(ss.crs) != str(aoicrs_2024):
        ss = ss.to_crs(aoicrs_2024)

    ss = ss[ss.geometry.notna() & (~ss.geometry.is_empty)].copy()
    if ss.empty:
        return pd.DataFrame({"cell_id": df_all_2024["cell_id"].values})

    numeric_cols = []
    for c in ss.columns:
        if c == "geometry":
            continue
        if np.issubdtype(ss[c].dtype, np.number):
            numeric_cols.append(c)

    if not numeric_cols:
        return pd.DataFrame({"cell_id": df_all_2024["cell_id"].values})

    ss = ss[["geometry"] + numeric_cols].copy()

    try:
        inter = gpd.overlay(ss, grid_clipped_2024[["cell_id","geometry"]], how="intersection")
        inter["len"] = inter.geometry.length.astype("float64")
    except Exception:
        ss["centroid"] = ss.geometry.centroid
        ss_pts = ss.set_geometry("centroid")
        inter = gpd.sjoin(ss_pts, grid_clipped_2024[["cell_id","geometry"]],
                          how="inner", predicate="within")
        inter["len"] = 1.0

    if inter.empty:
        return pd.DataFrame({"cell_id": df_all_2024["cell_id"].values})

    def agg_func(g):
        L = g["len"].sum()
        out = {}
        for c in numeric_cols:
            out[c] = np.average(g[c], weights=g["len"]) if L > 0 else g[c].mean()
        return pd.Series(out)

    agg = inter.groupby("cell_id").apply(agg_func).reset_index()
    agg = agg.rename(columns={c: f"{c}_{year}" for c in numeric_cols})

    out = pd.merge(pd.DataFrame({"cell_id": df_all_2024["cell_id"].values}),
                   agg, on="cell_id", how="left").fillna(0.0)
    return out

X_syntax_all_2024 = []
for y in REF_YEARS_SYN_2024:
    print("map syntax:", y)
    xs = syntax_from_gpkg_for_year_2024(y)
    X_syntax_all_2024.append(xs)

for xs in X_syntax_all_2024:
    X_2024 = pd.concat([X_2024, xs.drop(columns=["cell_id"]).astype(np.float32)], axis=1)

X_2024 = X_2024.fillna(0.0).astype(np.float32)
print("加入句法后 X_2024:", X_2024.shape)

# %% [markdown]
# ## 15.10) Distance features (all nodes): dist_trans/dist_public + dist_center

# %%
# 原始代码单元格索引：113
# ============================================================
# 15.10) Distance features (all nodes): dist_trans/dist_public + dist_center
# Output: X_2024 adds distance cols for 2004/2017 + dist_center
# ============================================================

REF_YEARS_DIST_2024 = [2004, 2017]

def to_points_2024(gdf):
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs if hasattr(gdf, "crs") else grid_clipped_2024.crs)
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

def nearest_dist_matrix_2024(query_xy, ref_points_gdf):
    if len(ref_points_gdf) == 0:
        return np.full((len(query_xy),), 10000.0, dtype=np.float32)
    ref_xy = np.c_[ref_points_gdf.geometry.x.values, ref_points_gdf.geometry.y.values]
    kd = KDTree(ref_xy)
    d, _ = kd.query(query_xy, k=1)
    return d[:,0].astype(np.float32)

centroids = grid_clipped_2024.geometry.centroid
cid_to_cent_2024 = dict(zip(grid_clipped_2024["cell_id"].values, centroids.values))
C = np.array([cid_to_cent_2024[cid] for cid in df_all_2024["cell_id"].values])
cent_arr_2024 = np.c_[[p.x for p in C], [p.y for p in C]].astype(np.float64)

X_dist_all_2024 = []
for yr in REF_YEARS_DIST_2024:
    full = gdfs_full_unified_2024[yr]
    trans = full[full["NEW_LU"]=="基础设施类"].copy()
    pub   = full[full["NEW_LU"]=="公服设施类"].copy()

    trans_points = to_points_2024(trans.to_crs(grid_clipped_2024.crs))
    pub_points   = to_points_2024(pub.to_crs(grid_clipped_2024.crs))

    dist_trans = nearest_dist_matrix_2024(cent_arr_2024, trans_points)
    dist_pub   = nearest_dist_matrix_2024(cent_arr_2024, pub_points)

    X_dist_all_2024.append(pd.DataFrame({
        f"dist_trans_{yr}": dist_trans,
        f"dist_public_{yr}": dist_pub
    }).astype(np.float32))

# 市中心固定点
center_lon, center_lat = 120.6167, 31.3167
center_pt = gpd.GeoSeries([Point(center_lon, center_lat)], crs="EPSG:4326").to_crs(grid_clipped_2024.crs).iloc[0]
cx0, cy0 = center_pt.x, center_pt.y
dist_center_2024 = np.sqrt((cent_arr_2024[:,0]-cx0)**2 + (cent_arr_2024[:,1]-cy0)**2).astype(np.float32)

for xd in X_dist_all_2024:
    X_2024 = pd.concat([X_2024, xd], axis=1)

X_2024 = pd.concat([X_2024, pd.DataFrame({"dist_center": dist_center_2024})], axis=1).fillna(0.0).astype(np.float32)
print("加入距离后 X_2024:", X_2024.shape)

# %% [markdown]
# ## 15.11) X whitelist cleaning (all nodes) -- 2004+2017 -> 2024

# %%
# 原始代码单元格索引：115
# ============================================================
# 15.11) X whitelist cleaning (all nodes) -- 2004+2017 -> 2024
# Strictly aligned with final three-year feature whitelist:
# - Keep only selected syntax fields: Int / NACH / NAIN series
# - Drop Ch / logCh / lgCH / NC / TD / code / Shape_* and other non-whitelisted syntax fields
# ============================================================

import pandas as pd
import numpy as np
import re

KEEP_X_COLS_2024 = [
    # syntax 2004
    'Int_2004','Int1000_2004','Int2000_2004','Int500_2004',
    'NACH_2004','NACH500_2004','NACH1000_2004','NACH2000_2004',
    'NAIN_2004','NAIN500_2004','NAIN1000_2004','NAIN2000_2004',

    # syntax 2017
    'Int_2017','Int1000_2017','Int2000_2017','Int500_2017',
    'NACH_2017','NACH500_2017','NACH1000_2017','NACH2000_2017',
    'NAIN_2017','NAIN500_2017','NAIN1000_2017','NAIN2000_2017',

    # distances
    'dist_trans_2004','dist_public_2004',
    'dist_trans_2017','dist_public_2017',
    'dist_center',

    # LU one-hot
    'LU2004_公共空间类','LU2004_公服设施类','LU2004_商业类','LU2004_基础设施类','LU2004_居住类','LU2004_工业类','LU2004_缺失',
    'LU2017_公共空间类','LU2017_公服设施类','LU2017_商业类','LU2017_基础设施类','LU2017_居住类','LU2017_工业类','LU2017_缺失',

    # FAR history
    'FAR_2004','FAR_2017',

    # neighborhood LU count only
    'nbr2004_cnt_公共空间类','nbr2004_cnt_公服设施类','nbr2004_cnt_商业类','nbr2004_cnt_基础设施类','nbr2004_cnt_居住类','nbr2004_cnt_工业类',
    'nbr2017_cnt_公共空间类','nbr2017_cnt_公服设施类','nbr2017_cnt_商业类','nbr2017_cnt_基础设施类','nbr2017_cnt_居住类','nbr2017_cnt_工业类',
]

X_2024 = X_2024.copy()
X_2024.columns = X_2024.columns.map(str)
X_2024 = X_2024.loc[:, ~pd.Index(X_2024.columns).duplicated(keep="last")].copy()

present_2024 = [c for c in KEEP_X_COLS_2024 if c in X_2024.columns]
missing_2024 = [c for c in KEEP_X_COLS_2024 if c not in X_2024.columns]

# ---------- Diagnostic: dropped syntax fields ----------
syntax_suffixes_2024 = ("_2004", "_2017")
allowed_syntax_prefixes_2024 = (
    "Int_", "Int500_", "Int1000_", "Int2000_",
    "NACH_", "NACH500_", "NACH1000_", "NACH2000_",
    "NAIN_", "NAIN500_", "NAIN1000_", "NAIN2000_",
)

syntax_like_cols_2024 = [
    c for c in X_2024.columns
    if c.endswith(syntax_suffixes_2024)
    and not c.startswith(("FAR_", "BCR_", "Hmean_", "dist_"))
    and not c.startswith(("LU2004_", "LU2017_"))
    and not c.startswith(("nbr2004_", "nbr2017_"))
]

dropped_syntax_cols_2024 = [
    c for c in syntax_like_cols_2024
    if c not in present_2024
    and not c.startswith(allowed_syntax_prefixes_2024)
]

print(f"[X-Clean-2024] before={X_2024.shape[1]} | keep={len(present_2024)} | missing={len(missing_2024)}")

if missing_2024:
    print("[X-Clean-2024] Missing whitelist columns:")
    for c in missing_2024[:120]:
        print(" -", c)

if dropped_syntax_cols_2024:
    print("[X-Clean-2024] Dropped non-whitelisted syntax columns:")
    for c in dropped_syntax_cols_2024[:120]:
        print(" -", c)

X_2024 = X_2024.loc[:, present_2024].fillna(0.0).astype(np.float32)

assert X_2024.shape[0] == len(df_all_2024)

# 精确检查 Ch / logCh / lgCH，不误伤 NACH
leaked_ch_cols_2024 = []
for c in X_2024.columns:
    s = str(c)
    m = re.match(r"^(.+)_(2004|2017)$", s)
    if not m:
        continue

    base = m.group(1).lower()

    if re.match(r"^(ch|lgch|logch)(500|1000|2000|1k|2k)?$", base):
        leaked_ch_cols_2024.append(c)

if leaked_ch_cols_2024:
    raise AssertionError(f"Ch / logCh / lgCH leaked into X_2024: {leaked_ch_cols_2024}")

print("[X-Clean-2024] final X_2024:", X_2024.shape)
print("[X-Clean-2024] final columns:")
print(list(X_2024.columns))

# %% [markdown]
# ## 15.12) GNN multi-task for 2004+2017 -> 2024

# %%
# 原始代码单元格索引：117
# ============================================================
# 15.12) GNN multi-task for 2004+2017 -> 2024
# Joint-update split: none / renewal / transform
# ============================================================

USE_EDGE_WEIGHTS_2024 = True
ALPHA_2024 = 1.5
BETA_BCR_2024 = 0.3
BETA_H_2024 = 0.2

device_2024 = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- adjacency graph ----
minx, miny, maxx, maxy = grid_clipped_2024.total_bounds
cell_size = float(res_2024)

cent = grid_clipped_2024.geometry.centroid
cols = np.round((cent.x.values - minx) / cell_size).astype(int)
rows = np.round((cent.y.values - miny) / cell_size).astype(int)

rc_2024 = pd.DataFrame({"cell_id": grid_clipped_2024["cell_id"].values, "r": rows, "c": cols})
id_set_2024 = set(df_all_2024["cell_id"].tolist())
rc_2024 = rc_2024[rc_2024["cell_id"].isin(id_set_2024)].reset_index(drop=True)

rc_map_2024 = {(r, c): cid for cid, r, c in zip(rc_2024["cell_id"], rc_2024["r"], rc_2024["c"])}

DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

edges, weights = [], []
for r, c, cid in zip(rc_2024["r"], rc_2024["c"], rc_2024["cell_id"]):
    for dr, dc in DIRS:
        nbr = rc_map_2024.get((r + dr, c + dc))
        if nbr is None:
            continue
        edges.append([cid, nbr])
        dist = math.sqrt(dr * dr + dc * dc)
        weights.append((1.0 / dist) if USE_EDGE_WEIGHTS_2024 else 1.0)

edges = np.array(edges, dtype=np.int64).T
edge_weight_2024 = np.array(weights, dtype=np.float32)

cid_order_2024 = df_all_2024["cell_id"].values
id2idx_2024 = {cid: i for i, cid in enumerate(cid_order_2024)}

edge_index_2024 = np.vectorize(lambda x: id2idx_2024.get(x, -1))(edges)
mask_valid = (edge_index_2024[0] >= 0) & (edge_index_2024[1] >= 0)
edge_index_2024 = torch.tensor(edge_index_2024[:, mask_valid], dtype=torch.long)
edge_weight_2024 = torch.tensor(edge_weight_2024[mask_valid], dtype=torch.float32)

N_2024 = len(df_all_2024)
assert X_2024.shape[0] == N_2024

# ---- assemble data ----
x_tensor_2024 = torch.tensor(X_2024.values, dtype=torch.float32)
y_cls_tensor_2024 = torch.tensor(y_land_2024, dtype=torch.long)
y_bcr_tensor_2024 = torch.tensor(y_bcr_2024, dtype=torch.float32).unsqueeze(1)
y_h_tensor_2024 = torch.tensor(y_h_2024, dtype=torch.float32).unsqueeze(1)
updated_tensor_2024 = torch.tensor(updated_flag_2024, dtype=torch.long)

update_type_codes_2024 = {"none": 0, "renewal": 1, "transform": 2}
update_type_np_2024 = df_all_2024["update_type_2017_2024"].map(update_type_codes_2024).fillna(0).astype(int).values
update_type_tensor_2024 = torch.tensor(update_type_np_2024, dtype=torch.long)

data_2024 = Data(x=x_tensor_2024, edge_index=edge_index_2024, edge_weight=edge_weight_2024)
data_2024.y_cls = y_cls_tensor_2024
data_2024.y_bcr = y_bcr_tensor_2024
data_2024.y_h = y_h_tensor_2024
data_2024.updated = updated_tensor_2024
data_2024.update_type = update_type_tensor_2024

# ---- split on trainable pool, stratified by update_type ----
rng = np.random.default_rng(42)

pool_2024 = (df_all_2024["trainable_2017_2024"].values == 1)
idx_all = np.where(pool_2024)[0]
type_sub = df_all_2024.loc[idx_all, "update_type_2017_2024"].astype(str).values

idx_tr, idx_te = [], []
for g in ["none", "renewal", "transform"]:
    grp = idx_all[type_sub == g]
    if len(grp) == 0:
        continue
    grp_perm = rng.permutation(grp)
    n_te = max(1, int(0.2 * len(grp))) if len(grp) >= 5 else int(0.2 * len(grp))
    idx_te.append(grp_perm[:n_te])
    idx_tr.append(grp_perm[n_te:])

idx_te_2024 = np.concatenate(idx_te) if len(idx_te) else np.array([], dtype=int)
idx_tr_2024 = np.concatenate(idx_tr) if len(idx_tr) else np.array([], dtype=int)

train_mask_2024 = torch.zeros(N_2024, dtype=torch.bool)
test_mask_2024 = torch.zeros(N_2024, dtype=torch.bool)
train_mask_2024[idx_tr_2024] = True
test_mask_2024[idx_te_2024] = True

data_2024.train_mask = train_mask_2024
data_2024.test_mask = test_mask_2024

print(f"[Split-2024] N(all)={N_2024} | pool={len(idx_all)} | Train={train_mask_2024.sum().item()} | Test={test_mask_2024.sum().item()}")
print(df_all_2024.loc[idx_te_2024, "update_type_2017_2024"].value_counts())

# ---- scaling ----
X_2024 = X_2024.copy()
X_2024.columns = X_2024.columns.map(str)
X_2024 = X_2024.loc[:, ~pd.Index(X_2024.columns).duplicated(keep="last")].copy()

binary_cols_2024 = [c for c in X_2024.columns if c.startswith(("LU2004_", "LU2017_"))]
cont_cols_2024 = [c for c in X_2024.columns if c not in set(binary_cols_2024)]

scaler_2024 = StandardScaler()
scaler_2024.fit(X_2024.loc[idx_tr_2024, cont_cols_2024])

X_scaled_2024 = X_2024.copy()
X_scaled_2024.loc[:, cont_cols_2024] = scaler_2024.transform(X_2024.loc[:, cont_cols_2024])
X_2024 = X_scaled_2024.astype(np.float32)

data_2024.x = torch.tensor(X_2024.values, dtype=torch.float32)

print(f"[Scaling-2024] binary={len(binary_cols_2024)} | continuous={len(cont_cols_2024)}")

# ---- class weights ----
y_train_np = y_land_2024[idx_tr_2024]
cls_counts = np.bincount(y_train_np, minlength=len(cls_to_id_2024))
cls_weights_2024 = torch.tensor(
    (1.0 / (np.sqrt(cls_counts) + 1e-6)) / np.mean(1.0 / (np.sqrt(cls_counts) + 1e-6)),
    dtype=torch.float32
).to(device_2024)

def focal_loss_2024(logits, targets, class_weight=None, gamma=1.8):
    log_prob = F.log_softmax(logits, dim=1)
    prob = torch.exp(log_prob)
    pt = prob[range(len(targets)), targets]
    fl = -(1 - pt) ** gamma * log_prob[range(len(targets)), targets]
    if class_weight is not None:
        fl = fl * class_weight[targets]
    return fl.mean()

class MultiTaskGCN_2024(torch.nn.Module):
    def __init__(self, in_dim, hid=128, num_classes=0):
        super().__init__()
        self.g1 = GCNConv(in_dim, hid)
        self.g2 = GCNConv(hid, hid)
        self.cls = torch.nn.Linear(hid, num_classes)
        self.bcr = torch.nn.Linear(hid, 1)
        self.hh = torch.nn.Linear(hid, 1)
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_weight):
        h = torch.relu(self.g1(x, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        h = torch.relu(self.g2(h, edge_index, edge_weight=edge_weight))
        h = self.drop(h)
        return self.cls(h), self.bcr(h), self.hh(h), h

model_2024 = MultiTaskGCN_2024(data_2024.x.shape[1], hid=128, num_classes=len(cls_to_id_2024)).to(device_2024)
data_2024 = data_2024.to(device_2024)

opt_2024 = torch.optim.Adam(model_2024.parameters(), lr=1e-3, weight_decay=5e-4)
mse_loss_2024 = torch.nn.MSELoss()

def eval_groups_2024():
    model_2024.eval()
    with torch.no_grad():
        logits, bcr, hh, _ = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

    test_ids = torch.where(data_2024.test_mask)[0]
    pred = logits[test_ids].argmax(dim=1)
    true = data_2024.y_cls[test_ids]
    acc_all = (pred == true).float().mean().item()

    upd_mask = data_2024.updated[test_ids] == 1
    nup_mask = data_2024.updated[test_ids] == 0
    transform_mask = data_2024.update_type[test_ids] == 2
    renewal_mask = data_2024.update_type[test_ids] == 1

    def acc(mask):
        if mask.sum() == 0:
            return float("nan")
        idx = test_ids[mask]
        p = logits[idx].argmax(dim=1)
        t = data_2024.y_cls[idx]
        return (p == t).float().mean().item()

    mse_b = mse_loss_2024(bcr[test_ids], data_2024.y_bcr[test_ids]).item()
    mse_h = mse_loss_2024(hh[test_ids], data_2024.y_h[test_ids]).item()

    return {
        "acc_all": acc_all,
        "mse_b": mse_b,
        "mse_h": mse_h,
        "acc_updated": acc(upd_mask),
        "acc_none": acc(nup_mask),
        "acc_transform": acc(transform_mask),
        "acc_renewal": acc(renewal_mask),
    }

best_2024 = {"score": -1, "state": None}

for epoch in range(1, 151):
    model_2024.train()
    opt_2024.zero_grad()

    logits, bcr, hh, _ = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

    fl = focal_loss_2024(logits[data_2024.train_mask], data_2024.y_cls[data_2024.train_mask], class_weight=cls_weights_2024)
    loss_b = mse_loss_2024(bcr[data_2024.train_mask], data_2024.y_bcr[data_2024.train_mask])
    loss_h = mse_loss_2024(hh[data_2024.train_mask], data_2024.y_h[data_2024.train_mask])

    loss = ALPHA_2024 * fl + BETA_BCR_2024 * loss_b + BETA_H_2024 * loss_h
    loss.backward()
    opt_2024.step()

    if epoch % 10 == 0:
        ev = eval_groups_2024()
        hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)
        print(
            f"Ep{epoch:03d} loss={loss:.4f} acc={ev['acc_all']:.3f} "
            f"upd={ev['acc_updated']:.3f} none={ev['acc_none']:.3f} "
            f"transform={ev['acc_transform']:.3f} renewal={ev['acc_renewal']:.3f} HM={hm:.3f}"
        )
        if hm > best_2024["score"]:
            best_2024["score"] = hm
            best_2024["state"] = {k: v.cpu().clone() for k, v in model_2024.state_dict().items()}

model_2024.load_state_dict(best_2024["state"])
ev = eval_groups_2024()
hm = 2 * ev["acc_updated"] * ev["acc_none"] / (ev["acc_updated"] + ev["acc_none"] + 1e-9)

print("\n===== Best HM | Joint Update 2017 -> 2024 =====")
print(
    f"Acc={ev['acc_all']:.3f} | Updated={ev['acc_updated']:.3f} | None={ev['acc_none']:.3f} | "
    f"Transform={ev['acc_transform']:.3f} | Renewal={ev['acc_renewal']:.3f} | HM={hm:.3f}"
)

# %% [markdown]
# ## 15.13) Update potential XGBoost for 2017 -> 2024

# %%
# 原始代码单元格索引：119
# ============================================================
# 15.13) Update potential XGBoost for 2017 -> 2024
# Target: updated_2017_2024 = transform + renewal
# Scope-limited revised two-line logic
# ============================================================

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import numpy as np
import os

need = ["df_all_2024", "X_2024", "idx_tr_2024", "idx_te_2024", "DATA_DIR_2024"]
missing = [k for k in need if k not in globals()]
if missing:
    raise RuntimeError(f"[15.13] Missing vars: {missing}")

X_np_2024 = X_2024.values.astype(np.float32)
y_upd_all_2024 = df_all_2024["updated_2017_2024"].values.astype(int)

mask_upd_trainable_2024 = df_all_2024["scope_2017_2024"].values.astype(int) == 1
idx_tr2_2024 = np.array([i for i in idx_tr_2024 if mask_upd_trainable_2024[i]], dtype=int)
idx_te2_2024 = np.array([i for i in idx_te_2024 if mask_upd_trainable_2024[i]], dtype=int)

X_train_2024 = X_np_2024[idx_tr2_2024]
X_test_2024 = X_np_2024[idx_te2_2024]
y_train_2024 = y_upd_all_2024[idx_tr2_2024]
y_test_2024 = y_upd_all_2024[idx_te2_2024]

print("[15.13][UpdatePotential] X_train_2024:", X_train_2024.shape, "| X_test_2024:", X_test_2024.shape)
print("[15.13][UpdatePotential] y_train pos-ratio:", float(y_train_2024.mean()) if len(y_train_2024) else None)

pos_ratio_2024 = float(y_train_2024.mean()) if len(y_train_2024) and y_train_2024.mean() > 0 else 0.1
w_pos_2024 = 0.5 / max(pos_ratio_2024, 1e-6)
w_neg_2024 = 0.5 / max(1 - pos_ratio_2024, 1e-6)
sample_weight_2024 = np.where(y_train_2024 == 1, w_pos_2024, w_neg_2024).astype(np.float32)

xgb_potential_2024 = XGBClassifier(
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

xgb_potential_2024.fit(
    X_train_2024,
    y_train_2024,
    sample_weight=sample_weight_2024,
    eval_set=[(X_test_2024, y_test_2024)],
    verbose=False
)

y_prob_test_2024 = xgb_potential_2024.predict_proba(X_test_2024)[:, 1]
y_pred_test_2024 = (y_prob_test_2024 >= 0.5).astype(int)

acc_2024 = accuracy_score(y_test_2024, y_pred_test_2024)
auc_2024 = roc_auc_score(y_test_2024, y_prob_test_2024) if len(np.unique(y_test_2024)) > 1 else float("nan")

print("\n[15.13][更新潜力模型 2017->2024 | revised two-line] 测试集：")
print(f"Accuracy={acc_2024:.3f} | AUC={auc_2024:.3f}")
print(classification_report(y_test_2024, y_pred_test_2024, digits=3, zero_division=0))

CACHE_DIR_2024 = os.path.join(DATA_DIR_2024, "Cache_2024")
os.makedirs(CACHE_DIR_2024, exist_ok=True)

potential_model_path_2024 = os.path.join(
    CACHE_DIR_2024,
    "xgb_potential_2024_revised_two_line_scope.json"
)
xgb_potential_2024.save_model(potential_model_path_2024)
print("Saved:", potential_model_path_2024)

# %% [markdown]
# ## 15.14) Build Z_2024=[h||X] + Transform-only XGBClassifier

# %%
# 原始代码单元格索引：121
# ============================================================
# 15.14) Build Z_2024=[h||X] + Transform-only XGBClassifier
# Classification stage trains ONLY on true transform cells
# Important:
# - Use local class mapping for transform-only classifier.
# - clf2_skl_2024 outputs local classes.
# - local_to_global_2024 maps local -> global six-class id.
# ============================================================

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import classification_report

need_vars = ["model_2024", "data_2024", "X_2024", "df_all_2024", "cls_to_id_2024"]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.14] Missing required variables: {missing}")

# ---------- 1) node embedding h ----------
model_2024.eval()
with torch.no_grad():
    out_2024 = model_2024(data_2024.x, data_2024.edge_index, data_2024.edge_weight)

if isinstance(out_2024, tuple) and len(out_2024) == 4:
    _, _, _, h_2024 = out_2024
elif isinstance(out_2024, tuple) and len(out_2024) == 3:
    _, _, h_2024 = out_2024
else:
    raise RuntimeError(f"[15.14] Unexpected model_2024 output format: {type(out_2024)}")

emb_2024 = h_2024.detach().cpu().numpy().astype(np.float32)

# ---------- 2) X dedup aligned with graph rows ----------
X_dedup_2024 = X_2024.copy()
X_dedup_2024.columns = X_dedup_2024.columns.map(str)
X_dedup_2024 = X_dedup_2024.loc[:, ~pd.Index(X_dedup_2024.columns).duplicated(keep="last")].copy()

Z_X_2024 = X_dedup_2024.values.astype(np.float32)
Z_2024 = np.hstack([emb_2024, Z_X_2024]).astype(np.float32)
Z_2024 = np.nan_to_num(Z_2024, nan=0.0, posinf=0.0, neginf=0.0)
Z_full_2024 = Z_2024.copy()

emb_names_2024 = [f"emb_{i}" for i in range(emb_2024.shape[1])]
x_names_2024 = list(X_dedup_2024.columns)
feat_names_2024 = emb_names_2024 + x_names_2024

if len(set(feat_names_2024)) != len(feat_names_2024):
    seen = set()
    fixed = []
    for n in feat_names_2024:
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
    feat_names_2024 = fixed

# ---------- 3) train/test masks ----------
train_mask_np_2024 = data_2024.train_mask.cpu().numpy()
test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
y_all_global_2024 = data_2024.y_cls.cpu().numpy().astype(int)

Z_tr_2024 = Z_2024[train_mask_np_2024]
Z_te_2024 = Z_2024[test_mask_np_2024]
y_tr_2024 = y_all_global_2024[train_mask_np_2024]
y_te_2024 = y_all_global_2024[test_mask_np_2024]

update_type_all_2024 = df_all_2024["update_type_2017_2024"].astype(str).values
transform_mask_all_2024 = update_type_all_2024 == "transform"

idx_transform_tr_2024 = np.where(train_mask_np_2024 & transform_mask_all_2024)[0]
idx_transform_te_2024 = np.where(test_mask_np_2024 & transform_mask_all_2024)[0]

print("[15.14][Transform-only] train transform:", len(idx_transform_tr_2024), "| test transform:", len(idx_transform_te_2024))

if len(idx_transform_tr_2024) == 0:
    raise RuntimeError("[15.14] No transform samples in train set. Cannot train transform-only classifier.")

Z_transform_tr_2024 = Z_2024[idx_transform_tr_2024].astype(np.float32, copy=False)
y_transform_tr_global_2024 = y_all_global_2024[idx_transform_tr_2024].astype(int, copy=False)

Z_transform_te_2024 = Z_2024[idx_transform_te_2024].astype(np.float32, copy=False)
y_transform_te_global_2024 = y_all_global_2024[idx_transform_te_2024].astype(int, copy=False)

id_to_cls_2024 = {v: k for k, v in cls_to_id_2024.items()}

# ---------- 4) local class mapping ----------
# XGBoost transform-only classifier only sees classes present in transform training samples.
# Therefore labels must be remapped to local contiguous ids.
train_global_classes_2024 = sorted(np.unique(y_transform_tr_global_2024).astype(int).tolist())

local_to_global_2024 = {i: int(g) for i, g in enumerate(train_global_classes_2024)}
global_to_local_2024 = {int(g): i for i, g in local_to_global_2024.items()}
num_local_classes_2024 = len(local_to_global_2024)

y_transform_tr_local_2024 = np.array(
    [global_to_local_2024[int(g)] for g in y_transform_tr_global_2024],
    dtype=int
)

y_transform_te_local_2024 = np.array(
    [global_to_local_2024.get(int(g), -1) for g in y_transform_te_global_2024],
    dtype=int
)

print("[15.14][Transform-only] local classes:")
for local_i, global_i in local_to_global_2024.items():
    print(f"  local {local_i} -> global {global_i} -> {id_to_cls_2024.get(global_i, global_i)}")

print("[15.14][Transform-only] train global class counts:")
print(pd.Series([id_to_cls_2024.get(int(g), int(g)) for g in y_transform_tr_global_2024]).value_counts())

if len(y_transform_te_global_2024) > 0:
    print("[15.14][Transform-only] test global class counts:")
    print(pd.Series([id_to_cls_2024.get(int(g), int(g)) for g in y_transform_te_global_2024]).value_counts())

# ---------- 5) class weights ----------
counts_2024 = np.bincount(y_transform_tr_local_2024, minlength=num_local_classes_2024)
w_cls_2024 = 1.0 / (np.sqrt(counts_2024) + 1e-6)
w_cls_2024 = w_cls_2024 / np.mean(w_cls_2024[w_cls_2024 > 0])
w_transform_tr_2024 = w_cls_2024[y_transform_tr_local_2024].astype(np.float32)

dtr_transform_2024 = xgb.DMatrix(
    Z_transform_tr_2024,
    label=y_transform_tr_local_2024,
    weight=w_transform_tr_2024,
    feature_names=feat_names_2024
)

valid_te_local_mask_2024 = y_transform_te_local_2024 >= 0
dte_transform_2024 = None
if valid_te_local_mask_2024.sum() > 0:
    dte_transform_2024 = xgb.DMatrix(
        Z_transform_te_2024[valid_te_local_mask_2024],
        label=y_transform_te_local_2024[valid_te_local_mask_2024],
        feature_names=feat_names_2024
    )

params_transform_2024 = {
    "objective": "multi:softprob",
    "num_class": num_local_classes_2024,
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "seed": 42,
}

evals_transform_2024 = [(dtr_transform_2024, "train_transform")]
if dte_transform_2024 is not None:
    evals_transform_2024.append((dte_transform_2024, "test_transform"))

clf2_booster_2024 = xgb.train(
    params_transform_2024,
    dtr_transform_2024,
    num_boost_round=1200,
    evals=evals_transform_2024,
    verbose_eval=False
)

class TransformBoosterWrapper2024:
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

clf2_skl_2024 = TransformBoosterWrapper2024(clf2_booster_2024, feat_names_2024)
clf2_skl_upd_2024 = clf2_skl_2024
clf_transform_2024 = clf2_skl_2024

# ---------- 6) evaluation ----------
if valid_te_local_mask_2024.sum() > 0:
    pred_transform_te_local_2024 = clf2_skl_2024.predict(
        Z_transform_te_2024[valid_te_local_mask_2024]
    )

    y_true_eval_local_2024 = y_transform_te_local_2024[valid_te_local_mask_2024]

    acc_transform_2024 = float((pred_transform_te_local_2024 == y_true_eval_local_2024).mean())
    print(f"[15.14][Transform-only] Transform LU local accuracy = {acc_transform_2024:.4f}")

    local_class_names_2024 = [
        id_to_cls_2024[local_to_global_2024[i]]
        for i in range(num_local_classes_2024)
    ]

    print(classification_report(
        y_true_eval_local_2024,
        pred_transform_te_local_2024,
        labels=list(range(num_local_classes_2024)),
        target_names=local_class_names_2024,
        zero_division=0,
        digits=3
    ))

    print("[15.14][Transform-only] predicted local class counts on transform test:")
    print(pd.Series([
        id_to_cls_2024[local_to_global_2024[int(i)]]
        for i in pred_transform_te_local_2024
    ]).value_counts())
else:
    print("[15.14][Transform-only] No valid transform test samples after local mapping. Skip transform accuracy.")

# %% [markdown]
# ## 15.15) FAR + BCR regression heads trained on 2024

# %%
# 原始代码单元格索引：123
# ============================================================
# 15.15) FAR + BCR regression heads trained on 2024
# Output:
# - far_reg_2024, bcr_reg_2024
# - far_pred_2024_full, bcr_pred_2024_full
# - Z_full_2024
# ============================================================

from xgboost import XGBRegressor
import numpy as np

need = ["df_all_2024", "data_2024", "Z_tr_2024", "Z_te_2024", "Z_2024"]
missing = [v for v in need if v not in globals()]
if missing:
    raise RuntimeError(f"[15.15] Missing required variables: {missing}")

assert "FAR_2024" in df_all_2024.columns, "df_all_2024 must contain FAR_2024"
assert "BCR_2024" in df_all_2024.columns, "df_all_2024 must contain BCR_2024"

train_mask_np_2024 = data_2024.train_mask.cpu().numpy()
test_mask_np_2024 = data_2024.test_mask.cpu().numpy()

y_far_all_2024 = df_all_2024["FAR_2024"].values.astype(np.float32)
y_bcr_all_2024 = df_all_2024["BCR_2024"].values.astype(np.float32)

y_far_tr_2024 = y_far_all_2024[train_mask_np_2024]
y_far_te_2024 = y_far_all_2024[test_mask_np_2024]

y_bcr_tr_2024 = y_bcr_all_2024[train_mask_np_2024]
y_bcr_te_2024 = y_bcr_all_2024[test_mask_np_2024]

upd_np_2024 = df_all_2024["updated_2017_2024"].values.astype(int)

w_tr_reg_2024 = np.ones_like(y_far_tr_2024, dtype=np.float32)
w_tr_reg_2024[upd_np_2024[train_mask_np_2024] == 1] = 4.0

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

far_reg_2024.fit(Z_tr_2024, y_far_tr_2024, sample_weight=w_tr_reg_2024)
bcr_reg_2024.fit(Z_tr_2024, y_bcr_tr_2024, sample_weight=w_tr_reg_2024)

pred_far_te_2024 = far_reg_2024.predict(Z_te_2024).astype(np.float32)
pred_bcr_te_2024 = bcr_reg_2024.predict(Z_te_2024).astype(np.float32)

mse_far_2024 = float(np.mean((pred_far_te_2024 - y_far_te_2024) ** 2))
mae_far_2024 = float(np.mean(np.abs(pred_far_te_2024 - y_far_te_2024)))

mse_bcr_2024 = float(np.mean((pred_bcr_te_2024 - y_bcr_te_2024) ** 2))
mae_bcr_2024 = float(np.mean(np.abs(pred_bcr_te_2024 - y_bcr_te_2024)))

print(f"[FAR-2024 head] Test MSE={mse_far_2024:.4f} | MAE={mae_far_2024:.4f}")
print(f"[BCR-2024 head] Test MSE={mse_bcr_2024:.4f} | MAE={mae_bcr_2024:.4f}")

Z_full_2024 = Z_2024.astype(np.float32, copy=False)

far_pred_2024_full = far_reg_2024.predict(Z_full_2024).astype(np.float32)
bcr_pred_2024_full = bcr_reg_2024.predict(Z_full_2024).astype(np.float32)

far_pred_2024_full = np.clip(far_pred_2024_full, 0.0, None)
bcr_pred_2024_full = np.clip(bcr_pred_2024_full, 0.0, 1.0)

print("[FAR-2024 head] far_pred_2024_full:", far_pred_2024_full.shape,
      "range:", float(far_pred_2024_full.min()), float(far_pred_2024_full.max()))
print("[BCR-2024 head] bcr_pred_2024_full:", bcr_pred_2024_full.shape,
      "range:", float(bcr_pred_2024_full.min()), float(bcr_pred_2024_full.max()))

# %% [markdown]
# ## 15.16) Revised two-line inference for 2017 -> 2024

# %%
# 原始代码单元格索引：125
# ============================================================
# 15.16) Revised two-line inference for 2017 -> 2024
# Final logic:
# 1) Update potential model predicts whether a cell is updated.
# 2) If updated:
#    - transform if predicted LU differs from LU_2017
#    - renewal if LU unchanged but predicted FAR/BCR change >= 20%
#    - otherwise none
# 3) Out-of-scope cells are retained but excluded from core metrics.
#
# Important:
# - clf2_skl_2024 outputs local classes.
# - local_to_global_2024 maps local -> global six-class id.
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

need_vars = [
    "df_all_2024",
    "X_2024",
    "Z_full_2024",
    "xgb_potential_2024",
    "clf2_skl_2024",
    "cls_to_id_2024",
    "local_to_global_2024",
    "far_pred_2024_full",
    "bcr_pred_2024_full",
    "data_2024"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.16] Missing required variables: {missing}")

UPDATE_THRESHOLD_2024 = globals().get("UPDATE_THRESHOLD_2024", 0.50)
UPDATE_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)

id_to_cls_2024 = {v: k for k, v in cls_to_id_2024.items()}

X_np_2024 = X_2024.values.astype(np.float32)

scope_mask_2024 = df_all_2024["scope_2017_2024"].values.astype(bool)
base_lu_2017 = df_all_2024["LU_2017"].astype(str).values
true_lu_2024 = df_all_2024["LU_2024"].astype(str).values

base_far_2017 = df_all_2024["FAR_2017"].values.astype(np.float32)
base_bcr_2017 = df_all_2024["BCR_2017"].values.astype(np.float32)

p_update_2024 = xgb_potential_2024.predict_proba(X_np_2024)[:, 1].astype(np.float32)

selected_2024 = np.zeros(len(df_all_2024), dtype=bool)
selected_2024[scope_mask_2024] = p_update_2024[scope_mask_2024] >= UPDATE_THRESHOLD_2024

# ---------- Transform LU prediction with local -> global mapping ----------
pred_transform_local_2024 = clf2_skl_2024.predict(Z_full_2024).astype(int)

pred_transform_global_2024 = np.array([
    local_to_global_2024.get(int(local_id), -1)
    for local_id in pred_transform_local_2024
], dtype=int)

fallback_global_2024 = int(
    pd.Series(df_all_2024.loc[df_all_2024["LU_2024"].isin(list(cls_to_id_2024.keys())), "LU_2024"])
    .map(cls_to_id_2024)
    .dropna()
    .astype(int)
    .mode()
    .iloc[0]
)

pred_transform_global_2024[pred_transform_global_2024 < 0] = fallback_global_2024

pred_lu_transform_2024 = np.array([
    id_to_cls_2024.get(int(i), "缺失")
    for i in pred_transform_global_2024
], dtype=object)

# Diagnostic: this should not silently collapse without being visible
print("\n[15.16] Transform classifier raw predicted LU counts, all cells:")
print(pd.Series(pred_lu_transform_2024).value_counts())

# ---------- FAR/BCR predictions ----------
pred_far_2024 = np.asarray(far_pred_2024_full, dtype=np.float32)
pred_bcr_2024 = np.asarray(bcr_pred_2024_full, dtype=np.float32)

pred_far_2024 = np.clip(pred_far_2024, 0.0, None)
pred_bcr_2024 = np.clip(pred_bcr_2024, 0.0, 1.0)

far_ratio_pred_2017_2024 = np.abs(pred_far_2024 - base_far_2017) / (np.abs(base_far_2017) + 1e-6)
bcr_ratio_pred_2017_2024 = np.abs(pred_bcr_2024 - base_bcr_2017) / (np.abs(base_bcr_2017) + 1e-6)

# ---------- Revised two-line final type ----------
pred_update_type_2017_2024 = np.full(len(df_all_2024), "out_of_scope", dtype=object)
pred_update_type_2017_2024[scope_mask_2024] = "none"

pred_final_lu_2024 = base_lu_2017.copy()

pred_is_transform_2024 = (
    selected_2024
    & scope_mask_2024
    & (pred_lu_transform_2024.astype(str) != base_lu_2017.astype(str))
)

pred_update_type_2017_2024[pred_is_transform_2024] = "transform"
pred_final_lu_2024[pred_is_transform_2024] = pred_lu_transform_2024[pred_is_transform_2024]

pred_intensity_changed_2024 = (
    selected_2024
    & scope_mask_2024
    & (~pred_is_transform_2024)
    & (
        (far_ratio_pred_2017_2024 >= UPDATE_TAU_2024)
        | (bcr_ratio_pred_2017_2024 >= UPDATE_TAU_2024)
    )
)

pred_update_type_2017_2024[pred_intensity_changed_2024] = "renewal"

pred_updated_2017_2024 = np.isin(
    pred_update_type_2017_2024,
    ["transform", "renewal"]
).astype(int)

true_update_type_2017_2024 = df_all_2024["update_type_2017_2024"].astype(str).values
true_updated_2017_2024 = df_all_2024["updated_2017_2024"].values.astype(int)

pred_df_all_2024 = pd.DataFrame({
    "cell_id": df_all_2024["cell_id"].values,
    "LU_2017": base_lu_2017,
    "LU_2024": true_lu_2024,
    "pred_LU_2024": pred_final_lu_2024,
    "pred_transform_LU_2024": pred_lu_transform_2024,
    "pred_transform_local_2024": pred_transform_local_2024,
    "pred_transform_global_2024": pred_transform_global_2024,
    "FAR_2017": base_far_2017,
    "BCR_2017": base_bcr_2017,
    "FAR_2024": df_all_2024["FAR_2024"].values.astype(np.float32),
    "BCR_2024": df_all_2024["BCR_2024"].values.astype(np.float32),
    "pred_FAR_2024": pred_far_2024,
    "pred_BCR_2024": pred_bcr_2024,
    "scope_2017_2024": scope_mask_2024.astype(int),
    "is_scope_2017_2024": scope_mask_2024.astype(bool),
    "p_update_2024": p_update_2024,
    "selected_2024": selected_2024.astype(int),
    "true_update_type_2017_2024": true_update_type_2017_2024,
    "pred_update_type_2017_2024": pred_update_type_2017_2024,
    "updated_2017_2024": true_updated_2017_2024,
    "pred_updated_2017_2024": pred_updated_2017_2024,
    "far_ratio_2017_2024": df_all_2024["far_ratio_2017_2024"].values.astype(np.float32),
    "bcr_ratio_2017_2024": df_all_2024["bcr_ratio_2017_2024"].values.astype(np.float32),
    "pred_far_ratio_2017_2024": far_ratio_pred_2017_2024.astype(np.float32),
    "pred_bcr_ratio_2017_2024": bcr_ratio_pred_2017_2024.astype(np.float32),
})

pred_df_full_2024 = pred_df_all_2024.copy()
pred_df_2024 = pred_df_all_2024.loc[pred_df_all_2024["scope_2017_2024"] == 1].copy()

# ---------- Evaluation ----------
test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
test_scope_mask_2024 = test_mask_np_2024 & scope_mask_2024

eval_df_2024 = pred_df_all_2024.loc[test_scope_mask_2024].copy()

print("\n===== Suzhou 2017 -> 2024 | Revised Two-line Inference =====")
print("UPDATE_THRESHOLD_2024 =", UPDATE_THRESHOLD_2024)
print("UPDATE_TAU_2024       =", UPDATE_TAU_2024)
print("scope cells           =", int(scope_mask_2024.sum()))
print("test scope cells      =", int(test_scope_mask_2024.sum()))

print("\n[Final predicted update type counts, scope only]")
print(pred_df_2024["pred_update_type_2017_2024"].value_counts())

print("\n[Final predicted LU counts among predicted transform cells]")
print(
    pred_df_2024.loc[
        pred_df_2024["pred_update_type_2017_2024"].eq("transform"),
        "pred_LU_2024"
    ].value_counts()
)

if len(eval_df_2024) > 0:
    print("\n[Update potential on scope test]")
    print(classification_report(
        eval_df_2024["updated_2017_2024"],
        eval_df_2024["pred_updated_2017_2024"],
        digits=3,
        zero_division=0
    ))

    print("\n[Update type on scope test]")
    labels_update_type_2024 = ["none", "renewal", "transform"]
    print(classification_report(
        eval_df_2024["true_update_type_2017_2024"],
        eval_df_2024["pred_update_type_2017_2024"],
        labels=labels_update_type_2024,
        digits=3,
        zero_division=0
    ))

    cm_2024 = confusion_matrix(
        eval_df_2024["true_update_type_2017_2024"],
        eval_df_2024["pred_update_type_2017_2024"],
        labels=labels_update_type_2024
    )
    print("\nConfusion matrix labels:", labels_update_type_2024)
    print(cm_2024)

    lu_acc_all_scope_2024 = accuracy_score(
        eval_df_2024["LU_2024"],
        eval_df_2024["pred_LU_2024"]
    )

    transform_eval_2024 = eval_df_2024["true_update_type_2017_2024"].eq("transform")
    if transform_eval_2024.sum() > 0:
        lu_acc_transform_2024 = accuracy_score(
            eval_df_2024.loc[transform_eval_2024, "LU_2024"],
            eval_df_2024.loc[transform_eval_2024, "pred_LU_2024"]
        )
    else:
        lu_acc_transform_2024 = np.nan

    print("\n[LU final accuracy on scope test]")
    print("All scope LU Acc       =", float(lu_acc_all_scope_2024))
    print("True transform LU Acc  =", float(lu_acc_transform_2024))
else:
    print("[15.16] No test scope cells. Skip evaluation.")

print("\npred_df_all_2024:", pred_df_all_2024.shape)

# %% [markdown]
# ## 15.17 可视化

# %%
# 原始代码单元格索引：127
# ============================================================
# 15.17) Scope-limited revised two-line visualization for Suzhou 2017 -> 2024
# Research scope:
# - Only LU_2017 and LU_2024 both in six lineage classes are evaluated / visualized as update types.
# - Out-of-scope cells are shown separately and are not counted as Transform/Renewal/None.
#
# Critical spatial fix:
# - Use grid_clipped_2024 only.
# - Do not use global grid_clipped, because it may come from previous stages.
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

EXPORT_DIR_2024 = os.path.join(DATA_DIR_2024, "Exports_2024", "revised_two_line_2024_scope")
os.makedirs(EXPORT_DIR_2024, exist_ok=True)

# ============================================================
# 0) Required variables and strict spatial alignment
# ============================================================

need_vars = [
    "grid_clipped_2024",
    "df_all_2024",
    "pred_df_all_2024",
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.17] Missing required variables: {missing}. Please run revised Sections 15.4-15.16 first.")

grid_vis_2024 = grid_clipped_2024.copy()
pred_vis_2024 = pred_df_all_2024.copy()

if "cell_id" not in grid_vis_2024.columns:
    raise RuntimeError("[15.17] grid_clipped_2024 missing cell_id.")
if "cell_id" not in df_all_2024.columns:
    raise RuntimeError("[15.17] df_all_2024 missing cell_id.")
if "cell_id" not in pred_vis_2024.columns:
    raise RuntimeError("[15.17] pred_df_all_2024 missing cell_id.")

grid_vis_2024["cell_id"] = grid_vis_2024["cell_id"].astype(int)
df_all_2024["cell_id"] = df_all_2024["cell_id"].astype(int)
pred_vis_2024["cell_id"] = pred_vis_2024["cell_id"].astype(int)

print("[15.17 spatial sanity]")
print("grid_clipped_2024:", len(grid_vis_2024))
print("df_all_2024:", len(df_all_2024))
print("pred_df_all_2024:", len(pred_vis_2024))

grid_ids_2024 = set(grid_vis_2024["cell_id"].tolist())
df_ids_2024 = set(df_all_2024["cell_id"].tolist())
pred_ids_2024 = set(pred_vis_2024["cell_id"].tolist())

missing_df_ids_2024 = grid_ids_2024 - df_ids_2024
missing_pred_ids_2024 = grid_ids_2024 - pred_ids_2024

print("grid ids not in df_all_2024:", len(missing_df_ids_2024))
print("grid ids not in pred_df_all_2024:", len(missing_pred_ids_2024))

if len(missing_df_ids_2024) > 0:
    raise RuntimeError(
        "[15.17] grid_clipped_2024 and df_all_2024 are not aligned. "
        "Please rerun Sections 15.4, 15.5, 15.6 in order."
    )

if len(missing_pred_ids_2024) > 0:
    raise RuntimeError(
        "[15.17] grid_clipped_2024 and pred_df_all_2024 are not aligned. "
        "Please rerun Section 15.16 after 15.6."
    )

# ============================================================
# 1) Plot helpers and colors, strictly following final style
# ============================================================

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

SIX_CN_2024 = globals().get(
    "SIX_CLASSES_CN_2024",
    ["居住类", "商业类", "公服设施类", "公共空间类", "基础设施类", "工业类"]
)

GREY = "#BDBDBD"
OUT_SCOPE_GREY = "#EEEEEE"
FALLBACK = "#CCCCCC"
GREEN = "#2ca02c"
RED = "#d62728"
ORANGE = "#ff7f0e"
BLUE = "#1f77b4"

# ============================================================
# 2) Assemble gdf_map_2024 from the correct 2024 grid
# ============================================================

base_cols_2024 = [
    "cell_id",
    "LU_2004",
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
base_cols_2024 = [c for c in base_cols_2024 if c in df_all_2024.columns]

gdf_map_2024 = (
    grid_vis_2024[["cell_id", "geometry"]]
    .merge(df_all_2024[base_cols_2024], on="cell_id", how="left")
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

if "scope_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["scope_2017_2024"] = (
        gdf_map_2024["LU_2017"].isin(SIX_CN_2024)
        & gdf_map_2024["LU_2024"].isin(SIX_CN_2024)
    ).astype(int)

gdf_map_2024["scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].fillna(0).astype(int)
gdf_map_2024["is_scope_2017_2024"] = gdf_map_2024["scope_2017_2024"].astype(bool)

if "true_update_type_2017_2024" not in gdf_map_2024.columns:
    if "update_type_2017_2024" in gdf_map_2024.columns:
        gdf_map_2024["true_update_type_2017_2024"] = gdf_map_2024["update_type_2017_2024"]
    else:
        raise RuntimeError("[15.17] Missing update_type_2017_2024 / true_update_type_2017_2024.")

if "pred_update_type_2017_2024" not in gdf_map_2024.columns:
    raise RuntimeError("[15.17] Missing pred_update_type_2017_2024. Please run revised Section 15.16 first.")

gdf_map_2024["true_update_type_2017_2024"] = gdf_map_2024["true_update_type_2017_2024"].fillna("out_of_scope")
gdf_map_2024["pred_update_type_2017_2024"] = gdf_map_2024["pred_update_type_2017_2024"].fillna("out_of_scope")

gdf_map_2024["RAW_2017"] = gdf_map_2024["LU_2017"].fillna("缺失").astype(str)
gdf_map_2024["OBS_2024"] = gdf_map_2024["LU_2024"].fillna("缺失").astype(str)

if "pred_LU_2024" not in gdf_map_2024.columns:
    if "pred_lu_2024" in gdf_map_2024.columns:
        gdf_map_2024["pred_LU_2024"] = gdf_map_2024["pred_lu_2024"]
    else:
        raise RuntimeError("[15.17] Missing pred_LU_2024. Please run revised Section 15.16 first.")

gdf_map_2024["pred_LU_2024"] = gdf_map_2024["pred_LU_2024"].fillna(gdf_map_2024["RAW_2017"])

if "pred_FAR_2024" not in gdf_map_2024.columns:
    if "far_pred_2024_full" in globals():
        far_tbl_2024 = pd.DataFrame({
            "cell_id": df_all_2024["cell_id"].values.astype(int),
            "pred_FAR_2024": far_pred_2024_full
        })
        gdf_map_2024 = gdf_map_2024.merge(far_tbl_2024, on="cell_id", how="left")
    else:
        raise RuntimeError("[15.17] Missing pred_FAR_2024 / far_pred_2024_full.")

if "pred_BCR_2024" not in gdf_map_2024.columns:
    if "bcr_pred_2024_full" in globals():
        bcr_tbl_2024 = pd.DataFrame({
            "cell_id": df_all_2024["cell_id"].values.astype(int),
            "pred_BCR_2024": bcr_pred_2024_full
        })
        gdf_map_2024 = gdf_map_2024.merge(bcr_tbl_2024, on="cell_id", how="left")
    else:
        raise RuntimeError("[15.17] Missing pred_BCR_2024 / bcr_pred_2024_full.")

if "far_ratio_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["far_ratio_2017_2024"] = (
        np.abs(gdf_map_2024["FAR_2024"].astype(float) - gdf_map_2024["FAR_2017"].astype(float))
        / (np.abs(gdf_map_2024["FAR_2017"].astype(float)) + 1e-6)
    )

if "bcr_ratio_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["bcr_ratio_2017_2024"] = (
        np.abs(gdf_map_2024["BCR_2024"].astype(float) - gdf_map_2024["BCR_2017"].astype(float))
        / (np.abs(gdf_map_2024["BCR_2017"].astype(float)) + 1e-6)
    )

if "pred_far_ratio_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["pred_far_ratio_2017_2024"] = (
        np.abs(gdf_map_2024["pred_FAR_2024"].astype(float) - gdf_map_2024["FAR_2017"].astype(float))
        / (np.abs(gdf_map_2024["FAR_2017"].astype(float)) + 1e-6)
    )

if "pred_bcr_ratio_2017_2024" not in gdf_map_2024.columns:
    gdf_map_2024["pred_bcr_ratio_2017_2024"] = (
        np.abs(gdf_map_2024["pred_BCR_2024"].astype(float) - gdf_map_2024["BCR_2017"].astype(float))
        / (np.abs(gdf_map_2024["BCR_2017"].astype(float)) + 1e-6)
    )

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

print("\n[15.17 scope sanity after fixed merge]")
print(gdf_map_2024["scope_2017_2024"].value_counts(dropna=False))
print(gdf_map_2024["pred_update_type_2017_2024"].value_counts(dropna=False))

full_gdf_2024 = gdf_map_2024.copy()

# ============================================================
# 3) Map A: Predicted Transform-only LU
# ============================================================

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

# ============================================================
# 4) Map B: Full extent LU
# ============================================================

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

# ============================================================
# 5) Map C: Predicted-updated FAR
# ============================================================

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

# ============================================================
# 6) Map D: Predicted-updated BCR
# ============================================================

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

# ============================================================
# 7) Map E: Predicted update type
# ============================================================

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

# ============================================================
# 8) Map F: Update type correctness
# ============================================================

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

# ============================================================
# 9) Map G: True-transform target LU correctness
# ============================================================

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

# ============================================================
# 10) Maps H-I: FAR/BCR intensity-change correctness
# ============================================================

INTENSITY_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)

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

plotI_2024.loc[scope_mask_2024, "far_ratio_abs_error_2017_2024"] = np.abs(
    pred_far_ratio_2024[scope_mask_2024] - true_far_ratio_2024[scope_mask_2024]
)
plotI_2024.loc[scope_mask_2024, "bcr_ratio_abs_error_2017_2024"] = np.abs(
    pred_bcr_ratio_2024[scope_mask_2024] - true_bcr_ratio_2024[scope_mask_2024]
)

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

# ---------- Map H: Correct / wrong ----------
intensity_relevant_2024 = (
    scope_mask_2024
    & (true_intensity_change_2024 | pred_intensity_change_2024)
)

intensity_correct_2024 = np.zeros(len(plotI_2024), dtype=bool)
intensity_correct_2024[scope_mask_2024] = (
    true_intensity_change_2024[scope_mask_2024]
    == pred_intensity_change_2024[scope_mask_2024]
)

plotI_2024["intensity_correct_2017_2024"] = pd.Series(pd.NA, index=plotI_2024.index, dtype="boolean")
plotI_2024.loc[scope_mask_2024, "intensity_correct_2017_2024"] = intensity_correct_2024[scope_mask_2024]

plotI_2024["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2024.loc[scope_mask_2024, "plot_color_intensity_correct"] = GREY
plotI_2024.loc[intensity_relevant_2024 & intensity_correct_2024, "plot_color_intensity_correct"] = GREEN
plotI_2024.loc[intensity_relevant_2024 & (~intensity_correct_2024), "plot_color_intensity_correct"] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title("FAR/BCR Intensity-change Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage", fontsize=14)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=GREY, edgecolor="none", label="In-scope no intensity change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.09)

outH = os.path.join(EXPORT_DIR_2024, "map_2024_scope_intensity_change_correct_wrong.png")
save_map_2024(fig, outH)

# ---------- Map I: Error type ----------
plotI_2024["intensity_error_type_2017_2024"] = "out_of_scope"

plotI_2024.loc[
    scope_mask_2024 & (~true_intensity_change_2024) & (~pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "true_negative"

plotI_2024.loc[
    scope_mask_2024 & (~true_intensity_change_2024) & (pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "false_positive"

plotI_2024.loc[
    scope_mask_2024 & (true_intensity_change_2024) & (~pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "false_negative"

plotI_2024.loc[
    scope_mask_2024 & (true_intensity_change_2024) & (pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "true_positive"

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

# ============================================================
# 11) Stats + export
# ============================================================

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

n_true_transform_correct = int((mask_true_transform_2024 & correct_transform_lu_2024).sum())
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

# %%
# 原始代码单元格索引：128
# ============================================================
# Re-export 2024 FAR/BCR intensity-change correctness maps
# Match the same visualization/statistical style as 2004 and 2017:
# - Correct intensity-change judgment: green
# - Wrong intensity-change judgment: red
# - Out of scope: light grey
# No separate "in-scope no intensity change" class.
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

EXPORT_DIR_2024 = os.path.join(DATA_DIR_2024, "Exports_2024", "revised_two_line_2024_scope")
os.makedirs(EXPORT_DIR_2024, exist_ok=True)

if "gdf_map_2024" not in globals():
    if "full_gdf_2024" in globals():
        gdf_map_2024 = full_gdf_2024.copy()
    else:
        raise RuntimeError("Missing gdf_map_2024 / full_gdf_2024. Please run revised Section 15.17 first.")

need_cols_2024 = [
    "scope_2017_2024",
    "true_far_ratio_2017_2024",
    "true_bcr_ratio_2017_2024",
    "pred_far_ratio_2017_2024",
    "pred_bcr_ratio_2017_2024",
]
missing_cols_2024 = [c for c in need_cols_2024 if c not in gdf_map_2024.columns]
if missing_cols_2024:
    raise RuntimeError(f"gdf_map_2024 missing columns: {missing_cols_2024}. Please run revised Section 15.17 first.")

GREEN = "#2ca02c"
RED = "#d62728"
OUT_SCOPE_GREY = "#EEEEEE"
GREY = "#BDBDBD"
BLUE = "#1f77b4"
ORANGE = "#ff7f0e"

def place_legend_below_2024_intensity(
    fig,
    ax,
    legend_items,
    ncol=1,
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

def save_map_2024_intensity(fig, out_path):
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved:", out_path)

INTENSITY_TAU_2024 = globals().get("UPDATE_TAU_2024", 0.20)

plotI_2024 = gdf_map_2024.copy()

scope_mask_2024 = (
    plotI_2024["scope_2017_2024"]
    .fillna(0)
    .astype(int)
    .astype(bool)
    .values
)

true_far_ratio_2024 = pd.to_numeric(
    plotI_2024["true_far_ratio_2017_2024"],
    errors="coerce"
).fillna(0).values.astype(np.float32)

true_bcr_ratio_2024 = pd.to_numeric(
    plotI_2024["true_bcr_ratio_2017_2024"],
    errors="coerce"
).fillna(0).values.astype(np.float32)

pred_far_ratio_2024 = pd.to_numeric(
    plotI_2024["pred_far_ratio_2017_2024"],
    errors="coerce"
).fillna(0).values.astype(np.float32)

pred_bcr_ratio_2024 = pd.to_numeric(
    plotI_2024["pred_bcr_ratio_2017_2024"],
    errors="coerce"
).fillna(0).values.astype(np.float32)

true_intensity_change_2024 = (
    (true_far_ratio_2024 >= INTENSITY_TAU_2024)
    | (true_bcr_ratio_2024 >= INTENSITY_TAU_2024)
)

pred_intensity_change_2024 = (
    (pred_far_ratio_2024 >= INTENSITY_TAU_2024)
    | (pred_bcr_ratio_2024 >= INTENSITY_TAU_2024)
)

plotI_2024["true_intensity_change_2017_2024"] = np.where(
    scope_mask_2024,
    true_intensity_change_2024.astype(int),
    -1
)

plotI_2024["pred_intensity_change_2017_2024"] = np.where(
    scope_mask_2024,
    pred_intensity_change_2024.astype(int),
    -1
)

plotI_2024["far_ratio_abs_error_2017_2024"] = np.nan
plotI_2024["bcr_ratio_abs_error_2017_2024"] = np.nan

plotI_2024.loc[scope_mask_2024, "far_ratio_abs_error_2017_2024"] = np.abs(
    pred_far_ratio_2024[scope_mask_2024]
    - true_far_ratio_2024[scope_mask_2024]
)

plotI_2024.loc[scope_mask_2024, "bcr_ratio_abs_error_2017_2024"] = np.abs(
    pred_bcr_ratio_2024[scope_mask_2024]
    - true_bcr_ratio_2024[scope_mask_2024]
)

# ---------- Metrics: same statistical scope as 2004 / 2017 ----------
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

# ---------- Map A: Correct / wrong, same style as 2004 / 2017 ----------
intensity_correct_2024 = np.zeros(len(plotI_2024), dtype=bool)
intensity_correct_2024[scope_mask_2024] = (
    true_intensity_change_2024[scope_mask_2024]
    == pred_intensity_change_2024[scope_mask_2024]
)

plotI_2024["intensity_correct_2017_2024"] = pd.Series(
    pd.NA,
    index=plotI_2024.index,
    dtype="boolean"
)
plotI_2024.loc[scope_mask_2024, "intensity_correct_2017_2024"] = intensity_correct_2024[scope_mask_2024]

plotI_2024["plot_color_intensity_correct"] = OUT_SCOPE_GREY
plotI_2024.loc[
    scope_mask_2024 & intensity_correct_2024,
    "plot_color_intensity_correct"
] = GREEN
plotI_2024.loc[
    scope_mask_2024 & (~intensity_correct_2024),
    "plot_color_intensity_correct"
] = RED

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_correct"], linewidth=0, ax=ax)
ax.set_title(
    "FAR/BCR Intensity-change Prediction Correctness (2017-2024)\nScope: six-lineage to six-lineage",
    fontsize=14
)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="Correct intensity-change judgment"),
    Patch(facecolor=RED, edgecolor="none", label="Wrong intensity-change judgment"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024_intensity(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.08)

outA = os.path.join(EXPORT_DIR_2024, "map_2024_scope_intensity_change_correct_wrong.png")
save_map_2024_intensity(fig, outA)

# ---------- Map B: Error type ----------
plotI_2024["intensity_error_type_2017_2024"] = "out_of_scope"

plotI_2024.loc[
    scope_mask_2024 & (~true_intensity_change_2024) & (~pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "true_negative"

plotI_2024.loc[
    scope_mask_2024 & (~true_intensity_change_2024) & (pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "false_positive"

plotI_2024.loc[
    scope_mask_2024 & (true_intensity_change_2024) & (~pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "false_negative"

plotI_2024.loc[
    scope_mask_2024 & (true_intensity_change_2024) & (pred_intensity_change_2024),
    "intensity_error_type_2017_2024"
] = "true_positive"

ERROR_COLORS_2024 = {
    "true_negative": GREY,
    "false_positive": ORANGE,
    "false_negative": BLUE,
    "true_positive": GREEN,
    "out_of_scope": OUT_SCOPE_GREY,
}

plotI_2024["plot_color_intensity_error_type"] = (
    plotI_2024["intensity_error_type_2017_2024"]
    .map(ERROR_COLORS_2024)
)

fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
plotI_2024.plot(color=plotI_2024["plot_color_intensity_error_type"], linewidth=0, ax=ax)
ax.set_title(
    "FAR/BCR Intensity-change Error Types (2017-2024)\nScope: six-lineage to six-lineage",
    fontsize=14
)
ax.set_axis_off()

legend_items = [
    Patch(facecolor=GREEN, edgecolor="none", label="True positive: true change, predicted change"),
    Patch(facecolor=GREY, edgecolor="none", label="True negative: true no change, predicted no change"),
    Patch(facecolor=ORANGE, edgecolor="none", label="False positive: predicted change only"),
    Patch(facecolor=BLUE, edgecolor="none", label="False negative: missed true change"),
    Patch(facecolor=OUT_SCOPE_GREY, edgecolor="none", label="Out of scope"),
]
place_legend_below_2024_intensity(fig, ax, legend_items, ncol=1, y=-0.012, bottom=0.10)

outB = os.path.join(EXPORT_DIR_2024, "map_2024_scope_intensity_change_error_type.png")
save_map_2024_intensity(fig, outB)

# ---------- Export metrics and attributes ----------
out_report = os.path.join(EXPORT_DIR_2024, "intensity_change_classification_report_2024_scope.txt")
with open(out_report, "w", encoding="utf-8") as f:
    f.write(f"Threshold = {INTENSITY_TAU_2024:.2f}\n")
    f.write(f"Intensity-change Accuracy = {acc_int_2024:.4f}\n")
    f.write(f"FAR change-ratio MAE = {far_ratio_mae_2024:.4f}\n")
    f.write(f"BCR change-ratio MAE = {bcr_ratio_mae_2024:.4f}\n\n")
    f.write(report_int_2024)
    f.write("\n\n")
    f.write(cm_int_2024.to_string())

print("Exported intensity report:", out_report)

out_cm = os.path.join(EXPORT_DIR_2024, "intensity_change_confusion_matrix_2024_scope.csv")
cm_int_2024.to_csv(out_cm, encoding="utf-8-sig")
print("Exported intensity confusion matrix:", out_cm)

out_csv = os.path.join(EXPORT_DIR_2024, "intensity_change_attributes_2024_scope.csv")
plotI_2024.drop(columns="geometry").to_csv(out_csv, index=False, encoding="utf-8-sig")
print("Exported intensity CSV:", out_csv)

intensity_gdf_2024 = plotI_2024.copy()
print("Re-exported 2024 intensity maps with the same style as 2004 and 2017.")

# %% [markdown]
# ## 15.18 shap

# %%
# 原始代码单元格索引：130
# ============================================================
# 15.18) SHAP analysis for 2024 transform-only classifier
# Strictly follows the final three-year 2024 SHAP style:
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
    DATA_DIR_2024,
    "Exports_2024",
    "revised_two_line_2024_scope",
    "SHAP_transform_only"
)
os.makedirs(EXPORT_DIR_2024_SHAP, exist_ok=True)

need_vars = [
    "clf2_skl_2024",
    "Z_full_2024",
    "feat_names_2024",
    "local_to_global_2024",
    "global_to_local_2024",
    "num_local_classes_2024",
    "id_to_cls_2024",
    "data_2024",
    "df_all_2024"
]
missing = [v for v in need_vars if v not in globals()]
if missing:
    raise RuntimeError(f"[15.18] Missing required variables from revised 15.14: {missing}")

test_mask_np_2024 = data_2024.test_mask.cpu().numpy()
transform_test_2024 = df_all_2024["update_type_2017_2024"].values[test_mask_np_2024] == "transform"

Z_te_all_2024 = Z_full_2024[test_mask_np_2024]
y_te_all_2024_global = data_2024.y_cls.cpu().numpy()[test_mask_np_2024]

Z_te_upd_full_2024 = Z_te_all_2024[transform_test_2024]
y_te_upd_global_2024 = y_te_all_2024_global[transform_test_2024]

print("[15.18][SHAP] true transform samples in test:", len(Z_te_upd_full_2024))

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
            id_to_cls_2024[local_to_global_2024[i]],
            id_to_cls_2024[local_to_global_2024[i]]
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

        print("\n[15.18][SHAP] local class names:")
        print(local_class_names_en_2024)

        print("\n[15.18][SHAP] prediction counts on SHAP samples:")
        print(pd.Series([
            local_class_names_en_2024[int(i)]
            for i in y_pred_upd_local_2024[valid_mask_2024]
        ]).value_counts())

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
                id_to_cls_2024[global_c],
                id_to_cls_2024[global_c]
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

        print("Step 15.18 completed: 2024 Transform-only SHAP")
        print("Output:", EXPORT_DIR_2024_SHAP)
        print("Local classes:", local_class_names_en_2024)

# %% [markdown]
# ## 15.19 成本收益

# %%
# 原始代码单元格索引：132
# ============================================================
# 15.21) Cost-benefit evaluation for Suzhou 2017 -> 2024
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
    raise RuntimeError(f"Missing required variables: {missing}. Please run revised Section 15.17 first.")

if "pred_update_type_2017_2024" not in gdf_map_2024.columns:
    raise RuntimeError("gdf_map_2024 does not contain pred_update_type_2017_2024. Please run revised Section 15.17.")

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

base_far_col_2024 = _pick_first_existing_col_2024_cb(cb_input_2024, ["FAR_2017", "far_2017", "FAR2017"])
if base_far_col_2024 is None:
    src_far_col = _pick_first_existing_col_2024_cb(df_all_2024, ["FAR_2017", "far_2017", "FAR2017"])
    if src_far_col is None:
        raise RuntimeError("Cannot find 2017 FAR column in gdf_map_2024 or df_all_2024.")
    cb_input_2024 = cb_input_2024.merge(
        df_all_2024[["cell_id", src_far_col]].rename(columns={src_far_col: "FAR_2017"}),
        on="cell_id",
        how="left"
    )
    base_far_col_2024 = "FAR_2017"

if "pred_FAR_2024" not in cb_input_2024.columns:
    raise RuntimeError("Cannot find pred_FAR_2024. Please run revised Section 15.17 first.")

cost_benefit_gdf_2024, cost_benefit_summary_2024 = evaluate_cost_benefit_scope_revised_two_line_2024(
    gdf=cb_input_2024,
    base_lu_col="RAW_2017",
    final_lu_col="final_LU_2024_map",
    pred_update_type_col="pred_update_type_2017_2024",
    base_far_col=base_far_col_2024,
    final_far_col="pred_FAR_2024",
    export_dir=EXPORT_DIR_CB_2024,
    tag="scope_revised_two_line_2024"
)
