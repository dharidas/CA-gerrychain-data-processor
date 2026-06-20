import geopandas as gpd

files = [
    "data/shp_2024/srprec_state_g24_v01_shp.shp",
    "data/ab604_redistricting_file/AB604.shp"
]

for f in files:
    try:
        gdf = gpd.read_file(f)
        print(f"File: {f}")
        print(f"  CRS: {gdf.crs}")
        print(f"  Bounds: {gdf.total_bounds}")
        print("-" * 30)
    except Exception as e:
        print(f"Error reading {f}: {e}")
