import geopandas as gpd
import pandas as pd
import sys

shapefile_path = "data/shp_2024/srprec_state_g24_v01_shp.shp"
node_id_col = "SRPREC_KEY"

try:
    print(f"Loading shapefile: {shapefile_path}")
    gdf = gpd.read_file(shapefile_path)
    
    print(f"Total rows: {len(gdf)}")
    print(f"Column '{node_id_col}' dtype: {gdf[node_id_col].dtype}")
    
    nan_count = gdf[node_id_col].isna().sum()
    print(f"Number of NaN values in '{node_id_col}': {nan_count}")
    
    if nan_count > 0:
        print("\nRows with NaN:")
        print(gdf[gdf[node_id_col].isna()].head())
    
    print("\nSample values:")
    print(gdf[node_id_col].head(10))
    
except Exception as e:
    print(f"Error: {e}")
