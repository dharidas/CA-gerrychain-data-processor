import geopandas as gpd
from gerrychain import Graph
import sys
import os

VTD_JSON = "data/CA_VTDs_2024.json"

def debug():
    print(f">> Loading GeoDataFrame from {VTD_JSON}...")
    try:
        # Load only a subset of columns to save memory/time if needed
        gdf = gpd.read_file(VTD_JSON)
        print(f">> GDF loaded. Shape: {gdf.shape}")
        print(f">> GDF columns: {gdf.columns.tolist()}")
    except Exception as e:
        print(f">> GDF loading failed: {e}")
        return

    print(">> Attempting to create GerryChain Graph from GDF...")
    try:
        # GerryChain Graph.from_geodataframe is often better than from_file for debugging
        graph = Graph.from_geodataframe(gdf)
        print(f">> Graph created with {len(graph.nodes)} nodes and {len(graph.edges)} edges.")
    except Exception as e:
        print(f">> Graph creation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug()
