import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gerrychain import Graph, Partition, Election, MarkovChain
from gerrychain.updaters import Tally, cut_edges
from gerrychain.proposals import recom
from gerrychain.constraints import contiguous
from gerrychain.accept import always_accept
from functools import partial
import shapely.wkt  # Added to parse geometries from the JSON
import os

def generate_and_overlay_fair_map(
    precinct_json, 
    ab604_shapefile, 
    node_id_col="SRPREC_KEY", 
    proposal_col="CDDIST", 
    steps=1000
):
    print(f"--- STEP 1: INITIALIZING DATA & GRAPH ---")
    print(f"Loading precinct graph from {precinct_json}...")
    
    # GerryChain JSON matches Graph.from_json
    graph = Graph.from_json(precinct_json)
    
    # Define Updaters
    elections = [Election("PRES24", {"Dem": "PRES24D", "Rep": "PRES24R"})]
    updaters = {
        "cut_edges": cut_edges,
        "population": Tally("TOTPOP", alias="population")
    }
    for election in elections:
        updaters[election.name] = election

    # Build Initial Partition (The Proposed Map)
    initial_partition = Partition(graph, assignment=proposal_col, updaters=updaters)
    ideal_population = sum(initial_partition["population"].values()) / len(initial_partition)

    print("\n--- STEP 2: RUNNING TARGETED MARKOV CHAIN ---")
    # Setup the ReCom Chain
    chain = MarkovChain(
        proposal=partial(recom, pop_col="TOTPOP", pop_target=ideal_population, epsilon=0.05, node_repeats=2),
        constraints=[contiguous],
        accept=always_accept,
        initial_state=initial_partition,
        total_steps=steps
    )

    # King of the Hill Search for the fairest Efficiency Gap
    best_eg_abs = float('inf')
    best_assignment = None
    best_step = 0
    actual_eg = 0

    for i, partition in enumerate(chain):
        current_eg = partition["PRES24"].efficiency_gap()
        
        # If this map is closer to absolute 0 EG, it becomes the new champion
        if abs(current_eg) < best_eg_abs:
            best_eg_abs = abs(current_eg)
            actual_eg = current_eg
            best_step = i
            best_assignment = dict(partition.assignment)
            
        # Optional progress tracker
        if i % 100 == 0:
            print(f"Processed {i} steps... Current Best EG: {actual_eg:.5f}")

    print(f"\n=> Search Complete! Fairest Map found at Step {best_step} (EG: {actual_eg:.5f})")

    print("\n--- STEP 3: RECONSTRUCTING FAIR GEOGRAPHY FROM JSON ---")
    print("Extracting WKT geometries directly from the GerryChain graph...")
    
    # Load the official AB 604 shapefile early so we can borrow its CRS
    ab604_gdf = gpd.read_file(ab604_shapefile)

    # Rebuild the GeoDataFrame entirely from the graph to prevent ID mismatches
    features = []
    for node in graph.nodes:
        node_attrs = graph.nodes[node]
        geom = node_attrs.get("geometry")
        
        # Parse the geometry string into a Shapely object
        if isinstance(geom, str):
            try:
                geom = shapely.wkt.loads(geom)
            except Exception as e:
                print(f"Warning: Could not parse geometry for node {node}: {e}")
                geom = None

        features.append({
            node_id_col: node_attrs.get(node_id_col, node),
            'FAIR_DISTRICT': best_assignment.get(node),
            'geometry': geom
        })
        
    precincts_gdf = gpd.GeoDataFrame(features, geometry='geometry')
    
    # --- ALIGN CRS CAREFULLY ---
    # GerryChain JSONs often lose their CRS metadata, so we assign it from the AB604 map
    if precincts_gdf.crs is None and ab604_gdf.crs is not None:
        print(f"Assigning CRS {ab604_gdf.crs} to the reconstructed fair map...")
        precincts_gdf.set_crs(ab604_gdf.crs, inplace=True, allow_override=True)
    elif precincts_gdf.crs != ab604_gdf.crs:
        print(f"Aligning CRS: Reprojecting fair map to match AB604 ({ab604_gdf.crs})...")
        precincts_gdf = precincts_gdf.to_crs(ab604_gdf.crs)

    # Drop anything without geometry or assignment, then dissolve into the 52 districts
    precincts_gdf = precincts_gdf.dropna(subset=['FAIR_DISTRICT', 'geometry'])
    print("Dissolving precincts into fair districts. This may take a minute...")
    fair_map_gdf = precincts_gdf.dissolve(by='FAIR_DISTRICT').reset_index()

    print("\n--- STEP 4: RENDERING OVERLAY VISUALIZATION ---")
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.title(f"Redistricting Alternative vs. AB 604 Proposal\n"
              f"Algorithmically Generated Fair Plan (Efficiency Gap: {actual_eg:.4f})", 
              fontsize=18, fontweight='bold', pad=15)

    # 1. Plot the Fair Map
    fair_map_gdf.plot(
        ax=ax, 
        column='FAIR_DISTRICT', 
        cmap='tab20', 
        edgecolor='white', 
        linewidth=0.5,
        alpha=0.65 
    )

    # 2. Plot the AB 604 Baseline
    ab604_gdf.plot(
        ax=ax,
        facecolor='none', 
        edgecolor='black',
        linewidth=2.5,
        linestyle='--'
    )

    # 3. Custom Legend
    fair_patch = mpatches.Patch(color='blue', alpha=0.65, label='Fairest Ensemble Map (Solid Colors)')
    ab604_line = plt.Line2D([0], [0], color='black', linewidth=2.5, linestyle='--', label='AB 604 Proposal Boundaries')
    
    plt.legend(handles=[fair_patch, ab604_line], loc='upper right', fontsize=14, frameon=True, shadow=True)

    plt.tight_layout()
    plt.savefig("Final_Fair_Map_vs_AB604_Overlay_Fixed.png", dpi=300, bbox_inches='tight')
    print("=> Success! Visualization saved as 'Final_Fair_Map_vs_AB604_Overlay_Fixed.png'")

if __name__ == "__main__":
    generate_and_overlay_fair_map(
        precinct_json="data/final/CA_VTDs_2024_Connected_Final.json",
        ab604_shapefile="data/ab604_redistricting_file/AB604.shp",
        node_id_col="SRPREC_KEY",
        proposal_col="CDDIST",
        steps=50 # Reduced steps for verification run
    )