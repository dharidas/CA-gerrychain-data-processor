import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from gerrychain import Graph, Partition, Election, MarkovChain
from gerrychain.updaters import Tally, cut_edges
from gerrychain.proposals import recom
from gerrychain.constraints import contiguous
from gerrychain.accept import always_accept
from functools import partial
import os

def generate_and_overlay_fair_map(
    precinct_geojson, 
    ab604_shapefile, 
    node_id_col="SRPREC_KEY", 
    proposal_col="CDDIST", 
    steps=1000
):
    print(f"--- STEP 1: INITIALIZING DATA & GRAPH ---")
    print(f"Loading precinct graph from {precinct_geojson}...")
    
    # GerryChain JSON matches Graph.from_json
    graph = Graph.from_json(precinct_geojson)
    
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

    print("\n--- STEP 3: RECONSTRUCTING FAIR GEOGRAPHY ---")
    # Load the original precinct shapefile for geometries
    base_shapefile = "data/shp_2024/srprec_state_g24_v01_shp.shp"
    print(f"Loading precinct geometries from {base_shapefile} to dissolve into new map...")
    precincts_gdf = gpd.read_file(base_shapefile)
    
    # --- FIXED MAPPING LOGIC ---
    print("Applying fixed mapping logic (handling string IDs and NaNs)...")
    # Use graph node attributes to create a robust mapping from SRPREC_KEY string to district
    key_to_district = {graph.nodes[node][node_id_col]: dist for node, dist in best_assignment.items()}
    
    # Map onto shapefile/GeoJSON using the string SRPREC_KEY column
    precincts_gdf['FAIR_DISTRICT'] = precincts_gdf[node_id_col].map(key_to_district)
    
    # Drop anything that didn't map (handles NaNs and unassigned areas)
    precincts_gdf = precincts_gdf.dropna(subset=['FAIR_DISTRICT'])
    fair_map_gdf = precincts_gdf.dissolve(by='FAIR_DISTRICT').reset_index()

    print("\n--- STEP 4: RENDERING OVERLAY VISUALIZATION ---")
    # Load the official AB 604 shapefile for the overlay
    ab604_gdf = gpd.read_file(ab604_shapefile)
    
    # --- ALIGN CRS ---
    print(f"Aligning CRS: Reprojecting overlay from {ab604_gdf.crs} to {fair_map_gdf.crs}...")
    ab604_gdf = ab604_gdf.to_crs(fair_map_gdf.crs)

    fig, ax = plt.subplots(figsize=(16, 16))
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.title(f"Redistricting Alternative vs. AB 604 Proposal\n"
              f"Algorithmically Generated Fair Plan (Efficiency Gap: {actual_eg:.4f})", 
              fontsize=18, fontweight='bold', pad=15)

    # 1. Plot the Fair Map (No automatic legend here, we'll build it)
    fair_map_gdf.plot(
        ax=ax, 
        column='FAIR_DISTRICT', 
        categorical=True,
        cmap='tab20', 
        edgecolor='white', 
        linewidth=0.3,
        alpha=0.75
    )

    # 2. Plot the AB 604 Baseline (Solid, thick red line)
    ab604_gdf.plot(
        ax=ax,
        facecolor='none', 
        edgecolor='red', 
        linewidth=2.0,
        linestyle='-', 
        label='AB 604 Proposal'
    )

    # 3. UNIFIED LEGEND
    # Build district patches manually from the colormap
    import matplotlib.colors as mcolors
    cmap = plt.get_cmap('tab20')
    district_ids = sorted(fair_map_gdf['FAIR_DISTRICT'].unique())
    n_districts = len(district_ids)
    
    # Create handles for each district
    # Note: tab20 cycles, so we match that logic
    district_patches = [
        mpatches.Patch(color=cmap(i % 20), label=f"{int(id)}") 
        for i, id in enumerate(district_ids)
    ]
    
    # Add the AB 604 line to the legend handles
    ab604_line = plt.Line2D([0], [0], color='red', linewidth=2.0, linestyle='-', label='AB 604 Proposal')
    
    # First, place the district legend
    dist_legend = ax.legend(
        handles=district_patches, 
        loc='center left', 
        bbox_to_anchor=(1, 0.5), 
        ncol=3, 
        fontsize=7, 
        title="Fair Districts",
        frameon=True, 
        shadow=True
    )
    ax.add_artist(dist_legend) # IMPORTANT: Pin the first legend

    # Second, place the AB 604 legend
    overlay_legend = ax.legend(
        handles=[ab604_line], 
        loc='upper right', 
        fontsize=12, 
        frameon=True, 
        shadow=True
    )

    plt.tight_layout()
    plt.savefig("Fair_Map_vs_AB604_Overlay_eg.png", dpi=300, bbox_inches='tight')
    print("=> Success! Visualization saved as 'Fair_Map_vs_AB604_Overlay_Fixed.png'")
    # plt.show() # Disabled for script mode

if __name__ == "__main__":
    generate_and_overlay_fair_map(
        precinct_geojson="data/final/CA_VTDs_2024_Connected_Final.json",
        ab604_shapefile="data/ab604_redistricting_file/AB604.shp",
        node_id_col="SRPREC_KEY",
        proposal_col="CDDIST",
        steps=10000 # Reduced steps for verification run
    )
