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
import statistics
import numpy as np

# ==========================================
# COMPOSITE SCORING FUNCTIONS
# ==========================================

def MOPA_Score(partition):
    election_results = partition["PRES24"]
    eff_gap = election_results.efficiency_gap()
    mean_med = election_results.mean_median()
    partisan_bias = election_results.partisan_bias()
    return -(abs(eff_gap) + abs(mean_med) + abs(partisan_bias))

def minority_pop_share(partition):
    shares = []
    for d in partition.parts:
        minority_pop = (
            partition["NON_HISP_BLACK_POP"][d] + 
            partition["NON_HISP_ASIAN_POP"][d] + 
            partition["HISP_POP"][d]
        )
        total_pop = partition["population"][d]
        if total_pop > 0:
            shares.append(minority_pop / total_pop)
        else:
            shares.append(0)
    if len(shares) < 2:
        return 0
    return statistics.stdev(shares)

def declination_score(partition):
    dem_shares = sorted(list(partition["PRES24"].percents("Dem")))
    wins = [v for v in dem_shares if v > 0.5]
    losses = [v for v in dem_shares if v < 0.5] 

    if not wins or not losses:
        return 0.0  

    vw = sum(wins) / len(wins)
    vl = sum(losses) / len(losses)
    nd = len(wins)
    nr = len(losses)
    n = len(partition.parts)

    theta_loss = (0.5 - vl) / (nr/n)
    theta_win = (vw - 0.5) / (nd/n)
    return 2 * (theta_win - theta_loss) / (np.pi)

def lops_wins(partition):
    avg_win_margin_dem = 0
    avg_win_margin_repub = 0
    nd = 0
    nr = 0
    
    # These return tuples, e.g., (0.45, 0.60, 0.55, ...)
    dem_tuple = partition["PRES24"].percents("Dem")
    rep_tuple = partition["PRES24"].percents("Rep")

    # Iterate through the indices of the tuple
    for i in range(len(dem_tuple)):
        d_share = dem_tuple[i]
        r_share = rep_tuple[i]

        if d_share > r_share:
            avg_win_margin_dem += (d_share - r_share)
            nd += 1
        elif r_share > d_share:
            avg_win_margin_repub += (r_share - d_share)
            nr += 1
            
    res_dem = avg_win_margin_dem / nd if nd > 0 else 0
    res_repub = avg_win_margin_repub / nr if nr > 0 else 0
    return res_dem - res_repub

def score_function(partition):
    return (0.25 * MOPA_Score(partition)) + (0.25 * minority_pop_share(partition)) + (0.25 * lops_wins(partition)) + (0.25 * declination_score(partition))

# ==========================================
# MAIN GERRYCHAIN PIPELINE
# ==========================================

def generate_and_overlay_fair_map(
    precinct_json, 
    base_shapefile, 
    ab604_shapefile, 
    node_id_col="SRPREC_KEY", 
    proposal_col="CDDIST", 
    steps=1000
):
    print(f"--- STEP 1: INITIALIZING DATA & GRAPH ---")
    graph = Graph.from_json(precinct_json)
    
    elections = [Election("PRES24", {"Dem": "PRES24D", "Rep": "PRES24R"})]
    updaters = {
        "cut_edges": cut_edges,
        "population": Tally("TOTPOP", alias="population"),
        "NON_HISP_BLACK_POP": Tally("NH_BLACK", alias="NON_HISP_BLACK_POP"),
        "NON_HISP_ASIAN_POP": Tally("NH_ASIAN", alias="NON_HISP_ASIAN_POP"),
        "HISP_POP": Tally("HISP", alias="HISP_POP")
    }
    for election in elections:
        updaters[election.name] = election

    initial_partition = Partition(graph, assignment=proposal_col, updaters=updaters)
    ideal_population = sum(initial_partition["population"].values()) / len(initial_partition)

    print("\n--- STEP 2: RUNNING TARGETED MARKOV CHAIN ---")
    chain = MarkovChain(
        proposal=partial(recom, pop_col="TOTPOP", pop_target=ideal_population, epsilon=0.05, node_repeats=2),
        constraints=[contiguous],
        accept=always_accept,
        initial_state=initial_partition,
        total_steps=steps
    )

    best_score_abs = float('inf')
    best_assignment = None
    best_step = 0
    actual_score = 0

    for i, partition in enumerate(chain):
        current_score = score_function(partition)
        
        if abs(current_score) < best_score_abs:
            best_score_abs = abs(current_score)
            actual_score = current_score
            best_step = i
            best_assignment = dict(partition.assignment)
            
        if i % 100 == 0:
            print(f"Processed {i} steps... Current Best Composite Score: {actual_score:.5f}")

    print(f"\n=> Search Complete! Fairest Map found at Step {best_step}")

    print("\n--- STEP 3: RECONSTRUCTING FAIR GEOGRAPHY ---")
    print(f"Loading precinct geometries from {base_shapefile}...")
    precincts_gdf = gpd.read_file(base_shapefile)
    
    # BULLETPROOF MAPPING: Force both sides of the map to act as strings
    precincts_gdf[node_id_col] = precincts_gdf[node_id_col].astype(str)
    
    key_to_district = {}
    for node, dist in best_assignment.items():
        # Get the attribute from the graph and force it to a string
        node_key = graph.nodes[node].get(node_id_col)
        if node_key is not None:
            key_to_district[str(node_key)] = dist

    # Map the dictionaries together
    precincts_gdf['FAIR_DISTRICT'] = precincts_gdf[node_id_col].map(key_to_district)
    
    # Check if the map worked
    mapped_count = precincts_gdf['FAIR_DISTRICT'].notna().sum()
    print(f"Successfully mapped {mapped_count} out of {len(precincts_gdf)} precincts.")
    if mapped_count == 0:
        raise ValueError("CRITICAL ERROR: Mapping failed. The IDs in your JSON graph do not match the IDs in your base shapefile.")

    precincts_gdf = precincts_gdf.dropna(subset=['FAIR_DISTRICT'])
    print("Dissolving precincts... this may take a minute.")
    fair_map_gdf = precincts_gdf.dissolve(by='FAIR_DISTRICT').reset_index()

    print("\n--- STEP 4: RENDERING OVERLAY VISUALIZATION ---")
    ab604_gdf = gpd.read_file(ab604_shapefile)
    
    print(f"Aligning CRS: Reprojecting overlay from {ab604_gdf.crs} to {fair_map_gdf.crs}...")
    ab604_gdf = ab604_gdf.to_crs(fair_map_gdf.crs)

    fig, ax = plt.subplots(figsize=(16, 16))
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.title(f"Redistricting Alternative vs. AB 604 Proposal\n"
              f"Algorithmically Generated Fair Plan (Composite Score: {actual_score:.4f})", 
              fontsize=18, fontweight='bold', pad=15)

    fair_map_gdf.plot(
        ax=ax, 
        column='FAIR_DISTRICT', 
        categorical=True,
        cmap='tab20', 
        edgecolor='white', 
        linewidth=0.3,
        alpha=0.75,
        legend=True,
        legend_kwds={'loc': 'center left', 'bbox_to_anchor': (1, 0.5), 'ncol': 3, 'fontsize': 7, 'title': "District IDs"}
    )

    ab604_gdf.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=2.0, linestyle='-')

    ab604_patch = plt.Line2D([0], [0], color='red', linewidth=2.0, linestyle='-', label='AB 604 Proposal Boundaries')
    plt.legend(handles=[ab604_patch], loc='upper right', fontsize=12, frameon=True, shadow=True)

    plt.tight_layout()
    plt.savefig("Fair_Map_vs_AB604_Composite_Overlay.png", dpi=300, bbox_inches='tight')
    print("=> Success! Visualization saved as 'Fair_Map_vs_AB604_Composite_Overlay.png'")

if __name__ == "__main__":
    generate_and_overlay_fair_map(
        precinct_json="data/final/CA_VTDs_2024_Connected_Final.json",
        base_shapefile="data/shp_2024/srprec_state_g24_v01_shp.shp", # <-- Added back as paint canvas
        ab604_shapefile="data/ab604_redistricting_file/AB604.shp",
        node_id_col="SRPREC_KEY",
        proposal_col="CDDIST",
        steps=10000 
    )