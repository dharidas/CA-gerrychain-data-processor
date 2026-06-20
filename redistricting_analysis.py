import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, chi
import json
import os
import sys
import geopandas as gpd
from gerrychain import Graph, Partition, MarkovChain, Election
from gerrychain.updaters import Tally, cut_edges
from gerrychain.proposals import recom
from gerrychain.accept import always_accept
from gerrychain.constraints import contiguous, UpperBound
from functools import partial

# Paths
VTD_JSON = "data/CA_withCDDIST_VTDs_2024_compact.json"

def calculate_partisan_metrics(partition):
    """
    Calculate partisan metrics for a given partition.
    Metrics: Efficiency Gap (EG), Mean-Median (MM), Declination (DEC), Lopsided Wins (LW)
    """
    election = partition["pres24"]
    d_shares = election.percents("PRES24D")
    d_votes = election.votes("PRES24D")
    r_votes = election.votes("PRES24R")
    total_votes = [d + r for d, r in zip(d_votes, r_votes)]
    
    # Filter out empty districts if any
    total_state_votes = sum(total_votes)
    if total_state_votes == 0: return np.zeros(4)

    # 1. Efficiency Gap
    wasted_d = 0
    wasted_r = 0
    for d, r, t in zip(d_votes, r_votes, total_votes):
        if t == 0: continue
        win_threshold = t / 2
        if d > r:
            wasted_d += d - win_threshold
            wasted_r += r
        else:
            wasted_r += r - win_threshold
            wasted_d += d
    eg = (wasted_r - wasted_d) / total_state_votes
    
    # 2. Mean-Median
    mm = np.median(d_shares) - np.mean(d_shares)
    
    # 3. Lopsided Wins
    dem_wins = [s for s in d_shares if s > 0.5]
    rep_wins = [1-s for s in d_shares if s <= 0.5]
    lw = np.mean(dem_wins) - np.mean(rep_wins) if dem_wins and rep_wins else 0
    
    # 4. Declination
    loss_shares = [s for s in d_shares if s <= 0.5]
    win_shares = [s for s in d_shares if s > 0.5]
    if loss_shares and win_shares:
        mean_loss = np.mean(loss_shares)
        mean_win = np.mean(win_shares)
        dec = (2 / np.pi) * (np.arctan((mean_win - 0.5) / (0.5 - mean_loss)))
    else:
        dec = 0
        
    return np.array([eg, mm, dec, lw])

def calculate_mahalanobis(data, point, mean=None, inv_cov=None):
    if mean is None:
        mean = np.mean(data, axis=0)
    if inv_cov is None:
        cov = np.cov(data, rowvar=False)
        cov += np.eye(cov.shape[0]) * 1e-6
        inv_cov = np.linalg.inv(cov)
    
    diff = point - mean
    return np.sqrt(np.dot(np.dot(diff, inv_cov), diff.T))

def run_analysis(n_steps=50):
    print(f">> Loading GeoDataFrame from {VTD_JSON}...")
    try:
        gdf = gpd.read_file(VTD_JSON)
        # Filter out nodes with no district assignment BEFORE building graph
        # This is more efficient and avoids orphan nodes in the dual graph
        initial_count = len(gdf)
        gdf = gdf[gdf["CDDIST"] != 0].copy()
        print(f">> Removed {initial_count - len(gdf)} unassigned precincts.")
        sys.stdout.flush()
        
        # Ensure TOTPOP is positive
        gdf["TOTPOP"] = gdf["TOTPOP"].apply(lambda x: max(x, 1e-6))
        
        # FIX: Repair invalid geometries (important for GerryChain graph construction)
        print(">> Repairing invalid geometries...")
        gdf["geometry"] = gdf["geometry"].buffer(0)
        sys.stdout.flush()
        
    except Exception as e:
        print(f"Error loading or filtering data: {e}")
        return

    print(">> Building Dual Graph (this may take a minute)...")
    try:
        graph = Graph.from_geodataframe(gdf)
        print(f">> Graph built with {len(graph.nodes)} nodes and {len(graph.edges)} edges.")
        sys.stdout.flush()
    except Exception as e:
        print(f"Error building graph: {e}")
        return

    print(">> Setting up GerryChain updaters and partition...")
    election = Election("pres24", {"PRES24D": "PRES24D", "PRES24R": "PRES24R"})
    
    updaters = {
        "population": Tally("TOTPOP", alias="population"),
        "pres24": election,
        "cut_edges": cut_edges
    }
    
    initial_partition = Partition(graph, "CDDIST", updaters)
    official_metrics = calculate_partisan_metrics(initial_partition)
    
    print(f">> Official Metrics: EG={official_metrics[0]:.4f}, MM={official_metrics[1]:.4f}, DEC={official_metrics[2]:.4f}, LW={official_metrics[3]:.4f}")
    sys.stdout.flush()

    print(f">> Running ReCom ensemble ({n_steps} steps)...")
    sys.stdout.flush()
    ideal_pop = sum(graph.nodes[n]["TOTPOP"] for n in graph.nodes) / len(initial_partition)
    proposal = partial(recom, pop_col="TOTPOP", pop_target=ideal_pop, epsilon=0.03, node_repeats=1)
    
    ensemble_metrics = []
    chain = MarkovChain(
        proposal=proposal,
        constraints=[
            contiguous,
            UpperBound(lambda p: p["population"], ideal_pop * 1.1)
        ],
        accept=always_accept,
        initial_state=initial_partition,
        total_steps=n_steps
    )
    
    for i, partition in enumerate(chain):
        metrics = calculate_partisan_metrics(partition)
        ensemble_metrics.append(metrics)
        if (i+1) % 5 == 0:
            print(f"   Step {i+1}/{n_steps} complete")
            sys.stdout.flush()
            
    ensemble_data = np.array(ensemble_metrics)
    
    print(">> Performing Mahalanobis Outlier Analysis...")
    mean_obs = np.mean(ensemble_data, axis=0)
    cov_obs = np.cov(ensemble_data, rowvar=False)
    cov_obs += np.eye(cov_obs.shape[0]) * 1e-6
    inv_cov_obs = np.linalg.inv(cov_obs)
    
    proposed_distance = calculate_mahalanobis(None, official_metrics, mean_obs, inv_cov_obs)
    ensemble_distances = np.array([calculate_mahalanobis(None, pt, mean_obs, inv_cov_obs) for pt in ensemble_data])
    
    percentile = np.sum(ensemble_distances < proposed_distance) / len(ensemble_distances) * 100
    dof = len(official_metrics)
    p_value = 1 - chi2.cdf(proposed_distance**2, dof)
    
    print("\nRedistricting Analysis Results (Official CDDIST vs Ensemble)")
    print("------------------------------------------------------------")
    print(f"Mahalanobis Distance: {proposed_distance:.4f}")
    print(f"Ensemble Average Distance: {np.mean(ensemble_distances):.4f}")
    print(f"Percentile: {percentile:.2f}%")
    print(f"P-value (df={dof}): {p_value:.6f}")
    
    if p_value < 0.05:
        print("RESULT: The official CDDIST map is a STATISTICAL OUTLIER (p < 0.05)")
    else:
        print("RESULT: The official CDDIST map is within the expected range.")

    plt.figure(figsize=(10, 6))
    plt.hist(ensemble_distances, bins=20, color='skyblue', alpha=0.7, label='Ensemble Distances', density=True)
    plt.axvline(proposed_distance, color='red', linestyle='dashed', linewidth=2, label=f'Official CDDIST ({proposed_distance:.2f})')
    
    x = np.linspace(0, np.max(ensemble_distances) * 1.2, 100)
    plt.plot(x, chi.pdf(x, dof), 'k-', lw=2, label=f'Theoretical Chi (df={dof})')
    
    plt.title('Outlier Analysis: Official Plan vs Simulated Ensemble')
    plt.xlabel('Mahalanobis Distance')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('redistricting_outlier_analysis.png')
    print("\nVisualization saved as 'redistricting_outlier_analysis.png'")

if __name__ == "__main__":
    print(">> Script started.")
    sys.stdout.flush()
    # Run a 200-step ReCom ensemble for official vs ensemble comparison
    run_analysis(n_steps=200)
