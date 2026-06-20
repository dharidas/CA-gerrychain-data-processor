import pandas as pd
import geopandas as gpd
import os
import sys

# Paths
CENSUS_GEO = "data/census_2020/cageo2020.pl"
CENSUS_SEG1 = "data/census_2020/ca000012020.pl"
CENSUS_SEG2 = "data/census_2020/ca000022020.pl"
CROSSWALK = "data/state_g24_sr_blk_map (1).csv"
SOV_DATA = "data/sov_2024/state_g24_sov_data_by_g24_srprec.csv"
SHAPEFILE = "data/shp_2024/srprec_state_g24_v01_shp.shp"
OUTPUT_JSON = "data/CA_VTDs_2024.json"

def log(msg):
    print(f">> {msg}")
    sys.stdout.flush()

def process_data():
    # 1. Load Census Geography
    log("Loading Census Geography...")
    geo_df = pd.read_csv(CENSUS_GEO, sep="|", header=None, low_memory=False, dtype=str, encoding='latin-1')
    
    # 7: LOGRECNO, 8: FULL_GEOID, 2: SUMLEV, 84: ALAND, 85: AWATER, 94: FUNCSTAT
    geo_map = geo_df[geo_df[2] == '750'][[7, 8, 84, 85, 94]].rename(columns={
        7: 'LOGRECNO', 
        8: 'FULL_GEOID',
        84: 'ALAND20',
        85: 'AWATER20',
        94: 'FUNCSTAT20'
    })
    geo_map['GEOID'] = geo_map['FULL_GEOID'].str[-15:]
    
    # 2. Load Census Demographics
    log("Loading Census Segment 1 (Race/Hisp)...")
    s1_df = pd.read_csv(CENSUS_SEG1, sep="|", header=None, low_memory=False, dtype={4: str}, encoding='latin-1')
    s1_data = s1_df[[4, 5, 77, 80, 81, 83]].rename(columns={
        4: 'LOGRECNO', 5: 'TOTPOP', 77: 'HISP', 80: 'NH_WHITE', 81: 'NH_BLACK', 83: 'NH_ASIAN'
    })
    
    log("Loading Census Segment 2 (VAP)...")
    s2_df = pd.read_csv(CENSUS_SEG2, sep="|", header=None, low_memory=False, dtype={4: str}, encoding='latin-1')
    s2_data = s2_df[[4, 5, 77]].rename(columns={
        4: 'LOGRECNO', 5: 'TOTVAP', 77: 'HVAP'
    })
    
    census_merged = pd.merge(geo_map, s1_data, on='LOGRECNO')
    census_merged = pd.merge(census_merged, s2_data, on='LOGRECNO')
    
    # Ensure numeric
    cols_to_sum = ['TOTPOP', 'HISP', 'NH_WHITE', 'NH_BLACK', 'NH_ASIAN', 'TOTVAP', 'HVAP', 'ALAND20', 'AWATER20']
    for col in cols_to_sum:
        census_merged[col] = pd.to_numeric(census_merged[col], errors='coerce').fillna(0)

    # 3. Load Crosswalk
    log("Loading Crosswalk and applying weights...")
    cw_df = pd.read_csv(CROSSWALK, dtype={'BLOCK_KEY': str, 'SRPREC_KEY': str})
    cw_df['BLOCK_KEY'] = cw_df['BLOCK_KEY'].str.zfill(15)
    
    block_precinct = pd.merge(census_merged, cw_df[['BLOCK_KEY', 'SRPREC_KEY', 'PCTBLK']], left_on='GEOID', right_on='BLOCK_KEY')
    
    for col in cols_to_sum:
        block_precinct[f'ALLOC_{col}'] = block_precinct[col] * (block_precinct['PCTBLK'] / 100.0)
    
    # 4. Aggregate
    log("Aggregating Demographics and Areas...")
    agg_dict = {f'ALLOC_{col}': 'sum' for col in cols_to_sum}
    prec_dem = block_precinct.groupby('SRPREC_KEY').agg(agg_dict).reset_index()
    prec_dem.rename(columns={f'ALLOC_{col}': col for col in cols_to_sum}, inplace=True)
    
    # 5. Load SOV Data
    log("Loading SOV Data...")
    sov_df = pd.read_csv(SOV_DATA, dtype={'SRPREC_KEY': str})
    sov_subset = sov_df[['SRPREC_KEY', 'PRSDEM01', 'PRSREP01']].copy()
    sov_subset.rename(columns={'PRSDEM01': 'PRES24D', 'PRSREP01': 'PRES24R'}, inplace=True)
    sov_subset['PRES24D'] = pd.to_numeric(sov_subset['PRES24D'], errors='coerce').fillna(0)
    sov_subset['PRES24R'] = pd.to_numeric(sov_subset['PRES24R'], errors='coerce').fillna(0)
    
    prec_combined = pd.merge(prec_dem, sov_subset, on='SRPREC_KEY', how='outer').fillna(0)

    # 6. Load Geometry and Calculate spatial tags
    log("Loading Shapefile and calculating spatial metadata...")
    gdf = gpd.read_file(SHAPEFILE)
    gdf['SRPREC_KEY'] = gdf['SRPREC_KEY'].astype(str)
    
    # Calculate area (CA Albers EPSG:3310)
    log("Calculating projected area...")
    gdf_proj = gdf.to_crs("epsg:3310")
    gdf['area'] = gdf_proj.geometry.area
    
    # Lat/Lon Centroids
    log("Calculating centroids...")
    # Get centroids in projected CRS for precision, then back to 4326
    proj_centroids = gdf_proj.geometry.centroid
    wgs_centroids = gpd.GeoSeries(proj_centroids, crs="epsg:3310").to_crs("epsg:4326")
    
    gdf['INTPTLAT20'] = wgs_centroids.y.map(lambda x: f"+{x:.8f}" if x >= 0 else f"{x:.8f}")
    gdf['INTPTLON20'] = wgs_centroids.x.map(lambda x: f"+{x:.8f}" if x >= 0 else f"{x:.8f}")
    
    gdf['FUNCSTAT20'] = 'S'
    gdf['NAME20'] = gdf['SRPREC_KEY']
    
    # 7. Final Join
    log("Final Merge...")
    final_gdf = gdf.merge(prec_combined, on='SRPREC_KEY', how='left').fillna(0)
    
    # 8. Save
    log(f"Saving to {OUTPUT_JSON}...")
    # Drop rows without geometry if they exist
    final_gdf = final_gdf[~final_gdf.geometry.is_empty]
    
    final_gdf.to_file(OUTPUT_JSON, driver='GeoJSON')
    log("Success!")

if __name__ == "__main__":
    process_data()
