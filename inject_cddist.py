import pandas as pd
import json
import sys

# Paths
AB604_CSV = "data/AB604.csv"
CROSSWALK_CSV = "data/state_g24_sr_blk_map (1).csv"
VTD_JSON = "data/CA_VTDs_2024.json"
OUTPUT_JSON = "data/CA_withCIDST_VTDs_2024.json"

def log(msg):
    print(f">> {msg}")
    sys.stdout.flush()

def inject_cddist():
    # 1. Load AB604 (Block -> District)
    log("Loading AB604.csv...")
    # No header, Col 0: BlockKey, Col 1: District
    ab604_df = pd.read_csv(AB604_CSV, header=None, dtype={0: str, 1: str})
    ab604_df.columns = ['BLOCK_KEY', 'CDDIST']
    
    # 2. Load Crosswalk (Block -> SRPREC)
    log("Loading crosswalk...")
    cw_df = pd.read_csv(CROSSWALK_CSV, dtype={'BLOCK_KEY': str, 'SRPREC_KEY': str})
    
    # 3. Merge AB604 and Crosswalk
    log("Merging AB604 and crosswalk...")
    merged_df = pd.merge(cw_df[['BLOCK_KEY', 'SRPREC_KEY']], ab604_df, on='BLOCK_KEY', how='inner')
    
    # 4. Aggregate to SRPREC_KEY level
    # An SRPREC might span multiple blocks. We take the most common CDDIST for each SRPREC.
    log("Aggregating CDDIST to SRPREC level...")
    # Group by SRPREC_KEY and get the mode of CDDIST
    prec_cddist = merged_df.groupby('SRPREC_KEY')['CDDIST'].agg(lambda x: x.mode()[0]).reset_index()
    cddist_map = dict(zip(prec_cddist['SRPREC_KEY'], prec_cddist['CDDIST']))
    
    log(f"Mapped {len(cddist_map)} SRPRECs to CDDIST.")
    
    # 5. Load and Inject into JSON
    log(f"Loading {VTD_JSON}...")
    with open(VTD_JSON, 'r') as f:
        vtd_data = json.load(f)
    
    count = 0
    missing = 0
    for feature in vtd_data['features']:
        srprec_key = feature['properties'].get('SRPREC_KEY')
        if srprec_key and srprec_key in cddist_map:
            feature['properties']['CDDIST'] = int(cddist_map[srprec_key])
            count += 1
        else:
            feature['properties']['CDDIST'] = 0  # Default for missing
            missing += 1
            
    log(f"Injected CDDIST into {count} features. {missing} features had no mapping.")
    
    # 6. Save
    log(f"Saving to {OUTPUT_JSON} (pretty-formatted)...")
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(vtd_data, f, indent=2)
    
    log("Success!")

if __name__ == "__main__":
    inject_cddist()
