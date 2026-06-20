import json
import sys
import os

# Path provided by the user
FILE_PATH = "/Users/dharidas/projects/CA-gerrychain-data-processor/data/final/CA_VTDs_2024_Connected_Final.json"

def inspect_json(file_path):
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    print(f">> Inspecting {file_path}...")
    
    try:
        # Since the file might be large, we'll try to read it carefully.
        # If it's a standard GeoJSON, it will have a 'features' list.
        with open(file_path, 'r') as f:
            # We use a small trick to find the first feature without loading the whole 700MB+ into memory 
            # if we wanted to be super optimized, but for a one-off inspection script, 
            # standard json.load is often fine on Mac. 
            # However, let's use a slightly more robust way in case it's huge.
            data = json.load(f)
            
        if 'features' in data and len(data['features']) > 0:
            sample_feature = data['features'][0]
            properties = sample_feature.get('properties', {})
            
            print("\n>> Found GeoJSON structure with 'features'.")
            print(f">> Total features: {len(data['features'])}")
            print("\n>> Keys and Sample Values (from first feature):")
            print("-" * 50)
            
            # Sort keys for readability
            for key in sorted(properties.keys()):
                val = properties[key]
                print(f"{key:25} : {val} ({type(val).__name__})")
            
            # Also show some non-property keys if they exist in the feature
            other_keys = [k for k in sample_feature.keys() if k != 'properties']
            if other_keys:
                print("\n>> Other Feature Keys:")
                for k in other_keys:
                    print(f"- {k}")
                    
        else:
            # If it's not a standard GeoJSON, just show top-level keys
            print("\n>> File does not appear to be a standard 'FeatureCollection'.")
            print(">> Top-level keys:")
            for key in data.keys():
                sample = str(data[key])[:100] + "..." if len(str(data[key])) > 100 else data[key]
                print(f"- {key}: {sample}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    inspect_json(FILE_PATH)
