#!/usr/bin/env python3
"""
remove_overlaps.py
-------------------
Removes overlapping polygons from a crop ground-truth shapefile to prevent
spatial data leakage during cross-validation.

Why this is needed:
  If two crop polygons overlap geographically, they might end up in BOTH the
  training and test sets during spatial CV. The model would then be "cheating"
  by seeing test-set pixels during training. This script removes all overlapping
  duplicates, keeping only the first non-overlapping polygon.

Algorithm:
  1. Build a spatial index (R-tree) for fast bounding-box intersection checks
  2. For each polygon, find all candidates whose bounding boxes overlap
  3. For each candidate, check exact geometric intersection
  4. If two polygons truly intersect, mark the second one for removal
  5. Save the cleaned shapefile with overlaps removed

KNOWN LIMITATION: Paths are hardcoded (see docs/bugneedtofix.txt).
When processing a different dataset, edit lines 6-7 manually.

Input:  /home/priyanka/UP_cm/Rabi_gt_2024.shp
Output: /home/priyanka/UP_cm/Rabi_gt_2024_cleaned.shp

Usage (on server):
    cd crop_ml_experiments
    python scripts/remove_overlaps.py
"""
import geopandas as gpd
from tqdm import tqdm

# 1. File Paths
# Change these paths if you are running this locally instead of the server
input_shp = "/home/priyanka/UP_cm/Rabi_gt_2024.shp"
output_shp = "/home/priyanka/UP_cm/Rabi_gt_2024_cleaned.shp"

def main():
    print(f"📂 Loading shapefile: {input_shp}")
    gdf = gpd.read_file(input_shp)
    print(f"Total starting polygons: {len(gdf)}")

    # 2. Track which polygons to keep and which to drop
    dropped_indices = set()
    clean_indices = []

    print("🏗️ Building spatial index for fast intersection checking...")
    sindex = gdf.sindex

    # 3. Loop through and eliminate overlaps
    print("🔍 Scanning for overlapping polygons to prevent spatial leakage...")
    for idx, row in tqdm(gdf.iterrows(), total=len(gdf)):
        if idx in dropped_indices:
            continue  # Skip if we already marked this as an overlap

        # Keep this polygon
        clean_indices.append(idx)

        # Find neighbors that might overlap (using fast bounding box check)
        possible_matches_index = list(sindex.intersection(row.geometry.bounds))

        # Check exact mathematical intersection
        for match_idx in possible_matches_index:
            if match_idx != idx and match_idx not in dropped_indices:
                if row.geometry.intersects(gdf.loc[match_idx, 'geometry']):
                    # It overlaps! Mark the duplicate/overlapping polygon to be dropped
                    dropped_indices.add(match_idx)

    # 4. Save the newly cleaned dataset
    clean_gdf = gdf.loc[clean_indices]
    
    print("\n✅ Filtering Complete!")
    print(f"🗑️ Removed {len(dropped_indices)} overlapping/leaking polygons.")
    print(f"🎯 New clean polygon count: {len(clean_gdf)}")

    print(f"💾 Saving cleaned shapefile to {output_shp}...")
    # Optional: ensure CRS is standard WGS84 before saving
    if clean_gdf.crs and clean_gdf.crs.to_epsg() != 4326:
        clean_gdf = clean_gdf.to_crs(epsg=4326)
        
    clean_gdf.to_file(output_shp)
    print("Done! You can now use this new shapefile for GEE extraction.")

if __name__ == "__main__":
    main()
