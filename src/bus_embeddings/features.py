# Thesis changes in this file (all listed in thesis/README.md):
#   - corridor column groups use-corridor-l1/l2/l3 (935db8c, 1f000e0, 75db35c, 4d52663, 4f73ed2)
"""Node feature groups.

Maps feature flags (e.g. ``use-osm-length``) to columns of the graph artifact CSVs.
"""
from __future__ import annotations

from typing import Dict, List


# Valhalla road class categories
VALHALLA_ROAD_CLASSES = [
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "service_other",
]

# Lane count categories (1-8)
LANE_COUNT_CATEGORIES = list(range(1, 9))

# POI categories (must match osm_features.py)
POI_CATEGORY_NAMES = [
    "food_drink",
    "shopping",
    "education",
    "healthcare",
    "transport",
    "finance",
    "entertainment",
    "sports_recreation",
    "tourism",
    "services",
    "worship",
    "other_amenity",
]

# Landuse categories (must match census_features.py)
LANDUSE_CATEGORY_NAMES = [
    "residential",
    "commercial",
    "industrial",
    "retail",
    "farmland",
    "forest",
    "recreation",
    "other",
]


# Feature flag -> CSV columns. The order defines the column order of the
# node feature matrices.
FEATURE_GROUPS: Dict[str, List[str]] = {
    # --- OSM link features (from Valhalla) ---
    "use-osm-length": [
        "osm_length",
    ],
    "use-osm-travel-time": [
        "osm_travel_time",
    ],
    "use-osm-speed": [
        "osm_speed",
    ],
    "use-osm-class": [
        f"osm_class_{rc}_frac" for rc in VALHALLA_ROAD_CLASSES
    ],
    "use-osm-lanes": [
        f"osm_lanes_{lc}_frac" for lc in LANE_COUNT_CATEGORIES
    ],
    "use-osm-traffic-lights": [
        "osm_traffic_lights",
    ],
    "use-osm-junctions": [
        "osm_junctions",
    ],
    # --- OSM stop features (from OSMnx) ---
    "use-osm-poi-food-drink": ["osm_poi_food_drink_500m"],
    "use-osm-poi-shopping": ["osm_poi_shopping_500m"],
    "use-osm-poi-education": ["osm_poi_education_500m"],
    "use-osm-poi-healthcare": ["osm_poi_healthcare_500m"],
    "use-osm-poi-transport": ["osm_poi_transport_500m"],
    "use-osm-poi-finance": ["osm_poi_finance_500m"],
    "use-osm-poi-entertainment": ["osm_poi_entertainment_500m"],
    "use-osm-poi-sports-recreation": ["osm_poi_sports_recreation_500m"],
    "use-osm-poi-tourism": ["osm_poi_tourism_500m"],
    "use-osm-poi-services": ["osm_poi_services_500m"],
    "use-osm-poi-worship": ["osm_poi_worship_500m"],
    "use-osm-poi-other-amenity": ["osm_poi_other_amenity_500m"],
    # --- OSM landuse features ---
    "use-osm-landuse": [
        f"osm_landuse_{cat}" for cat in LANDUSE_CATEGORY_NAMES
    ],
    # --- GISCO census features ---
    "use-gisco-density": [
        "gisco_density",
    ],
    # --- GTFS stop features ---
    "use-gtfs-poi-stops": ["gtfs_poi_stops_500m"],
    "use-gtfs-trips": ["gtfs_trips_1d"],
    "use-gtfs-routes": ["gtfs_routes_1d"],
    "use-gtfs-headway": ["gtfs_headway_1d"],
    "use-gtfs-stop-pos": ["gtfs_stop_pos"],
    "use-gtfs-terminus": ["gtfs_is_terminus"],
    # --- GTFS link features ---
    "use-gtfs-link-pos": ["gtfs_link_pos"],
    "use-gtfs-link-frequency": ["gtfs_frequency_1d"],
    # --- Thesis corridor features on links (level 1) ---
    # POI counts per km and land-use shares inside the 100 m corridor around
    # each link's Valhalla path (thesis/features/level1.py build). Only present
    # in the artifact copies made by thesis/graph/add_columns.py; off by
    # default (training/config.py).
    "use-corridor-l1": (
        [f"corridor_poi_{cat}_per_km" for cat in POI_CATEGORY_NAMES]
        + [f"corridor_landuse_{cat}" for cat in LANDUSE_CATEGORY_NAMES]
    ),
    # --- Thesis corridor features on links (level 2) ---
    # 64 PCA numbers from the counts of the most common OSM tags in each
    # link's corridor (thesis/features/level2.py build; already log1p'd, scaled and
    # PCA'd there, so no log or exclude rule). Four versions, one folder each
    # (data/corridor/l2_top{100,500}_{jev,all}), all with these columns.
    "use-corridor-l2": [f"corridor_l2_pca_{i:02d}" for i in range(1, 65)],
    # --- Thesis corridor features on links (level 3) ---
    # 64 Hex2vec numbers: the average of the H3 hexagons the link's corridor
    # covers, weighted by the share of the corridor in each
    # (thesis/features/level3.py train; learned from log1p tag counts, so no log or exclude rule). Six
    # versions, one folder each (data/corridor/l3_res{8,9,10}_{jev,all}), all
    # with these columns.
    "use-corridor-l3": [f"corridor_l3_{i:02d}" for i in range(1, 65)],
}


def get_enabled_columns(
    feature_config: Dict[str, bool],
    available_columns: List[str],
) -> List[str]:
    """Return columns enabled by ``feature_config`` that exist in ``available_columns``."""
    missing_flags = set(FEATURE_GROUPS) - set(feature_config)
    if missing_flags:
        raise ValueError(f"Feature config is missing flags: {sorted(missing_flags)}")

    available_set = set(available_columns)
    return [
        col
        for flag, columns in FEATURE_GROUPS.items()
        if feature_config[flag]
        for col in columns
        if col in available_set
    ]
