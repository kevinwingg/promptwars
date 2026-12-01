# DisasterIQ Incident Assessment & Response Report
**Generated:** 2026-12-01 07:02 UTC  
**Agent Mode:** `rule_based`  
**Damage Model:** `heuristic_fallback`  

## Executive Summary
DisasterIQ assessed 48 buildings, 12 unique georeferenced UAV objects, and 19.7% SAR flood extent. OR-Tools dispatched 3 emergency units covering 33/57 priority demand across top zones.

## Key Metrics
- **Unique Georeferenced UAV Objects:** 12
- **SAR Otsu Flood Threshold:** -17.086 dB (19.7% inundated)
- **Buildings Assessed:** 48 ({'destroyed': 23, 'no-damage': 25})
- **Road Statuses:** {'clear': 23, 'blocked': 15, 'flooded': 2}
- **Dispatch Coverage:** 33/57 demand served by 3 units

## Georeferencing Accuracy (Synthetic Flight Evaluation)
- **Raw Single-Frame:** Mean=4.283 m, RMSE=5.262 m, <=10m=94.55%
- **GCP-Calibrated + Kalman:** Mean=1.735 m, RMSE=2.258 m, Median=1.367 m, P90=3.4 m, <=10m=99.64%

## Top Priority Zones & Factor Breakdown
| Rank | Zone | Priority | +Damage | +Population | +Facilities | -Access | Demand | Land Reachable |
|---:|:---|---:|---:|---:|---:|---:|---:|:---:|
| 1 | Z-15 | 0.843 | +0.400 | +0.250 | +0.200 | -0.007 | 8 | False |
| 2 | Z-16 | 0.575 | +0.385 | +0.198 | +0.000 | -0.007 | 8 | False |
| 3 | Z-10 | 0.459 | +0.348 | +0.124 | +0.000 | -0.013 | 8 | False |
| 4 | Z-11 | 0.336 | +0.213 | +0.125 | +0.118 | -0.120 | 8 | True |
| 5 | Z-06 | 0.321 | +0.240 | +0.093 | +0.000 | -0.013 | 8 | False |
| 6 | Z-12 | 0.170 | +0.186 | +0.115 | +0.000 | -0.131 | 8 | True |

## Explainable Recommendations & Uncertainty Flags
### #1 — Zone Z-15 (Assigned: BOAT-1)
Zone Z-15 ranks #1 (Priority=0.843). Primary driver: structural & road damage. Exact score breakdown: +0.400 from damage (norm=1.00), +0.250 from exposed population (norm=1.00, est. 13069 exposed), +0.200 from vulnerable facilities/detections (norm=1.00), and -0.007 accessibility adjustment (norm=0.05, land_reachable=False). Deployment: BOAT-1 (boat, capacity 8/10) dispatched via flood-capable corridor (1046 m, 13.2 min) because land access is blocked.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.; Zone isolated from standard road network by SAR-detected flooding; boat/air access required.

### #2 — Zone Z-16 (Assigned: None)
Zone Z-16 ranks #2 (Priority=0.575). Primary driver: structural & road damage. Exact score breakdown: +0.385 from damage (norm=0.96), +0.198 from exposed population (norm=0.79, est. 10354 exposed), +0.000 from vulnerable facilities/detections (norm=0.00), and -0.007 accessibility adjustment (norm=0.05, land_reachable=False). Deployment: No unit assigned in current dispatch wave due to fleet capacity/time limits; flagged for immediate secondary wave.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.; Zone isolated from standard road network by SAR-detected flooding; boat/air access required.

### #3 — Zone Z-10 (Assigned: None)
Zone Z-10 ranks #3 (Priority=0.459). Primary driver: structural & road damage. Exact score breakdown: +0.348 from damage (norm=0.87), +0.124 from exposed population (norm=0.50, est. 6501 exposed), +0.000 from vulnerable facilities/detections (norm=0.00), and -0.013 accessibility adjustment (norm=0.09, land_reachable=False). Deployment: No unit assigned in current dispatch wave due to fleet capacity/time limits; flagged for immediate secondary wave.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.; Zone isolated from standard road network by SAR-detected flooding; boat/air access required.

### #4 — Zone Z-11 (Assigned: SUPPLY-1)
Zone Z-11 ranks #4 (Priority=0.336). Primary driver: structural & road damage. Exact score breakdown: +0.213 from damage (norm=0.53), +0.125 from exposed population (norm=0.50, est. 6525 exposed), +0.118 from vulnerable facilities/detections (norm=0.59), and -0.120 accessibility adjustment (norm=0.80, land_reachable=True). Deployment: SUPPLY-1 (supply_truck, capacity 16/16) routed exclusively over clear road segments (1117 m, 21.5 min) avoiding 15 blocked roads.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.

### #5 — Zone Z-06 (Assigned: None)
Zone Z-06 ranks #5 (Priority=0.321). Primary driver: structural & road damage. Exact score breakdown: +0.240 from damage (norm=0.60), +0.093 from exposed population (norm=0.37, est. 4861 exposed), +0.000 from vulnerable facilities/detections (norm=0.00), and -0.013 accessibility adjustment (norm=0.08, land_reachable=False). Deployment: No unit assigned in current dispatch wave due to fleet capacity/time limits; flagged for immediate secondary wave.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.; Zone isolated from standard road network by SAR-detected flooding; boat/air access required.

### #6 — Zone Z-12 (Assigned: SUPPLY-1)
Zone Z-12 ranks #6 (Priority=0.170). Primary driver: structural & road damage. Exact score breakdown: +0.186 from damage (norm=0.46), +0.115 from exposed population (norm=0.46, est. 5996 exposed), +0.000 from vulnerable facilities/detections (norm=0.00), and -0.131 accessibility adjustment (norm=0.87, land_reachable=True). Deployment: SUPPLY-1 (supply_truck, capacity 16/16) routed exclusively over clear road segments (1117 m, 21.5 min) avoiding 15 blocked roads.
- **Uncertainty Flags:** Building damage assessed via heuristic fallback (no xBD weights loaded).; UAV detections include aerial heuristic fallback for synthetic scenes.

## Dispatched Fleet Routes
- **RESCUE-1** (rescue_team): Depot -> Z-14 -> Z-02 -> Depot | Load 9/12 | 3468 m | 25.8 min
- **BOAT-1** (boat): Depot -> Z-15 -> Depot | Load 8/10 | 1046 m | 13.2 min
- **SUPPLY-1** (supply_truck): Depot -> Z-11 -> Z-12 -> Depot | Load 16/16 | 1117 m | 21.5 min