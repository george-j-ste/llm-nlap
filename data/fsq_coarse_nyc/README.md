# Foursquare NYC Dataset (Coarse-Grained)

Derived from the original Foursquare NYC Check-in Dataset (`dataset_TSMC2014_NYC.txt`), 
from https://sites.google.com/site/yangdingqi/home/foursquare-dataset#h.p_ID_46 (Yang et al., 2014)

Localities are represented at the 8-digit Plus Code grid level (~275m x 275m cells).
Activities are the same as the Foursquare POI categories.
The original dataset has been preprocesssed broadly as per Hong et al., 2023,
https://github.com/mie-lab/location-prediction

## Files

| File | Description |
|------|-------------|
| `train.csv` | Training split (55,074 records, 3,232 trajectories) |
| `val.csv` | Validation split (15,086 records, 1,422 trajectories) |
| `test.csv` | Test split (16,325 records, 1,546 trajectories) |
| `test_small.csv` | Subset of test -- every 5th trajectory by appearance order (3,092 records, 310 trajectories) |
| `loc_act_combo_id_mapping.csv` | Mapping of each `loc_act_combo_id` to its unique (`locality_code`, `activity`) pair (3,871 entries) |

## Dataset Statistics

| Entity | Count |
|--------|-------|
| Users | 522 |
| Localities (8-digit Plus Code grid cells) | 2,037 |
| Activities | 197 |
| Locality + Activity combos | 3,871 |

## Column Descriptions

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | User ID (1-indexed, gap-free) |
| `locality_id` | int | Locality ID based on 8-digit Plus Code grid cell (1-indexed, gap-free) |
| `locality_code` | str | 8-digit Plus Code for the locality (e.g., `87G8R385+`) |
| `locality_mid_lat` | float | Latitude of the Plus Code grid cell center |
| `locality_mid_lon` | float | Longitude of the Plus Code grid cell center |
| `activity_id` | int | Activity (POI category) ID (1-indexed, gap-free) |
| `activity` | str | Human-readable activity name (e.g., "Church") |
| `loc_act_combo_id` | int | ID for the (locality, activity) pair (1-indexed, gap-free) |
| `check_in_time_local` | str | Local timestamp, e.g., `2012-11-09 21:54:47` |
| `day_of_the_week` | int | Day of the week (Mon=0, Sun=6) |
| `minutes_since_midnight` | int | Minutes elapsed since midnight (0--1439) |
| `trajectory_id` | str | Trajectory identifier, format `{user_id}_{traj_num}` where `traj_num` is 0-indexed and gap-free per user (e.g., `16_7`) |

