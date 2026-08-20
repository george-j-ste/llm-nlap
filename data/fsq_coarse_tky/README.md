# Foursquare Tokyo Dataset (Coarse-Grained)

Derived from the original Foursquare TKY Check-in Dataset (`dataset_TSMC2014_TKY.txt`), 
from https://sites.google.com/site/yangdingqi/home/foursquare-dataset#h.p_ID_46 (Yang et al., 2014)

Localities are represented at the 8-digit Plus Code grid level (~275m x 275m cells).
Activities are the same as the Foursquare POI categories.
The original dataset has been preprocesssed broadly as per Hong et al., 2023,
https://github.com/mie-lab/location-prediction

## Files

| File | Description |
|------|-------------|
| `train.csv` | Training split (201,853 records, 12,663 trajectories) |
| `val.csv` | Validation split (73,602 records, 5,654 trajectories) |
| `test.csv` | Test split (70,948 records, 5,865 trajectories) |
| `test_small.csv` | Subset of test -- every 20th trajectory by appearance order (3,267 records, 294 trajectories) |
| `loc_act_combo_id_mapping.csv` | Mapping of each `loc_act_combo_id` to its unique (`locality_code`, `activity`) pair (6,011 entries) |

## Dataset Statistics

| Entity | Count |
|--------|-------|
| Users | 1,631 |
| Localities (8-digit Plus Code grid cells) | 2,677 |
| Activities | 180 |
| Locality + Activity combos | 6,011 |

## Column Descriptions

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | User ID (1-indexed, gap-free) |
| `locality_id` | int | Locality ID based on 8-digit Plus Code grid cell (1-indexed, gap-free) |
| `locality_code` | str | 8-digit Plus Code for the locality (e.g., `8Q7XMQ98+`) |
| `locality_mid_lat` | float | Latitude of the Plus Code grid cell center |
| `locality_mid_lon` | float | Longitude of the Plus Code grid cell center |
| `activity_id` | int | Activity (POI category) ID (1-indexed, gap-free) |
| `activity` | str | Human-readable activity name (e.g., "Train Station") |
| `loc_act_combo_id` | int | ID for the (locality, activity) pair (1-indexed, gap-free) |
| `check_in_time_local` | str | Local timestamp, e.g., `2012-04-08 08:33:08` |
| `day_of_the_week` | int | Day of the week (Mon=0, Sun=6) |
| `minutes_since_midnight` | int | Minutes elapsed since midnight (0--1439) |
| `trajectory_id` | str | Trajectory identifier, format `{user_id}_{traj_num}` where `traj_num` is 0-indexed and gap-free per user (e.g., `16_7`) |
