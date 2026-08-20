#!/usr/bin/env python3
"""
Evaluation script for LLM-based locality and activity prediction on a coarse-grained trajectory dataset.

Some parts adapted from the LLM-Mob codebase (https://github.com/xlwang233/LLM-Mob).

Predicts next (locality_code, activity) (top-5) for each trajectory.
Uses Google Gemini 3.0 Flash Preview model with minimal thinking.

Usage (defaults reproduce the runs reported in the paper):
  python llm-nlap.py --city nyc
  python llm-nlap.py --city tky

Requires a Gemini API key, taken from the GEMINI_API_KEY environment variable,
or from a file named api_key_gemini.txt next to this script.

Output per run (inside output/<timestamp>_<city>_<llm_model>/):
  - predictions.csv
  - metrics.txt
  - prompts_responses.txt
  - errors.csv

"""

import os
import csv
import ast
import json
import re
import sys
import time
import argparse
from datetime import datetime

import pandas as pd
from google import genai


# ===========================================================================
# Helper functions
# ===========================================================================

def convert_to_12_hour_clock(minutes):
    """Convert minutes since midnight (0-1439) to 12h format string."""
    if minutes < 0 or minutes >= 1440:
        return "Invalid input. Minutes should be between 0 and 1439."
    hours = minutes // 60
    minutes %= 60
    period = "AM"
    if hours >= 12:
        period = "PM"
    if hours == 0:
        hours = 12
    elif hours > 12:
        hours -= 12
    return f"{hours:02d}:{minutes:02d} {period}"


def int2dow(int_day):
    """Convert day-of-week integer (0=Monday ... 6=Sunday) to name."""
    tmp = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday',
           3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    return tmp[int_day]


# ===========================================================================
# LLM API call
# ===========================================================================

def get_chat_completion(client, prompt, model="gemini-3-flash-preview", max_tokens=16000):
    """Call Google Gemini API.
    Thinking is set to minimal to suppress reasoning tokens on Flash models.
    """
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=max_tokens,
            thinking_config=genai.types.ThinkingConfig(
                thinking_budget=0,
            ),
        ),
    )
    return response


# ===========================================================================
# Prompt construction
# ===========================================================================

def build_top5_fsq_prompt(historical_data, context_stay, target_stay,
                          time_gap_minutes=None):
    """
    Build prompt for top-5 next (locality_code, activity) prediction.
    Uses 4-tuple format: (time, day, locality_code, activity).
    """
    prompt = f"""Predict the locality and activity of this user's next visit. The user's <history> (past visits) and <context> (recent visits) are given below chronologically. Each visit is (time, day, locality_code, activity). Locality codes are Plus Codes.

<history>: {historical_data}
<context>: {context_stay}
<target>: {target_stay}

Predict <next_locality_code> and <next_activity> by considering:
1. Repeated visit patterns at specific times/days
2. Target time and day
3. Most recent locality and activity
4. Frequent localities and activities
5. Recent visits are more likely to be repeated next.

Note: Predicted activities should be in the exact same form/spelling as given in <history> / <context>.

Return JSON: {{"prediction": [top 5 (<next_locality_code>,<next_activity>) tuples by probability], "reason": "concise reasoning for the predictions"}}"""
    return prompt


# ===========================================================================
# Response parsing
# ===========================================================================

def parse_llm_response_tuples(response_text):
    """Parse LLM response to extract list of (locality_code, activity) tuples and reason.

    Returns:
        predictions: list of (locality_code, activity) tuples (up to 5)
        reason: string
    """
    if not response_text or not response_text.strip():
        raise ValueError("Empty response from LLM")

    text = response_text.strip()

    # Strip markdown code blocks if present (```json ... ```)
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Find outermost JSON object (handles nested arrays/brackets)
    brace_start = text.find('{')
    brace_end = text.rfind('}')
    if brace_start != -1 and brace_end > brace_start:
        text = text[brace_start:brace_end + 1]

    # Remove // line comments (LLM sometimes adds JS-style comments)
    text = re.sub(r'//[^\n]*', '', text)

    # Try JSON first, then ast.literal_eval
    try:
        res_dict = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        res_dict = ast.literal_eval(text)

    raw_predictions = res_dict['prediction']
    reason = res_dict.get('reason', '')

    # Normalize to list of (locality_code, activity) tuples
    predictions = []
    if isinstance(raw_predictions, list):
        for item in raw_predictions:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                predictions.append((str(item[0]).strip(), str(item[1]).strip()))
            elif isinstance(item, dict):
                # Handle dict-style predictions from Gemini, e.g.:
                # {"locality_code": "...", "activity": "..."}
                # {"next_locality_code": "...", "next_activity": "..."}
                loc = (item.get('locality_code') or item.get('next_locality_code')
                       or item.get('locality') or item.get('code') or '')
                act = (item.get('activity') or item.get('next_activity') or '')
                predictions.append((str(loc).strip(), str(act).strip()))
            elif isinstance(item, str):
                # Try to parse a string like "87G8Q2F9+,Movie Theater"
                parts = item.split(",", 1)
                if len(parts) == 2:
                    predictions.append((parts[0].strip(), parts[1].strip()))
                else:
                    predictions.append((item.strip(), ""))
            else:
                # skip malformed entries
                pass

    return predictions, reason


# ===========================================================================
# Metrics computation
# ===========================================================================

def compute_rank_metrics(predictions_list, ground_truth, match_fn):
    """Compute rank, hit@k, and MRR for a list of predictions against ground truth.

    Args:
        predictions_list: list of prediction items
        ground_truth: ground truth value
        match_fn: function(prediction, ground_truth) -> bool

    Returns:
        rank_of_true, hit_at_1, hit_at_3, hit_at_5, mrr
    """
    rank_of_true = len(predictions_list) + 1
    for idx, pred in enumerate(predictions_list):
        if match_fn(pred, ground_truth):
            rank_of_true = idx + 1
            break

    hit_at_1 = 1 if rank_of_true <= 1 else 0
    hit_at_3 = 1 if rank_of_true <= 3 else 0
    hit_at_5 = 1 if rank_of_true <= 5 else 0
    mrr = round(1.0 / rank_of_true, 10) if rank_of_true <= 5 else 0.0

    return rank_of_true, hit_at_1, hit_at_3, hit_at_5, mrr


# ===========================================================================
# Output CSV columns
# ===========================================================================

OUTPUT_COLUMNS = [
    'trajectory_id', 'user_id', 'input_sequence', 'input_times',
    'target_time', 'ground_truth_locality_code', 'ground_truth_activity',
    'predicted_rank1_locality', 'predicted_rank1_activity',
    'predicted_rank2_locality', 'predicted_rank2_activity',
    'predicted_rank3_locality', 'predicted_rank3_activity',
    'predicted_rank4_locality', 'predicted_rank4_activity',
    'predicted_rank5_locality', 'predicted_rank5_activity',
    # Locality metrics
    'locality_rank_of_true', 'locality_hit_at_1', 'locality_hit_at_3',
    'locality_hit_at_5', 'locality_mrr',
    # Activity metrics
    'activity_rank_of_true', 'activity_hit_at_1', 'activity_hit_at_3',
    'activity_hit_at_5', 'activity_mrr',
    # Combined (locality + activity) metrics
    'combined_rank_of_true', 'combined_hit_at_1', 'combined_hit_at_3',
    'combined_hit_at_5', 'combined_mrr'
]


# ===========================================================================
# Main
# ===========================================================================

def parse_args():
    """Command-line overrides. Defaults reproduce the runs reported in the paper."""
    parser = argparse.ArgumentParser(
        description="LLM-based next locality + activity prediction on coarse-grained "
                    "Foursquare trajectories.")
    parser.add_argument("--city", default="nyc", choices=["nyc", "tky"],
                        help="Dataset city (default: nyc)")
    parser.add_argument("--model", default="gemini-3-flash-preview",
                        help="Gemini model name (default: gemini-3-flash-preview)")
    parser.add_argument("--num-historical-stay", type=int, default=30,
                        help="Number of past visits from train+val used as <history> (default: 30)")
    parser.add_argument("--num-context-stay", type=int, default=5,
                        help="Number of most recent visits in the trajectory used as <context> (default: 5)")
    parser.add_argument("--sleep", type=float, default=0.1,
                        help="Seconds to sleep between API calls (default: 0.1)")
    parser.add_argument("--description", default="None",
                        help="Free-text run description recorded in metrics.txt")
    return parser.parse_args()


def load_api_key(base_dir):
    """Return the Gemini API key from $GEMINI_API_KEY, else from api_key_gemini.txt."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key

    api_key_path = os.path.join(base_dir, "api_key_gemini.txt")
    if os.path.exists(api_key_path):
        with open(api_key_path, "r") as f:
            api_key = f.read().strip()
        if api_key:
            return api_key

    sys.exit(
        "ERROR: No Gemini API key found.\n"
        "Set the GEMINI_API_KEY environment variable, or place your key in\n"
        f"  {api_key_path}\n"
        "Get a key at https://aistudio.google.com/apikey"
    )


def main():
    args = parse_args()

    # ---- Configuration ----
    run_description = args.description

    # ---- Parameters ----
    city_code = args.city
    model_name = args.model
    num_historical_stay = args.num_historical_stay
    num_context_stay = args.num_context_stay
    sleep_between_queries = args.sleep

    # ---- Paths ----
    city = city_code.lower()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data", f"fsq_coarse_{city}")
    output_base = os.path.join(base_dir, "output")

    # Create timestamped run folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_folder = os.path.join(output_base, f"{timestamp}_{city}_{model_name}")
    os.makedirs(run_folder, exist_ok=True)

    # ---- Load API key (env var GEMINI_API_KEY, else api_key_gemini.txt) ----
    api_key = load_api_key(base_dir)
    client = genai.Client(api_key=api_key)

    # ---- Load data ----
    print("Loading data...")
    train_data = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_data = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test_small = pd.read_csv(os.path.join(data_dir, "test_small.csv"))

    # Merge train + val, sort chronologically per user
    tv_data = pd.concat([train_data, val_data], ignore_index=True)
    tv_data['check_in_time_local'] = pd.to_datetime(tv_data['check_in_time_local'])
    tv_data.sort_values(['user_id', 'check_in_time_local'], inplace=True)

    test_small['check_in_time_local'] = pd.to_datetime(test_small['check_in_time_local'])

    print(f"Train+Val records: {len(tv_data)}")
    print(f"Test_small records: {len(test_small)}")

    # ---- Get trajectory list ----
    trajectory_ids = test_small['trajectory_id'].unique()
    total_trajectories = len(trajectory_ids)
    print(f"Total trajectories: {total_trajectories}")

    # ---- Output files ----
    predictions_path = os.path.join(run_folder, "predictions.csv")
    prompts_path = os.path.join(run_folder, "prompts_responses.txt")

    out_file = open(predictions_path, 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(out_file, fieldnames=OUTPUT_COLUMNS)
    writer.writeheader()
    out_file.flush()

    prompts_file = open(prompts_path, 'w', encoding='utf-8', errors='replace')

    # ---- Errors file ----
    errors_path = os.path.join(run_folder, "errors.csv")
    errors_file = open(errors_path, 'w', newline='', encoding='utf-8')
    error_writer = csv.writer(errors_file)
    error_writer.writerow(['trajectory_id', 'user_id', 'error_type', 'error_message'])

    # ---- Token usage tracking ----
    total_input_tokens = 0
    total_output_tokens = 0
    num_api_calls = 0

    # ---- Timing tracking ----
    run_start_time = time.time()

    # ---- Cache for per-user historical data ----
    user_historical_cache = {}

    # ---- Process each trajectory ----
    for traj_idx, traj_id in enumerate(trajectory_ids):
        traj_id_str = str(traj_id)

        # Get trajectory rows sorted chronologically
        traj_df = test_small[test_small['trajectory_id'] == traj_id].sort_values('check_in_time_local')
        user_id = int(traj_df['user_id'].iloc[0])

        print(f"\n=== [{traj_idx+1}/{total_trajectories}] Trajectory: {traj_id} | User: {user_id} | Check-ins: {len(traj_df)} ===")

        # ---- Target: last check-in in trajectory ----
        target_row = traj_df.iloc[-1]
        ground_truth_locality = str(target_row['locality_code'])
        ground_truth_activity = str(target_row['activity'])
        target_time_dt = target_row['check_in_time_local']
        target_minutes = int(target_row['minutes_since_midnight'])
        target_dow = int(target_row['day_of_the_week'])

        # ---- Context: all check-ins except last, keep the most recent num_context_stay ----
        context_df = traj_df.iloc[:-1]
        if num_context_stay <= 0:
            context_df = context_df.iloc[0:0]   # empty; note iloc[-0:] would keep everything
        elif len(context_df) > num_context_stay:
            context_df = context_df.iloc[-num_context_stay:]

        # Format for output CSV
        input_sequence = ";".join(
            f"{row['locality_code']}|{row['activity']}" for _, row in context_df.iterrows()
        )
        input_times = ";".join(
            t.strftime("%Y-%m-%d %H:%M:%S") for t in context_df['check_in_time_local']
        )
        target_time_str = (
            f"{target_time_dt.day}/{target_time_dt.month}/{target_time_dt.year} "
            f"{target_time_dt.hour}:{target_time_dt.minute:02d}"
        )

        # ---- Historical stays: last 30 from train+val for this user ----
        if user_id not in user_historical_cache:
            user_tv = tv_data[tv_data['user_id'] == user_id].tail(num_historical_stay)
            hist = []
            for _, row in user_tv.iterrows():
                hist.append((
                    convert_to_12_hour_clock(int(row['minutes_since_midnight'])),
                    int2dow(int(row['day_of_the_week'])),
                    str(row['locality_code']),
                    str(row['activity'])
                ))
            user_historical_cache[user_id] = hist
            print(f"Built historical data for user {user_id}: {len(hist)} stays")

        historical_data = user_historical_cache[user_id]

        # ---- Format context stays for prompt ----
        context_stay = []
        for _, row in context_df.iterrows():
            context_stay.append((
                convert_to_12_hour_clock(int(row['minutes_since_midnight'])),
                int2dow(int(row['day_of_the_week'])),
                str(row['locality_code']),
                str(row['activity'])
            ))

        # ---- Format target stay for prompt ----
        target_stay = (
            convert_to_12_hour_clock(target_minutes),
            int2dow(target_dow),
            '<next_locality_code>',
            '<next_activity>'
        )

        # ---- Compute time gap from last context to target ----
        time_gap_minutes = None
        if len(context_df) > 0:
            last_context_time = context_df.iloc[-1]['check_in_time_local']
            time_gap_td = target_time_dt - last_context_time
            time_gap_minutes = int(time_gap_td.total_seconds() / 60)

        print(f"Context stays ({len(context_stay)}): {context_stay}")
        print(f"Target stay: {target_stay}")
        print(f"Ground truth: ({ground_truth_locality}, {ground_truth_activity})")
        print(f"Time gap to target: {time_gap_minutes} min")

        # ---- Build prompt and query LLM ----
        prompt = build_top5_fsq_prompt(historical_data, context_stay, target_stay,
                                       time_gap_minutes=time_gap_minutes)

        # Log prompt
        prompts_file.write(f"{'='*80}\n")
        prompts_file.write(f"[{traj_idx+1}/{total_trajectories}] Trajectory: {traj_id} | User: {user_id}\n")
        prompts_file.write(f"Ground truth: ({ground_truth_locality}, {ground_truth_activity})\n")
        prompts_file.write(f"{'='*80}\n")
        prompts_file.write(f"--- PROMPT ---\n{prompt}\n")

        # Initialize empty predictions (list of (loc, act) tuples)
        predictions = [("", "")] * 5
        response_text = ""
        error_message = ""

        # --- API call ---
        try:
            response = get_chat_completion(client, prompt, model=model_name)
            response_text = response.text
            if not response_text:
                raise ValueError(f"Empty response from Gemini (finish_reason={response.candidates[0].finish_reason if response.candidates else 'N/A'})")
            usage = response.usage_metadata
            prompt_tokens = usage.prompt_token_count or 0
            candidates_tokens = usage.candidates_token_count or 0
            thoughts_tokens = getattr(usage, 'thoughts_token_count', 0) or 0
            total_input_tokens += prompt_tokens
            total_output_tokens += candidates_tokens
            num_api_calls += 1
            print(f"Response: {response_text[:200]!a}")
            print(f"Usage: prompt_tokens={prompt_tokens}, completion_tokens={candidates_tokens}, thoughts_tokens={thoughts_tokens}")
        except Exception as e:
            error_message = f"API_ERROR: {e}"
            print(f"API error: {e}")

        # --- Parse response ---
        if response_text and not error_message:
            try:
                preds, reason = parse_llm_response_tuples(response_text)
                while len(preds) < 5:
                    preds.append(("", ""))
                predictions = preds[:5]
            except Exception as e:
                error_message = f"PARSE_ERROR: {e}"
                print(f"Parse error: {e}")

        # --- Log error if any ---
        if error_message:
            error_type = error_message.split(":")[0]
            error_writer.writerow([traj_id_str, user_id, error_type, error_message])
            errors_file.flush()

        # Log response
        log_text = response_text if response_text else error_message
        if error_message and response_text:
            log_text = f"{response_text}\n\n{error_message}"
        prompts_file.write(f"--- RESPONSE ---\n{log_text}\n\n")
        prompts_file.flush()

        # ---- Compute metrics for three categories ----

        # (i) Locality prediction: match on locality_code only
        loc_rank, loc_h1, loc_h3, loc_h5, loc_mrr = compute_rank_metrics(
            predictions, ground_truth_locality,
            lambda pred, gt: pred[0] == gt
        )

        # (ii) Activity prediction: match on activity only
        act_rank, act_h1, act_h3, act_h5, act_mrr = compute_rank_metrics(
            predictions, ground_truth_activity,
            lambda pred, gt: pred[1] == gt
        )

        # (iii) Combined: match on both locality_code AND activity
        combined_gt = (ground_truth_locality, ground_truth_activity)
        comb_rank, comb_h1, comb_h3, comb_h5, comb_mrr = compute_rank_metrics(
            predictions, combined_gt,
            lambda pred, gt: pred[0] == gt[0] and pred[1] == gt[1]
        )

        print(f"Predictions: {predictions}")
        print(f"Locality  - Rank: {loc_rank} | Hit@1: {loc_h1} | Hit@3: {loc_h3} | Hit@5: {loc_h5} | MRR: {loc_mrr:.4f}")
        print(f"Activity  - Rank: {act_rank} | Hit@1: {act_h1} | Hit@3: {act_h3} | Hit@5: {act_h5} | MRR: {act_mrr:.4f}")
        print(f"Combined  - Rank: {comb_rank} | Hit@1: {comb_h1} | Hit@3: {comb_h3} | Hit@5: {comb_h5} | MRR: {comb_mrr:.4f}")

        # ---- Write result row ----
        result_row = {
            'trajectory_id': traj_id_str,
            'user_id': user_id,
            'input_sequence': input_sequence,
            'input_times': input_times,
            'target_time': target_time_str,
            'ground_truth_locality_code': ground_truth_locality,
            'ground_truth_activity': ground_truth_activity,
            'predicted_rank1_locality': predictions[0][0],
            'predicted_rank1_activity': predictions[0][1],
            'predicted_rank2_locality': predictions[1][0],
            'predicted_rank2_activity': predictions[1][1],
            'predicted_rank3_locality': predictions[2][0],
            'predicted_rank3_activity': predictions[2][1],
            'predicted_rank4_locality': predictions[3][0],
            'predicted_rank4_activity': predictions[3][1],
            'predicted_rank5_locality': predictions[4][0],
            'predicted_rank5_activity': predictions[4][1],
            # Locality metrics
            'locality_rank_of_true': loc_rank,
            'locality_hit_at_1': loc_h1,
            'locality_hit_at_3': loc_h3,
            'locality_hit_at_5': loc_h5,
            'locality_mrr': loc_mrr,
            # Activity metrics
            'activity_rank_of_true': act_rank,
            'activity_hit_at_1': act_h1,
            'activity_hit_at_3': act_h3,
            'activity_hit_at_5': act_h5,
            'activity_mrr': act_mrr,
            # Combined metrics
            'combined_rank_of_true': comb_rank,
            'combined_hit_at_1': comb_h1,
            'combined_hit_at_3': comb_h3,
            'combined_hit_at_5': comb_h5,
            'combined_mrr': comb_mrr
        }
        writer.writerow(result_row)
        out_file.flush()

        time.sleep(sleep_between_queries)

    out_file.close()
    prompts_file.close()
    errors_file.close()

    # ---- Timing ----
    total_time_seconds = time.time() - run_start_time
    time_per_call = total_time_seconds / num_api_calls if num_api_calls > 0 else 0.0

    # ---- Summary metrics ----
    final_df = pd.read_csv(predictions_path)
    total = len(final_df)

    # Locality metrics
    loc_acc1 = final_df['locality_hit_at_1'].mean()
    loc_acc3 = final_df['locality_hit_at_3'].mean()
    loc_acc5 = final_df['locality_hit_at_5'].mean()
    loc_mean_mrr = final_df['locality_mrr'].mean()

    # Activity metrics
    act_acc1 = final_df['activity_hit_at_1'].mean()
    act_acc3 = final_df['activity_hit_at_3'].mean()
    act_acc5 = final_df['activity_hit_at_5'].mean()
    act_mean_mrr = final_df['activity_mrr'].mean()

    # Combined metrics
    comb_acc1 = final_df['combined_hit_at_1'].mean()
    comb_acc3 = final_df['combined_hit_at_3'].mean()
    comb_acc5 = final_df['combined_hit_at_5'].mean()
    comb_mean_mrr = final_df['combined_mrr'].mean()

    print(f"\n=== Evaluation Complete ===")
    print(f"Total predictions: {total}")
    print(f"\n--- Locality Prediction ---")
    print(f"Acc@1: {loc_acc1:.4f}")
    print(f"Acc@3: {loc_acc3:.4f}")
    print(f"Acc@5: {loc_acc5:.4f}")
    print(f"MRR:   {loc_mean_mrr:.4f}")
    print(f"\n--- Activity Prediction ---")
    print(f"Acc@1: {act_acc1:.4f}")
    print(f"Acc@3: {act_acc3:.4f}")
    print(f"Acc@5: {act_acc5:.4f}")
    print(f"MRR:   {act_mean_mrr:.4f}")
    print(f"\n--- Combined (Locality + Activity) ---")
    print(f"Acc@1: {comb_acc1:.4f}")
    print(f"Acc@3: {comb_acc3:.4f}")
    print(f"Acc@5: {comb_acc5:.4f}")
    print(f"MRR:   {comb_mean_mrr:.4f}")
    print(f"\n--- Timing ---")
    print(f"Total time: {total_time_seconds:.2f}s")
    print(f"Time per call: {time_per_call:.2f}s")

    # ---- Write metrics.txt ----
    metrics_path = os.path.join(run_folder, "metrics.txt")
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f"Evaluation Run: {timestamp}\n")
        f.write(f"Description: {run_description}\n")
        f.write(f"Dataset: test_small.csv\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Num historical stays: {num_historical_stay}\n")
        f.write(f"Num context stays: {num_context_stay}\n")
        f.write(f"Total predictions: {total}\n")
        f.write(f"\n--- Locality Prediction ---\n")
        f.write(f"Acc@1: {loc_acc1:.4f}\n")
        f.write(f"Acc@3: {loc_acc3:.4f}\n")
        f.write(f"Acc@5: {loc_acc5:.4f}\n")
        f.write(f"MRR:   {loc_mean_mrr:.4f}\n")
        f.write(f"\n--- Activity Prediction ---\n")
        f.write(f"Acc@1: {act_acc1:.4f}\n")
        f.write(f"Acc@3: {act_acc3:.4f}\n")
        f.write(f"Acc@5: {act_acc5:.4f}\n")
        f.write(f"MRR:   {act_mean_mrr:.4f}\n")
        f.write(f"\n--- Combined (Locality + Activity) ---\n")
        f.write(f"Acc@1: {comb_acc1:.4f}\n")
        f.write(f"Acc@3: {comb_acc3:.4f}\n")
        f.write(f"Acc@5: {comb_acc5:.4f}\n")
        f.write(f"MRR:   {comb_mean_mrr:.4f}\n")
        f.write(f"\n--- Token Usage ---\n")
        f.write(f"Total API calls: {num_api_calls}\n")
        f.write(f"Total input tokens: {total_input_tokens}\n")
        f.write(f"Total output tokens: {total_output_tokens}\n")
        f.write(f"Total tokens: {total_input_tokens + total_output_tokens}\n")
        if num_api_calls > 0:
            f.write(f"Avg input tokens per call: {total_input_tokens / num_api_calls:.1f}\n")
            f.write(f"Avg output tokens per call: {total_output_tokens / num_api_calls:.1f}\n")
            f.write(f"Avg total tokens per call: {(total_input_tokens + total_output_tokens) / num_api_calls:.1f}\n")
        f.write(f"\n--- Timing ---\n")
        f.write(f"Total time: {total_time_seconds:.2f}s\n")
        f.write(f"Time per call: {time_per_call:.2f}s\n")

    print(f"\nResults saved to: {run_folder}")
    print("Done!")


if __name__ == "__main__":
    main()
