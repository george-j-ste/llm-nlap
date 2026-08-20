# LLM-NLAP — LLM-based Next Locality and Activity Prediction

The script prompts a large language model to predict a user's **next (locality, activity) pair** 
from their past check-in history, and scores the predictions with Acc@1/3/5 and MRR.

Localities are 8-digit [Plus Code](https://maps.google.com/pluscodes/) grid cells
(~275 m × 275 m); activities are Foursquare POI categories.

Some parts are adapted from the [LLM-Mob](https://github.com/xlwang233/LLM-Mob) codebase.

## Repository layout

```
llm-nlap.py                        Evaluation script
requirements.txt                   Python dependencies
data/fsq_coarse_nyc/               Foursquare New York City, coarse-grained
data/fsq_coarse_tky/               Foursquare Tokyo, coarse-grained
output/<timestamp>_<city>_<model>/ Results of a run
```

## Setup

Python 3.10+ (developed and tested on 3.14).

```bash
pip install -r requirements.txt
```

Provide a Google Gemini API key in either of two ways:

```bash
export GEMINI_API_KEY=your_key_here      # Windows PowerShell: $env:GEMINI_API_KEY="your_key_here"
```

or place the key in a file named `api_key_gemini.txt` in the repository root.

## Running

```bash
python llm-nlap.py --city nyc
```

```bash
python llm-nlap.py --city tky
```

Evaluation runs on `test_small.csv` (310 trajectories for NYC, 294 for Tokyo), which is
one API call per trajectory.

## Output

Each run creates `output/<timestamp>_<city>_<model>/` containing:

| File | Contents |
|------|----------|
| `predictions.csv` | One row per trajectory: inputs, ground truth, the 5 ranked predictions, and per-trajectory metrics |
| `metrics.txt` | Aggregate Acc@1/3/5 and MRR for locality, activity, and combined; token usage; timing |
| `prompts_responses.txt` | The exact prompt and raw model response for every trajectory |
| `errors.csv` | Any API or response-parsing failures (empty when the run is clean) |

## Reproducibility notes

- Sampling is deterministic (`temperature=0`) and thinking is disabled
  (`thinking_budget=0`), but LLM APIs are not bit-for-bit reproducible — expect small
  variation between runs, and larger variation across model versions.
- The results in `output/` were produced with `gemini-3-flash-preview`, `pandas 2.3.3`,
  and `google-genai 1.72.0` in April 2026.
- Trajectories with no prediction (API or parse error) are still counted in the
  denominator, so such errors lower the reported accuracy rather than being dropped.

## Data

Derived from the Foursquare check-in datasets of
[Yang et al. (2014)](https://sites.google.com/site/yangdingqi/home/foursquare-dataset#h.p_ID_46),
preprocessed broadly following [Hong et al. (2023)](https://github.com/mie-lab/location-prediction).

