"""
run_demo.py
-----------
STEP 3: Sends realistic, application-style expense records straight through
the pipeline (validate -> ML model -> fallback if needed) WITHOUT needing a
running server. This is the fastest way to demo/verify the whole feature.

Also proves invalid/incomplete input is handled correctly: several records
in sample_data/sample_input.json are deliberately broken.

Run:
    python run_demo.py
Output:
    Prints results to console AND saves them to sample_data/sample_output.json
"""

import json
import app as api  # [Day 12] reuse the SAME validated pipeline app.py exposes,
                    # instead of a second hand-rolled copy that could drift
                    # out of sync with the real API's behavior.
from schema import validate_expense

INPUT_PATH = "sample_data/sample_input.json"
OUTPUT_PATH = "sample_data/sample_output.json"


def run():
    api.load_artifacts()  # populate api.model / api.vectorizer, same as server startup

    with open(INPUT_PATH, "r") as f:
        records = json.load(f)

    all_results = []

    for i, raw in enumerate(records):
        print(f"\n--- Record {i + 1}: {raw} ---")
        is_valid, result = validate_expense(raw)

        if not is_valid:
            print("  INVALID INPUT. Errors:")
            for err in result:
                print(f"    - {err['field']}: {err['message']}")
            all_results.append({"input": raw, "success": False, "errors": result})
            continue

        try:
            prediction = api._predict_single(result, request_id=f"demo-{i+1}")
        except Exception as e:
            print(f"  PREDICTION ERROR: {e}")
            all_results.append({"input": raw, "success": False, "errors": [str(e)]})
            continue
        print(f"  -> category={prediction['category']} "
              f"confidence={prediction['confidence']} "
              f"low_confidence={prediction['low_confidence_warning']}")
        all_results.append({"input": raw, "success": True, "prediction": prediction})

    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nDone. Full results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    run()
