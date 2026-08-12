"""
test_live_api.py
-----------------
Sends real HTTP requests to a RUNNING server, the same way the HisabDo
website/web app/mobile app would. Start the server first:

    uvicorn app:app --reload

Then in another terminal:

    python test_live_api.py
"""

import json
import urllib.request

BASE_URL = "http://127.0.0.1:8000"


def post(path, payload):
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def main():
    print("Checking /health ...")
    with urllib.request.urlopen(f"{BASE_URL}/health") as resp:
        print(" ", json.loads(resp.read().decode()))

    print("\nSending a valid expense to /predict ...")
    status, body = post("/predict", {
        "description": "Bought groceries from supermarket",
        "amount": 3500,
        "currency": "PKR",
    })
    print(f"  status={status}")
    print(" ", json.dumps(body, indent=2))

    print("\nSending an INVALID expense (empty description) to /predict ...")
    status, body = post("/predict", {"description": "", "amount": 400})
    print(f"  status={status}")
    print(" ", json.dumps(body, indent=2))

    print("\nSending a bulk batch to /predict-bulk ...")
    with open("sample_data/sample_input.json") as f:
        batch = json.load(f)
    status, body = post("/predict-bulk", batch)
    print(f"  status={status}, count={body.get('count')}, "
          f"succeeded={body.get('succeeded')}, failed={body.get('failed')}")

    print("\n[Day 12] Sending a malformed (non-JSON-array) body to /predict-bulk ...")
    status, body = post("/predict-bulk", {"not": "a list"})
    print(f"  status={status}")
    print(" ", json.dumps(body, indent=2))

    print("\n[Day 12] Hammering /predict past the rate limit (31 quick requests) ...")
    last_status = None
    for _ in range(31):
        last_status, body = post("/predict", {"description": "coffee at cafe", "amount": 100})
    print(f"  final request status={last_status} (expect 429 once the limit is hit)")
    if last_status == 429:
        print(" ", json.dumps(body, indent=2))


if __name__ == "__main__":
    main()
