"""Compare the Docker response with the original model. Uses only Python stdlib."""
import json
import math
import sys
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

base = sys.argv[1].rstrip("/") if len(sys.argv)>1 else "http://127.0.0.1:8001"
root = Path(__file__).resolve().parent
expected = json.loads((root / "expected.json").read_text())

def call(path, body=None):
    req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=15) as response:
        return json.load(response)

assert call("/health")["model_id"] == expected["model_id"], "Wrong model ID"
result = call("/predict", (root / "sample.json").read_bytes())
print(json.dumps(result, indent=2))
threshold = float(os.getenv("CHURN_THRESHOLD", "0.25"))
assert result["threshold"] == threshold
assert math.isclose(result["churn_probability"], expected["churn_probability"], abs_tol=1e-6)
assert result["churn_prediction"] is (expected["churn_probability"] >= threshold)
try:
    call("/predict", b"{}")
except HTTPError as e:
    if e.code != 422:
        raise
else:
    raise AssertionError("Expected 422 for an empty customer")
print("PASS - model ID, prediction, threshold and request validation match.")
