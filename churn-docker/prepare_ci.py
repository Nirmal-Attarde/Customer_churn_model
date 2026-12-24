"""Create a temporary test export only if the entire real export is absent."""
from pathlib import Path
import json
import os
import pandas as pd
from xgboost import XGBClassifier
from server import EXAMPLE

paths = [Path(p) for p in ("model/config.json", "model/churn.ubj", "sample.json", "expected.json")]
if all(p.is_file() for p in paths):
    if json.loads(paths[0].read_text())["model_id"] == "ci-fixture":
        raise SystemExit("Remove the generated test files from the checkout.")
    kind = "export"
elif any(p.exists() for p in paths):
    raise SystemExit("Incomplete export. Provide all four files or leave all four out.")
else:
    kind = "fixture"
    rows = [dict(EXAMPLE, tenure=i, Contract="Two year" if i >= 16 else "Month-to-month")
            for i in range(32)]
    data = pd.get_dummies(pd.DataFrame(rows), drop_first=True, dtype=int)
    model = XGBClassifier(n_jobs=1, random_state=42, n_estimators=8)
    model.fit(data, [int(i < 16) for i in range(32)])
    Path("model").mkdir(exist_ok=True)
    paths[0].write_text(json.dumps(dict(model_id="ci-fixture", features=list(data.columns), threshold=.25)))
    model.save_model(paths[1])
    paths[2].write_text(json.dumps(rows[6]))
    paths[3].write_text(json.dumps(dict(model_id="ci-fixture", threshold=.25,
        churn_probability=float(model.predict_proba(data.iloc[[6]])[0, 1]))))
print("Model source:", kind)
if os.getenv("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("kind=" + kind, file=out)
