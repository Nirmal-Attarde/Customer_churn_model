# Customer Churn Model Serving

[![Churn API CI and delivery](https://github.com/Nirmal-Attarde/Customer_churn_model/actions/workflows/churn.yml/badge.svg?branch=main)](https://github.com/Nirmal-Attarde/Customer_churn_model/actions/workflows/churn.yml)

A FastAPI service that accepts 19 customer attributes and returns an XGBoost churn probability, a yes/no prediction, and the threshold used to make that decision.

**Try the API without a dataset or MLflow server.** A fresh checkout can generate a small synthetic model to test the entire request path. For customer predictions, supply a trained Telco model export. The public repository contains the serving code and tests. The original training data, model weights, and MLflow run history stay outside Git.

## Quick start with Docker

You need Git, Docker, and a terminal. The commands below work in macOS Terminal or a Linux shell. Start Docker Desktop first if you use it.

### 1. Build the runtime

```bash
git clone https://github.com/Nirmal-Attarde/Customer_churn_model.git
cd Customer_churn_model/churn-docker
docker build --target runtime -t churn-api:demo .
```

### 2. Generate the demo model once

Run this in a fresh checkout. The container writes the model and two example files to your current directory. If you already have a trained export, skip this step and follow [Use a trained model](#use-a-trained-model).

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" -w /work \
  churn-api:demo python prepare_ci.py
```

The script prints `Model source: fixture`. It creates 32 synthetic rows with a simple churn rule. These predictions are useful for checking the API but have no business meaning.

### 3. Start the service

```bash
docker run -d --rm --name churn-demo \
  -p 127.0.0.1:8001:8000 \
  -v "$PWD/model:/app/model:ro" \
  churn-api:demo
```

Allow a few seconds for startup. Open [Swagger UI](http://127.0.0.1:8001/docs), expand **POST /predict**, select **Try it out**, and click **Execute**. Look under **Server response → Response body** for the actual result.

You can also send the generated example from the same directory.

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  --data-binary @sample.json
```

Stop the demo with `docker stop churn-demo`. To restart, repeat step 3. The generated files remain on your computer.

<details>
<summary>View the complete sample request</summary>

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 6,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.75,
  "TotalCharges": 514.5
}
```

</details>

## Reading a prediction

This example comes from a local run of the trained IBM Telco model. In the synthetic demo, the sample above scored about 0.9161.

```json
{
  "churn_probability": 0.5154504776000977,
  "churn_prediction": true,
  "threshold": 0.25
}
```

The model scored this customer at roughly 51.55%. The API flags the customer because the score meets or exceeds 25%. At a threshold of 60%, the same score would produce `false`.

Set `CHURN_THRESHOLD` to a number from 0 to 1. For example, add `-e CHURN_THRESHOLD=0.40` before the image name in step 3. Recreate the container to apply the change. The model weights and probability stay the same.

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Returns readiness and the loaded model ID. The demo ID is `ci-fixture`. |
| `POST /predict` | Accepts one JSON customer record and returns the score, decision, and threshold. |
| `GET /docs` | Shows the complete request schema, allowed values, and an editable example. |

All 19 fields are required. Exclude `customerID` and `Churn`. The API converts a JSON `null` in `TotalCharges` to zero. Missing fields, unexpected keys, negative charges, and unsupported categories return HTTP 422. See the [request model](churn-docker/server.py) for exact field names and capitalization.

## How the model reaches the API

```mermaid
flowchart TD
    A[IBM Telco data] --> B[XGBoost training]
    B --> C[MLflow run]
    C --> D[Exported model and feature order]
    D --> E[FastAPI startup]
    F[Customer JSON] --> G[Validate and encode]
    E --> H[Predict churn probability]
    G --> H
    H --> I[Apply threshold and return JSON]
```

### Original training experiment

The local training workflow used the public IBM Telco Customer Churn dataset with 7,043 customers. It removed the customer identifier, converted total charges to numeric values, filled missing totals with zero, and one-hot encoded categorical features.

| Setting | Value |
| --- | --- |
| Evaluation split | Stratified 80% training and 20% held-out testing |
| Cross-validation | Five stratified folds on the training split |
| XGBoost | 200 trees, maximum depth 4, learning rate 0.05 |
| Random seed | 42 |
| MLflow metrics | ROC-AUC, accuracy, precision, recall, and F1 |

The experiment used a fixed threshold of 0.25 to prioritize recall. A lower cutoff can flag more customers who would have stayed. The best cutoff depends on the cost of outreach and the cost of missing a churner. The threshold was not optimized by cross-validation.

The training and MLflow export scripts are outside this checkout. The instructions here reproduce the serving and testing workflow. Reproducing the original model scores requires the training pipeline and dataset.

## Use a trained model

In a separate checkout, place these files from the same export under `churn-docker/`.

| File | Purpose |
| --- | --- |
| `model/churn.ubj` | XGBoost classifier with saved feature names |
| `model/config.json` | Model ID and ordered list of encoded features under `model_id` and `features` |
| `sample.json` | Example customer for verification |
| `expected.json` | Reference model ID and churn probability for that customer |

Only the first two files are needed to serve requests. At startup the API checks the feature order against the classifier. For each request, pandas encodes the customer and aligns the columns to that order. MLflow can stay offline. Registering a new model in MLflow does not change a running container.

Use steps 1 and 3 to mount an export read-only. Alternatively, build the default Docker stage to package the model inside a private image.

```bash
docker build -t churn-api:local .
docker run --rm -p 127.0.0.1:8001:8000 churn-api:local
```

Stop any other service using port 8001 first. Keep images containing private model weights out of public registries.

## Tests and GitHub Actions

Run the verification script from `churn-docker/` with the API running. It uses the Python standard library and checks the model ID, probability, classification, and rejection of an empty request.

```bash
python3 verify.py
```

If you changed the cutoff, use the same value for verification, for example `CHURN_THRESHOLD=0.40 python3 verify.py`.

The [GitHub Actions workflow](.github/workflows/churn.yml) runs on pull requests and pushes to main. It runs 13 pytest checks, builds both Docker stages, starts a container with a 0.40 threshold, and verifies live requests. Successful pushes to main also produce a downloadable Linux AMD64 runtime image without model weights. GitHub retains the artifact for seven days. Deployment is a separate step.

See [CI.md](CI.md) for the test suite and artifact download instructions.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Port 8001 is busy | Use `-p 127.0.0.1:8002:8000` and open port 8002 instead. |
| The API cannot read the model | Confirm that the mounted directory is accessible and both model files are readable by container user 10001. |
| The demo generator reports an existing fixture | Reuse the existing files and go directly to step 3. |
| The API returns 422 | Compare the submitted JSON with `sample.json` and inspect the response's `detail` field. |
| The container stops during startup | Run step 3 without `-d` to see the startup error in your terminal. |
