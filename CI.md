# Test and deliver the churn API

Pull requests and pushes to main run 13 pytest checks, build the runtime and bundled
Docker stages, and call a running container with CHURN_THRESHOLD=0.40. The checks
cover the health endpoint, model ID, probability, threshold boundaries, invalid values
and malformed customer input. The default threshold is 0.25.

A fresh checkout generates a tiny synthetic XGBoost model for testing. These checks
exercise the serving code only. They do not measure the performance of the Telco model.
Your training data, MLflow database and exported model stay on your computer.

## Run the tests locally

Use a fresh clone for the synthetic test. In a working project with a complete export,
the same commands use the existing model, config, sample and expected prediction.
Partial exports cause the preparation script to stop.

```bash
cd churn-docker
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-test.txt
python prepare_ci.py
python -m pytest -q tests
```

## Run the delivered image with a local model

After a successful push to main, open the workflow run in Actions. Download and
unzip the churn-api artifact. The archive contains the Linux amd64 runtime tagged
with the commit SHA and expires after seven days. It contains no model weights.
Loading the image does not modify a running Compose application.

From the folder with the downloaded tarball, run the following command.

```bash
docker load -i churn-api.tar.gz
```

Copy the image name printed by Docker. From your original project root, replace
SHA below with the full commit hash. Use a real export containing config.json and
churn.ubj. Both must be readable by container user 10001. Apple Silicon may need
Docker Desktop emulation. Port 8002 keeps your Compose service on 8001 available.

```bash
docker run --rm --platform linux/amd64 -p 127.0.0.1:8002:8000 \
  -v "$PWD/churn-docker/model:/app/model:ro" \
  -e CHURN_THRESHOLD=0.40 churn-api:SHA
```

Open http://127.0.0.1:8002/docs. To check against your local sample and reference
prediction, run this in another terminal from the same project root.

```bash
CHURN_THRESHOLD=0.40 python3 churn-docker/verify.py http://127.0.0.1:8002
```

This workflow delivers a downloadable image. Deployment to a server is a separate step.
