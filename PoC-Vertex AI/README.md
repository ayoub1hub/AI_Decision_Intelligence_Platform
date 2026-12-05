# Vertex AI Prediction PoC

A local-testable custom prediction container for tabular artifacts produced by the Machine Learning module. The HTTP service reads a saved joblib model, accepts batches of feature records, and returns predictions. It implements Vertex AI's custom container health and JSON prediction routes.

## Train a model artifact

From the repository root, train a model with the Machine Learning module. The resulting `.joblib` artifact is ignored by Git:

```powershell
cd "Machine Learning"
python -m ml_engine train --data data/sample_classification.csv --target approved --output models/approval.joblib
Set-Location "..\PoC-Vertex AI"
```

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
$env:MODEL_ARTIFACT_PATH = "..\Machine Learning\models\approval.joblib"
python -m vertex_poc
```

The service listens on port 8080 by default. Check readiness and send a local prediction:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/predict -ContentType "application/json" -Body '{"instances":[{"age":30,"income":45000,"loan_amount":12000,"employment_type":"salaried"}]}'
```

The server also supports `AIP_HTTP_PORT`, `AIP_PREDICT_ROUTE`, and `AIP_HEALTH_ROUTE`, which Vertex AI sets for custom containers. Requests use an `instances` array; responses contain a corresponding `predictions` array.

## Build the container

Build from this directory after training the model:

```powershell
docker build -t vertex-ml-poc:local .
```

The image includes the HTTP server and runtime dependencies. For Vertex AI, upload the model artifact to a Cloud Storage directory and use that directory as the model artifact URI; the container downloads the single `.joblib` artifact from `AIP_STORAGE_URI` at startup. The `gcs` extra is included in the Docker image.

## Vertex AI deployment outline

To deploy, an account owner must configure a Google Cloud project, enable Vertex AI and Artifact Registry, build and push the image, upload the model artifact, create a Vertex AI Model and Endpoint, and select compute resources. Those cloud steps can create billable resources; this repository does not run them automatically.

The upload command uses the custom image, artifact directory, health path, prediction path, and port. Then deploy the resulting Model to an Endpoint. Check the current Google Cloud instructions for the target project and region before running cloud commands: [custom container requirements](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/custom-container-requirements) and [`gcloud ai models upload`](https://docs.cloud.google.com/sdk/gcloud/reference/ai/models/upload).

## Tests

```powershell
python -m pytest
```

The tests exercise model input validation and the HTTP routes locally; they need no cloud credentials or deployed endpoint.
