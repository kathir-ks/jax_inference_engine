# TPU Production Deployment Guide

This guide covers deploying the JAX Inference Engine in production environments on Google Cloud TPUs, including cost optimization, monitoring, scaling, and best practices.

## Production Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Production Setup                       │
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    │
│  │   Client    │    │   Client    │    │   Client    │    │
│  │Applications │    │Applications │    │Applications │    │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘    │
│         │                  │                  │           │
│         └──────────────────┼──────────────────┘           │
│                            │                              │
│  ┌─────────────────────────┼─────────────────────────┐    │
│  │          Load Balancer & API Gateway              │    │
│  └─────────────────────────┼─────────────────────────┘    │
│                            │                              │
│  ┌─────────────────────────┼─────────────────────────┐    │
│  │           Inference Service Layer                 │    │
│  │                         │                         │    │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐           │    │
│  │  │TPU Pod 1│  │TPU Pod 2│  │TPU Pod 3│           │    │
│  │  │v5e-32   │  │v6e-16   │  │v5e-8    │           │    │
│  │  │LLaMA-70B│  │Qwen-13B │  │GPT-7B   │           │    │
│  │  └─────────┘  └─────────┘  └─────────┘           │    │
│  └─────────────────────────────────────────────────┘    │
│                                                           │
│  ┌─────────────────────────────────────────────────┐    │
│  │         Monitoring & Logging                    │    │
│  │  ┌────────┐ ┌──────────┐ ┌─────────────┐       │    │
│  │  │Metrics │ │   Logs   │ │   Alerts    │       │    │
│  │  └────────┘ └──────────┘ └─────────────┘       │    │
│  └─────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

## Cost Optimization Strategies

### 1. TPU Selection Guide

#### Cost vs Performance Analysis (2024 Pricing)

| TPU Type | Use Case | Cost/Hour* | Performance | Best For |
|----------|----------|------------|-------------|----------|
| v5litepod-8 | Small models (≤13B) | ~$8/hr | 1x baseline | Development, testing |
| v5litepod-16 | Medium models (30B) | ~$16/hr | 2x baseline | Production inference |
| v5litepod-32 | Large models (70B) | ~$32/hr | 3x baseline | High-throughput serving |
| v6e-8 | Latest performance | ~$12/hr | 1.5x baseline | Premium inference |
| v6e-32 | Maximum performance | ~$48/hr | 4x baseline | Ultra-high performance |

*Approximate prices, check current Google Cloud pricing

### 2. Preemptible vs On-Demand

```bash
# Preemptible TPUs (70% cost savings)
gcloud compute tpus tpu-vm create my-preemptible-tpu \
  --zone=us-east5-a \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite \
  --preemptible

# On-demand for critical workloads
gcloud compute tpus tpu-vm create my-production-tpu \
  --zone=us-east5-a \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite
```

### 3. Queued Resources for Better Availability

```bash
# Create queued resource with automatic retry
gcloud compute tpus queued-resources create production-queue \
  --zone=us-east5-a \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-32 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --node-id=production-tpu \
  --reservation=my-tpu-reservation \
  --valid-until=2024-12-31T23:59:59Z
```

### 4. Cost Monitoring and Alerts

```bash
# Set up billing alerts
gcloud alpha billing budgets create \
  --billing-account=${BILLING_ACCOUNT} \
  --display-name="TPU Inference Budget" \
  --budget-amount=5000 \
  --threshold-rules-percent=50,80,100 \
  --notification-channels=${NOTIFICATION_CHANNEL}
```

## Production Infrastructure Setup

### 1. Terraform Infrastructure

Create `infrastructure/main.tf`:

```hcl
# Configure the Google Cloud Provider
provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

# Variables
variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "GCP Region"
  type        = string
  default     = "us-east5"
}

variable "zone" {
  description = "GCP Zone"
  type        = string
  default     = "us-east5-a"
}

# TPU Resource
resource "google_tpu_v2_vm" "inference_tpu" {
  name     = "production-inference-tpu"
  zone     = var.zone

  accelerator_config {
    type     = "v5litepod-8"
    topology = "2x2x2"
  }

  cidr_block          = "10.0.0.0/29"
  description         = "Production TPU for inference"

  runtime_version     = "v2-alpha-tpuv5-lite"

  network_config {
    network     = google_compute_network.tpu_network.name
    subnetwork  = google_compute_subnetwork.tpu_subnet.name
  }

  scheduling_config {
    preemptible = var.use_preemptible
    reserved    = var.use_reservation
  }

  tags = ["tpu-inference", "production"]
}

# Networking
resource "google_compute_network" "tpu_network" {
  name                    = "tpu-inference-network"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "tpu_subnet" {
  name          = "tpu-inference-subnet"
  ip_cidr_range = "10.0.1.0/24"
  region        = var.region
  network       = google_compute_network.tpu_network.id
}

# Firewall rules
resource "google_compute_firewall" "tpu_inference" {
  name    = "allow-tpu-inference"
  network = google_compute_network.tpu_network.name

  allow {
    protocol = "tcp"
    ports    = ["8000", "8080", "22"]
  }

  source_ranges = ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
  target_tags   = ["tpu-inference"]
}

# Load Balancer
resource "google_compute_global_address" "inference_ip" {
  name = "tpu-inference-ip"
}

resource "google_compute_health_check" "inference_health" {
  name = "tpu-inference-health"

  http_health_check {
    port         = 8000
    request_path = "/health"
  }
}

# Outputs
output "tpu_name" {
  value = google_tpu_v2_vm.inference_tpu.name
}

output "external_ip" {
  value = google_compute_global_address.inference_ip.address
}
```

### 2. Container Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install JAX with TPU support
RUN pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Copy application code
COPY . .

# Install the inference engine
RUN pip install -e .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python", "-m", "jax_inference_engine.serving.server", "--host", "0.0.0.0", "--port", "8000"]
```

### 3. Kubernetes Deployment

Create `k8s/deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tpu-inference-engine
  labels:
    app: tpu-inference-engine
spec:
  replicas: 1
  selector:
    matchLabels:
      app: tpu-inference-engine
  template:
    metadata:
      labels:
        app: tpu-inference-engine
    spec:
      nodeSelector:
        cloud.google.com/gke-tpu-accelerator: "v5litepod-8"
      containers:
      - name: inference-engine
        image: gcr.io/my-project/tpu-inference-engine:latest
        ports:
        - containerPort: 8000
        env:
        - name: MODEL_PATH
          value: "/models/llama-7b"
        - name: TPU_CHIPS
          value: "8"
        resources:
          requests:
            google.com/tpu: 8
          limits:
            google.com/tpu: 8
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 120
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 10
        volumeMounts:
        - name: model-storage
          mountPath: /models
          readOnly: true
      volumes:
      - name: model-storage
        gcePersistentDisk:
          pdName: model-storage-disk
          fsType: ext4
---
apiVersion: v1
kind: Service
metadata:
  name: tpu-inference-service
spec:
  selector:
    app: tpu-inference-engine
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
```

## Production-Grade Inference Service

### 1. FastAPI Production Server

Create `jax_inference_engine/serving/production_server.py`:

```python
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field
import asyncio
import logging
import time
from typing import Optional, List, Dict
import prometheus_client
from prometheus_client import Counter, Histogram, Gauge
import uvicorn

from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config

# Metrics
REQUEST_COUNT = Counter('inference_requests_total', 'Total requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('inference_request_duration_seconds', 'Request latency')
ACTIVE_REQUESTS = Gauge('inference_active_requests', 'Active requests')
TOKENS_GENERATED = Counter('inference_tokens_generated_total', 'Total tokens generated')

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192)
    max_tokens: int = Field(default=100, ge=1, le=2048)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1, le=100)
    stream: bool = Field(default=False)

class GenerateResponse(BaseModel):
    generated_text: str
    prompt: str
    tokens_generated: int
    generation_time: float
    tokens_per_second: float

class ProductionInferenceServer:
    """Production-grade inference server with monitoring and reliability."""

    def __init__(self, model_path: str, config_override: Optional[Dict] = None):
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Load configuration
        self.config = get_default_config("llama-7b")
        self.config.hardware.device_type = "tpu"

        if config_override:
            for key, value in config_override.items():
                setattr(self.config, key, value)

        # Initialize engine
        self.logger.info("Initializing inference engine...")
        self.engine = InferenceEngine(self.config)
        self.engine.load_model(model_path)
        self.engine.load_tokenizer(model_path)

        # Warm up
        self.logger.info("Warming up model...")
        self.engine.warmup()

        # Health status
        self.healthy = True
        self.ready = True

        self.logger.info("Production server initialized successfully")

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate text with monitoring and error handling."""
        start_time = time.time()

        try:
            ACTIVE_REQUESTS.inc()

            # Generate text
            result = self.engine.generate(
                request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )

            # Update metrics
            generation_time = time.time() - start_time
            REQUEST_LATENCY.observe(generation_time)
            TOKENS_GENERATED.inc(result.completion_tokens)

            return GenerateResponse(
                generated_text=result.text,
                prompt=request.prompt,
                tokens_generated=result.completion_tokens,
                generation_time=generation_time,
                tokens_per_second=result.tokens_per_second,
            )

        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

        finally:
            ACTIVE_REQUESTS.dec()

    def health_check(self) -> Dict:
        """Health check endpoint."""
        try:
            # Quick inference test
            test_result = self.engine.generate("Test", max_tokens=1, temperature=0.0)

            model_info = self.engine.get_model_info()

            return {
                "status": "healthy",
                "model": model_info.get("architecture", "unknown"),
                "devices": model_info.get("devices", []),
                "memory_usage_mb": model_info.get("memory_usage_mb", 0),
                "test_generation": "passed",
                "timestamp": time.time(),
            }
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            self.healthy = False
            raise HTTPException(status_code=503, detail="Service unhealthy")

# Create FastAPI app
app = FastAPI(
    title="TPU Inference Engine",
    description="Production JAX inference engine for TPUs",
    version="1.0.0",
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Global server instance
server: Optional[ProductionInferenceServer] = None

@app.on_event("startup")
async def startup():
    global server
    model_path = os.getenv("MODEL_PATH", "/models/llama-7b")
    server = ProductionInferenceServer(model_path)

@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    REQUEST_COUNT.labels(method="POST", endpoint="/v1/generate", status="success").inc()
    return await server.generate(request)

@app.get("/health")
async def health():
    return server.health_check()

@app.get("/ready")
async def ready():
    return {"status": "ready", "timestamp": time.time()}

@app.get("/metrics")
async def metrics():
    return prometheus_client.generate_latest()

@app.get("/info")
async def info():
    return server.engine.get_model_info()

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        workers=1,
        log_level="info",
    )
```

### 2. Auto-Scaling Configuration

Create `autoscaling/hpa.yaml`:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: tpu-inference-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: tpu-inference-engine
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: inference_active_requests
      target:
        type: AverageValue
        averageValue: "10"
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Percent
        value: 10
        periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 60
      policies:
      - type: Percent
        value: 50
        periodSeconds: 30
```

## Monitoring and Observability

### 1. Prometheus Configuration

Create `monitoring/prometheus.yaml`:

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  - "tpu_inference_rules.yml"

scrape_configs:
  - job_name: 'tpu-inference-engine'
    static_configs:
      - targets: ['tpu-inference-service:80']
    metrics_path: '/metrics'
    scrape_interval: 10s

alerting:
  alertmanagers:
    - static_configs:
        - targets:
          - alertmanager:9093
```

### 2. Grafana Dashboard

Create `monitoring/grafana_dashboard.json`:

```json
{
  "dashboard": {
    "id": null,
    "title": "TPU Inference Engine",
    "tags": ["tpu", "inference"],
    "timezone": "browser",
    "panels": [
      {
        "id": 1,
        "title": "Requests per Second",
        "type": "stat",
        "targets": [
          {
            "expr": "rate(inference_requests_total[1m])",
            "legendFormat": "RPS"
          }
        ]
      },
      {
        "id": 2,
        "title": "Response Latency",
        "type": "graph",
        "targets": [
          {
            "expr": "histogram_quantile(0.95, rate(inference_request_duration_seconds_bucket[1m]))",
            "legendFormat": "95th percentile"
          },
          {
            "expr": "histogram_quantile(0.50, rate(inference_request_duration_seconds_bucket[1m]))",
            "legendFormat": "50th percentile"
          }
        ]
      },
      {
        "id": 3,
        "title": "Tokens Generated per Second",
        "type": "stat",
        "targets": [
          {
            "expr": "rate(inference_tokens_generated_total[1m])",
            "legendFormat": "Tokens/sec"
          }
        ]
      },
      {
        "id": 4,
        "title": "Active Requests",
        "type": "stat",
        "targets": [
          {
            "expr": "inference_active_requests",
            "legendFormat": "Active"
          }
        ]
      },
      {
        "id": 5,
        "title": "TPU Utilization",
        "type": "graph",
        "targets": [
          {
            "expr": "tpu_utilization_percent",
            "legendFormat": "TPU {{chip}}"
          }
        ]
      }
    ]
  }
}
```

### 3. Alert Rules

Create `monitoring/tpu_inference_rules.yml`:

```yaml
groups:
  - name: tpu_inference_alerts
    rules:
      - alert: TPUInferenceHighLatency
        expr: histogram_quantile(0.95, rate(inference_request_duration_seconds_bucket[5m])) > 10
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "TPU Inference latency is high"
          description: "95th percentile latency is {{ $value }}s"

      - alert: TPUInferenceHighErrorRate
        expr: rate(inference_requests_total{status="error"}[5m]) / rate(inference_requests_total[5m]) > 0.05
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "TPU Inference error rate is high"
          description: "Error rate is {{ $value | humanizePercentage }}"

      - alert: TPUInferenceServiceDown
        expr: up{job="tpu-inference-engine"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "TPU Inference service is down"
          description: "The inference service has been down for more than 1 minute"

      - alert: TPUHighMemoryUsage
        expr: tpu_memory_usage_percent > 90
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "TPU memory usage is high"
          description: "TPU memory usage is {{ $value }}%"
```

## Deployment Automation

### 1. CI/CD Pipeline

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy TPU Inference Engine

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

env:
  PROJECT_ID: ${{ secrets.GCP_PROJECT_ID }}
  GAR_LOCATION: us-central1
  REPOSITORY: tpu-inference
  IMAGE: inference-engine

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest

    steps:
    - name: Checkout
      uses: actions/checkout@v3

    - name: Google Auth
      uses: google-github-actions/auth@v1
      with:
        credentials_json: '${{ secrets.GCP_SA_KEY }}'

    - name: Configure Docker
      run: gcloud auth configure-docker $GAR_LOCATION-docker.pkg.dev

    - name: Build Docker image
      run: |
        docker build -t $GAR_LOCATION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE:$GITHUB_SHA .

    - name: Push Docker image
      run: |
        docker push $GAR_LOCATION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE:$GITHUB_SHA

    - name: Deploy to TPU
      run: |
        gcloud compute tpus tpu-vm ssh production-tpu \
          --zone=us-east5-a \
          --command="docker pull $GAR_LOCATION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE:$GITHUB_SHA && \
                     docker stop inference-engine || true && \
                     docker rm inference-engine || true && \
                     docker run -d --name inference-engine \
                       -p 8000:8000 \
                       -e MODEL_PATH=/models/llama-7b \
                       $GAR_LOCATION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE:$GITHUB_SHA"
```

### 2. Deployment Scripts

Create `scripts/deploy_production.sh`:

```bash
#!/bin/bash
set -e

# Configuration
PROJECT_ID=${PROJECT_ID:-"your-project-id"}
ZONE=${ZONE:-"us-east5-a"}
TPU_NAME=${TPU_NAME:-"production-tpu"}
MODEL_PATH=${MODEL_PATH:-"/models/llama-7b"}
IMAGE_TAG=${IMAGE_TAG:-"latest"}

echo "Deploying TPU Inference Engine to production..."

# Build and push Docker image
echo "Building Docker image..."
docker build -t gcr.io/${PROJECT_ID}/tpu-inference-engine:${IMAGE_TAG} .

echo "Pushing Docker image..."
docker push gcr.io/${PROJECT_ID}/tpu-inference-engine:${IMAGE_TAG}

# Deploy to TPU
echo "Deploying to TPU ${TPU_NAME}..."

# Create deployment script
cat > deploy_remote.sh << EOF
#!/bin/bash
set -e

# Pull latest image
docker pull gcr.io/${PROJECT_ID}/tpu-inference-engine:${IMAGE_TAG}

# Stop existing container
docker stop inference-engine || true
docker rm inference-engine || true

# Run new container
docker run -d \
  --name inference-engine \
  --restart unless-stopped \
  -p 8000:8000 \
  -e MODEL_PATH=${MODEL_PATH} \
  -e TPU_CHIPS=8 \
  -v /models:/models:ro \
  gcr.io/${PROJECT_ID}/tpu-inference-engine:${IMAGE_TAG}

# Wait for service to be ready
echo "Waiting for service to be ready..."
for i in {1..60}; do
  if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "Service is ready!"
    exit 0
  fi
  echo "Attempt \$i/60 failed, waiting 10 seconds..."
  sleep 10
done

echo "Service failed to start"
exit 1
EOF

# Copy and execute deployment script
gcloud compute tpus tpu-vm scp deploy_remote.sh ${TPU_NAME}: \
  --zone=${ZONE} \
  --project=${PROJECT_ID}

gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --command="chmod +x deploy_remote.sh && ./deploy_remote.sh"

# Clean up
rm deploy_remote.sh

echo "Deployment completed successfully!"

# Test deployment
echo "Testing deployment..."
EXTERNAL_IP=$(gcloud compute tpus tpu-vm describe ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --format="value(networkEndpoints[0].accessConfig[0].natIP)")

curl -X POST "http://${EXTERNAL_IP}:8000/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello, world!", "max_tokens": 10}'

echo "Production deployment completed and tested successfully!"
```

## Security Best Practices

### 1. Network Security

```bash
# Create VPC with private subnets
gcloud compute networks create tpu-private-network \
  --subnet-mode=custom

gcloud compute networks subnets create tpu-private-subnet \
  --network=tpu-private-network \
  --range=10.1.0.0/24 \
  --region=us-east5

# Firewall rules for TPU access
gcloud compute firewall-rules create allow-tpu-internal \
  --network=tpu-private-network \
  --allow=tcp:8000,tcp:22 \
  --source-ranges=10.1.0.0/24 \
  --target-tags=tpu-inference

# Cloud NAT for outbound internet access
gcloud compute routers create tpu-router \
  --network=tpu-private-network \
  --region=us-east5

gcloud compute routers nats create tpu-nat \
  --router=tpu-router \
  --region=us-east5 \
  --nat-all-subnet-ip-ranges
```

### 2. Authentication and Authorization

```python
# Add to production server
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi import Security
import jwt

security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify JWT token."""
    try:
        payload = jwt.decode(credentials.credentials, "secret", algorithms=["HS256"])
        return payload
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest, user=Depends(verify_token)):
    # Add rate limiting based on user
    return await server.generate(request)
```

### 3. Secret Management

```bash
# Store secrets in Google Secret Manager
gcloud secrets create model-path --data-file=model_path.txt
gcloud secrets create api-keys --data-file=api_keys.json

# Grant TPU access to secrets
gcloud projects add-iam-policy-binding ${PROJECT_ID} \
  --member="serviceAccount:tpu-service-account@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

## Disaster Recovery and Backup

### 1. Model Backup Strategy

```bash
# Automated model backup
gsutil -m cp -r /models gs://${PROJECT_ID}-model-backups/$(date +%Y%m%d)/

# Cross-region replication
gsutil -m rsync -r gs://${PROJECT_ID}-model-backups/ gs://${PROJECT_ID}-model-backups-backup/
```

### 2. TPU State Management

```python
def create_checkpoint_manager():
    """Create checkpoint manager for model state."""
    import orbax.checkpoint as ocp

    return ocp.CheckpointManager(
        directory="gs://my-bucket/checkpoints/",
        checkpointers={
            'model': ocp.StandardCheckpointer(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=5,
            create=True,
        )
    )

# Periodic state saving
async def save_model_state():
    """Periodically save model state."""
    checkpoint_manager = create_checkpoint_manager()

    state = nnx.state(server.engine.model)
    checkpoint_manager.save(
        step=int(time.time()),
        args={'model': state}
    )
```

## Performance Optimization

### 1. Request Batching

```python
class BatchProcessor:
    """Batch multiple requests for better TPU utilization."""

    def __init__(self, max_batch_size: int = 16, max_wait_time: float = 0.1):
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.pending_requests = []

    async def add_request(self, request: GenerateRequest) -> GenerateResponse:
        """Add request to batch."""
        future = asyncio.Future()
        self.pending_requests.append((request, future))

        if len(self.pending_requests) >= self.max_batch_size:
            await self.process_batch()

        return await future

    async def process_batch(self):
        """Process accumulated requests as batch."""
        if not self.pending_requests:
            return

        batch = self.pending_requests[:self.max_batch_size]
        self.pending_requests = self.pending_requests[self.max_batch_size:]

        # Process batch
        prompts = [req.prompt for req, _ in batch]
        results = server.engine.generate(prompts)

        # Return results
        for (request, future), result in zip(batch, results.results):
            future.set_result(GenerateResponse(
                generated_text=result.text,
                prompt=request.prompt,
                tokens_generated=result.completion_tokens,
                generation_time=result.generation_time,
                tokens_per_second=result.tokens_per_second,
            ))
```

## Next Steps

1. **Set up monitoring dashboards** with the provided Grafana configuration
2. **Implement cost tracking** and optimization automation
3. **Scale horizontally** across multiple TPU pods for higher throughput
4. **Add A/B testing** for model performance comparison
5. **Implement advanced security** with OAuth2 and rate limiting
6. **Set up disaster recovery** procedures and runbooks

This production setup provides a robust foundation for serving LLM inference at scale on Google Cloud TPUs.