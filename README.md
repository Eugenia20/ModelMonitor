
# ModelMonitor

**A model-agnostic, production-oriented machine learning observability platform.**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![Tests](https://img.shields.io/badge/Verified%20baseline-328%20passing-brightgreen)
![Version](https://img.shields.io/badge/Version-0.1.0-blue)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange)

## Overview

ModelMonitor is a backend platform designed to monitor deployed machine
learning models throughout their operational lifecycle.

Machine learning models can experience changes in input distributions,
data quality degradation, and declining reliability after deployment.
These changes may remain undetected until they affect business outcomes.

ModelMonitor provides a centralized infrastructure for collecting
prediction events, managing reference distributions, detecting feature
drift, and evaluating incoming data quality.

The platform is model-agnostic and framework-independent. Models can
integrate with ModelMonitor through its REST API without requiring
changes to their underlying training framework or architecture.

## Project Objectives

- Provide centralized monitoring for deployed machine learning models.
- Detect statistical changes in production feature distributions.
- Identify data quality problems in incoming prediction events.
- Maintain version-specific reference distributions.
- Support organization-scoped model management.
- Provide a foundation for enterprise authentication and authorization.
- Enable future automated monitoring and alerting workflows.

## Core Capabilities

### Model Registry

- Organization management.
- Model registration.
- Model version management.
- Version-specific input schema definitions.
- Organization-scoped resource management.

### Prediction Event Ingestion

- REST API-based prediction event ingestion.
- Input validation against registered model schemas.
- Request-level uniqueness enforcement.
- Persistent storage of prediction events.
- Time-based retrieval of monitoring data.

### Schema Validation

- JSON Schema Draft 2020-12 support.
- Numerical and categorical feature validation.
- Required property validation.
- Additional property restrictions.
- Internal JSON Schema reference resolution.

### Reference Distribution Management

- Version-specific reference dataset registration.
- Numerical reference distribution generation.
- Categorical reference distribution generation.
- Reference statistics calculation and validation.
- Persistent storage of reference distributions.

### Data Drift Detection

ModelMonitor implements Population Stability Index (PSI) for
numerical and categorical feature distributions.

Supported monitoring capabilities include:

- Numerical feature drift detection.
- Categorical feature drift detection.
- Histogram-based PSI calculation.
- Reference-to-current distribution comparison.
- Time-window-based monitoring.
- Unified numerical and categorical drift reports.

### Data Quality Monitoring

- Evaluation of incoming feature data.
- Identification of data quality issues.
- Integration of data quality results into monitoring reports.

### Unified Monitoring

- Combined drift and data quality reporting.
- Time-window-based monitoring queries.
- Paginated data retrieval.
- Snapshot-consistent monitoring reads.
- Query efficiency improvements.
- Organization-scoped monitoring operations.

### Authentication Foundation

The platform includes an initial OpenID Connect authentication
foundation:

- OIDC provider configuration.
- Trusted provider metadata discovery.
- JWKS endpoint discovery.
- JWT signature verification.
- Issuer and audience validation.
- Access token expiration validation.
- Asynchronous token verification.
- FastAPI authentication dependencies.

Full identity mapping, role-based access control, and API-wide
authorization are under development.

## System Architecture

```mermaid
flowchart TD
    A[External ML Models and Applications]
    B[ModelMonitor REST API]
    C[Organization and Model Registry]
    D[Prediction Event Ingestion]
    E[Reference Distribution Management]
    F[Schema Validation]
    G[Monitoring Engine]
    H[Numerical Drift]
    I[Categorical Drift]
    J[Data Quality]
    K[Unified Monitoring Reports]
    L[(PostgreSQL)]
    M[OIDC Authentication Foundation]

    A --> B
    M -. Authentication Foundation .-> B
    B --> C
    B --> D
    B --> E
    B --> G
    D --> F
    F --> L
    C --> L
    E --> L
    G --> L
    G --> H
    G --> I
    G --> J
    H --> K
    I --> K
    J --> K
```

The application follows a layered architecture that separates API
endpoints, business logic, database access, persistence models,
validation schemas, and infrastructure components.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| API framework | FastAPI |
| ASGI server | Uvicorn |
| Database | PostgreSQL 16 |
| ORM | SQLAlchemy Async |
| Database driver | asyncpg |
| Database migrations | Alembic |
| Configuration | Pydantic Settings |
| Schema validation | JSON Schema Draft 2020-12 |
| Authentication | OpenID Connect, JWT, JWKS |
| HTTP client | HTTPX |
| Local database infrastructure | Docker Compose |
| Testing | pytest, pytest-asyncio |
| Coverage tooling | pytest-cov |
| Linting and formatting | Ruff |
| Static type checking | MyPy |
| Build system | Hatchling |

## Project Structure

```text
ModelMonitor/
├── experiments/
│   └── ai4i/
│       ├── prepare_data.py
│       ├── register_model.py
│       ├── train_model.py
│       └── send_predictions.py
├── migrations/
│   ├── versions/
│   └── env.py
├── src/
│   └── modelmonitor/
│       ├── api/
│       │   └── v1/
│       ├── core/
│       ├── infrastructure/
│       ├── models/
│       ├── repositories/
│       ├── schemas/
│       ├── services/
│       └── main.py
├── tests/
├── .env.example
├── .gitignore
├── alembic.ini
├── compose.yaml
├── pyproject.toml
└── README.md
```

### Application Layers

| Directory | Responsibility |
|---|---|
| `api/` | REST API endpoints and routing |
| `core/` | Configuration, authentication and schema validation |
| `infrastructure/` | Database connectivity and infrastructure |
| `models/` | SQLAlchemy persistence models |
| `repositories/` | Database access operations |
| `schemas/` | API request and response schemas |
| `services/` | Business logic and monitoring algorithms |
| `migrations/` | Database schema version management |
| `tests/` | Automated unit and integration tests |
| `experiments/` | Demonstration and experimental integrations |

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Docker with Docker Compose
- Access to the ModelMonitor repository

### 1. Clone the Repository

```bash
git clone https://github.com/Eugenia20/ModelMonitor.git
cd ModelMonitor
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
```

### 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the application:

```bash
python -m pip install -e .
```

Install development dependencies:

```bash
python -m pip install --group dev
```

The dependency group installation command requires a version of pip
that supports dependency groups.

### 4. Configure Environment Variables

Create a local `.env` file using `.env.example`.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Example development configuration:

```dotenv
MODELMONITOR_APP_NAME=ModelMonitor
MODELMONITOR_APP_VERSION=0.1.0
MODELMONITOR_ENVIRONMENT=development

POSTGRES_USER=modelmonitor
POSTGRES_PASSWORD=modelmonitor_dev
POSTGRES_DB=modelmonitor

MODELMONITOR_DATABASE_URL=postgresql+asyncpg://modelmonitor:modelmonitor_dev@localhost:5433/modelmonitor

MODELMONITOR_OIDC_ISSUER=
MODELMONITOR_OIDC_AUDIENCE=
```

The PostgreSQL service is exposed locally on port `5433` by the
Docker Compose configuration.

The credentials above are development examples only. They must not
be reused in production environments.

Never commit real credentials, access tokens, private keys, or
local `.env` files to version control.

### 5. Start PostgreSQL

```bash
docker compose up -d postgres
```

Verify the database service:

```bash
docker compose ps
```

### 6. Apply Database Migrations

```bash
python -m alembic upgrade head
```

### 7. Start the Application

```bash
python -m uvicorn modelmonitor.main:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

## API Documentation

ModelMonitor provides automatically generated OpenAPI documentation.

| Resource | URL |
|---|---|
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI specification | http://127.0.0.1:8000/openapi.json |
| Liveness endpoint | http://127.0.0.1:8000/api/v1/health/live |
| Readiness endpoint | http://127.0.0.1:8000/api/v1/health/ready |

The API is organized under the `/api/v1` namespace.

Available API resource groups include:

- Health and readiness.
- Organizations.
- Models.
- Model versions.
- Prediction events.
- Reference datasets.
- Monitoring and drift evaluation.

Refer to the generated OpenAPI documentation for endpoint paths,
request schemas, response schemas, and supported parameters.

## Monitoring Workflow

A typical ModelMonitor integration follows these steps:

1. Register an organization.
2. Register a machine learning model.
3. Register a model version and its input schema.
4. Register representative reference data.
5. Send prediction events from the deployed model.
6. Request monitoring results for a selected time window.
7. Evaluate feature drift and data quality results.

```mermaid
flowchart LR
    A[Register Model] --> B[Register Version]
    B --> C[Register Reference Data]
    C --> D[Ingest Prediction Events]
    D --> E[Evaluate Monitoring Window]
    E --> F[Generate Monitoring Report]
```

## Drift Detection Methodology

ModelMonitor uses Population Stability Index to quantify changes
between reference and current feature distributions.

The general PSI formulation is:

```math
PSI = \sum_{i=1}^{n}(q_i-p_i)\ln\left(\frac{q_i}{p_i}\right)
```

Where:

- `p_i` represents the reference distribution proportion.
- `q_i` represents the current distribution proportion.
- `n` represents the number of numerical bins or categorical groups.

PSI measures distribution changes rather than directly measuring
predictive accuracy. Statistical drift should therefore be
interpreted alongside operational and model-specific context.

## Demonstration: Predictive Maintenance

The repository includes an experimental integration using the
AI4I 2020 Predictive Maintenance dataset.

The demonstration is intended to validate the ModelMonitor
integration workflow, including:

- Data preparation.
- Machine learning model training.
- Model registration.
- Prediction event submission.
- Monitoring and drift evaluation.

The demonstration is located in:

```text
experiments/ai4i/
```

The dataset and generated model artifacts are excluded from version
control. They must be obtained or regenerated locally.

Dataset source:

[UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The demonstration is a reference integration only. ModelMonitor
is not restricted to predictive maintenance applications.

## Testing and Code Quality

ModelMonitor includes automated tests covering application
functionality, monitoring algorithms, database operations,
authentication components, and API behavior.

### Run Automated Tests

```bash
python -m pytest -q
```

Database-backed tests require an appropriately configured test
database environment.

### Run Linting

```bash
python -m ruff check .
```

### Check Source Formatting

```bash
python -m ruff format --check src/modelmonitor
```

### Run Static Type Checking

```bash
python -m mypy src/modelmonitor
```

### Verified Development Baseline

| Quality Check | Last Verified Result |
|---|---|
| Automated tests | 328 passed |
| Ruff linting | Passed |
| Source formatting | Completed |
| MyPy strict type checking | No issues in 53 source files |

These results represent the last verified local development
checkpoint, not a live continuous integration status.

## Security

ModelMonitor is being developed with enterprise security
requirements in mind.

Implemented security foundations include:

- Environment-based configuration.
- JSON Schema input validation.
- Organization-scoped data operations.
- OIDC provider discovery.
- JWT signature and claims verification.
- Authentication dependency infrastructure.

Security capabilities under development include:

- External identity-to-local-user mapping.
- Organization membership enforcement.
- Role-based access control.
- API-wide authentication and authorization.
- Authentication service reliability improvements.
- Additional security hardening.

The current development version must not be exposed directly
to the public internet or used to process sensitive production
data without completing the required security controls.

## Development Roadmap

| Capability | Status |
|---|---|
| Core backend architecture | Implemented |
| Organization and model registry | Implemented |
| Model version management | Implemented |
| Schema validation | Implemented |
| Prediction event ingestion | Implemented |
| Reference distribution management | Implemented |
| Numerical drift detection | Implemented |
| Categorical drift detection | Implemented |
| Data quality monitoring | Implemented |
| Unified monitoring reports | Implemented |
| OIDC authentication foundation | Implemented |
| Enterprise authentication and authorization | In progress |
| Continuous integration | Planned |
| Automated monitoring and scheduling | Planned |
| Alerting and notification delivery | Planned |
| Model performance monitoring | Planned |
| Production application containerization | Planned |
| Operational observability | Planned |
| Continuous deployment | Planned |
| Production readiness validation | Planned |

## Project Status

ModelMonitor is currently under active development.

The current version focuses on building a reliable,
model-agnostic monitoring backend with statistical monitoring,
structured data validation, database consistency, and enterprise
security foundations.

The platform is not yet considered production-ready.

## Licensing

No open-source license has been granted at this stage.

## Project Maintainer

Developed and maintained as an independent machine learning
engineering project.
