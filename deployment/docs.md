# Production Deployment Documentation

**System:** Fair Credit Risk Platform
**Version:** 1.0.0 (Master Upgrade)

## 1. System Architecture

```mermaid
graph TD
    Client[Client App] --> API[FastAPI Gateway]
    API --> Score[/score Endpoint/]
    API --> Explain[/explain Endpoint/]
    API --> Recourse[/recourse Endpoint/]
    
    Score --> Model[Fair-XGBoost (ONNX)]
    Explain --> SHAP[SHAP Cache / KernelExplainer]
    Recourse --> DiCE[DiCE Generator (Offline)]
    
    Model --> FeatureStore[(Redis Feature Store)]
    FeatureStore --> DataLake[(Harmonized Data Lake)]
```

## 2. API Specification
*   **Latency Target:** P99 < 300ms (Scoring), < 1s (Explanation)
*   **Throughput:** 100 RPS per instance (vCPU)

### Endpoints
*   `POST /score`: Returns approval probability + decision.
*   `POST /explain`: Returns feature contribution (SHAP).
*   `POST /recourse`: Returns actionable changes to flip decision.

## 3. Operational Checklist (MRM)

| Item | Requirement | Procedure |
| :--- | :--- | :--- |
| **Drift Monitoring** | PSI < 0.05 Daily | Run `src/evaluation/industrial.py` on daily logs. |
| **Fairness Check** | DPD < 0.01 Weekly | Aggregate weekly scores by protected group. |
| **Latency Alert** | P99 < 500ms | PagerDuty alert if breached > 5 mins. |
| **Rollback** | Indentified Bug | Revert to `previous_model.pkl` and restart pods. |

## 4. Rollback Plan
1.  **Trigger:** PSI > 0.10 or DPD > 0.02 observed in monitoring.
2.  **Action:** `kubectl rollout undo deployment/credit-score-api`.
3.  **Communication:** Notify Risk Committee within 1 hour.
