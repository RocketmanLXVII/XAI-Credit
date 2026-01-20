# Explainable AI for Fair and Transparent Credit Scoring

## Project Overview
This project implements a unified **Trustworthy Credit Scoring Framework** that balances predictive performance, fairness, and explainability. It is designed to comply with regulatory standards such as **GDPR Article 22** and **ECOA**.

The system integrates:
- **Gradient Boosted Trees** with monotonic constraints for accuracy and interpretability.
- **Fairlearn** for bias mitigation (Demographic Parity / Equalized Odds).
- **SHAP** for stable local and global explanations.
- **DiCE** for actionable counterfactual recourse.

## Project Structure
```
├── data/               # Raw and processed datasets
├── notebooks/          # Jupyter notebooks for experimentation
├── src/                # Source code
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model training and fairness wrappers
│   ├── evaluation/     # Metrics for accuracy, fairness, and XAI stability
│   └── utils/          # Helper functions
├── requirements.txt    # Python dependencies
├── project_design.md   # Detailed system design document
└── README.md           # This file
```

## Getting Started

### Prerequisites
- Python 3.8+

### Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
(Instructions to be added as modules are implemented)

## Documentation
See [project_design.md](project_design.md) for the full architectural specification.
