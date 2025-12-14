# Credit Risk Probability Model for Alternative Data

An End-to-End Implementation for Building, Deploying, and Automating a Credit Risk Model

## Project Overview

This project implements a credit scoring model for Bati Bank's buy-now-pay-later service partnership with an eCommerce platform. The model uses behavioral transaction data to predict credit risk probability for customers.

## Credit Scoring Business Understanding

### How does the Basel II Accord's emphasis on risk measurement influence our need for an interpretable and well-documented model?

The Basel II Capital Accord emphasizes three pillars: minimum capital requirements, supervisory review, and market discipline. Under Pillar 1, banks must calculate risk-weighted assets using internal ratings-based (IRB) approaches, which require robust, validated, and well-documented risk models. This regulatory framework mandates that:

1. **Model Interpretability**: Regulators need to understand how models make decisions to ensure they're not introducing systemic risk. An interpretable model allows stakeholders to validate that the model's logic aligns with business understanding and regulatory requirements.

2. **Documentation Requirements**: Basel II requires comprehensive documentation of model methodology, assumptions, validation procedures, and performance metrics. This documentation must demonstrate that the model is sound, reliable, and appropriate for its intended use.

3. **Risk Measurement Accuracy**: The accord requires banks to accurately measure credit risk to determine appropriate capital reserves. Poorly documented or "black box" models cannot be validated, potentially leading to regulatory penalties or capital requirement miscalculations.

4. **Model Governance**: Banks must establish governance frameworks that ensure models are regularly reviewed, updated, and monitored. Interpretable models facilitate this ongoing governance process.

Therefore, our model must be transparent, well-documented, and explainable to meet regulatory compliance and enable effective risk management.

### Since we lack a direct "default" label, why is creating a proxy variable necessary, and what are the potential business risks of making predictions based on this proxy?

**Why a Proxy Variable is Necessary:**

1. **No Historical Loan Data**: The eCommerce platform has transaction data but no loan repayment history. Without actual default labels, we cannot train a supervised model directly on the target variable we care about (loan default).

2. **Behavioral Patterns as Indicators**: Research in alternative credit scoring suggests that behavioral patterns (purchase frequency, transaction amounts, engagement levels) correlate with creditworthiness. Customers who are disengaged or have irregular spending patterns may be higher risk.

3. **RFM as a Proxy**: By using Recency, Frequency, and Monetary (RFM) analysis combined with clustering, we can identify customer segments. The least engaged segment (low frequency, low monetary value, high recency) serves as a proxy for high-risk customers who might default.

**Potential Business Risks:**

1. **Proxy Mismatch**: The proxy (disengaged customers) may not perfectly correlate with actual default risk. A customer might be disengaged from the platform but still creditworthy, or highly engaged but financially unstable.

2. **Selection Bias**: Customers who use the platform frequently may have different characteristics than those who would use buy-now-pay-later services. This could lead to model performance degradation when applied to new customer segments.

3. **Concept Drift**: Customer behavior patterns may change over time, making the proxy less relevant. The model needs continuous monitoring and retraining.

4. **False Positives/Negatives**: Incorrectly labeling low-risk customers as high-risk could result in lost business opportunities, while incorrectly labeling high-risk customers as low-risk could lead to increased defaults and financial losses.

5. **Regulatory Scrutiny**: Regulators may question the validity of proxy-based models, especially if they cannot demonstrate strong correlation with actual default outcomes. This could require additional validation and justification.

6. **Model Validation Challenges**: Without actual default data, it's difficult to validate model performance on the true target variable. We must rely on surrogate metrics and business logic validation.

### What are the key trade-offs between using a simple, interpretable model (like Logistic Regression with WoE) versus a complex, high-performance model (like Gradient Boosting) in a regulated financial context?

**Simple, Interpretable Models (Logistic Regression with WoE):**

**Advantages:**
- **Regulatory Compliance**: Easy to explain to regulators, auditors, and business stakeholders. Each coefficient can be interpreted as the impact of a feature on the log-odds of default.
- **Transparency**: The decision-making process is fully transparent. Stakeholders can understand exactly why a customer received a particular score.
- **Stability**: Less prone to overfitting and more stable predictions across different data distributions.
- **Debugging**: Easier to identify and fix issues when model performance degrades.
- **Regulatory Approval**: More likely to receive regulatory approval due to interpretability requirements.

**Disadvantages:**
- **Performance Limitations**: May achieve lower predictive performance (AUC, precision, recall) compared to complex models, especially with non-linear relationships.
- **Feature Engineering Dependency**: Requires extensive feature engineering (like WoE transformation) to capture non-linear patterns.
- **Assumptions**: Assumes linear relationships in log-odds space, which may not hold for all features.

**Complex, High-Performance Models (Gradient Boosting):**

**Advantages:**
- **Higher Performance**: Typically achieves better predictive metrics (AUC, F1-score) by capturing complex non-linear interactions and patterns.
- **Less Feature Engineering**: Can automatically learn feature interactions and non-linear relationships.
- **Robustness**: Often more robust to outliers and missing values.

**Disadvantages:**
- **Black Box Nature**: Difficult to explain individual predictions, making regulatory approval challenging.
- **Model Risk**: Harder to validate and understand failure modes, increasing model risk.
- **Compliance Challenges**: May not meet regulatory requirements for model interpretability, especially under Basel II/III frameworks.
- **Overfitting Risk**: More prone to overfitting, especially with limited data.
- **Maintenance Complexity**: Harder to maintain, debug, and update.

**Best Practice Approach:**

In a regulated financial context, a hybrid approach is often recommended:

1. **Primary Model**: Use Logistic Regression with WoE for regulatory compliance and interpretability.
2. **Validation Model**: Use Gradient Boosting as a benchmark to validate that the simpler model isn't missing critical patterns.
3. **Ensemble**: If performance gap is significant, consider using Gradient Boosting predictions as an additional feature in the Logistic Regression model, or use it for specific high-value decisions where interpretability is less critical.
4. **Documentation**: Thoroughly document both models, their performance, and the rationale for model selection.

The choice ultimately depends on the balance between regulatory requirements, business needs, and acceptable model risk levels.

## Project Structure

```
credit-risk-model/
├── .github/workflows/ci.yml   # CI/CD pipeline
├── data/                       # Data directory (gitignored)
│   ├── raw/                   # Raw data
│   └── processed/             # Processed data for training
├── notebooks/
│   └── eda.ipynb              # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── data_processing.py     # Feature engineering and data processing
│   ├── train.py               # Model training script
│   ├── predict.py             # Inference script
│   └── api/
│       ├── __init__.py
│       ├── main.py            # FastAPI application
│       └── pydantic_models.py # Pydantic models for API
├── tests/
│   └── test_data_processing.py # Unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd credit-risk-model
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Data Preparation

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/atwine/xente-challenge)
2. Place the raw data files in `data/raw/`

### Running the Project

1. **Exploratory Data Analysis**:
```bash
jupyter notebook notebooks/eda.ipynb
```

2. **Feature Engineering**:
```bash
python src/data_processing.py
```

3. **Model Training**:
```bash
python src/train.py
```

4. **Run Tests**:
```bash
pytest tests/
```

5. **Start API**:
```bash
uvicorn src.api.main:app --reload
```

6. **Run with Docker**:
```bash
docker-compose up
```

## Model Details

The model uses:
- **RFM Analysis**: Recency, Frequency, Monetary metrics for customer segmentation
- **K-Means Clustering**: To identify high-risk customer segments
- **Feature Engineering**: WoE transformation, aggregation features, temporal features
- **Multiple Models**: Logistic Regression, Random Forest, XGBoost, LightGBM
- **MLflow**: For experiment tracking and model versioning

## API Endpoints

- `GET /`: Health check
- `POST /predict`: Predict credit risk probability for a customer

## CI/CD

The project includes a GitHub Actions workflow that:
- Runs code linting (flake8)
- Executes unit tests (pytest)
- Fails the build if any checks fail

## License

This project is part of the 10 Academy KAIM Week 4 Challenge.


