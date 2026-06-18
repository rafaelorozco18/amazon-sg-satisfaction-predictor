# Amazon Singapore — Customer Dissatisfaction Risk Predictor

> **Academic Project · Universidad Externado de Colombia · Machine Learning 2 — 2026**  
> Rafael Orozco · Ángel Gómez  
> Case: SMU-19-0043 · Dataset: CSISG 2018 Singapore E-Commerce Survey

**[🚀 Live Demo — Streamlit App]( https://amazon-satisfaction-app-plzqkqyed8yhwpgr8a7vh4.streamlit.app/)** ←

---

## Overview

In June 2018, Amazon ranked **last among 7 major e-commerce players** in Singapore's Customer Satisfaction Index (CSISG), scoring 7.48 vs. Zalora's leading 7.74 — despite having recently launched Prime Now and Amazon Prime in the market.

This project develops a **supervised binary classification model** to proactively identify at-risk customers before they churn, translating the business problem into a full ML pipeline with business-grade threshold analysis, cost simulation, and a deployed Streamlit application.

---

## Business Problem

| Dimension | Detail |
|---|---|
| Business question | Which factors drive dissatisfaction, and who is at risk? |
| Analytical task | Binary supervised classification |
| Target variable | `Satisfaccion_bin` ∈ {0, 1} |
| Threshold | Satisfaction ≥ 7 = Satisfied |
| Class imbalance | 83% satisfied / 17% unsatisfied |
| Intervention horizon | 3–12 months |

**Asymmetric cost structure:**
- False Negative (missed at-risk customer): SGD 200 — lost customer
- False Positive (unnecessary alert): SGD 10 — unneeded CRM action
- FN/FP cost ratio = 20:1 → default threshold of 0.50 is not optimal

---

## Dataset

- **Source:** CSISG 2018 Singapore E-Commerce Survey (case SMU-19-0043)
- **Sample:** n = 200 Amazon customers (fixed-quota CSISG design)
- **Predictors:** 28 variables — 20 service touchpoints + purchase behavior + demographics
- **Competitor context:** 7 companies × 200 respondents = 1,400 total records

**Amazon's competitive position:**

| Attribute | Gap vs. competitors |
|---|---|
| Site Security | **+0.30** (advantage) |
| Payment Process | +0.16 (advantage) |
| Order Tracking | +0.10 (advantage) |
| Delivery Time | **–0.28** (main gap) |
| Special Requests | –0.18 |
| Product Availability | –0.15 |
| Promotions | –0.14 |

---

## Methodology (CRISP-DM)

### Preprocessing Pipeline
```
1. Filter Amazon records only (n = 200)
2. Binarize target: Satisfaction ≥ 7 → 1
3. Encode non-applicable values (97/98/99) as NaN
4. Remove data leakage variables
5. Impute median/mode (train set only)
6. Stratified 80/20 split
7. StandardScaler (fit on train only)
```

### Models Trained
- **Logistic Regression** — L1/L2 regularization, C ∈ {0.01, 0.1, 1, 10}
- **Random Forest** — n_estimators, max_depth, min_samples_leaf

**Hyperparameter selection:** GridSearchCV 5-fold stratified, optimizing ROC-AUC

---

## Results

### Model Comparison (Test Set, n = 50)

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| **ROC-AUC** | **0.976** | 0.964 |
| PR-AUC | **0.996** | 0.994 |
| Accuracy | **0.960** | 0.900 |
| Recall (unsatisfied) | **0.875** | 0.500 |
| F1 (unsatisfied) | **0.875** | 0.615 |
| False Negatives | **1** | 4 |

**Selected model: Logistic Regression** — ΔROC-AUC = 0.012 < 0.02; preferred for interpretability and lower missed-detection rate.

### Threshold Analysis

| Threshold | FN | Total Cost |
|---|---|---|
| 0.50 (default) | 1 | SGD 220 |
| **0.40 (optimal)** | **0** | **SGD 50** |

Adopting threshold **0.40** eliminates all false negatives at a cost of 5 additional unnecessary alerts — a 77% cost reduction vs. default.

### Business Impact Simulation (10,000 customers)

| Scenario | Net Benefit |
|---|---|
| No model (random 20%) | SGD 12,000 |
| Model thr = 0.50 | SGD 124,000 |
| **Model thr = 0.40** | **SGD 134,000** |

**ROI > 400%** · Investment: SGD 25,000 · Incremental benefit: ~SGD 122,000 · Payback in year one

### Key Drivers (both models agree)

| Feature | LR Coefficient | RF Importance |
|---|---|---|
| Special Requests | +0.133 | 0.098 (top) |
| Site Security | +0.170 (top) | 0.084 |
| Product Comparison | +0.149 | 0.083 |
| Order Tracking | — | 0.069 |
| Info Producto | +0.146 | 0.063 |

---

## Deployed Application

Built and deployed on **Streamlit Cloud** — [Live Demo](#) ← *(add link)*

**Features:**
- Individual customer risk scoring
- Probability gauge with traffic-light scale
- Top 5 satisfaction drivers for each evaluated customer
- Adjustable threshold from sidebar (default: 0.40)
- Automatic CRM action recommendation based on risk level

**Tech stack:** `scikit-learn` · `Streamlit` · `pandas` · `matplotlib`  
Model serialized as `model.pkl` — retrain with `entrenar_modelo.py`

---

## Project Structure

```
amazon-sg-satisfaction-predictor/
├── README.md
├── amazon_ml2_final.ipynb          # Full ML pipeline
├── app/
│   ├── app.py                      # Streamlit application
│   ├── model.pkl                   # Serialized model
│   └── entrenar_modelo.py          # Retraining script
├── docs/
│   ├── ProyectoFinalML2.pdf        # Slide deck presentation
│   ├── informe_tecnico.docx        # Technical report
│   └── documentacion_modelo.docx  # Model governance card
└── requirements.txt
```

---

## Model Governance

A full model curation document is included (`documentacion_modelo.docx`) covering:
- Model identification sheet
- Variables and pipeline specification
- Performance metrics
- Assumptions and limitations
- Risks and mitigations
- Ethical considerations
- Monitoring and retraining plan (trigger: ROC-AUC < 0.90)

---

## OKRs Proposed (12 months)

| OKR | Target |
|---|---|
| Close logistics gap | Delivery satisfaction 7.53 → 7.85 |
| Reduce dissatisfaction rate | 17% → 8.8% |
| Improve NPS | Active recommendation rate → 26% |
| Analytical capability | Model latency < 200ms, monthly KPI dashboard |

---

*Universidad Externado de Colombia · Departamento de Matemáticas — Programa de Ciencia de Datos · Mayo 2026*
