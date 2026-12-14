<div align="center">

# 🛡️ CreditShield: Default Risk & Tripartite Underwriting Engine

### *Predicting retail loan delinquency and automating credit underwriting decisions to reduce portfolio default rates.*

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Champion_Model-9ACD32?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Benchmark-189AB4?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipelines-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF2B2B?style=for-the-badge)](https://shap.readthedocs.io/)

</div>

---

## Overview

**CreditShield** demonstrates an end-to-end retail credit risk data science pipeline built for the **DS-Accelerator Bootcamp (WeCogno)**. Centered on multi-relational banking records spanning **211,944 historical loan contracts**, **1,664,384 installment records**, **50,600 customer profiles**, and **50,400 live submission proposals**, it frames credit underwriting as a **temporal ranking and tripartite policy optimization problem** under class imbalance (**7.15% matured default rate**).

In retail banking, binary underwriting (*Approve/Reject*) creates severe capital allocation inefficiencies: rejecting borderline applicants sacrifices commercial volume, while blindly approving over-leveraged proposals inflates credit losses. Furthermore, target labels were absent from raw tables and had to be engineered from granular payment schedules. Every architectural decision in this project — from Roll-Rate cohort maturation (`OVER60MOB12`) and a **360-day anti-leakage embargo** to **Walk-Forward Cross-Validation** and **Out-Of-Fold (OOF) quantile policy calibration (`P75/P88`)** — is designed to prevent temporal leakage and deliver a **28.2% relative reduction in portfolio delinquency** (`7.87%` $\rightarrow$ `5.65%`) while preserving **~75% direct automatic approval**.

---

## Key Highlights

- **Substantial Default Reduction Without Commercial Chokeholds:** The Tripartite Credit Policy (`APROVADO`, `REVISAO`, `RECUSADO`) cut the delinquency rate of directly approved loans from **`7.87%` to `5.65%`** (**-2.22 p.p. / -28.2% relative drop**) across all **9/9 consecutive monthly cohorts** in the Out-Of-Time (OOT) validation set, while automatically approving **75.5%** of applications.
- **Empirical Target Engineering (`OVER60MOB12`):** Built the delinquency target from scratch over **1.57M deduplicated installments** (retaining the latest contract version and R$ 0.01 tolerance). Using **Roll-Rate** transition matrices (`30+` $\rightarrow$ `60+` at ~57.5%) and **MOB** stability matrices, we defined default as exceeding 60 days past due within a matured 360-day window (`104,157` matured contracts; `7,446` defaults).
- **4-Stage Feature Selection Funnel (142 $\rightarrow$ 27 Features):** Engineered **125 behavioral and financial features** across 90, 180, 360, and 720-day rolling windows. Applied a strict funnel combining PSI drift screening, half-split **IV $\ge 0.02$ & WOE correlation $> 0.70$**, and **Spearman redundancy pruning**, isolating 27 stable predictors and boosting OOT ROC-AUC by **+11.36 p.p.** (`0.5560` $\rightarrow$ `0.6696`).
- **Leakage-Free Walk-Forward & OOF Policy Calibration:** Enforced a strict **360-day maturation embargo** and customer-level blocking between training (`83,335` contracts) and OOT (`20,822` contracts). Because macro regime shifts caused nominal score underestimation (`5.85%` predicted vs. `7.87%` observed), decision cut-offs were anchored on **Walk-Forward Out-Of-Fold (OOF) quantiles (`P75 = 0.0783`, `P88 = 0.0976`)**, creating a monotonic **6.3x risk separation** between `D1` (`2.69%`) and `D10` (`16.99%`).
- **Cold-Start Resilience & Fairness Governance:** Audited model performance via **TreeSHAP** and segmented OOT evaluation between recurring clients and *Cold-Start* applicants (`pct_parc_atrasadas_360d == NaN`), proving consistent risk reduction across both groups while excluding `sexo` from the feature space for algorithmic fairness.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[🏦 Raw Relational Parquet Tables] --> B[🔬 EDA, Roll-Rate & Target OVER60MOB12]
    B --> C[⚙️ ABT Consolidation & 142 Features]
    C --> D[📉 IV/WOE, PSI & Spearman Funnel]
    D --> E[🤖 Walk-Forward CV & LightGBM Tuning]
    E --> F[🛡️ SHAP Audit & OOF Tripartite Policy]

    style A fill:#0F172A,color:#fff,stroke:none
    style B fill:#0284C7,color:#fff,stroke:none
    style C fill:#306998,color:#fff,stroke:none
    style D fill:#FFD43B,color:#333,stroke:none
    style E fill:#10B981,color:#fff,stroke:none
    style F fill:#EF4444,color:#fff,stroke:none
```

| Stage | Notebook | What happens |
|---|---|---|
| **1. Exploratory Data Analysis** | `01_eda.ipynb` | Relational integrity checks, string/date sanitization, sentinel date flagging (`2025-13-01`), installment version deduplication, and `OVER x MOB` Roll-Rate matrix analysis. |
| **2. Data Transformation & ABT** | `02_transform.ipynb` | Vectorized consolidation of `cadastral`, `emprestimos`, `parcelas`, and `submissao` tables. Exact `OVER60MOB12` maturation filtering and zero-imputation preservation of production anomalies. |
| **3. Feature Engineering & Selection** | `03_features_modelagem.ipynb` | Generation of Group A (contract/demographic) and Group B (120 rolling behavioral windows) features. Multi-stage pruning via PSI, IV/WOE stability, and Spearman correlation ($142 \rightarrow 27$ features). |
| **4. Predictive Modeling** | `04_modelagem.ipynb` | Temporal 80/20 split (`2023-06-06`) with 360-day embargo and client-level blocking. Benchmark across `HistGradientBoosting` (Baseline), `XGBoost`, and `LightGBM` with hyperparameter optimization. |
| **5. Explainability & Diagnostics** | `05_analise_final.ipynb` | Global and temporal **TreeSHAP** audit, non-linear dependence plots, permutation importance across OOT quarters, and bivariate leverage ratio diagnostics (`credito/bem`, `parcela/renda`). |
| **6. Tripartite Credit Policy** | `06_politica.ipynb` | Walk-Forward OOF score generation, constrained grid search for policy cut-offs (`P75/P88`), OOT retrospective simulation, *Cold-Start* segmentation, and submission portfolio projection. |

---

## Challenges & How We Overcame Them

<table>
<tr>
<td width="33%" valign="top">

**⏳ Target Censorship & Version Duplication**

Raw installment logs (`1.66M` rows) contained `4,976` exact duplicates, fractional payments, and up to 52 renegotiation versions per installment, with no explicit default flag. Furthermore, including unmatured contracts diluted delinquency rates. We consolidated payments at the highest installment version (`tolerancia = R$ 0.01`), anchored contract origin at `data_decisao`, and enforced a strict **360-day maturation window (`OVER60MOB12`)**, discarding immature positive events to eliminate right-censoring bias.

</td>
<td width="33%" valign="top">

**📊 Covariate Shift & Production Anomalies**

Comparing historical training data against the live `submissao` table revealed a structural coverage shift (`38.8%` without historical loans in train vs. `4.1%` in submission) alongside 63 submission proposals with extreme `razao_credito_bem` between `80x` and `200x` ($\text{PSI} = 2.77$). Instead of tampering with production numbers or letting unstable ratios corrupt tree splits, we isolated financial ratios from the ML model and deployed a deterministic **Hard Cut (`razao_credito_bem > 10.0`)** as Rule #1 of the credit policy.

</td>
<td width="33%" valign="top">

**🎯 Nominal Mis-calibration vs. Ranking Power**

Between the training period (`6.97%` default) and the OOT window (`7.87%` default), macroeconomic drift caused the model to underestimate nominal probabilities (`5.85%` mean predicted score in OOT), even though decile ranking remained strictly monotonic (`2.69%` in D1 to `16.99%` in D10). We bypassed nominal probability thresholds entirely, calibrating policy cut-offs on **Walk-Forward Out-Of-Fold (OOF) quantiles (`P75` and `P88`)** with a 360-day embargo, guaranteeing volume stability across all 9 OOT cohorts.

</td>
</tr>
</table>

---

## Tech Stack

<table>
  <tr>
    <td><b>Core & Data</b></td>
    <td>Python 3.11 · Pandas · NumPy · PyArrow (Parquet Pipelines) · Vectorized Operations</td>
  </tr>
  <tr>
    <td><b>Machine Learning</b></td>
    <td>LightGBM · XGBoost · Scikit-Learn (HistGradientBoosting, Pipelines) · Joblib</td>
  </tr>
  <tr>
    <td><b>Validation & Selection</b></td>
    <td>Expanding Walk-Forward CV (360-day Embargo & Client Blocking) · Out-Of-Time (OOT) Validation · Information Value (IV) & Weight of Evidence (WOE) · Population Stability Index (PSI)</td>
  </tr>
  <tr>
    <td><b>Explainability & Policy</b></td>
    <td>SHAP (TreeSHAP & Dependence Plots) · Permutation Importance · Wilson 95% Confidence Intervals · OOF Quantile Policy Optimization</td>
  </tr>
  <tr>
    <td><b>Visualization</b></td>
    <td>Matplotlib · Seaborn (Corporate High-Density Styling)</td>
  </tr>
</table>

---

## Project Structure

```bash
DS-Accelerator/
│
├── dados/
│   ├── brutos/                                 # Raw relational Parquet files (cadastral, emprestimos, parcelas, submissao)
│   └── processados/                            # Sanitized ABTs (.parquet), OOF caches & model specifications (.json/.joblib)
│
├── docs/                                       # Project documentation, executive presentation (.pptx) & reports
│
├── figuras/                                    # High-resolution exported plots (300 DPI corporate palette)
│
├── notebooks/
│   ├── 01_eda.ipynb                            # Relational EDA, data hygiene & OVER x MOB Roll-Rate matrices
│   ├── 02_transform.ipynb                      # Vectorized ETL, installment rollup & OVER60MOB12 consolidation
│   ├── 03_features_modelagem.ipynb             # Temporal feature engineering (142) & IV/WOE/PSI selection (27)
│   ├── 04_modelagem.ipynb                      # Walk-Forward CV (360d gap), model benchmark & LightGBM tuning
│   ├── 05_analise_final.ipynb                  # TreeSHAP audit, temporal stability & bivariate leverage analysis
│   └── 06_politica.ipynb                       # OOF Tripartite Policy calibration, OOT simulation & cohort charts
│
├── src/                                        # Auxiliary modular Python functions (type conversion, categorical standardization)
│
├── .gitignore
├── dicionario_dados.xlsx                       # Complete relational data dictionary (69 variables across 4 tables)
├── README - Modelo de inadimplência.pdf        # Official business case & problem framing
├── README.md
└── requirements.txt
```

---

## Key Results (Out-Of-Time Validation — 20,822 Contracts)

### 1. Predictive Model Progression

| Model & Feature Set | Features | ROC-AUC (OOT) | Gain vs. Baseline | Incremental Gain |
|---|---:|---:|---:|---:|
| **Baseline (`HistGradientBoosting`)** | 17 (Initial/Submission) | `0.5560` | — | — |
| **XGBoost Classifier** | 27 (Selected ABT) | `0.6627` | `+10.67 p.p.` | `+0.1067` |
| **LightGBM (Initial)** | 27 (Selected ABT) | `0.6662` | `+11.02 p.p.` | `+0.0035` |
| **🏆 LightGBM Optimized (Champion)** | **27 (Selected ABT)** | **`0.6696`** | **`+11.36 p.p.`** | **`+0.0034`** |

> **Validation Protocol:** Chronological 80/20 split at `2023-06-06` (`83,335` Train / `20,822` OOT) with a strict **360-day maturation embargo** and customer-level deduplication across folds.

**Top Predictive Features (Global |TreeSHAP| Impact & Temporal Stability):**
1. `parc_atrasadas_por_contrato_exec` *(Ratio of delayed installments per executed contract — `0.3097` mean |SHAP|, `0.054–0.070` AUC permutation drop)*
2. `qtd_contratos_executados` *(Volume of prior executed contracts — `0.1369` mean |SHAP|, continuous log-odds risk reducer for loyal borrowers)*
3. `tipo_organizacao` *(Employer organization sector — `0.0820` mean |SHAP|, secondary demographic stabilizer)*
4. `renda_anual` *(Declared annual income — `0.0397` mean |SHAP|, sharp risk penalty below R$ 100k with saturation plateau above R$ 120k)*
5. `idade_anos` *(Applicant age at contract decision — `0.0321` mean |SHAP|, U-shaped risk curve with optimal safety window between 30 and 48 years)*
6. `pct_parc_atrasadas_360d` & `atraso_medio_720d` *(Recent delinquency intensity — linear risk escalation above 18% delayed installments or >2 days average delay)*

---

### 2. Tripartite Credit Policy Performance (Calibrated on Train OOF `P75 / P88`)

| Priority | Decision Track | Operational Trigger Rule (Frozen OOF Parameters) | OOT Volume Share | OOT Default Rate (`OVER60MOB12`) | Relative Risk vs. OOT Average | Submission Share (`N = 50,400`) |
|:---:|---|---|---:|---:|---:|---:|
| **Baseline** | **Status Quo (No Policy)** | *Historical portfolio without model filtering* | `100.0%` *(20,822)* | `7.87%` | `1.00x` | `100.0%` |
| **1st** | 🔴 **RECUSADO (Auto-Reject)** | `razao_credito_bem > 10.0` **OR** `score >= 0.0976` (`P88 OOF`) | `~11.6%` | **`16.01%`** | `2.03x` *(Risk Avoided)* | `~18.2%` |
| **2nd** | 🟡 **REVISAO (Manual Desk)** | `0.0783 <= score < 0.0976` (`[P75, P88) OOF`) & `razao_credito_bem <= 10.0` | `~12.9%` | **`12.97%`** | `1.65x` *(Underwriting Desk)* | `~5.4%` |
| **3rd** | 🟢 **APROVADO (Auto-Approve)** | `score < 0.0783` (`< P75 OOF`) & `razao_credito_bem <= 10.0` | **`~75.5%`** | **`5.65%`** | **`0.72x` (-28.2% Default)** | **`~76.4%`** |

---

## Governance, Limitations & Next Steps

- **Survivorship Bias (*Reject Inference*):** Because `OVER60MOB12` is only observable in historically granted loans, OOT metrics reflect the model's ability to filter out bad payers that slipped through the legacy policy.
- **Retrospective OOT Awareness:** Since the OOT partition was inspected during model diagnostics, policy figures represent a retrospective historical simulation. A controlled **A/B production pilot** is recommended prior to full rollout.
- **Production Drift Monitoring:** Monthly tracking of feature and score PSI (`0.12` in OOT; `0.35` in submission driven by historical coverage shift) alongside periodic probability recalibration (Platt/Isotonic) if nominal $PD$ is required for Expected Credit Loss ($ECL$) provisioning.

---

## About the Author

I'm a Data Scientist focused on building robust, explainable, and business-driven machine learning solutions. Rather than treating models as black boxes, I combine rigorous data hygiene, strict anti-leakage temporal validation protocols, and vectorized Python engineering to solve real operational bottlenecks. This repository reflects my commitment to software engineering best practices, critical data analysis, and transparent technical storytelling.

<div align="center">

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/gabriel-chaves-veras)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Gabverz)
[![Email](https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:gabrielveras.dev@gmail.com)

</div>
