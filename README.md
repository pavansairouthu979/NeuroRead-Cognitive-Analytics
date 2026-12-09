# 🧠 NeuroRead RAG: Interpretable Reading Engagement Metrics & Research-Grounded Analytics from EEG and Eye-Tracking Data

> **Authors:** Pagidimarri Poorna Chandra, Routhu Pavan Sai, Majeti NagaSai Rishi, Buddavarapu Taraka Venkata Manikanta, Padala Bhanu Prakash Reddy  
> **Affiliation:** Department of Computer Science and Engineering, SRM University AP, Andhra Pradesh, India  
> **Corpus:** ZuCo 1.0 (Zurich Cognitive Language Processing Corpus — Simultaneous 128-Channel EEG & 500 Hz Eye-Tracking)  
> **Clinical Scope:** Strictly **Non-Diagnostic** — An interpretable physiological measurement, clustering, and literature-grounded educational reporting framework.

---

## 📖 Table of Contents
1. [Project Overview & Motivation](#-1-project-overview--motivation)
2. [Problem Statement & Research Gap](#-2-problem-statement--research-gap)
3. [End-to-End System Architecture](#-3-end-to-end-system-architecture)
4. [Dataset & Signal Acquisition (ZuCo 1.0)](#-4-dataset--signal-acquisition-zuco-10)
5. [Stage 1: Signal Processing & Feature Extraction (From Raw `.mat` to `.csv`)](#-5-stage-1-signal-processing--feature-extraction-from-raw-mat-to-csv)
6. [Stage 2: Intra-Reader Standardization, Composite Indices & Confound Control](#-6-stage-2-intra-reader-standardization-composite-indices--confound-control)
7. [Stage 3: Unsupervised Machine Learning Clustering & Benchmarks](#-7-stage-3-unsupervised-machine-learning-clustering--benchmarks)
8. [Stage 4: Predictive Validation, Fatigue Changepoints & Exploratory Findings](#-8-stage-4-predictive-validation-fatigue-changepoints--exploratory-findings)
9. [Stage 5: Scientific RAG (S-RAG) Engine — Retrieval, Synthesis & Guardrails](#-9-stage-5-scientific-rag-s-rag-engine--retrieval-synthesis--guardrails)
10. [Dashboard, Recommendations & Multi-Format Reporting](#-10-dashboard-recommendations--multi-format-reporting)
11. [User Guide: How to Understand & Interpret the App](#-11-user-guide-how-to-understand--interpret-the-app)
12. [Using Your Own Data, LLM Setup & REST API](#-12-using-your-own-data-llm-setup--rest-api)
13. [Repository Structure](#-13-repository-structure)
14. [Installation, How to Run & Troubleshooting](#-14-installation-how-to-run--troubleshooting)
15. [Limitations, Guardrails & Future Work](#-15-limitations-guardrails--future-work)
16. [References](#-16-references)

---

## 🎯 1. Project Overview & Motivation

Reading involves continuous allocation of visual attention, working memory, lexical access, and oculomotor control across every sentence. When a person reads silently, cognitive bottlenecks (confusion, vocabulary overload, rereading regressions, or mental fatigue) are **invisible from the outside** and cannot be inferred from the text alone.

**NeuroRead RAG** converts complex, nested multimodal recordings (EEG brainwaves + infrared eye-tracking) from the **ZuCo 1.0 corpus** into:
1. **Clean, sentence-level physiological CSV tables** (8 core metrics + spectral band powers + linguistic confound covariates).
2. **Transparent intra-session standardized scores and heuristic indices** comparing every sentence to the reader's *own* baseline rather than arbitrary population norms.
3. **Unsupervised ML sentence clustering & cross-modal validation** comparing **K-Means**, **Fuzzy C-Means (FCM)**, **Gaussian Mixture Models (GMM)**, **HDBSCAN**, **Agglomerative Clustering**, and **BIRCH**.
4. **Scientific Retrieval-Augmented Generation (S-RAG)** that grounds every metric and friction sentence in **190+ peer-reviewed neuroscience papers** via dual BM25 + Dense Semantic search, Reciprocal Rank Fusion (RRF), contradiction detection, and non-diagnostic safety guardrails.
5. **An Interactive Web Dashboard & 10-Section Assessment Reports** (`HTML`, `Markdown`, `JSON`).

---

## ❓ 2. Problem Statement & Research Gap

| Challenge | Why Existing Approaches Fall Short | How NeuroRead Addresses It |
| :--- | :--- | :--- |
| **1. Hidden Silent Reading States** | Comprehension quizzes only measure recall *after* reading finishes, missing the exact sentence where working memory stalled. | Computes synchronous sentence-by-sentence EEG + eye-tracking indicators across 250–407 trials per participant. |
| **2. Single-Modality Ambiguity** | Eye-tracking shows *where* eyes pause, but long fixations could mean deep thought, rare vocabulary, fatigue, or mind-wandering. EEG captures cortical load, but lacks word-level gaze localization. | Fuses **3 EEG spectral metrics** with **5 eye-tracking metrics** into a joint 8-feature sentence profile. |
| **3. Nested Data & Lexical Confounds** | ZuCo distributes deeply nested MATLAB `.mat` structs (`sentenceData`), not flat tables. Moreover, longer/rarer sentences naturally increase reading time ($r \approx 0.37$), confusing text difficulty with reader struggle. | Provides a reproducible `.mat → .csv` pipeline plus **LOSO Ridge Regression residualization** over word count, Zipf frequency, GPT-2 surprisal, and syntax depth. |
| **4. Lack of Ground-Truth Concentration Labels** | ZuCo has no sentence-level ground-truth concentration percentages, yet black-box AI tools often fabricate clinical claims or unverified thresholds. | Anchors explanations in peer-reviewed literature via **S-RAG with DOI citations**, enforces strict **non-diagnostic guardrails**, and explicitly distinguishes computational baselines from clinical norms. |

---

## 🏗️ 3. End-to-End System Architecture

NeuroRead operates across two synchronized pipelines: a **deterministic measurement, RAG interpretation, and reporting pathway**, and a **secondary ML clustering & validation pathway**.

```mermaid
flowchart TD
    subgraph L1["1. Raw Multimodal Acquisition & Extraction"]
        MAT["ZuCo 1.0 MATLAB Files (.mat)<br/>128-ch EEG (500 Hz) + EyeLink 1000 Gaze"] --> EXT["Signal Extractor<br/>feature_extractor.py / mat_processor.py<br/>Welch PSD (Theta 4-8, Alpha 8-13, Beta 13-30 Hz)<br/>+ Reliability Gating & Word-Level Gaze Means"]
        EXT --> CSV["Sentence-Level Rectangular CSV<br/>[EEI, FMT, ASM, GD, TRT, FFD, PupilSize, FixationCount]<br/>+ ThetaPower, AlphaPower, BetaPower, AlphaBaseline"]
    end

    subgraph L2["2. Standardization & Confound Residualization"]
        CSV --> NLP["Text Complexity Features (text_features.py)<br/>Word Count, Zipf Rarity, GPT-2 Surprisal, FKGL, Reading Ease"]
        CSV --> RZ["Intra-Reader Robust Z-Scores (MAD)<br/>& Composite Proxies (REI, CWI, SAI, MWLI, LES)"]
        NLP --> RIDGE["LOSO Ridge Confound Residualizer<br/>Subtracts Text Complexity → *_resid, *_rz"]
        RZ --> RIDGE
    end

    subgraph L3["3. ML Clustering & Empirical Validation"]
        CSV --> SPLIT["11 Train Readers (3,243 sent.) vs. ZPH Held-Out (250 sent.)<br/>Training-Only Median Imputation & RobustScaler"]
        SPLIT --> CLUST["6 Clustering Algorithms (K=5 / BIC Sweep)<br/>Fuzzy C-Means, K-Means, GMM, HDBSCAN, Ward, BIRCH"]
        RIDGE --> VAL["LOSO Predictive Validation (predictive_models.py)<br/>Logistic Regression AUROC + Piecewise Fatigue Changepoint"]
    end

    subgraph L4["4. Scientific RAG (S-RAG) & Guardrails"]
        DISC["Paper Discovery (OpenAlex, Semantic Scholar, PubMed, Crossref)<br/>→ Section-Aware Chunker (ScientificChunker)"] --> DB[("SQLite Vector Store<br/>scientific_literature.db<br/>BM25 + TF-IDF Dense Vectors")]
        RZ --> RET["HybridRetriever (RRF α=0.5) + ScientificReranker<br/>+ ContradictionDetector"]
        DB --> RET
        RET --> GEN["LLMMetricRAGGenerator<br/>(Groq / Gemini / OpenRouter / Ollama / Local Neural Synthesizer)<br/>+ Peak Friction Sentence Diagnosis"]
        GEN --> GUARD["ScientificGuardrailValidator<br/>Strips Clinical/Diagnostic Claims"]
    end

    subgraph L5["5. End-User Delivery"]
        GUARD --> REP["10-Section Final Reports<br/>Markdown, Standalone HTML & JSON"]
        CLUST --> REP
        VAL --> REP
        REP --> UI["Interactive Web Dashboard (server.py)<br/>http://127.0.0.1:8080/"]
    end
```

---

## 📊 4. Dataset & Signal Acquisition (ZuCo 1.0)

The framework operates on the **Zurich Cognitive Language Processing Corpus (ZuCo 1.0)** (Hollenstein et al., 2018):

* **Participants:** 12 healthy adult native English speakers (`ZAB`, `ZDM`, `ZDN`, `ZGW`, `ZJM`, `ZJN`, `ZJS`, `ZKB`, `ZKH`, `ZKW`, `ZMG`, `ZPH`; 5 female, 7 male, ages 22–54, right-handed).
* **EEG Hardware:** 128-channel EGI HydroCel Geodesic Sensor Net sampled at $f_s = 500\text{ Hz}$ (vertex reference $C_z$), preprocessed with the **Automagic** artifact-cleaning pipeline (retaining 105 scalp channels after removing 23 perimeter face/neck channels).
* **Eye-Tracking Hardware:** **EyeLink 1000** infrared video-based tracker at $500\text{ Hz}$ capturing fixations, saccades, regressions, and uncalibrated pupil diameter.
* **Reading Paradigms:**
  * **Task 1 — Sentiment Reading (`task1_SR`):** 400 movie review sentences.
  * **Task 2 — Normal Reading (`task2_NR`):** 300 Wikipedia biographical sentences (including 36 pseudo-random control questions). Yields **3,493 usable participant-sentence rows** (**3,243** across 11 participants + **250** for `ZPH`; sentences 50–99 are absent from the released NR files for `ZPH` and `ZJS`, and 3 `ZPH` trials lack EEG).
  * **Task 3 — Task-Specific Reading (`task3_TSR`):** 407 relation-focused sentences (**4,698** usable participant-sentence rows).

---

## ⚙️ 5. Stage 1: Signal Processing & Feature Extraction (From Raw `.mat` to `.csv`)

ZuCo stores data as nested MATLAB structures (`sentenceData`) containing raw EEG matrices (`rawData`), sentence strings (`content`), and word-level fixation objects (`words`).

### 5.1 Spectral Estimation (Welch PSD) & Reliability Gating
In [`neuroread_rag/participant_analysis/feature_extractor.py`](neuroread_rag/participant_analysis/feature_extractor.py) and [`mat_processor.py`](neuroread_rag/participant_analysis/mat_processor.py):
1. Each sentence EEG array is oriented as `(channels, samples)` at $f_s = 500\text{ Hz}$. Channels with non-finite samples or peak-to-peak amplitude artifacts ($> 150\ \mu\text{V}$) are rejected.
2. **Duration-Aware Welch Reliability Gating:**
   * **$\ge 4.0\text{ s}$ ($\ge 2000$ samples):** `full` reliability (`nperseg = 512`).
   * **$2.0\text{--}4.0\text{ s}$ ($1000\text{--}2000$ samples):** `low` reliability (`nperseg = 256`).
   * **$< 2.0\text{ s}$ ($< 1000$ samples):** `insufficient` signal — spectral features are set to `NaN` rather than zero-imputed.
3. **Band Power Integration** across valid channels $C$ for **Theta** ($4\text{--}8\text{ Hz}$), **Alpha** ($8\text{--}13\text{ Hz}$), and **Beta** ($13\text{--}30\text{ Hz}$):
   $$P_b = \frac{1}{C} \sum_{c=1}^{C} \int_{f \in b} \hat{S}_c(f)\,df$$

### 5.2 The 8 Primary Sentence Features + Diagnostic Powers
From the spectral estimates and valid word-level eye-tracking fields (skipping missing words rather than zero-imputing), each sentence row exports:

$$\mathbf{x}_i = [\text{EEI},\; \text{FMT},\; \text{ASM},\; \text{GD},\; \text{TRT},\; \text{FFD},\; \text{PupilSize},\; \text{FixationCount}]_i$$

| Feature | Category | Computation | What It Reflects / Cautious Scope |
| :--- | :--- | :--- | :--- |
| **`EEI`** | EEG | $\frac{P_{\beta,i}}{P_{\alpha,i} + P_{\theta,i} + \epsilon}$ ($\epsilon = 10^{-8}$) | EEG engagement ratio (Pope et al., 1995); spectral balance, *not* direct ground-truth attention. |
| **`FMT`** | EEG | Mean $P_\theta$ (whole-scalp proxy in `.mat→.csv`; localized E6 `FCz` & E11 `Fz` in `theta_fm`) | Executive working memory & mental effort proxy. |
| **`ASM`** | EEG | Within-participant alpha reference shift / frontal asymmetry ($\ln\text{Alpha}_{F_4} - \ln\text{Alpha}_{F_3}$) | Session-relative alpha deviation or motivational direction. |
| **`GD`** | Eye-Tracking | Mean word Gaze Duration (ms) across valid words | First-pass lexical access and early syntactic processing time. |
| **`TRT`** | Eye-Tracking | Mean word Total Reading Time (ms) including regressions | Cumulative dwell and re-reading allocation. |
| **`FFD`** | Eye-Tracking | Mean First Fixation Duration (ms) | Early orthographic and initial word recognition time. |
| **`PupilSize`** | Eye-Tracking | Mean recorded `meanPupilSize` | Autonomic arousal / effort proxy (confounded by screen luminance). |
| **`FixationCount`** | Eye-Tracking | Mean `nFixations` per word | Gaze recurrence and re-fixation strategy. |
| *Diagnostic Columns* | Reference | `ThetaPower`, `AlphaPower`, `BetaPower`, `ParticipantAlphaBaseline`, `Theta_Alpha_Ratio`, `Theta_Beta_Ratio` | Retained for spectral transparency, fatigue ratios, and clustering. |

---

## 📐 6. Stage 2: Intra-Reader Standardization, Composite Indices & Confound Control

### 6.1 Within-Reader Robust Z-Scores
Because absolute EEG power and pupil size vary widely across hardware, lighting, and individuals, each feature $x_{irj}$ for sentence $i$ of reader $r$ is standardized against **that reader's own session median and MAD** (Median Absolute Deviation):

$$z_{irj} = 0.6745 \cdot \frac{x_{irj} - \text{median}_r(x_j)}{\text{MAD}_r(x_j) + \epsilon}$$

* **Positive ($z > 0$):** Elevated above the participant's personal median.
* **Negative ($z < 0$):** Below the participant's personal median.

### 6.2 Heuristic Composite Indices & Learning Efficiency Score (LES)
In [`analyzer.py`](neuroread_rag/participant_analysis/analyzer.py) and [`sentence_comparator.py`](neuroread_rag/participant_analysis/sentence_comparator.py), standardized features are combined into explicit **heuristic summary proxies**:

* **Reading Engagement Index (`REI`):** Average of standardized `EEI`, `FMT`, and `PupilSize`.
* **Cognitive Workload Index (`CWI`):** Weighted ocular/effort proxy:
  $$\text{CWI} = 0.40\,Z_{\text{TRT}} + 0.30\,Z_{\text{FixationCount}} + 0.20\,Z_{\text{GD}} + 0.10\,Z_{\text{PupilSize}}$$
* **Stability Index (`SAI`) & Mind-Wandering Proxy (`MWLI_proxy`):** Capture 10-sentence rolling cadence stability vs. local ocular variability.
* **Learning Efficiency Score (`LES`):**
  $$\text{LES} = 0.40 \cdot \text{Flow Factor} + 0.35 \cdot \text{Cadence Stability} + 0.25 \cdot \text{Cognitive Ease}$$
  where $\text{Flow Factor} = \frac{N_{\text{flow}}}{N_{\text{flow}} + N_{\text{breakdown}}} \times 100$, $\text{Cadence Stability} = 100 - \left(\frac{\sigma_{\text{EEI}}}{\max(|\mu_{\text{EEI}}|, 0.05)} \times 30\right)$, and $\text{Cognitive Ease} = 100 - (\max(0, \overline{\text{CWI}}) \times 50)$.  
  *(Note: LES weights are developer-defined heuristics on a 0–100 scale, not validated percentages of concentration time.)*
* **Cross-Reader Exploratory Index (`PEI`):** Standardizes between-reader medians across the cohort:
  $$\text{PEI}_r = \frac{z_r(\text{EEI}) - z_r(\text{GD}_{\text{var}}) - z_r(\text{Reread})}{3}$$

### 6.3 Lexical & Syntactic Confound Residualization
In [`text_features.py`](neuroread_rag/participant_analysis/text_features.py) and [`residualize.py`](neuroread_rag/participant_analysis/residualize.py), NeuroRead computes sentence length (`n_words`), Zipf lexical frequency (`mean_zipf`, `min_zipf`), GPT-2 surprisal ($-\log_2 P(w|\text{context})$), dependency depth (`max_dep_depth`), **Flesch-Kincaid Grade Level (FKGL)**, and **Flesch Reading Ease (FRE)**.  
A **Leave-One-Subject-Out (LOSO) Ridge Regression** predicts expected reading behavior from text complexity alone and subtracts it:
$$\text{Residual}_i = \text{Observed}_i - \hat{y}_{\text{Ridge}}(\text{Text Features}_i)$$
* **Impact:** Reduces raw physiological correlation with lexical difficulty from **$r \approx 0.37$** down to **$|r| < 0.001$**, ensuring behavioral breakdowns (`TRT_rz >= 1.0` with elevated refixations) reflect genuine processing friction rather than long sentences.

---

## 🤖 7. Stage 3: Unsupervised Machine Learning Clustering & Benchmarks

NeuroRead implements two complementary unsupervised clustering suites in [`neuroread_rag/cluster_machine_learning/`](neuroread_rag/cluster_machine_learning/):

### 7.1 Secondary 10-Feature Clustering Benchmark (Training Cohort vs. Held-Out `ZPH`)
To avoid leakage, **11 participants (`3,243` sentences)** form the training set and **1 participant (`ZPH`, `250` sentences)** is held out completely. Features use the **8 primary metrics + `AlphaPower` + `BetaPower` (10 features)**, preprocessed strictly with training-set median imputation and `RobustScaler` (median/IQR):

$$\tilde{x}_{ij} = \frac{x_{ij} - \text{median}_{\text{train}}(x_j)}{\text{IQR}_{\text{train}}(x_j)}$$

Six algorithms ($K = 5$) are modularized in [`models/`](neuroread_rag/cluster_machine_learning/models/) with Graphviz `.dot` specifications:

1. **K-Means (`k-means++`):** Hard partitioning minimizing within-cluster squared Euclidean distance $J = \sum_{i=1}^{n} \min_{1 \le k \le K} \|\mathbf{x}_i - \mathbf{c}_k\|_2^2$.
2. **Fuzzy C-Means (FCM, Bezdek, $m = 1.3$):** Soft clustering assigning continuous membership degrees $u_{ik} \in [0, 1]$ ($\sum_k u_{ik} = 1$) to capture smooth cognitive transitions:
   $$J_m = \sum_{i=1}^{n}\sum_{k=1}^{K} u_{ik}^m \|\mathbf{x}_i - \mathbf{c}_k\|_2^2, \qquad u_{ik} = \frac{1}{\sum_{j=1}^{K}\left(\frac{\|\mathbf{x}_i - \mathbf{c}_k\|}{\|\mathbf{x}_i - \mathbf{c}_j\|}\right)^{\frac{2}{m - 1}}}$$
3. **Gaussian Mixture Model (GMM):** Probabilistic soft assignment via multivariate Gaussian densities and Bayes' posterior responsibility $P(k \mid \mathbf{x}_i)$.
4. **HDBSCAN**, **Agglomerative Clustering (Ward)**, and **BIRCH**.

#### Observed Benchmark Results (`ML_Report_Group5.pdf` & [`clustering_ml_report.md`](neuroread_rag/cluster_machine_learning/clustering_ml_report.md))

| Evaluation Split | Algorithm | Silhouette ($\uparrow$) | Calinski–Harabasz ($\uparrow$) | Davies–Bouldin ($\downarrow$) | Fit Time / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Train (3,243 sent.)** | **K-Means (`k-means++`)** | **0.2187** | **1290.03** | **1.4187** | `0.0807 s` |
| **Train (3,243 sent.)** | **Fuzzy C-Means** | 0.2069 | 1285.22 | 1.4490 | `0.0447 s` (fast convergence) |
| **Train (3,243 sent.)** | **HDBSCAN / GMM / Ward / BIRCH** | 0.2402 (HDBSCAN) / 0.1428 (GMM) | 563.74 / 893.95 | 1.0608 / 2.0858 | Full cohort comparison |
| **Held-Out `ZPH` (250)** | **Fuzzy C-Means (FCM)** | **0.5945** | **93.37** | **0.9321** | `5.20%` focus-like; `0.0002 ms`/sent |
| **Held-Out `ZPH` (250)** | **K-Means (`k-means++`)** | 0.2683 | 51.64 | 1.1439 | `7.60%` focus-like |
| **Held-Out `ZPH` (250)** | **GMM (Full Covariance)** | 0.2876 | 42.17 | 1.3198 | `1.20%` focus-like |

> **Scientific Caution:** Internal indices measure geometric cluster separation, *not* verified concentration accuracy. Choosing FCM over K-Means from a single held-out reader (`ZPH`) remains exploratory pending multi-subject held-out replication.

### 7.2 Pipeline v2.0 Stability-Floored PCA + GMM Sweep
In [`cluster_rework.py`](neuroread_rag/cluster_machine_learning/archive/cluster_rework.py) & [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), sweeping $K \in [2, 10]$ on PCA-reduced confound-residualized features (93.4% variance) with a 20-seed stability floor ($\text{ARI} \ge 0.60$) identifies **$K=3$ (Full Covariance)** as the most reproducible cluster structure ($\text{ARI} = 0.991$, $\text{BIC} = 64,912.9$), labeling ambiguous sentences ($P_{\max} < 0.50$, 14.8%) as `Indeterminate`; unconstrained BIC sweeps without the stability floor reach $K=8$ (`diag`, $\text{BIC} = 64,611.6$).

---

## 📈 8. Stage 4: Predictive Validation, Fatigue Changepoints & Exploratory Findings

Evaluated in [`neuroread_rag/validation/predictive_models.py`](neuroread_rag/validation/predictive_models.py) and [`reports/validation_report.md`](reports/validation_report.md) using **12-fold LOSO cross-validation** across **3,493 NR trials**:

### 8.1 Cross-Modal Behavioral Breakdown Prediction (`breakdown_behav`, 20% prevalence)
*(Target-defining features `TRT`, `GD`, and `FixationCount` are strictly excluded from predictors to prevent leakage.)*

| Modality Predictor Group | AUROC (95% CI) | PR-AUC (95% CI) | Balanced Acc (95% CI) |
| :--- | :---: | :---: | :---: |
| **Text Covariates Alone** | `0.4938` `[0.4677, 0.5146]` | `0.1982` | `0.5122` *(chance — proves confounds removed)* |
| **EEG Power Bands Alone** | `0.5612` `[0.5368, 0.5847]` | `0.2410` | `0.5533` |
| **Eye-Tracking Alone (FFD, Pupil)** | `0.6353` `[0.6134, 0.6566]` | `0.3214` | `0.5996` |
| **Combined EEG + Eye-Tracking** | **`0.6418`** `[0.6201, 0.6646]` | **`0.3233`** | **`0.6022`** |

### 8.2 Fatigue Changepoint Regression & Exploratory Comprehension Analysis
* **Two-Segment Piecewise Fatigue Changepoint:** Fits $y(t) = \beta_0 + \beta_1 t + \beta_2 \max(0, t - \tau)$ minimizing BIC over real elapsed sensor duration to estimate session fatigue onset $\tau$ and calibrate Pomodoro blocks (clamped to $15\text{--}40\text{ min}$).
* **Exploratory Cohort Correlation (`ML_Report_Group5.pdf`, Table IV, $n=12$):** LES vs. task comprehension yielded Spearman $\rho = -0.26$ ($p = 0.415$) and PEI yielded $\rho = -0.51$ ($p = 0.092$), confirming that neither metric is yet validated as a cross-participant concentration ranking score.
* **Control Questions (`comprehension_error`):** Instantaneous physiological features over 416 queried ZuCo Task 2 trials show low predictability ($\text{AUROC} \approx 0.556$), reflecting macro-level comprehension and prior knowledge effects.

---

## 🔍 9. Stage 5: Scientific RAG (S-RAG) Engine — Retrieval, Synthesis & Guardrails

The **S-RAG pipeline** ensures every metric interpretation is traceable to peer-reviewed literature rather than opaque LLM assertions:

```mermaid
flowchart LR
    Q["1. Metric & Friction Query<br/>e.g. 'EEI', 'FMT', Sentence #337"] --> EXP["2. Query Expansion<br/>Adds METRIC_DEFINITIONS keywords"]
    EXP --> BM25["3A. BM25 Okapi Search<br/>(k1=1.5, b=0.75) Exact Formulas"]
    EXP --> DENSE["3B. Dense TF-IDF Cosine<br/>Conceptual Similarity"]
    BM25 --> RRF["4. Reciprocal Rank Fusion<br/>Score = (1-α)/(60+r_bm25) + α/(60+r_dense)"]
    DENSE --> RRF
    RRF --> RERANK["5. ScientificReranker<br/>Relevance (50%) + Reading Context (20%)<br/>+ Metric Match (20%) + Authority (10%)"]
    RERANK --> CONTRA["6. ContradictionDetector<br/>Surfaces Context-Dependent Nuances"]
    CONTRA --> LLM["7. LLMMetricRAGGenerator<br/>4-Section JSON + Guardrails"]
```

### Detailed RAG Modules
1. **Multi-Source Paper Discovery (`neuroread_rag/discovery/`):**
   * `ResearchDiscoveryAggregator` queries **OpenAlex**, **Semantic Scholar**, **PubMed**, and **Crossref**, deduplicating papers by DOI/title across all 18 tracked metrics.
2. **Research-Aware Section Chunking (`neuroread_rag/ingestion/chunker.py`):**
   * `ScientificChunker` splits papers along academic boundaries (`abstract`, `methodology`, `findings`, `discussion`), detects metric mentions (`detect_metrics`), classifies evidence (`experimental` vs. `review`), and preserves author/year/DOI anchors.
3. **Hybrid SQLite Vector Store (`neuroread_rag/ingestion/vector_store.py`):**
   * `HybridVectorStore` persists papers and chunks in `neuroread_rag/output/scientific_literature.db` and constructs two parallel in-memory retrieval indices: **BM25 Okapi** ($k_1 = 1.5$, $b = 0.75$) and **Sublinear TF-IDF L2-Normalized Dense Vectors**.
4. **Hybrid Retrieval, Reranking & Contradiction Reconciliation (`neuroread_rag/retrieval/`):**
   * `HybridRetriever` performs domain keyword expansion and combines rankings via **Reciprocal Rank Fusion (RRF, $\alpha = 0.5, c_k = 60$)** (Cormack et al., 2009).
   * `ScientificReranker` prioritizes ZuCo/natural-reading contexts, metric-tagged chunks, and canonical citations.
   * `ContradictionDetector` explicitly reconciles divergent literature claims (e.g., *FMT elevation during active working memory control [Cavanagh & Frank, 2014] vs. diffuse theta-alpha synchronization during mental fatigue [Klimesch, 1999]*).
5. **Augmented Prompting, LLM Synthesis & Offline Fallback (`neuroread_rag/interpretation/llm_metric_rag.py`):**
   * `LLMMetricRAGGenerator` merges the student's empirical CSV measurements, baseline shifts, peak friction sentence diagnosis (quote, Flesch-Kincaid Grade, Reading Ease, robust Z-score), and retrieved literature chunks into **4 mandatory pedagogical sections**:
     1. *What This Metric Says* (neurobiological definition + verified DOI citations)
     2. *How You Are Performing* (session mean vs. personal baseline + peak friction sentence autopsy)
     3. *How to Improve* (2–3 concrete reading/pacing strategies)
     4. *What Improving Means to You* (learning and stamina significance)
   * Supports external APIs (**Groq**, **Google Gemini**, **OpenRouter**, local **Ollama** / custom OpenAI endpoints) as well as a built-in deterministic **`local_neural_rag_synthesizer`** for offline/sandboxed operation.
6. **Non-Diagnostic Scientific Guardrails (`neuroread_rag/interpretation/guardrails.py`):**
   * `ScientificGuardrailValidator` enforces regex pattern checks stripping diagnostic claims (e.g., forbidding *"diagnosed with"*, *"ADHD"*, *"pathological EEG"*, *"proves mind-wandering"*).

---

## 🖥️ 10. Dashboard, Recommendations & Multi-Format Reporting

* **Conditional Recommender (`neuroread_rag/recommendations/recommender.py`):** Emits exploratory study-pacing, vocabulary pre-scanning, rhythm stabilization, and visual comfort cards *only* when the participant's data triggers the corresponding condition, linked to citations (Pope 1995, Rayner 1998, Klimesch 1999, Smallwood & Schooler 2015).
* **10-Section Report Generator (`neuroread_rag/reporting/report_generator.py`):** Exports synchronized **Markdown**, standalone **HTML**, and **JSON** assessments into `neuroread_rag/output/`.
* **Interactive Dashboard (`neuroread_rag/server.py` & `frontend/`):** Serves the UI on `http://127.0.0.1:8080/` featuring:
  * Learning Efficiency Score (LES) hero summary, Flow Factor, Cognitive Ease, & Pomodoro Study Block.
  * Executive Core Metric Cards & Top Flow vs. Comprehension Breakdown sentence comparison tables.
  * Focus & Attention Assessment with interactive fatigue-compatible sentence inspector.
  * Metric-wise Scientific Assessment tabs (`ALL`, `Spectral EEG`, `Eye-Tracking`, `Composite Proxies`).
  * Live **Research Explorer** (`/api/search`) querying `scientific_literature.db`.

---

## 🧭 11. User Guide: How to Understand & Interpret the App

When you open the dashboard at **`http://127.0.0.1:8080/`**, the sidebar walks you through 7 panels designed so **students, teachers, and researchers** can read brainwave and eye-tracking results without needing a neuroscience degree:

### 11.1 Reading Your Top Summary (`Executive Overview`)
* **Student Switcher (`Switch:` dropdown):** Lets you switch instantly between any of the 12 ZuCo participants (`ZAB` through `ZPH`) across Task 1 (SR), Task 2 (NR), or Task 3 (TSR), or re-run the pipeline from the **ZuCo Learning Session Launcher**.
* **Learning Efficiency Score (`LES` Hero Banner):** A $0\text{--}100\%$ heuristic proxy summarizing three session qualities:
  * **$\ge 80\%$ — Optimal Learning Zone (Deep Flow):** Smooth forward cadence, steady EEG alertness, and comfortable working memory load.
  * **$65\%\text{--}79\%$ — Effective Comprehension:** Good comprehension with moderate effort or occasional regressions.
  * **$50\%\text{--}64\%$ — Cognitive Friction:** Frequent re-reading stops on dense sentences.
  * **$< 50\%$ — High Cognitive Overload:** High processing strain and fatigue accumulation.
  * *Why isn't a good reader at $100\%$?* Even strong readers hit isolated **friction sentences** (unfamiliar names, dense clauses, technical words), creating the remaining $10\%\text{--}20\%$ gap.
* **Three Supporting Sub-Cards:**
  * **Flow Factor:** Percentage of active reading done in smooth forward flow rather than breakdown stalls.
  * **Cognitive Ease:** Working memory headroom left spare during reading (inverse of mean `CWI`).
  * **Study Block (Pomodoro):** Empirically calibrated sprint duration ($15\text{--}40\text{ min}$) derived from when fatigue-compatible patterns emerge in the session.
* **Metric Card Status Badges:** Every metric compares your **session mean** to your **own personal session median** (not strangers):
  * 🟢 **Within Typical Range:** Normal homeostatic reading cadence.
  * 🟡 **Elevated Above Baseline:** Heightened cortical activation (`EEI`), arousal (`PupilSize`), or extra dwell time (`GD`, `TRT`).
  * 🔴 **Below Baseline:** Reduced theta load (`FMT` below baseline = smooth/low conflict) or lowered vigilance (`EEI` drop).

### 11.2 Understanding the Paradox (`Flow vs. Difficulty Sentences`)
* **Top Flow State Sentences (Green):** Sentences read smoothly in a single pass with high `EEI` and low fixations per word ($\approx 1.0\text{--}1.4\text{ fix/word}$). Even 20+ word sentences appear here when grammar follows an accessible, familiar structure.
* **Top Comprehension Breakdown Sentences (Red):** Sentences where fixations spiked ($\ge 1.75\text{--}3.0\text{ fix/word}$) and reading stalled. Notice that **short 5–8 word sentences often cause breakdowns** when packed with unfamiliar historical names, dates, or rare vocabulary (*Focal Stagnation* or *Lexical Overload*).
* **Key Cognitive Insight Banner:** Reports your post-breakdown `EEI` rebound (how quickly your focus recovered on the very next sentence).

### 11.3 Inspecting Mental Fatigue (`Focus & Attention Report`)
* **Left Panel (`Heuristic Pattern Distribution`):** Categorizes all sentences across 6 descriptive patterns (`Engagement-supported`, `Fatigue-compatible`, `High cognitive-workload`, `Attention-instability`, `Mixed / overlapping`, `Mixed / indeterminate`).
* **Right Panel (`Fatigue-Compatible EEG Pattern Sentences`):** Interactive sentence dropdown highlighting trials with elevated theta-alpha synchronization or excessive refixations, showing the exact **sentence quote**, **fixations/word**, **Root Cause**, and **Actionable Cognitive Fix**.

### 11.4 Reading the Metric Cards & Linguistic Complexity (`Metric Scientific Assessment`)
Click **"🔍 View Personalized Specification & Sentence Diagnosis"** inside any of the 18 metrics (filtered by `Spectral EEG`, `Eye-Tracking`, or `Composite Proxies`) to view:
1. **What Does It Do / What Is It Actually:** Peer-reviewed definition citing the retrieved papers.
2. **What It Says About You:** Your session average vs. baseline and simple-vs-dense sentence shift.
3. **Peak Friction Sentence & Readability Metrics:**
   * **Robust Z-Score ($Z$):** Standard deviations away from your personal median ($|Z| \ge 3.0\sigma$ flags an extreme friction spike).
   * **Flesch-Kincaid Grade Level (`FKGL`):** Estimated years of formal education required to understand the sentence on a first read (Grade `1–5` elementary, `6–8` middle school, `9–12` high school, `13–16` college, `17–20` post-graduate/legal ceiling).
   * **Flesch Reading Ease (`FRE`, $0\text{--}100$):** Higher = easier ($60\text{--}70$ standard; $< 30$ very difficult academic/dense text).
4. **How To Resolve It:** Literature-grounded reading tactics tailored to that metric.

### 11.5 Verifying Citations Live (`Research Explorer` & `Recommendations`)
* **Research Explorer:** Type any topic (e.g., `"frontal midline theta workload"`, `"pupil dilation cognitive effort"`) and select a metric filter to query the local `scientific_literature.db` in real time and open the original paper DOIs.
* **Personalized Recommendations:** Displays conditional pacing, vocabulary pre-scanning, pointer-guided cadence, and visual ergonomics cards triggered strictly by your session measurements.
* **Exporting:** Use **Download Markdown**, **Download JSON**, or **Print / Save PDF** in the top bar anytime.

---

## 🔧 12. Using Your Own Data, LLM Setup & REST API

### 12.1 Bringing Your Own Custom Sentence CSV
To analyze any external or custom participant file (e.g., 250 sentences), format a `.csv` with one sentence per row:

```csv
sentence_index,sentence_text,EEI,FMT,ASM,GD,TRT,FFD,PupilSize,FixationCount,ThetaPower,AlphaPower,BetaPower
1,"The university library opened its new research wing in 1985.",0.85,1.20,0.02,120.4,160.2,190.1,320.5,0.95,1.20,2.10,2.80
2,"Keynes was born in London, the eldest son of Geoffrey Keynes...",0.41,4.15,-0.12,310.8,540.5,275.0,590.2,2.40,4.15,2.95,2.41
```

Run directly with:
```bash
python -m neuroread_rag.main --csv path/to/your_patient.csv --server --port 8080
```
Or extract directly from a raw ZuCo `.mat` recording:
```bash
python -m neuroread_rag.main --mat path/to/resultsZPH_NR.mat --generate-report
```

### 12.2 Configuring LLM Backends (Cloud Free Tiers, Local Ollama, or Offline)
By default, NeuroRead works **100% offline with zero API keys** via its built-in deterministic `local_neural_rag_synthesizer` ([`llm_metric_rag.py`](neuroread_rag/interpretation/llm_metric_rag.py)). To enable generative cloud or local LLMs for dynamic narrative synthesis, set an environment variable before launching the server:

| Provider | Environment Variable | Default Model | Notes |
| :--- | :--- | :--- | :--- |
| **Groq** *(Fast / Free Tier)* | `GROQ_API_KEY` | `openai/gpt-oss-120b` (fallback `llama-3.3-70b-versatile`) | Key starts with `gsk_...` |
| **Google Gemini** | `GEMINI_API_KEY` | `gemini-1.5-flash` (`gemini-2.5-flash` in `llm/config.py`) | Key starts with `AIzaSy...` |
| **OpenRouter** | `OPENROUTER_API_KEY` | `meta-llama/llama-3.1-8b-instruct:free` | Key starts with `sk-or-...` |
| **Ollama / LM Studio** *(Local)* | `LLM_API_BASE=http://localhost:11434/v1` | `llama3` (override via `LLM_MODEL`) | Private offline LLM inference |
| **OpenAI / Anthropic** | `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | `gpt-4o-mini` / `claude-3-5-sonnet-20241022` | Standard REST endpoints |

*(PowerShell example: `$env:GROQ_API_KEY="gsk_..."; python -m neuroread_rag.main --server --port 8080`)*

### 12.3 Dashboard & Backend REST API Endpoints
When `server.py` is running on port `8080`, the following routes are active:

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Interactive NeuroRead Web Dashboard UI |
| `GET /api/participant` | Processed participant metrics, cluster summaries, and sentence observations JSON |
| `GET /api/report` | Full 10-section compiled assessment report JSON (`?switch=<id>` switches participant) |
| `GET /api/metrics` | Definitions, units, and search keywords for all 18 metrics |
| `GET /api/search?q=...&metric=...` | Queries the Hybrid RAG engine (`BM25 + Dense Cosine + RRF`) and returns top paper chunks with DOIs |
| `GET /api/llm/prompt` | Inspects the dynamically constructed RAG prompt (student metrics + retrieved papers) |
| `GET /api/llm/report` | Generates or fetches cached narrative LLM advisor output (`?force=true` regenerates) |
| `GET /api/download/report.md` / `.json` | Downloads the active participant's Markdown or JSON report |
| `POST /api/pipeline/run` | Triggers live analysis for a selected ZuCo task, `.mat` file, or `.csv` path |

---

## 📂 13. Repository Structure

```text
EEG-To-Text/
├── README.md                                 # Comprehensive documentation (this file)
├── docs/
│   ├── DATA_NOTES.md                         # ZuCo 1.0 electrode montage, missing blocks & control questions
│   └── MODEL_CARD.md                         # Standardized Model Card (Mitchell et al., 2019)
├── figures/                                  # Residualization & diagnostic plots
├── reports/
│   ├── validation_report.md                  # 12-subject LOSO cross-modal validation & VIF pruning
│   ├── metric_importance.csv                 # Standardized coefficients, odds ratios, and VIFs
│   ├── cluster_selection.csv                 # BIC/AIC clustering sweep metrics
│   └── neuroread_comprehensive_project_reference.md / .pdf
└── neuroread_rag/
    ├── config.py / config.yaml               # Metric definitions, disclaimers, & pipeline settings
    ├── schemas.py                            # Typed Pydantic stage schemas
    ├── main.py                               # CLI entrypoint (--server, --generate-report, --interactive)
    ├── run_all.py                            # End-to-end deterministic pipeline coordinator (Seed 42)
    ├── server.py                             # Dashboard HTTP & REST API server
    ├── participant_analysis/
    │   ├── feature_extractor.py              # Welch PSD, E6/E11 FMT mapping, reliability gating
    │   ├── mat_processor.py                  # ZuCo .mat → rectangular CSV feature extraction
    │   ├── text_features.py                  # GPT-2 surprisal, Zipf frequency, FKGL, FRE, syntax depth
    │   ├── residualize.py                    # LOSO Ridge confound residualizer & robust Z-scores
    │   ├── comprehension_labels.py           # Control question outcome mapping
    │   ├── sentence_comparator.py            # Flow vs. breakdown classifier, LES, & fatigue curve
    │   └── analyzer.py                       # Session baselines, summaries, & composite indices
    ├── cluster_machine_learning/
    │   ├── train.py / test.py                # 6-model benchmark trainer & held-out ZPH evaluator
    │   ├── models/                           # Modular GMM, FCM, K-Means, HDBSCAN, Ward, BIRCH (.py/.dot)
    │   ├── cluster_mapping/                  # Kuhn-Munkres bipartite cluster mapper & FCM estimator
    │   └── archive/cluster_rework.py         # PCA + GMM stability sweep
    ├── discovery/                            # OpenAlex, Semantic Scholar, PubMed, Crossref clients
    ├── ingestion/                            # ScientificChunker, EvidenceExtractor & HybridVectorStore
    ├── retrieval/                            # HybridRetriever (RRF), ScientificReranker & ContradictionDetector
    ├── interpretation/                       # LLMMetricRAGGenerator, ResearchGroundingEngine & guardrails
    ├── recommendations/recommender.py        # Conditional research-backed pacing recommendations
    ├── reporting/report_generator.py         # 10-section HTML, Markdown & JSON generator
    ├── frontend/                             # Interactive HTML/CSS/JS dashboard UI
    ├── validation/                           # LOSO predictive evaluation, bootstrap CIs & fatigue changepoints
    └── tests/                                # Unit, parity, retrieval, guardrail & server integration tests
```

---

## 🚀 14. Installation, How to Run & Troubleshooting

### Prerequisites
* **Python 3.10+** (tested on Python 3.13)
* Run all commands from the **repository root** (`EEG-To-Text/`).
* Install dependencies:
  ```bash
  pip install -r neuroread_rag/requirements.txt
  ```

### Quickstart Commands

1. **Launch the Interactive Web Dashboard Server**
   ```bash
   python -m neuroread_rag.main --server --port 8080
   ```
   Open **[http://127.0.0.1:8080/](http://127.0.0.1:8080/)** in your browser (API endpoint: `http://127.0.0.1:8080/api/report`).

2. **Generate Complete Assessment Reports (HTML, Markdown & JSON)**
   ```bash
   # Default active participant:
   python -m neuroread_rag.main --generate-report

   # Specific ZuCo participant or custom 250-sentence CSV:
   python -m neuroread_rag.main --patient resultsZPH_NR --generate-report
   python -m neuroread_rag.main --csv path/to/participant.csv --server --port 8080
   ```

3. **Interactive Terminal Task & Patient Selector**
   ```bash
   python -m neuroread_rag.main --interactive
   ```

4. **Run the Full 5-Stage Reproducible Pipeline (Seed 42)**
   ```bash
   python neuroread_rag/run_all.py
   ```
   Executes seeding → LOSO Ridge residualization → behavioral labeling → cross-modal predictive validation → GMM/BIC clustering.

5. **Run the 6-Algorithm Clustering Benchmark (`train.py` & `test.py`)**
   ```bash
   python neuroread_rag/cluster_machine_learning/train.py
   python neuroread_rag/cluster_machine_learning/test.py --test_pid ZPH
   ```

6. **Run the Automated Test Suite**
   ```bash
   python -m unittest discover neuroread_rag/tests
   ```

### Troubleshooting Tips
* **`ModuleNotFoundError: No module named 'neuroread_rag'`:** Always execute commands from the repository root (`EEG-To-Text/`) using `python -m neuroread_rag.main ...` (or `python neuroread_rag/run_all.py`, which injects the project root into `sys.path`).
* **Port `8080` already in use:** Pass any open port via `--port 8085`.
* **No `.mat` files or external control-question answers on disk:** Precomputed Task 1/2/3 CSVs in `neuroread_rag/data/precomputed_csvs/` work out of the box, and [`predictive_models.py`](neuroread_rag/validation/predictive_models.py) gracefully skips external comprehension validation if answer `.mat` files are absent.
* **Windows Git text symlinks (`KeyError: 'EEI'`):** [`config.py`](neuroread_rag/config.py) and [`analyzer.py`](neuroread_rag/participant_analysis/analyzer.py) automatically resolve text-pointer CSV files to their target precomputed CSV on Windows.

---

## ⚠️ 15. Limitations, Guardrails & Future Work

* **No Direct Concentration Ground Truth:** ZuCo 1.0 records typical adult native speakers and contains *no* independently measured sentence-by-sentence concentration labels. Proposed scores (`LES`, `CWI`, `REI`, `PEI`, `SAI`) and cluster assignments are **interpretive engineering proxies**, not validated attention accuracy percentages.
* **Computational Baselines vs. Clinical Norms:** Spectral power and uncalibrated pupil size depend heavily on montage, impedance, task design, and ambient illumination; session medians cannot be transferred across populations as universal cutoffs.
* **Small Exploratory Cohort:** $n = 12$ adult readers (with missing NR blocks 50–99 for `ZPH`/`ZJS`).
* **Strictly Non-Diagnostic:** The framework does **not** diagnose ADHD, dyslexia, speech/language disorders, or clinical impairment.
* **Proposed Prospective Validation Study (Future Work):** Recruiting an IRB-approved cohort under standardized calibrated EEG/eye-tracking during structured lectures or reading tasks paired with immediate post-task comprehension exams and held-out cross-subject predictive validation before any real-world educational deployment.

---

## 📚 16. References

1. **Hollenstein, N. et al. (2018).** *ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading.* Scientific Data, 5, 180291. DOI: `10.1038/sdata.2018.291`
2. **Pope, A. T., Bogart, E. H., & Bartolome, D. S. (1995).** *Biocybernetic system evaluates indices of operator engagement in automated task.* Biological Psychology, 40, 187–195.
3. **Klimesch, W. (1999).** *EEG alpha and theta oscillations reflect cognitive and memory performance: A review and analysis.* Brain Research Reviews, 29, 169–195.
4. **Cavanagh, J. F., & Frank, M. J. (2014).** *Frontal theta as a mechanism for cognitive control.* Trends in Cognitive Sciences, 18, 414–421.
5. **Rayner, K. (1998).** *Eye movements in reading and information processing: 20 years of research.* Psychological Bulletin, 124, 372–422.
6. **Bezdek, J. C. (1981).** *Pattern Recognition with Fuzzy Objective Function Algorithms.* Plenum Press.
7. **Pedroni, A., Bahreini, A., & Langer, N. (2019).** *Automagic: Standardized preprocessing of big EEG data.* NeuroImage, 200, 460–473.
8. **Welch, P. D. (1967).** *The use of fast Fourier transform for the estimation of power spectra.* IEEE Trans. Audio Electroacoust., 15, 70–73.
9. **Robertson, S., & Zaragoza, H. (2009).** *The probabilistic relevance framework: BM25 and beyond.* Found. Trends Inf. Retr., 3, 333–389.
10. **Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009).** *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* Proc. SIGIR, 758–759.
11. **van der Wel, P., & van Steenbergen, H. (2018).** *Pupil dilation as an index of effort in cognitive control tasks: A review.* Psychon. Bull. Rev., 25, 2005–2015.
12. **Antonenko, P., Paas, F., Grabner, R., & van Gog, T. (2010).** *Using electroencephalography to measure cognitive load.* Educ. Psychol. Rev., 22, 425–438.
