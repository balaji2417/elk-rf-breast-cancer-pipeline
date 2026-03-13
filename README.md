# ELK Stack Log Management — Random Forest Breast Cancer Classifier

## Overview

This project demonstrates centralized log management using the **ELK Stack (Elasticsearch, Logstash, Kibana)** integrated with a **Random Forest classification pipeline** trained on the **Breast Cancer Wisconsin dataset**. Logs generated during model training are ingested, parsed, and visualized through the ELK pipeline.

This is an adaptation of the original lab, which used a **Logistic Regression** model on the **Iris dataset**.

---

## Changes from Original Lab

| Aspect | Original (Logistic Regression) | Modified (Random Forest) |
|---|---|---|
| **Model** | Logistic Regression | Random Forest Classifier (100 trees) |
| **Dataset** | Iris (multiclass, 150 samples) | Breast Cancer Wisconsin (binary, 569 samples) |
| **Test Split** | 80/20 | 75/25 |
| **F1 Score** | Weighted (multiclass) | Binary (default) |
| **Confusion Matrix** | Multiclass (per-class TP/TN/FP/FN via numpy) | Binary (direct `.ravel()`) |
| **Model Parameters Logged** | Coefficients + Intercept | Feature Importances + Number of Estimators |
| **Log File** | `training.log` | `cancer_rf_training.log` |
| **Elasticsearch Index** | `logstash-training` | `logstash-cancer-rf-training` |
| **Logstash Config** | Basic grok parsing | Extended grok filters for individual metrics (accuracy, F1, FPR, FNR, confusion matrix values) |
| **Logstash Input Codec** | `codec => "json"` | Removed (plain text logs parsed by grok) |
| **Precision** | 2 decimal places | 4 decimal places |

---

## Project Structure

```
├── main.py                  # Random Forest training script with logging
├── logstash.conf            # Logstash configuration for log ingestion
├── cancer_rf_training.log   # Generated log file (after running main.py)
└── README.md                # This file
```

---

## Prerequisites

- **Python 3.x** with `scikit-learn` installed
- **Java** (required by ELK stack)
- **Elasticsearch 8.17.x** (recommended; 9.x has known issues on Apple Silicon)
- **Logstash 8.17.x or 9.x**
- **Kibana 8.17.x**

---

## Setup & Run

### 1. Run the ML Pipeline

```bash
pip install scikit-learn
python main.py
```

This generates `cancer_rf_training.log` with entries for training progress, accuracy, F1 score, confusion matrix, FP/FN rates, feature importances, and estimator count.

### 2. Start Elasticsearch

Add the following to `elasticsearch.yml`:

```yaml
xpack.ml.enabled: false
xpack.security.enabled: false
xpack.security.enrollment.enabled: false
```

```bash
cd /path/to/elasticsearch
./bin/elasticsearch
```

Verify at: http://localhost:9200

### 3. Start Kibana

```bash
cd /path/to/kibana
./bin/kibana
```

Access at: http://localhost:5601

### 4. Run Logstash

Update the `path` in `logstash.conf` to point to your `cancer_rf_training.log` file, then:

```bash
cd /path/to/logstash
bin/logstash -f /path/to/logstash.conf
```

### 5. Visualize in Kibana

1. Go to **Stack Management → Data Views**
2. Create a data view with pattern: `logstash-cancer-rf-training*`
3. Go to **Discover** to view parsed log entries
4. Available fields: `accuracy`, `f1_score`, `fpr`, `fnr`, `true_positive`, `true_negative`, `false_positive`, `false_negative`, `n_estimators`, `log_message`, `log_level`, `log_timestamp`

---

## Logged Metrics

| Metric | Example Value |
|---|---|
| Accuracy | 0.9650 |
| F1 Score | 0.9721 |
| True Negative | 51 |
| False Positive | 3 |
| False Negative | 2 |
| True Positive | 87 |
| False Positive Rate | 0.0556 |
| False Negative Rate | 0.0225 |
| Number of Estimators | 100 |

---

## Key Implementation Differences

### Binary vs Multiclass Confusion Matrix

The original lab used numpy operations to compute per-class TP/TN/FP/FN for the multiclass Iris dataset. This project uses `confusion_matrix().ravel()` directly since the Breast Cancer dataset is a binary classification problem, yielding a single set of TN, FP, FN, TP values.

### Logstash Grok Filters

The original lab used a single grok filter. This project adds dedicated grok patterns to extract individual numeric metrics (accuracy, F1, FPR, FNR, confusion matrix values, estimator count) into separate Elasticsearch fields for easier visualization and querying.

### Log Format

The original used `codec => "json"` in the Logstash input, but since Python's `logging.basicConfig` produces plain text (not JSON), this was removed. The grok filter handles parsing of the `timestamp - LEVEL - message` format directly.

---

## Author

Balaji Sundar — Northeastern University, MS Computer Science