# hackios
For a hackathon project



## 🧠 Medical Insurance Fraud Risk Scoring

A **behavior-based ML system** that assigns a **0–100 risk score** to medical insurance claims to help insurers **prioritize audits** without blocking genuine claims.

* Handles **extreme class imbalance (~97% normal, ~3% high-risk)**
* Focuses on **recall over cosmetic accuracy**
* Uses **time-aware behavioral signals**
* Produces **interpretable, audit-safe outputs**

---

## 🔍 How It Works (High-Level)

```
Raw Claims Data
      │
      ▼
Data Cleaning
      │
      ▼
Behavioral Features (Phase 6)
- Patient frequency
- Cost deviation
- Population extremeness
- Provider historical risk
      │
      ▼
Time-Window Features (Phase 8)
- 30/90-day claim velocity
- Cost acceleration
- Provider risk surge
      │
      ▼
Logistic Regression (Balanced)
      │
      ▼
Risk Score (0–100)
      │
      ├─ 80–100 → Immediate Audit
      ├─ 50–80  → Review Queue
      └─ <50    → Pass Through
```

---

## 🎯 Key Principle

> Fraud is rarely fake data.
> Fraud is repeated, subtle behavior over time.

---

![Fraud Detection Pipeline showing data flow from raw claims through cleaning, behavioral feature extraction, time-window analysis, and logistic regression model to final risk scoring output with three audit tiers: 80-100 for immediate audit, 50-80 for review queue, and below 50 for pass through](assest/ml_model_working.png) 
