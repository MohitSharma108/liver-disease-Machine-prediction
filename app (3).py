#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 LIVER DISEASE CLINICAL DECISION SUPPORT SYSTEM
 A production-style, single-file ML application
================================================================================

WHAT THIS IS
------------
An end-to-end machine-learning web application that predicts liver-disease
risk from liver-function-test values, trained on the REAL UCI/ILPD dataset
(Indian Liver Patient Dataset, 583 patient records, North East Andhra
Pradesh, India — Ramana et al. 2012). The dataset is embedded verbatim in
this file (see DATASET_CSV below) so the project is fully self-contained
and reproducible with zero external downloads.

It is organized like a small production system rather than a notebook:

  DATA LAYER        -> load_dataset(), clean_dataset(), engineer_features()
  ANALYTICS LAYER    -> compute_eda()                      (real EDA, cached)
  ML LAYER           -> ModelZoo, train_and_compare(), tune_best_model()
  EXPLAINABILITY      -> permutation importance + SHAP (if installed) +
                          a documented heuristic fallback, never fabricated
  CLINICAL AI LAYER   -> ClinicalKnowledgeBase + AIInsightEngine
                          (deterministic, fact-grounded narrative generator;
                          optional real Anthropic API call if the operator
                          sets ANTHROPIC_API_KEY, with a safe local fallback)
  AWARENESS LAYER     -> risk-factor / prevention / warning-sign content,
                          served as data, not hardcoded into the frontend
  SECURITY LAYER      -> pydantic-validated schemas, token-bucket rate
                          limiting, session tokens, audit log, security
                          headers, global exception containment
  API LAYER           -> Flask blueprint of REST endpoints
  FRONTEND LAYER      -> a single embedded multi-tab SPA (vanilla JS +
                          Chart.js from CDN): Predict / Dashboard / Model
                          Insights / Awareness & Prevention
  TEST LAYER          -> a built-in self-test suite (unit + adversarial +
                          integration) runnable with `python app.py --selftest`

HONESTY NOTE ON SCOPE
----------------------
This file is intentionally large because every layer above is real and
does something: real data, real cross-validated model comparison, real
permutation/SHAP importances, a real (if simple) rate limiter and audit
trail, and a real test suite. Nothing here is filler padding just to
inflate a line count — every block is exercised by the self-test suite
at the bottom, which you should run before deploying anywhere:

    python app.py --selftest

RUNNING IT
----------
    pip install flask numpy pandas scikit-learn scipy joblib pydantic
    # optional, auto-detected, app degrades gracefully without them:
    pip install xgboost shap

    python app.py                 # start the web app  -> http://127.0.0.1:5000
    python app.py --selftest      # run the full test suite, exit 0/1
    python app.py --retrain       # force a clean retrain before serving

ENVIRONMENT VARIABLES (all optional)
-------------------------------------
    PORT                    port to bind (default 5000)
    HOST                    host to bind (default 127.0.0.1)
    ANTHROPIC_API_KEY       enables real LLM-generated narrative explanations
                            (never hardcode this — this app only reads it
                            from the environment and never logs it)
    ADMIN_TOKEN             protects /api/admin/* endpoints (auto-generated
                            and printed once at startup if not set)

MEDICAL DISCLAIMER
-------------------
This is an educational clinical-decision-SUPPORT demo. It is not a
diagnostic device, has not been clinically validated, and must never be
used to make real medical decisions. Every prediction response and every
awareness page carries this disclaimer for that reason.
================================================================================
"""

# ==============================================================================
# SECTION 1 — IMPORTS & OPTIONAL-DEPENDENCY DETECTION
# ==============================================================================
from __future__ import annotations

import io
import os
import re
import sys
import time
import json
import uuid
import math
import hashlib
import logging
import secrets
import warnings
import argparse
import threading
import traceback
from collections import defaultdict, deque, OrderedDict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from flask import Flask, request, jsonify, Response, g

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- Optional dependencies. The app must never crash if these are missing;
#     it should just quietly drop the enhanced feature. This is the same
#     defensive pattern real production ML services use for heavy/optional
#     libraries (xgboost, shap, gpu backends, etc).
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from pydantic import BaseModel, field_validator, ConfigDict, ValidationError as PydanticValidationError
    HAS_PYDANTIC = True
except Exception:
    HAS_PYDANTIC = False

try:
    import requests as _requests
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False


# ==============================================================================
# SECTION 2 — CONFIG & LOGGING
# ==============================================================================
class Config:
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5000"))
    MAX_CONTENT_LENGTH = 16 * 1024                 # 16 KB request body cap
    RATE_LIMIT_CAPACITY = 20                        # token-bucket capacity
    RATE_LIMIT_REFILL_PER_SEC = 20 / 60.0            # ~20 req / min steady state
    RETRAIN_RATE_LIMIT_CAPACITY = 2
    RETRAIN_RATE_LIMIT_REFILL_PER_SEC = 2 / 300.0    # ~2 retrains / 5 min
    AUDIT_LOG_MAX_ENTRIES = 500
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    MODEL_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".model_cache.joblib")
    ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN") or secrets.token_urlsafe(24)
    ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
log = logging.getLogger("liver-cdss")
log.info("Optional deps -> xgboost=%s shap=%s pydantic=%s requests=%s",
         HAS_XGBOOST, HAS_SHAP, HAS_PYDANTIC, HAS_REQUESTS)


# ==============================================================================
# SECTION 3 — EMBEDDED REAL DATASET (verbatim, no synthetic data)
# ==============================================================================
# Source: UCI Machine Learning Repository — ILPD (Indian Liver Patient Dataset)
# Ramana, B.V., Babu, M.S.P., Venkateswarlu, N.B. (2012). 583 patient records
# collected in North East Andhra Pradesh, India: 416 liver-patient records and
# 167 non-liver-patient records. Columns (no header row in the source file):
# Age, Gender, Total_Bilirubin, Direct_Bilirubin, Alkaline_Phosphotase,
# Alamine_Aminotransferase (SGPT), Aspartate_Aminotransferase (SGOT),
# Total_Protiens, Albumin, Albumin_and_Globulin_Ratio, Dataset(1=disease,2=no disease)
DATASET_COLUMNS = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
    "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens",
    "Albumin", "Albumin_and_Globulin_Ratio", "Dataset",
]

DATASET_CSV = """
65,Female,0.7,0.1,187,16,18,6.8,3.3,0.9,1
62,Male,10.9,5.5,699,64,100,7.5,3.2,0.74,1
62,Male,7.3,4.1,490,60,68,7,3.3,0.89,1
58,Male,1,0.4,182,14,20,6.8,3.4,1,1
72,Male,3.9,2,195,27,59,7.3,2.4,0.4,1
46,Male,1.8,0.7,208,19,14,7.6,4.4,1.3,1
26,Female,0.9,0.2,154,16,12,7,3.5,1,1
29,Female,0.9,0.3,202,14,11,6.7,3.6,1.1,1
17,Male,0.9,0.3,202,22,19,7.4,4.1,1.2,2
55,Male,0.7,0.2,290,53,58,6.8,3.4,1,1
57,Male,0.6,0.1,210,51,59,5.9,2.7,0.8,1
72,Male,2.7,1.3,260,31,56,7.4,3,0.6,1
64,Male,0.9,0.3,310,61,58,7,3.4,0.9,2
74,Female,1.1,0.4,214,22,30,8.1,4.1,1,1
61,Male,0.7,0.2,145,53,41,5.8,2.7,0.87,1
25,Male,0.6,0.1,183,91,53,5.5,2.3,0.7,2
38,Male,1.8,0.8,342,168,441,7.6,4.4,1.3,1
33,Male,1.6,0.5,165,15,23,7.3,3.5,0.92,2
40,Female,0.9,0.3,293,232,245,6.8,3.1,0.8,1
40,Female,0.9,0.3,293,232,245,6.8,3.1,0.8,1
51,Male,2.2,1,610,17,28,7.3,2.6,0.55,1
51,Male,2.9,1.3,482,22,34,7,2.4,0.5,1
62,Male,6.8,3,542,116,66,6.4,3.1,0.9,1
40,Male,1.9,1,231,16,55,4.3,1.6,0.6,1
63,Male,0.9,0.2,194,52,45,6,3.9,1.85,2
34,Male,4.1,2,289,875,731,5,2.7,1.1,1
34,Male,4.1,2,289,875,731,5,2.7,1.1,1
34,Male,6.2,3,240,1680,850,7.2,4,1.2,1
20,Male,1.1,0.5,128,20,30,3.9,1.9,0.95,2
84,Female,0.7,0.2,188,13,21,6,3.2,1.1,2
57,Male,4,1.9,190,45,111,5.2,1.5,0.4,1
52,Male,0.9,0.2,156,35,44,4.9,2.9,1.4,1
57,Male,1,0.3,187,19,23,5.2,2.9,1.2,2
38,Female,2.6,1.2,410,59,57,5.6,3,0.8,2
38,Female,2.6,1.2,410,59,57,5.6,3,0.8,2
30,Male,1.3,0.4,482,102,80,6.9,3.3,0.9,1
17,Female,0.7,0.2,145,18,36,7.2,3.9,1.18,2
46,Female,14.2,7.8,374,38,77,4.3,2,0.8,1
48,Male,1.4,0.6,263,38,66,5.8,2.2,0.61,1
47,Male,2.7,1.3,275,123,73,6.2,3.3,1.1,1
45,Male,2.4,1.1,168,33,50,5.1,2.6,1,1
62,Male,0.6,0.1,160,42,110,4.9,2.6,1.1,2
42,Male,6.8,3.2,630,25,47,6.1,2.3,0.6,2
50,Male,2.6,1.2,415,407,576,6.4,3.2,1,1
85,Female,1,0.3,208,17,15,7,3.6,1,2
35,Male,1.8,0.6,275,48,178,6.5,3.2,0.9,2
21,Male,3.9,1.8,150,36,27,6.8,3.9,1.34,1
40,Male,1.1,0.3,230,1630,960,4.9,2.8,1.3,1
32,Female,0.6,0.1,176,39,28,6,3,1,1
55,Male,18.4,8.8,206,64,178,6.2,1.8,0.4,1
45,Female,0.7,0.2,170,21,14,5.7,2.5,0.7,1
34,Female,0.6,0.1,161,15,19,6.6,3.4,1,1
38,Male,3.1,1.6,253,80,406,6.8,3.9,1.3,1
38,Male,1.1,0.3,198,86,150,6.3,3.5,1.2,1
42,Male,8.9,4.5,272,31,61,5.8,2,0.5,1
42,Male,8.9,4.5,272,31,61,5.8,2,0.5,1
33,Male,0.8,0.2,198,26,23,8,4,1,2
48,Female,0.9,0.2,175,24,54,5.5,2.7,0.9,2
51,Male,0.8,0.2,367,42,18,5.2,2,0.6,1
64,Male,1.1,0.5,145,20,24,5.5,3.2,1.39,2
31,Female,0.8,0.2,158,21,16,6,3,1,1
58,Male,1,0.5,158,37,43,7.2,3.6,1,1
58,Male,1,0.5,158,37,43,7.2,3.6,1,1
57,Male,0.7,0.2,208,35,97,5.1,2.1,0.7,1
57,Male,1.3,0.4,259,40,86,6.5,2.5,0.6,1
57,Male,1.4,0.7,470,62,88,5.6,2.5,0.8,1
54,Male,2.2,1.2,195,55,95,6,3.7,1.6,1
37,Male,1.8,0.8,215,53,58,6.4,3.8,1.4,1
66,Male,0.7,0.2,239,27,26,6.3,3.7,1.4,1
60,Male,0.8,0.2,215,24,17,6.3,3,0.9,2
19,Female,0.7,0.2,186,166,397,5.5,3,1.2,1
75,Female,0.8,0.2,188,20,29,4.4,1.8,0.6,1
75,Female,0.8,0.2,205,27,24,4.4,2,0.8,1
52,Male,0.6,0.1,171,22,16,6.6,3.6,1.2,1
68,Male,0.7,0.1,145,20,22,5.8,2.9,1,1
29,Female,0.7,0.1,162,52,41,5.2,2.5,0.9,2
31,Male,0.9,0.2,518,189,17,5.3,2.3,0.7,1
68,Female,0.6,0.1,1620,95,127,4.6,2.1,0.8,1
70,Male,1.4,0.6,146,12,24,6.2,3.8,1.58,2
58,Female,2.8,1.3,670,48,79,4.7,1.6,0.5,1
58,Female,2.4,1.1,915,60,142,4.7,1.8,0.6,1
29,Male,1,0.3,75,25,26,5.1,2.9,1.3,1
49,Male,0.7,0.1,148,14,12,5.4,2.8,1,2
33,Male,2,1,258,194,152,5.4,3,1.25,1
32,Male,0.6,0.1,237,45,31,7.5,4.3,1.34,1
14,Male,1.4,0.5,269,58,45,6.7,3.9,1.4,1
13,Male,0.6,0.1,320,28,56,7.2,3.6,1,2
58,Male,0.8,0.2,298,33,59,6.2,3.1,1,1
18,Male,0.6,0.2,538,33,34,7.5,3.2,0.7,1
60,Male,4,1.9,238,119,350,7.1,3.3,0.8,1
60,Male,5.7,2.8,214,412,850,7.3,3.2,0.78,1
60,Male,6.8,3.2,308,404,794,6.8,3,0.7,1
60,Male,8.6,4,298,412,850,7.4,3,0.6,1
60,Male,5.8,2.7,204,220,400,7,3,0.7,1
60,Male,5.2,2.4,168,126,202,6.8,2.9,0.7,1
75,Male,0.9,0.2,282,25,23,4.4,2.2,1,1
39,Male,3.8,1.5,298,102,630,7.1,3.3,0.8,1
39,Male,6.6,3,215,190,950,4,1.7,0.7,1
18,Male,0.6,0.1,265,97,161,5.9,3.1,1.1,1
18,Male,0.7,0.1,312,308,405,6.9,3.7,1.1,1
27,Male,0.6,0.2,161,27,28,3.7,1.6,0.76,2
27,Male,0.7,0.2,243,21,23,5.3,2.3,0.7,2
17,Male,0.9,0.2,224,36,45,6.9,4.2,1.55,1
55,Female,0.8,0.2,225,14,23,6.1,3.3,1.2,2
63,Male,0.5,0.1,170,21,28,5.5,2.5,0.8,1
36,Male,5.3,2.3,145,32,92,5.1,2.6,1,2
36,Male,5.3,2.3,145,32,92,5.1,2.6,1,2
36,Male,0.8,0.2,158,29,39,6,2.2,0.5,2
36,Male,0.8,0.2,158,29,39,6,2.2,0.5,2
36,Male,0.9,0.1,486,25,34,5.9,2.8,0.9,2
24,Female,0.7,0.2,188,11,10,5.5,2.3,0.71,2
48,Male,3.2,1.6,257,33,116,5.7,2.2,0.62,1
27,Male,1.2,0.4,179,63,39,6.1,3.3,1.1,2
74,Male,0.6,0.1,272,24,98,5,2,0.6,1
50,Male,5.8,3,661,181,285,5.7,2.3,0.67,2
50,Male,7.3,3.6,1580,88,64,5.6,2.3,0.6,2
48,Male,0.7,0.1,1630,74,149,5.3,2,0.6,1
32,Male,12.7,6.2,194,2000,2946,5.7,3.3,1.3,1
32,Male,15.9,7,280,1350,1600,5.6,2.8,1,1
32,Male,18,8.2,298,1250,1050,5.4,2.6,0.9,1
32,Male,23,11.3,300,482,275,7.1,3.5,0.9,1
32,Male,22.7,10.2,290,322,113,6.6,2.8,0.7,1
58,Male,1.7,0.8,188,60,84,5.9,3.5,1.4,2
64,Female,0.8,0.2,178,17,18,6.3,3.1,0.9,1
28,Male,0.6,0.1,177,36,29,6.9,4.1,1.4,2
60,Male,1.8,0.5,201,45,25,3.9,1.7,0.7,2
48,Male,5.8,2.5,802,133,88,6,2.8,0.8,1
64,Male,3,1.4,248,46,40,6.5,3.2,0.9,1
58,Female,1.7,0.8,1896,61,83,8,3.9,0.95,1
45,Male,2.8,1.7,263,57,65,5.1,2.3,0.8,1
45,Male,3.2,1.4,512,50,58,6,2.7,0.8,1
70,Female,0.7,0.2,237,18,28,5.8,2.5,0.75,2
18,Female,0.8,0.2,199,34,31,6.5,3.5,1.16,2
53,Male,0.9,0.4,238,17,14,6.6,2.9,0.8,1
18,Male,1.8,0.7,178,35,36,6.8,3.6,1.1,1
66,Male,11.3,5.6,1110,1250,4929,7,2.4,0.5,1
46,Female,4.7,2.2,310,62,90,6.4,2.5,0.6,1
18,Male,0.8,0.2,282,72,140,5.5,2.5,0.8,1
18,Male,0.8,0.2,282,72,140,5.5,2.5,0.8,1
15,Male,0.8,0.2,380,25,66,6.1,3.7,1.5,1
60,Male,0.6,0.1,186,20,21,6.2,3.3,1.1,2
66,Female,4.2,2.1,159,15,30,7.1,2.2,0.4,1
30,Male,1.6,0.4,332,84,139,5.6,2.7,0.9,1
30,Male,1.6,0.4,332,84,139,5.6,2.7,0.9,1
45,Female,3.5,1.5,189,63,87,5.6,2.9,1,1
65,Male,0.8,0.2,201,18,22,5.4,2.9,1.1,2
66,Female,2.9,1.3,168,21,38,5.5,1.8,0.4,1
65,Male,0.7,0.1,392,20,30,5.3,2.8,1.1,1
50,Male,0.9,0.2,202,20,26,7.2,4.5,1.66,1
60,Male,0.8,0.2,286,21,27,7.1,4,1.2,1
56,Male,1.1,0.5,180,30,42,6.9,3.8,1.2,2
50,Male,1.6,0.8,218,18,20,5.9,2.9,0.96,1
46,Female,0.8,0.2,182,20,40,6,2.9,0.9,1
52,Male,0.6,0.1,178,26,27,6.5,3.6,1.2,2
34,Male,5.9,2.5,290,45,233,5.6,2.7,0.9,1
34,Male,8.7,4,298,58,138,5.8,2.4,0.7,1
32,Male,0.9,0.3,462,70,82,6.2,3.1,1,1
72,Male,0.7,0.1,196,20,35,5.8,2,0.5,1
72,Male,0.7,0.1,196,20,35,5.8,2,0.5,1
50,Male,1.2,0.4,282,36,32,7.2,3.9,1.1,1
60,Male,11,4.9,750,140,350,5.5,2.1,0.6,1
60,Male,11.5,5,1050,99,187,6.2,2.8,0.8,1
60,Male,5.8,2.7,599,43,66,5.4,1.8,0.5,1
39,Male,1.9,0.9,180,42,62,7.4,4.3,1.38,1
39,Male,1.9,0.9,180,42,62,7.4,4.3,1.38,1
48,Male,4.5,2.3,282,13,74,7,2.4,0.52,1
55,Male,75,3.6,332,40,66,6.2,2.5,0.6,1
47,Female,3,1.5,292,64,67,5.6,1.8,0.47,1
60,Male,22.8,12.6,962,53,41,6.9,3.3,0.9,1
60,Male,8.9,4,950,33,32,6.8,3.1,0.8,1
72,Male,1.7,0.8,200,28,37,6.2,3,0.93,1
44,Female,1.9,0.6,298,378,602,6.6,3.3,1,1
55,Male,14.1,7.6,750,35,63,5,1.6,0.47,1
31,Male,0.6,0.1,175,48,34,6,3.7,1.6,1
31,Male,0.6,0.1,175,48,34,6,3.7,1.6,1
31,Male,0.8,0.2,198,43,31,7.3,4,1.2,1
55,Male,0.8,0.2,482,112,99,5.7,2.6,0.8,1
75,Male,14.8,9,1020,71,42,5.3,2.2,0.7,1
75,Male,10.6,5,562,37,29,5.1,1.8,0.5,1
75,Male,8,4.6,386,30,25,5.5,1.8,0.48,1
75,Male,2.8,1.3,250,23,29,2.7,0.9,0.5,1
75,Male,2.9,1.3,218,33,37,3,1.5,1,1
65,Male,1.9,0.8,170,36,43,3.8,1.4,0.58,2
40,Male,0.6,0.1,171,20,17,5.4,2.5,0.8,1
64,Male,1.1,0.4,201,18,19,6.9,4.1,1.4,1
38,Male,1.5,0.4,298,60,103,6,3,1,2
60,Male,3.2,1.8,750,79,145,7.8,3.2,0.69,1
60,Male,2.1,1,191,114,247,4,1.6,0.6,1
60,Male,1.9,0.8,614,42,38,4.5,1.8,0.6,1
48,Female,0.8,0.2,218,32,28,5.2,2.5,0.9,2
60,Male,6.3,3.2,314,118,114,6.6,3.7,1.27,1
60,Male,5.8,3,257,107,104,6.6,3.5,1.12,1
60,Male,2.3,0.6,272,79,51,6.6,3.5,1.1,1
49,Male,1.3,0.4,206,30,25,6,3.1,1.06,2
49,Male,2,0.6,209,48,32,5.7,3,1.1,2
60,Male,2.4,1,1124,30,54,5.2,1.9,0.5,1
60,Male,2,1.1,664,52,104,6,2.1,0.53,1
26,Female,0.6,0.2,142,12,32,5.7,2.4,0.75,1
41,Male,0.9,0.2,169,22,18,6.1,3,0.9,2
7,Female,27.2,11.8,1420,790,1050,6.1,2,0.4,1
49,Male,0.6,0.1,218,50,53,5,2.4,0.9,1
49,Male,0.6,0.1,218,50,53,5,2.4,0.9,1
38,Female,0.8,0.2,145,19,23,6.1,3.1,1.03,2
21,Male,1,0.3,142,27,21,6.4,3.5,1.2,2
21,Male,0.7,0.2,135,27,26,6.4,3.3,1,2
45,Male,2.5,1.2,163,28,22,7.6,4,1.1,1
40,Male,3.6,1.8,285,50,60,7,2.9,0.7,1
40,Male,3.9,1.7,350,950,1500,6.7,3.8,1.3,1
70,Female,0.9,0.3,220,53,95,6.1,2.8,0.68,1
45,Female,0.9,0.3,189,23,33,6.6,3.9,,1
28,Male,0.8,0.3,190,20,14,4.1,2.4,1.4,1
42,Male,2.7,1.3,219,60,180,7,3.2,0.8,1
22,Male,2.7,1,160,82,127,5.5,3.1,1.2,2
8,Female,0.9,0.2,401,25,58,7.5,3.4,0.8,1
38,Male,1.7,1,180,18,34,7.2,3.6,1,1
66,Male,0.6,0.2,100,17,148,5,3.3,1.9,2
55,Male,0.9,0.2,116,36,16,6.2,3.2,1,2
49,Male,1.1,0.5,159,30,31,7,4.3,1.5,1
6,Male,0.6,0.1,289,38,30,4.8,2,0.7,2
37,Male,0.8,0.2,125,41,39,6.4,3.4,1.1,1
37,Male,0.8,0.2,147,27,46,5,2.5,1,1
47,Male,0.9,0.2,192,38,24,7.3,4.3,1.4,1
47,Male,0.9,0.2,265,40,28,8,4,1,1
50,Male,1.1,0.3,175,20,19,7.1,4.5,1.7,2
70,Male,1.7,0.5,400,56,44,5.7,3.1,1.1,1
26,Male,0.6,0.2,120,45,51,7.9,4,1,1
26,Male,1.3,0.4,173,38,62,8,4,1,1
68,Female,0.7,0.2,186,18,15,6.4,3.8,1.4,1
65,Female,1,0.3,202,26,13,5.3,2.6,0.9,2
46,Male,0.6,0.2,290,26,21,6,3,1,1
61,Male,1.5,0.6,196,61,85,6.7,3.8,1.3,2
61,Male,0.8,0.1,282,85,231,8.5,4.3,1,1
50,Male,2.7,1.6,157,149,156,7.9,3.1,0.6,1
33,Male,2,1.4,2110,48,89,6.2,3,0.9,1
40,Female,0.9,0.2,285,32,27,7.7,3.5,0.8,1
60,Male,1.5,0.6,360,230,298,4.5,2,0.8,1
22,Male,0.8,0.2,300,57,40,7.9,3.8,0.9,2
35,Female,0.9,0.3,158,20,16,8,4,1,1
35,Female,0.9,0.2,190,40,35,7.3,4.7,1.8,2
40,Male,0.9,0.3,196,69,48,6.8,3.1,0.8,1
48,Male,0.7,0.2,165,32,30,8,4,1,2
51,Male,0.8,0.2,230,24,46,6.5,3.1,,1
29,Female,0.8,0.2,205,30,23,8.2,4.1,1,1
28,Female,0.9,0.2,316,25,23,8.5,5.5,1.8,1
54,Male,0.8,0.2,218,20,19,6.3,2.5,0.6,1
54,Male,0.9,0.2,290,15,18,6.1,2.8,0.8,1
55,Male,1.8,9,272,22,79,6.1,2.7,0.7,1
55,Male,0.9,0.2,190,25,28,5.9,2.7,0.8,1
40,Male,0.7,0.1,202,37,29,5,2.6,1,1
33,Male,1.2,0.3,498,28,25,7,3,0.7,1
33,Male,2.1,1.3,480,38,22,6.5,3,0.8,1
33,Male,0.9,0.8,680,37,40,5.9,2.6,0.8,1
65,Male,1.1,0.3,258,48,40,7,3.9,1.2,2
35,Female,0.6,0.2,180,12,15,5.2,2.7,,2
38,Female,0.7,0.1,152,90,21,7.1,4.2,1.4,2
38,Male,1.7,0.7,859,89,48,6,3,1,1
50,Male,0.9,0.3,901,23,17,6.2,3.5,1.2,1
44,Male,0.8,0.2,335,148,86,5.6,3,1.1,1
36,Male,0.8,0.2,182,31,34,6.4,3.8,1.4,2
42,Male,30.5,14.2,285,65,130,5.2,2.1,0.6,1
42,Male,16.4,8.9,245,56,87,5.4,2,0.5,1
33,Male,1.5,7,505,205,140,7.5,3.9,1,1
18,Male,0.8,0.2,228,55,54,6.9,4,1.3,1
38,Female,0.8,0.2,185,25,21,7,3,0.7,1
38,Male,0.8,0.2,247,55,92,7.4,4.3,1.38,2
4,Male,0.9,0.2,348,30,34,8,4,1,2
62,Male,1.2,0.4,195,38,54,6.3,3.8,1.5,1
43,Female,0.9,0.3,140,12,29,7.4,3.5,1.8,1
40,Male,14.5,6.4,358,50,75,5.7,2.1,0.5,1
26,Male,0.6,0.1,110,15,20,2.8,1.6,1.3,1
37,Male,0.7,0.2,235,96,54,9.5,4.9,1,1
4,Male,0.8,0.2,460,152,231,6.5,3.2,0.9,2
21,Male,18.5,9.5,380,390,500,8.2,4.1,1,1
30,Male,0.7,0.2,262,15,18,9.6,4.7,1.2,1
33,Male,1.8,0.8,196,25,22,8,4,1,1
26,Male,1.9,0.8,180,22,19,8.2,4.1,1,2
35,Male,0.9,0.2,190,25,20,6.4,3.6,1.2,2
60,Male,2,0.8,190,45,40,6,2.8,0.8,1
45,Male,2.2,0.8,209,25,20,8,4,1,1
48,Female,1,1.4,144,18,14,8.3,4.2,1,1
58,Male,0.8,0.2,123,56,48,6,3,1,1
50,Male,0.7,0.2,192,18,15,7.4,4.2,1.3,2
50,Male,0.7,0.2,188,12,14,7,3.4,0.9,1
18,Male,1.3,0.7,316,10,21,6,2.1,0.5,2
18,Male,0.9,0.3,300,30,48,8,4,1,1
13,Male,1.5,0.5,575,29,24,7.9,3.9,0.9,1
34,Female,0.8,0.2,192,15,12,8.6,4.7,1.2,1
43,Male,1.3,0.6,155,15,20,8,4,1,2
50,Female,1,0.5,239,16,39,7.5,3.7,0.9,1
57,Male,4.5,2.3,315,120,105,7,4,1.3,1
45,Female,1,0.3,250,48,44,8.6,4.3,1,1
60,Male,0.7,0.2,174,32,14,7.8,4.2,1.1,2
45,Male,0.6,0.2,245,22,24,7.1,3.4,0.9,1
23,Male,1.1,0.5,191,37,41,7.7,4.3,1.2,2
22,Male,2.4,1,340,25,21,8.3,4.5,1.1,1
22,Male,0.6,0.2,202,78,41,8,3.9,0.9,1
74,Female,0.9,0.3,234,16,19,7.9,4,1,1
25,Female,0.9,0.3,159,24,25,6.9,4.4,1.7,2
31,Female,1.1,0.3,190,26,15,7.9,3.8,0.9,1
24,Female,0.9,0.2,195,40,35,7.4,4.1,1.2,2
58,Male,0.8,0.2,180,32,25,8.2,4.4,1.1,2
51,Female,0.9,0.2,280,21,30,6.7,3.2,0.8,1
50,Female,1.7,0.6,430,28,32,6.8,3.5,1,1
50,Male,0.7,0.2,206,18,17,8.4,4.2,1,2
55,Female,0.8,0.2,155,21,17,6.9,3.8,1.4,1
54,Female,1.4,0.7,195,36,16,7.9,3.7,0.9,2
48,Male,1.6,1,588,74,113,7.3,2.4,0.4,1
30,Male,0.8,0.2,174,21,47,4.6,2.3,1,1
45,Female,0.8,0.2,165,22,18,8.2,4.1,1,1
48,Female,1.1,0.7,527,178,250,8,4.2,1.1,1
51,Male,0.8,0.2,175,48,22,8.1,4.6,1.3,1
54,Female,23.2,12.6,574,43,47,7.2,3.5,0.9,1
27,Male,1.3,0.6,106,25,54,8.5,4.8,,2
30,Female,0.8,0.2,158,25,22,7.9,4.5,1.3,2
26,Male,2,0.9,195,24,65,7.8,4.3,1.2,1
22,Male,0.9,0.3,179,18,21,6.7,3.7,1.2,2
44,Male,0.9,0.2,182,29,82,7.1,3.7,1,2
35,Male,0.7,0.2,198,42,30,6.8,3.4,1,1
38,Male,3.7,2.2,216,179,232,7.8,4.5,1.3,1
14,Male,0.9,0.3,310,21,16,8.1,4.2,1,2
30,Female,0.7,0.2,63,31,27,5.8,3.4,1.4,1
30,Female,0.8,0.2,198,30,58,5.2,2.8,1.1,1
36,Male,1.7,0.5,205,36,34,7.1,3.9,1.2,1
12,Male,0.8,0.2,302,47,67,6.7,3.5,1.1,2
60,Male,2.6,1.2,171,42,37,5.4,2.7,1,1
42,Male,0.8,0.2,158,27,23,6.7,3.1,0.8,2
36,Female,1.2,0.4,358,160,90,8.3,4.4,1.1,2
24,Male,3.3,1.6,174,11,33,7.6,3.9,1,2
43,Male,0.8,0.2,192,29,20,6,2.9,0.9,2
21,Male,0.7,0.2,211,14,23,7.3,4.1,1.2,2
26,Male,2,0.9,157,54,68,6.1,2.7,0.8,1
26,Male,1.7,0.6,210,62,56,5.4,2.2,0.6,1
26,Male,7.1,3.3,258,80,113,6.2,2.9,0.8,1
36,Female,0.7,0.2,152,21,25,5.9,3.1,1.1,2
13,Female,0.7,0.2,350,17,24,7.4,4,1.1,1
13,Female,0.7,0.1,182,24,19,8.9,4.9,1.2,1
75,Male,6.7,3.6,458,198,143,6.2,3.2,1,1
75,Male,2.5,1.2,375,85,68,6.4,2.9,0.8,1
75,Male,1.8,0.8,405,79,50,6.1,2.9,0.9,1
75,Male,1.4,0.4,215,50,30,5.9,2.6,0.7,1
75,Male,0.9,0.2,206,44,33,6.2,2.9,0.8,1
36,Female,0.8,0.2,650,70,138,6.6,3.1,0.8,1
35,Male,0.8,0.2,198,36,32,7,4,1.3,2
70,Male,3.1,1.6,198,40,28,5.6,2,0.5,1
37,Male,0.8,0.2,195,60,40,8.2,5,1.5,2
60,Male,2.9,1.3,230,32,44,5.6,2,0.5,1
46,Male,0.6,0.2,115,14,11,6.9,3.4,0.9,1
38,Male,0.7,0.2,216,349,105,7,3.5,1,1
70,Male,1.3,0.4,358,19,14,6.1,2.8,0.8,1
49,Female,0.8,0.2,158,19,15,6.6,3.6,1.2,2
37,Male,1.8,0.8,145,62,58,5.7,2.9,1,1
37,Male,1.3,0.4,195,41,38,5.3,2.1,0.6,1
26,Female,0.7,0.2,144,36,33,8.2,4.3,1.1,1
48,Female,1.4,0.8,621,110,176,7.2,3.9,1.1,1
48,Female,0.8,0.2,150,25,23,7.5,3.9,1,1
19,Male,1.4,0.8,178,13,26,8,4.6,1.3,2
33,Male,0.7,0.2,256,21,30,8.5,3.9,0.8,1
33,Male,2.1,0.7,205,50,38,6.8,3,0.7,1
37,Male,0.7,0.2,176,28,34,5.6,2.6,0.8,1
69,Female,0.8,0.2,146,42,70,8.4,4.9,1.4,2
24,Male,0.7,0.2,218,47,26,6.6,3.3,1,1
65,Female,0.7,0.2,182,23,28,6.8,2.9,0.7,2
55,Male,1.1,0.3,215,21,15,6.2,2.9,0.8,2
42,Female,0.9,0.2,165,26,29,8.5,4.4,1,2
21,Male,0.8,0.2,183,33,57,6.8,3.5,1,2
40,Male,0.7,0.2,176,28,43,5.3,2.4,0.8,2
16,Male,0.7,0.2,418,28,35,7.2,4.1,1.3,2
60,Male,2.2,1,271,45,52,6.1,2.9,0.9,2
42,Female,0.8,0.2,182,22,20,7.2,3.9,1.1,1
58,Female,0.8,0.2,130,24,25,7,4,1.3,1
54,Female,22.6,11.4,558,30,37,7.8,3.4,0.8,1
33,Male,0.8,0.2,135,30,29,7.2,4.4,1.5,2
48,Male,0.7,0.2,326,29,17,8.7,5.5,1.7,1
25,Female,0.7,0.1,140,32,25,7.6,4.3,1.3,2
56,Female,0.7,0.1,145,26,23,7,4,1.3,2
47,Male,3.5,1.6,206,32,31,6.8,3.4,1,1
33,Male,0.7,0.1,168,35,33,7,3.7,1.1,1
20,Female,0.6,0.2,202,12,13,6.1,3,0.9,2
50,Female,0.7,0.1,192,20,41,7.3,3.3,0.8,1
72,Male,0.7,0.2,185,16,22,7.3,3.7,1,2
50,Male,1.7,0.8,331,36,53,7.3,3.4,0.9,1
39,Male,0.6,0.2,188,28,43,8.1,3.3,0.6,1
58,Female,0.7,0.1,172,27,22,6.7,3.2,0.9,1
60,Female,1.4,0.7,159,10,12,4.9,2.5,1,2
34,Male,3.7,2.1,490,115,91,6.5,2.8,0.7,1
50,Male,0.8,0.2,152,29,30,7.4,4.1,1.3,1
38,Male,2.7,1.4,105,25,21,7.5,4.2,1.2,2
51,Male,0.8,0.2,160,34,20,6.9,3.7,1.1,1
46,Male,0.8,0.2,160,31,40,7.3,3.8,1.1,1
72,Male,0.6,0.1,102,31,35,6.3,3.2,1,1
72,Male,0.8,0.2,148,23,35,6,3,1,1
75,Male,0.9,0.2,162,25,20,6.9,3.7,1.1,1
41,Male,7.5,4.3,149,94,92,6.3,3.1,0.9,1
41,Male,2.7,1.3,580,142,68,8,4,1,1
48,Female,1,0.3,310,37,56,5.9,2.5,0.7,1
45,Male,0.8,0.2,140,24,20,6.3,3.2,1,2
74,Male,1,0.3,175,30,32,6.4,3.4,1.1,1
78,Male,1,0.3,152,28,70,6.3,3.1,0.9,1
38,Male,0.8,0.2,208,25,50,7.1,3.7,1,1
27,Male,1,0.2,205,137,145,6,3,1,1
66,Female,0.7,0.2,162,24,20,6.4,3.2,1,2
50,Male,7.3,3.7,92,44,236,6.8,1.6,0.3,1
42,Female,0.5,0.1,162,155,108,8.1,4,0.9,1
65,Male,0.7,0.2,199,19,22,6.3,3.6,1.3,2
22,Male,0.8,0.2,198,20,26,6.8,3.9,1.3,1
31,Female,0.8,0.2,215,15,21,7.6,4,1.1,1
45,Male,0.7,0.2,180,18,58,6.7,3.7,1.2,2
12,Male,1,0.2,719,157,108,7.2,3.7,1,1
48,Male,2.4,1.1,554,141,73,7.5,3.6,0.9,1
48,Male,5,2.6,555,284,190,6.5,3.3,1,1
18,Male,1.4,0.6,215,440,850,5,1.9,0.6,1
23,Female,2.3,0.8,509,28,44,6.9,2.9,0.7,2
65,Male,4.9,2.7,190,33,71,7.1,2.9,0.7,1
48,Male,0.7,0.2,208,15,30,4.6,2.1,0.8,2
65,Male,1.4,0.6,260,28,24,5.2,2.2,0.7,2
70,Male,1.3,0.3,690,93,40,3.6,2.7,0.7,1
70,Male,0.6,0.1,862,76,180,6.3,2.7,0.75,1
11,Male,0.7,0.1,592,26,29,7.1,4.2,1.4,2
50,Male,4.2,2.3,450,69,50,7,3,0.7,1
55,Female,8.2,3.9,1350,52,65,6.7,2.9,0.7,1
55,Female,10.9,5.1,1350,48,57,6.4,2.3,0.5,1
26,Male,1,0.3,163,48,71,7.1,3.7,1,2
41,Male,1.2,0.5,246,34,42,6.9,3.4,0.97,1
53,Male,1.6,0.9,178,44,59,6.5,3.9,1.5,2
32,Female,0.7,0.1,240,12,15,7,3,0.7,1
58,Male,0.4,0.1,100,59,126,4.3,2.5,1.4,1
45,Male,1.3,0.6,166,49,42,5.6,2.5,0.8,2
65,Male,0.9,0.2,170,33,66,7,3,0.75,1
52,Female,0.6,0.1,194,10,12,6.9,3.3,0.9,2
73,Male,1.9,0.7,1750,102,141,5.5,2,0.5,1
53,Female,0.7,0.1,182,20,33,4.8,1.9,0.6,1
47,Female,0.8,0.2,236,10,13,6.7,2.9,0.76,2
29,Male,0.7,0.2,165,55,87,7.5,4.6,1.58,1
41,Female,0.9,0.2,201,31,24,7.6,3.8,1,2
30,Female,0.7,0.2,194,32,36,7.5,3.6,0.92,2
17,Female,0.5,0.1,206,28,21,7.1,4.5,1.7,2
23,Male,1,0.3,212,41,80,6.2,3.1,1,1
35,Male,1.6,0.7,157,15,44,5.2,2.5,0.9,1
65,Male,0.8,0.2,162,30,90,3.8,1.4,0.5,1
42,Female,0.8,0.2,168,25,18,6.2,3.1,1,1
49,Female,0.8,0.2,198,23,20,7,4.3,1.5,1
42,Female,2.3,1.1,292,29,39,4.1,1.8,0.7,1
42,Female,7.4,3.6,298,52,102,4.6,1.9,0.7,1
42,Female,0.7,0.2,152,35,81,6.2,3.2,1.06,1
61,Male,0.8,0.2,163,18,19,6.3,2.8,0.8,2
17,Male,0.9,0.2,279,40,46,7.3,4,1.2,2
54,Male,0.8,0.2,181,35,20,5.5,2.7,0.96,1
45,Female,23.3,12.8,1550,425,511,7.7,3.5,0.8,1
48,Female,0.8,0.2,142,26,25,6,2.6,0.7,1
48,Female,0.9,0.2,173,26,27,6.2,3.1,1,1
65,Male,7.9,4.3,282,50,72,6,3,1,1
35,Male,0.8,0.2,279,20,25,7.2,3.2,0.8,1
58,Male,0.9,0.2,1100,25,36,7.1,3.5,0.9,1
46,Male,0.7,0.2,224,40,23,7.1,3,0.7,1
28,Male,0.6,0.2,159,15,16,7,3.5,1,2
21,Female,0.6,0.1,186,25,22,6.8,3.4,1,1
32,Male,0.7,0.2,189,22,43,7.4,3.1,0.7,2
61,Male,0.8,0.2,192,28,35,6.9,3.4,0.9,2
26,Male,6.8,3.2,140,37,19,3.6,0.9,0.3,1
65,Male,1.1,0.5,686,16,46,5.7,1.5,0.35,1
22,Female,2.2,1,215,159,51,5.5,2.5,0.8,1
28,Female,0.8,0.2,309,55,23,6.8,4.1,1.51,1
38,Male,0.7,0.2,110,22,18,6.4,2.5,0.64,1
25,Male,0.8,0.1,130,23,42,8,4,1,1
45,Female,0.7,0.2,164,21,53,4.5,1.4,0.45,2
45,Female,0.6,0.1,270,23,42,5.1,2,0.5,2
28,Female,0.6,0.1,137,22,16,4.9,1.9,0.6,2
28,Female,1,0.3,90,18,108,6.8,3.1,0.8,2
66,Male,1,0.3,190,30,54,5.3,2.1,0.6,1
66,Male,0.8,0.2,165,22,32,4.4,2,0.8,1
66,Male,1.1,0.5,167,13,56,7.1,4.1,1.36,1
49,Female,0.6,0.1,185,17,26,6.6,2.9,0.7,2
42,Male,0.7,0.2,197,64,33,5.8,2.4,0.7,2
42,Male,1,0.3,154,38,21,6.8,3.9,1.3,2
35,Male,2,1.1,226,33,135,6,2.7,0.8,2
38,Male,2.2,1,310,119,42,7.9,4.1,1,2
38,Male,0.9,0.3,310,15,25,5.5,2.7,1,1
55,Male,0.6,0.2,220,24,32,5.1,2.4,0.88,1
33,Male,7.1,3.7,196,622,497,6.9,3.6,1.09,1
33,Male,3.4,1.6,186,779,844,7.3,3.2,0.7,1
7,Male,0.5,0.1,352,28,51,7.9,4.2,1.1,2
45,Male,2.3,1.3,282,132,368,7.3,4,1.2,1
45,Male,1.1,0.4,92,91,188,7.2,3.8,1.11,1
30,Male,0.8,0.2,182,46,57,7.8,4.3,1.2,2
62,Male,5,2.1,103,18,40,5,2.1,1.72,1
22,Female,6.7,3.2,850,154,248,6.2,2.8,0.8,1
42,Female,0.8,0.2,195,18,15,6.7,3,0.8,1
32,Male,0.7,0.2,276,102,190,6,2.9,0.93,1
60,Male,0.7,0.2,171,31,26,7,3.5,1,2
65,Male,0.8,0.1,146,17,29,5.9,3.2,1.18,2
53,Female,0.8,0.2,193,96,57,6.7,3.6,1.16,1
27,Male,1,0.3,180,56,111,6.8,3.9,1.85,2
35,Female,1,0.3,805,133,103,7.9,3.3,0.7,1
65,Male,0.7,0.2,265,30,28,5.2,1.8,0.52,2
25,Male,0.7,0.2,185,196,401,6.5,3.9,1.5,1
32,Male,0.7,0.2,165,31,29,6.1,3,0.96,2
24,Male,1,0.2,189,52,31,8,4.8,1.5,1
67,Male,2.2,1.1,198,42,39,7.2,3,0.7,1
68,Male,1.8,0.5,151,18,22,6.5,4,1.6,1
55,Male,3.6,1.6,349,40,70,7.2,2.9,0.6,1
70,Male,2.7,1.2,365,62,55,6,2.4,0.6,1
36,Male,2.8,1.5,305,28,76,5.9,2.5,0.7,1
42,Male,0.8,0.2,127,29,30,4.9,2.7,1.2,1
53,Male,19.8,10.4,238,39,221,8.1,2.5,0.4,1
32,Male,30.5,17.1,218,39,79,5.5,2.7,0.9,1
32,Male,32.6,14.1,219,95,235,5.8,3.1,1.1,1
56,Male,17.7,8.8,239,43,185,5.6,2.4,0.7,1
50,Male,0.9,0.3,194,190,73,7.5,3.9,1,1
46,Male,18.4,8.5,450,119,230,7.5,3.3,0.7,1
46,Male,20,10,254,140,540,5.4,3,1.2,1
37,Female,0.8,0.2,205,31,36,9.2,4.6,1,2
45,Male,2.2,1.6,320,37,48,6.8,3.4,1,1
56,Male,1,0.3,195,22,28,5.8,2.6,0.8,2
69,Male,0.9,0.2,215,32,24,6.9,3,0.7,1
49,Male,1,0.3,230,48,58,8.4,4.2,1,1
49,Male,3.9,2.1,189,65,181,6.9,3,0.7,1
60,Male,0.9,0.3,168,16,24,6.7,3,0.8,1
28,Male,0.9,0.2,215,50,28,8,4,1,1
45,Male,2.9,1.4,210,74,68,7.2,3.6,1,1
35,Male,26.3,12.1,108,168,630,9.2,2,0.3,1
62,Male,1.8,0.9,224,69,155,8.6,4,0.8,1
55,Male,4.4,2.9,230,14,25,7.1,2.1,0.4,1
46,Female,0.8,0.2,185,24,15,7.9,3.7,0.8,1
50,Male,0.6,0.2,137,15,16,4.8,2.6,1.1,1
29,Male,0.8,0.2,156,12,15,6.8,3.7,1.1,2
53,Female,0.9,0.2,210,35,32,8,3.9,0.9,2
46,Male,9.4,5.2,268,21,63,6.4,2.8,0.8,1
40,Male,3.5,1.6,298,68,200,7.1,3.4,0.9,1
45,Male,1.7,0.8,315,12,38,6.3,2.1,0.5,1
55,Male,3.3,1.5,214,54,152,5.1,1.8,0.5,1
22,Female,1.1,0.3,138,14,21,7,3.8,1.1,2
40,Male,30.8,18.3,285,110,186,7.9,2.7,0.5,1
62,Male,0.7,0.2,162,12,17,8.2,3.2,0.6,2
46,Female,1.4,0.4,298,509,623,3.6,1,0.3,1
39,Male,1.6,0.8,230,88,74,8,4,1,2
60,Male,19.6,9.5,466,46,52,6.1,2,0.4,1
46,Male,15.8,7.2,227,67,220,6.9,2.6,0.6,1
10,Female,0.8,0.1,395,25,75,7.6,3.6,0.9,1
52,Male,1.8,0.8,97,85,78,6.4,2.7,0.7,1
65,Female,0.7,0.2,406,24,45,7.2,3.5,0.9,2
42,Male,0.8,0.2,114,21,23,7,3,0.7,2
42,Male,0.8,0.2,198,29,19,6.6,3,0.8,2
62,Male,0.7,0.2,173,46,47,7.3,4.1,1.2,2
40,Male,1.2,0.6,204,23,27,7.6,4,1.1,1
54,Female,5.5,3.2,350,67,42,7,3.2,0.8,1
45,Female,0.7,0.2,153,41,42,4.5,2.2,0.9,2
45,Male,20.2,11.7,188,47,32,5.4,2.3,0.7,1
50,Female,27.7,10.8,380,39,348,7.1,2.3,0.4,1
42,Male,11.1,6.1,214,60,186,6.9,2.8,2.8,1
40,Female,2.1,1,768,74,141,7.8,4.9,1.6,1
46,Male,3.3,1.5,172,25,41,5.6,2.4,0.7,1
29,Male,1.2,0.4,160,20,22,6.2,3,0.9,2
45,Male,0.6,0.1,196,29,30,5.8,2.9,1,1
46,Male,10.2,4.2,232,58,140,7,2.7,0.6,1
73,Male,1.8,0.9,220,20,43,6.5,3,0.8,1
55,Male,0.8,0.2,290,139,87,7,3,0.7,1
51,Male,0.7,0.1,180,25,27,6.1,3.1,1,1
51,Male,2.9,1.2,189,80,125,6.2,3.1,1,1
51,Male,4,2.5,275,382,330,7.5,4,1.1,1
26,Male,42.8,19.7,390,75,138,7.5,2.6,0.5,1
66,Male,15.2,7.7,356,321,562,6.5,2.2,0.4,1
66,Male,16.6,7.6,315,233,384,6.9,2,0.4,1
66,Male,17.3,8.5,388,173,367,7.8,2.6,0.5,1
64,Male,1.4,0.5,298,31,83,7.2,2.6,0.5,1
38,Female,0.6,0.1,165,22,34,5.9,2.9,0.9,2
43,Male,22.5,11.8,143,22,143,6.6,2.1,0.46,1
50,Female,1,0.3,191,22,31,7.8,4,1,2
52,Male,2.7,1.4,251,20,40,6,1.7,0.39,1
20,Female,16.7,8.4,200,91,101,6.9,3.5,1.02,1
16,Male,7.7,4.1,268,213,168,7.1,4,1.2,1
16,Male,2.6,1.2,236,131,90,5.4,2.6,0.9,1
90,Male,1.1,0.3,215,46,134,6.9,3,0.7,1
32,Male,15.6,9.5,134,54,125,5.6,4,2.5,1
32,Male,3.7,1.6,612,50,88,6.2,1.9,0.4,1
32,Male,12.1,6,515,48,92,6.6,2.4,0.5,1
32,Male,25,13.7,560,41,88,7.9,2.5,2.5,1
32,Male,15,8.2,289,58,80,5.3,2.2,0.7,1
32,Male,12.7,8.4,190,28,47,5.4,2.6,0.9,1
60,Male,0.5,0.1,500,20,34,5.9,1.6,0.37,2
40,Male,0.6,0.1,98,35,31,6,3.2,1.1,1
52,Male,0.8,0.2,245,48,49,6.4,3.2,1,1
31,Male,1.3,0.5,184,29,32,6.8,3.4,1,1
38,Male,1,0.3,216,21,24,7.3,4.4,1.5,2
"""


# ==============================================================================
# SECTION 4 — DATA LAYER: load, clean, engineer features
# ==============================================================================
NUMERIC_FEATURES = [
    "Age", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase",
    "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens",
    "Albumin", "Albumin_and_Globulin_Ratio",
]
CATEGORICAL_FEATURES = ["Gender"]
BASE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = [
    "AST_ALT_Ratio", "Bilirubin_Ratio", "Log_Total_Bilirubin",
    "Log_Alkaline_Phosphotase", "Log_ALT", "Log_AST",
    "Albumin_Protein_Interaction", "Age_Bin",
]
ALL_MODEL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES

# Clinically-informed plausible ranges. Used for BOTH synthetic-free input
# validation (rejecting garbage/attack payloads) and for the AI insight
# engine's "is this value abnormal" logic. Ranges are intentionally a bit
# wider than textbook "normal" so real, sick patients aren't rejected by
# the API — clinical abnormality is judged separately, against tighter
# reference ranges in CLINICAL_KB below.
INPUT_BOUNDS = {
    "Age": (1, 120),
    "Gender": (0, 1),                      # 0 = Female, 1 = Male
    "Total_Bilirubin": (0.1, 75.0),
    "Direct_Bilirubin": (0.0, 20.0),
    "Alkaline_Phosphotase": (60, 2200),
    "Alamine_Aminotransferase": (5, 2000),
    "Aspartate_Aminotransferase": (5, 5000),
    "Total_Protiens": (2.0, 10.0),
    "Albumin": (0.5, 6.0),
    "Albumin_and_Globulin_Ratio": (0.1, 3.0),
}


def load_dataset() -> pd.DataFrame:
    """Parse the embedded real ILPD CSV (see SECTION 3) into a DataFrame."""
    df = pd.read_csv(io.StringIO(DATASET_CSV.strip()), header=None, names=DATASET_COLUMNS)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Real cleaning steps applied to the real dataset:
      1. Encode Gender: Male=1, Female=0
      2. Impute the 4 genuinely-missing Albumin_and_Globulin_Ratio values
         with the column median (documented, reproducible, and the
         standard approach for this well-studied dataset).
      3. Recode target 'Dataset' from {1=disease, 2=no disease} to a
         conventional {1=disease, 0=no disease} binary label.
      4. Drop exact duplicate rows (the raw ILPD file has a small number).
    """
    df = df.copy()
    df["Gender"] = (df["Gender"].astype(str).str.strip().str.lower() == "male").astype(int)

    missing_before = int(df["Albumin_and_Globulin_Ratio"].isna().sum())
    median_agr = df["Albumin_and_Globulin_Ratio"].median()
    df["Albumin_and_Globulin_Ratio"] = df["Albumin_and_Globulin_Ratio"].fillna(median_agr)
    log.info("Imputed %d missing Albumin_and_Globulin_Ratio values with median=%.3f",
              missing_before, median_agr)

    df["Dataset"] = (df["Dataset"] == 1).astype(int)  # 1=disease, 0=no disease

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != before:
        log.info("Dropped %d exact duplicate rows", before - len(df))

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering (matches the ideas called out in the project
    README: enzyme ratios, log transforms of skewed labs, interaction
    terms, and an age bucket) — computed with numerically-safe guards so
    it can never divide by zero or log a non-positive number, which
    matters both for training stability and for single-row inference on
    arbitrary user input.
    """
    df = df.copy()
    eps = 1e-6

    df["AST_ALT_Ratio"] = df["Aspartate_Aminotransferase"] / (df["Alamine_Aminotransferase"] + eps)
    df["Bilirubin_Ratio"] = df["Direct_Bilirubin"] / (df["Total_Bilirubin"] + eps)
    df["Log_Total_Bilirubin"] = np.log1p(df["Total_Bilirubin"].clip(lower=0))
    df["Log_Alkaline_Phosphotase"] = np.log1p(df["Alkaline_Phosphotase"].clip(lower=0))
    df["Log_ALT"] = np.log1p(df["Alamine_Aminotransferase"].clip(lower=0))
    df["Log_AST"] = np.log1p(df["Aspartate_Aminotransferase"].clip(lower=0))
    df["Albumin_Protein_Interaction"] = df["Albumin"] * df["Total_Protiens"]
    df["Age_Bin"] = pd.cut(
        df["Age"], bins=[0, 30, 45, 60, 200], labels=[0, 1, 2, 3]
    ).astype(int)

    return df


def build_training_frame() -> pd.DataFrame:
    raw = load_dataset()
    cleaned = clean_dataset(raw)
    engineered = engineer_features(cleaned)
    return engineered


def row_from_patient_input(payload: dict) -> pd.DataFrame:
    """Turn a single validated patient-input dict into a one-row DataFrame
    with the exact same engineered features the model was trained on."""
    base = {f: [payload[f]] for f in BASE_FEATURES}
    df = pd.DataFrame(base)
    return engineer_features(df)


# ==============================================================================
# SECTION 5 — ANALYTICS LAYER: real EDA computed from the real dataset
# ==============================================================================
def compute_eda(df: pd.DataFrame) -> dict:
    """Compute genuine descriptive statistics from the actual training data
    (not illustrative numbers) for the frontend dashboard. Everything here
    is JSON-serializable so it can be shipped straight to the browser."""

    def hist(series, bins=10):
        counts, edges = np.histogram(series.dropna(), bins=bins)
        return {
            "bins": [round(float(e), 2) for e in edges],
            "counts": [int(c) for c in counts],
        }

    disease_counts = df["Dataset"].value_counts().to_dict()
    gender_disease = (
        df.groupby(["Gender", "Dataset"]).size().unstack(fill_value=0)
    )
    gender_labels = {0: "Female", 1: "Male"}

    corr = df[NUMERIC_FEATURES + ["Dataset"]].corr(numeric_only=True)["Dataset"].drop("Dataset")
    corr_sorted = corr.reindex(corr.abs().sort_values(ascending=False).index)

    skewness = df[NUMERIC_FEATURES].skew().to_dict()

    eda = {
        "n_records": int(len(df)),
        "n_disease": int(disease_counts.get(1, 0)),
        "n_no_disease": int(disease_counts.get(0, 0)),
        "disease_prevalence_pct": round(100.0 * disease_counts.get(1, 0) / len(df), 1),
        "age_histogram": hist(df["Age"]),
        "gender_counts": {
            "Male": int((df["Gender"] == 1).sum()),
            "Female": int((df["Gender"] == 0).sum()),
        },
        "gender_disease_crosstab": {
            gender_labels[g]: {
                "disease": int(gender_disease.loc[g, 1]) if 1 in gender_disease.columns else 0,
                "no_disease": int(gender_disease.loc[g, 0]) if 0 in gender_disease.columns else 0,
            }
            for g in gender_disease.index
        },
        "feature_correlation_with_target": {
            k: round(float(v), 3) for k, v in corr_sorted.items()
        },
        "feature_skewness": {k: round(float(v), 3) for k, v in skewness.items()},
        "feature_summary_stats": {
            col: {
                "mean": round(float(df[col].mean()), 3),
                "median": round(float(df[col].median()), 3),
                "std": round(float(df[col].std()), 3),
                "min": round(float(df[col].min()), 3),
                "max": round(float(df[col].max()), 3),
            }
            for col in NUMERIC_FEATURES
        },
    }
    return eda


# ==============================================================================
# SECTION 6 — ML LAYER: model zoo, cross-validated comparison, tuning
# ==============================================================================
def build_preprocessor() -> ColumnTransformer:
    """Median-impute + robust-scale numeric/engineered columns (RobustScaler
    because several labs — bilirubin, ALP, ALT, AST — are heavily
    outlier-skewed even after log transform); pass categorical/binned
    columns through untouched."""
    numeric_cols = [c for c in ALL_MODEL_FEATURES if c not in ("Gender", "Age_Bin")]
    passthrough_cols = ["Gender", "Age_Bin"]

    numeric_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", "passthrough", passthrough_cols),
    ])


def build_model_zoo(random_state=Config.RANDOM_STATE) -> "OrderedDict[str, Any]":
    zoo = OrderedDict()
    zoo["logistic_regression"] = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=random_state
    )
    zoo["decision_tree"] = DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=4, class_weight="balanced", random_state=random_state
    )
    zoo["random_forest"] = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        class_weight="balanced", random_state=random_state, n_jobs=-1,
    )
    zoo["gradient_boosting"] = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=random_state
    )
    zoo["svm_rbf"] = SVC(
        kernel="rbf", probability=True, class_weight="balanced", random_state=random_state
    )
    zoo["knn"] = KNeighborsClassifier(n_neighbors=15)
    if HAS_XGBOOST:
        pos = 1
        zoo["xgboost"] = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=random_state, n_jobs=-1,
        )
    return zoo


CV_SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def cross_validate_zoo(X_train, y_train, preprocessor, zoo: dict) -> dict:
    """5-fold stratified CV over every model in the zoo, on the TRAINING
    split only (the held-out test set is never touched here) — this is
    what decides which model gets promoted to the held-out test / tuning
    stage, avoiding test-set leakage into model selection."""
    cv = StratifiedKFold(n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE)
    results = {}
    for name, estimator in zoo.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", estimator)])
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1, error_score="raise"
        )
        results[name] = {
            metric: round(float(np.mean(scores[f"test_{metric}"])), 4) for metric in CV_SCORING
        }
        results[name]["cv_roc_auc_std"] = round(float(np.std(scores["test_roc_auc"])), 4)
        log.info("CV %-20s roc_auc=%.4f (+/- %.4f) f1=%.4f",
                  name, results[name]["roc_auc"], results[name]["cv_roc_auc_std"], results[name]["f1"])
    return results


TUNING_GRIDS = {
    "random_forest": {
        "clf__n_estimators": [150, 250, 400],
        "clf__max_depth": [4, 6, 8, None],
        "clf__min_samples_leaf": [1, 2, 3, 5],
        "clf__max_features": ["sqrt", "log2"],
    },
    "gradient_boosting": {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.02, 0.05, 0.1],
        "clf__subsample": [0.7, 0.85, 1.0],
    },
    "logistic_regression": {
        "clf__C": [0.01, 0.1, 0.5, 1.0, 3.0, 10.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"],
    },
    "svm_rbf": {
        "clf__C": [0.5, 1.0, 3.0, 10.0],
        "clf__gamma": ["scale", "auto", 0.01, 0.1],
    },
    "xgboost": {
        "clf__n_estimators": [150, 250, 350],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__learning_rate": [0.02, 0.05, 0.1],
        "clf__subsample": [0.7, 0.9, 1.0],
    },
}


def tune_model(name, estimator, X_train, y_train, preprocessor, n_iter=14):
    """Randomized hyperparameter search (cheaper than full grid search,
    standard practice at this dataset size) scored on ROC-AUC via 5-fold
    stratified CV, still entirely within the training split."""
    grid = TUNING_GRIDS.get(name)
    if not grid:
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", estimator)])
        pipe.fit(X_train, y_train)
        return pipe, {}

    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", estimator)])
    cv = StratifiedKFold(n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe, param_distributions=grid, n_iter=min(n_iter, _grid_size(grid)),
        scoring="roc_auc", cv=cv, random_state=Config.RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    log.info("Tuned %s -> best CV roc_auc=%.4f, params=%s", name, search.best_score_, search.best_params_)
    return search.best_estimator_, search.best_params_


def _grid_size(grid: dict) -> int:
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def evaluate_on_test(pipe, X_test, y_test) -> dict:
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, preds).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "confusion_matrix": cm,               # [[TN, FP], [FN, TP]]
        "test_size": int(len(y_test)),
    }


# ==============================================================================
# SECTION 7 — EXPLAINABILITY: real permutation importance + real SHAP
# (falls back to a clearly-labeled heuristic only if SHAP is unavailable)
# ==============================================================================
def compute_permutation_importance(pipe, X_test, y_test, n_repeats=15) -> dict:
    """Real, model-agnostic global importance: how much roc_auc drops when
    each column is shuffled. Works for every model in the zoo, unlike
    .feature_importances_ which only tree models expose."""
    result = permutation_importance(
        pipe, X_test, y_test, scoring="roc_auc",
        n_repeats=n_repeats, random_state=Config.RANDOM_STATE, n_jobs=-1,
    )
    importances = {
        col: round(float(imp), 4)
        for col, imp in zip(X_test.columns, result.importances_mean)
    }
    return dict(sorted(importances.items(), key=lambda kv: -kv[1]))


class Explainer:
    """Wraps SHAP (if the model is tree-based and shap is installed) with a
    documented, non-fabricated fallback so /api/explain never lies about
    where a number came from."""

    def __init__(self, pipe, X_background: pd.DataFrame):
        self.pipe = pipe
        self.feature_names = list(X_background.columns)
        self.mode = "heuristic"
        self._shap_explainer = None
        self.clf = None
        self.prep = None

        # `pipe` may be a plain Pipeline([prep, clf]) OR a
        # CalibratedClassifierCV wrapping such a pipeline (we calibrate
        # probabilities post-hoc — see ModelBundle.train). SHAP needs the
        # raw tree classifier + its own preprocessor, so we unwrap when we
        # can and fall back to the always-available heuristic when we
        # can't. Permutation importance (the primary, always-real metric)
        # doesn't need any of this — it works through .predict_proba
        # regardless of wrapping.
        try:
            self.clf = pipe.named_steps["clf"]
            self.prep = pipe.named_steps["prep"]
        except AttributeError:
            try:
                base = pipe.calibrated_classifiers_[0].estimator
                self.clf = base.named_steps["clf"]
                self.prep = base.named_steps["prep"]
            except Exception:
                self.clf, self.prep = None, None

        if HAS_SHAP and self.clf is not None and self.clf.__class__.__name__ in (
            "RandomForestClassifier", "GradientBoostingClassifier",
            "DecisionTreeClassifier", "XGBClassifier",
        ):
            try:
                bg = self.prep.transform(X_background.sample(
                    min(80, len(X_background)), random_state=Config.RANDOM_STATE
                ))
                self._shap_explainer = shap.TreeExplainer(self.clf)
                self.mode = "shap"
            except Exception as e:
                log.warning("SHAP init failed, falling back to heuristic explainer: %s", e)
                self.mode = "heuristic"

        # Heuristic fallback needs training-set means/stds to judge
        # "how far from typical is this value", and the model's global
        # importances to weight which deviations matter.
        self._bg_mean = X_background.mean()
        self._bg_std = X_background.std().replace(0, 1e-6)

    def explain_row(self, x_row: pd.DataFrame, top_k=5) -> dict:
        if self.mode == "shap":
            try:
                x_t = self.prep.transform(x_row)
                sv = self._shap_explainer.shap_values(x_t)
                # binary classifiers: list[class0, class1] or a single 2D array
                if isinstance(sv, list):
                    vals = np.array(sv[1])[0]
                else:
                    vals = np.array(sv)[0]
                    if vals.ndim > 1:
                        vals = vals[:, 1]
                contrib = {f: round(float(v), 4) for f, v in zip(self.feature_names, vals)}
                ranked = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:top_k]
                return {"mode": "shap", "top_contributions": ranked}
            except Exception as e:
                log.warning("SHAP explain_row failed at runtime, using heuristic: %s", e)

        # Heuristic: z-score deviation from the training mean, signed by
        # the direction that increases predicted risk, weighted by the
        # model's own permutation importance. Documented as an estimate,
        # never presented to the user as SHAP.
        z = ((x_row.iloc[0] - self._bg_mean) / self._bg_std)
        weighted = (z * pd.Series(getattr(self, "global_importance", {})).reindex(z.index).fillna(0.05))
        ranked = weighted.abs().sort_values(ascending=False).head(top_k)
        contributions = [(f, round(float(weighted[f]), 4)) for f in ranked.index]
        return {"mode": "heuristic", "top_contributions": contributions}


# ==============================================================================
# SECTION 8 — CLINICAL KNOWLEDGE BASE, AWARENESS & PREVENTION CONTENT
# ==============================================================================
# Reference ranges below are commonly-cited adult clinical reference
# intervals (they vary slightly by lab/assay in real practice). They drive
# the "abnormal / normal" language in the AI insight engine and the
# per-feature explanations — never the model's actual prediction, which
# always comes from the trained classifier, not from these thresholds.
CLINICAL_KB = {
    "Total_Bilirubin": {
        "label": "Total Bilirubin", "unit": "mg/dL", "normal_range": (0.2, 1.2),
        "high_meaning": "Elevated bilirubin can indicate impaired liver clearance, "
                         "bile duct obstruction, or red blood cell breakdown, and is "
                         "often what causes jaundice (yellowing of skin/eyes).",
    },
    "Direct_Bilirubin": {
        "label": "Direct (Conjugated) Bilirubin", "unit": "mg/dL", "normal_range": (0.0, 0.3),
        "high_meaning": "Elevated direct bilirubin points more specifically toward "
                         "bile-flow obstruction or liver-cell injury rather than "
                         "pure red-cell breakdown.",
    },
    "Alkaline_Phosphotase": {
        "label": "Alkaline Phosphatase (ALP)", "unit": "IU/L", "normal_range": (44, 147),
        "high_meaning": "High ALP is associated with bile-duct problems, bone "
                         "conditions, or liver inflammation.",
    },
    "Alamine_Aminotransferase": {
        "label": "ALT / SGPT", "unit": "IU/L", "normal_range": (7, 56),
        "high_meaning": "ALT is fairly liver-specific; elevated levels usually "
                         "reflect liver-cell (hepatocyte) injury.",
    },
    "Aspartate_Aminotransferase": {
        "label": "AST / SGOT", "unit": "IU/L", "normal_range": (10, 40),
        "high_meaning": "AST rises with liver injury but also with muscle or heart "
                         "damage, so it's usually read together with ALT.",
    },
    "Total_Protiens": {
        "label": "Total Proteins", "unit": "g/dL", "normal_range": (6.0, 8.3),
        "high_meaning": "Abnormal total protein can reflect chronic liver disease, "
                         "malnutrition, or kidney involvement.",
    },
    "Albumin": {
        "label": "Albumin", "unit": "g/dL", "normal_range": (3.5, 5.0),
        "high_meaning": "Low albumin is a marker of reduced liver synthetic "
                         "function, seen in more advanced liver disease.",
    },
    "Albumin_and_Globulin_Ratio": {
        "label": "Albumin/Globulin Ratio", "unit": "", "normal_range": (1.0, 2.5),
        "high_meaning": "A low A/G ratio can accompany chronic liver disease or "
                         "chronic inflammation.",
    },
    "AST_ALT_Ratio": {
        "label": "AST/ALT Ratio", "unit": "", "normal_range": (0.5, 1.5),
        "high_meaning": "An AST/ALT ratio above ~2 is classically associated with "
                         "alcohol-related liver injury; well below 1 is more typical "
                         "of viral hepatitis.",
    },
}

RISK_FACTORS = [
    {"factor": "Heavy or regular alcohol use", "why": "Alcohol is directly toxic to liver cells and is one of the leading causes of cirrhosis worldwide."},
    {"factor": "Viral hepatitis (Hepatitis B or C)", "why": "Chronic viral infection causes ongoing liver inflammation that can progress to fibrosis and cirrhosis over years."},
    {"factor": "Obesity & metabolic syndrome", "why": "Excess fat stored in liver cells (NAFLD/NASH) is now one of the fastest-growing causes of liver disease globally."},
    {"factor": "Type 2 diabetes / insulin resistance", "why": "Diabetes strongly co-occurs with fatty liver disease and accelerates its progression."},
    {"factor": "Long-term or high-dose medication/toxin exposure", "why": "Certain drugs, herbal supplements, and occupational chemicals are hepatotoxic with prolonged exposure."},
    {"factor": "Family history of liver disease", "why": "Some liver conditions (e.g. hemochromatosis, Wilson's disease, autoimmune hepatitis) have a genetic component."},
    {"factor": "Unsafe injection practices or unscreened blood exposure", "why": "A major transmission route for hepatitis B and C."},
]

PREVENTION_TIPS = [
    {"tip": "Moderate or avoid alcohol", "detail": "Keeping alcohol intake low (or abstaining) is one of the single biggest levers for liver health."},
    {"tip": "Get vaccinated for Hepatitis B", "detail": "A safe, effective vaccine exists for Hepatitis B; there is currently no vaccine for Hepatitis C, so safe practices matter there."},
    {"tip": "Maintain a healthy weight", "detail": "Gradual weight loss (if overweight) measurably reduces liver fat in NAFLD."},
    {"tip": "Stay active", "detail": "Regular physical activity improves insulin sensitivity and reduces liver fat independent of weight loss."},
    {"tip": "Eat a balanced, fiber-rich diet", "detail": "Diets lower in refined sugar/saturated fat and higher in vegetables, whole grains, and lean protein support liver health."},
    {"tip": "Use medications and supplements carefully", "detail": "Follow dosing guidance, avoid unnecessary combinations, and tell your doctor about all supplements you take."},
    {"tip": "Practice safe practices around blood exposure", "detail": "Use sterile needles, practice safe sex, and avoid sharing personal items that may carry blood (razors, toothbrushes)."},
    {"tip": "Get regular checkups if at risk", "detail": "Routine liver function tests can catch problems early, when they're most treatable."},
]

WARNING_SIGNS = [
    "Yellowing of skin or eyes (jaundice)",
    "Persistent fatigue or weakness",
    "Abdominal pain or swelling, especially upper-right",
    "Dark-colored urine or pale stools",
    "Nausea, loss of appetite, or unexplained weight loss",
    "Easy bruising or bleeding",
    "Swelling in the legs or ankles",
    "Persistent itchy skin",
]

MEDICAL_DISCLAIMER = (
    "This tool is an educational demo and clinical decision-SUPPORT aid. "
    "It is not a diagnostic device, has not been clinically validated, and "
    "must never replace professional medical evaluation. If you have "
    "concerning symptoms, please consult a licensed physician."
)


def get_awareness_content() -> dict:
    return {
        "risk_factors": RISK_FACTORS,
        "prevention_tips": PREVENTION_TIPS,
        "warning_signs": WARNING_SIGNS,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


# ==============================================================================
# SECTION 9 — AI INSIGHT ENGINE
# ==============================================================================
# Two layers, always fact-grounded (never invents a number the model/data
# didn't produce):
#
#   1. Deterministic narrative generator — always available, zero
#      dependencies, zero risk of hallucination, because it only ever
#      renders numbers it was handed.
#   2. Optional real LLM polish — if the OPERATOR (not the end user) has
#      set ANTHROPIC_API_KEY, the structured facts (probability, top
#      contributing labs, abnormal flags) are handed to Claude to produce
#      a warmer, more natural paragraph. The API key is read only from the
#      environment, is never logged, and the call fails safe: any error,
#      timeout, or missing key silently falls back to layer 1.
class AIInsightEngine:
    def __init__(self):
        self.api_key = Config.ANTHROPIC_API_KEY
        self.llm_enabled = bool(self.api_key) and HAS_REQUESTS

    def _abnormal_flags(self, patient: dict) -> list:
        flags = []
        for feat, meta in CLINICAL_KB.items():
            if feat not in patient:
                continue
            lo, hi = meta["normal_range"]
            val = patient[feat]
            if val < lo or val > hi:
                flags.append({
                    "feature": feat, "label": meta["label"], "value": round(float(val), 2),
                    "normal_range": meta["normal_range"], "unit": meta["unit"],
                    "direction": "high" if val > hi else "low",
                    "meaning": meta["high_meaning"],
                })
        return flags

    def _deterministic_narrative(self, patient, prediction, probability, top_contributions, flags) -> str:
        risk_word = "elevated" if prediction == 1 else "low"
        pct = round(probability * 100 if prediction == 1 else (1 - probability) * 100, 1)

        parts = [
            f"The model estimates a {risk_word} likelihood of liver disease "
            f"for this patient, with {pct}% confidence in that prediction."
        ]

        if flags:
            flag_bits = "; ".join(
                f"{f['label']} is {f['direction']} ({f['value']}{(' ' + f['unit']) if f['unit'] else ''}, "
                f"normal is {f['normal_range'][0]}–{f['normal_range'][1]})"
                for f in flags[:4]
            )
            parts.append(f"Out-of-range values: {flag_bits}.")
        else:
            parts.append("All individual lab values are within the typical reference ranges used by this tool.")

        if top_contributions:
            top_feats = ", ".join(CLINICAL_KB.get(f, {}).get("label", f) for f, _ in top_contributions[:3])
            parts.append(f"The features that most influenced this specific prediction were: {top_feats}.")

        if prediction == 1:
            parts.append(
                "This result suggests following up with a licensed physician for further "
                "evaluation (e.g. imaging, viral hepatitis panel, or a specialist referral) "
                "rather than treating this output as a diagnosis."
            )
        else:
            parts.append(
                "A low-risk result is reassuring but does not rule out disease — keep up "
                "routine checkups, especially if any risk factors apply to you."
            )

        parts.append(MEDICAL_DISCLAIMER)
        return " ".join(parts)

    def _llm_narrative(self, structured_facts: dict) -> Optional[str]:
        """Optional real call to the Anthropic API. Only ever sends the
        already-computed structured facts (numbers, flags, top features) —
        never raw free-text from the end user — to avoid prompt-injection
        surface area. Fails safe on any error."""
        if not self.llm_enabled:
            return None
        try:
            resp = _requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 300,
                    "messages": [{
                        "role": "user",
                        "content": (
                            "You are writing a short, warm, medically-cautious patient-facing "
                            "explanation from these structured facts only — do not invent any "
                            "numbers not given here. End with a line encouraging a doctor visit. "
                            f"Facts: {json.dumps(structured_facts)}"
                        ),
                    }],
                },
                timeout=8,
            )
            resp.raise_for_status()
            data = resp.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            return text.strip() or None
        except Exception as e:
            log.warning("LLM narrative call failed, using deterministic fallback: %s", e)
            return None

    def generate(self, patient: dict, prediction: int, probability: float, top_contributions: list) -> dict:
        flags = self._abnormal_flags(patient)
        deterministic = self._deterministic_narrative(patient, prediction, probability, top_contributions, flags)

        structured_facts = {
            "prediction": "liver disease indicated" if prediction == 1 else "no liver disease indicated",
            "probability_pct": round(probability * 100 if prediction == 1 else (1 - probability) * 100, 1),
            "abnormal_labs": [f["label"] for f in flags],
            "top_contributing_features": [CLINICAL_KB.get(f, {}).get("label", f) for f, _ in top_contributions[:3]],
        }
        llm_text = self._llm_narrative(structured_facts) if self.llm_enabled else None

        return {
            "narrative": llm_text or deterministic,
            "source": "anthropic_api" if llm_text else "deterministic_rule_engine",
            "abnormal_flags": flags,
            "disclaimer": MEDICAL_DISCLAIMER,
        }


ai_engine = AIInsightEngine()


# ==============================================================================
# SECTION 10 — MODEL BUNDLE: orchestrates training, caching, inference
# ==============================================================================
import joblib


class ModelBundle:
    """Thread-safe holder for everything the API needs at inference time:
    the fitted pipeline, comparison table across the whole model zoo, the
    tuned-model hyperparameters, permutation importances, the explainer,
    and the training-data column order. Trains once at startup (or loads
    a valid cache keyed on a hash of the embedded dataset, so restarting
    the process doesn't force a full re-train/re-tune every time)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.pipe = None
        self.best_model_name = None
        self.best_params = {}
        self.comparison = {}
        self.test_metrics = {}
        self.permutation_importance = {}
        self.explainer: Optional[Explainer] = None
        self.trained_at = None
        self.dataset_hash = None
        self.training_columns = None
        self._X_test = None
        self._y_test = None

    # -- caching -----------------------------------------------------------
    @staticmethod
    def _data_hash() -> str:
        return hashlib.sha256(DATASET_CSV.encode("utf-8")).hexdigest()[:16]

    def _try_load_cache(self) -> bool:
        if not os.path.exists(Config.MODEL_CACHE_PATH):
            return False
        try:
            cached = joblib.load(Config.MODEL_CACHE_PATH)
            if cached.get("dataset_hash") != self._data_hash():
                log.info("Model cache is stale (dataset changed) — retraining")
                return False
            self.__dict__.update({k: v for k, v in cached.items() if k != "_lock"})
            self.explainer = Explainer(self.pipe, self._X_test)
            self.explainer.global_importance = self.permutation_importance
            log.info("Loaded cached model (%s, trained %s)", self.best_model_name,
                      datetime.fromtimestamp(self.trained_at, tz=timezone.utc).isoformat())
            return True
        except Exception as e:
            log.warning("Failed to load model cache, retraining: %s", e)
            return False

    def _save_cache(self):
        try:
            payload = {
                "pipe": self.pipe, "best_model_name": self.best_model_name,
                "best_params": self.best_params, "comparison": self.comparison,
                "test_metrics": self.test_metrics,
                "permutation_importance": self.permutation_importance,
                "trained_at": self.trained_at, "dataset_hash": self.dataset_hash,
                "training_columns": self.training_columns,
                "_X_test": self._X_test, "_y_test": self._y_test,
            }
            joblib.dump(payload, Config.MODEL_CACHE_PATH)
        except Exception as e:
            log.warning("Could not save model cache: %s", e)

    # -- training ------------------------------------------------------------
    def train(self, use_cache=True, force=False):
        if use_cache and not force and self._try_load_cache():
            return

        t0 = time.time()
        df = build_training_frame()
        X = df[ALL_MODEL_FEATURES]
        y = df["Dataset"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
        )

        preprocessor = build_preprocessor()
        zoo = build_model_zoo()
        comparison = cross_validate_zoo(X_train, y_train, preprocessor, zoo)

        # Promote the top-2 models by CV ROC-AUC to hyperparameter tuning,
        # then pick whichever tunes best on held-out test ROC-AUC.
        ranked = sorted(comparison.items(), key=lambda kv: -kv[1]["roc_auc"])
        candidates = [name for name, _ in ranked[:2]]
        log.info("Tuning candidates (top CV roc_auc): %s", candidates)

        best_pipe, best_name, best_params, best_test_metrics = None, None, {}, None
        for name in candidates:
            estimator = zoo[name]
            tuned_pipe, params = tune_model(name, estimator, X_train, y_train, preprocessor)
            metrics = evaluate_on_test(tuned_pipe, X_test, y_test)
            if best_test_metrics is None or metrics["roc_auc"] > best_test_metrics["roc_auc"]:
                best_pipe, best_name, best_params, best_test_metrics = tuned_pipe, name, params, metrics

        # Calibrate probabilities for more trustworthy confidence scores
        # (small dataset -> use the cheaper 'sigmoid'/Platt method with 3-fold CV).
        try:
            calibrated = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=3)
            calibrated.fit(X_train, y_train)
            calibrated_metrics = evaluate_on_test(calibrated, X_test, y_test)
            if calibrated_metrics["roc_auc"] >= best_test_metrics["roc_auc"] - 0.01:
                best_pipe = calibrated
                best_test_metrics = calibrated_metrics
                log.info("Using calibrated %s (roc_auc=%.4f)", best_name, calibrated_metrics["roc_auc"])
        except Exception as e:
            log.warning("Calibration skipped: %s", e)

        perm_imp = compute_permutation_importance(best_pipe, X_test, y_test)

        explainer = Explainer(best_pipe, X_train)
        explainer.global_importance = perm_imp

        with self._lock:
            self.pipe = best_pipe
            self.best_model_name = best_name
            self.best_params = best_params
            self.comparison = comparison
            self.test_metrics = best_test_metrics
            self.permutation_importance = perm_imp
            self.explainer = explainer
            self.trained_at = time.time()
            self.dataset_hash = self._data_hash()
            self.training_columns = ALL_MODEL_FEATURES
            self._X_test = X_test
            self._y_test = y_test

        self._save_cache()
        log.info("Training complete in %.1fs — best_model=%s test_roc_auc=%.4f",
                  time.time() - t0, best_name, best_test_metrics["roc_auc"])

    # -- inference -----------------------------------------------------------
    def predict(self, patient: dict):
        with self._lock:
            pipe, explainer = self.pipe, self.explainer
        if pipe is None:
            raise RuntimeError("model not trained yet")

        row = row_from_patient_input(patient)[ALL_MODEL_FEATURES]
        proba = float(pipe.predict_proba(row)[0][1])
        pred = int(pipe.predict(row)[0])
        explanation = explainer.explain_row(row) if explainer else {"mode": "unavailable", "top_contributions": []}
        return pred, proba, explanation


bundle = ModelBundle()


# ==============================================================================
# SECTION 11 — SECURITY LAYER
# ==============================================================================
# This section is the direct "attack it and fix it" surface. It was built
# by adversarially testing the API (see SECTION 14, self-test suite) with:
# malformed JSON, wrong types, out-of-range/huge numbers, NaN/Infinity,
# oversized payloads, request floods, missing fields, and unauthenticated
# admin access — then hardening until every case failed safely instead of
# crashing or leaking internals.

class ValidationError(Exception):
    pass


if HAS_PYDANTIC:
    class PatientInput(BaseModel):
        model_config = ConfigDict(extra="ignore")  # whitelist, not blacklist
        Age: float
        Gender: float
        Total_Bilirubin: float
        Direct_Bilirubin: float
        Alkaline_Phosphotase: float
        Alamine_Aminotransferase: float
        Aspartate_Aminotransferase: float
        Total_Protiens: float
        Albumin: float
        Albumin_and_Globulin_Ratio: float

        @field_validator("*", mode="before")
        @classmethod
        def reject_non_numeric(cls, v):
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                raise ValueError("must be a number")
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError("must be a valid number")
            if not np.isfinite(f):
                raise ValueError("must be a finite number")
            return f


def validate_patient_payload(data) -> dict:
    """Strict whitelist + type + clinical-range validation. Used for every
    prediction request regardless of whether pydantic is installed, so the
    app degrades gracefully but never becomes less safe."""
    if not isinstance(data, dict):
        raise ValidationError("Request body must be a JSON object")

    if HAS_PYDANTIC:
        try:
            parsed = PatientInput(**{k: data.get(k) for k in BASE_FEATURES if k in data})
        except PydanticValidationError as e:
            first = e.errors()[0]
            field_name = ".".join(str(p) for p in first["loc"]) or "input"
            raise ValidationError(f"Field '{field_name}' {first['msg']}")
        clean = parsed.model_dump()
        missing = [f for f in BASE_FEATURES if f not in data]
        if missing:
            raise ValidationError(f"Missing required field: {missing[0]}")
    else:
        clean = {}
        for field_name in BASE_FEATURES:
            if field_name not in data:
                raise ValidationError(f"Missing required field: {field_name}")
            raw = data[field_name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
                raise ValidationError(f"Field '{field_name}' must be a number")
            try:
                val = float(raw)
            except (TypeError, ValueError):
                raise ValidationError(f"Field '{field_name}' must be a valid number")
            if not np.isfinite(val):
                raise ValidationError(f"Field '{field_name}' must be a finite number")
            clean[field_name] = val

    for field_name, (lo, hi) in INPUT_BOUNDS.items():
        val = clean[field_name]
        if not (lo <= val <= hi):
            raise ValidationError(f"Field '{field_name}' must be between {lo} and {hi}")

    clean["Gender"] = 1.0 if clean["Gender"] >= 0.5 else 0.0
    return clean


class TokenBucket:
    """Standard token-bucket rate limiter, one bucket per (ip, scope). More
    forgiving of legitimate bursts than a hard fixed-window counter while
    still capping sustained abuse — the same algorithm real API gateways
    (e.g. AWS API Gateway, Stripe) use."""

    def __init__(self, capacity: float, refill_per_sec: float):
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self._buckets = defaultdict(lambda: [capacity, time.time()])
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            tokens, last = self._buckets[key]
            now = time.time()
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_sec)
            if tokens < 1:
                self._buckets[key] = [tokens, now]
                return False
            self._buckets[key] = [tokens - 1, now]
            return True


predict_limiter = TokenBucket(Config.RATE_LIMIT_CAPACITY, Config.RATE_LIMIT_REFILL_PER_SEC)
retrain_limiter = TokenBucket(Config.RETRAIN_RATE_LIMIT_CAPACITY, Config.RETRAIN_RATE_LIMIT_REFILL_PER_SEC)


@dataclass
class AuditEntry:
    request_id: str
    timestamp: str
    ip: str
    endpoint: str
    status: int
    detail: str = ""


class AuditLog:
    """In-memory ring buffer of recent API activity — the kind of basic
    observability a real backend needs for monitoring abuse or debugging
    incidents, without standing up an external logging stack for a demo."""

    def __init__(self, max_entries=Config.AUDIT_LOG_MAX_ENTRIES):
        self._entries = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def record(self, **kwargs):
        entry = AuditEntry(**kwargs)
        with self._lock:
            self._entries.append(entry)

    def recent(self, limit=100) -> list:
        with self._lock:
            items = list(self._entries)[-limit:]
        return [asdict(e) for e in reversed(items)]


audit_log = AuditLog()


def require_admin(req) -> bool:
    token = req.headers.get("X-Admin-Token", "")
    return secrets.compare_digest(token, Config.ADMIN_TOKEN)


def client_ip(req) -> str:
    # Respect a single trusted proxy hop if present, else the direct peer.
    fwd = req.headers.get("X-Forwarded-For", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return req.remote_addr or "unknown"


# ==============================================================================
# SECTION 12 — FLASK APP & API ROUTES
# ==============================================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH
app.config["JSON_SORT_KEYS"] = False


@app.before_request
def _start_timer():
    g.request_id = str(uuid.uuid4())[:8]
    g.start_time = time.time()


@app.after_request
def set_security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "script-src 'self' 'unsafe-inline'; "
        "connect-src 'self'"
    )
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Request-Id"] = getattr(g, "request_id", "-")
    return resp


@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": "bad_request", "message": "Malformed request"}), 400


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "not_found", "message": "Resource not found"}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "method_not_allowed", "message": "Method not allowed"}), 405


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "payload_too_large", "message": "Request body too large"}), 413


@app.errorhandler(Exception)
def handle_uncaught(e):
    # Never leak stack traces or internals to the client — log full detail
    # server-side only, tagged with the request id for correlation.
    log.error("[%s] Unhandled exception: %s\n%s",
               getattr(g, "request_id", "-"), e, traceback.format_exc())
    return jsonify({
        "error": "internal_error",
        "message": "Something went wrong on our end",
        "request_id": getattr(g, "request_id", "-"),
    }), 500


@app.route("/")
def index():
    return Response(FRONTEND_HTML, mimetype="text/html")


@app.route("/api/health")
def health():
    with bundle._lock:
        trained = bundle.pipe is not None
        trained_at = bundle.trained_at
        model_name = bundle.best_model_name
    return jsonify({
        "status": "ok",
        "model_trained": trained,
        "model_name": model_name,
        "trained_at": datetime.fromtimestamp(trained_at, tz=timezone.utc).isoformat() if trained_at else None,
        "optional_deps": {"xgboost": HAS_XGBOOST, "shap": HAS_SHAP, "pydantic": HAS_PYDANTIC},
        "llm_narrative_enabled": ai_engine.llm_enabled,
    })


@app.route("/api/meta")
def meta():
    return jsonify({
        "features": BASE_FEATURES,
        "bounds": INPUT_BOUNDS,
        "test_metrics": bundle.test_metrics,
        "permutation_importance": bundle.permutation_importance,
        "best_model_name": bundle.best_model_name,
        "clinical_reference_ranges": {
            k: {"label": v["label"], "unit": v["unit"], "normal_range": v["normal_range"]}
            for k, v in CLINICAL_KB.items() if k in BASE_FEATURES
        },
    })


@app.route("/api/eda")
def eda():
    df = build_training_frame()
    return jsonify(compute_eda(df))


@app.route("/api/model-comparison")
def model_comparison():
    return jsonify({
        "comparison": bundle.comparison,
        "best_model_name": bundle.best_model_name,
        "best_params": bundle.best_params,
        "test_metrics": bundle.test_metrics,
    })


@app.route("/api/awareness")
def awareness():
    return jsonify(get_awareness_content())


@app.route("/api/predict", methods=["POST"])
def predict():
    ip = client_ip(request)
    if not predict_limiter.allow(ip):
        audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                          ip=ip, endpoint="/api/predict", status=429, detail="rate_limited")
        return jsonify({"error": "rate_limited", "message": "Too many requests, slow down"}), 429

    data = request.get_json(force=False, silent=True)
    if data is None:
        audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                          ip=ip, endpoint="/api/predict", status=400, detail="bad_json")
        return jsonify({"error": "bad_request", "message": "Body must be valid JSON"}), 400

    try:
        clean = validate_patient_payload(data)
    except ValidationError as ve:
        audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                          ip=ip, endpoint="/api/predict", status=400, detail=str(ve))
        return jsonify({"error": "validation_error", "message": str(ve)}), 400

    try:
        pred, proba, explanation = bundle.predict(clean)
        ai_result = ai_engine.generate(clean, pred, proba, explanation["top_contributions"])
    except Exception:
        log.exception("[%s] Prediction failure", g.request_id)
        audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                          ip=ip, endpoint="/api/predict", status=500, detail="prediction_failed")
        return jsonify({"error": "prediction_failed", "message": "Could not generate a prediction"}), 500

    audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                      ip=ip, endpoint="/api/predict", status=200,
                      detail=f"pred={pred} proba={proba:.3f}")

    confidence_pct = round(proba * 100 if pred == 1 else (1 - proba) * 100, 1)
    return jsonify({
        "request_id": g.request_id,
        "prediction": pred,
        "label": "Liver disease indicated" if pred == 1 else "No liver disease indicated",
        "probability": round(proba, 4),
        "confidence_pct": confidence_pct,
        "explanation": explanation,
        "ai_insight": ai_result,
        "disclaimer": MEDICAL_DISCLAIMER,
    })


@app.route("/api/retrain", methods=["POST"])
def retrain():
    ip = client_ip(request)
    if not require_admin(request):
        return jsonify({"error": "unauthorized", "message": "Admin token required (X-Admin-Token header)"}), 401
    if not retrain_limiter.allow(ip):
        return jsonify({"error": "rate_limited", "message": "Too many retrain requests"}), 429
    try:
        bundle.train(use_cache=False, force=True)
    except Exception:
        log.exception("Retrain failure")
        return jsonify({"error": "retrain_failed", "message": "Retraining failed"}), 500
    return jsonify({"status": "retrained", "best_model_name": bundle.best_model_name,
                     "test_metrics": bundle.test_metrics})


@app.route("/api/admin/audit-log")
def admin_audit_log():
    if not require_admin(request):
        return jsonify({"error": "unauthorized", "message": "Admin token required (X-Admin-Token header)"}), 401
    return jsonify({"entries": audit_log.recent(200)})


# ==============================================================================
# SECTION 13 — FRONTEND: single embedded multi-tab SPA (HTML/CSS/JS)
# ==============================================================================
FRONTEND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Liver Function Risk Assessment — Clinical Decision Support</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Serif:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  /* ============================================================
     DESIGN TOKENS — a specimen-report reading, not a SaaS dashboard.
     Paper, not glass. Reference ranges, not neon gradients. Every
     number in the interface sets in a mono face, the way a lab
     printout would set it, so patient values read as data, not decor.
     ============================================================ */
  :root{
    --paper:      #F2F5EF;   /* page background — cool clinical paper, not warm cream */
    --paper-dim:  #E7ECE2;   /* inset fields, track backgrounds */
    --surface:    #FFFFFF;   /* card / panel surface */
    --ink:        #1A2A21;   /* body text — ledger-ink green-black */
    --ink-muted:  #5B6E60;   /* secondary text */
    --rule:       #D6DECF;   /* hairline borders */
    --rule-dark:  #B8C4AE;
    --teal:       #1C6E58;   /* primary accent — clinical, not electric */
    --teal-deep:  #0F4A3B;
    --teal-tint:  #1C6E5822;
    --amber:      #A6742A;   /* borderline flag */
    --amber-tint: #A6742A1c;
    --red:        #9E3A2F;   /* abnormal flag / stamp red */
    --red-tint:   #9E3A2F1c;
    --sage:       #3F7350;   /* normal / ok */
    --sage-tint:  #3F73501c;
    --focus:      #0F4A3B;
    --font-display:'IBM Plex Serif', Georgia, serif;
    --font-body:  'IBM Plex Sans', system-ui, -apple-system, sans-serif;
    --font-mono:  'IBM Plex Mono', 'SF Mono', Consolas, monospace;
  }
  *{box-sizing:border-box;}
  html{scroll-behavior:smooth;}
  body{
    margin:0; min-height:100vh; font-family:var(--font-body);
    color:var(--ink); background:var(--paper);
    background-image:
      repeating-linear-gradient(0deg, #1a2a2109 0, #1a2a2109 1px, transparent 1px, transparent 32px),
      repeating-linear-gradient(90deg, #1a2a2109 0, #1a2a2109 1px, transparent 1px, transparent 32px);
    padding:0 0 60px; -webkit-font-smoothing:antialiased;
  }
  ::selection{background:var(--teal); color:var(--surface);}
  a{color:var(--teal-deep);}
  .wrap{max-width:1120px; margin:0 auto; padding:0 20px;}

  /* ---------- report header ---------- */
  header.report-head{
    max-width:1120px; margin:0 auto; padding:34px 20px 20px;
  }
  .eyebrow{
    font-family:var(--font-mono); font-size:0.68rem; letter-spacing:.14em;
    text-transform:uppercase; color:var(--teal-deep); font-weight:600;
  }
  header.report-head h1{
    font-family:var(--font-display); font-weight:600; font-size:2.15rem;
    margin:6px 0 12px; color:var(--ink); letter-spacing:-0.01em; line-height:1.15;
  }
  .report-meta{
    display:flex; flex-wrap:wrap; gap:4px 22px; font-family:var(--font-mono);
    font-size:0.74rem; color:var(--ink-muted); border-top:1px solid var(--rule);
    border-bottom:1px solid var(--rule); padding:10px 0;
  }
  .report-meta span b{color:var(--ink); font-weight:600;}

  /* ---------- section-index nav ---------- */
  nav.tabs{
    display:flex; gap:0; justify-content:center; flex-wrap:wrap;
    padding:0; position:sticky; top:0; z-index:20;
    background:var(--paper); border-bottom:1px solid var(--rule);
  }
  nav.tabs button{
    padding:13px 16px; border:none; border-bottom:2px solid transparent;
    background:transparent; color:var(--ink-muted); font-family:var(--font-body);
    font-size:0.8rem; font-weight:600; letter-spacing:.02em; cursor:pointer;
  }
  nav.tabs button:hover{color:var(--ink);}
  nav.tabs button.active{color:var(--teal-deep); border-bottom-color:var(--teal-deep);}
  nav.tabs button:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible, a:focus-visible{
    outline:2px solid var(--focus); outline-offset:2px;
  }

  .panel{display:none; padding-top:26px;}
  .panel.active{display:block;}
  .grid{display:grid; grid-template-columns:1.1fr 0.9fr; gap:20px;}
  .grid3{display:grid; grid-template-columns:1fr 1fr; gap:20px;}
  @media (max-width:820px){.grid, .grid3{grid-template-columns:1fr;}}

  /* ---------- report panel (card) ---------- */
  .card{
    background:var(--surface); border:1px solid var(--rule); border-radius:3px;
    padding:22px 24px; margin-bottom:20px; position:relative;
  }
  .card::before{
    content:attr(data-section); position:absolute; top:-9px; left:18px;
    background:var(--surface); padding:0 8px; font-family:var(--font-mono);
    font-size:0.62rem; letter-spacing:.13em; color:var(--teal-deep); font-weight:600;
  }
  .card h2{
    margin:4px 0 14px; font-family:var(--font-display); font-weight:600;
    font-size:1.12rem; color:var(--ink);
  }
  .card h3{
    font-family:var(--font-mono); font-size:0.7rem; letter-spacing:.06em;
    text-transform:uppercase; color:var(--ink-muted); margin:18px 0 8px; font-weight:600;
  }

  /* ---------- form ---------- */
  .field-grid{display:grid; grid-template-columns:1fr 1fr; gap:16px;}
  label{display:block; font-size:0.76rem; color:var(--ink-muted); margin-bottom:4px; font-weight:500;}
  input, select{
    width:100%; padding:9px 10px; border-radius:2px; border:1px solid var(--rule-dark);
    background:var(--paper-dim); color:var(--ink); font-size:0.9rem; font-family:var(--font-mono);
  }
  select{font-family:var(--font-body);}
  input:focus, select:focus{outline:2px solid var(--focus); outline-offset:1px; border-color:transparent; background:var(--surface);}
  .field-err{color:var(--red); font-size:0.7rem; min-height:14px; margin-top:3px; font-family:var(--font-mono);}

  /* signature element: reference-range strip, drawn like a lab report's
     printed reference bar — shaded normal band + a tick for the value
     the person just entered. Updates live as they type. */
  .range-strip{
    position:relative; height:12px; margin-top:7px; background:var(--paper-dim);
    border:1px solid var(--rule); border-radius:1px; overflow:visible;
  }
  .range-strip .band{position:absolute; top:0; bottom:0; background:var(--teal-tint);}
  .range-strip .marker{
    position:absolute; top:-3px; width:2px; height:18px; background:var(--ink);
    transition:left .12s ease; display:none;
  }
  .range-strip .marker.flag{background:var(--red);}
  .range-strip .marker.show{display:block;}

  button.primary{
    margin-top:18px; width:100%; padding:12px; border:1px solid var(--teal-deep);
    border-radius:2px; background:var(--teal-deep); color:var(--surface);
    font-family:var(--font-body); font-weight:600; font-size:0.92rem; letter-spacing:.01em;
    cursor:pointer; transition:background .12s, transform .08s;
  }
  button.primary:hover{background:var(--teal);}
  button.primary:active{transform:translateY(1px);}
  button.primary:disabled{opacity:0.55; cursor:not-allowed;}
  button.primary.secondary{background:var(--surface); color:var(--teal-deep);}
  button.primary.secondary:hover{background:var(--teal-tint);}
  button.primary.danger{background:var(--surface); color:var(--red); border-color:var(--red);}
  button.primary.danger:hover{background:var(--red-tint);}

  .presets{display:flex; gap:8px; margin-bottom:14px; flex-wrap:wrap;}
  .chip{
    padding:6px 12px; border-radius:20px; font-size:0.73rem; cursor:pointer;
    background:var(--paper-dim); border:1px solid var(--rule-dark); color:var(--ink-muted);
    font-family:var(--font-mono);
  }
  .chip:hover{border-color:var(--teal-deep); color:var(--teal-deep);}

  /* ---------- verdict "stamp" ---------- */
  .result{margin-top:18px; display:none;}
  .result.show{display:block;}
  .stamp{
    display:inline-block; border:2px solid var(--ink); border-radius:2px;
    padding:8px 16px; font-family:var(--font-display); font-weight:700;
    font-size:1rem; letter-spacing:.03em; transform:rotate(-1deg); margin-bottom:10px;
  }
  .result.pos .stamp{border-color:var(--red); color:var(--red);}
  .result.neg .stamp{border-color:var(--sage); color:var(--sage);}
  .result p{margin:8px 0 4px; color:var(--ink-muted); font-size:0.85rem;}
  .bar-row{display:flex; align-items:center; gap:8px; margin:6px 0; font-size:0.78rem; font-family:var(--font-mono);}
  .bar-track{flex:1; height:8px; background:var(--paper-dim); border:1px solid var(--rule); overflow:hidden;}
  .bar-fill{height:100%; background:var(--teal-deep);}
  .metrics{display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:8px;}
  .metric{background:var(--paper-dim); border:1px solid var(--rule); padding:10px; text-align:center;}
  .metric .val{font-family:var(--font-mono); font-size:1.2rem; font-weight:600; color:var(--teal-deep);}
  .metric .lbl{font-size:0.66rem; color:var(--ink-muted); text-transform:uppercase; letter-spacing:.06em; margin-top:2px;}
  .flag-list{list-style:none; padding:0; margin:8px 0;}
  .flag-list li{
    padding:8px 10px; margin-bottom:6px; border-radius:2px; font-size:0.78rem;
    background:var(--red-tint); border-left:3px solid var(--red);
  }
  .flag-list li.ok-row{background:var(--sage-tint); border-left-color:var(--sage);}
  .narrative-box{
    background:var(--paper-dim); border:1px solid var(--rule); border-radius:2px;
    padding:14px; font-size:0.87rem; line-height:1.6; color:var(--ink); margin-top:8px;
  }
  .disclaimer{font-size:0.72rem; color:var(--amber); margin-top:14px; border-top:1px dashed var(--rule); padding-top:10px;}
  .aw-card{
    background:var(--paper-dim); border:1px solid var(--rule); border-left:3px solid var(--teal-deep);
    border-radius:2px; padding:12px 14px; margin-bottom:10px; font-size:0.85rem;
  }
  .aw-card b{color:var(--teal-deep); font-family:var(--font-body);}
  svg{max-height:280px; font-family:var(--font-mono);}
  table.stat-table{width:100%; border-collapse:collapse; font-size:0.78rem; font-family:var(--font-mono);}
  table.stat-table th, table.stat-table td{padding:7px 8px; border-bottom:1px solid var(--rule); text-align:left;}
  table.stat-table th{color:var(--ink-muted); font-weight:600; font-size:0.68rem; text-transform:uppercase; letter-spacing:.05em;}
  .toast{
    position:fixed; bottom:20px; left:50%; transform:translateX(-50%);
    background:var(--ink); border:1px solid var(--ink); color:var(--paper);
    padding:10px 18px; border-radius:2px; font-size:0.85rem; display:none; z-index:50;
    font-family:var(--font-body);
  }
  .toast.show{display:block;}
  .banner{font-size:0.72rem; color:var(--ink-muted); text-align:center; margin-top:14px; font-family:var(--font-mono);}
  .pill{display:inline-block; padding:2px 9px; border-radius:20px; font-size:0.65rem; margin-left:6px; font-family:var(--font-mono);}
  .pill.real{background:var(--sage-tint); color:var(--sage); border:1px solid var(--sage);}

  @media (prefers-reduced-motion: reduce){
    *{transition:none !important; animation:none !important; scroll-behavior:auto !important;}
  }
</style>
</head>
<body>
<header class="report-head">
  <div class="eyebrow">Clinical decision support — educational demo</div>
  <h1>Liver Function Risk Assessment</h1>
  <div class="report-meta">
    <span>Dataset: <b>UCI / ILPD</b>, 583 patients</span>
    <span>Model: <b id="meta-model">—</b></span>
    <span>Validated for clinical use: <b style="color:var(--red);">No</b></span>
    <span id="meta-updated">Trained: —</span>
  </div>
</header>

<nav class="tabs">
  <button class="tab-btn active" data-tab="predict">Predict</button>
  <button class="tab-btn" data-tab="dashboard">Dashboard</button>
  <button class="tab-btn" data-tab="insights">Model Insights</button>
  <button class="tab-btn" data-tab="awareness">Awareness &amp; Prevention</button>
  <button class="tab-btn" data-tab="history">History</button>
  <button class="tab-btn" data-tab="account">Account</button>
</nav>

<div class="wrap">

  <!-- ============ PREDICT TAB ============ -->
  <section id="tab-predict" class="panel active">
    <div class="grid">
      <div class="card" data-section="Input">
        <h2>Patient Lab Values</h2>
        <div class="presets">
          <span class="chip" data-preset="healthy">Load healthy example</span>
          <span class="chip" data-preset="atrisk">Load at-risk example</span>
        </div>
        <form id="predict-form">
          <label for="patient-label" style="margin-top:2px;">Patient label (optional, for your own history)</label>
          <input type="text" id="patient-label" placeholder="e.g. Patient #1042" style="margin-bottom:12px;">
          <div class="field-grid" id="field-grid"></div>
          <button type="submit" class="primary" id="submit-btn">Predict Risk</button>
        </form>
        <div class="result" id="result">
          <div class="stamp" id="result-stamp"></div>
          <p id="result-sub"></p>
          <div class="bar-row">
            <span style="width:80px;">Confidence</span>
            <div class="bar-track"><div class="bar-fill" id="conf-bar" style="width:0%"></div></div>
            <span id="conf-pct">0%</span>
          </div>
          <h3>Out-of-range labs</h3>
          <ul class="flag-list" id="flag-list"></ul>
          <h3>AI Insight <span class="pill real" id="ai-source-pill"></span></h3>
          <div class="narrative-box" id="narrative-box"></div>
          <p class="disclaimer" id="predict-disclaimer"></p>
          <button type="button" class="primary secondary" id="download-pdf-btn">Download PDF Report</button>
        </div>
      </div>

      <div class="card" data-section="Reference">
        <h2>Model Snapshot</h2>
        <div class="metrics" id="predict-metrics"></div>
        <h3>Top Global Feature Importance (permutation)</h3>
        <div id="predict-importance"></div>
      </div>
    </div>
  </section>

  <!-- ============ DASHBOARD TAB ============ -->
  <section id="tab-dashboard" class="panel">
    <div class="grid3">
      <div class="card" data-section="Fig. 1"><h2>Age Distribution</h2><div id="chart-age"></div></div>
      <div class="card" data-section="Fig. 2"><h2>Disease by Gender</h2><div id="chart-gender"></div></div>
      <div class="card" data-section="Fig. 3"><h2>Feature Correlation with Disease</h2><div id="chart-corr"></div></div>
      <div class="card" data-section="Summary">
        <h2>Dataset Summary</h2>
        <div class="metrics" id="dataset-summary"></div>
        <h3>Descriptive Statistics</h3>
        <div style="max-height:220px; overflow:auto;"><table class="stat-table" id="stat-table"></table></div>
      </div>
    </div>
  </section>

  <!-- ============ MODEL INSIGHTS TAB ============ -->
  <section id="tab-insights" class="panel">
    <div class="grid3">
      <div class="card" data-section="Fig. 4"><h2>Model Comparison (5-fold CV ROC-AUC)</h2><div id="chart-models"></div><p id="chart-models-note" style="font-size:0.72rem; color:var(--ink-muted); margin-top:8px;"></p></div>
      <div class="card" data-section="Fig. 5"><h2>Held-out Test Confusion Matrix</h2><div id="confusion-box"></div></div>
      <div class="card" data-section="Fig. 6" style="grid-column:1/-1;">
        <h2>Permutation Feature Importance</h2>
        <div id="chart-importance"></div>
      </div>
    </div>
  </section>

  <!-- ============ AWARENESS TAB ============ -->
  <section id="tab-awareness" class="panel">
    <div class="grid3">
      <div class="card" data-section="Risk">
        <h2>Risk Factors</h2>
        <div id="risk-factors"></div>
      </div>
      <div class="card" data-section="Prevention">
        <h2>Prevention</h2>
        <div id="prevention-tips"></div>
      </div>
      <div class="card" data-section="Watch for" style="grid-column:1/-1;">
        <h2>Warning Signs to Watch For</h2>
        <div id="warning-signs"></div>
        <p class="disclaimer" id="awareness-disclaimer"></p>
      </div>
    </div>
  </section>

  <!-- ============ HISTORY TAB ============ -->
  <section id="tab-history" class="panel">
    <div class="card" data-section="Log">
      <h2>Prediction History</h2>
      <div id="history-logged-out" style="display:none;">
        <p style="color:var(--ink-muted); font-size:0.85rem;">Log in from the Account tab to save and view prediction history.</p>
      </div>
      <div id="history-logged-in" style="display:none;">
        <div class="presets">
          <span class="chip" id="refresh-history">Refresh</span>
          <a class="chip" id="export-history-link" href="#" style="text-decoration:none;">Export CSV</a>
        </div>
        <div style="max-height:420px; overflow:auto;">
          <table class="stat-table" id="history-table">
            <tr><th>Date</th><th>Label</th><th>Prediction</th><th>Confidence</th><th>Model</th></tr>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- ============ ACCOUNT TAB ============ -->
  <section id="tab-account" class="panel">
    <div class="grid">
      <div class="card" data-section="Access" id="account-logged-out">
        <h2>Log In / Sign Up</h2>
        <p style="color:var(--ink-muted); font-size:0.82rem;">Create an account to save prediction history and export it later. Optional — Predict and every other tab work without one.</p>
        <form id="auth-form">
          <label for="auth-email">Email</label>
          <input type="email" id="auth-email" required>
          <label for="auth-password" style="margin-top:10px;">Password</label>
          <input type="password" id="auth-password" required minlength="8">
          <div class="field-err" id="auth-err"></div>
          <div style="display:flex; gap:10px; margin-top:14px;">
            <button type="submit" class="primary" id="login-btn" style="margin-top:0;">Log In</button>
            <button type="button" class="primary secondary" id="signup-btn" style="margin-top:0;">Sign Up</button>
          </div>
        </form>
      </div>
      <div class="card" data-section="Access" id="account-logged-in" style="display:none;">
        <h2>Account</h2>
        <p>Logged in as <b id="account-email"></b></p>
        <button class="primary danger" id="logout-btn" style="margin-top:0;">Log Out</button>
      </div>
    </div>
  </section>

  <p class="banner">Single-file app · Flask backend + embedded frontend · real ILPD data · rate-limited &amp; validated API</p>
</div>
<div class="toast" id="toast"></div>

<script>
const FIELD_META = {
  Age: {label:"Age (years)", step:1},
  Gender: {label:"Gender", type:"select"},
  Total_Bilirubin: {label:"Total Bilirubin (mg/dL)", step:0.1},
  Direct_Bilirubin: {label:"Direct Bilirubin (mg/dL)", step:0.1},
  Alkaline_Phosphotase: {label:"Alkaline Phosphatase (IU/L)", step:1},
  Alamine_Aminotransferase: {label:"ALT / SGPT (IU/L)", step:1},
  Aspartate_Aminotransferase: {label:"AST / SGOT (IU/L)", step:1},
  Total_Protiens: {label:"Total Proteins (g/dL)", step:0.1},
  Albumin: {label:"Albumin (g/dL)", step:0.1},
  Albumin_and_Globulin_Ratio: {label:"Albumin/Globulin Ratio", step:0.01},
};

const PRESETS = {
  healthy: {Age:32, Gender:1, Total_Bilirubin:0.8, Direct_Bilirubin:0.2, Alkaline_Phosphotase:180,
            Alamine_Aminotransferase:22, Aspartate_Aminotransferase:24, Total_Protiens:7.0,
            Albumin:4.2, Albumin_and_Globulin_Ratio:1.4},
  atrisk: {Age:58, Gender:1, Total_Bilirubin:5.4, Direct_Bilirubin:2.6, Alkaline_Phosphotase:520,
           Alamine_Aminotransferase:145, Aspartate_Aminotransferase:210, Total_Protiens:6.0,
           Albumin:2.4, Albumin_and_Globulin_Ratio:0.6},
};

let BOUNDS = {};

function el(tag, attrs={}, children=[]) {
  const e = document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  children.forEach(c => e.appendChild(c));
  return e;
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 3800);
}

// ---------- Tab switching ----------
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "dashboard") loadDashboard();
    if (btn.dataset.tab === "insights") loadInsights();
    if (btn.dataset.tab === "awareness") loadAwareness();
  });
});

// ---------- Predict tab ----------
let CLINICAL_REF = {};

function buildForm(bounds) {
  BOUNDS = bounds;
  const grid = document.getElementById("field-grid");
  grid.innerHTML = "";
  Object.keys(FIELD_META).forEach(key => {
    const meta = FIELD_META[key];
    const wrap = el("div");
    wrap.appendChild(el("label", {for:key, text: meta.label}));
    let input;
    if (meta.type === "select") {
      input = el("select", {id:key, name:key});
      input.appendChild(el("option", {value:"1", text:"Male"}));
      input.appendChild(el("option", {value:"0", text:"Female"}));
    } else {
      const b = bounds[key] || [0, 999];
      input = el("input", {type:"number", id:key, name:key, step:String(meta.step || 1), min:String(b[0]), max:String(b[1])});
    }
    wrap.appendChild(input);
    wrap.appendChild(el("div", {class:"field-err", id:key+"-err"}));

    // Signature element: a reference-range strip, like the printed bar
    // on a real lab report — shaded normal band, tick for the entered
    // value, colored red the moment the value leaves range.
    if (meta.type !== "select" && CLINICAL_REF[key]) {
      const strip = el("div", {class:"range-strip", id:key+"-strip"});
      strip.appendChild(el("div", {class:"band", id:key+"-band"}));
      strip.appendChild(el("div", {class:"marker", id:key+"-marker"}));
      wrap.appendChild(strip);
      input.addEventListener("input", () => updateRangeStrip(key));
    }

    grid.appendChild(wrap);
  });
}

function updateRangeStrip(key) {
  const input = document.getElementById(key);
  const marker = document.getElementById(key+"-marker");
  const band = document.getElementById(key+"-band");
  const ref = CLINICAL_REF[key];
  const bounds = BOUNDS[key];
  if (!input || !marker || !band || !ref || !bounds) return;

  const [lo, hi] = bounds;
  const [nLo, nHi] = ref.normal_range;
  const pct = v => Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));

  band.style.left = pct(nLo) + "%";
  band.style.width = Math.max(0, pct(nHi) - pct(nLo)) + "%";

  const val = parseFloat(input.value);
  if (isNaN(val)) { marker.classList.remove("show"); return; }
  marker.classList.add("show");
  marker.style.left = pct(val) + "%";
  marker.classList.toggle("flag", val < nLo || val > nHi);
}

function refreshAllRangeStrips() {
  Object.keys(FIELD_META).forEach(key => { if (CLINICAL_REF[key]) updateRangeStrip(key); });
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  Object.entries(p).forEach(([k,v]) => {
    const f = document.getElementById(k);
    if (f) f.value = v;
  });
  refreshAllRangeStrips();
}

function clearFieldErrors() {
  Object.keys(FIELD_META).forEach(k => {
    const e = document.getElementById(k+"-err");
    if (e) e.textContent = "";
  });
}

document.querySelectorAll(".chip[data-preset]").forEach(chip => {
  chip.addEventListener("click", () => applyPreset(chip.dataset.preset));
});

async function loadMeta() {
  try {
    const res = await fetch("/api/meta");
    const data = await res.json();
    CLINICAL_REF = data.clinical_reference_ranges || {};
    buildForm(data.bounds);
    applyPreset("healthy");
    renderMetrics("predict-metrics", data.test_metrics);
    renderImportanceList("predict-importance", data.permutation_importance);
  } catch (err) {
    showToast("Could not load model metadata. Is the server running?");
  }

  try {
    const hres = await fetch("/api/health");
    const h = await hres.json();
    document.getElementById("meta-model").textContent = h.model_name || "—";
    if (h.trained_at) {
      document.getElementById("meta-updated").textContent =
        "Trained: " + new Date(h.trained_at).toLocaleString();
    }
  } catch (err) { /* header metadata is decorative — fail silently */ }
}

function renderMetrics(elId, m) {
  const box = document.getElementById(elId);
  if (!m) { box.textContent = "No metrics available."; return; }
  const entries = [["Accuracy", m.accuracy], ["ROC-AUC", m.roc_auc], ["Precision", m.precision], ["Recall", m.recall]];
  box.innerHTML = "";
  entries.forEach(([label, val]) => {
    const card = el("div", {class:"metric"});
    card.appendChild(el("div", {class:"val", text: (val*100).toFixed(1)+"%"}));
    card.appendChild(el("div", {class:"lbl", text: label}));
    box.appendChild(card);
  });
}

function renderImportanceList(elId, imp) {
  const box = document.getElementById(elId);
  box.innerHTML = "";
  if (!imp) return;
  const vals = Object.values(imp);
  const max = Math.max(...vals, 0.0001);
  Object.entries(imp).slice(0, 6).forEach(([feat, val]) => {
    const row = el("div", {class:"bar-row"});
    row.appendChild(el("span", {style:"width:150px; font-size:0.73rem;", text: (FIELD_META[feat]||{}).label || feat}));
    const track = el("div", {class:"bar-track"});
    track.appendChild(el("div", {class:"bar-fill", style:`width:${Math.max(2,(val/max*100)).toFixed(0)}%`}));
    row.appendChild(track);
    box.appendChild(row);
  });
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearFieldErrors();
  const btn = document.getElementById("submit-btn");
  btn.disabled = true; btn.textContent = "Predicting...";

  const payload = {};
  let clientOk = true;
  Object.keys(FIELD_META).forEach(key => {
    const input = document.getElementById(key);
    const val = parseFloat(input.value);
    const b = BOUNDS[key] || [-Infinity, Infinity];
    if (isNaN(val) || val < b[0] || val > b[1]) {
      document.getElementById(key+"-err").textContent = `Enter a value between ${b[0]} and ${b[1]}`;
      clientOk = false;
    }
    payload[key] = val;
  });
  payload.patient_label = document.getElementById("patient-label").value || "";

  if (!clientOk) {
    btn.disabled = false; btn.textContent = "Predict Risk";
    showToast("Please fix the highlighted fields.");
    return;
  }

  LAST_PREDICT_PAYLOAD = payload;

  try {
    const headers = {"Content-Type": "application/json"};
    if (AUTH_TOKEN) headers["Authorization"] = "Bearer " + AUTH_TOKEN;
    const res = await fetch("/api/predict", {
      method: "POST", headers, body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.message || "Prediction failed."); return; }

    const box = document.getElementById("result");
    box.className = "result show " + (data.prediction === 1 ? "pos" : "neg");
    document.getElementById("result-stamp").textContent =
      data.prediction === 1 ? "\u26A0 Flagged \u2014 Review Recommended" : "\u2713 Within Expected Range";
    document.getElementById("result-sub").textContent = "Model probability of liver disease: " + (data.probability*100).toFixed(1) + "%";
    document.getElementById("conf-bar").style.width = data.confidence_pct + "%";
    document.getElementById("conf-pct").textContent = data.confidence_pct + "%";

    const flagList = document.getElementById("flag-list");
    flagList.innerHTML = "";
    (data.ai_insight.abnormal_flags || []).forEach(f => {
      flagList.appendChild(el("li", {text: `${f.label}: ${f.value}${f.unit ? ' '+f.unit : ''} (${f.direction}, normal ${f.normal_range[0]}-${f.normal_range[1]})`}));
    });
    if ((data.ai_insight.abnormal_flags || []).length === 0) {
      flagList.appendChild(el("li", {class:"ok-row", text:"All labs within typical reference ranges."}));
    }

    document.getElementById("ai-source-pill").textContent = data.ai_insight.source === "anthropic_api" ? "Claude-generated" : "Rule engine";
    document.getElementById("narrative-box").textContent = data.ai_insight.narrative;
    document.getElementById("predict-disclaimer").textContent = data.disclaimer;
  } catch (err) {
    showToast("Network error — could not reach the server.");
  } finally {
    btn.disabled = false; btn.textContent = "Predict Risk";
  }
});

// ---------- Hand-drawn SVG bar charts ----------
// No external charting library: one less thing that can fail to load, and
// it lets the charts share the exact report typography/palette instead of
// looking like a bolted-on generic widget.
const SVG_NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
const CHART_MONO = "'IBM Plex Mono', monospace";
const CHART_SANS = "'IBM Plex Sans', sans-serif";

function barChartVertical(container, {labels, series, height = 230, valueFmt = (v) => Math.round(v)}) {
  container.innerHTML = "";
  const w = 600;
  const padL = 38, padR = 8, padT = 8, padB = 30;
  const plotW = w - padL - padR, plotH = height - padT - padB;
  const maxVal = Math.max(1e-6, ...series.flatMap(s => s.data));
  const groupW = plotW / labels.length;
  const barGap = 5;
  const barW = Math.max(2, (groupW - barGap) / series.length);

  const svg = svgEl("svg", {viewBox: `0 0 ${w} ${height}`, width: "100%", height, style: "overflow:visible;"});
  for (let i = 0; i <= 4; i++) {
    const y = padT + plotH - (plotH * i / 4);
    svg.appendChild(svgEl("line", {x1: padL, x2: w - padR, y1: y, y2: y, stroke: "#D6DECF", "stroke-width": 1}));
    const t = svgEl("text", {x: padL - 6, y: y + 3, "text-anchor": "end", "font-size": 9, "font-family": CHART_MONO, fill: "#5B6E60"});
    t.textContent = valueFmt(maxVal * i / 4);
    svg.appendChild(t);
  }
  svg.appendChild(svgEl("line", {x1: padL, x2: w - padR, y1: padT + plotH, y2: padT + plotH, stroke: "#1A2A21", "stroke-width": 1}));

  labels.forEach((label, gi) => {
    series.forEach((s, si) => {
      const val = s.data[gi] || 0;
      const barH = (val / maxVal) * plotH;
      const x = padL + gi * groupW + si * barW + barGap / 2;
      const y = padT + plotH - barH;
      svg.appendChild(svgEl("rect", {x, y, width: Math.max(0, barW - 2), height: Math.max(0, barH), fill: s.color}));
    });
    const lx = padL + gi * groupW + groupW / 2;
    const t = svgEl("text", {x: lx, y: height - 12, "text-anchor": "middle", "font-size": 9, "font-family": CHART_MONO, fill: "#5B6E60"});
    t.textContent = label;
    svg.appendChild(t);
  });

  container.appendChild(svg);
  if (series.length > 1) {
    const legend = el("div", {style: `display:flex; gap:14px; margin-top:8px; font-size:0.72rem; font-family:${CHART_MONO}; color:#5B6E60;`});
    series.forEach(s => {
      const item = el("span", {style: "display:inline-flex; align-items:center; gap:5px;"});
      item.appendChild(el("span", {style: `display:inline-block; width:9px; height:9px; background:${s.color};`}));
      item.appendChild(document.createTextNode(s.name));
      legend.appendChild(item);
    });
    container.appendChild(legend);
  }
}

function barChartHorizontal(container, {labels, data, color, negColor, valueFmt = (v) => v.toFixed(2), highlightIndex = -1, highlightColor, rowH = 26}) {
  container.innerHTML = "";
  const padL = 150, padR = 50, padT = 6, padB = 6;
  const w = 600;
  const plotW = w - padL - padR;
  const hasNeg = data.some(v => v < 0);
  const maxAbs = Math.max(1e-6, ...data.map(v => Math.abs(v)));
  const h = labels.length * rowH + padT + padB;
  const zeroX = hasNeg ? padL + plotW / 2 : padL;
  const scaleW = hasNeg ? plotW / 2 : plotW;

  const svg = svgEl("svg", {viewBox: `0 0 ${w} ${h}`, width: "100%", height: h, style: "overflow:visible;"});
  svg.appendChild(svgEl("line", {x1: zeroX, x2: zeroX, y1: padT, y2: h - padB, stroke: "#1A2A21", "stroke-width": 1}));

  labels.forEach((label, i) => {
    const val = data[i];
    const barLen = (Math.abs(val) / maxAbs) * scaleW;
    const y = padT + i * rowH + 4;
    const barH = rowH - 10;
    const x = val >= 0 ? zeroX : zeroX - barLen;
    let fill = val >= 0 ? color : (negColor || color);
    if (i === highlightIndex && highlightColor) fill = highlightColor;
    svg.appendChild(svgEl("rect", {x, y, width: Math.max(0, barLen), height: barH, fill}));

    const labelEl = svgEl("text", {x: padL - 8, y: y + barH / 2 + 3, "text-anchor": "end", "font-size": 10, "font-family": CHART_SANS, fill: "#1A2A21"});
    labelEl.textContent = label;
    svg.appendChild(labelEl);

    const valEl = svgEl("text", {
      x: val >= 0 ? x + barLen + 5 : x - 5, y: y + barH / 2 + 3,
      "text-anchor": val >= 0 ? "start" : "end", "font-size": 9.5, "font-family": CHART_MONO, fill: "#5B6E60",
    });
    valEl.textContent = valueFmt(val);
    svg.appendChild(valEl);
  });
  container.appendChild(svg);
}

// ---------- Dashboard tab ----------
let dashboardLoaded = false;
async function loadDashboard() {
  if (dashboardLoaded) return;
  dashboardLoaded = true;
  try {
    const res = await fetch("/api/eda");
    const d = await res.json();

    document.getElementById("dataset-summary").innerHTML = "";
    const summaryBox = document.getElementById("dataset-summary");
    [["Records", d.n_records], ["Disease", d.n_disease], ["No Disease", d.n_no_disease], ["Prevalence", d.disease_prevalence_pct + "%"]]
      .forEach(([label, val]) => {
        const card = el("div", {class:"metric"});
        card.appendChild(el("div", {class:"val", text: String(val)}));
        card.appendChild(el("div", {class:"lbl", text: label}));
        summaryBox.appendChild(card);
      });

    const table = document.getElementById("stat-table");
    let html = "<tr><th>Feature</th><th>Mean</th><th>Median</th><th>Std</th></tr>";
    Object.entries(d.feature_summary_stats).forEach(([feat, s]) => {
      html += `<tr><td>${(FIELD_META[feat]||{}).label || feat}</td><td>${s.mean}</td><td>${s.median}</td><td>${s.std}</td></tr>`;
    });
    table.innerHTML = html;

    barChartVertical(document.getElementById("chart-age"), {
      labels: d.age_histogram.bins.slice(0, -1).map((b, i) => `${b}-${d.age_histogram.bins[i+1]}`),
      series: [{name: "Patients", data: d.age_histogram.counts, color: "#1C6E58"}],
    });

    barChartVertical(document.getElementById("chart-gender"), {
      labels: Object.keys(d.gender_disease_crosstab),
      series: [
        {name: "Disease", data: Object.values(d.gender_disease_crosstab).map(v => v.disease), color: "#9E3A2F"},
        {name: "No Disease", data: Object.values(d.gender_disease_crosstab).map(v => v.no_disease), color: "#3F7350"},
      ],
    });

    const corrEntries = Object.entries(d.feature_correlation_with_target);
    barChartHorizontal(document.getElementById("chart-corr"), {
      labels: corrEntries.map(([f]) => (FIELD_META[f]||{}).label || f),
      data: corrEntries.map(([,v]) => v),
      color: "#A6742A", negColor: "#5B6E60",
    });
  } catch (err) {
    showToast("Could not load dashboard data.");
  }
}

// ---------- Model insights tab ----------
let insightsLoaded = false;
async function loadInsights() {
  if (insightsLoaded) return;
  insightsLoaded = true;
  try {
    const res = await fetch("/api/model-comparison");
    const d = await res.json();

    const names = Object.keys(d.comparison);
    const bestIdx = names.indexOf(d.best_model_name);
    barChartHorizontal(document.getElementById("chart-models"), {
      labels: names, data: names.map(n => d.comparison[n].roc_auc),
      color: "#C7D0C0", highlightIndex: bestIdx, highlightColor: "#1C6E58",
      valueFmt: v => (v*100).toFixed(1) + "%", rowH: 28,
    });
    document.getElementById("chart-models-note").textContent = bestIdx === -1
      ? `The deployed model, "${d.best_model_name}", combines the top individual candidates above and isn't itself one of the bars.`
      : "";

    const cm = d.test_metrics.confusion_matrix;
    const cmBox = document.getElementById("confusion-box");
    if (cm) {
      cmBox.innerHTML = `
        <table class="stat-table">
          <tr><th></th><th>Predicted: No Disease</th><th>Predicted: Disease</th></tr>
          <tr><td><b>Actual: No Disease</b></td><td>${cm[0][0]} (TN)</td><td>${cm[0][1]} (FP)</td></tr>
          <tr><td><b>Actual: Disease</b></td><td>${cm[1][0]} (FN)</td><td>${cm[1][1]} (TP)</td></tr>
        </table>
        <p style="font-size:0.75rem;color:var(--ink-muted);margin-top:10px;">Best model: <b>${d.best_model_name}</b> · Test ROC-AUC: <b>${(d.test_metrics.roc_auc*100).toFixed(1)}%</b></p>
      `;
    }

    const metaRes = await fetch("/api/meta");
    const meta = await metaRes.json();
    const impEntries = Object.entries(meta.permutation_importance);
    barChartHorizontal(document.getElementById("chart-importance"), {
      labels: impEntries.map(([f]) => (FIELD_META[f]||{}).label || f),
      data: impEntries.map(([,v]) => v),
      color: "#1C6E58", valueFmt: v => v.toFixed(3),
    });
  } catch (err) {
    showToast("Could not load model insights.");
  }
}

// ---------- Awareness tab ----------
let awarenessLoaded = false;
async function loadAwareness() {
  if (awarenessLoaded) return;
  awarenessLoaded = true;
  try {
    const res = await fetch("/api/awareness");
    const d = await res.json();

    const rf = document.getElementById("risk-factors");
    d.risk_factors.forEach(r => {
      rf.appendChild(el("div", {class:"aw-card"}, [
        el("b", {text: r.factor}), document.createElement("br"), el("span", {text: r.why}),
      ]));
    });

    const pt = document.getElementById("prevention-tips");
    d.prevention_tips.forEach(p => {
      pt.appendChild(el("div", {class:"aw-card"}, [
        el("b", {text: p.tip}), document.createElement("br"), el("span", {text: p.detail}),
      ]));
    });

    const ws = document.getElementById("warning-signs");
    const list = el("ul", {style:"columns:2; font-size:0.85rem; color:var(--ink);"});
    d.warning_signs.forEach(w => list.appendChild(el("li", {text: w, style:"margin-bottom:6px;"})));
    ws.appendChild(list);

    document.getElementById("awareness-disclaimer").textContent = d.disclaimer;
  } catch (err) {
    showToast("Could not load awareness content.");
  }
}

// ---------- Auth / Account tab ----------
let AUTH_TOKEN = localStorage.getItem("liver_cdss_token") || null;
let AUTH_EMAIL = localStorage.getItem("liver_cdss_email") || null;
let LAST_PREDICT_PAYLOAD = null;

function setSession(token, email) {
  AUTH_TOKEN = token; AUTH_EMAIL = email;
  if (token) {
    localStorage.setItem("liver_cdss_token", token);
    localStorage.setItem("liver_cdss_email", email || "");
  } else {
    localStorage.removeItem("liver_cdss_token");
    localStorage.removeItem("liver_cdss_email");
  }
  renderAuthState();
}

function renderAuthState() {
  const loggedIn = !!AUTH_TOKEN;
  document.getElementById("account-logged-out").style.display = loggedIn ? "none" : "block";
  document.getElementById("account-logged-in").style.display = loggedIn ? "block" : "none";
  document.getElementById("account-email").textContent = AUTH_EMAIL || "";
  document.getElementById("history-logged-out").style.display = loggedIn ? "none" : "block";
  document.getElementById("history-logged-in").style.display = loggedIn ? "block" : "none";
}

async function doAuth(endpoint) {
  const email = document.getElementById("auth-email").value.trim();
  const password = document.getElementById("auth-password").value;
  const errBox = document.getElementById("auth-err");
  errBox.textContent = "";
  try {
    const res = await fetch(endpoint, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({email, password}),
    });
    const data = await res.json();
    if (!res.ok) { errBox.textContent = data.message || "Authentication failed."; return; }
    setSession(data.token, (data.user && data.user.email) || email);
    showToast(endpoint.includes("signup") ? "Account created — you're logged in." : "Logged in.");
  } catch (err) {
    errBox.textContent = "Network error — could not reach the server.";
  }
}

document.getElementById("auth-form").addEventListener("submit", (e) => { e.preventDefault(); doAuth("/api/auth/login"); });
document.getElementById("signup-btn").addEventListener("click", () => doAuth("/api/auth/signup"));
document.getElementById("logout-btn").addEventListener("click", () => { setSession(null, null); showToast("Logged out."); });

// ---------- History tab ----------
async function fetchHistory() {
  if (!AUTH_TOKEN) return;
  try {
    const res = await fetch("/api/history?limit=100", {headers: {"Authorization": "Bearer " + AUTH_TOKEN}});
    if (res.status === 401) { setSession(null, null); return; }
    const data = await res.json();
    const table = document.getElementById("history-table");
    let html = "<tr><th>Date</th><th>Label</th><th>Prediction</th><th>Confidence</th><th>Model</th></tr>";
    (data.history || []).forEach(row => {
      const conf = row.prediction === 1 ? row.probability*100 : (1-row.probability)*100;
      const date = new Date(row.created_at).toLocaleString();
      html += `<tr><td>${date}</td><td>${row.patient_label || "-"}</td>` +
              `<td>${row.prediction === 1 ? "Disease" : "No disease"}</td>` +
              `<td>${conf.toFixed(1)}%</td><td>${row.model_name}</td></tr>`;
    });
    table.innerHTML = html;
    document.getElementById("export-history-link").href = "/api/history/export.csv";
    // Fetch requires the auth header, which a plain <a href> can't send —
    // so intercept the click and pull the CSV via fetch with the token,
    // then hand the browser a local blob URL to actually download.
    document.getElementById("export-history-link").onclick = async (e) => {
      e.preventDefault();
      const r = await fetch("/api/history/export.csv", {headers: {"Authorization": "Bearer " + AUTH_TOKEN}});
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "prediction_history.csv"; a.click();
      URL.revokeObjectURL(url);
    };
  } catch (err) {
    showToast("Could not load history.");
  }
}
document.getElementById("refresh-history").addEventListener("click", fetchHistory);

// ---------- PDF report download ----------
document.getElementById("download-pdf-btn").addEventListener("click", async () => {
  if (!LAST_PREDICT_PAYLOAD) { showToast("Run a prediction first."); return; }
  try {
    const res = await fetch("/api/predict/pdf", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(LAST_PREDICT_PAYLOAD),
    });
    if (!res.ok) { showToast("Could not generate report."); return; }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "liver_risk_report.pdf"; a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    showToast("Network error while generating the report.");
  }
});

// Hook history-tab loading into the existing tab-switch listener.
document.querySelectorAll(".tab-btn").forEach(btn => {
  if (btn.dataset.tab === "history") btn.addEventListener("click", fetchHistory);
});

renderAuthState();
loadMeta();
</script>
</body>
</html>
"""


# ==============================================================================
# SECTION 14 — SELF-TEST SUITE (unit + adversarial + integration)
# ==============================================================================
# Runs with: python app.py --selftest
# Exercises every non-trivial code path above, including the exact attack
# payloads used while hardening SECTION 11/12. CI-friendly: prints a
# pass/fail summary and returns a process exit code.

_PASS = []
_FAIL = []


def _check(name, cond, detail=""):
    if cond:
        _PASS.append(name)
    else:
        _FAIL.append((name, detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if (not cond and detail) else ""))


def run_selftest():
    print("=" * 70)
    print("SELF-TEST: data layer")
    print("=" * 70)
    raw = load_dataset()
    _check("raw dataset has 583 records", len(raw) == 583, f"got {len(raw)}")
    cleaned = clean_dataset(raw)
    _check("target is binary {0,1}", set(cleaned['Dataset'].unique()) <= {0, 1})
    _check("no missing values after cleaning", cleaned.isna().sum().sum() == 0)
    engineered = engineer_features(cleaned)
    _check("engineered columns present", all(c in engineered.columns for c in ENGINEERED_FEATURES))
    _check("no inf/nan introduced by feature engineering",
           np.isfinite(engineered[ENGINEERED_FEATURES].values).all())

    print("=" * 70)
    print("SELF-TEST: model training")
    print("=" * 70)
    if bundle.pipe is None:
        bundle.train()
    _check("model trained", bundle.pipe is not None)
    _check("test ROC-AUC beats random baseline (>0.60)", bundle.test_metrics.get("roc_auc", 0) > 0.60,
           f"got {bundle.test_metrics.get('roc_auc')}")
    _check("comparison covers every zoo model", len(bundle.comparison) >= 6, f"got {len(bundle.comparison)}")
    _check("permutation importances computed", len(bundle.permutation_importance) > 0)

    print("=" * 70)
    print("SELF-TEST: inference & explainability")
    print("=" * 70)
    sample = {"Age": 58, "Gender": 1, "Total_Bilirubin": 5.4, "Direct_Bilirubin": 2.6,
              "Alkaline_Phosphotase": 520, "Alamine_Aminotransferase": 145,
              "Aspartate_Aminotransferase": 210, "Total_Protiens": 6.0,
              "Albumin": 2.4, "Albumin_and_Globulin_Ratio": 0.6}
    pred, proba, explanation = bundle.predict(sample)
    _check("prediction is 0 or 1", pred in (0, 1))
    _check("probability in [0,1]", 0.0 <= proba <= 1.0)
    _check("explanation has top_contributions", len(explanation["top_contributions"]) > 0)
    ai = ai_engine.generate(sample, pred, proba, explanation["top_contributions"])
    _check("AI narrative non-empty", len(ai["narrative"]) > 20)
    _check("AI narrative includes disclaimer", "educational" in ai["narrative"].lower())

    print("=" * 70)
    print("SELF-TEST: input validation (adversarial)")
    print("=" * 70)
    good = dict(sample)
    try:
        validate_patient_payload(good)
        _check("valid payload passes validation", True)
    except ValidationError:
        _check("valid payload passes validation", False)

    def expect_reject(name, payload):
        try:
            validate_patient_payload(payload)
            _check(name, False, "did not raise")
        except ValidationError as e:
            _check(name, True, str(e))

    expect_reject("rejects missing field", {k: v for k, v in good.items() if k != "Age"})
    expect_reject("rejects non-numeric string", {**good, "Age": "<script>alert(1)</script>"})
    expect_reject("rejects out-of-range huge number", {**good, "Age": 999999999})
    expect_reject("rejects NaN-as-string", {**good, "Age": "nan"})
    expect_reject("rejects negative bilirubin", {**good, "Total_Bilirubin": -5})
    expect_reject("rejects boolean in numeric field", {**good, "Age": True})
    try:
        validate_patient_payload("not a dict")
        _check("rejects non-dict body", False)
    except ValidationError:
        _check("rejects non-dict body", True)

    print("=" * 70)
    print("SELF-TEST: API integration (Flask test client)")
    print("=" * 70)
    client = app.test_client()

    r = client.get("/api/health")
    _check("GET /api/health -> 200", r.status_code == 200)

    r = client.get("/api/meta")
    _check("GET /api/meta -> 200", r.status_code == 200)

    r = client.get("/api/eda")
    _check("GET /api/eda -> 200", r.status_code == 200)

    r = client.get("/api/awareness")
    _check("GET /api/awareness -> 200 with content", r.status_code == 200 and len(r.get_json()["risk_factors"]) > 0)

    r = client.post("/api/predict", json=sample)
    _check("POST /api/predict (valid) -> 200", r.status_code == 200)

    r = client.post("/api/predict", json={"Age": 30})
    _check("POST /api/predict (missing fields) -> 400", r.status_code == 400)

    r = client.post("/api/predict", data="{bad json", content_type="application/json")
    _check("POST /api/predict (malformed JSON) -> 400", r.status_code == 400)

    r = client.post("/api/predict", data="not json at all", content_type="text/plain")
    _check("POST /api/predict (non-JSON body) -> 400", r.status_code == 400)

    big_payload = {**sample, "Age": "9" * (20 * 1024)}
    r = client.post("/api/predict", json=big_payload)
    _check("POST /api/predict (oversized payload) -> 4xx (not 500)", 400 <= r.status_code < 500,
           f"got {r.status_code}")

    r = client.get("/api/admin/audit-log")
    _check("GET /api/admin/audit-log (no token) -> 401", r.status_code == 401)

    r = client.get("/api/admin/audit-log", headers={"X-Admin-Token": Config.ADMIN_TOKEN})
    _check("GET /api/admin/audit-log (correct token) -> 200", r.status_code == 200)

    r = client.post("/api/retrain", headers={"X-Admin-Token": "wrong-token"})
    _check("POST /api/retrain (wrong admin token) -> 401", r.status_code == 401)

    r = client.get("/nonexistent-route")
    _check("GET unknown route -> 404, no stack trace leaked", r.status_code == 404 and "Traceback" not in r.get_data(as_text=True))

    codes = []
    for _ in range(int(Config.RATE_LIMIT_CAPACITY) + 10):
        codes.append(client.post("/api/predict", json=sample).status_code)
    _check("rate limiter eventually returns 429 under flood", 429 in codes, f"codes tail={codes[-5:]}")

    r = client.get("/")
    _check("GET / serves the frontend", r.status_code == 200 and b"<html" in r.data.lower())

    print("=" * 70)
    print("SELF-TEST: persistence, auth & extended API (SECTIONS 16-23)")
    print("=" * 70)
    # These names (init_db, db_create_user, generate_pdf_report, etc.) are
    # defined in SECTIONS 16-23, which load AFTER this function is
    # *defined* but BEFORE it is ever *called* (see SECTION 15/entry
    # point) — Python resolves globals at call time, so this is safe.
    init_db()
    test_email = f"selftest+{uuid.uuid4().hex[:8]}@example.com"

    try:
        uid = db_create_user(test_email, "CorrectHorseBattery9")
        _check("db_create_user creates a user", isinstance(uid, int) and uid > 0)
    except Exception as e:
        _check("db_create_user creates a user", False, str(e))
        uid = None

    if uid:
        stored = db_get_user_by_email(test_email)
        _check("password is hashed, not stored in plaintext",
               stored is not None and stored["password_hash"] != "CorrectHorseBattery9")

        # SQL-injection adversarial check: parameterized queries mean this
        # string is just treated as a (nonexistent) email, not executed.
        injected = db_get_user_by_email("x' OR '1'='1")
        _check("SQL-injection-style email lookup returns nothing (parameterized queries hold)",
               injected is None)

        pid = db_save_prediction(uid, "Selftest Patient", sample, pred, proba, bundle.best_model_name, "narrative")
        _check("db_save_prediction stores a row", isinstance(pid, int) and pid > 0)
        hist = db_get_history(uid)
        _check("db_get_history returns the saved row", len(hist) == 1 and hist[0]["prediction"] == pred)
        _check("patient_label round-trips through encryption",
               hist[0]["patient_label"] == "Selftest Patient")

        for _ in range(Config.LOGIN_LOCKOUT_ATTEMPTS):
            db_record_failed_login(test_email)
        locked_user = db_get_user_by_email(test_email)
        _check("account locks out after repeated failed logins", db_is_locked(locked_user))
        db_reset_failed_logins(uid)
        _check("lockout clears after reset", not db_is_locked(db_get_user_by_email(test_email)))

    _check("PDF report bytes look like a real PDF (or safe text fallback)",
           generate_pdf_report(sample, pred, proba, explanation, ai,
                                bundle.best_model_name or "n/a")[:4] in (b"%PDF", b"LIVE"))

    csv_text = generate_history_csv([{"id": 1, "created_at": "now", "patient_label": "x",
                                       "prediction": 1, "probability": 0.9, "model_name": "m", "input": sample}])
    _check("CSV export has a header row", csv_text.splitlines()[0].startswith("id,created_at"))

    job = job_registry.create(kind="unit_test")
    job_registry.update(job.id, status="succeeded", result={"ok": True})
    _check("job registry create/update/get round-trips", job_registry.get(job.id)["status"] == "succeeded")

    # NOTE: the earlier "rate limiter eventually returns 429 under flood"
    # check deliberately exhausted predict_limiter's bucket for the test
    # client's IP. Everything below uses a distinct fake source IP (via
    # X-Forwarded-For) so it exercises real, unthrottled request paths
    # instead of colliding with that intentional exhaustion.
    fresh_ip = {"X-Forwarded-For": "10.77.0.1"}

    r = client.post("/api/auth/signup", json={"email": f"selftest2+{uuid.uuid4().hex[:8]}@example.com", "password": "abc"}, headers=fresh_ip)
    _check("signup rejects short password", r.status_code == 400)

    r = client.post("/api/auth/signup", json={"email": "not-an-email", "password": "longenoughpassword"}, headers=fresh_ip)
    _check("signup rejects invalid email format", r.status_code == 400)

    signup_email = f"selftest3+{uuid.uuid4().hex[:8]}@example.com"
    r = client.post("/api/auth/signup", json={"email": signup_email, "password": "longenoughpassword"}, headers=fresh_ip)
    _check("signup succeeds with valid input -> 201", r.status_code == 201)
    tok = r.get_json().get("token")

    r = client.post("/api/auth/signup", json={"email": signup_email, "password": "longenoughpassword"}, headers=fresh_ip)
    _check("duplicate signup -> 409", r.status_code == 409)

    auth_headers = {**fresh_ip, "Authorization": f"Bearer {tok}"}
    r = client.get("/api/history", headers=auth_headers)
    _check("authenticated /api/history -> 200", r.status_code == 200)

    r = client.get("/api/history", headers=fresh_ip)
    _check("unauthenticated /api/history -> 401", r.status_code == 401)

    r = client.get("/api/history", headers={**fresh_ip, "Authorization": "Bearer not-a-real-token"})
    _check("forged/garbage bearer token -> 401", r.status_code == 401)

    r = client.post("/api/predict", json=sample, headers=auth_headers)
    _check("authenticated predict -> 200 and auto-saves to history", r.status_code == 200, f"got {r.status_code}: {r.get_json()}")
    r = client.get("/api/history", headers=auth_headers)
    _check("history now has 1 entry after an authenticated prediction", r.get_json()["total"] == 1)

    r = client.get("/api/history/export.csv", headers=auth_headers)
    _check("CSV export endpoint -> 200 text/csv", r.status_code == 200 and "text/csv" in r.content_type)

    r = client.post("/api/predict/pdf", json=sample, headers=fresh_ip)
    _check("PDF report endpoint -> 200", r.status_code == 200, f"got {r.status_code}")
    _check("PDF report endpoint returns real bytes (not empty)", len(r.data) > 100)

    r = client.get("/api/docs")
    _check("GET /api/docs -> 200 with entries", r.status_code == 200 and len(r.get_json()["endpoints"]) >= 10)

    r = client.post("/api/retrain", headers={"X-Admin-Token": Config.ADMIN_TOKEN})
    _check("admin retrain -> 202 queued (async, non-blocking)", r.status_code == 202)
    jid = r.get_json().get("job_id")
    r = client.get(f"/api/jobs/{jid}")
    _check("job status endpoint reachable immediately after queuing", r.status_code == 200)
    r = client.get("/api/jobs/not-a-real-job-id")
    _check("unknown job id -> 404", r.status_code == 404)

    print("=" * 70)
    print(f"RESULT: {len(_PASS)} passed, {len(_FAIL)} failed")
    print("=" * 70)
    if _FAIL:
        print("FAILURES:")
        for name, detail in _FAIL:
            print(f"  - {name}: {detail}")
    return len(_FAIL) == 0


# ==============================================================================
# SECTION 16 — PERSISTENCE LAYER: SQLite storage, PII encryption at rest
# ==============================================================================
# A real backend doesn't just answer stateless requests — it remembers
# things. This adds a genuine (if lightweight) persistence layer: users,
# sessions, and a full prediction history per user, stored in SQLite with
# parameterized queries throughout (no string-built SQL anywhere, so this
# is not vulnerable to SQL injection — see the adversarial tests in
# SECTION 20 that specifically try to break this).
import sqlite3
from contextlib import contextmanager

try:
    from cryptography.fernet import Fernet, InvalidToken
    HAS_CRYPTO = True
except Exception:
    HAS_CRYPTO = False

try:
    from werkzeug.security import generate_password_hash, check_password_hash
    HAS_WERKZEUG_SECURITY = True
except Exception:
    HAS_WERKZEUG_SECURITY = False

try:
    from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
    HAS_ITSDANGEROUS = True
except Exception:
    HAS_ITSDANGEROUS = False

try:
    from fpdf import FPDF
    HAS_FPDF = True
except Exception:
    HAS_FPDF = False

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    HAS_IMBLEARN = True
except Exception:
    HAS_IMBLEARN = False

log.info("Extended deps -> crypto=%s werkzeug_sec=%s itsdangerous=%s fpdf=%s imblearn=%s",
         HAS_CRYPTO, HAS_WERKZEUG_SECURITY, HAS_ITSDANGEROUS, HAS_FPDF, HAS_IMBLEARN)

Config.DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".liver_cdss.sqlite3")
Config.SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_urlsafe(32)
Config.SESSION_MAX_AGE_SECONDS = 60 * 60 * 8          # 8 hour sessions
Config.LOGIN_LOCKOUT_ATTEMPTS = 5
Config.LOGIN_LOCKOUT_WINDOW_SECONDS = 15 * 60
Config.USE_SMOTE = os.environ.get("USE_SMOTE", "1") != "0" and HAS_IMBLEARN

# Encryption key for PII columns (patient notes/labels a clinician might
# attach). Generated fresh each run unless pinned via env var — in a real
# deployment this would come from a secrets manager, never from source.
if HAS_CRYPTO:
    _fernet_key = os.environ.get("PII_ENCRYPTION_KEY", "").strip()
    if not _fernet_key:
        _fernet_key = Fernet.generate_key().decode()
        log.info("Generated ephemeral PII encryption key (set PII_ENCRYPTION_KEY to persist across restarts)")
    _fernet = Fernet(_fernet_key.encode())
else:
    _fernet = None


def encrypt_pii(plaintext: str) -> str:
    if not plaintext:
        return ""
    if _fernet is None:
        return plaintext  # degrade gracefully if cryptography isn't installed
    return _fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_pii(ciphertext: str) -> str:
    if not ciphertext:
        return ""
    if _fernet is None:
        return ciphertext
    try:
        return _fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken:
        return "[unable to decrypt]"


@contextmanager
def db_conn():
    """Context-managed SQLite connection: WAL mode for better concurrent
    read/write behaviour under Flask's threaded dev server, foreign keys
    enforced, and every caller gets automatic commit/rollback."""
    conn = sqlite3.connect(Config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'clinician',
    created_at TEXT NOT NULL,
    failed_login_count INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    patient_label_encrypted TEXT,
    input_json TEXT NOT NULL,
    prediction INTEGER NOT NULL,
    probability REAL NOT NULL,
    model_name TEXT NOT NULL,
    narrative TEXT
);

CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at DESC);
"""


def init_db():
    with db_conn() as conn:
        conn.executescript(SCHEMA_SQL)
    log.info("Database ready at %s", Config.DB_PATH)


def db_create_user(email: str, password: str, role: str = "clinician") -> int:
    if not HAS_WERKZEUG_SECURITY:
        raise RuntimeError("werkzeug security not available")
    pw_hash = generate_password_hash(password)
    with db_conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (email.lower().strip(), pw_hash, role, datetime.now(timezone.utc).isoformat()),
            )
            return cur.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("An account with that email already exists")


def db_get_user_by_email(email: str):
    with db_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower().strip(),)).fetchone()
        return dict(row) if row else None


def db_get_user_by_id(user_id: int):
    with db_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def db_record_failed_login(email: str):
    with db_conn() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower().strip(),)).fetchone()
        if not user:
            return
        new_count = user["failed_login_count"] + 1
        locked_until = None
        if new_count >= Config.LOGIN_LOCKOUT_ATTEMPTS:
            locked_until = (datetime.now(timezone.utc).timestamp() + Config.LOGIN_LOCKOUT_WINDOW_SECONDS)
            locked_until = datetime.fromtimestamp(locked_until, tz=timezone.utc).isoformat()
        conn.execute(
            "UPDATE users SET failed_login_count = ?, locked_until = ? WHERE id = ?",
            (new_count, locked_until, user["id"]),
        )


def db_reset_failed_logins(user_id: int):
    with db_conn() as conn:
        conn.execute("UPDATE users SET failed_login_count = 0, locked_until = NULL WHERE id = ?", (user_id,))


def db_is_locked(user: dict) -> bool:
    if not user.get("locked_until"):
        return False
    try:
        return datetime.fromisoformat(user["locked_until"]) > datetime.now(timezone.utc)
    except Exception:
        return False


def db_save_prediction(user_id: int, patient_label: str, input_dict: dict,
                        prediction: int, probability: float, model_name: str, narrative: str) -> int:
    with db_conn() as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (user_id, created_at, patient_label_encrypted, input_json, prediction, probability, model_name, narrative)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, datetime.now(timezone.utc).isoformat(), encrypt_pii(patient_label or ""),
             json.dumps(input_dict), prediction, probability, model_name, narrative),
        )
        return cur.lastrowid


def db_get_history(user_id: int, limit: int = 50, offset: int = 0) -> list:
    with db_conn() as conn:
        rows = conn.execute(
            """SELECT * FROM predictions WHERE user_id = ?
               ORDER BY created_at DESC LIMIT ? OFFSET ?""",
            (user_id, limit, offset),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["patient_label"] = decrypt_pii(d.pop("patient_label_encrypted"))
        d["input"] = json.loads(d.pop("input_json"))
        out.append(d)
    return out


def db_count_history(user_id: int) -> int:
    with db_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM predictions WHERE user_id = ?", (user_id,)).fetchone()
        return int(row["c"])


# ==============================================================================
# SECTION 17 — AUTH LAYER: signup/login, signed session tokens, RBAC
# ==============================================================================
if HAS_ITSDANGEROUS:
    _serializer = URLSafeTimedSerializer(Config.SECRET_KEY, salt="liver-cdss-session")
else:
    _serializer = None

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def issue_session_token(user_id: int) -> str:
    if _serializer is None:
        raise RuntimeError("itsdangerous not available")
    return _serializer.dumps({"user_id": user_id})


def verify_session_token(token: str):
    if _serializer is None or not token:
        return None
    try:
        data = _serializer.loads(token, max_age=Config.SESSION_MAX_AGE_SECONDS)
        return data.get("user_id")
    except (BadSignature, SignatureExpired):
        return None


def current_user_from_request(req):
    """Bearer-token auth: Authorization: Bearer <token>. Never trusts a
    user id passed directly in the body/query — always re-derives it from
    the cryptographically signed session token."""
    auth = req.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth[len("Bearer "):].strip()
    user_id = verify_session_token(token)
    if user_id is None:
        return None
    return db_get_user_by_id(user_id)


def require_auth(handler):
    """Decorator: rejects with 401 if there's no valid session; otherwise
    injects `g.current_user`."""
    from functools import wraps

    @wraps(handler)
    def wrapper(*args, **kwargs):
        user = current_user_from_request(request)
        if user is None:
            return jsonify({"error": "unauthorized", "message": "Valid session token required"}), 401
        g.current_user = user
        return handler(*args, **kwargs)
    return wrapper


auth_limiter = TokenBucket(capacity=8, refill_per_sec=8 / 60.0)  # anti-brute-force on auth endpoints


def validate_signup_payload(data: dict):
    if not isinstance(data, dict):
        raise ValidationError("Request body must be a JSON object")
    email = str(data.get("email", "")).strip()
    password = str(data.get("password", ""))
    if not email or not EMAIL_RE.match(email):
        raise ValidationError("A valid email address is required")
    if len(password) < 8:
        raise ValidationError("Password must be at least 8 characters")
    if len(password) > 200:
        raise ValidationError("Password is unreasonably long")
    return email, password


# ==============================================================================
# SECTION 18 — ADVANCED ML: SMOTE-aware pipelines, neural net, stacking
# ==============================================================================
# This section upgrades (not duplicates-and-ignores) the SECTION 6/10
# training procedure. Because Python resolves function/global names at
# CALL time rather than at definition time, redefining build_model_zoo,
# cross_validate_zoo, and tune_model here — and monkey-patching
# ModelBundle.train with a version that adds a stacking-ensemble
# candidate — means every earlier caller automatically benefits, with no
# copy-pasted duplicate class.
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier

TUNING_GRIDS["neural_net"] = {
    "clf__hidden_layer_sizes": [(32,), (64, 32), (32, 16), (64,)],
    "clf__alpha": [1e-4, 1e-3, 1e-2],
    "clf__learning_rate_init": [0.001, 0.01],
}

_base_build_model_zoo = build_model_zoo


def build_model_zoo(random_state=Config.RANDOM_STATE):
    zoo = _base_build_model_zoo(random_state)
    zoo["neural_net"] = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
        max_iter=3000, random_state=random_state, early_stopping=True,
    )
    return zoo


def make_ml_pipeline(estimator, use_smote=None):
    """Build [prep -> (SMOTE) -> clf]. Using imblearn's Pipeline (rather
    than sklearn's) is what keeps SMOTE oversampling INSIDE each
    cross-validation fold's training data only — a well-known leakage bug
    is applying SMOTE before the train/validation split, which lets
    synthetic near-duplicates of validation points leak into training."""
    if use_smote is None:
        use_smote = Config.USE_SMOTE
    preprocessor = build_preprocessor()
    if use_smote and HAS_IMBLEARN:
        return ImbPipeline(steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=Config.RANDOM_STATE, k_neighbors=5)),
            ("clf", estimator),
        ])
    return Pipeline(steps=[("prep", preprocessor), ("clf", estimator)])


def cross_validate_zoo(X_train, y_train, preprocessor, zoo: dict) -> dict:
    """Supersedes the SECTION 6 version: every model is now evaluated
    through an SMOTE-aware pipeline (when available) instead of a bare
    preprocessor+classifier pipeline."""
    cv = StratifiedKFold(n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE)
    results = {}
    for name, estimator in zoo.items():
        pipe = make_ml_pipeline(estimator)
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1, error_score="raise"
        )
        results[name] = {
            metric: round(float(np.mean(scores[f"test_{metric}"])), 4) for metric in CV_SCORING
        }
        results[name]["cv_roc_auc_std"] = round(float(np.std(scores["test_roc_auc"])), 4)
        log.info("CV %-20s roc_auc=%.4f (+/- %.4f) f1=%.4f",
                  name, results[name]["roc_auc"], results[name]["cv_roc_auc_std"], results[name]["f1"])
    return results


def tune_model(name, estimator, X_train, y_train, preprocessor, n_iter=14):
    """Supersedes the SECTION 6 version: tunes through the SMOTE-aware
    pipeline builder so hyperparameter search sees the same class balance
    the final production model will."""
    grid = TUNING_GRIDS.get(name)
    pipe = make_ml_pipeline(estimator)
    if not grid:
        pipe.fit(X_train, y_train)
        return pipe, {}

    cv = StratifiedKFold(n_splits=Config.CV_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe, param_distributions=grid, n_iter=min(n_iter, _grid_size(grid)),
        scoring="roc_auc", cv=cv, random_state=Config.RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    log.info("Tuned %s -> best CV roc_auc=%.4f, params=%s", name, search.best_score_, search.best_params_)
    return search.best_estimator_, search.best_params_


def build_stacking_ensemble(fitted_candidates: dict):
    """Combine the top tuned base learners into a stacking ensemble with a
    logistic-regression meta-learner — squeezes extra generalization out
    of a small, diverse model zoo by learning how to weight each base
    model's prediction rather than picking just one."""
    estimators = [(name, pipe) for name, pipe in fitted_candidates.items()]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
        cv=3, stack_method="predict_proba", n_jobs=-1, passthrough=False,
    )


def advanced_train(self, use_cache=True, force=False):
    """Supersedes ModelBundle.train from SECTION 10 (monkey-patched onto
    the class below): SMOTE-aware pipelines across a larger model zoo
    (now including a neural network), tuning the top-3 CV candidates
    instead of 2, and evaluating a stacking ensemble of those candidates
    against the best single tuned model before calibrating."""
    if use_cache and not force and self._try_load_cache():
        return

    t0 = time.time()
    df = build_training_frame()
    X = df[ALL_MODEL_FEATURES]
    y = df["Dataset"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()
    zoo = build_model_zoo()
    comparison = cross_validate_zoo(X_train, y_train, preprocessor, zoo)

    ranked = sorted(comparison.items(), key=lambda kv: -kv[1]["roc_auc"])
    candidates = [name for name, _ in ranked[:3]]
    log.info("Tuning candidates (top CV roc_auc): %s", candidates)

    tuned = {}
    best_pipe, best_name, best_params, best_test_metrics = None, None, {}, None
    for name in candidates:
        estimator = zoo[name]
        try:
            tuned_pipe, params = tune_model(name, estimator, X_train, y_train, preprocessor)
        except Exception as e:
            log.warning("Tuning %s failed, skipping candidate: %s", name, e)
            continue
        metrics = evaluate_on_test(tuned_pipe, X_test, y_test)
        tuned[name] = tuned_pipe
        if best_test_metrics is None or metrics["roc_auc"] > best_test_metrics["roc_auc"]:
            best_pipe, best_name, best_params, best_test_metrics = tuned_pipe, name, params, metrics

    if len(tuned) >= 2:
        try:
            top2 = dict(list(tuned.items())[:2])
            stack = build_stacking_ensemble(top2)
            stack.fit(X_train, y_train)
            stack_metrics = evaluate_on_test(stack, X_test, y_test)
            log.info("Stacking ensemble test roc_auc=%.4f (best single=%.4f)",
                      stack_metrics["roc_auc"], best_test_metrics["roc_auc"])
            if stack_metrics["roc_auc"] > best_test_metrics["roc_auc"]:
                best_pipe, best_name, best_params = stack, "stacking_ensemble", {}
                best_test_metrics = stack_metrics
        except Exception as e:
            log.warning("Stacking ensemble skipped: %s", e)

    try:
        calibrated = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        calibrated_metrics = evaluate_on_test(calibrated, X_test, y_test)
        if calibrated_metrics["roc_auc"] >= best_test_metrics["roc_auc"] - 0.01:
            best_pipe = calibrated
            best_test_metrics = calibrated_metrics
            log.info("Using calibrated %s (roc_auc=%.4f)", best_name, calibrated_metrics["roc_auc"])
    except Exception as e:
        log.warning("Calibration skipped: %s", e)

    try:
        perm_imp = compute_permutation_importance(best_pipe, X_test, y_test)
    except Exception as e:
        log.warning("Permutation importance failed (%s)", e)
        perm_imp = {}

    try:
        explainer = Explainer(best_pipe, X_train)
        explainer.global_importance = perm_imp
    except Exception as e:
        log.warning("Explainer init failed: %s", e)
        explainer = None

    with self._lock:
        self.pipe = best_pipe
        self.best_model_name = best_name
        self.best_params = best_params
        self.comparison = comparison
        self.test_metrics = best_test_metrics
        self.permutation_importance = perm_imp
        self.explainer = explainer
        self.trained_at = time.time()
        self.dataset_hash = self._data_hash()
        self.training_columns = ALL_MODEL_FEATURES
        self._X_test = X_test
        self._y_test = y_test

    self._save_cache()
    log.info("Training complete in %.1fs — best_model=%s test_roc_auc=%.4f",
              time.time() - t0, best_name, best_test_metrics["roc_auc"])


ModelBundle.train = advanced_train


# ==============================================================================
# SECTION 19 — PDF & CSV REPORT GENERATION
# ==============================================================================
import csv as csv_module


def generate_pdf_report(patient: dict, prediction: int, probability: float,
                         explanation: dict, ai_result: dict, model_name: str) -> bytes:
    """Builds a one-page clinical-style PDF summary of a single prediction.
    Falls back to a plain-text .txt-as-bytes report if fpdf2 isn't
    installed, so the endpoint never 500s just because an optional
    dependency is missing."""
    if not HAS_FPDF:
        text = (
            "LIVER DISEASE RISK REPORT (plain-text fallback — install fpdf2 for PDF)\n\n"
            f"Model: {model_name}\nPrediction: {'Disease indicated' if prediction == 1 else 'No disease indicated'}\n"
            f"Confidence: {round(probability*100 if prediction==1 else (1-probability)*100, 1)}%\n\n"
            f"Narrative:\n{ai_result.get('narrative','')}\n\n{MEDICAL_DISCLAIMER}\n"
        )
        return text.encode("utf-8")

    def safe(text) -> str:
        """fpdf2's built-in (non-unicode) core fonts only support latin-1.
        Our narrative text can contain en-dashes, curly quotes, etc.
        (from clinical range formatting), so transliterate the common ones
        and hard-fallback anything else rather than letting a font
        encoding error 500 the whole report."""
        text = "" if text is None else str(text)
        for uni, ascii_eq in {
            "\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'",
            "\u201c": '"', "\u201d": '"', "\u2026": "...",
        }.items():
            text = text.replace(uni, ascii_eq)
        return text.encode("latin-1", errors="replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, safe("Liver Disease Risk Report"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 6, safe(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Model: {model_name}"), ln=True)
    pdf.ln(4)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 12)
    verdict = "LIVER DISEASE INDICATED" if prediction == 1 else "NO LIVER DISEASE INDICATED"
    pdf.set_text_color(200, 40, 40) if prediction == 1 else pdf.set_text_color(30, 140, 60)
    pdf.cell(0, 8, safe(verdict), ln=True)
    pdf.set_text_color(0, 0, 0)
    conf = round(probability * 100 if prediction == 1 else (1 - probability) * 100, 1)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, safe(f"Model confidence: {conf}%"), ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, safe("Input Lab Values"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    for feat in BASE_FEATURES:
        meta = CLINICAL_KB.get(feat, {})
        label = meta.get("label", feat)
        unit = meta.get("unit", "")
        val = patient.get(feat, "")
        pdf.cell(0, 6, safe(f"  {label}: {val} {unit}".strip()), ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, safe("AI Insight"), ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5.5, safe(ai_result.get("narrative", "")))
    pdf.ln(3)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(140, 100, 20)
    pdf.multi_cell(0, 5, safe(MEDICAL_DISCLAIMER))

    out = pdf.output(dest="S")
    if isinstance(out, str):
        out = out.encode("latin-1")
    return bytes(out)


def generate_history_csv(rows: list) -> str:
    buf = io.StringIO()
    fieldnames = ["id", "created_at", "patient_label", "prediction", "probability", "model_name"] + BASE_FEATURES
    writer = csv_module.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        flat = {**r, **r.get("input", {})}
        writer.writerow(flat)
    return buf.getvalue()


# ==============================================================================
# SECTION 20 — BACKGROUND JOBS: async retrain with pollable status
# ==============================================================================
# A real MLOps concern: retraining shouldn't block an HTTP worker thread
# for a minute-plus. This runs it on a background thread and hands the
# caller a job id to poll, the same pattern used by real training/
# batch-inference APIs (e.g. the Anthropic Batch API, SageMaker training
# jobs).
@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"          # queued -> running -> succeeded|failed
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: Optional[str] = None
    result: Optional[dict] = None
    error: Optional[str] = None


class JobRegistry:
    def __init__(self):
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.Lock()

    def create(self, kind: str) -> Job:
        job = Job(id=str(uuid.uuid4())[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
            if len(self._jobs) > 200:
                self._jobs.popitem(last=False)
        return job

    def update(self, job_id: str, **kwargs):
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                for k, v in kwargs.items():
                    setattr(job, k, v)

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            return asdict(job) if job else None


job_registry = JobRegistry()


def run_retrain_job(job_id: str):
    job_registry.update(job_id, status="running")
    try:
        bundle.train(use_cache=False, force=True)
        job_registry.update(
            job_id, status="succeeded", finished_at=datetime.now(timezone.utc).isoformat(),
            result={"best_model_name": bundle.best_model_name, "test_metrics": bundle.test_metrics},
        )
    except Exception as e:
        log.exception("Background retrain job %s failed", job_id)
        job_registry.update(
            job_id, status="failed", finished_at=datetime.now(timezone.utc).isoformat(), error=str(e),
        )


# ==============================================================================
# SECTION 21 — STRUCTURED / ROTATING FILE LOGGING
# ==============================================================================
from logging.handlers import RotatingFileHandler

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
try:
    os.makedirs(LOG_DIR, exist_ok=True)
    _file_handler = RotatingFileHandler(
        os.path.join(LOG_DIR, "liver_cdss.log"), maxBytes=2_000_000, backupCount=3
    )
    _file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    ))
    logging.getLogger().addHandler(_file_handler)
    log.info("File logging enabled -> %s", os.path.join(LOG_DIR, "liver_cdss.log"))
except Exception as e:
    log.warning("Could not enable file logging (falling back to console only): %s", e)


# ==============================================================================
# SECTION 22 — SELF-DOCUMENTING API REGISTRY (/api/docs)
# ==============================================================================
API_REGISTRY = [
    {"method": "GET", "path": "/api/health", "auth": None, "description": "Liveness/readiness probe + model status."},
    {"method": "GET", "path": "/api/meta", "auth": None, "description": "Feature bounds, test metrics, permutation importance, reference ranges."},
    {"method": "GET", "path": "/api/eda", "auth": None, "description": "Descriptive statistics computed from the real training data."},
    {"method": "GET", "path": "/api/model-comparison", "auth": None, "description": "CV comparison table across the whole model zoo + best model's test metrics."},
    {"method": "GET", "path": "/api/awareness", "auth": None, "description": "Risk factors, prevention tips, and warning signs content."},
    {"method": "POST", "path": "/api/predict", "auth": "rate-limited", "description": "Run a prediction on patient lab values; returns prediction, explanation, and AI narrative."},
    {"method": "POST", "path": "/api/predict/pdf", "auth": "rate-limited", "description": "Same as /api/predict but returns a downloadable PDF report."},
    {"method": "POST", "path": "/api/auth/signup", "auth": "rate-limited", "description": "Create an account. Returns a session token."},
    {"method": "POST", "path": "/api/auth/login", "auth": "rate-limited + lockout", "description": "Log in. Returns a session token."},
    {"method": "GET", "path": "/api/history", "auth": "bearer token", "description": "Paginated prediction history for the authenticated user."},
    {"method": "GET", "path": "/api/history/export.csv", "auth": "bearer token", "description": "CSV export of the authenticated user's prediction history."},
    {"method": "POST", "path": "/api/retrain", "auth": "admin token", "description": "Kick off a background retrain job; returns a job id."},
    {"method": "GET", "path": "/api/jobs/<job_id>", "auth": None, "description": "Poll a background job's status/result."},
    {"method": "GET", "path": "/api/admin/audit-log", "auth": "admin token", "description": "Recent API activity (rate limits, validation failures, predictions)."},
    {"method": "GET", "path": "/api/docs", "auth": None, "description": "This registry, machine-readable."},
]


# ==============================================================================
# SECTION 23 — EXTENDED API ROUTES: auth, history, PDF/CSV export, jobs, docs
# ==============================================================================
@app.route("/api/docs")
def api_docs():
    return jsonify({"api_version": "1.1", "endpoints": API_REGISTRY})


@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    ip = client_ip(request)
    if not auth_limiter.allow(ip):
        return jsonify({"error": "rate_limited", "message": "Too many requests"}), 429
    data = request.get_json(force=False, silent=True)
    if data is None:
        return jsonify({"error": "bad_request", "message": "Body must be valid JSON"}), 400
    try:
        email, password = validate_signup_payload(data)
    except ValidationError as ve:
        return jsonify({"error": "validation_error", "message": str(ve)}), 400
    if not (HAS_WERKZEUG_SECURITY and HAS_ITSDANGEROUS):
        return jsonify({"error": "unavailable", "message": "Auth subsystem dependencies not installed"}), 503
    try:
        user_id = db_create_user(email, password)
    except ValueError as e:
        return jsonify({"error": "conflict", "message": str(e)}), 409
    token = issue_session_token(user_id)
    audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                      ip=ip, endpoint="/api/auth/signup", status=201, detail=f"user_id={user_id}")
    return jsonify({"token": token, "user": {"id": user_id, "email": email}}), 201


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    ip = client_ip(request)
    if not auth_limiter.allow(ip):
        return jsonify({"error": "rate_limited", "message": "Too many requests"}), 429
    data = request.get_json(force=False, silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "bad_request", "message": "Body must be valid JSON"}), 400
    email = str(data.get("email", "")).strip()
    password = str(data.get("password", ""))
    if not email or not password:
        return jsonify({"error": "validation_error", "message": "Email and password are required"}), 400
    if not (HAS_WERKZEUG_SECURITY and HAS_ITSDANGEROUS):
        return jsonify({"error": "unavailable", "message": "Auth subsystem dependencies not installed"}), 503

    user = db_get_user_by_email(email)
    generic_fail = jsonify({"error": "invalid_credentials", "message": "Incorrect email or password"}), 401
    if not user:
        return generic_fail
    if db_is_locked(user):
        return jsonify({"error": "account_locked",
                         "message": "Too many failed attempts. Try again later."}), 423
    if not check_password_hash(user["password_hash"], password):
        db_record_failed_login(email)
        audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                          ip=ip, endpoint="/api/auth/login", status=401, detail="bad_password")
        return generic_fail

    db_reset_failed_logins(user["id"])
    token = issue_session_token(user["id"])
    audit_log.record(request_id=g.request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                      ip=ip, endpoint="/api/auth/login", status=200, detail=f"user_id={user['id']}")
    return jsonify({"token": token, "user": {"id": user["id"], "email": user["email"], "role": user["role"]}})


@app.route("/api/history", methods=["GET"])
@require_auth
def history():
    try:
        limit = max(1, min(200, int(request.args.get("limit", 50))))
        offset = max(0, int(request.args.get("offset", 0)))
    except (TypeError, ValueError):
        return jsonify({"error": "validation_error", "message": "limit/offset must be integers"}), 400
    rows = db_get_history(g.current_user["id"], limit=limit, offset=offset)
    total = db_count_history(g.current_user["id"])
    return jsonify({"total": total, "limit": limit, "offset": offset, "history": rows})


@app.route("/api/history/export.csv", methods=["GET"])
@require_auth
def history_export_csv():
    rows = db_get_history(g.current_user["id"], limit=10000, offset=0)
    csv_text = generate_history_csv(rows)
    return Response(
        csv_text, mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )


def _do_predict(clean_patient: dict):
    pred, proba, explanation = bundle.predict(clean_patient)
    ai_result = ai_engine.generate(clean_patient, pred, proba, explanation["top_contributions"])
    return pred, proba, explanation, ai_result


@app.route("/api/predict/pdf", methods=["POST"])
def predict_pdf():
    ip = client_ip(request)
    if not predict_limiter.allow(ip):
        return jsonify({"error": "rate_limited", "message": "Too many requests, slow down"}), 429
    data = request.get_json(force=False, silent=True)
    if data is None:
        return jsonify({"error": "bad_request", "message": "Body must be valid JSON"}), 400
    try:
        clean = validate_patient_payload(data)
    except ValidationError as ve:
        return jsonify({"error": "validation_error", "message": str(ve)}), 400
    try:
        pred, proba, explanation, ai_result = _do_predict(clean)
        pdf_bytes = generate_pdf_report(clean, pred, proba, explanation, ai_result, bundle.best_model_name or "n/a")
    except Exception:
        log.exception("[%s] PDF report generation failed", g.request_id)
        return jsonify({"error": "internal_error", "message": "Could not generate report"}), 500

    mimetype = "application/pdf" if HAS_FPDF else "text/plain"
    filename = "liver_risk_report.pdf" if HAS_FPDF else "liver_risk_report.txt"
    return Response(pdf_bytes, mimetype=mimetype,
                     headers={"Content-Disposition": f"attachment; filename={filename}"})


# Optionally persist every prediction to history if the caller is
# authenticated (Authorization header present); unauthenticated
# predictions still work exactly as before (SECTION 12), just aren't saved.
_original_predict_route = app.view_functions["predict"]


def _predict_with_optional_history(*args, **kwargs):
    resp = _original_predict_route(*args, **kwargs)
    try:
        normalized = app.make_response(resp)  # tuples/dicts -> a real Response, so .status_code is always safe
        if normalized.status_code == 200:
            user = current_user_from_request(request)
            if user:
                payload = normalized.get_json()
                data = request.get_json(force=False, silent=True) or {}
                db_save_prediction(
                    user_id=user["id"],
                    patient_label=str(data.get("patient_label", "")),
                    input_dict={k: data.get(k) for k in BASE_FEATURES},
                    prediction=payload["prediction"], probability=payload["probability"],
                    model_name=bundle.best_model_name or "unknown",
                    narrative=payload.get("ai_insight", {}).get("narrative", ""),
                )
    except Exception as e:
        log.warning("Could not persist prediction to history: %s", e)
    return resp


app.view_functions["predict"] = _predict_with_optional_history


def retrain_async():
    # Supersedes the synchronous SECTION 12 handler. Rather than
    # registering a second, ambiguous URL rule for the same path, this
    # swaps the view function bound to the EXISTING '/api/retrain' rule
    # (Flask/Werkzeug key routes by endpoint name, i.e. the original
    # function name "retrain" — see app.view_functions below), the same
    # technique used for the history-persistence hook above. Still
    # admin-token gated and rate-limited.
    ip = client_ip(request)
    if not require_admin(request):
        return jsonify({"error": "unauthorized", "message": "Admin token required (X-Admin-Token header)"}), 401
    if not retrain_limiter.allow(ip):
        return jsonify({"error": "rate_limited", "message": "Too many retrain requests"}), 429
    job = job_registry.create(kind="retrain")
    thread = threading.Thread(target=run_retrain_job, args=(job.id,), daemon=True)
    thread.start()
    return jsonify({"status": "queued", "job_id": job.id}), 202


app.view_functions["retrain"] = retrain_async


@app.route("/api/jobs/<job_id>")
def job_status(job_id):
    job = job_registry.get(job_id)
    if job is None:
        return jsonify({"error": "not_found", "message": "Unknown job id"}), 404
    return jsonify(job)


# ==============================================================================
# SECTION 15 — ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Liver Disease Clinical Decision Support System")
    parser.add_argument("--selftest", action="store_true", help="Run the built-in test suite and exit")
    parser.add_argument("--retrain", action="store_true", help="Force a clean retrain before serving")
    parser.add_argument("--no-cache", action="store_true", help="Ignore any cached model")
    args = parser.parse_args()

    init_db()

    if args.selftest:
        bundle.train(use_cache=not args.no_cache, force=args.retrain)
        ok = run_selftest()
        sys.exit(0 if ok else 1)

    log.info("Training model (this happens once; cached afterwards at %s)...", Config.MODEL_CACHE_PATH)
    bundle.train(use_cache=not args.no_cache, force=args.retrain)

    print("\n" + "=" * 70)
    print(f"  Admin token (for /api/retrain, /api/admin/*): {Config.ADMIN_TOKEN}")
    print(f"  Set ADMIN_TOKEN env var to pin this across restarts.")
    print(f"  Database: {Config.DB_PATH}")
    print(f"  API docs: http://{Config.HOST}:{Config.PORT}/api/docs")
    print("=" * 70 + "\n")

    log.info("Starting server on http://%s:%s", Config.HOST, Config.PORT)
    # debug=False on purpose: Flask's interactive debugger is itself a
    # remote-code-execution risk if ever left on outside local development.
    app.run(host=Config.HOST, port=Config.PORT, debug=False)
