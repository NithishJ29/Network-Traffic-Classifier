"""
=============================================================
  PROJECT 1: Network Traffic Classifier
  Module 1 - AI/ML Fundamentals for Telecom
=============================================================
  Objective : Classify network traffic into Voice, Video,
              Browsing, IoT using Random Forest.
  Features  : packet_size, duration, bandwidth,
              inter_arrival_time, protocol
  Output    : Accuracy report + confusion matrix plot
=============================================================
  Run: python main.py
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ── 1. Generate Synthetic Telecom Traffic Dataset ──────────────────────────
def generate_dataset(n=2000, seed=42):
    np.random.seed(seed)
    classes = ["Voice", "Video", "Browsing", "IoT"]
    probs   = [0.30,   0.30,    0.25,      0.15]
    labels  = np.random.choice(classes, size=n, p=probs)

    rows = []
    for lbl in labels:
        if lbl == "Voice":
            r = [np.random.normal(200,30), np.random.normal(60,20),
                 np.random.normal(0.1,0.02), np.random.normal(20,5),
                 np.random.choice([0,1], p=[0.2,0.8])]
        elif lbl == "Video":
            r = [np.random.normal(1400,100), np.random.normal(300,80),
                 np.random.normal(5,1.5), np.random.normal(8,2),
                 np.random.choice([0,1], p=[0.3,0.7])]
        elif lbl == "Browsing":
            r = [np.random.normal(800,200), np.random.normal(30,15),
                 np.random.normal(1,0.5), np.random.normal(50,15),
                 np.random.choice([0,1], p=[0.9,0.1])]
        else:  # IoT
            r = [np.random.normal(50,15), np.random.normal(5,2),
                 np.random.normal(0.01,0.005), np.random.normal(1000,200),
                 np.random.choice([0,1], p=[0.4,0.6])]
        rows.append(r)

    df = pd.DataFrame(rows, columns=["packet_size_bytes","session_duration_s",
                                      "bandwidth_mbps","inter_arrival_ms","protocol_udp"])
    df["label"] = labels
    return df

# ── 2. Preprocess ───────────────────────────────────────────────────────────
df   = generate_dataset()
le   = LabelEncoder()
y    = le.fit_transform(df["label"])
X    = df.drop("label", axis=1)
scl  = StandardScaler()
Xs   = scl.fit_transform(X)

X_tr, X_te, y_tr, y_te = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=42)

# ── 3. Train Random Forest ─────────────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=150, max_depth=None,
                              random_state=42, n_jobs=-1)
clf.fit(X_tr, y_tr)
y_pred = clf.predict(X_te)

# ── 4. Evaluate ────────────────────────────────────────────────────────────
cv_scores = cross_val_score(clf, Xs, y, cv=5, scoring='accuracy')
print("\n" + "="*55)
print("  PROJECT 1: Network Traffic Classifier — Results")
print("="*55)
print(f"\n5-Fold Cross-Val Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Test Accuracy             : {(y_pred==y_te).mean():.4f}")
print("\nClassification Report:\n")
print(classification_report(y_te, y_pred, target_names=le.classes_))

fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Feature Importances:")
print(fi.to_string())

# ── 5. Plot: Confusion Matrix ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(y_te, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[0])
axes[0].set_title("Confusion Matrix", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")

# Feature Importance Bar
fi.plot(kind='bar', ax=axes[1], color='steelblue', edgecolor='white')
axes[1].set_title("Feature Importance (Random Forest)", fontsize=13, fontweight='bold')
axes[1].set_ylabel("Importance Score"); axes[1].set_xticklabels(fi.index, rotation=20)

plt.suptitle("P1 — Network Traffic Classifier", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("results_p1.png", dpi=150, bbox_inches='tight')
plt.show()
print("\n[Saved] results_p1.png")
print("="*55)
