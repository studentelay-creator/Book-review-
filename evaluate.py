import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import joblib
from preprocessing import process_text_in_batches, extract_domain_features

# Configuration
csv_file = "amazon_book_review.csv"
EVAL_START = 105_000
EVAL_SIZE = 60_000
print('reading csv file')

# Load and preprocess
df = pd.read_csv(csv_file, skiprows=range(1, EVAL_START+1), nrows=EVAL_SIZE).dropna(subset=["review/text"])
df["cleaned_text"] = process_text_in_batches(df)
df = extract_domain_features(df)
print('reading done')

print('Loading models')
# Load models
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
svd = joblib.load("models/svd_model.pkl")
umap_model = joblib.load("models/umap_model.pkl")
best_model = joblib.load("models/best_model.pkl")
with open("models/best_model_type.txt") as f:
    best_algo = f.read().strip().lower()
print('Models loaded')

print('Transforming features')
# Feature transformation
X_tfidf = vectorizer.transform(df["cleaned_text"])
X_text = svd.transform(X_tfidf)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
X_domain = df[numeric_cols].fillna(0)
X_combined = np.hstack([X_text, X_domain])
X_umap = umap_model.transform(X_combined)
print('Transformation done')

print('Predicting clusters')
# Predict clusters automatically based on model type
if "kmeans" in best_algo:
    labels = best_model.predict(X_umap)
    df["predicted_cluster"] = labels
    print('Prediction done')
else:
    print(f"The best model is '{best_algo}', which does not support prediction on new data. Only KMeans can assign clusters to unseen samples. Please retrain using KMeans if you want to evaluate on new data.")
    df["predicted_cluster"] = np.nan  # Mark as not assigned
    labels = None

print('Calculating metrics and diagnostics')
# Metrics (only if clusters assigned)
if df["predicted_cluster"].notna().all():
    eval_sil = silhouette_score(X_umap, labels)
    eval_ch = calinski_harabasz_score(X_umap, labels)
    eval_db = davies_bouldin_score(X_umap, labels)
    print('Metrics calculated')
else:
    eval_sil = eval_ch = eval_db = None
    print('Metrics skipped: no clusters assigned')

print('Generating diagnostics plots and saving results')
# Cluster diagnostics (only if clusters assigned)
if df["predicted_cluster"].notna().all():
    summary = df.groupby("predicted_cluster").agg({
        "review_score": ["mean", "count"],
        "potential_fake_review": "mean",
        "word_count": "mean"
    })
    summary.columns = ["avg_score", "size", "fake_rate", "avg_words"]
    summary.index.name = "cluster"
    summary.to_csv("plots/cluster_summary_eval.csv")
    plt.figure(figsize=(8, 5))
    sns.barplot(x=summary.index, y=summary["avg_score"], palette="coolwarm")
    plt.title("Average Review Score per Cluster (Eval)")
    plt.tight_layout()
    plt.savefig("plots/avg_score_per_cluster_eval.png")
    plt.close()
    print('Diagnostics done')
else:
    print('Diagnostics skipped: no clusters assigned')

print('Generating additional plots')
# Cluster-wise top TF-IDF terms (only if clusters assigned)
if df["predicted_cluster"].notna().all():
    terms = vectorizer.get_feature_names_out()
    top_terms_by_cluster = {}
    for cluster_id in sorted(df["predicted_cluster"].unique()):
        cluster_text = df[df["predicted_cluster"] == cluster_id]["cleaned_text"]
        tfidf = vectorizer.transform(cluster_text)
        avg_scores = np.mean(tfidf.toarray(), axis=0)
        top_idx = np.argsort(avg_scores)[-10:]
        top_terms_by_cluster[cluster_id] = terms[top_idx][::-1]
    pd.DataFrame(top_terms_by_cluster).to_csv("plots/top_terms_by_cluster_eval.csv")
else:
    print('Top terms by cluster skipped: no clusters assigned')

# Save clustered data
df.to_csv("eval_clustered.csv", index=False)

print('All plots generated and results saved')

print('Printing metrics')
# Print metrics (only if clusters assigned)
print("\n=== Evaluation Metrics ===")
if eval_sil is not None:
    print(f"{'Silhouette':<20}{eval_sil:>12.3f}")
    print(f"{'Calinski-Harabasz':<20}{eval_ch:>12.1f}")
    print(f"{'Davies-Bouldin':<20}{eval_db:>12.3f}")
    print("✅ Evaluation complete. Results saved to 'eval_clustered.csv' and 'plots/'.")
else:
    print("No metrics: clusters were not assigned. Only KMeans supports prediction on new data.")