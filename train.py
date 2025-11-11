import pandas as pd, numpy as np, joblib, os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import umap.umap_ as umap
from sklearn.manifold import TSNE
from preprocessing import process_text_in_batches, extract_domain_features

# Load data
csv_file = "amazon_book_review.csv"
TRAIN_SIZE = 105_000

df = pd.read_csv(csv_file, nrows=TRAIN_SIZE).dropna(subset=["review/text"])
print('Data loaded' )

print('Preprocessing and feature extraction')
# Preprocess text and extract features
df["cleaned_text"] = process_text_in_batches(df)
df = extract_domain_features(df)
print('Preprocessing done')

print('Starting feature engineering and model training')
# Feature engineering
vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
X_tfidf = vectorizer.fit_transform(df["cleaned_text"])
print('TF-IDF vectorization done')

print('Dimensionality reduction and scaling')
svd = TruncatedSVD(n_components=40, random_state=None)
X_text = svd.fit_transform(X_tfidf)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
X_domain = StandardScaler().fit_transform(df[numeric_cols])
X_combined = np.hstack([StandardScaler().fit_transform(X_text), X_domain])
print('Dimensionality reduction and scaling done')

print('Applying UMAP for further dimensionality reduction')
umap_model = umap.UMAP(n_components=8, random_state=None)
X_umap = umap_model.fit_transform(X_combined)
print('UMAP transformation done')   


print('Starting clustering grid search')    
# Clustering grid search
# ...existing code...

results = []
# KMeans
for k in range(5, 11):
    model = MiniBatchKMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X_umap)
    sil = silhouette_score(X_umap, labels)
    ch = calinski_harabasz_score(X_umap, labels)
    db = davies_bouldin_score(X_umap, labels)
    results.append({
        "name": f"KMeans_k={k}",
        "model": model,
        "labels": labels,
        "silhouette": sil,
        "ch": ch,
        "db": db,
        "full_data": True  # <-- add this flag
    })
print('MiniBatchKMeans done')

print('Evaluating Agglomerative model')
agglo_sample_size = 1000
if X_umap.shape[0] > agglo_sample_size:
    idx = np.random.choice(X_umap.shape[0], agglo_sample_size, replace=False)
    X_umap_sample = X_umap[idx]
    df_sample = df.iloc[idx].copy()
else:
    X_umap_sample = X_umap
    df_sample = df.copy()

if X_umap_sample.shape[0] <= 2000:
    for k in range(5, 11):
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X_umap_sample)
        sil = silhouette_score(X_umap_sample, labels)
        ch = calinski_harabasz_score(X_umap_sample, labels)
        db = davies_bouldin_score(X_umap_sample, labels)
        results.append({
            "name": f"Agglo_k={k}_sample",
            "model": model,
            "labels": labels,
            "silhouette": sil,
            "ch": ch,
            "db": db,
            "full_data": False,  # <-- add this flag
            "sample_idx": idx if X_umap.shape[0] > agglo_sample_size else None
        })
    print('AgglomerativeClustering done')
else:
    print('AgglomerativeClustering skipped: sample size too large for memory')

print('Evaluating DBSCAN model')
for eps in [0.5, 1.0, 1.5]:
    model = DBSCAN(eps=eps, min_samples=5)
    labels = model.fit_predict(X_umap)
    if len(set(labels)) > 1 and -1 not in set(labels):
        sil = silhouette_score(X_umap, labels)
        ch = calinski_harabasz_score(X_umap, labels)
        db = davies_bouldin_score(X_umap, labels)
        results.append({
            "name": f"DBSCAN_eps={eps}",
            "model": model,
            "labels": labels,
            "silhouette": sil,
            "ch": ch,
            "db": db,
            "full_data": True  # <-- add this flag
        })
print('DBSCAN done')

print('Selecting best model and saving results')
# Only consider models trained on the full dataset for best_result
full_data_results = [r for r in results if r.get("full_data", False)]
best_result = max(full_data_results, key=lambda r: r["silhouette"])
df["cluster"] = best_result["labels"]
best_model = best_result["model"]
best_name = best_result["name"]


print('Generating diagnostics plots and saving results')
# Create plots directory if not exists
# TF-IDF importance plot
avg_tfidf = np.mean(X_tfidf.toarray(), axis=0)
terms = vectorizer.get_feature_names_out()
top_indices = np.argsort(avg_tfidf)[-30:]
plt.figure(figsize=(10, 8))
sns.barplot(x=avg_tfidf[top_indices], y=terms[top_indices], palette="mako")
plt.title("Top 30 TF-IDF Terms")
plt.tight_layout()
plt.savefig("plots/tfidf_top_terms.png")
plt.close()

# Cluster-wise top TF-IDF terms
top_terms_by_cluster = {}
for cluster_id in sorted(df["cluster"].unique()):
    cluster_text = df[df["cluster"] == cluster_id]["cleaned_text"]
    tfidf = vectorizer.transform(cluster_text)
    avg_scores = np.mean(tfidf.toarray(), axis=0)
    top_idx = np.argsort(avg_scores)[-10:]
    top_terms_by_cluster[cluster_id] = terms[top_idx][::-1]
pd.DataFrame(top_terms_by_cluster).to_csv("plots/top_terms_by_cluster_train.csv")

# UMAP 2D plot
plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_umap[:, 0], y=X_umap[:, 1], hue=df["cluster"], palette="tab10", alpha=0.7)
plt.title(f"{best_name} UMAP Clusters (2D)")
plt.tight_layout()
plt.savefig(f"plots/{best_name.lower()}_umap_clusters_2d.png")
plt.close()

print('Generating tsne plots')
# t-SNE plot
X_tsne = TSNE(n_components=2, random_state=42).fit_transform(X_combined)
plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=df["cluster"], palette="tab10", alpha=0.7)
plt.title(f"{best_name} t-SNE Clusters (2D)")
plt.tight_layout()
plt.savefig(f"plots/{best_name.lower()}_tsne_clusters_2d.png")
plt.close()

print('Generating diagnostics plots and saving results')
# Cluster diagnostics
summary = df.groupby("cluster").agg({
    "review_score": ["mean", "count"],
    "potential_fake_review": "mean",
    "word_count": "mean"
})
summary.columns = ["avg_score", "size", "fake_rate", "avg_words"]
summary.index.name = "cluster"
summary.to_csv("plots/cluster_summary_train.csv")
plt.figure(figsize=(8, 5))
sns.barplot(x=summary.index, y=summary["avg_score"], palette="coolwarm")
plt.title("Average Review Score per Cluster (Train)")
plt.tight_layout()
plt.savefig("plots/avg_score_per_cluster_train.png")
plt.close()

print(f"\n✅ Training complete.")
print(f"🏆 Best model: {best_name} with Silhouette Score: {best_result['silhouette']:.3f}")