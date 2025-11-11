import pandas as pd
import numpy as np
import joblib
import os
from preprocessing import process_text_in_batches, extract_domain_features

# Configuration
csv_file = "amazon_book_review.csv"
LIVE_START = 165_000  # Start of live data


# Load and preprocess live data
print(" Loading live data...")
df = pd.read_csv(csv_file, skiprows=range(1, LIVE_START+1), nrows=35000).dropna(subset=["review/text"])
#df = pd.read_csv(csv_file, skiprows=range(1, LIVE_START+1)).dropna(subset=["review/text"])
df["cleaned_text"] = process_text_in_batches(df)
df = extract_domain_features(df)
print("Live data loading and preprocessing completed")  

# Load models and pipeline
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
svd = joblib.load("models/svd_model.pkl")
umap_model = joblib.load("models/umap_model.pkl")
best_model = joblib.load("models/best_model.pkl")
with open("models/best_model_type.txt") as f:
    best_algo = f.read().strip().lower()
print('Models loaded')

# Feature transformation
X_tfidf = vectorizer.transform(df["cleaned_text"])
X_text = svd.transform(X_tfidf)
print('SVD Transformation done')
live_numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
X_domain = df[live_numeric_cols]
X_combined = np.hstack([X_text, X_domain])
print('Combining features done, ready for UMAP  transformation')
X_umap = umap_model.transform(X_combined)
print('Transformation completed ')

# Predict clusters automatically based on model type
df.to_csv("live_clustered.csv", index=False)
if "kmeans" in best_algo:
    labels = best_model.predict(X_umap)
    df["predicted_cluster"] = labels
    print('Prediction done')

    # Save predictions to a text file (showing review/text and predicted_cluster)
    output_dir = os.path.join(os.path.dirname(__file__), "predict") + os.sep
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "live_predictions.txt"), "w", encoding="utf-8") as f:
        f.write("review/text\tpredicted_cluster\n")
        for _, row in df.iterrows():
            f.write(f"{row['review/text']}\t{row['predicted_cluster']}\n")

    print("Predictions also saved to 'predict/live_predictions.txt'")
    df.to_csv(os.path.join(output_dir, "live_clustered.csv"), index=False)
    print("✅ Live prediction complete. Results saved to 'predict/live_clustered.csv'.")
else:
    print(f"The best model is '{best_algo}', which does not support prediction on new data. Only KMeans can assign clusters to unseen samples. Please retrain using KMeans if you want to predict on new data.")
    df["predicted_cluster"] = np.nan  
    labels = None

output_dir = os.path.join(os.path.dirname(__file__), "predict") + os.sep
os.makedirs(output_dir, exist_ok=True)

# Visualization Functions
def plot_cluster_sizes(df):
    import matplotlib.pyplot as plt
    ax = df['predicted_cluster'].value_counts().sort_index().plot(kind='bar')
    plt.xlabel('Cluster')
    plt.ylabel('Number of Reviews')
    plt.title('Number of Reviews per Predicted Cluster')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cluster_sizes.png"))
    plt.close()

def plot_umap_scatter(X_umap, df):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    plt.scatter(X_umap[:, 0], X_umap[:, 1], c=df['predicted_cluster'], cmap='tab10', alpha=0.7)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.title('UMAP Projection Colored by Predicted Cluster')
    plt.colorbar(label='Cluster')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "umap_scatter.png"))
    plt.close()

def print_top_terms_per_cluster(df, vectorizer):
    import numpy as np
    terms = vectorizer.get_feature_names_out()
    with open(os.path.join(output_dir, "top_terms_per_cluster.txt"), "w", encoding="utf-8") as f:
        for cluster_id in sorted(df['predicted_cluster'].dropna().unique()):
            cluster_text = df[df['predicted_cluster'] == cluster_id]['cleaned_text']
            tfidf = vectorizer.transform(cluster_text)
            avg_scores = np.mean(tfidf.toarray(), axis=0)
            top_idx = np.argsort(avg_scores)[-10:]
            f.write(f"Top terms for cluster {cluster_id}: {', '.join(terms[top_idx][::-1])}\n")

def plot_feature_boxplot(df, feature):
    import seaborn as sns
    import matplotlib.pyplot as plt
    plt.figure()
    sns.boxplot(x='predicted_cluster', y=feature, data=df)
    plt.title(f'{feature} Distribution by Predicted Cluster')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"boxplot_{feature}.png"))
    plt.close()

#Visulaization plots
plot_cluster_sizes(df)
plot_umap_scatter(X_umap, df)
print_top_terms_per_cluster(df, vectorizer)
plot_feature_boxplot(df, 'review_score')  