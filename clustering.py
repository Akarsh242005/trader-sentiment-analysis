import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

def behavioral_clustering():
    data_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\data"
    output_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\output"
    
    df = pd.read_csv(os.path.join(data_dir, "processed_data.csv"))
    
    # Aggregate metrics per account to find archetypes
    account_metrics = df.groupby('Account').agg({
        'total_pnl': 'sum',
        'trade_count': 'mean',
        'win_rate': 'mean',
        'avg_trade_size': 'mean',
        'long_short_ratio': 'mean'
    }).reset_index()
    
    # Feature scaling for clustering
    features = ['trade_count', 'win_rate', 'avg_trade_size', 'long_short_ratio']
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(account_metrics[features])
    
    # K-Means Clustering (3 clusters for archetypes)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    account_metrics['cluster'] = kmeans.fit_predict(scaled_features)
    
    # Name the clusters based on centroids
    # This is a bit manual, but we'll print centroids to help
    centroids = account_metrics.groupby('cluster')[features].mean()
    print("Cluster Centroids:\n", centroids)
    
    # Map cluster numbers to archetype names (example mapping)
    # Cluster 0: High trade count -> "Scalpers"
    # Cluster 1: High win rate/low size -> "Consistent Small Gains"
    # Cluster 2: High size -> "Whales"
    # (Actual names depend on the data above)
    
    account_metrics.to_csv(os.path.join(output_dir, 'trader_clusters.csv'), index=False)
    print("Clustering complete.")

if __name__ == "__main__":
    behavioral_clustering()
