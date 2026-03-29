import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_analysis():
    data_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\data"
    output_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    df = pd.read_csv(os.path.join(data_dir, "processed_data.csv"))
    
    # 1. Performance Analysis (Fear vs Greed)
    # Simplify classifications to Greed, Fear, Neutral
    def simplify_sentiment(c):
        if 'Greed' in str(c): return 'Greed'
        if 'Fear' in str(c): return 'Fear'
        return 'Neutral'
    
    df['sentiment_group'] = df['classification'].apply(simplify_sentiment)
    
    # Aggregate by sentiment group
    perf_stats = df.groupby('sentiment_group').agg({
        'total_pnl': ['mean', 'median', 'std'],
        'win_rate': 'mean',
        'trade_count': 'mean',
        'avg_trade_size': 'mean',
        'long_short_ratio': 'mean'
    }).reset_index()
    print("Performance Stats by Sentiment:\n", perf_stats)

    # Visualization 1: PnL Distribution by Sentiment
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='sentiment_group', y='total_pnl', data=df, showfliers=False)
    plt.title('Daily PnL Distribution by Sentiment Group')
    plt.savefig(os.path.join(output_dir, 'pnl_dist_sentiment.png'))
    plt.close()

    # Visualization 2: Win Rate by Sentiment
    win_rate_df = df.groupby('sentiment_group')['win_rate'].mean().reset_index()
    plt.figure(figsize=(8, 5))
    sns.barplot(x='sentiment_group', y='win_rate', data=win_rate_df, palette='viridis')
    plt.title('Average Win Rate by Market Sentiment')
    plt.ylabel('Win Rate')
    plt.savefig(os.path.join(output_dir, 'win_rate_sentiment.png'))
    plt.close()

    # 2. Behavioral Analysis
    # Trade frequency (trade_count) and Position Size (avg_trade_size)
    plt.figure(figsize=(10, 6))
    sns.barplot(x='sentiment_group', y='trade_count', data=df)
    plt.title('Average Trade Frequency by Sentiment')
    plt.savefig(os.path.join(output_dir, 'frequency_sentiment.png'))
    plt.close()

    # 3. Segmentation
    # Segment 1: Frequent vs Infrequent (based on trade_count median)
    median_freq = df['trade_count'].median()
    df['segment_freq'] = df['trade_count'].apply(lambda x: 'Frequent' if x > median_freq else 'Infrequent')

    # Segment 2: Persistent Winners vs Others
    # Calculate total PnL per account across the dataset
    account_perf = df.groupby('Account')['total_pnl'].sum().reset_index()
    median_pnl = account_perf['total_pnl'].median()
    account_perf['segment_perf'] = account_perf['total_pnl'].apply(lambda x: 'High Performance' if x > median_pnl else 'Low Performance')
    df = df.merge(account_perf[['Account', 'segment_perf']], on='Account')

    # Insight 4: How Frequent vs Infrequent traders behave in Fear vs Greed
    plt.figure(figsize=(12, 6))
    sns.barplot(x='sentiment_group', y='total_pnl', hue='segment_freq', data=df)
    plt.title('PnL by Sentiment Group and Trader Frequency')
    plt.savefig(os.path.join(output_dir, 'pnl_freq_segment.png'))
    plt.close()

    # Save summary stats
    perf_stats.to_csv(os.path.join(output_dir, 'sentiment_perf_summary.csv'), index=False)
    print("Analysis complete. Charts saved to output folder.")

if __name__ == "__main__":
    perform_analysis()
