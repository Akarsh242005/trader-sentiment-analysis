import pandas as pd
import os

def preprocess_data():
    data_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\data"
    sentiment_path = os.path.join(data_dir, "sentiment_data.csv")
    trader_path = os.path.join(data_dir, "trader_data.csv")
    output_path = os.path.join(data_dir, "processed_data.csv")

    # Load Sentiment Data
    df_sent = pd.read_csv(sentiment_path)
    # The sentiment data has 'timestamp' and 'timestamp.1' (which is the date string)
    # Let's rename timestamp.1 to date and convert to datetime
    df_sent = df_sent.rename(columns={'timestamp.1': 'date'})
    df_sent['date'] = pd.to_datetime(df_sent['date']).dt.date

    # Load Trader Data
    df_trader = pd.read_csv(trader_path)
    # Convert Timestamp to datetime and then to date
    # The Timestamp in trader data seems to be in ms or s. Inspection showed 1.73E+12 which is ms.
    df_trader['date'] = pd.to_datetime(df_trader['Timestamp'], unit='ms').dt.date

    # Calculate daily metrics per account
    # We need: daily PnL, win rate, avg trade size, trade count, long/short ratio
    
    # 1. Daily PnL and trade count
    daily_stats = df_trader.groupby(['Account', 'date']).agg(
        total_pnl=('Closed PnL', 'sum'),
        trade_count=('Trade ID', 'count'),
        avg_trade_size=('Size USD', 'mean'),
        total_size_usd=('Size USD', 'sum')
    ).reset_index()

    # 2. Win rate calculation (daily)
    # A "win" is a trade with Closed PnL > 0
    df_trader['is_win'] = df_trader['Closed PnL'] > 0
    win_stats = df_trader.groupby(['Account', 'date'])['is_win'].mean().reset_index()
    win_stats.rename(columns={'is_win': 'win_rate'}, inplace=True)

    # 3. Long/Short Ratio
    # Side or Direction indicates long/short. Let's check 'Side'
    # Based on Hyperliquid data, 'Long' and 'Short' or 'B' (Buy) and 'S' (Sell) are common.
    # Looking at inspect_data output, Side column had values.
    # Let's use 'Side' to determine long/short.
    df_trader['is_long'] = df_trader['Side'].str.contains('Long|Buy|B', case=False, na=False).astype(int)
    df_trader['is_short'] = df_trader['Side'].str.contains('Short|Sell|S', case=False, na=False).astype(int)
    
    ls_stats = df_trader.groupby(['Account', 'date']).agg(
        long_count=('is_long', 'sum'),
        short_count=('is_short', 'sum')
    ).reset_index()
    
    # Add a small constant to avoid division by zero
    ls_stats['long_short_ratio'] = ls_stats['long_count'] / (ls_stats['short_count'] + 1e-6)

    # Merge all metrics
    df_final = daily_stats.merge(win_stats, on=['Account', 'date'])
    df_final = df_final.merge(ls_stats, on=['Account', 'date'])

    # Merge with Sentiment
    # Note: Sentiment data might be daily. 
    df_merged = df_final.merge(df_sent[['date', 'value', 'classification']], on='date', how='left')

    # Drop rows without sentiment (if any) or fill? The requirement says "align by date".
    df_merged = df_merged.dropna(subset=['classification'])

    # Save processed data
    df_merged.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    print("Shape:", df_merged.shape)
    print(df_merged.head())

if __name__ == "__main__":
    preprocess_data()
