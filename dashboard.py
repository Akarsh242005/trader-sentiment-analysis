import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Set page config
st.set_page_config(page_title="Trader Sentiment Insights", layout="wide")

# Paths
data_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\data"
output_dir = r"C:\Users\Akarsh Sharma\.gemini\antigravity\scratch\trader-sentiment-analysis\output"

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(data_dir, "processed_data.csv"))
    clusters = pd.read_csv(os.path.join(output_dir, "trader_clusters.csv"))
    return df, clusters

df, clusters = load_data()

st.title("📊 Trader Performance vs Market Sentiment")
st.markdown("### Analysis of Trader Behavior on Hyperliquid")

# Sidebar
st.sidebar.header("Filters")
sentiment_filter = st.sidebar.multiselect("Select Sentiment", df['classification'].unique(), default=df['classification'].unique())
filtered_df = df[df['classification'].isin(sentiment_filter)]

# Row 1: KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Daily PnL", f"${filtered_df['total_pnl'].mean():,.2f}")
col2.metric("Avg Win Rate", f"{filtered_df['win_rate'].mean()*100:.1f}%")
col3.metric("Avg Trade Size", f"${filtered_df['avg_trade_size'].mean():,.2f}")
col4.metric("Avg Trade Freq", f"{filtered_df['trade_count'].mean():.1f}")

# Row 2: Charts
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("PnL Distribution by Sentiment")
    fig_pnl = px.box(filtered_df, x='classification', y='total_pnl', color='classification', 
                     title="PnL vs Sentiment", points="outliers")
    st.plotly_chart(fig_pnl, use_container_width=True)

with col_b:
    st.subheader("Trade Frequency vs Sentiment")
    fig_freq = px.histogram(filtered_df, x='classification', y='trade_count', histfunc='avg', 
                            color='classification', title="Average Daily Trades")
    st.plotly_chart(fig_freq, use_container_width=True)

# Row 3: Clustering
st.divider()
st.subheader("👤 Trader Behavioral Archetypes (Clustering)")
col_c, col_d = st.columns([1, 2])

with col_c:
    st.write("Clusters found based on Trade Frequency, Win Rate, and Size.")
    st.dataframe(clusters.groupby('cluster')[['trade_count', 'win_rate', 'avg_trade_size']].mean())

with col_d:
    fig_cluster = px.scatter(clusters, x='trade_count', y='total_pnl', color='cluster', 
                             size='avg_trade_size', hover_data=['Account'],
                             title="Trader Segmentation: PnL vs Activity")
    st.plotly_chart(fig_cluster, use_container_width=True)

st.markdown("---")
st.markdown("Developed for Primetrade.ai Intern Assignment")
