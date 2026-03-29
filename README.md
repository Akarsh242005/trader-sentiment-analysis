# Trader Performance vs Market Sentiment Analysis 📊

This project analyzes the relationship between Bitcoin market sentiment (Fear/Greed) and trader behavior/performance on the Hyperliquid platform.

## 🚀 Key Insights
- **Performance Paradox**: Traders in this dataset achieved higher PnL and Win Rates during "Fear" regimes compared to "Greed" regimes.
- **Behavioral Surge**: Trade frequency increases by over 300% during Fear periods, driven by high-volatility scavenging.
- **Bias Shift**: Greed periods see an extreme Long bias, while Fear periods lead to more balanced, hedged positioning.

## 📂 Project Structure
- `data/`: Raw and processed datasets.
- `output/`: Generated visualizations and summary statistics.
- `data_prep.py`: Cleans and aligns sentiment/trader datasets.
- `analysis.py`: Performs statistical analysis and generates charts.
- `clustering.py`: Clusters traders into behavioral archetypes (Scalpers, Whales, Retail).
- `dashboard.py`: Streamlit-based interactive exploration tool.
- `README.md`: Project overview and instructions.

## 🛠️ Setup & Usage

### 1. Install Dependencies
```bash
pip install pandas matplotlib seaborn scikit-learn plotly streamlit
```

### 2. Prepare Data
```bash
python data_prep.py
```

### 3. Run Analysis
```bash
python analysis.py
python clustering.py
```

### 4. Launch Dashboard
```bash
streamlit run dashboard.py
```

## 📈 Strategy Recommendations
1. **Volatility Capture (Fear)**: Increase allocation during Fear regimes but tighten stop-loss thresholds.
2. **Greed Mitigation**: Reduce position sizes during Extreme Greed to avoid "crowded trade" decay.

---
Developed for Primetrade.ai Data Science Intern Assignment.
