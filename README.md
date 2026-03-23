# 🛒 RetailIQ — Retail Sales ML Dashboard

## Project Structure
```
project/
├── app.py                       ← Streamlit dashboard (run this)
├── Retail_Sales_Analysis.ipynb  ← Jupyter notebook (run all cells)
├── data/
│   └── retail_sales_dataset.csv
├── src/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── regression.py
│   └── logger.py
├── models/                      ← auto-created when app runs
└── output/                      ← all charts + TXT auto-saved here
```

## How to Run

### Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
- Go to **💾 Export Outputs** page in the sidebar
- Click **"Generate & Save All Charts + Insights TXT"**
- All 5 PNGs + `project_insights.txt` → saved to `output/` folder

### Jupyter Notebook
```bash
jupyter notebook Retail_Sales_Analysis.ipynb
```
- `Kernel → Restart & Run All`
- Every chart PNG + `project_insights.txt` → auto-saved to `output/`

## Output Files Generated
| File | Description |
|------|-------------|
| `chart1_eda_overview.png` | 5-panel EDA dashboard |
| `chart2_category_gender.png` | Revenue by category & gender |
| `chart3_correlation_scatter.png` | Correlation heatmap + scatter |
| `chart4_model_comparison.png` | R², MAE, RMSE model comparison |
| `chart5_model_insights.png` | Actual vs Predicted + sensitivity |
| `project_insights.txt` | Full insights + KPIs + ML results |

## 3 Key Business Insights
1. **Electronics & Clothing** drive ~66% of revenue
2. **Age 26–50** is the highest-value customer segment
3. **Quantity** is the strongest predictor of Total Amount
