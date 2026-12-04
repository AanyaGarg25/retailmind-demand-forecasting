# RetailMind 📦
### Machine Learning-Based Demand Forecasting and Inventory Intelligence System

RetailMind is a machine-learning-based retail decision-support system that helps businesses forecast product demand, monitor inventory risks, identify product patterns, and make data-driven inventory decisions.

## 🚀 Key Features

- **Demand Forecasting:** Predicts product demand using Random Forest and XGBoost.
- **Inventory Intelligence:** Identifies stock shortages and overstocking risks and generates reorder recommendations.
- **Product Clustering:** Groups similar store-product combinations using Hierarchical Clustering and DBSCAN.
- **Association Rule Mining:** Discovers frequently purchased product combinations using the Apriori algorithm.
- **Interactive Dashboard:** Visualizes analytical results through Streamlit.
- **REST API:** Provides access to inventory and forecasting outputs through FastAPI.

## 🛠️ Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Clustering:** Hierarchical Clustering, DBSCAN
- **Association Mining:** Apriori, mlxtend
- **Dashboard:** Streamlit
- **Backend:** FastAPI
- **Visualization:** Matplotlib, Seaborn

## 📊 Dataset

RetailMind uses two datasets:

1. **Retail Store Inventory Dataset:** 73,100 records covering 5 stores, 20 products and 5 categories (2022–2024).
2. **UCI Online Retail Dataset:** Used for transaction-based association rule mining.

The inventory dataset is demonstration data, so results are experimental rather than validated real-world retail performance.

## 🤖 Machine Learning Results

### Demand Forecasting

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| MAE | 68.93 | 69.00 |
| RMSE | 88.17 | 88.32 |
| R² Score | 0.3333 | 0.3311 |

Random Forest achieved approximately **42.36% lower MAE** than the previous-day sales baseline.

### Other Analytical Results

- **Inventory Intelligence:** Classified 100 store-product combinations and generated reorder recommendations.
- **Hierarchical Clustering:** Identified 3 clusters.
- **DBSCAN:** Identified 18 potential outliers.
- **Association Rule Mining:** Generated 1,883 frequent itemsets and 1,620 association rules, including 771 strong rules.

## 📂 Project Structure

```text
RetailMind/
├── api/
├── assets/
├── data/
├── models/
├── notebooks/
├── reports/
├── streamlit_app/
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Execution

**1. Clone the repository**

```bash
git clone <your-repository-url>
cd RetailMind
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
pip install openpyxl mlxtend
```

**4. Run the Streamlit dashboard**

```bash
python -m streamlit run streamlit_app/app.py
```

**5. Run the FastAPI backend**

```bash
python -m uvicorn api.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

*Note: Required datasets, model files and precomputed reports must be available before running the application.*

## ⚠️ Limitations

- Forecasting results require validation on real-world retail data.
- Inventory thresholds use configurable demonstration assumptions.
- Clustering results show relatively weak separation.
- Dashboard and API currently use precomputed outputs rather than live model inference.

## 🔮 Future Improvements

- Real-time model inference.
- Improved forecasting and model optimization.
- Better inventory optimization strategies.
- Integration with real-world retail datasets.

---

**Project:** RetailMind  
**Domain:** Machine Learning | Retail Analytics | Demand Forecasting | Inventory Intelligence  
**Type:** Academic Project
