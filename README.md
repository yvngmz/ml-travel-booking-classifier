# ML Travel Booking Predictor

A machine learning-powered web application that predicts travel booking intentions for travel agencies. Built with Streamlit and trained on real customer data.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange)
![Pandas](https://img.shields.io/badge/Pandas-1.5+-blue?logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **CSV Upload**: Upload customer data with automatic format validation
- **ML Predictions**: Automatically applies trained regression model
- **Interactive Dashboard**: Real-time visualizations with Plotly
- **Sortable Results Table**: Filter and sort predictions
- **Export Results**: Download predictions in CSV format
- **Targeted Export**: Export only customers likely to book

## Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation & Run (5 min)

1. **Clone the repository**
```bash
git clone https://github.com/yvngmz/ml-travel-predictor.git
cd ml-travel-predictor
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
streamlit run app.py
```

The app will open in your browser at: `http://localhost:8501`

### Test with Sample Data

Use the provided sample data to test the application:
1. Open the app in your browser
2. Click **"Choose a CSV file"** in the sidebar
3. Select `data/exemple_clients.csv`
4. Click **"Launch Predictions"**
5. Explore the dashboard

## Dataset Format

Your CSV file must contain these columns:

| Column | Type | Description |
|--------|------|-------------|
| `genre` | string | 'Homme' or 'Femme' |
| `destination_preferee` | string | Customer's preferred destination |
| `age` | int | Age (18-100) |
| `revenu_estime` | float | Estimated income |
| `frequence_annuelle` | int | Annual travel frequency |
| `nb_voyages` | int | Total number of travels |
| `revenu_par_voyage` | float | Average income per travel |
| `voyages_par_an` | float | Average travels per year |
| `categorie_age` | string | 'Jeune', 'Adulte', 'Senior' |
| `is_client_fidele` | bool | Loyal customer status |
| `destination_populaire` | bool | Popular destination status |
| `frequence_cat` | string | 'Rare', 'Moyenne', 'Fréquente' |
| `nom` | string | Customer name (optional) |
| `email` | string | Customer email (optional) |

## Usage

### 1. Upload CSV File
- Click "Choose a CSV file" in the sidebar
- Select your customer data file
- Format is automatically validated

### 2. Run Predictions
- Once validated, click "Launch Predictions"
- Results will display automatically

### 3. Explore Dashboard
- **Metrics**: Summary statistics
- **Charts**: Interactive visualizations
- **Table**: Detailed, filterable predictions
- **Export**: Download results

## Test with Sample Data

Use the provided `data/exemple_clients.csv` to test:

```bash
streamlit run app.py
# Upload data/exemple_clients.csv
# Click "Launch Predictions"
# Explore the dashboard!
```

## Visualizations

- **Prediction Distribution** (pie chart)
- **Probability Distribution** (histogram)
- **Top 10 Customers** (horizontal bar chart)
- **Risk Levels** (vertical bar chart)

## Export Options

- **Full Table**: All customers with predictions
- **Likely Customers**: Only customers with positive predictions

## Project Structure

```
ml-travel-predictor/
├── app.py                          # Main Streamlit app
├── run.py                          # Alternative entry point
├── requirements.txt                 # Python dependencies
├── models/
│   └── modele_reservation_complet.pkl  # Trained ML model (included)
├── notebooks/
│   └── reservation_clients_pipeline.ipynb  # Training notebook
├── data/
│   ├── exemple_clients.csv         # Sample data for testing (10 rows)
│   └── clients_clean_bdd.csv       # Demo dataset (10,000 rows, fictitious data)
└── README.md                       # This file
```

## Data & Model Information

### Dataset
- **Source**: Fictitious demo data generated for portfolio demonstration
- **Size**: 10,000 customer records with 21 features
- **Content**: Completely anonymized and synthetic data
- **Purpose**: Demonstrate ML model functionality for travel booking prediction

### ML Model
- **Algorithm**: Logistic Regression with preprocessing pipeline
- **Features**: 12 customer attributes including demographics, travel history, and preferences
- **Size**: ~6 KB (compressed sklearn pipeline)
- **Status**: Included in repository for immediate testing
- **Reproduction**: Use the notebook in `notebooks/` to recreate the model

## Customization

- **Colors**: Modify in `app.py` (Plotly section)
- **Thresholds**: Adjust in `create_predictions_table()`
- **Metrics**: Customize displayed metrics in dashboard

## Troubleshooting

### "Model not found" error
- Ensure `models/modele_reservation_complet.pkl` exists
- Check that the training notebook was fully executed

### "Missing columns" error
- Verify CSV contains all required columns
- Use `data/exemple_clients.csv` as reference

### Display issues
- Refresh the page
- Update Streamlit: `pip install streamlit --upgrade`

## Machine Learning Details

- **Algorithm**: Logistic Regression
- **Features**: 12 customer attributes
- **Training**: Real customer data from travel agency
- **Output**: Booking probability (0-1)

## License

MIT License - feel free to use this project for learning or commercial purposes.

## Author

**Zakaria Farach**
- LinkedIn: [mohamed-zakariafarach](https://linkedin.com/in/mohamed-zakariafarach)
- GitHub: [@yvngmz](https://github.com/yvngmz)

## Contributing

Contributions, issues, and feature requests are welcome!

---

**Bonne utilisation !**
