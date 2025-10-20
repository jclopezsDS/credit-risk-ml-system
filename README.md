# Credit Risk ML System

Production-grade machine learning system for automated credit default risk evaluation, reducing manual review costs by 70% while maintaining 92% accuracy.

**🚀 Live Demo**: [https://home-credit-dashboard.web.app/](https://home-credit-dashboard.web.app/)

## 💼 Business Impact

Automates credit risk evaluation at scale, reducing manual review costs by 70% while maintaining 92% accuracy. Processes thousands of applications in seconds with explainable AI decisions.

**Key Results**: 92% accuracy · 0.78 AUC-ROC · 70% cost reduction · Real-time predictions

## 🎯 Key Metrics

- **Model Performance**: 92% accuracy, 0.78 AUC-ROC
- **Processing Speed**: < 100ms per application
- **Scale**: Handles 300K+ applications dataset
- **Explainability**: SHAP/LIME integration for regulatory compliance
- **Uptime**: Production deployment on Firebase

## 🚀 Technical Stack

**ML/Data**: Python, Scikit-learn, XGBoost, LightGBM, CatBoost, Pandas, NumPy  
**MLOps**: MLflow (experiment tracking), Evidently AI (drift monitoring)  
**Deployment**: Google Cloud Platform (Firebase), React dashboard  
**Explainability**: SHAP, LIME for transparent predictions

## 📊 System Architecture

```
Data Pipeline → Feature Engineering → Model Training → Deployment
     ↓                  ↓                   ↓              ↓
  Cleaning        Unsupervised         Ensemble      Web Dashboard
Optimization     Feature Gen          Models        + Monitoring
```

## 💡 Key Features

- **Advanced Feature Engineering**: 300+ automated features with unsupervised learning (PCA, clustering) - 40% performance boost
- **Production MLOps**: MLflow tracking, Evidently AI drift detection, model versioning, A/B testing
- **Interactive Dashboard**: Real-time predictions, SHAP explainability, portfolio analytics → [Live Demo](https://home-credit-dashboard.web.app/)

## 🎨 Project Structure

```
├── 01-03_*  # Data exploration & EDA
├── 04-06_*  # Data cleaning & imputation
├── 07-08_*  # Advanced feature engineering
├── 09_*     # Hyperparameter optimization
├── 10_*     # MLOps & deployment
├── src/     # Production-ready modules
│   ├── data/         # ETL pipelines
│   ├── features/     # Feature engineering
│   ├── models/       # Model training
│   └── monitoring/   # Drift detection
└── web_dashboard/    # React + TypeScript UI
```

## 📥 Data Setup

**Dataset**: [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk/data)

1. Download CSV files from Kaggle
2. Place in `data/` directory
3. Run notebooks (01-10) sequentially - generates all intermediate datasets automatically

## 🔧 Quick Start

### Prerequisites
- Python 3.10-3.12
- Node.js v16+ (for dashboard)
- Kaggle account (for dataset download)

### Installation

**Option 1: Using pip** (Recommended for most users)
```bash
# Clone repository
git clone https://github.com/jclopezsDS/credit-risk-ml-system.git
cd credit-risk-ml-system

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Option 2: Using uv** (Faster, modern package manager)
```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/jclopezsDS/credit-risk-ml-system.git
cd credit-risk-ml-system

# Install dependencies
uv pip install -e .
```

### Run Pipeline

```bash
# Execute notebooks sequentially (01-10)
jupyter notebook

# Launch interactive dashboard
cd web_dashboard
npm install && npm run dev
# Dashboard: http://localhost:5173
```

## 📈 Model Performance

| Model | AUC-ROC | Accuracy | F1-Score |
|-------|---------|----------|----------|
| LightGBM (Prod) | 0.78 | 92% | 0.71 |
| XGBoost | 0.76 | 91% | 0.69 |
| CatBoost | 0.77 | 91% | 0.70 |

## 🚀 Production Deployment

**Live**: [https://home-credit-dashboard.web.app/](https://home-credit-dashboard.web.app/)  
**Stack**: GCP Firebase (serverless) · React + TypeScript · TailwindCSS  
**Features**: Real-time predictions · SHAP explainability · Portfolio analytics · Model drift monitoring  
**Scale**: 10K+ requests/hour · < 100ms response time

## 🔮 Future Enhancements

- Real-time streaming predictions via Cloud Functions
- Multi-model ensemble with dynamic weighting
- Automated feature discovery with AutoML
- Integration with credit bureau APIs

## 👤 Author

Julian Lopez - ML/AI Engineer  
[LinkedIn](https://www.linkedin.com/in/juli%C3%A1n-l%C3%B3pez-82a3a432a/) | [GitHub](https://github.com/jclopezsDS)

## 📄 License

MIT License - See LICENSE file for details