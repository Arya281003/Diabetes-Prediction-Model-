# 🩺 Diabetes Prediction Model

A machine learning model that predicts diabetes risk using non-invasive physiological measurements. Built with Python, Pandas, and Scikit-learn.

## 🚀 Quick Start

### 1. Setup Environment
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Make Predictions

#### Interactive Mode (Single Patient)
```powershell
python src\diabetes\predict.py --interactive
```

#### Batch Mode (Multiple Patients)
```powershell
python src\diabetes\predict.py --csv sample_patients.csv --output results.csv
```

## 📊 Model Performance
- **Algorithm**: Logistic Regression
- **Cross-validation Accuracy**: 78.8%
- **Test Accuracy**: 69.5%
- **Dataset**: Pima Indians Diabetes Dataset (UCI ML Repository)

## 📁 Project Structure
```
├── src/diabetes/          # Main source code
│   ├── predict.py        # Prediction interface
│   ├── train.py          # Model training
│   ├── models.py         # ML models
│   └── data.py           # Data processing
├── artifacts/            # Trained models & metrics
├── data/                 # Dataset (auto-downloaded)
├── sample_patients.csv   # Example patient data
└── requirements.txt      # Dependencies
```

## 🎯 Features
- ✅ **Non-invasive**: Uses basic physiological measurements
- ✅ **Fast**: Instant predictions
- ✅ **Confidence Scores**: Shows prediction reliability
- ✅ **Batch Processing**: Handle multiple patients
- ✅ **Interactive Mode**: Step-by-step input

## 📖 Usage Examples
See [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md) for detailed examples and sample outputs.

## ⚠️ Medical Disclaimer
This is a research/educational model. Always consult healthcare professionals for medical decisions.

## 🔧 Development

### Train New Models
```powershell
python -m diabetes.train --data data/diabetes.csv --out artifacts
```

### Model Comparison
The project compares:
- Logistic Regression (best performer)
- Decision Tree
- Random Forest  
- SVM

## 📋 Requirements
- Python 3.7+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- joblib
- requests

