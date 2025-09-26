# How to Use the Diabetes Prediction Model

## Method 1: Interactive Mode (Single Patient)

Run the interactive prediction script to enter patient data step by step:

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run interactive prediction
python src\diabetes\predict.py --interactive
```

The script will prompt you for each feature:
- **Pregnancies**: Number of pregnancies (0-17)
- **Glucose**: Plasma glucose concentration (70-200 mg/dL)
- **BloodPressure**: Diastolic blood pressure (40-120 mmHg)
- **SkinThickness**: Triceps skin fold thickness (10-100 mm)
- **Insulin**: 2-Hour serum insulin (15-846 μU/mL)
- **BMI**: Body mass index (15-70 kg/m²)
- **DiabetesPedigreeFunction**: Diabetes pedigree function (0.08-2.42)
- **Age**: Age in years (21-81)

## Method 2: Batch Prediction (Multiple Patients)

Create a CSV file with patient data and run batch prediction:

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run batch prediction
python src\diabetes\predict.py --csv your_patients.csv --output results.csv
```

### CSV Format Required:
Your CSV file must have these columns:
```
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age
0,100,70,20,80,25.0,0.5,30
2,120,80,25,100,28.5,0.6,35
```

### Example Results:
The output CSV will include:
- Original patient data
- **Prediction**: 0 (Non-diabetic) or 1 (Diabetic)
- **Prediction_Label**: "Non-diabetic" or "Diabetic"
- **Probability_Non_Diabetic**: Probability of being non-diabetic (0-1)
- **Probability_Diabetic**: Probability of being diabetic (0-1)
- **Confidence**: Highest probability (model confidence)

## Sample Data

Use the provided `sample_patients.csv` file as a template:

```powershell
python src\diabetes\predict.py --csv sample_patients.csv --output predictions.csv
```

## Model Performance

- **Best Model**: Logistic Regression
- **Cross-validation Accuracy**: 78.8%
- **Test Accuracy**: 69.5%
- **Model Confidence**: Shows how certain the model is about its prediction

## Important Notes

⚠️ **Medical Disclaimer**: This is a research/educational model. Always consult healthcare professionals for medical decisions.

✅ **Non-invasive**: Uses only basic physiological measurements
✅ **Cost-effective**: No expensive lab tests required
✅ **Fast**: Instant predictions once data is entered

## Troubleshooting

If you get import errors, make sure you:
1. Are in the correct directory
2. Have activated the virtual environment: `.\.venv\Scripts\Activate.ps1`
3. Have installed dependencies: `pip install -r requirements.txt`
