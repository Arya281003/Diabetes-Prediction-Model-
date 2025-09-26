# Diabetes Prediction Model - Usage Examples

## Quick Start Guide

### 1. Interactive Mode (Single Patient)
```bash
python src\diabetes\predict.py --interactive
```

**Example Session:**
```
=== Diabetes Prediction Model ===
Enter patient data (press Enter for default values):

Pregnancies Number of pregnancies (0-17): [0] 2
Glucose Plasma glucose concentration (70-200 mg/dL): [100] 150
BloodPressure Diastolic blood pressure (40-120 mmHg): [70] 85
SkinThickness Triceps skin fold thickness (10-100 mm): [20] 30
Insulin 2-Hour serum insulin (15-846 μU/mL): [80] 120
BMI Body mass index (15-70 kg/m²): [25] 32
DiabetesPedigreeFunction Diabetes pedigree function (0.08-2.42): [0.5] 0.8
Age Age in years (21-81): [30] 45

==================================================   
PATIENT DATA SUMMARY:
Pregnancies: 2.0
Glucose: 150.0
BloodPressure: 85.0
SkinThickness: 30.0
Insulin: 120.0
BMI: 32.0
DiabetesPedigreeFunction: 0.8
Age: 45.0

==================================================   
PREDICTION RESULTS:
Prediction: Diabetic
Confidence: 55.0%
Probability of being Non-diabetic: 45.0%
Probability of being Diabetic: 55.0%

⚠️ RECOMMENDATION: Consult with a healthcare professional for further evaluation.
```

### 2. Batch Mode (Multiple Patients)

**Step 1: Create your patient data CSV**
```csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age
0,100,70,20,80,25.0,0.5,30
2,120,80,25,100,28.5,0.6,35
1,150,90,30,120,32.0,0.8,45
3,180,95,35,150,35.0,1.2,50
```

**Step 2: Run batch prediction**
```bash
python src\diabetes\predict.py --csv your_patients.csv --output results.csv
```

**Step 3: View results**
```csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Prediction,Prediction_Label,Probability_Non_Diabetic,Probability_Diabetic,Confidence
0,100,70,20,80,25.0,0.5,30,0,Non-diabetic,0.9468746641438597,0.053125335856140314,0.9468746641438597
2,120,80,25,100,28.5,0.6,35,0,Non-diabetic,0.8071370891837945,0.19286291081620555,0.8071370891837945
1,150,90,30,120,32.0,0.8,45,1,Diabetic,0.44954783307407264,0.5504521669259274,0.5504521669259274
3,180,95,35,150,35.0,1.2,50,1,Diabetic,0.09915523340615295,0.900844766593847,0.900844766593847
```

## Understanding the Results

### Prediction Columns:
- **Prediction**: 0 = Non-diabetic, 1 = Diabetic
- **Prediction_Label**: "Non-diabetic" or "Diabetic"
- **Probability_Non_Diabetic**: Probability of being non-diabetic (0-1)
- **Probability_Diabetic**: Probability of being diabetic (0-1)
- **Confidence**: Highest probability (model's confidence level)

### Confidence Levels:
- **> 80%**: High confidence prediction
- **60-80%**: Moderate confidence
- **< 60%**: Low confidence (consider additional evaluation)

## Sample Patient Scenarios

### Low Risk Patient
```
Pregnancies: 0, Glucose: 100, BloodPressure: 70, SkinThickness: 20
Insulin: 80, BMI: 25, DiabetesPedigreeFunction: 0.5, Age: 30
Result: Non-diabetic (94.7% confidence)
```

### High Risk Patient
```
Pregnancies: 3, Glucose: 180, BloodPressure: 95, SkinThickness: 35
Insulin: 150, BMI: 35, DiabetesPedigreeFunction: 1.2, Age: 50
Result: Diabetic (90.1% confidence)
```

## Model Performance
- **Algorithm**: Logistic Regression
- **Cross-validation Accuracy**: 78.8%
- **Test Accuracy**: 69.5%
- **Dataset**: Pima Indians Diabetes Dataset (UCI ML Repository)

## Important Notes
⚠️ **Medical Disclaimer**: This is a research/educational model. Always consult healthcare professionals for medical decisions.

✅ **Non-invasive**: Uses only basic physiological measurements
✅ **Cost-effective**: No expensive lab tests required
✅ **Fast**: Instant predictions once data is entered
