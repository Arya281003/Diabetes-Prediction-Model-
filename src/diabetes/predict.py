from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd

try:
    from .data import load_diabetes_data
except ImportError:  # running as a script without package context
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_root = os.path.abspath(os.path.join(current_dir, os.pardir))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from diabetes.data import load_diabetes_data  # type: ignore


def get_feature_names() -> list[str]:
    """Get the feature names expected by the model."""
    # Load a sample to get feature names
    X, _ = load_diabetes_data()
    return list(X.columns)


def predict_single_patient(model_path: str, patient_data: Dict[str, float]) -> Dict[str, Any]:
    """
    Predict diabetes for a single patient.
    
    Args:
        model_path: Path to the trained model
        patient_data: Dictionary with patient features
        
    Returns:
        Dictionary with prediction results
    """
    # Load the trained model
    model = joblib.load(model_path)
    
    # Get expected feature names
    feature_names = get_feature_names()
    
    # Create DataFrame with patient data
    patient_df = pd.DataFrame([patient_data])
    
    # Ensure all required features are present
    missing_features = set(feature_names) - set(patient_data.keys())
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")
    
    # Reorder columns to match training data
    patient_df = patient_df[feature_names]
    
    # Make prediction
    prediction = model.predict(patient_df)[0]
    probability = model.predict_proba(patient_df)[0]
    
    return {
        "prediction": int(prediction),
        "prediction_label": "Diabetic" if prediction == 1 else "Non-diabetic",
        "probability_non_diabetic": float(probability[0]),
        "probability_diabetic": float(probability[1]),
        "confidence": float(max(probability))
    }


def interactive_prediction(model_path: str) -> None:
    """Interactive mode for entering patient data."""
    feature_names = get_feature_names()
    
    print("=== Diabetes Prediction Model ===")
    print("Enter patient data (press Enter for default values):")
    print()
    
    # Feature descriptions for user guidance
    feature_descriptions = {
        "Pregnancies": "Number of pregnancies (0-17)",
        "Glucose": "Plasma glucose concentration (70-200 mg/dL)",
        "BloodPressure": "Diastolic blood pressure (40-120 mmHg)",
        "SkinThickness": "Triceps skin fold thickness (10-100 mm)",
        "Insulin": "2-Hour serum insulin (15-846 μU/mL)",
        "BMI": "Body mass index (15-70 kg/m²)",
        "DiabetesPedigreeFunction": "Diabetes pedigree function (0.08-2.42)",
        "Age": "Age in years (21-81)"
    }
    
    patient_data = {}
    
    for feature in feature_names:
        description = feature_descriptions.get(feature, "")
        default_value = ""
        
        # Set reasonable defaults
        if feature == "Pregnancies":
            default_value = "0"
        elif feature == "Glucose":
            default_value = "100"
        elif feature == "BloodPressure":
            default_value = "70"
        elif feature == "SkinThickness":
            default_value = "20"
        elif feature == "Insulin":
            default_value = "80"
        elif feature == "BMI":
            default_value = "25"
        elif feature == "DiabetesPedigreeFunction":
            default_value = "0.5"
        elif feature == "Age":
            default_value = "30"
        
        while True:
            try:
                value_str = input(f"{feature} {description}: [{default_value}] ").strip()
                if not value_str:
                    value_str = default_value
                
                value = float(value_str)
                if value < 0:
                    print("Please enter a non-negative value.")
                    continue
                    
                patient_data[feature] = value
                break
                
            except ValueError:
                print("Please enter a valid number.")
    
    print("\n" + "="*50)
    print("PATIENT DATA SUMMARY:")
    for feature, value in patient_data.items():
        print(f"{feature}: {value}")
    
    print("\n" + "="*50)
    print("PREDICTION RESULTS:")
    
    try:
        results = predict_single_patient(model_path, patient_data)
        
        print(f"Prediction: {results['prediction_label']}")
        print(f"Confidence: {results['confidence']:.1%}")
        print(f"Probability of being Non-diabetic: {results['probability_non_diabetic']:.1%}")
        print(f"Probability of being Diabetic: {results['probability_diabetic']:.1%}")
        
        if results['prediction'] == 1:
            print("\n⚠️  RECOMMENDATION: Consult with a healthcare provider for further evaluation.")
        else:
            print("\n✅ RECOMMENDATION: Continue maintaining a healthy lifestyle.")
            
    except Exception as e:
        print(f"Error making prediction: {e}")


def batch_prediction(model_path: str, csv_path: str, output_path: str) -> None:
    """Batch prediction from CSV file."""
    try:
        # Load patient data from CSV
        df = pd.read_csv(csv_path)
        
        # Load model
        model = joblib.load(model_path)
        feature_names = get_feature_names()
        
        # Ensure all required features are present
        missing_features = set(feature_names) - set(df.columns)
        if missing_features:
            raise ValueError(f"Missing required features in CSV: {missing_features}")
        
        # Reorder columns
        df = df[feature_names]
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)
        
        # Create results DataFrame
        results_df = df.copy()
        results_df['Prediction'] = predictions
        results_df['Prediction_Label'] = ['Diabetic' if p == 1 else 'Non-diabetic' for p in predictions]
        results_df['Probability_Non_Diabetic'] = probabilities[:, 0]
        results_df['Probability_Diabetic'] = probabilities[:, 1]
        results_df['Confidence'] = np.max(probabilities, axis=1)
        
        # Save results
        results_df.to_csv(output_path, index=False)
        print(f"Batch predictions saved to: {output_path}")
        print(f"Processed {len(df)} patients")
        
    except Exception as e:
        print(f"Error in batch prediction: {e}")


def main():
    parser = argparse.ArgumentParser(description="Diabetes prediction for patients")
    parser.add_argument("--model", type=str, default="artifacts/best_model.joblib", 
                       help="Path to trained model")
    parser.add_argument("--interactive", action="store_true", 
                       help="Interactive mode for single patient")
    parser.add_argument("--csv", type=str, 
                       help="CSV file with patient data for batch prediction")
    parser.add_argument("--output", type=str, default="predictions.csv",
                       help="Output file for batch predictions")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Model file not found: {args.model}")
        print("Please train the model first using: python src/diabetes/train.py")
        return
    
    if args.csv:
        # Batch prediction mode
        batch_prediction(args.model, args.csv, args.output)
    else:
        # Interactive mode
        interactive_prediction(args.model)


if __name__ == "__main__":
    main()
