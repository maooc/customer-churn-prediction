from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
import os

app = Flask(__name__)
CORS(app)

MODEL_DIR = os.environ.get('MODEL_DIR', 'models')

class ChurnPredictorAPI:
    def __init__(self, model_dir):
        self.model = joblib.load(f'{model_dir}/model.joblib')
        self.scaler = joblib.load(f'{model_dir}/scaler.joblib')
        self.label_encoders = joblib.load(f'{model_dir}/label_encoders.joblib')
        
        with open(f'{model_dir}/metadata.json', 'r') as f:
            self.metadata = json.load(f)
    
    def preprocess(self, data):
        df = pd.DataFrame([data])
        
        categorical_cols = ['Geography', 'Gender']
        for col in categorical_cols:
            if col in self.label_encoders:
                df[col] = self.label_encoders[col].transform(df[col])
        
        numerical_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 
                         'NumOfProducts', 'EstimatedSalary']
        df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        
        feature_order = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure',
                        'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember',
                        'EstimatedSalary']
        
        return df[feature_order]
    
    def predict(self, data):
        X = self.preprocess(data)
        
        prediction = int(self.model.predict(X)[0])
        probability = float(self.model.predict_proba(X)[0, 1])
        
        return {
            'prediction': prediction,
            'prediction_label': '流失' if prediction == 1 else '留存',
            'probability': probability,
            'risk_level': self._get_risk_level(probability)
        }
    
    def _get_risk_level(self, prob):
        if prob >= 0.7:
            return '高风险'
        elif prob >= 0.4:
            return '中风险'
        else:
            return '低风险'

predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = ChurnPredictorAPI(MODEL_DIR)
    return predictor

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        required_fields = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure',
                          'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember',
                          'EstimatedSalary']
        
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({
                'error': f'缺少必要字段: {missing_fields}'
            }), 400
        
        result = get_predictor().predict(data)
        
        return jsonify({
            'success': True,
            'result': result
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({
                'error': '请求数据必须是数组格式'
            }), 400
        
        results = []
        for item in data:
            result = get_predictor().predict(item)
            results.append(result)
        
        return jsonify({
            'success': True,
            'results': results,
            'total': len(results)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    return jsonify({
        'model_name': get_predictor().metadata['model_name'],
        'feature_names': get_predictor().metadata['feature_names'],
        'api_version': '1.0.0'
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
