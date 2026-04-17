import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
import joblib
import os
import json

class ChurnPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        print(f"加载数据: {len(df)} 条记录")
        return df
    
    def preprocess(self, df, fit=False):
        df = df.copy()
        
        if 'CustomerId' in df.columns:
            df = df.drop('CustomerId', axis=1)
        
        categorical_cols = ['Geography', 'Gender']
        
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col])
            else:
                df[col] = self.label_encoders[col].transform(df[col])
        
        numerical_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 
                         'NumOfProducts', 'EstimatedSalary']
        
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
            self.feature_names = df.columns.tolist()
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        
        return df
    
    def train_models(self, X_train, y_train):
        print("\n开始训练模型...")
        
        self.models = {
            'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n训练 {name}...")
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
            print(f"交叉验证 F1 分数: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            model.fit(X_train, y_train)
            results[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
        
        best_name = max(results, key=lambda x: results[x]['cv_mean'])
        self.best_model = self.models[best_name]
        self.best_model_name = best_name
        
        print(f"\n最佳模型: {best_name}")
        
        return results
    
    def tune_hyperparameters(self, X_train, y_train):
        print(f"\n对 {self.best_model_name} 进行超参数调优...")
        
        if self.best_model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
        elif self.best_model_name == 'GradientBoosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'max_depth': [3, 5]
            }
        else:
            print("当前最佳模型不需要调优")
            return
        
        grid_search = GridSearchCV(
            self.best_model, param_grid, cv=5, scoring='f1', n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        self.best_model = grid_search.best_estimator_
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳 F1 分数: {grid_search.best_score_:.4f}")
    
    def evaluate(self, X_test, y_test):
        y_pred = self.best_model.predict(X_test)
        y_prob = self.best_model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_prob)
        }
        
        print("\n模型评估结果:")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1 分数: {metrics['f1']:.4f}")
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
        
        print("\n分类报告:")
        print(classification_report(y_test, y_pred))
        
        self.plot_confusion_matrix(y_test, y_pred)
        self.plot_roc_curve(y_test, y_prob)
        self.plot_feature_importance()
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=150)
        plt.close()
        print("混淆矩阵已保存: confusion_matrix.png")
    
    def plot_roc_curve(self, y_true, y_prob):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('假正率')
        plt.ylabel('真正率')
        plt.title('ROC 曲线')
        plt.legend()
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=150)
        plt.close()
        print("ROC曲线已保存: roc_curve.png")
    
    def plot_feature_importance(self):
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            indices = np.argsort(importance)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title('特征重要性')
            plt.bar(range(len(importance)), importance[indices])
            plt.xticks(range(len(importance)), 
                      [self.feature_names[i] for i in indices], rotation=45)
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=150)
            plt.close()
            print("特征重要性图已保存: feature_importance.png")
    
    def save_model(self, model_dir='models'):
        os.makedirs(model_dir, exist_ok=True)
        
        joblib.dump(self.best_model, f'{model_dir}/model.joblib')
        joblib.dump(self.scaler, f'{model_dir}/scaler.joblib')
        joblib.dump(self.label_encoders, f'{model_dir}/label_encoders.joblib')
        
        metadata = {
            'model_name': self.best_model_name,
            'feature_names': self.feature_names
        }
        with open(f'{model_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f)
        
        print(f"\n模型已保存到 {model_dir}/")
    
    def load_model(self, model_dir='models'):
        self.best_model = joblib.load(f'{model_dir}/model.joblib')
        self.scaler = joblib.load(f'{model_dir}/scaler.joblib')
        self.label_encoders = joblib.load(f'{model_dir}/label_encoders.joblib')
        
        with open(f'{model_dir}/metadata.json', 'r') as f:
            metadata = json.load(f)
            self.best_model_name = metadata['model_name']
            self.feature_names = metadata['feature_names']
        
        print(f"模型已从 {model_dir}/ 加载")
    
    def predict(self, data):
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        df = self.preprocess(df, fit=False)
        
        prediction = self.best_model.predict(df)
        probability = self.best_model.predict_proba(df)[:, 1]
        
        return {
            'prediction': int(prediction[0]),
            'probability': float(probability[0])
        }

def main():
    predictor = ChurnPredictor()
    
    train_df = predictor.load_data('datasets/train.csv')
    test_df = predictor.load_data('datasets/test.csv')
    
    X_train = train_df.drop('Exited', axis=1)
    y_train = train_df['Exited']
    X_test = test_df.drop('Exited', axis=1)
    y_test = test_df['Exited']
    
    X_train = predictor.preprocess(X_train, fit=True)
    X_test = predictor.preprocess(X_test, fit=False)
    
    predictor.train_models(X_train, y_train)
    
    predictor.tune_hyperparameters(X_train, y_train)
    
    metrics = predictor.evaluate(X_test, y_test)
    
    predictor.save_model()
    
    print("\n训练完成!")
    return predictor

if __name__ == '__main__':
    main()
