import numpy as np
import pandas as pd
import os

def generate_customer_data(n_samples=5000, seed=42):
    np.random.seed(seed)
    
    customer_ids = [f'CUST_{i:05d}' for i in range(1, n_samples + 1)]
    
    credit_scores = np.random.randint(300, 850, n_samples)
    
    geography = np.random.choice(['France', 'Germany', 'Spain'], n_samples, p=[0.4, 0.3, 0.3])
    
    gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.55, 0.45])
    
    age = np.random.normal(40, 12, n_samples).astype(int)
    age = np.clip(age, 18, 92)
    
    tenure = np.random.randint(0, 11, n_samples)
    
    balance = np.random.exponential(50000, n_samples)
    balance = np.where(np.random.random(n_samples) < 0.3, 0, balance)
    
    num_of_products = np.random.choice([1, 2, 3, 4], n_samples, p=[0.5, 0.4, 0.08, 0.02])
    
    has_cr_card = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    
    is_active_member = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
    
    estimated_salary = np.random.uniform(10000, 200000, n_samples)
    
    churn_prob = np.zeros(n_samples)
    
    churn_prob += (850 - credit_scores) / 1000 * 0.2
    
    churn_prob += np.where(geography == 'Germany', 0.15, 0)
    
    churn_prob += np.where(gender == 'Female', 0.05, 0)
    
    churn_prob += np.where(age > 50, 0.1, 0)
    churn_prob += np.where(age < 25, 0.05, 0)
    
    churn_prob += np.where(tenure < 2, 0.1, 0)
    churn_prob += np.where(tenure > 8, -0.05, 0)
    
    churn_prob += np.where(balance == 0, 0.1, 0)
    churn_prob += np.where(balance > 100000, 0.05, 0)
    
    churn_prob += np.where(num_of_products == 1, 0.15, 0)
    churn_prob += np.where(num_of_products >= 3, 0.2, 0)
    
    churn_prob += np.where(has_cr_card == 0, 0.05, 0)
    
    churn_prob += np.where(is_active_member == 0, 0.15, 0)
    
    churn_prob += np.where(estimated_salary < 30000, 0.05, 0)
    
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    
    exited = (np.random.random(n_samples) < churn_prob).astype(int)
    
    df = pd.DataFrame({
        'CustomerId': customer_ids,
        'CreditScore': credit_scores,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary,
        'Exited': exited
    })
    
    return df

if __name__ == '__main__':
    os.makedirs('datasets', exist_ok=True)
    
    train_data = generate_customer_data(n_samples=5000, seed=42)
    train_data.to_csv('datasets/train.csv', index=False)
    print(f"训练集已生成: {len(train_data)} 条记录")
    print(f"流失率: {train_data['Exited'].mean():.2%}")
    
    test_data = generate_customer_data(n_samples=1000, seed=123)
    test_data.to_csv('datasets/test.csv', index=False)
    print(f"测试集已生成: {len(test_data)} 条记录")
    print(f"流失率: {test_data['Exited'].mean():.2%}")
    
    print("\n数据集特征:")
    print(train_data.describe())
    print("\n流失分布:")
    print(train_data['Exited'].value_counts())
