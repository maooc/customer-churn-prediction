# 客户流失预测系统

基于 scikit-learn 的客户流失预测系统，提供完整的模型训练和 REST API 服务。

## 项目结构

```
customer-churn-prediction/
├── app.py              # Flask API 服务
├── train.py            # 模型训练脚本
├── generate_data.py    # 数据生成脚本
├── requirements.txt    # Python 依赖
├── Dockerfile          # Docker 配置
├── datasets/           # 数据目录
│   ├── train.csv
│   └── test.csv
└── models/             # 模型目录
    ├── model.joblib
    ├── scaler.joblib
    ├── label_encoders.joblib
    └── metadata.json
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 生成数据

```bash
python generate_data.py
```

### 3. 训练模型

```bash
python train.py
```

训练完成后会生成：
- `models/model.joblib` - 最佳模型
- `models/scaler.joblib` - 数据标准化器
- `models/label_encoders.joblib` - 标签编码器
- `confusion_matrix.png` - 混淆矩阵
- `roc_curve.png` - ROC 曲线
- `feature_importance.png` - 特征重要性

### 4. 启动 API 服务

```bash
python app.py
```

服务将在 `http://localhost:5000` 启动。

## API 接口

### 健康检查

```
GET /health
```

响应：
```json
{
  "status": "healthy",
  "model": "loaded"
}
```

### 单条预测

```
POST /predict
```

请求体：
```json
{
  "CreditScore": 650,
  "Geography": "France",
  "Gender": "Male",
  "Age": 35,
  "Tenure": 5,
  "Balance": 50000.0,
  "NumOfProducts": 2,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 80000.0
}
```

响应：
```json
{
  "success": true,
  "result": {
    "prediction": 0,
    "prediction_label": "留存",
    "probability": 0.15,
    "risk_level": "低风险"
  }
}
```

### 批量预测

```
POST /batch_predict
```

请求体：
```json
[
  {...},
  {...}
]
```

### 模型信息

```
GET /model_info
```

## Docker 部署

### 构建镜像

```bash
docker build -t churn-prediction .
```

### 运行容器

```bash
docker run -d -p 5000:5000 churn-prediction
```

## 数据集说明

| 特征 | 说明 |
|------|------|
| CreditScore | 信用评分 (300-850) |
| Geography | 地理位置 (France/Germany/Spain) |
| Gender | 性别 (Male/Female) |
| Age | 年龄 |
| Tenure | 在网时长 (年) |
| Balance | 账户余额 |
| NumOfProducts | 产品数量 (1-4) |
| HasCrCard | 是否有信用卡 (0/1) |
| IsActiveMember | 是否活跃会员 (0/1) |
| EstimatedSalary | 预估薪资 |
| Exited | 是否流失 (目标变量) |

## 模型说明

系统会自动比较以下模型并选择最佳：
- Logistic Regression
- Random Forest
- Gradient Boosting
- SVM

对最佳模型进行超参数调优，输出评估指标包括：
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1 分数
- ROC AUC
