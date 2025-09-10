import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, \
    classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings

warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('Telco-Customer-Churn.csv')

# Data Exploration
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Handle missing values (only TotalCharges has some empty strings)
df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan).astype(float)
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Convert Churn to binary
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})


# Feature engineering
# Create a new feature: tenure_group
def tenure_group(tenure):
    if tenure <= 12:
        return '0-1 Year'
    elif tenure <= 24:
        return '1-2 Years'
    elif tenure <= 36:
        return '2-3 Years'
    elif tenure <= 48:
        return '3-4 Years'
    elif tenure <= 60:
        return '4-5 Years'
    else:
        return '5+ Years'


df['tenure_group'] = df['tenure'].apply(tenure_group)

# Drop customerID as it's not useful for prediction
df.drop('customerID', axis=1, inplace=True)

# Separate features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define numerical and categorical features
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = [col for col in X.columns if col not in numerical_features]

# Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Define models to evaluate
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(random_state=42, probability=True)
}

# Hyperparameter grids for tuning
param_grids = {
    'Logistic Regression': {
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__penalty': ['l2'],
        'classifier__solver': ['lbfgs', 'liblinear']
    },
    'Random Forest': {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5],
        'classifier__min_samples_leaf': [1, 2]
    },
    'Gradient Boosting': {
        'classifier__n_estimators': [100, 200],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__max_depth': [3, 5]
    },
    'SVM': {
        'classifier__C': [0.1, 1, 10],
        'classifier__kernel': ['linear', 'rbf'],
        'classifier__gamma': ['scale', 'auto']
    }
}

# Evaluate models with SMOTE for handling class imbalance
results = {}
best_model = None
best_score = 0

for model_name, model in models.items():
    # Create pipeline with SMOTE, preprocessing and classifier
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])

    # Grid search with cross-validation
    grid_search = GridSearchCV(
        pipeline,
        param_grids[model_name],
        cv=StratifiedKFold(n_splits=5),
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )

    print(f"Training {model_name}...")
    grid_search.fit(X_train, y_train)

    # Get best model and predictions
    best_estimator = grid_search.best_estimator_
    y_pred = best_estimator.predict(X_test)
    y_pred_proba = best_estimator.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # Store results
    results[model_name] = {
        'model': best_estimator,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'best_params': grid_search.best_params_
    }

    print(f"{model_name} - ROC AUC: {roc_auc:.4f}, F1: {f1:.4f}")

    # Track best model
    if roc_auc > best_score:
        best_score = roc_auc
        best_model = model_name

# Display results
results_df = pd.DataFrame.from_dict(results, orient='index')
results_df = results_df.sort_values(by='roc_auc', ascending=False)
print("\nModel Performance Comparison:")
print(results_df[['accuracy', 'precision', 'recall', 'f1', 'roc_auc']])

# Detailed evaluation of best model
print(f"\nBest Model: {best_model}")
best_model_details = results[best_model]

print("\nBest Parameters:")
print(best_model_details['best_params'])

print("\nClassification Report:")
y_pred = best_model_details['model'].predict(X_test)
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Feature importance for tree-based models
if best_model in ['Random Forest', 'Gradient Boosting']:
    print("\nFeature Importances:")
    # Get feature names after one-hot encoding
    preprocessor.fit(X_train)
    feature_names = numerical_features + \
                    list(preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(
                        categorical_features))

    # Get feature importances
    importances = best_model_details['model'].named_steps['classifier'].feature_importances_

    # Create DataFrame
    feature_importances = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importances = feature_importances.sort_values('importance', ascending=False).head(20)

    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importances)
    plt.title('Top 20 Feature Importances')
    plt.show()

# Save the best model
import joblib

joblib.dump(best_model_details['model'], 'best_churn_model.pkl')