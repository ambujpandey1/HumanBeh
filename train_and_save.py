import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import os

# 1. Load Data
# Ensure 'personality_dataset.csv' is in the same folder
if not os.path.exists('personality_datasert.csv'):
    print("Error: personality_dataset.csv not found. Please upload the dataset.")
    exit()

data = pd.read_csv('personality_datasert.csv')

# 2. Define Columns
numeric_columns = ['Time_spent_Alone', 'Social_event_attendance', 'Going_outside', 'Friends_circle_size', 'Post_frequency']
categorical_columns = ['Stage_fear', 'Drained_after_socializing']
target_column = 'Personality'

# 3. Preprocessing
# Encode Target
le = LabelEncoder()
data[target_column] = le.fit_transform(data[target_column])
# Mapping: 0 -> Extrovert, 1 -> Introvert (Check your specific encoding output to be sure)

# Impute Missing Values
numeric_imputer = SimpleImputer(strategy='median')
data[numeric_columns] = numeric_imputer.fit_transform(data[numeric_columns])

categorical_imputer = SimpleImputer(strategy='most_frequent')
data[categorical_columns] = categorical_imputer.fit_transform(data[categorical_columns])

# Manual Encoding for Categorical Features to ensure consistency in App
# We convert 'Yes'/'No' to 1/0 manually so we don't depend on get_dummies order
for col in categorical_columns:
    data[f'{col}_Yes'] = data[col].apply(lambda x: 1 if x == 'Yes' else 0)

# Drop original categorical columns
data = data.drop(columns=categorical_columns)

# 4. Feature Engineering (Replicating Notebook Logic)

# Ratio
data['Alone_to_Social_Ratio'] = data['Time_spent_Alone'] / (data['Social_event_attendance'] + 1)

# Index
# Note: Using the encoded _Yes columns
data['Social_Comfort_Index'] = (data['Friends_circle_size'] + data['Post_frequency'] - data['Stage_fear_Yes']) / 3

# Overload
data['Social_Overload'] = data['Drained_after_socializing_Yes'] * data['Social_event_attendance']

# Binning Time_spent_Alone
# We save the bin edges to apply the same bins in the App
ret, bins = pd.qcut(data['Time_spent_Alone'], q=3, labels=['Low', 'Medium', 'High'], retbins=True)
data['Time_spent_Alone_Binned'] = ret

# One hot encode bins
data = pd.get_dummies(data, columns=['Time_spent_Alone_Binned'], drop_first=True)

# Polynomial Features
poly_cols = ['Time_spent_Alone', 'Social_event_attendance', 'Friends_circle_size']
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
poly_features = poly.fit_transform(data[poly_cols])
poly_feature_names = poly.get_feature_names_out(poly_cols)

# Create DataFrame for Poly features
poly_df = pd.DataFrame(poly_features, columns=poly_feature_names)
# Drop original columns to avoid duplicates if polynomial includes them, or just concat
data = data.reset_index(drop=True)
# We only want the interaction terms usually, but let's keep consistency with your notebook
data[poly_feature_names] = poly_df

# 5. Prepare X and y
X = data.drop(columns=[target_column])
y = data[target_column]

# 6. SMOTE (Balancing)
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# 7. Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

# 8. Model Training (Stacking Ensemble)
# Using a lighter version of the ensemble for speed, but same structure
estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingClassifier(random_state=42)),
    ('xgb', XGBClassifier(random_state=42, eval_metric='logloss')),
    ('svm', SVC(probability=True))
]
stacking_model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
print("Training Model... this may take a minute...")
stacking_model.fit(X_scaled, y_resampled)
print("Model Trained!")

# 9. Save Artifacts
# We need to save the model, the scaler, and the bin edges for the app
artifacts = {
    'model': stacking_model,
    'scaler': scaler,
    'bin_edges': bins,
    'poly_transformer': poly,
    'feature_names': X.columns.tolist(), # Save expected feature order
    'target_classes': le.classes_
}

joblib.dump(artifacts, 'personality_model_system.pkl')
print("Model and artifacts saved to 'personality_model_system.pkl'")