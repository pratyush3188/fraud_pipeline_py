import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Starting Fraud Detection Pipeline...\n")

# 1. Load Data
# We use sep='\t' because the data was pasted from a table
df = pd.read_csv('orders.csv', sep='\t')

# 2. Engineer Fraud Label
# We don't have a direct fraud column, so we engineer one based on high-risk business rules
# Condition 1: Cancelled order (often indicates chargebacks or failed verification)
c1 = df['OrderStatus'] == 'Cancelled'

# Condition 2: High TotalPrice (> 75th percentile)
p75 = df['TotalPrice'].quantile(0.75)
c2 = df['TotalPrice'] > p75

# Condition 3: Suspicious Payment Method
c3 = df['PaymentMethod'].isin(['Gift Card', 'Online'])

# Condition 4: No Coupon Used (legitimate customers often use promos like SAVE10)
c4 = df['CouponCode'].isna()

# A transaction is marked as fraud if it meets at least 2 of these risky criteria
risk_score = c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int)
df['Fraud'] = (risk_score >= 2).astype(int)

print(f"Total Transactions: {len(df)}")
print(f"Fraudulent Transactions: {df['Fraud'].sum()} ({df['Fraud'].mean()*100:.2f}%)\n")

# 3. Prepare Features for Modeling
# Drop target, ID, and highly unique/unusable columns like Date, ShippingAddress, TrackingNumber
X = df.drop(columns=['Fraud', 'OrderID', 'Date', 'CustomerID', 'ShippingAddress', 'TrackingNumber'])
y = df['Fraud']

# Identify categorical and numerical columns
categorical_cols = ['Product', 'PaymentMethod', 'OrderStatus', 'ReferralSource', 'CouponCode']
# Fill NaNs in CouponCode so the encoder doesn't complain
X['CouponCode'] = X['CouponCode'].fillna('NO_COUPON')

numerical_cols = ['Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice']

# 4. Create Preprocessing & Modeling Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# We use class_weight='balanced' to handle the imbalanced fraud label
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100))
])

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Random Forest Classifier...\n")
model.fit(X_train, y_train)

# 6. Evaluate Model
y_pred = model.predict(X_test)
print("--- Classification Report ---")
print(classification_report(y_test, y_pred))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'])
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.title('Fraud Detection Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("-> Saved confusion_matrix.png")

# Feature Importance
cat_encoder = model.named_steps['preprocessor'].named_transformers_['cat']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols)
feature_names = numerical_cols + list(cat_feature_names)

importances = model.named_steps['classifier'].feature_importances_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis', hue='Feature', legend=False)
plt.title('Top 10 Most Important Features for Fraud Detection')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("-> Saved feature_importance.png")
print("\nPipeline execution complete!")
