import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
N = 5000

# ── Generate realistic telecom dataset ──────────────────────────────────────
customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, N+1)]
genders       = np.random.choice(['Male','Female'], N)
ages          = np.random.randint(18, 75, N)
tenures       = np.random.exponential(scale=30, size=N).clip(1, 72).astype(int)

contract_types   = np.random.choice(
    ['Month-to-Month','One Year','Two Year'],
    N, p=[0.55, 0.25, 0.20])
payment_methods  = np.random.choice(
    ['Electronic Check','Mailed Check','Bank Transfer','Credit Card'],
    N, p=[0.35, 0.20, 0.25, 0.20])
internet_service = np.random.choice(
    ['Fiber Optic','DSL','No Service'], N, p=[0.44, 0.34, 0.22])

monthly_base = np.where(internet_service=='Fiber Optic', 75,
               np.where(internet_service=='DSL', 50, 25))
monthly_charges = (monthly_base + np.random.normal(0, 10, N)).clip(20, 120).round(2)
total_charges   = (monthly_charges * tenures + np.random.normal(0, 50, N)).clip(0).round(2)
support_calls   = np.random.poisson(lam=2, size=N).clip(0, 10)

# Churn probability model (business-realistic)
churn_prob = (
    0.35 * (contract_types == 'Month-to-Month') +
    0.10 * (contract_types == 'One Year') +
    0.03 * (contract_types == 'Two Year') +
    0.003 * monthly_charges +
    -0.008 * tenures +
    0.04  * support_calls +
    0.10  * (payment_methods == 'Electronic Check') +
    0.05  * (internet_service == 'Fiber Optic') +
    np.random.normal(0, 0.05, N)
).clip(0, 1)

churned = (np.random.rand(N) < churn_prob).astype(int)

df = pd.DataFrame({
    'CustomerID':       customer_ids,
    'Gender':           genders,
    'Age':              ages,
    'Tenure':           tenures,
    'ContractType':     contract_types,
    'PaymentMethod':    payment_methods,
    'InternetService':  internet_service,
    'MonthlyCharges':   monthly_charges,
    'TotalCharges':     total_charges,
    'SupportCalls':     support_calls,
    'Churn':            churned
})

# Inject noise: missing values & duplicates
df.loc[np.random.choice(df.index, 120, replace=False), 'TotalCharges'] = np.nan
df.loc[np.random.choice(df.index, 30,  replace=False), 'Age']          = np.nan
df = pd.concat([df, df.sample(25)], ignore_index=True)

# ── DATA CLEANING ────────────────────────────────────────────────────────────
print("=" * 60)
print("SECTION 1 – DATA UNDERSTANDING & CLEANING")
print("=" * 60)
print(f"Raw shape: {df.shape}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum()>0]}")
print(f"Duplicates: {df.duplicated().sum()}")

df.drop_duplicates(inplace=True)
df['TotalCharges'].fillna(df['MonthlyCharges'] * df['Tenure'], inplace=True)
df['Age'] = df['Age'].fillna(df['Age'].median()).astype(int)
df['Churn']  = df['Churn'].map({0:'No', 1:'Yes'})

print(f"\nClean shape: {df.shape}")
print(f"Missing values after cleaning: {df.isnull().sum().sum()}")

# ── EDA METRICS ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 2 – EDA KEY METRICS")
print("=" * 60)

churn_rate = (df['Churn'] == 'Yes').mean()
total_customers = len(df)
total_revenue   = df['TotalCharges'].sum()
arpu            = df['MonthlyCharges'].mean()
avg_tenure      = df['Tenure'].mean()
clv             = arpu * avg_tenure
retention_rate  = 1 - churn_rate

print(f"Total Customers  : {total_customers:,}")
print(f"Churn Rate       : {churn_rate:.1%}")
print(f"Retention Rate   : {retention_rate:.1%}")
print(f"ARPU             : ${arpu:.2f}/month")
print(f"Avg Tenure       : {avg_tenure:.1f} months")
print(f"CLV (Avg)        : ${clv:.2f}")
print(f"Total Revenue    : ${total_revenue:,.0f}")

# Churn by Contract
print("\n-- Churn Rate by Contract Type --")
ct = df.groupby('ContractType')['Churn'].apply(lambda x: (x=='Yes').mean()).round(3)
print(ct.to_string())

# Churn by Payment Method
print("\n-- Churn Rate by Payment Method --")
pm = df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x=='Yes').mean()).round(3)
print(pm.to_string())

# ── PREDICTIVE MODEL ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 3 – PREDICTIVE MODEL")
print("=" * 60)

df_model = df.copy()
le = LabelEncoder()
for col in ['Gender','ContractType','PaymentMethod','InternetService']:
    df_model[col] = le.fit_transform(df_model[col])
df_model['ChurnBin'] = (df_model['Churn'] == 'Yes').astype(int)

features = ['Age','Tenure','MonthlyCharges','TotalCharges','SupportCalls',
            'ContractType','PaymentMethod','InternetService','Gender']
X = df_model[features].fillna(df_model[features].median())
y = df_model['ChurnBin']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_auc  = roc_auc_score(y_test, lr.predict_proba(X_test_s)[:,1])

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_auc  = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])

print(f"Logistic Regression – AUC: {lr_auc:.4f}")
print(classification_report(y_test, lr_pred, target_names=['No Churn','Churn']))

print(f"Random Forest – AUC: {rf_auc:.4f}")
print(classification_report(y_test, rf_pred, target_names=['No Churn','Churn']))

# Feature Importance
fi = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\n-- Random Forest Feature Importance --")
print(fi.round(4).to_string())

# Save clean dataset
df.to_csv('/home/claude/telecom_churn_clean.csv', index=False)
print("\n✓ Dataset saved → telecom_churn_clean.csv")

# Save model metrics for dashboard
import json
metrics = {
    "total_customers": total_customers,
    "churn_rate": round(churn_rate, 4),
    "retention_rate": round(retention_rate, 4),
    "arpu": round(arpu, 2),
    "clv": round(clv, 2),
    "total_revenue": round(total_revenue, 2),
    "avg_tenure": round(avg_tenure, 1),
    "lr_auc": round(lr_auc, 4),
    "rf_auc": round(rf_auc, 4),
    "churn_by_contract": ct.to_dict(),
    "churn_by_payment": pm.to_dict(),
    "feature_importance": fi.round(4).to_dict(),
    "churn_by_internet": df.groupby('InternetService')['Churn'].apply(lambda x: round((x=='Yes').mean(),4)).to_dict(),
    "tenure_buckets": df.assign(TB=pd.cut(df['Tenure'],[0,12,24,36,72],labels=['0-12m','13-24m','25-36m','37m+'])).groupby('TB')['Churn'].apply(lambda x: round((x=='Yes').mean(),4)).to_dict(),
    "charges_buckets": df.assign(CB=pd.cut(df['MonthlyCharges'],[0,40,70,100,200],labels=['$0-40','$41-70','$71-100','$100+'])).groupby('CB')['Churn'].apply(lambda x: round((x=='Yes').mean(),4)).to_dict(),
}
with open('/home/claude/dashboard_metrics.json','w') as f:
    json.dump(metrics, f, indent=2)
print("✓ Metrics saved → dashboard_metrics.json")
