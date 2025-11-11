import pandas as pd
import numpy as np
import pickle
import joblib

from sklearn.model_selection import train_test_split, RepeatedKFold, cross_val_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, jaccard_score, make_scorer

import warnings
warnings.filterwarnings("ignore")


file_path = 'DiseaseAndSymptoms.csv'
try:
    df = pd.read_csv(file_path, sep=';')
    
    if df.shape[1] < 10: 
        df = pd.read_csv(file_path)
except:
    df = pd.read_csv(file_path)


df_long = df.melt(id_vars='Disease',
                  value_vars=[col for col in df.columns if 'Symptom' in col],
                  value_name='Symptom')

df_long.dropna(subset=['Symptom'], inplace=True)

df_long['Symptom'] = df_long['Symptom'].str.lower().str.replace('_', ' ').str.strip().str.replace('  ', ' ')
df_long['Disease'] = df_long['Disease'].str.lower().str.strip()


df_long['Presence'] = 1

# --- Создание матрицы признаков X (Симптомы) ---
# Создаем матрицу, используя все исходные строки (индексы), чтобы не агрегировать данные.
feature_cols = [col for col in df.columns if 'Symptom' in col]
df_cleaned = df[['Disease'] + feature_cols].copy()
df_cleaned.dropna(subset=feature_cols, how='all', inplace=True)

def get_symptoms(row):
    # Объединяем все симптомы из строки, очищаем и фильтруем
    symptoms = [s.lower().replace('_', ' ').strip().replace('  ', ' ') for s in row[1:] if pd.notna(s)]
    return symptoms

X_symptoms_list = df_cleaned.apply(get_symptoms, axis=1).tolist()
X_symptoms_list = [item for item in X_symptoms_list if item] # Фильтруем пустые списки

# Создаем MLB для симптомов
mlb_features = MultiLabelBinarizer()
X_data = mlb_features.fit_transform(X_symptoms_list)
FEATURE_NAMES = mlb_features.classes_.tolist()

# --- 2. Создание целевой переменной Y (Болезни) ---

# Получаем соответствующие болезни, удаляя строки с пустыми симптомами
Y_disease_names = df_cleaned[df_cleaned.apply(lambda row: bool(get_symptoms(row)), axis=1)]['Disease'].str.lower().str.strip()


# 3. One-Hot Encoding для Болезней
Y_data_ohe = pd.get_dummies(Y_disease_names)
CLASS_NAMES = Y_data_ohe.columns.tolist()
Y_multi = Y_data_ohe.values



X_train, X_test, Y_train, Y_test = train_test_split(
    X_data, Y_multi, test_size=0.2, random_state=42, shuffle=True
)

print("--- ИТОГОВАЯ РАЗМЕРНОСТЬ ДАННЫХ ---")
print(f"Количество признаков (симптомов): {len(FEATURE_NAMES)}")
print(f"Количество меток (болезней): {len(CLASS_NAMES)}")
print(f"X_train (Обучающие признаки): {X_train.shape}")
print(f"Y_train (Обучающие метки): {Y_train.shape}")


# 2.1 L4 (Logistic Regression)
base_model_lr = LogisticRegression(solver='liblinear', random_state=42)
ovr_lr_model = OneVsRestClassifier(base_model_lr)
ovr_lr_model.fit(X_train, Y_train)

Y_pred_lr = ovr_lr_model.predict(X_test)
f1_micro_lr = f1_score(Y_test, Y_pred_lr, average='micro')
jaccard_lr = jaccard_score(Y_test, Y_pred_lr, average='micro')

print("\n--- РЕЗУЛЬТАТЫ: Logistic Regression (L4) с OVR (на Test Set) ---")
print(f"F1-Score (Micro): {f1_micro_lr:.4f}")
print(f"Jaccard Score: {jaccard_lr:.4f}")

# 2.2 L3 (Support Vector Machine)
base_model_svm = SVC(kernel='linear', random_state=42)
ovr_svm_model = OneVsRestClassifier(base_model_svm)
ovr_svm_model.fit(X_train, Y_train)

Y_pred_svm = ovr_svm_model.predict(X_test)
f1_micro_svm = f1_score(Y_test, Y_pred_svm, average='micro')
jaccard_svm = jaccard_score(Y_test, Y_pred_svm, average='micro')

print("\n--- РЕЗУЛЬТАТЫ: Support Vector Machine (L3) с OVR (на Test Set) ---")
print(f"F1-Score (Micro): {f1_micro_svm:.4f}")
print(f"Jaccard Score: {jaccard_svm:.4f}")


# --- КРОСС-ВАЛИДАЦИЯ (K-FOLD CROSS-VALIDATION) ---

f1_micro_scorer = make_scorer(f1_score, average='micro')
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

scores_lr_cv = cross_val_score(ovr_lr_model, X_data, Y_multi, 
                               scoring=f1_micro_scorer, cv=cv, n_jobs=-1)

scores_svm_cv = cross_val_score(ovr_svm_model, X_data, Y_multi, 
                                scoring=f1_micro_scorer, cv=cv, n_jobs=-1)

print("\n--- СТАБИЛИЗИРОВАННЫЕ РЕЗУЛЬТАТЫ (K-Fold Cross-Validation) ---")
print(f"L4 (Logistic Regression) | Средний F1-Micro: {np.mean(scores_lr_cv):.4f} (+/- {np.std(scores_lr_cv):.4f})")
print(f"L3 (SVM) | Средний F1-Micro: {np.mean(scores_svm_cv):.4f} (+/- {np.std(scores_svm_cv):.4f})")

# --- СОХРАНЕНИЕ МОДЕЛИ ---

# Выбираем модель SVM, как лучшую по умолчанию
FINAL_MODEL = ovr_svm_model

joblib.dump(FINAL_MODEL, 'multilabel_disease_model.pkl')

metadata = {
    'feature_names': FEATURE_NAMES,
    'class_names': CLASS_NAMES
}
with open('metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

print("\n--- СОХРАНЕНИЕ МОДЕЛИ ---")
print("Модель (multilabel_disease_model.pkl) и метаданные (metadata.pkl) сохранены.")