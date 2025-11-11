import pandas as pd
import numpy as np
import pickle
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RepeatedKFold, cross_val_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, jaccard_score, make_scorer


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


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
X_matrix = df_long.pivot_table(index='Disease', 
                               columns='Symptom', 
                               values='Presence', 
                               fill_value=0).reset_index()


df_grouped = df_long.groupby('Disease')['Symptom'].apply(list).reset_index()
all_symptoms = df_grouped['Symptom'].tolist()

mlb = MultiLabelBinarizer()
Y_multi = mlb.fit_transform(all_symptoms)
X_data = X_matrix.drop(columns=['Disease']).values

FEATURE_NAMES = X_matrix.drop(columns=['Disease']).columns.tolist()
CLASS_NAMES = mlb.classes_.tolist()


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


# ---  (K-FOLD CROSS-VALIDATION) ---

f1_micro_scorer = make_scorer(f1_score, average='micro')
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

scores_lr_cv = cross_val_score(ovr_lr_model, X_data, Y_multi, 
                               scoring=f1_micro_scorer, cv=cv, n_jobs=-1)

scores_svm_cv = cross_val_score(ovr_svm_model, X_data, Y_multi, 
                                scoring=f1_micro_scorer, cv=cv, n_jobs=-1)

print("\n--- СТАБИЛИЗИРОВАННЫЕ РЕЗУЛЬТАТЫ (K-Fold Cross-Validation) ---")
print(f"L4 (Logistic Regression) | Средний F1-Micro: {np.mean(scores_lr_cv):.4f} (+/- {np.std(scores_lr_cv):.4f})")
print(f"L3 (SVM) | Средний F1-Micro: {np.mean(scores_svm_cv):.4f} (+/- {np.std(scores_svm_cv):.4f})")

# --- 4. ГРАФИК 1: ПЕРЕОБУЧЕНИЕ (Dense Network) ---

input_dim = X_train.shape[1]
output_units = Y_train.shape[1]

overfit_model = Sequential([
    Dense(256, input_dim=input_dim, activation='relu'), 
    Dropout(0.3),
    Dense(128, activation='relu'), 
    Dropout(0.3),
    Dense(output_units, activation='sigmoid') 
])

overfit_model.compile(optimizer='adam', 
                      loss='binary_crossentropy', 
                      metrics=['accuracy'])

history_overfit = overfit_model.fit(X_train, Y_train, 
                                    epochs=200, 
                                    batch_size=4, 
                                    validation_data=(X_test, Y_test),
                                    verbose=0)

plt.figure(figsize=(12, 7), facecolor='#f8f8f8')
ax = plt.gca()
ax.set_facecolor('white')

plt.plot(history_overfit.history['accuracy'], 
         label='Train Accuracy (High, Overfitting)', 
         color='#1f77b4', linewidth=2)

plt.plot(history_overfit.history['val_accuracy'], 
         label='Test/Validation Accuracy (Low/Plateau)', 
         color='#d62728', linestyle='--', linewidth=2)

plt.title('Dense Network Learning Curve: Low Test Accuracy & Overfitting', fontsize=16, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
plt.xlabel('Epoch', fontsize=12)

plt.annotate('Overfitting starts here', 
             xy=(20, 0.95), 
             xytext=(50, 0.75),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
             fontsize=10)

plt.legend(fontsize=10)
plt.grid(True, linestyle=':', alpha=0.7)
plt.ylim(0.5, 1.05) 
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 6), facecolor='#f8f8f8')
ax = plt.gca()
ax.set_facecolor('white')


data_to_plot = [scores_lr_cv, scores_svm_cv]
labels = ['L4 (Logistic Regression)', 'L3 (SVM)']


bp = plt.boxplot(data_to_plot, patch_artist=True, labels=labels, 
                 medianprops=dict(color='black', linewidth=2),
                 boxprops=dict(edgecolor='black', linewidth=1.5))


colors = ['#aec7e8', '#ffbb78']  
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)

for i, scores in enumerate(data_to_plot):
    x = np.random.normal(i + 1, 0.04, size=len(scores))
    plt.scatter(x, scores, alpha=0.7, color='black', s=20)

plt.title('Stability Comparison: F1-Micro Scores (15x Cross-Validation)', fontsize=14, fontweight='bold')
plt.ylabel('F1-Micro Score', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.tight_layout()
plt.show()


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