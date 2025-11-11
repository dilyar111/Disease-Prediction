import joblib
import pickle
import numpy as np
import json 

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel


templates = Jinja2Templates(directory="templates")


try:
   
    model = joblib.load('multilabel_disease_model.pkl')
    
    with open('metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
        FEATURE_NAMES = metadata['feature_names']
        CLASS_NAMES = metadata['class_names']
        
    print(f"Модель успешно загружена. Количество признаков: {len(FEATURE_NAMES)}")

except FileNotFoundError:
    raise RuntimeError("ОШИБКА: Файлы модели или метаданных (multilabel_disease_model.pkl или metadata.pkl) не найдены. Убедитесь, что они находятся в той же папке.")
except Exception as e:
    raise RuntimeError(f"ОШИБКА: Не удалось загрузить модель или метаданные: {e}")


class SymptomInput(BaseModel):
    """Модель для входных данных: список симптомов."""
    symptoms: list[str]


app = FastAPI(
    title="Disease Prediction API",
    description="API для предсказания болезней по списку симптомов.",
    version="1.0.0"
)



def transform_input_to_vector(input_symptoms: list[str], feature_names: list[str]) -> np.ndarray:
    """
    Преобразует список симптомов пользователя в бинарный вектор.
    """
    feature_vector = np.zeros(len(feature_names))
    
    normalized_input = [s.lower().replace('_', ' ').strip().replace('  ', ' ') for s in input_symptoms]
    
    
    for i, symptom_name in enumerate(feature_names):
        if symptom_name in normalized_input:
            feature_vector[i] = 1
            
    return feature_vector.reshape(1, -1)


@app.post("/predict")
def predict_disease(input_data: SymptomInput):
    """
    Эндпоинт для предсказания с улучшенной логикой выбора наиболее вероятной болезни
    при отсутствии прямого предсказания.
    """
    
    X_predict = transform_input_to_vector(input_data.symptoms, FEATURE_NAMES)
    
    Y_pred_vector = model.predict(X_predict)
    predicted_indices = np.where(Y_pred_vector[0] == 1)[0]
    
    
    if len(predicted_indices) > 0:
        
        predicted_index = predicted_indices[0] 
        predicted_disease = CLASS_NAMES[predicted_index]
    else:
       
        decision_scores = model.decision_function(X_predict)[0]
        
      
        best_index = np.argmax(decision_scores)
        best_disease = CLASS_NAMES[best_index]
        
        
        return {
            "symptoms_provided": input_data.symptoms,
            "prediction": best_disease.title(), 
            "message": "Наиболее вероятное заболевание (точное совпадение не найдено).",
            "confidence_score": float(decision_scores[best_index]) # Оценка уверенности
        }


    return {
        "symptoms_provided": input_data.symptoms,
        "prediction": predicted_disease.title(), 
        "message": "Предсказание успешно выполнено."
    }



@app.get("/", response_class=HTMLResponse)
async def home_ui(request: Request):
    """
    Основной эндпоинт, который возвращает HTML-страницу с интерфейсом.
    Передаем в шаблон список всех симптомов для автозаполнения.
    """
    symptom_list_json = json.dumps([s.title() for s in FEATURE_NAMES])
    
    return templates.TemplateResponse(
        "index.html", 
        {
            "request": request, 
            "symptom_list_json": symptom_list_json
        }
    )