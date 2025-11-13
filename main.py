from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from joblib import load
from typing import Optional

app = FastAPI()

# Cargar el modelo y el codificador
modelo = load('modelo.joblib')
encoder = load('encoder.joblib')


class Paciente(BaseModel):
    Sexo: Optional[str]
    Edad: Optional[float]
    Peso: Optional[float]  # Peso (kg)
    Talla: Optional[float]  # Talla (cm)
    Nivel_educativo: Optional[str]  # Nivel educativo
    Estado_de_fumador: Optional[str]  # Estado de fumador
    Consumo_Alcohol: Optional[str]
    Duración_del_sueño: Optional[str]  # Duración del sueño
    Estado_de_empleo: Optional[str]  # Estado de empleo
    Tiempo_frente_a_la_televisión_celular: Optional[str]  # Tiempo frente a la televisión/celular
    Alimentos_preferidos_Frutas_y_verduras: Optional[int]  # Alimentos preferidos (Frutas y verduras)
    Alimentos_preferidos_Carnes_y_proteínas: Optional[int]  # Alimentos preferidos (Carnes y proteínas)
    Alimentos_preferidos_Lácteos_y_derivados: Optional[int]  # Alimentos preferidos (Lácteos y derivados)
    Alimentos_preferidos_Cereales_y_granos: Optional[int]  # Alimentos preferidos (Cereales y granos)
    Alimentos_preferidos_Dulces_y_postres: Optional[int]  # Alimentos preferidos (Dulces y postres)
    Alimentos_no_consumidos_Frutas_y_verduras: Optional[int]  # Alimentos no consumidos (Frutas y verduras)
    Alimentos_no_consumidos_Carnes_y_proteínas: Optional[int]  # Alimentos no consumidos (Carnes y proteínas)
    Alimentos_no_consumidos_Lácteos_y_derivados: Optional[int]  # Alimentos no consumidos (Lácteos y derivados)
    Alimentos_no_consumidos_Cereales_y_granos: Optional[int]  # Alimentos no consumidos (Cereales y granos)
    Alimentos_no_consumidos_Dulces_y_postres: Optional[int]  # Alimentos no consumidos (Dulces y postres)
    Sufre_alguna_alergia_alimentaria: Optional[float]  # ¿Sufre alguna alergia alimentaria?
    Cuantas_veces_al_día_consume_alimentos: Optional[str]  # ¿Cuantas veces al día consume alimentos?
    Sigue_un_tipo_de_dieta: Optional[float]  # ¿Sigue un tipo de dieta?
    Tipo_de_dieta_Hiposódica: Optional[int]  # Tipo de dieta (Hiposódica)
    Tipo_de_dieta_Dieta_completa: Optional[int]  # Tipo de dieta (Dieta completa)
    Tipo_de_dieta_Hipograsa: Optional[int]  # Tipo de dieta (Hipograsa)
    Tipo_de_dieta_Vegana: Optional[int]  # Tipo de dieta (Vegana)
    Tipo_de_dieta_Vegetariana: Optional[int]  # Tipo de dieta (Vegetariana)
    Tipo_de_dieta_Hipoglucídica: Optional[int]  # Tipo de dieta (Hipoglucídica)
    Tipo_de_dieta_Otras: Optional[int]  # Tipo de dieta (Otras)
    Tiene_dificultad_para_moverse_o_necesita_asistencia: Optional[float]  # ¿Tiene dificultad para moverse o necesita asistencia?
    Frecuencia_de_actividad_semanal: Optional[float]  # Frecuencia de actividad semanal
    Tipo_de_actividad_física: Optional[str]  # Tipo de actividad física
    Es_capaz_de_realizar_ejercicios_de_alta_intensidad: Optional[float]  # ¿Es capaz de realizar ejercicios de alta intensidad?
    Es_paciente_hipertenso: Optional[float]  # ¿Es paciente hipertenso?
    Esta_actualmente_tomando_medicación_para_la_hipertensión: Optional[float]  # ¿Esta actualmente tomando medicación para la hipertención?
    Medicamentos_para_la_hipertensión_que_consume: Optional[str]  # Medicamentos para la hipertención que consume
    Estado_Glucemico: Optional[str]
    Otros_problemas_de_salud: Optional[str]
    Hemoglobina: Optional[float]
    Hematocrito: Optional[float]
    Glucosa: Optional[float]
    Colesterol: Optional[float]
    Trigliceridos: Optional[float]
    Presión_Sistólica: Optional[float]  # Presión Sistólica (mmHg)
    Presión_Diastólica: Optional[float]  # Presión Diastólica (mmHg)
    Creatinina: Optional[float]  # Creatinina (mg/dL)
    TFGe: Optional[float]  # TFGe (mL/min/1.73m²)
    Urea: Optional[float]  # Urea (mg/dL)
    Ácido_Urico: Optional[float]  # Ácido Úrico (mg/dL)
    Proteína_C_Reactiva: Optional[float]  # Proteína C Reactiva (mg/L)


@app.post("/predecir/")
def predecir(paciente: Paciente):

    # Convertir los datos del paciente a un DataFrame
    datos_paciente = pd.DataFrame([paciente.dict()])

    # Ajustar nombres para que coincidan EXACTAMENTE con los del modelo
    datos_paciente.columns = [
        "Sexo",
        "Edad",
        "Peso (kg)",
        "Talla (cm)",
        "Nivel educativo",
        "Estado de fumador",
        "Consumo_Alcohol",
        "Duración del sueño",
        "Estado de empleo",
        "Tiempo frente a la televisión/celular",
        "Alimentos preferidos (Frutas y verduras)",
        "Alimentos preferidos (Carnes y proteínas)",
        "Alimentos preferidos (Lácteos y derivados)",
        "Alimentos preferidos (Cereales y granos)",
        "Alimentos preferidos (Dulces y postres)",
        "Alimentos no consumidos (Frutas y verduras)",
        "Alimentos no consumidos (Carnes y proteínas)",
        "Alimentos no consumidos (Lácteos y derivados)",
        "Alimentos no consumidos (Cereales y granos)",
        "Alimentos no consumidos (Dulces y postres)",
        "¿Sufre alguna alergia alimentaria?",
        "¿Cuantas veces al día consume alimentos?",
        "¿Sigue un tipo de dieta?",
        "Tipo de dieta (Hiposódica)",
        "Tipo de dieta (Dieta completa)",
        "Tipo de dieta (Hipograsa)",
        "Tipo de dieta (Vegana)",
        "Tipo de dieta (Vegetariana)",
        "Tipo de dieta (Hipoglucídica)",
        "Tipo de dieta (Otras)",
        "¿Tiene dificultad para moverse o necesita asistencia?",
        "Frecuencia de actividad semanal",
        "Tipo de actividad física",
        "¿Es capaz de realizar ejercicios de alta intensidad?",
        "¿Es paciente hipertenso?",
        "¿Esta actualmente tomando medicación para la hipertención?",
        "Medicamentos para la hipertención que consume",
        "Estado_Glucemico",
        "Otros problemas de salud",
        "Hemoglobina",
        "Hematocrito",
        "Glucosa",
        "Colesterol",
        "Trigliceridos",
        "Presión Sistólica (mmHg)",
        "Presión Diastólica (mmHg)",
        "Creatinina (mg/dL)",
        "TFGe (mL/min/1.73m²)",
        "Urea (mg/dL)",
        "Ácido Úrico (mg/dL)",
        "Proteína C Reactiva (mg/L)"
    ]

    # Predicción
    pred_encoded = modelo.predict(datos_paciente)
    pred_label = encoder.inverse_transform(pred_encoded)

    return {"clasificación": pred_label[0]}
