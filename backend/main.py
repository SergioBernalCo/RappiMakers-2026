import os
import json
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from utils.data_loader import load_all_data

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

_df_cache = None

def get_df():
    global _df_cache
    if _df_cache is None:
        _df_cache = load_all_data()
    return _df_cache

@app.get("/")
def root():
    return {"message": "Rappi Store Availability API"}

@app.get("/debug")
def debug():
    try:
        df = get_df()
        return {
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "sample": df.head(2).fillna("").to_dict(orient="records")
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/kpis")
def get_kpis():
    try:
        df = get_df()
        return {
            "total_registros": int(len(df)),
            "metricas": df["metric (sf_metric)"].unique().tolist(),
            "regiones": df["Plot name"].unique().tolist(),
            "valor_promedio": round(float(df["value"].mean()), 0),
            "valor_maximo": int(df["value"].max()),
            "valor_minimo": int(df["value"].min()),
            "fecha_inicio": str(df["timestamp"].min()),
            "fecha_fin": str(df["timestamp"].max()),
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/timeseries")
def get_timeseries():
    try:
        df = get_df()
        df["hour"] = df["timestamp"].dt.floor("h")
        ts = df.groupby("hour")["value"].mean().reset_index()
        ts["hour"] = ts["hour"].astype(str)
        return ts.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}

@app.get("/by-day")
def get_by_day():
    try:
        df = get_df()
        df["day"] = df["timestamp"].dt.date
        result = df.groupby("day")["value"].agg(
            promedio="mean",
            maximo="max",
            minimo="min"
        ).reset_index()
        result["day"] = result["day"].astype(str)
        result["promedio"] = result["promedio"].round(0).astype(int)
        result["maximo"] = result["maximo"].astype(int)
        result["minimo"] = result["minimo"].astype(int)
        return result.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}

@app.get("/by-hour")
def get_by_hour():
    try:
        df = get_df()
        df["hora"] = df["timestamp"].dt.hour
        result = df.groupby("hora")["value"].mean().reset_index()
        result["value"] = result["value"].round(0).astype(int)
        return result.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}

@app.get("/anomalies")
def get_anomalies():
    try:
        df = get_df()
        df["hour"] = df["timestamp"].dt.floor("h")
        df["day"] = df["timestamp"].dt.date
        
        # Hora con menor disponibilidad por día
        by_hour_day = df.groupby(["day", "hour"])["value"].mean().reset_index()
        idx_min = by_hour_day.groupby("day")["value"].idxmin()
        worst_hours = by_hour_day.loc[idx_min].copy()
        worst_hours["day"] = worst_hours["day"].astype(str)
        worst_hours["hour"] = worst_hours["hour"].astype(str)
        worst_hours["value"] = worst_hours["value"].round(0).astype(int)
        
        return {
            "total_anomalias": len(worst_hours),
            "anomalies": worst_hours[["day", "hour", "value"]].to_dict(orient="records")
        }
    except Exception as e:
        return {"error": str(e)}
    
@app.post("/chat")
async def chat(body: dict):
    try:
        question = body.get("question", "")
        df = get_df()

        # Obtener datos agregados para enriquecer el contexto
        df["hour"] = df["timestamp"].dt.floor("h")
        df["day"] = df["timestamp"].dt.date

        by_day = df.groupby("day")["value"].agg(
            promedio="mean", maximo="max", minimo="min"
        ).reset_index()
        by_day["day"] = by_day["day"].astype(str)
        by_day["promedio"] = by_day["promedio"].round(0).astype(int)

        by_hour = df.groupby(df["timestamp"].dt.hour)["value"].mean().round(0).astype(int)

        context = f"""
        Eres un asistente analítico experto para Rappi. Tienes acceso completo a datos reales 
        de disponibilidad de tiendas del sistema de monitoreo sintético de Rappi (SignalFx).

        CONTEXTO DEL NEGOCIO:
        - La métrica "synthetic_monitoring_visible_stores" mide cuántas tiendas están disponibles 
          para los usuarios en la app de Rappi cada 10 segundos.
        - Una caída en este número impacta directamente la experiencia del usuario y las ventas.
        - Los datos cubren operaciones globales de Rappi (región NOW).

        RESUMEN GENERAL:
        - Total de registros: {len(df):,}
        - Periodo: {str(df["timestamp"].min())[:10]} al {str(df["timestamp"].max())[:10]}
        - Valor promedio general: {int(df["value"].mean()):,} tiendas
        - Valor máximo registrado: {int(df["value"].max()):,} tiendas
        - Valor mínimo registrado: {int(df["value"].min()):,} tiendas

        DATOS POR DÍA:
        {by_day.to_string(index=False)}

        PROMEDIO DE TIENDAS POR HORA DEL DÍA:
        {by_hour.to_string()}

        Responde en español. Sé conciso, analítico y usa los datos concretos para respaldar 
        tus respuestas. Si te preguntan algo que no está en los datos, dilo claramente.
        """

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": context},
                {"role": "user", "content": question}
            ],
            max_tokens=600
        )

        return {"answer": response.choices[0].message.content}
    except Exception as e:
        return {"error": str(e)}