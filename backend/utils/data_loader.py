import pandas as pd
import os

CACHE_FILE = "data/cache.parquet"
meta_cols = ["Plot name", "metric (sf_metric)", "Value Prefix", "Value Suffix"]

def load_all_data():
    # Si ya existe el cache, cargarlo directamente
    if os.path.exists(CACHE_FILE):
        print("✓ Cargando desde cache...")
        return pd.read_parquet(CACHE_FILE)

    folder = "data"
    all_data = []
    files = [f for f in os.listdir(folder) if f.endswith(".csv") and not f.startswith("._")]
    print(f"Procesando {len(files)} archivos por primera vez...")

    for file in files:
        path = os.path.join(folder, file)
        try:
            df_raw = pd.read_csv(path)
            time_cols = [c for c in df_raw.columns if c not in meta_cols]

            df_long = df_raw.melt(
                id_vars=meta_cols,
                value_vars=time_cols,
                var_name="timestamp",
                value_name="value"
            )

            df_long["timestamp"] = df_long["timestamp"].str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
            df_long["timestamp"] = pd.to_datetime(df_long["timestamp"], errors="coerce")
            df_long = df_long.dropna(subset=["timestamp", "value"])
            df_long["source_file"] = file
            all_data.append(df_long)

        except Exception as e:
            print(f"  ✗ Error en {file}: {e}")

    result = pd.concat(all_data, ignore_index=True)
    
    # Guardar cache para la próxima vez
    result.to_parquet(CACHE_FILE, index=False)
    print(f"✓ Cache guardado. Total registros: {len(result)}")
    
    return result