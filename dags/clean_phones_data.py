import requests
import json
import logging
import pendulum
import re
import os

import numpy as np
import pandas as pd

from datetime import timedelta
from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from hooks.phones_hook import PhonesHook


# -----------------------
# загрузка данных
# -----------------------
def _fetch_phones(conn_id: str, templates_dict: dict, batch_size: int = 1000, **_):
    logger = logging.getLogger(__name__)
    output_path = templates_dict["output_path"]

    logger.info("Fetching all phones from the API...")
    hook = PhonesHook(conn_id=conn_id)

    try:
        phones = list(hook.get_phones(batch_size=batch_size))
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch phones: {e}")
        raise

    logger.info(f"Fetched {len(phones)} phone records")

    # Убедимся, что директория существует
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(phones, f)

    logger.info(f"Saved phones to {output_path}")


# -----------------------
# utils для разбора полей
# -----------------------
def parse_resolution(res_str):
    """Возвращает width, height, megapixels (float)"""
    if pd.isna(res_str):
        return np.nan, np.nan, np.nan

    max_w, max_h = 0, 0
    sum_mp = 0
    for res in res_str.split(" / "):
        w, h = map(int, res.split(" x "))
        sum_mp += (w * h) / 1e6
        max_w, max_h = max(max_w, w), max(max_h, h)

    return max_w, max_h, sum_mp

def parse_main_camera(cam_str):
    """
    Извлекает список MP-значений. Возвращает:
    cam_count, cam_max_mp, cam_mean_mp, cam_min_mp
    """
    if pd.isna(cam_str):
        return 0, np.nan, np.nan, np.nan
    s = str(cam_str)
    # Пытаемся найти шаблон "12 MP" и т.п.
    mps = [int(x) for x in re.findall(r'(\d+)\s*MP', s, flags=re.IGNORECASE)]
    if not mps:
        # Попробуем извлечь числа после двоеточия или запятых
        nums = re.findall(r'(\d+)', s)
        # фильтруем шумные числа (например год) оставляем разумные MP (<500)
        mps = [int(n) for n in nums if 0 < int(n) < 500]
    if not mps:
        return 0, np.nan, np.nan, np.nan
    return len(mps), max(mps), float(sum(mps)) / len(mps), min(mps)


# -----------------------
# очистка / feature engineering
# -----------------------
def clear_data(input_path: str, output_path: str):
    df = pd.read_json(input_path)

    # Переименуем 
    rename_map = {}
    for col in df.columns:
        new = col.strip()
        new = new.replace(" ", "_").replace("(", "_").replace(")", "")
        rename_map[col] = new.lower()
    df = df.rename(columns=rename_map)

    # Преобразуем price в numeric
    df["price_c"] = pd.to_numeric(df["price_c"], errors='coerce')

    # ---- Parse main_camera ----
    cams = df['main_camera'].apply(parse_main_camera)
    df[['cam_count', 'cam_max_mp', 'cam_mean_mp', 'cam_min_mp']] = pd.DataFrame(cams.tolist(), index=df.index)

    # ---- Parse resolution ----
    res = df['resolution'].apply(parse_resolution)
    df[['res_max_w', 'res_max_h', 'res_sum_mp']] = pd.DataFrame(res.tolist(), index=df.index)

    # ---- sd_card (yes/no) -> binary ----
    df['sd_card_flag'] = df['sd_card'].astype(str).str.lower().map(lambda s: 1 if 'yes' in s else (0 if 'no' in s else np.nan))

    # Coerce to numeric for known numeric columns
    numeric_cols = []
    for c in [
        'screen_size_inch', 'battery_mAh', 'storage_GB', 'ram_GB', 'selfie_camera_MP',
        'cam_count', 'cam_max_mp', 'cam_mean_mp', 'cam_min_mp',
        'res_max_w', 'res_max_h', 'res_sum_mp', 'sd_card_flag',
    ]:
        if c == "screen_size": pass
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            numeric_cols.append(c)

    # ---- categorical columns: frequency encoding (count) ----
    # Категориальные поля
    cat_cols = ['brand', 'model', 'display', 'os', 'color', 'region', 'location', 'sim_card']

    for c in cat_cols:
        df[c] = df[c].fillna('missing').astype(str)
        freq = df[c].value_counts(dropna=False)
        df[c + '_freq'] = df[c].map(freq).astype(float)
        numeric_cols.append(c + '_freq')

    # ---- заполняем пропуски в числовых колонках медианой ----
    for c in numeric_cols:
        if c in df.columns:
            median = df[c].median(skipna=True)
            df[c] = df[c].fillna(median)

    # Убедимся, что колонка с price тоже не NaN
    df = df.dropna(subset=["price_c"]).reset_index(drop=True)

    # --- Оставляем только числовые признаки + целевую колонку price_c ---
    final_num_cols = [c for c in numeric_cols if c in df.columns]
    final_df = df[final_num_cols + ["price_c"]].copy()

    # Убедимся, что директория существует
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    # Сохраняем итоговый csv в json
    final_df.to_json(
        output_path,
        orient="records",
        index=False
    )
    print("cleared df shape:", final_df.shape)
    print(final_df.head())
    print(final_df.info())
    return "cleared"


# -----------------------
# DAG definition
# -----------------------
# Use a timezone-aware start_date. Set to Europe/Amsterdam per request.
tz = pendulum.timezone("Europe/Amsterdam")
start_date = pendulum.datetime(2025, 2, 3, tz=tz)

with DAG(
    dag_id="phones_hook",
    description="Fetches phone data from the custom API using a custom hook.",
    start_date=start_date,
    schedule=timedelta(minutes=5),
    max_active_tasks=4,
    max_active_runs=1,
    catchup=False,
    tags=["fetching", "cleaning"],
) as dag:

    fetch_data = PythonOperator(
        task_id="fetch_phones",
        python_callable=_fetch_phones,
        op_kwargs={"conn_id": "phonesapi"},  # ← имя Airflow Connection
        templates_dict={
            "output_path": "./data/custom_hook/phones.json",
        },
    )

    clear_task = PythonOperator(
        task_id="clear_phones",
        python_callable=clear_data,
        op_kwargs={
            "input_path": "./data/custom_hook/phones.json",
            "output_path": "./data/cleaned/phones_cleaned.json"
        }
    )

    fetch_data >> clear_task
