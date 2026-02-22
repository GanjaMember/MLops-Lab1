import re
import numpy as np
import pandas as pd
import pendulum
from datetime import timedelta
from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

import kagglehub
from kagglehub import KaggleDatasetAdapter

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
# загрузка датасета
# -----------------------
def download_data():
    file_path = "Mobile-Phones.csv"
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "redpen12/mobile-phone-market-in-ghana",
        file_path
    )
    # сохраняем первичный CSV — /tmp/phones.csv
    df.to_csv("/tmp/phones.csv", index=False)
    print("downloaded df shape:", df.shape)
    return "downloaded"

# -----------------------
# очистка / feature engineering
# -----------------------
def clear_data():
    df = pd.read_csv("/tmp/phones.csv")

    # Преобразуем price в numeric
    df["price(¢)"] = pd.to_numeric(df["price(¢)"], errors='coerce')

    # ---- Parse main_camera ----
    cams = df['main_camera'].apply(parse_main_camera)
    df[['cam_count', 'cam_max_mp', 'cam_mean_mp', 'cam_min_mp']] = pd.DataFrame(cams.tolist(), index=df.index)

    # ---- Parse resolution ----
    res = df['resolution'].apply(parse_resolution)
    df[['res_max_w', 'res_max_h', 'res_sum_mp']] = pd.DataFrame(res.tolist(), index=df.index)

    # ---- sd_card (yes/no) -> binary ----
    df['sd_card_flag'] = df['sd_card'].astype(str).str.lower().map(lambda s: 1 if 'yes' else (0 if 'no' in s else np.nan))

    # Coerce to numeric for known numeric columns
    numeric_cols = []
    for c in [
        'screen_size(inch)', 'battery(mAh)', 'storage(GB)', 'ram(GB)', 'selfie_camera(MP)',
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
    df = df.dropna(subset=["price(¢)"]).reset_index(drop=True)

    # --- Оставляем только числовые признаки + целевую колонку price(¢) ---
    final_num_cols = [c for c in numeric_cols if c in df.columns]
    final_df = df[final_num_cols + ["price(¢)"]].copy()

    # Записываем итоговый CSV в /tmp/df_clear.csv (именно этот файл ожидает train_model.py)
    final_df.to_csv("/tmp/df_clear.csv", index=False)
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
    dag_id="train_pipe",
    start_date=start_date,
    schedule=timedelta(minutes=5),
    max_active_tasks=4,
    max_active_runs=1,
    catchup=False,
    tags=["example", "ml", "phones"],
) as dag:

    download_task = PythonOperator(
        task_id="download_phones",
        python_callable=download_data,
    )

    clear_task = PythonOperator(
        task_id="clear_phones",
        python_callable=clear_data,
    )

    train_task = PythonOperator(
        task_id="train_phones",
        python_callable=lambda: __import__("train_model").train(),  # вызываем train_model.train()
    )

    download_task >> clear_task >> train_task
