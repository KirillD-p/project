import numpy as np
import pandas as pd

def preprocess_covid_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Очистка данных COVID-19, устранение отрицательных корректировок и расчёт CFR."""
    df = df_raw.copy()

    # Приведение даты к формату datetime и сортировка по стране и дате
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Country/Region", "Date"]).reset_index(drop=True)

    # Устранение ретроспективных отрицательных корректировок в суточных приростах
    for col in ["New cases", "New deaths", "New recovered", "Active"]:
        df[col] = df[col].clip(lower=0)

    # Расчёт коэффициента летальности (CFR, %) и доли выздоровевших (%)
    df["CFR_percent"] = np.where(df["Confirmed"] > 0, (df["Deaths"] / df["Confirmed"]) * 100, 0.0)
    df["Recovery_rate_percent"] = np.where(df["Confirmed"] > 0, (df["Recovered"] / df["Confirmed"]) * 100, 0.0)

    return df
