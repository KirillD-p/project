import numpy as np
import pandas as pd

def create_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Генерация лаговых и скользящих признаков без утечки данных (Data Leakage)."""
    df_feat = data.copy()
    df_feat = df_feat.sort_values(["Country/Region", "Date"]).reset_index(drop=True)

    # Лаги суточного прироста за предыдущие 1–7 дней
    for lag in range(1, 8):
        df_feat[f"lag_{lag}"] = df_feat.groupby("Country/Region")["New cases"].shift(lag)

    # Скользящие статистики за 7 дней со сдвигом на 1 день во избежание утечки данных
    df_feat["rolling_mean_7"] = (
        df_feat.groupby("Country/Region")["New cases"]
        .transform(lambda x: x.shift(1).rolling(window=7).mean())
    )
    df_feat["rolling_std_7"] = (
        df_feat.groupby("Country/Region")["New cases"]
        .transform(lambda x: x.shift(1).rolling(window=7).std())
    )

    # Календарный признак: день недели
    df_feat["day_of_week"] = df_feat["Date"].dt.dayofweek

    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat

def split_time_series(df_ml: pd.DataFrame, train_ratio: float = 0.8):
    """Хронологическое разделение временного ряда на Train и Test."""
    unique_dates = np.sort(df_ml["Date"].unique())
    split_idx = int(len(unique_dates) * train_ratio)
    split_date = unique_dates[split_idx]

    train_df = df_ml[df_ml["Date"] < split_date].copy()
    test_df = df_ml[df_ml["Date"] >= split_date].copy()
    return train_df, test_df, split_date
