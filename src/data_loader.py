import os
import random
import numpy as np
import pandas as pd
import kagglehub

# Фиксация random_seed для воспроизводимости расчётов
random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)
os.environ["PYTHONHASHSEED"] = str(random_seed)

# Прямой импорт датасета с Kaggle
dataset_path = kagglehub.dataset_download("imdevskp/corona-virus-report")
print("Путь к загруженным файлам:", dataset_path)
print("Список файлов в датасете:", os.listdir(dataset_path))

# Загрузка основного файла full_grouped.csv
file_path = os.path.join(dataset_path, "full_grouped.csv")
df_raw = pd.read_csv(file_path)

# Проверка требований к датасету (>= 1000 строк и >= 5 признаков)
print(f"Размер таблицы: {df_raw.shape[0]} строк, {df_raw.shape[1]} столбцов")
print("Столбцы и типы данных:")
print(df_raw.dtypes)
print(df_raw.head())
