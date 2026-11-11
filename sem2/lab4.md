# Лабораторная работа №4

## LSTM для прогнозирования временных рядов

**Курс:** Машинное обучение и анализ данных
**Семестр:** 2
**Тема:** Рекуррентные сети (LSTM) для временных рядов
**Среда:** Google Colab (рекомендуется) / Jupyter Notebook
**Язык:** Python 3

---

## Цель работы

Освоить полный пайплайн работы с временными рядами на практике: от загрузки финансовых данных до оценки качества LSTM-модели. Научиться правильно разделять данные по времени (без перемешивания), нормализовать без data leakage, обучать рекуррентные сети с gradient clipping, интерпретировать метрики MAE / RMSE / MAPE и сравнивать RNN vs LSTM vs GRU.

---

## Задачи

1. Разобраться, чем временной ряд отличается от обычной таблицы данных.
2. Освоить формирование обучающих примеров через **скользящее окно**.
3. Правильно разделить данные на train / val / test **по времени** (без перемешивания).
4. Выполнить нормализацию **без data leakage** (`fit` только на train).
5. Реализовать **vanilla RNN** как baseline.
6. Реализовать **LSTM** и **GRU**, сравнить их с RNN.
7. Оценить качество через **MAE, RMSE, MAPE** и сравнить с **naive baseline**.
8. Визуализировать предсказания vs истинные значения.
9. Проанализировать, где модель ошибается и почему.

---

## Теоретическая справка

### Временной ряд vs обычные таблицы

**Временной ряд** — это последовательность значений, упорядоченных по времени с равными интервалами.

```
t₁: x₁, t₂: x₂, t₃: x₃, ..., t_T: x_T
```

**Ключевые отличия от обычной таблицы:**

| Свойство | Таблица | Временной ряд |
|---|---|---|
| Порядок строк | Не важен | **Критичен** |
| Перемешивание | Можно | **Нельзя** |
| Train / test | Случайно | **По времени** |
| Зависимость | Строки независимы | Каждое значение зависит от предыдущих |

### Почему LSTM, а не обычная RNN

Обычная RNN обновляет память по формуле:

```
h_t = tanh(W_x · x_t + W_h · h_{t-1} + b)
```

На каждом шаге память проходит через `W_h` и `tanh` — и **затухает**. Через 20–30 шагов от информации о ранних событиях почти ничего не остаётся.

**LSTM** добавляет **отдельное долгосрочное состояние `c_t`** и **три ворот**:

```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)       ← forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)       ← input gate
c̃_t = tanh(W_c · [h_{t-1}, x_t] + b_c)    ← кандидат
c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t           ← обновление памяти
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)       ← output gate
h_t = o_t ⊙ tanh(c_t)
```

**Ключевое:** `c_t = f_t ⊙ c_{t-1} + ...` — если `f_t ≈ 1`, память **сохраняется напрямую**, без затухания. Градиент при backprop тоже идёт **напрямую** (`∂c_t/∂c_{t-1} = f_t`). Проблема vanishing gradient решена.

**GRU** — упрощённая LSTM: одно состояние, два ворот (reset, update). Быстрее, но чуть менее точна на очень длинных зависимостях.

### Скользящее окно

RNN принимает на вход **последовательность** фиксированной длины. Чтобы обучить её на одном длинном ряду, используем **скользящее окно**:

```
Ряд:     [100, 101, 102, 103, 104, 105, 106, ...]
Окно=3:
  X[0] = [100, 101, 102],  y[0] = 103
  X[1] = [101, 102, 103],  y[1] = 104
  X[2] = [102, 103, 104],  y[2] = 105
  ...
```

**Задача — many-to-one:** последовательность → одно число (цена на следующий день).

### Метрики для временных рядов

| Метрика | Формула | Что означает |
|---|---|---|
| **MAE** | `(1/N)·Σ\|y - ŷ\|` | Средняя ошибка в единицах данных |
| **RMSE** | `√((1/N)·Σ(y - ŷ)²)` | Как MAE, но штрафует большие ошибки |
| **MAPE** | `(100/N)·Σ\|y-ŷ\|/\|y\|` | Относительная ошибка в % |

**Правило:** смотрите **все три**. Если MAE низкий, а RMSE высокий — есть выбросы, где модель ошибается сильно.

### Naive baseline

Прежде чем радоваться низкому MAE, сравните с **наивным прогнозом**:

```
ŷ_naive[t] = y[t-1]   «завтра будет как сегодня»
```

Если LSTM **не лучше** naive baseline — модель просто выучила «предсказывать предыдущее значение», а не закономерности.

---

## Практический кейс

**Задача:** прогнозировать цену закрытия акций Apple (AAPL) по историческим данным.

**Данные:** дневные цены за 5 лет (~1250 торговых дней, ~50 КБ). Скачиваются автоматически через `yfinance` за несколько секунд — **без регистрации, без ручного скачивания**.

**Требования:**
- MAPE на тесте ≤ 5%.
- Модель должна быть **лучше** naive baseline.
- Визуализация предсказаний и ошибок.

**Почему этот датасет:**
- Компактный (~50 КБ).
- Финансовый — интересно студентам.
- Реалистичный: шум, тренды, выбросы.
- Загружается за секунды на любом компьютере.

---

## Ход работы

### Шаг 1. Установка и загрузка данных

```python
# !pip install yfinance

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import random

# Фиксация seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")
print(f"PyTorch: {torch.__version__}")

# Загрузка данных
TICKER = "AAPL"
START = "2018-01-01"
END = "2023-12-31"

data = yf.download(TICKER, start=START, end=END, progress=False, auto_adjust=True)

# На случай MultiIndex
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print(f"Скачано: {len(data)} торговых дней")
print(data.head())
```

**Задание 1.1.** Выведите размер датасета, диапазон цен (min, max), и проверьте, что нет пропусков (`data.isna().sum()`).

---

### Шаг 2. Визуализация (EDA)

```python
prices = data['Close'].values.reshape(-1, 1)

plt.figure(figsize=(14, 5))
plt.plot(data.index, prices, color='steelblue')
plt.xlabel('Дата')
plt.ylabel('Цена закрытия, $')
plt.title(f'{TICKER}: цена закрытия ({START} – {END})')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"Минимум:   ${prices.min():.2f}")
print(f"Максимум:  ${prices.max():.2f}")
print(f"Среднее:   ${prices.mean():.2f}")
print(f"Размах:    ${prices.max() - prices.min():.2f}")
```

**Задание 2.1.** Опишите в отчёте: какой тренд? Есть ли резкие скачки? Что происходило с ценой в 2020 и 2022 годах?

---

### Шаг 3. Скользящее окно

```python
def create_windows(series, window_size):
    """Нарезает ряд на окна (X) и цели (y)."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i:i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)

WINDOW_SIZE = 30

X, y = create_windows(prices, WINDOW_SIZE)
print(f"X.shape: {X.shape}")   # (N, 30, 1)
print(f"y.shape: {y.shape}")   # (N, 1)
print(f"Первое окно X[0]: {X[0, :5, 0]} ... → y[0] = {y[0, 0]:.2f}")
```

**Задание 3.1.** Проверьте на первых двух окнах, что `X[1]` — это `X[0]` со сдвигом на 1, а `y[1]` — это `y[0]` со сдвигом.

**Задание 3.2.** Постройте `X, y` для `WINDOW_SIZE = 7, 30, 60`. Сколько примеров получится в каждом случае?

---

### Шаг 4. Разделение **по времени**

```python
def split_by_time(X, y, train_ratio=0.7, val_ratio=0.15):
    """Train → Val → Test, без перемешивания."""
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

(X_train, y_train), (X_val, y_val), (X_test, y_test) = split_by_time(X, y)

print(f"Train: {X_train.shape[0]} окон")
print(f"Val:   {X_val.shape[0]} окон")
print(f"Test:  {X_test.shape[0]} окон")
print(f"Train — {data.index[WINDOW_SIZE]} … {data.index[WINDOW_SIZE + len(X_train) - 1]}")
print(f"Test  — {data.index[WINDOW_SIZE + len(X_train) + len(X_val)]} … {data.index[-1]}")
```

**Задание 4.1.** Ответьте письменно: почему **нельзя** перемешивать временной ряд? Что произойдёт с моделью, если обучать на «будущем» и тестировать на «прошлом»?

---

### Шаг 5. Нормализация **без утечки**

```python
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

# ВАЖНО: fit ТОЛЬКО на train
X_train_s = scaler_x.fit_transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
X_val_s   = scaler_x.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
X_test_s  = scaler_x.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

y_train_s = scaler_y.fit_transform(y_train)
y_val_s   = scaler_y.transform(y_val)
y_test_s  = scaler_y.transform(y_test)

print(f"До нормализации:    {X_train[0, :3, 0]}")
print(f"После нормализации: {X_train_s[0, :3, 0]}")
```

**Задание 5.1.** Что произойдёт, если сделать `scaler_x.fit(X)` на **всех** данных (train + val + test)? Почему это называется **data leakage**?

---

### Шаг 6. DataLoader

```python
def to_loader(X, y, batch_size=64, shuffle=False):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)

train_loader = to_loader(X_train_s, y_train_s, shuffle=True)   # ← shuffle только для train
val_loader   = to_loader(X_val_s,   y_val_s)
test_loader  = to_loader(X_test_s,  y_test_s)

print(f"Train батчей: {len(train_loader)}")
```

**Обратите внимание:** `shuffle=True` **только** для train. Для val/test — **нет**, потому что порядок важен для визуализации и расчёта метрик.

---

### Шаг 7. Vanilla RNN — baseline

```python
class RNNRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, h_n = self.rnn(x)
        return self.fc(h_n[-1])

model_rnn = RNNRegressor().to(device)
print(f"RNN параметров: {sum(p.numel() for p in model_rnn.parameters()):,}")
```

---

### Шаг 8. Функции обучения и оценки

```python
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        pred = model(X_b)
        loss = criterion(pred, y_b)
        loss.backward()
        # КРИТИЧНО для RNN/LSTM: gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_b)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds, trues = [], []
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        pred = model(X_b)
        total_loss += criterion(pred, y_b).item() * len(X_b)
        preds.append(pred.cpu().numpy())
        trues.append(y_b.cpu().numpy())
    return total_loss / len(loader.dataset), np.vstack(preds), np.vstack(trues)

def fit(model, train_loader, val_loader, epochs=80, patience=10, lr=1e-3, device=device, verbose=True):
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    history = {'train': [], 'val': []}
    best_val = float('inf')
    best_weights = None
    counter = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history['train'].append(train_loss)
        history['val'].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"Epoch {epoch:3d} | train: {train_loss:.6f} | val: {val_loss:.6f}")

        if counter >= patience:
            print(f"Early stopping на эпохе {epoch} (best val: {best_val:.6f})")
            break

    if best_weights:
        model.load_state_dict(best_weights)
    return history
```

**Задание 8.1.** Почему `clip_grad_norm_` **обязателен** для RNN/LSTM? Что произойдёт без него?

---

### Шаг 9. Обучение RNN baseline

```python
print("=== RNN baseline ===")
history_rnn = fit(model_rnn, train_loader, val_loader, epochs=80, patience=10)
```

---

### Шаг 10. LSTM модель

```python
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        return self.fc(h_n[-1])

model_lstm = LSTMRegressor().to(device)
print(f"LSTM параметров: {sum(p.numel() for p in model_lstm.parameters()):,}")

print("\n=== LSTM ===")
history_lstm = fit(model_lstm, train_loader, val_loader, epochs=80, patience=10)
```

**Задание 10.1.** На каком MSE остановилось обучение LSTM по сравнению с RNN? Какая модель показала меньший val_loss?

---

### Шаг 11. GRU модель

```python
class GRURegressor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, h_n = self.gru(x)
        return self.fc(h_n[-1])

model_gru = GRURegressor().to(device)
print(f"GRU параметров: {sum(p.numel() for p in model_gru.parameters()):,}")

print("\n=== GRU ===")
history_gru = fit(model_gru, train_loader, val_loader, epochs=80, patience=10)
```

---

### Шаг 12. Оценка на тесте + naive baseline

```python
def to_prices(pred_scaled):
    """Обратное преобразование в доллары."""
    return scaler_y.inverse_transform(pred_scaled)

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

criterion = nn.MSELoss()

# === Наивный baseline: завтра = сегодня ===
# Последний день каждого окна — это "сегодня"
y_true_usd = to_prices(y_test_s)
naive_pred = to_prices(X_test_s[:, -1, :])
mae_n, rmse_n, mape_n = metrics(y_true_usd, naive_pred)

# === Модели ===
results = {'Naive': (mae_n, rmse_n, mape_n)}

for name, model in [('RNN', model_rnn), ('LSTM', model_lstm), ('GRU', model_gru)]:
    _, pred_s, true_s = evaluate(model, test_loader, criterion, device)
    y_pred = to_prices(pred_s)
    y_true = to_prices(true_s)
    results[name] = metrics(y_true, y_pred)

print(f"{'Модель':<10}{'MAE ($)':<12}{'RMSE ($)':<12}{'MAPE (%)':<12}")
print("-" * 46)
for name, (mae, rmse, mape) in results.items():
    print(f"{name:<10}{mae:<12.2f}{rmse:<12.2f}{mape:<12.2f}")
```

**Задание 12.1.** Какой MAPE у LSTM? Она **лучше** naive baseline? Если MAPE LSTM **хуже** naive — объясните почему (подсказка: модель может выучить «предсказывать предыдущее значение», но с шумом).

---

### Шаг 13. Визуализация

```python
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Предсказания vs истина
axes[0].plot(y_true.flatten(), label='Истина', color='black', linewidth=1.5)
axes[0].plot(y_pred.flatten(), label='LSTM', color='red', alpha=0.7, linewidth=1.5)
axes[0].set_ylabel('Цена закрытия, $')
axes[0].set_title(f'{TICKER}: LSTM vs Истина  (MAPE={results["LSTM"][2]:.2f}%)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Абсолютная ошибка по дням
errors = np.abs(y_true.flatten() - y_pred.flatten())
axes[1].plot(errors, color='darkred')
axes[1].axhline(results['LSTM'][0], color='blue', linestyle='--',
                label=f"MAE = {results['LSTM'][0]:.2f} $")
axes[1].set_xlabel('День (тест)')
axes[1].set_ylabel('|Ошибка|, $')
axes[1].set_title('Абсолютная ошибка по дням')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

**Задание 13.1.** Есть ли **дни-выбросы**, где ошибка в 5–10 раз выше средней? Что происходило с ценой в эти дни (посмотрите на график)?

---

### Шаг 14. Сравнение моделей

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(history_rnn['train'], label='RNN train')
axes[0].plot(history_rnn['val'], label='RNN val')
axes[0].plot(history_lstm['train'], label='LSTM train', linestyle='--')
axes[0].plot(history_lstm['val'], label='LSTM val', linestyle='--')
axes[0].set_xlabel('Эпоха'); axes[0].set_ylabel('MSE')
axes[0].set_title('Кривые обучения'); axes[0].legend(); axes[0].grid(alpha=0.3)

names = ['Naive', 'RNN', 'LSTM', 'GRU']
mape_vals = [results[n][2] for n in names]
colors = ['gray', 'steelblue', 'crimson', 'forestgreen']
axes[1].bar(names, mape_vals, color=colors)
axes[1].axhline(5, color='black', linestyle='--', label='Цель ≤ 5%')
axes[1].set_ylabel('MAPE, %'); axes[1].set_title('MAPE на тесте')
axes[1].legend(); axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()
```

---

### Шаг 15. Эксперименты

**Задание 15.1.** Проведите **три эксперимента** и заполните таблицу:

| Модель | `window_size` | `hidden_size` | MAPE (%) | Время обучения (с) |
|---|---|---|---|---|
| LSTM | 30 | 64 | | |
| LSTM | 60 | 64 | | |
| LSTM | 30 | 128 | | |
| LSTM | 60 | 128 | | |

**Задание 15.2.** Попробуйте другой тикер: `"BTC-USD"`, `"MSFT"`, `"GOOG"`, `"USDRUB=X"`. Сравните MAPE. На каком тикере модель работает лучше/хуже? Почему?

**Задание 15.3.** (Повышенная сложность) Добавьте в модель дополнительные признаки: `Open, High, Low, Volume`. Измените `input_size` с 1 на 5 (или 4). Улучшится ли качество?

---

## Содержание отчёта

Отчёт оформляется в **PDF** или **Word**:

1. **Титульный лист** — дисциплина, номер работы, ФИО, группа, дата.
2. **Цель работы** — своими словами.
3. **Описание данных** — тикер, период, число дней, диапазон цен, график цены.
4. **Описание пайплайна:**
   - `window_size`, обоснование выбора.
   - Размеры train / val / test.
   - Как нормализовали и почему `fit` только на train.
5. **Архитектуры моделей** — RNN, LSTM, GRU: число слоёв, `hidden_size`, число параметров.
6. **Результаты:**
   - Таблица с MAPE / MAE / RMSE для всех моделей и naive baseline.
   - Вывод: **удалось ли побить naive baseline?**
7. **Визуализации:**
   - График цены.
   - График предсказаний LSTM vs истина.
   - График ошибки по дням.
   - Кривые обучения RNN vs LSTM.
8. **Эксперименты** (задание 15.1) — таблица + вывод: какая конфигурация лучше?
9. **Выводы** — 3–5 пунктов:
   - Какая модель показала лучший MAPE?
   - Удалось ли побить naive baseline?
   - Какие дни самые сложные и почему?
   - Что бы улучшили?
10. **Ответы на контрольные вопросы** — см. ниже.

**Объём:** 6–10 страниц без приложения.

---

## Контрольные вопросы

1. Чем временной ряд отличается от обычной таблицы данных? Почему нельзя перемешивать train и test?
2. Что такое **data leakage**? Как он проявляется при нормализации временного ряда?
3. Зачем нужно **скользящее окно**? Что будет, если подать в LSTM весь ряд целиком?
4. Почему `shuffle=True` можно использовать для train, но **нельзя** для val/test?
5. Что такое **vanishing gradient** и как LSTM его решает? Объясните формулу `c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t`.
6. Чем LSTM отличается от GRU? Что быстрее, что точнее?
7. Почему `torch.nn.utils.clip_grad_norm_` **обязателен** для RNN/LSTM? Что произойдёт без него?
8. Что такое **naive baseline** и зачем его считать? Почему низкий MAE ещё не значит, что модель хорошая?
9. Чем MAE отличается от RMSE? В каком случае RMSE будет сильно больше MAE?
10. Почему MAPE «ломается», если `y` близко к 0? Как это обойти?
11. Представьте, что MAPE LSTM хуже naive baseline. Какие могут быть причины и что бы вы сделали?
12. Почему MAPE на BTC может быть хуже, чем на AAPL? (Подсказка: волатильность.)

---

## Критерии оценивания

| Критерий | Баллы |
|---|---|
| Корректная загрузка данных и EDA | 1 |
| Правильное скользящее окно и разделение по времени | 1 |
| Нормализация **без утечки** | 1 |
| Обучение RNN baseline | 1 |
| Обучение LSTM и GRU | 2 |
| Использование gradient clipping | 1 |
| Оценка на тесте + naive baseline | 1 |
| Визуализации (графики предсказаний, ошибок, обучения) | 1 |
| Эксперименты (15.1–15.2) | 1 |
| Качество отчёта и выводов | 1 |
| Ответы на контрольные вопросы | 1 |
| **Итого** | **12** |

---

## Полезные ссылки

- [yfinance — документация](https://pypi.org/project/yfinance/)
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — Кристофер Олах
- [PyTorch LSTM docs](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [time series forecast — naive baseline](https://otexts.com/fpp3/simple-methods.html)
- [Gradient clipping discussion](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)

---

## Приложение: альтернативные тикеры

| Тикер | Что это | Особенность |
|---|---|---|
| `AAPL` | Apple | Стабильный тренд, низкая волатильность |
| `MSFT` | Microsoft | Похож на AAPL |
| `BTC-USD` | Bitcoin | **Высокая** волатильность — модель ошибётся сильнее |
| `ETH-USD` | Ethereum | Как BTC, но другая динамика |
| `USDRUB=X` | USD/RUB | Курс валюты, политические скачки |
| `EURUSD=X` | EUR/USD | Низкая волатильность |
| `SPY` | S&P 500 ETF | Индекс, «средний» по рынку |
| `^GSPC` | S&P 500 Index | Сам индекс |

**Рекомендация:** начните с **AAPL** — самая предсказуемая. Если MAPE < 3% — попробуйте **BTC-USD** (MAPE ожидаемо 5–10%).
