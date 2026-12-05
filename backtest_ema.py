"""
Бэктест идеи из урока Звёздина, переведённой в чёткие правила.

ПРАВИЛА
  1. Тренд по старшему ТФ (4 часа): закрытие выше EMA 200 -> ищем только покупки,
     ниже -> только продажи (шорт, как на фьючерсах).
  2. Вход на младшем ТФ (1 час) на откате к EMA 33: свеча коснулась EMA 33
     и закрылась с «правильной» стороны (для покупки - выше неё).
  3. Вход по цене открытия следующей свечи.
     Стоп = 1.5 ATR от входа, тейк = 2 стопа (соотношение риск/прибыль 1:2).
  4. Риск на сделку 1% депозита. Комиссия и проскальзывание учитываются.

ПРОВЕРКА НА ПОДГОНКУ
  История делится на две части: до SPLIT_DATE («обучение») и после («проверка»).
  Подбирать параметры можно только по первой части. Вторая - экзамен,
  на неё смотрим в последнюю очередь.

Запуск:
    python backtest_ema.py              # BTCUSDT и ETHUSDT
    python backtest_ema.py SOLUSDT      # любая пара, скачанная fetch_binance.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # рисуем в файл, без окна
import matplotlib.pyplot as plt

# ===================== Параметры стратегии =====================
TREND_TF = "4h"       # старший таймфрейм для тренда
EMA_TREND = 200       # EMA тренда на старшем ТФ
EMA_ENTRY = 33        # EMA для отката на младшем ТФ
ATR_LEN = 14          # период ATR (средний размах свечи)
SL_ATR = 1.5          # стоп = SL_ATR * ATR
TP_R = 2.0            # тейк = TP_R * размер стопа
ALLOW_SHORT = True    # разрешить шорты

# ===================== Деньги и издержки =====================
RISK = 0.01           # риск на сделку: 1% депозита
MAX_LEVERAGE = 3.0    # позиция не больше 3 депозитов
FEE = 0.0005          # комиссия за сторону (Binance Futures, тейкер 0.05%)
SLIPPAGE = 0.0002     # проскальзывание на рыночных ордерах (вход и стоп)

SPLIT_DATE = "2024-01-01"   # граница «обучение / проверка»
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "results"


# ===================== Данные и индикаторы =====================
def load(symbol: str) -> pd.DataFrame:
    path = DATA_DIR / f"{symbol}_1h.csv"
    if not path.exists():
        sys.exit(f"Нет файла {path}. Сначала запусти: python fetch_binance.py {symbol}")
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df["time"])  # время открытия свечи, UTC
    return df[["open", "high", "low", "close"]].astype(float)


def add_indicators(df: pd.DataFrame, ema_entry: int = EMA_ENTRY) -> pd.DataFrame:
    df = df.copy()

    # --- тренд старшего ТФ: строим 4-часовые свечи из часовых ---
    htf_close = df["close"].resample(TREND_TF).last().dropna()
    htf_ema = htf_close.ewm(span=EMA_TREND, adjust=False).mean()
    htf_ema.iloc[:EMA_TREND] = np.nan               # пока EMA не «разогрелась», тренда нет
    trend = np.sign(htf_close - htf_ema)             # +1 вверх, -1 вниз
    # Важно: значение 4ч-свечи известно только после её ЗАКРЫТИЯ.
    # Сдвигаем метку на момент закрытия, иначе стратегия «подсмотрит будущее».
    trend.index = trend.index + pd.Timedelta(TREND_TF)
    hour_close_times = df.index + pd.Timedelta("1h")
    df["trend"] = trend.reindex(hour_close_times, method="ffill").to_numpy()

    # --- младший ТФ ---
    df["ema"] = df["close"].ewm(span=ema_entry, adjust=False).mean()
    prev_close = df["close"].shift()
    true_range = pd.concat([df["high"] - df["low"],
                            (df["high"] - prev_close).abs(),
                            (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = true_range.ewm(alpha=1 / ATR_LEN, adjust=False).mean()

    # --- сигналы (на закрытии свечи) ---
    df["long_signal"] = (df["trend"] > 0) & (df["low"] <= df["ema"]) & (df["close"] > df["ema"])
    df["short_signal"] = (df["trend"] < 0) & (df["high"] >= df["ema"]) & (df["close"] < df["ema"])
    return df


# ===================== Бэктест =====================
def backtest(df: pd.DataFrame, start=None, end=None, tp_r: float = TP_R):
    """Прогоняет стратегию свеча за свечой. Возвращает (сделки, кривая капитала)."""
    mask = np.ones(len(df), dtype=bool)
    if start:
        mask &= df.index >= pd.Timestamp(start)
    if end:
        mask &= df.index < pd.Timestamp(end)
    d = df[mask]

    t = d.index
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy()
    long_sig = d["long_signal"].to_numpy()
    short_sig = d["short_signal"].to_numpy()

    equity = 1.0                 # депозит = 1 (то есть 100%)
    curve = np.empty(len(d))
    trades = []
    pos = 0                      # +1 лонг, -1 шорт, 0 вне рынка
    pending = 0                  # сигнал на вход по открытию следующей свечи
    sig_atr = entry = stop = take = qty = risk_amt = 0.0
    entry_time = None

    for i in range(len(d)):
        # 1) вход по открытию свечи, если на прошлой был сигнал
        if pending and pos == 0:
            side, pending = pending, 0
            entry = o[i] * (1 + SLIPPAGE * side)
            stop_dist = SL_ATR * sig_atr
            stop = entry - side * stop_dist
            take = entry + side * tp_r * stop_dist
            qty = min(equity * RISK / stop_dist, equity * MAX_LEVERAGE / entry)
            risk_amt = qty * stop_dist   # фактический риск (меньше 1%, если упёрлись в плечо)
            equity -= qty * entry * FEE
            pos, entry_time = side, t[i]

        # 2) стоп или тейк внутри свечи
        if pos:
            hit_stop = l[i] <= stop if pos == 1 else h[i] >= stop
            hit_take = h[i] >= take if pos == 1 else l[i] <= take
            exit_price = reason = None
            if hit_stop:  # если задеты оба, считаем что первым был стоп (осторожная оценка)
                gap = o[i] < stop if pos == 1 else o[i] > stop
                exit_price = (o[i] if gap else stop) * (1 - SLIPPAGE * pos)
                reason = "стоп"
            elif hit_take:
                exit_price, reason = take, "тейк"
            elif i == len(d) - 1:
                exit_price, reason = c[i], "конец истории"
            if exit_price is not None:
                pnl = pos * (exit_price - entry) * qty - qty * exit_price * FEE
                equity += pnl
                trades.append({
                    "вход": entry_time, "выход": t[i],
                    "сторона": "лонг" if pos == 1 else "шорт",
                    "цена входа": round(entry, 4), "цена выхода": round(exit_price, 4),
                    "причина": reason,
                    # R = результат в «рисках»: -1 = полный стоп, +2 = тейк
                    "R": (pnl - qty * entry * FEE) / risk_amt,
                    "капитал": equity,
                })
                pos = 0

        # 3) капитал с учётом открытой позиции
        curve[i] = equity + (pos * (c[i] - entry) * qty if pos else 0.0)

        # 4) сигнал на закрытии свечи -> вход на следующей
        if pos == 0 and i < len(d) - 1:
            if long_sig[i]:
                pending, sig_atr = 1, atr[i]
            elif ALLOW_SHORT and short_sig[i]:
                pending, sig_atr = -1, atr[i]

    return pd.DataFrame(trades), pd.Series(curve, index=t)


# ===================== Статистика =====================
def max_drawdown(series: pd.Series) -> float:
    return float((series / series.cummax() - 1).min())


def summarize(trades: pd.DataFrame, curve: pd.Series, close: pd.Series) -> dict:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    bh = close.loc[curve.index]
    row = {
        "сделок": len(trades),
        "в год": round(len(trades) / years),
        "прибыльных": f"{(trades['R'] > 0).mean():.0%}" if len(trades) else "-",
        "средний R": round(trades["R"].mean(), 3) if len(trades) else 0,
        "profit factor": round(trades.loc[trades.R > 0, "R"].sum()
                               / -trades.loc[trades.R < 0, "R"].sum(), 2) if len(trades) else 0,
        "доходность": f"{curve.iloc[-1] - 1:+.0%}",
        "в год, %": f"{curve.iloc[-1] ** (1 / years) - 1:+.1%}",
        "макс. просадка": f"{max_drawdown(curve):.0%}",
        "купил и держал": f"{bh.iloc[-1] / bh.iloc[0] - 1:+.0%}",
        "просадка у «держал»": f"{max_drawdown(bh):.0%}",
    }
    return row


def by_side(trades: pd.DataFrame) -> str:
    parts = []
    for side, g in trades.groupby("сторона"):
        parts.append(f"{side}: {len(g)} сделок, средний R {g['R'].mean():+.3f}")
    return "; ".join(parts)


# ===================== Запуск =====================
def run(symbols):
    OUT_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    fig, axes = plt.subplots(len(symbols), 1, figsize=(12, 4.5 * len(symbols)), squeeze=False)
    for ax, symbol in zip(axes[:, 0], symbols):
        df = add_indicators(load(symbol))
        periods = {
            "вся история": (None, None),
            f"обучение (до {SPLIT_DATE})": (None, SPLIT_DATE),
            f"проверка (с {SPLIT_DATE})": (SPLIT_DATE, None),
        }
        rows, full = {}, None
        for name, (start, end) in periods.items():
            trades, curve = backtest(df, start, end)
            rows[name] = summarize(trades, curve, df["close"])
            if full is None:
                full = (trades, curve)

        trades, curve = full
        trades.to_csv(OUT_DIR / f"trades_{symbol}.csv", index=False)
        print(f"\n=== {symbol}: EMA{EMA_TREND} на {TREND_TF} + откат к EMA{EMA_ENTRY} на 1h, "
              f"стоп {SL_ATR} ATR, тейк {TP_R}R, риск {RISK:.0%} ===")
        print(pd.DataFrame(rows).T.to_string())
        print("По направлениям (вся история):", by_side(trades))

        # график: капитал стратегии против «купил и держал»
        bh = df["close"].loc[curve.index]
        ax.plot(curve.index, curve, label="стратегия", lw=1.2)
        ax.plot(bh.index, bh / bh.iloc[0], label="купил и держал", lw=1, alpha=0.6)
        ax.set_yscale("log")
        ax.axvline(pd.Timestamp(SPLIT_DATE), color="gray", ls="--", lw=1)
        ax.text(pd.Timestamp(SPLIT_DATE), 0.97, " проверка →", va="top", color="gray",
                transform=ax.get_xaxis_transform())
        ax.set_title(f"{symbol}: рост депозита (1 = старт, логарифмическая шкала)")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "equity.png", dpi=110)
    print(f"\nГрафик: {OUT_DIR / 'equity.png'}\nСделки: {OUT_DIR}\\trades_<пара>.csv")

    robustness(symbols)


def robustness(symbols):
    """Устойчивость: если стратегия работает только при одном наборе параметров,
    это почти наверняка подгонка. Смотрим соседние значения."""
    print("\n=== Устойчивость параметров: средний R на сделку (обучение / проверка) ===")
    for symbol in symbols:
        base = load(symbol)
        table = {}
        for ema in (20, 33, 50):
            df = add_indicators(base, ema_entry=ema)
            for tp in (1.5, 2.0, 3.0):
                tr_in, _ = backtest(df, None, SPLIT_DATE, tp_r=tp)
                tr_out, _ = backtest(df, SPLIT_DATE, None, tp_r=tp)
                table.setdefault(f"EMA {ema}", {})[f"тейк {tp}R"] = (
                    f"{tr_in['R'].mean():+.3f} / {tr_out['R'].mean():+.3f}")
        print(f"\n{symbol}")
        print(pd.DataFrame(table).T.to_string())


if __name__ == "__main__":
    run([s.upper() for s in sys.argv[1:]] or DEFAULT_SYMBOLS)
