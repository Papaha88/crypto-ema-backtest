"""
Скачивает свечи с Binance (публичное API: бесплатно, без регистрации и ключей)
и сохраняет их в data/<SYMBOL>_<INTERVAL>.csv.

Повторный запуск докачивает только новые свечи (и начало истории, если --start раньше, чем в файле).

Запуск:
    python fetch_binance.py                                 # BTCUSDT и ETHUSDT, часовые свечи
    python fetch_binance.py SOLUSDT XRPUSDT                 # любые пары
    python fetch_binance.py --interval 1d ADAUSDT           # другой таймфрейм
    python fetch_binance.py --interval 1d --start 2019-01-01 BTCUSDT  # другая дата начала
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

INTERVAL = "1h"          # таймфрейм по умолчанию: 1m, 5m, 15m, 1h, 4h, 1d ...
START = "2020-01-01"     # с какой даты качать историю
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]

# Основной адрес и запасной (только рыночные данные)
BASE_URLS = ["https://api.binance.com", "https://data-api.binance.vision"]
DATA_DIR = Path(__file__).parent / "data"


def get_klines(symbol: str, start_ms: int, interval: str = INTERVAL, limit: int = 1000) -> list:
    """Одна порция свечей (до 1000 штук) начиная с start_ms."""
    last_error = None
    for base in BASE_URLS:
        try:
            r = requests.get(
                f"{base}/api/v3/klines",
                params={"symbol": symbol, "interval": interval,
                        "startTime": start_ms, "limit": limit},
                timeout=20,
            )
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last_error = e
    raise RuntimeError(f"Binance недоступен: {last_error}")


def download(symbol: str, interval: str, start_ms: int, end_ms: int) -> list:
    """Все свечи с открытием в [start_ms, end_ms), порциями по 1000."""
    rows = []
    while start_ms < end_ms:
        batch = get_klines(symbol, start_ms, interval)
        if not batch:
            break
        rows.extend(b for b in batch if b[0] < end_ms)
        start_ms = batch[-1][0] + 1
        last = pd.to_datetime(batch[-1][0], unit="ms")
        print(f"\r{symbol}: скачано {len(rows)} свечей, дошли до {last:%Y-%m-%d}", end="")
        if len(batch) < 1000:
            break
        time.sleep(0.2)  # не нагружаем API
    print()
    return rows


def fetch(symbol: str, interval: str = INTERVAL, start: str = START) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{symbol}_{interval}.csv"
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    now_ms = int(time.time() * 1000)

    old = None
    rows = []
    if path.exists():
        old = pd.read_csv(path)
        first = int(old["open_time"].iloc[0])
        if start_ms < first:            # просят историю раньше, чем есть в файле: докачиваем начало
            rows += download(symbol, interval, start_ms, first)
        rows += download(symbol, interval, int(old["open_time"].iloc[-1]) + 1, now_ms)
    else:
        rows += download(symbol, interval, start_ms, now_ms)

    new = pd.DataFrame(
        [r[:7] for r in rows],
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time"],
    )
    # последнюю свечу Binance отдаёт незакрытой: выкидываем всё, что ещё не закрылось
    new = new[new["close_time"] < now_ms].drop(columns="close_time")
    new["time"] = pd.to_datetime(new["open_time"], unit="ms").dt.strftime("%Y-%m-%d %H:%M")
    new = new[["time", "open_time", "open", "high", "low", "close", "volume"]]

    df = new if old is None else pd.concat([old, new], ignore_index=True)
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df.to_csv(path, index=False)
    print(f"{symbol}: в файле {len(df)} свечей, с {df['time'].iloc[0]} по {df['time'].iloc[-1]} (UTC) -> {path.name}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка свечей с Binance")
    parser.add_argument("symbols", nargs="*", default=DEFAULT_SYMBOLS, help="пары, например BTCUSDT")
    parser.add_argument("--interval", default=INTERVAL, help="таймфрейм: 1h, 4h, 1d ...")
    parser.add_argument("--start", default=START, help="с какой даты качать, например 2019-01-01")
    args = parser.parse_args()
    for s in args.symbols:
        fetch(s.upper(), args.interval, args.start)
