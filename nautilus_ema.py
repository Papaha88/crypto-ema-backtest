"""
Та же стратегия, что в backtest_ema.py, но на профессиональном движке NautilusTrader v2:

  - тренд: EMA 200 на 4-часовых свечах (Nautilus сам собирает их из часовых);
  - вход: откат к EMA 33 на часовых свечах по направлению тренда;
  - ордера: настоящая связка «вход по рынку + стоп-маркет + лимитный тейк» (bracket);
  - стоп 1.5 ATR, тейк 2R, риск 1% депозита, плечо не больше 3.

В конце результаты сверяются с нашим самописным движком (backtest_ema.py)
при одинаковых издержках. Если два независимых движка сходятся - оба считают правильно.

Нужен Python 3.13+ и NautilusTrader 2.x (отдельное окружение):
    pip install -r requirements-nautilus.txt

Запуск (сначала скачай данные: python fetch_binance.py):
    python nautilus_ema.py              # BTCUSDT и ETHUSDT
    python nautilus_ema.py SOLUSDT
"""
import sys
from decimal import Decimal
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LogLevel
from nautilus_trader.config import BacktestEngineConfig, LoggerConfig, StrategyConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model import (
    AccountType, Bar, BarType, CryptoPerpetual, Currency, InstrumentId, Money,
    OmsType, OrderSide, Price, Quantity, Symbol, Venue,
)
from nautilus_trader.trading import Strategy

import backtest_ema as own  # наш самописный движок - для сверки

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "results"

BINANCE = Venue("BINANCE")
USDT = Currency.from_str("USDT")
START_BALANCE = 100_000          # USDT
FEE = 0.0005                     # 0.05% за сторону - как в backtest_ema.py
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]


# ===================== Стратегия =====================
class EmaPullbackConfig(StrategyConfig):
    def __init__(
        self,
        *,
        instrument_id: InstrumentId,
        bar_type_1h: BarType,
        bar_type_4h: BarType,
        ema_trend: int = 200,
        ema_entry: int = 33,
        atr_len: int = 14,
        sl_atr: float = 1.5,
        tp_r: float = 2.0,
        risk: float = 0.01,
        max_leverage: float = 3.0,
        allow_short: bool = True,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.instrument_id = instrument_id
        self.bar_type_1h = bar_type_1h
        self.bar_type_4h = bar_type_4h
        self.ema_trend = ema_trend
        self.ema_entry = ema_entry
        self.atr_len = atr_len
        self.sl_atr = sl_atr
        self.tp_r = tp_r
        self.risk = risk
        self.max_leverage = max_leverage
        self.allow_short = allow_short


class EmaPullback(Strategy):
    def __init__(self, config: EmaPullbackConfig) -> None:
        super().__init__(config)
        self.ema_trend = ExponentialMovingAverage(config.ema_trend)
        self.ema_entry = ExponentialMovingAverage(config.ema_entry)
        self.atr = AverageTrueRange(config.atr_len, MovingAverageType.Wilder)
        self.trend = 0              # +1 вверх, -1 вниз, 0 - ещё неизвестно
        self.in_trade = False       # есть позиция или ордера в пути
        self.trade_risk = 0.0       # риск текущей сделки в USDT (для расчёта R)
        self.trades: list[dict] = []
        self.prefix_4h = str(config.bar_type_4h).split("@")[0]

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.subscribe_bars(self.config.bar_type_1h)
        self.subscribe_bars(self.config.bar_type_4h)

    def on_bar(self, bar: Bar) -> None:
        # --- 4-часовая свеча: обновляем тренд ---
        if str(bar.bar_type).startswith(self.prefix_4h):
            self.ema_trend.handle_bar(bar)
            if self.ema_trend.count > self.config.ema_trend:   # как в backtest_ema: ждём «разогрева» EMA
                close = float(bar.close)
                self.trend = 1 if close > self.ema_trend.value else -1 if close < self.ema_trend.value else 0
            return

        # --- часовая свеча: индикаторы и сигнал ---
        self.ema_entry.handle_bar(bar)
        self.atr.handle_bar(bar)
        if self.in_trade or self.trend == 0 or not self.atr.initialized:
            return

        ema, close = self.ema_entry.value, float(bar.close)
        side = 0
        if self.trend > 0 and float(bar.low) <= ema < close:
            side = 1
        elif self.config.allow_short and self.trend < 0 and float(bar.high) >= ema > close:
            side = -1
        if side == 0:
            return

        # --- размер позиции: риск 1% депозита, но не больше 3 плеч ---
        equity = float(self.portfolio.account(BINANCE).balance_total(USDT).as_decimal())
        stop_dist = self.config.sl_atr * self.atr.value
        qty = min(equity * self.config.risk / stop_dist, equity * self.config.max_leverage / close)
        quantity = self.instrument.make_qty(qty)
        stop = close - side * stop_dist
        take = close + side * self.config.tp_r * stop_dist

        bracket = self.order_factory.bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
            sl_trigger_price=self.instrument.make_price(stop),
            tp_price=self.instrument.make_price(take),
            tp_post_only=False,
        )
        self.submit_order_list(bracket)
        self.in_trade = True
        self.trade_risk = float(quantity) * stop_dist

    def on_position_closed(self, event) -> None:
        pnl = float(event.realized_pnl.as_decimal())  # уже за вычетом комиссий
        self.trades.append({
            "вход": pd.Timestamp(event.ts_opened, unit="ns"),
            "выход": pd.Timestamp(event.ts_closed, unit="ns"),
            "сторона": "лонг" if event.entry == OrderSide.BUY else "шорт",
            "цена входа": float(event.avg_px_open),
            "цена выхода": float(event.avg_px_close),
            "pnl": pnl,
            "R": pnl / self.trade_risk,
        })
        self.in_trade = False

    def on_order_denied(self, event) -> None:
        self.log.warning(f"Ордер отклонён риск-движком: {event}")
        self.in_trade = False

    def on_order_rejected(self, event) -> None:
        self.log.warning(f"Ордер отклонён биржей: {event}")
        self.in_trade = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)


# ===================== Данные и инструмент =====================
def make_instrument(symbol: str) -> CryptoPerpetual:
    """Бессрочный фьючерс Binance (линейный, расчёты в USDT)."""
    base = symbol.removesuffix("USDT")
    return CryptoPerpetual(
        instrument_id=InstrumentId(Symbol(f"{symbol}-PERP"), BINANCE),
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(base),
        quote_currency=USDT,
        settlement_currency=USDT,
        is_inverse=False,
        price_precision=2,
        size_precision=3,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.001"),
        ts_event=0,
        ts_init=0,
        max_quantity=Quantity.from_str("1000000.000"),
        min_quantity=Quantity.from_str("0.001"),
        min_notional=Money(10, USDT),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
    )


def load_bars(symbol: str, instrument: CryptoPerpetual, bar_type: BarType) -> list[Bar]:
    path = DATA_DIR / f"{symbol}_1h.csv"
    if not path.exists():
        sys.exit(f"Нет файла {path}. Сначала запусти: python fetch_binance.py {symbol}")
    df = pd.read_csv(path)
    hour_ns = 3_600_000_000_000
    p, s = instrument.price_precision, instrument.size_precision
    bars = []
    for row in df.itertuples(index=False):
        ts = int(row.open_time) * 1_000_000 + hour_ns   # время ЗАКРЫТИЯ свечи (так принято в Nautilus)
        bars.append(Bar(
            bar_type=bar_type,
            open=Price(row.open, precision=p), high=Price(row.high, precision=p),
            low=Price(row.low, precision=p), close=Price(row.close, precision=p),
            volume=Quantity(round(row.volume, s), precision=s),
            ts_event=ts, ts_init=ts,
        ))
    return bars


# ===================== Прогон =====================
def run_nautilus(symbol: str) -> pd.DataFrame:
    instrument = make_instrument(symbol)
    bar_1h = BarType.from_str(f"{instrument.id}-1-HOUR-LAST-EXTERNAL")
    bar_4h = BarType.from_str(f"{instrument.id}-4-HOUR-LAST-INTERNAL@1-HOUR-EXTERNAL")

    engine = BacktestEngine(config=BacktestEngineConfig(
        logging=LoggerConfig(stdout_level=LogLevel.ERROR)))
    engine.add_venue(
        venue=BINANCE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(START_BALANCE, USDT)],
        base_currency=USDT,
        default_leverage=Decimal(10),
        fee_model=MakerTakerFeeModel(maker_rate=Decimal(str(FEE)), taker_rate=Decimal(str(FEE))),
    )
    engine.add_instrument(instrument)
    engine.add_data(load_bars(symbol, instrument, bar_1h))
    strategy = EmaPullback(EmaPullbackConfig(
        instrument_id=instrument.id, bar_type_1h=bar_1h, bar_type_4h=bar_4h))
    engine.add_strategy(strategy)
    engine.run()

    trades = pd.DataFrame(strategy.trades)
    final = float(engine.portfolio.account(BINANCE).balance_total(USDT).as_decimal())
    trades.attrs["итог"] = final / START_BALANCE - 1
    engine.dispose()
    return trades


def run_own(symbol: str) -> pd.DataFrame:
    """Наш движок с теми же издержками: комиссия 0.05%, без проскальзывания."""
    own.FEE, own.SLIPPAGE = FEE, 0.0
    trades, curve = own.backtest(own.add_indicators(own.load(symbol)))
    trades.attrs["итог"] = curve.iloc[-1] - 1
    return trades


def stats(trades: pd.DataFrame, start=None, end=None) -> dict:
    t = trades
    if start:
        t = t[t["вход"] >= pd.Timestamp(start)]
    if end:
        t = t[t["вход"] < pd.Timestamp(end)]
    r = t["R"]
    return {
        "сделок": len(t),
        "прибыльных": f"{(r > 0).mean():.1%}",
        "средний R": f"{r.mean():+.3f}",
        "profit factor": f"{r[r > 0].sum() / -r[r < 0].sum():.2f}",
    }


def main(symbols):
    OUT_DIR.mkdir(exist_ok=True)
    split = own.SPLIT_DATE
    fig, axes = plt.subplots(len(symbols), 1, figsize=(12, 4 * len(symbols)), squeeze=False)

    for ax, symbol in zip(axes[:, 0], symbols):
        print(f"\n=== {symbol}: прогон на NautilusTrader...")
        naut = run_nautilus(symbol)
        mine = run_own(symbol)
        naut.to_csv(OUT_DIR / f"nautilus_trades_{symbol}.csv", index=False)

        rows = {}
        for engine_name, tr in (("Nautilus", naut), ("наш движок", mine)):
            for period, (s, e) in {"вся история": (None, None),
                                   "обучение": (None, split), "проверка": (split, None)}.items():
                rows[f"{engine_name} | {period}"] = stats(tr, s, e)
            rows[f"{engine_name} | вся история"]["итог депозита"] = f"{tr.attrs['итог']:+.0%}"
        print(pd.DataFrame(rows).T.fillna("").to_string())

        # совпадение сделок: сколько входов одного движка есть у другого (±1 час)
        a = set(naut["вход"].dt.floor("h"))
        b = set(mine["вход"].dt.floor("h")) | set((mine["вход"] - pd.Timedelta("1h")).dt.floor("h"))
        print(f"Входы Nautilus, совпавшие с нашим движком (±1 ч): {len(a & b) / len(a):.0%}")

        for engine_name, tr in (("Nautilus", naut), ("наш движок", mine)):
            ax.plot(tr["выход"], tr["R"].cumsum(), label=engine_name, lw=1.2)
        ax.axvline(pd.Timestamp(split), color="gray", ls="--", lw=1)
        ax.set_title(f"{symbol}: накопленный результат в R (комиссия {FEE:.2%}, без проскальзывания)")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "engines_compare.png", dpi=110)
    print(f"\nГрафик сверки: {OUT_DIR / 'engines_compare.png'}")


if __name__ == "__main__":
    main([s.upper() for s in sys.argv[1:]] or DEFAULT_SYMBOLS)
