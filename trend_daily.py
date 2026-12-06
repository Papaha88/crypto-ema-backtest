"""
Тренд-фолловинг на дневках по корзине монет: только лонг, спот, без плеча.

Правила (основной вариант зафиксирован ДО теста, подбирать его по результатам нельзя):
  - вход: дневное закрытие выше максимума закрытий за предыдущие 50 дней (пробой канала);
  - выход: трейлинг-стоп = максимальное закрытие с момента входа минус 3 ATR(20).
    Стоп только подтягивается вверх. Выходим, когда закрытие ниже стопа.
    Фиксированного тейка нет: прибыль не ограничена, тренд «едет» сколько получится;
  - сделки — по открытию следующего дня;
  - размер позиции по волатильности: если сработает начальный стоп, теряем 1 % капитала,
    но не больше 20 % капитала в одной монете и не больше 100 % во всех вместе.

Корзина без «ошибки выжившего»: все монеты из топ-20 CoinMarketCap на 29.12.2019,
которые торговались на Binance к USDT (без стейблкоинов), — 15 штук, включая те,
что потом умерли или были делистнуты (EOS, XMR).

С чем сравниваем:
  - «купил и держал» BTC и всю корзину равными долями;
  - случайные входы с теми же выходами, размером позиций и издержками (300 прогонов):
    так видно, даёт ли что-то сам сигнал входа;
  - обучение 2020–2023 / проверка 2024–2026;
  - устойчивость: соседние длины канала и ширины стопа.

Фильтр рынка (отдельный вариант): новые покупки только когда BTC закрылся выше своей
200-дневной средней. Открытые позиции фильтр не трогает — их закрывает трейлинг-стоп.

Walk-forward: в начале каждого года выбираем из 24 вариантов (3 канала × 4 стопа × фильтр да/нет)
лучший по Шарпу на всей предыдущей истории и торгуем им следующий год. Склеенный результат
показывает, чего стоил бы подбор параметров без знания будущего.

Запуск (сначала скачай дневки, команды есть в README):
    python trend_daily.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

# --- Корзина и параметры ---------------------------------------------------
# Топ-20 CoinMarketCap на 29.12.2019 минус USDT (стейблкоин) и BSV, LEO, HT, MIN (не было на Binance)
UNIVERSE = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "BCHUSDT", "LTCUSDT", "EOSUSDT", "BNBUSDT", "XLMUSDT",
            "TRXUSDT", "XTZUSDT", "ADAUSDT", "ATOMUSDT", "XMRUSDT", "LINKUSDT", "NEOUSDT"]
ENTRY_N = 50          # длина канала для входа, дней
TRAIL_ATR = 3.0       # ширина трейлинг-стопа в ATR
ATR_LEN = 20
RISK = 0.01           # риск на сделку от капитала (на начальном стопе)
MAX_WEIGHT = 0.20     # не больше 20 % капитала в одной монете
FEE = 0.001           # комиссия спота Binance (тейкер), за сторону
SLIPPAGE = 0.0005     # проскальзывание, за сторону
SPLIT_DATE = "2024-01-01"
N_RANDOM = 300        # прогонов со случайными входами
GRID_N = [20, 50, 100]
GRID_ATR = [2.0, 3.0, 4.0, 5.0]
REGIME_LEN = 200      # фильтр рынка: BTC выше 200-дневной средней
DATA_START = "2020-01-01"   # с этой даты торгуем корзину (раньше — только история BTC для фильтра)
WF_FIRST_YEAR = 2021  # первый год walk-forward (обучение — всё, что было до него)

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"

# Цвета графиков: слоты проверенной палитры по порядку + текст и сетка
C_STRAT, C_BASKET, C_BTC, C_FILTER, C_WF = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
C_TEXT, C_MUTED, C_GRID = "#191919", "#666666", "#e4e4e4"


# --- Данные ----------------------------------------------------------------
def load_panel(symbols):
    """Таблицы open/high/low/close: строки — дни, столбцы — монеты. После делистинга — NaN."""
    frames = {}
    for s in symbols:
        path = DATA_DIR / f"{s}_1d.csv"
        if not path.exists():
            raise SystemExit(f"Нет файла {path.name}. Сначала скачай дневки:\n"
                             f"  python fetch_binance.py --interval 1d {' '.join(symbols)}")
        df = pd.read_csv(path)
        df.index = pd.to_datetime(df["open_time"], unit="ms")
        df = df[df.index >= DATA_START]
        frames[s] = df[["open", "high", "low", "close"]].astype(float)
    return {f: pd.DataFrame({s: frames[s][f] for s in symbols}) for f in ["open", "high", "low", "close"]}


def btc_regime(dates):
    """True в дни, когда BTC закрылся выше своей 200-дневной средней (для фильтра рынка)."""
    df = pd.read_csv(DATA_DIR / "BTCUSDT_1d.csv")
    close = pd.Series(df["close"].astype(float).to_numpy(), index=pd.to_datetime(df["open_time"], unit="ms"))
    sma = close.rolling(REGIME_LEN, min_periods=REGIME_LEN).mean()
    on = (close > sma).astype(float).where(sma.notna()).reindex(dates)
    if on.isna().any():
        raise SystemExit("Для фильтра рынка нужна история BTC за 2019 год:\n"
                         "  python fetch_binance.py --interval 1d --start 2019-01-01 BTCUSDT")
    return on.to_numpy() == 1.0


def prepare(panel, entry_n, atr_len=ATR_LEN):
    """Индикаторы в виде numpy-массивов для быстрого побарного прогона."""
    o, h, l, c = panel["open"], panel["high"], panel["low"], panel["close"]
    prev_c = c.shift(1)
    tr = np.fmax(h - l, np.fmax((h - prev_c).abs(), (l - prev_c).abs()))
    atr = tr.ewm(alpha=1 / atr_len, adjust=False, min_periods=atr_len).mean()  # ATR по Уайлдеру
    channel = c.rolling(entry_n, min_periods=entry_n).max().shift(1)          # максимум ПРЕДЫДУЩИХ n дней
    entry = (c > channel).to_numpy()
    mom = (c / c.shift(entry_n)).to_numpy()                                   # приоритет, если не хватает денег
    last = np.array([c[s].last_valid_index() for s in c.columns])
    last_idx = np.array([c.index.get_loc(x) for x in last])
    return dict(O=o.to_numpy(), C=c.to_numpy(), ATR=atr.to_numpy(), ENTRY=entry,
                MOM=mom, last=last_idx, dates=c.index, symbols=list(c.columns))


# --- Движок ----------------------------------------------------------------
def simulate(a, trail_atr, start, entry_mask=None, rng=None, record=False, allow=None):
    """
    Побарный прогон портфеля. Сигналы считаются на закрытии дня, сделки — на открытии следующего.
    entry_mask — свои сигналы входа (для случайных входов), rng — случайный порядок входов,
    allow — дни, в которые разрешены новые покупки (фильтр рынка); None — всегда.
    """
    O, C, ATR, MOM, last = a["O"], a["C"], a["ATR"], a["MOM"], a["last"]
    entry_mask = a["ENTRY"] if entry_mask is None else entry_mask
    T, K = C.shape
    cash = 1.0
    qty = np.zeros(K)
    stop = np.zeros(K)
    peak = np.zeros(K)
    entry_px = np.zeros(K)
    entry_fee = np.zeros(K)
    risk_amt = np.zeros(K)
    entry_t = np.zeros(K, dtype=int)
    pend_exit = np.zeros(K, dtype=bool)
    pend_entry = []                      # [(монета, начальный стоп)]
    equity = np.full(T, np.nan)
    exposure = np.full(T, np.nan)
    trades = []

    def close_position(k, px, t, reason):
        nonlocal cash
        proceeds = qty[k] * px
        fee = proceeds * FEE
        cash += proceeds - fee
        if record:
            pnl = qty[k] * (px - entry_px[k]) - fee - entry_fee[k]
            trades.append((a["symbols"][k], a["dates"][entry_t[k]], a["dates"][t], entry_px[k], px,
                           reason, pnl / risk_amt[k], t - entry_t[k]))
        qty[k] = 0.0

    prev_close = np.where(np.isnan(C[start - 1]), 0.0, C[start - 1])
    for t in range(start, T):
        # 1) открытие дня: сначала выходы (освобождают деньги), потом входы
        for k in np.flatnonzero(pend_exit):
            close_position(k, O[t, k] * (1 - SLIPPAGE), t, "стоп")
        pend_exit[:] = False

        if pend_entry:
            eq_prev = cash + np.sum(qty * prev_close)
            for k, stop0 in pend_entry:
                px = O[t, k] * (1 + SLIPPAGE)
                if np.isnan(px) or px <= stop0:          # открылись уже ниже стопа — не входим
                    continue
                notional = min(eq_prev * RISK * px / (px - stop0), eq_prev * MAX_WEIGHT, cash / (1 + FEE))
                if notional < 0.001 * eq_prev:
                    continue
                qty[k] = notional / px
                entry_fee[k] = notional * FEE
                cash -= notional + entry_fee[k]
                entry_px[k], stop[k], entry_t[k] = px, stop0, t
                peak[k] = C[t - 1, k]
                risk_amt[k] = qty[k] * (px - stop0)
            pend_entry = []

        # 2) закрытие дня: подтягиваем стопы, ищем выходы и входы
        held = np.flatnonzero(qty > 0)
        for k in held:
            if t == last[k] and t < T - 1:               # монету делистят: продаём по последней цене
                close_position(k, C[t, k] * (1 - SLIPPAGE), t, "делистинг")
                continue
            peak[k] = max(peak[k], C[t, k])
            stop[k] = max(stop[k], peak[k] - trail_atr * ATR[t, k])
            if C[t, k] < stop[k]:
                pend_exit[k] = True

        prev_close = np.where(np.isnan(C[t]), 0.0, C[t])
        invested = np.sum(qty * prev_close)
        equity[t] = cash + invested
        exposure[t] = invested / equity[t]

        if t < T - 1 and (allow is None or allow[t]):
            flat = (qty == 0) & entry_mask[t] & (t < last) & ~np.isnan(ATR[t])
            cand = np.flatnonzero(flat)
            if len(cand):
                order = rng.permutation(cand) if rng is not None else cand[np.argsort(-MOM[t, cand])]
                pend_entry = [(k, C[t, k] - trail_atr * ATR[t, k]) for k in order]

    if record:                                           # открытые в конце позиции закрываем для статистики
        for k in np.flatnonzero(qty > 0):
            close_position(k, C[T - 1, k] * (1 - SLIPPAGE), T - 1, "конец истории")

    dates = a["dates"]
    eq = pd.Series(equity[start:], index=dates[start:])
    ex = pd.Series(exposure[start:], index=dates[start:])
    tr = pd.DataFrame(trades, columns=["монета", "вход", "выход", "цена входа", "цена выхода",
                                       "причина", "R", "дней"]) if record else None
    return eq, ex, tr


def buy_and_hold(a, start, cols):
    """Купил на открытии стартового дня равными долями и держишь. Делистнутые монеты превращаются в кэш."""
    O, C, last = a["O"], a["C"], a["last"]
    T = C.shape[0]
    total = np.zeros(T - start)
    for k in cols:
        units = (1 / len(cols)) * (1 - FEE) / (O[start, k] * (1 + SLIPPAGE))
        val = units * C[start:, k]
        if last[k] < T - 1:
            val[last[k] - start + 1:] = units * C[last[k], k] * (1 - SLIPPAGE) * (1 - FEE)
        total += val
    return pd.Series(total, index=a["dates"][start:])


# --- Метрики ---------------------------------------------------------------
def metrics(eq):
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    return dict(total=eq.iloc[-1] / eq.iloc[0] - 1, cagr=cagr, vol=r.std() * np.sqrt(365),
                sharpe=r.mean() / r.std() * np.sqrt(365), maxdd=dd, calmar=cagr / abs(dd))


def split(eq):
    """Обучающий и проверочный куски кривой. Проверочный начинается с последнего дня обучения как базы."""
    cut = pd.Timestamp(SPLIT_DATE)
    return eq[eq.index < cut], eq[eq.index >= eq.index[eq.index < cut][-1]]


def fmt_row(name, m):
    return (f"{name:<28}{m['total']:>+9.0%}{m['cagr']:>+8.0%}{m['vol']:>7.0%}"
            f"{m['sharpe']:>8.2f}{m['maxdd']:>8.0%}{m['calmar']:>8.2f}")


# --- Графики ---------------------------------------------------------------
def style(ax):
    ax.grid(True, color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_MUTED)
    ax.tick_params(colors=C_MUTED, labelsize=9)


def log_axis(ax):
    """Логарифмическая шкала капитала с подписями «×2», «×5» вместо 10^0."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_equity(curves, path):
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                    gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.08))
    for name, (eq, color) in curves.items():
        dd = (eq / eq.cummax() - 1) * 100
        ax.plot(eq.index, eq / eq.iloc[0], color=color, lw=2,
                label=f"{name}: ×{eq.iloc[-1] / eq.iloc[0]:.1f}, худшая просадка {dd.min():.0f} %")
        ax_dd.plot(dd.index, dd, color=color, lw=1.5)
    log_axis(ax)
    ax.set_ylabel("Капитал, во сколько раз", color=C_TEXT)
    ax.set_title(f"Тренд-фолловинг на дневках против «купил и держал», {len(UNIVERSE)} монет из топ-20 на начало 2020",
                 loc="left", color=C_TEXT, fontsize=12)
    leg = ax.legend(loc="lower right", fontsize=10, framealpha=0.92, facecolor="white", edgecolor="none")
    leg.set_zorder(5)
    ax_dd.set_ylabel("Просадка, %", color=C_TEXT)
    for a_ in (ax, ax_dd):
        style(a_)
        a_.axvline(pd.Timestamp(SPLIT_DATE), color=C_MUTED, ls="--", lw=1)
    ax.text(pd.Timestamp(SPLIT_DATE), 0.97, " проверка →", va="top", color=C_MUTED,
            transform=ax.get_xaxis_transform(), fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_random(rand, strat, bh_basket, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title, scale in [(axes[0], "sharpe", "Коэффициент Шарпа", 1),
                                  (axes[1], "maxdd", "Максимальная просадка, %", 100)]:
        vals = rand[key] * scale
        ax.hist(vals, bins=30, color="#b6d5f8", edgecolor="white", linewidth=1)
        for v, color, label in [(strat[key] * scale, C_STRAT, "сигнал пробоя"),
                                (bh_basket[key] * scale, C_BASKET, "корзина, купил и держал")]:
            ax.axvline(v, color=color, lw=2, label=label)
        ax.set_title(title, loc="left", color=C_TEXT, fontsize=11)
        ax.set_ylabel("Прогонов", color=C_TEXT)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"Случайные входы с теми же выходами и размером позиций ({len(rand)} прогонов, голубым)",
                 x=0.01, ha="left", color=C_TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_grid(grid, path):
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    lim = max(abs(grid[["sharpe_in", "sharpe_out"]].to_numpy()).max(), 0.1)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for row, filt in enumerate([False, True]):
        sub = grid[grid["filter"] == filt]
        for col, (key, period) in enumerate([("sharpe_in", "обучение 2020–2023"),
                                             ("sharpe_out", "проверка 2024–2026")]):
            ax = axes[row, col]
            m = sub.pivot(index="n", columns="atr", values=key)
            ax.imshow(m.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    bold = m.index[i] == ENTRY_N and m.columns[j] == TRAIL_ATR
                    ax.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", color=C_TEXT,
                            fontsize=10, fontweight="bold" if bold else "normal")
            ax.set_xticks(range(m.shape[1]), [f"{x:g} ATR" for x in m.columns])
            ax.set_yticks(range(m.shape[0]), [f"канал {x}" for x in m.index])
            ax.set_title(f"Шарп, {period}, {'с фильтром BTC' if filt else 'без фильтра'}",
                         loc="left", color=C_TEXT, fontsize=11)
            ax.tick_params(colors=C_MUTED, labelsize=9, length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Устойчивость: соседние параметры (жирным — основной вариант)",
                 x=0.01, ha="left", color=C_TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_walkforward(curves, path):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for name, (eq, color) in curves.items():
        dd = (eq / eq.cummax() - 1).min() * 100
        ax.plot(eq.index, eq / eq.iloc[0], color=color, lw=2,
                label=f"{name}: ×{eq.iloc[-1] / eq.iloc[0]:.1f}, худшая просадка {dd:.0f} %")
    log_axis(ax)
    ax.set_ylabel("Капитал, во сколько раз", color=C_TEXT)
    ax.set_title(f"Walk-forward: каждый год берём вариант, лучший по прошлым данным ({WF_FIRST_YEAR}–2026)",
                 loc="left", color=C_TEXT, fontsize=12)
    leg = ax.legend(loc="upper left", fontsize=10, framealpha=0.92, facecolor="white", edgecolor="none")
    leg.set_zorder(5)
    style(ax)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- Walk-forward ----------------------------------------------------------
def walk_forward(curves):
    """
    Каждый год выбираем вариант с лучшим Шарпом на всей истории до начала года и берём его
    дневные доходности за этот год. Склеиваем годы в одну кривую.
    """
    rets = pd.DataFrame({cfg: eq.pct_change() for cfg, eq in curves.items()})
    parts, picks = [], []
    for y in range(WF_FIRST_YEAR, rets.index[-1].year + 1):
        train = rets[rets.index < f"{y}-01-01"].dropna()
        sharpe = train.mean() / train.std() * np.sqrt(365)
        best = sharpe.idxmax()
        test = rets.loc[(rets.index >= f"{y}-01-01") & (rets.index < f"{y + 1}-01-01"), best]
        parts.append(test)
        picks.append((y, best, sharpe[best], (1 + test).prod() - 1))
    base_day = rets.index[rets.index < f"{WF_FIRST_YEAR}-01-01"][-1]
    eq = pd.concat([pd.Series([1.0], index=[base_day]), (1 + pd.concat(parts)).cumprod()])
    return eq, picks


def cfg_name(cfg):
    n, k_atr, filt = cfg
    return f"канал {n}, стоп {k_atr:g} ATR{', фильтр BTC' if filt else ''}"


# --- Главная ---------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    panel = load_panel(UNIVERSE)
    start = max(GRID_N) + 1             # общий старт для всех вариантов и бенчмарков
    a = prepare(panel, ENTRY_N)
    regime = btc_regime(a["dates"])
    btc = a["symbols"].index("BTCUSDT")
    print(f"Период: {a['dates'][start]:%Y-%m-%d} — {a['dates'][-1]:%Y-%m-%d}, монет: {len(UNIVERSE)}; "
          f"BTC выше {REGIME_LEN}-дневной средней {regime[start:].mean():.0%} дней")
    for k, s in enumerate(a["symbols"]):
        if a["last"][k] < len(a["dates"]) - 1:
            print(f"  {s}: данные заканчиваются {a['dates'][a['last'][k]]:%Y-%m-%d} (делистинг)")

    # 1) основной вариант и он же с фильтром рынка
    eq, ex, trades = simulate(a, TRAIL_ATR, start, record=True)
    eq_f, ex_f, trades_f = simulate(a, TRAIL_ATR, start, record=True, allow=regime)
    trades.to_csv(OUT_DIR / "trend_trades.csv", index=False)
    trades_f.to_csv(OUT_DIR / "trend_trades_filter.csv", index=False)
    bh_all = buy_and_hold(a, start, range(len(UNIVERSE)))
    bh_btc = buy_and_hold(a, start, [btc])

    head = f"{'':<28}{'Итог':>9}{'CAGR':>8}{'Волат':>7}{'Шарп':>8}{'Просад':>8}{'Calmar':>8}"
    for title, pick in [("ВЕСЬ ПЕРИОД", lambda s: s), ("ОБУЧЕНИЕ 2020–2023", lambda s: split(s)[0]),
                        ("ПРОВЕРКА 2024–2026", lambda s: split(s)[1])]:
        print(f"\n{title}\n{head}")
        print(fmt_row(f"Пробой {ENTRY_N} / стоп {TRAIL_ATR:g} ATR", metrics(pick(eq))))
        print(fmt_row("То же + фильтр BTC", metrics(pick(eq_f))))
        print(fmt_row("Корзина: купил и держал", metrics(pick(bh_all))))
        print(fmt_row("BTC: купил и держал", metrics(pick(bh_btc))))

    years = (eq.index[-1] - eq.index[0]).days / 365.25
    for name, tr, exp in [("СДЕЛКИ", trades, ex), ("СДЕЛКИ С ФИЛЬТРОМ", trades_f, ex_f)]:
        R = tr["R"]
        top = R.sort_values(ascending=False)
        n_top = max(1, len(R) // 10)
        print(f"\n{name}: {len(R)} (~{len(R) / years:.0f} в год), прибыльных {(R > 0).mean():.0%}, "
              f"средний R {R.mean():+.2f}, медиана {R.median():+.2f}, лучшая {R.max():+.1f}R")
        print(f"  медианное время в сделке: {tr['дней'].median():.0f} дн.; "
              f"сделок больше 5R: {(R > 5).sum()}; лучшие 10 % сделок дали {top.iloc[:n_top].sum():+.0f}R "
              f"из итоговых {R.sum():+.0f}R")
        print(f"  средняя загрузка капитала: {exp.mean():.0%} (максимум {exp.max():.0%})")
    print("  сумма R по монетам (без фильтра): " + ", ".join(
        f"{s.replace('USDT', '')} {v:+.0f}" for s, v in trades.groupby("монета")["R"].sum().sort_values(
            ascending=False).items()))

    # 2) случайные входы: та же частота входов, те же выходы и размер позиций
    flat_days = sum(((~np.isnan(a["C"][start:, k])) & (np.arange(start, len(a["dates"])) < a["last"][k])).sum()
                    for k in range(len(UNIVERSE))) * (1 - ex.mean())
    p = len(trades) / flat_days
    rng = np.random.default_rng(42)
    rand_rows = []
    for _ in range(N_RANDOM):
        mask = rng.random(a["C"].shape) < p
        req, rex, _ = simulate(a, TRAIL_ATR, start, entry_mask=mask, rng=rng)
        m_all, m_out = metrics(req), metrics(split(req)[1])
        rand_rows.append(dict(sharpe=m_all["sharpe"], cagr=m_all["cagr"], maxdd=m_all["maxdd"],
                              sharpe_out=m_out["sharpe"], exposure=rex.mean()))
    rand = pd.DataFrame(rand_rows)
    m_eq, m_eq_out = metrics(eq), metrics(split(eq)[1])
    print(f"\nСЛУЧАЙНЫЕ ВХОДЫ ({N_RANDOM} прогонов, вероятность входа {p:.3f} в день на монету, "
          f"средняя загрузка капитала {rand['exposure'].mean():.0%} против {ex.mean():.0%} у сигнала)")
    print(f"  Шарп: медиана {rand['sharpe'].median():.2f} (5–95 %: {rand['sharpe'].quantile(.05):.2f}"
          f"…{rand['sharpe'].quantile(.95):.2f}); сигнал пробоя {m_eq['sharpe']:.2f} — лучше "
          f"{(rand['sharpe'] < m_eq['sharpe']).mean():.0%} случайных")
    print(f"  Шарп на проверке: медиана {rand['sharpe_out'].median():.2f}; сигнал {m_eq_out['sharpe']:.2f} — лучше "
          f"{(rand['sharpe_out'] < m_eq_out['sharpe']).mean():.0%} случайных")
    print(f"  CAGR: медиана {rand['cagr'].median():+.0%}, сигнал {m_eq['cagr']:+.0%}; "
          f"просадка: медиана {rand['maxdd'].median():.0%}, сигнал {m_eq['maxdd']:.0%}")

    # 3) устойчивость: соседние параметры, без фильтра и с фильтром
    curves = {}
    for n in GRID_N:
        an = prepare(panel, n)
        for k_atr in GRID_ATR:
            for filt in (False, True):
                curves[(n, k_atr, filt)], _, _ = simulate(an, k_atr, start, allow=regime if filt else None)
    grid_rows = []
    for (n, k_atr, filt), g in curves.items():
        gi, go = split(g)
        grid_rows.append(dict(n=n, atr=k_atr, filter=filt, sharpe_in=metrics(gi)["sharpe"],
                              sharpe_out=metrics(go)["sharpe"], cagr=metrics(g)["cagr"], maxdd=metrics(g)["maxdd"]))
    grid = pd.DataFrame(grid_rows)
    print("\nУСТОЙЧИВОСТЬ (Шарп обучение / проверка, CAGR, просадка за весь период)")
    print(f"  {'':<24}{'без фильтра':<32}с фильтром BTC")
    for n in GRID_N:
        for k_atr in GRID_ATR:
            r0 = grid[(grid.n == n) & (grid.atr == k_atr) & ~grid["filter"]].iloc[0]
            r1 = grid[(grid.n == n) & (grid.atr == k_atr) & grid["filter"]].iloc[0]
            mark = "  <- основной" if (n == ENTRY_N and k_atr == TRAIL_ATR) else ""
            print(f"  канал {n:>3}, стоп {k_atr:g} ATR:   "
                  f"{r0.sharpe_in:5.2f} / {r0.sharpe_out:5.2f}, {r0.cagr:+4.0%}, {r0.maxdd:4.0%}    "
                  f"{r1.sharpe_in:5.2f} / {r1.sharpe_out:5.2f}, {r1.cagr:+4.0%}, {r1.maxdd:4.0%}{mark}")
    better = (grid[grid["filter"]].set_index(["n", "atr"])[["sharpe_in", "sharpe_out"]]
              > grid[~grid["filter"]].set_index(["n", "atr"])[["sharpe_in", "sharpe_out"]])
    print(f"  фильтр поднял Шарп: на обучении в {better['sharpe_in'].sum()} из {len(better)} вариантов, "
          f"на проверке в {better['sharpe_out'].sum()} из {len(better)}")
    bh_out = metrics(split(bh_all)[1])["sharpe"]
    print(f"  для сравнения, корзина «купил и держал»: Шарп на проверке {bh_out:.2f}")

    # 4) walk-forward: каждый год — лучший из 24 вариантов по прошлым данным
    wf, picks = walk_forward(curves)
    print(f"\nWALK-FORWARD (выбор из {len(curves)} вариантов по Шарпу на всей предыдущей истории)")
    for y, cfg, sh, ret in picks:
        print(f"  {y}: {cfg_name(cfg):<34} (Шарп в прошлом {sh:.2f}) -> за год {ret:+.0%}")
    base = wf.index[0]
    span = {"Walk-forward": wf, f"Пробой {ENTRY_N} / стоп {TRAIL_ATR:g} ATR": eq.loc[base:],
            "То же + фильтр BTC": eq_f.loc[base:], "Корзина: купил и держал": bh_all.loc[base:],
            "BTC: купил и держал": bh_btc.loc[base:]}
    print(f"{head}")
    for name, s in span.items():
        print(fmt_row(name, metrics(s)))

    plot_equity({f"Пробой {ENTRY_N} дней, стоп {TRAIL_ATR:g} ATR": (eq, C_STRAT),
                 "Пробой + фильтр BTC": (eq_f, C_FILTER),
                 f"Корзина {len(UNIVERSE)} монет: купил и держал": (bh_all, C_BASKET),
                 "BTC: купил и держал": (bh_btc, C_BTC)}, OUT_DIR / "trend_equity.png")
    plot_random(rand, m_eq, metrics(bh_all), OUT_DIR / "trend_random.png")
    plot_grid(grid, OUT_DIR / "trend_grid.png")
    plot_walkforward({"Пробой без фильтра (заданный заранее)": (eq.loc[base:], C_STRAT),
                      "Пробой + фильтр BTC": (eq_f.loc[base:], C_FILTER),
                      "Walk-forward": (wf, C_WF),
                      "Корзина: купил и держал": (bh_all.loc[base:], C_BASKET)}, OUT_DIR / "trend_walkforward.png")
    print("\nГрафики: results/trend_equity.png, trend_random.png, trend_grid.png, trend_walkforward.png; "
          "сделки: results/trend_trades*.csv")


if __name__ == "__main__":
    main()
