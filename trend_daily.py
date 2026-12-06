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

Запуск (сначала скачай дневки, команда есть в README):
    python trend_daily.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "results"

# Цвета графиков: первые три слота проверенной палитры + текст и сетка
C_STRAT, C_BASKET, C_BTC = "#257de0", "#f47230", "#00b894"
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
        frames[s] = df[["open", "high", "low", "close"]].astype(float)
    return {f: pd.DataFrame({s: frames[s][f] for s in symbols}) for f in ["open", "high", "low", "close"]}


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
def simulate(a, trail_atr, start, entry_mask=None, rng=None, record=False):
    """
    Побарный прогон портфеля. Сигналы считаются на закрытии дня, сделки — на открытии следующего.
    entry_mask — свои сигналы входа (для случайных входов), rng — случайный порядок входов.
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

        if t < T - 1:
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


def plot_equity(curves, path):
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                    gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.08))
    for name, (eq, color) in curves.items():
        dd = (eq / eq.cummax() - 1) * 100
        ax.plot(eq.index, eq / eq.iloc[0], color=color, lw=2,
                label=f"{name}: ×{eq.iloc[-1] / eq.iloc[0]:.1f}, худшая просадка {dd.min():.0f} %")
        ax_dd.plot(dd.index, dd, color=color, lw=1.5)
    ax.set_yscale("log")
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
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in [(axes[0], "sharpe_in", "Шарп, обучение 2020–2023"),
                           (axes[1], "sharpe_out", "Шарп, проверка 2024–2026")]:
        m = grid.pivot(index="n", columns="atr", values=key)
        lim = max(abs(grid[["sharpe_in", "sharpe_out"]].to_numpy()).max(), 0.1)
        ax.imshow(m.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                bold = m.index[i] == ENTRY_N and m.columns[j] == TRAIL_ATR
                ax.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", color=C_TEXT,
                        fontsize=10, fontweight="bold" if bold else "normal")
        ax.set_xticks(range(m.shape[1]), [f"{x:g} ATR" for x in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"канал {x}" for x in m.index])
        ax.set_title(title, loc="left", color=C_TEXT, fontsize=11)
        ax.tick_params(colors=C_MUTED, labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Устойчивость: соседние параметры (жирным — основной вариант)",
                 x=0.01, ha="left", color=C_TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- Главная ---------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    panel = load_panel(UNIVERSE)
    start = max(GRID_N) + 1             # общий старт для всех вариантов и бенчмарков
    a = prepare(panel, ENTRY_N)
    btc = a["symbols"].index("BTCUSDT")
    print(f"Период: {a['dates'][start]:%Y-%m-%d} — {a['dates'][-1]:%Y-%m-%d}, монет: {len(UNIVERSE)}")
    for k, s in enumerate(a["symbols"]):
        if a["last"][k] < len(a["dates"]) - 1:
            print(f"  {s}: данные заканчиваются {a['dates'][a['last'][k]]:%Y-%m-%d} (делистинг)")

    # 1) основной вариант
    eq, ex, trades = simulate(a, TRAIL_ATR, start, record=True)
    trades.to_csv(OUT_DIR / "trend_trades.csv", index=False)
    bh_all = buy_and_hold(a, start, range(len(UNIVERSE)))
    bh_btc = buy_and_hold(a, start, [btc])

    head = f"{'':<28}{'Итог':>9}{'CAGR':>8}{'Волат':>7}{'Шарп':>8}{'Просад':>8}{'Calmar':>8}"
    for title, pick in [("ВЕСЬ ПЕРИОД", lambda s: s), ("ОБУЧЕНИЕ 2020–2023", lambda s: split(s)[0]),
                        ("ПРОВЕРКА 2024–2026", lambda s: split(s)[1])]:
        print(f"\n{title}\n{head}")
        print(fmt_row(f"Пробой {ENTRY_N} / стоп {TRAIL_ATR:g} ATR", metrics(pick(eq))))
        print(fmt_row("Корзина: купил и держал", metrics(pick(bh_all))))
        print(fmt_row("BTC: купил и держал", metrics(pick(bh_btc))))

    R = trades["R"]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    top = R.sort_values(ascending=False)
    n_top = max(1, len(R) // 10)
    print(f"\nСДЕЛКИ: {len(R)} (~{len(R) / years:.0f} в год), прибыльных {(R > 0).mean():.0%}, "
          f"средний R {R.mean():+.2f}, медиана {R.median():+.2f}, лучшая {R.max():+.1f}R")
    print(f"  медианное время в сделке: {trades['дней'].median():.0f} дн.; "
          f"сделок больше 5R: {(R > 5).sum()}; лучшие 10 % сделок дали {top.iloc[:n_top].sum():+.0f}R "
          f"из итоговых {R.sum():+.0f}R")
    print(f"  средняя загрузка капитала: {ex.mean():.0%} (максимум {ex.max():.0%})")
    print("  сумма R по монетам: " + ", ".join(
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

    # 3) устойчивость: соседние параметры
    grid_rows = []
    for n in GRID_N:
        an = prepare(panel, n)
        for k_atr in GRID_ATR:
            g, _, _ = simulate(an, k_atr, start)
            gi, go = split(g)
            grid_rows.append(dict(n=n, atr=k_atr, sharpe_in=metrics(gi)["sharpe"],
                                  sharpe_out=metrics(go)["sharpe"], cagr=metrics(g)["cagr"],
                                  maxdd=metrics(g)["maxdd"]))
    grid = pd.DataFrame(grid_rows)
    print("\nУСТОЙЧИВОСТЬ (Шарп обучение / проверка, CAGR, просадка за весь период)")
    for r in grid.itertuples():
        mark = "  <- основной" if (r.n == ENTRY_N and r.atr == TRAIL_ATR) else ""
        print(f"  канал {r.n:>3}, стоп {r.atr:g} ATR: {r.sharpe_in:5.2f} / {r.sharpe_out:5.2f}, "
              f"{r.cagr:+5.0%}, {r.maxdd:5.0%}{mark}")
    bh_out = metrics(split(bh_all)[1])["sharpe"]
    print(f"  для сравнения, корзина «купил и держал»: Шарп на проверке {bh_out:.2f}")

    plot_equity({f"Пробой {ENTRY_N} дней, стоп {TRAIL_ATR:g} ATR": (eq, C_STRAT),
                 f"Корзина {len(UNIVERSE)} монет: купил и держал": (bh_all, C_BASKET),
                 "BTC: купил и держал": (bh_btc, C_BTC)}, OUT_DIR / "trend_equity.png")
    plot_random(rand, m_eq, metrics(bh_all), OUT_DIR / "trend_random.png")
    plot_grid(grid, OUT_DIR / "trend_grid.png")
    print(f"\nГрафики: results/trend_equity.png, trend_random.png, trend_grid.png; сделки: results/trend_trades.csv")


if __name__ == "__main__":
    main()
