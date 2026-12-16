"""
Análisis con Meta Prophet para pronosticar vista_publico (datos desde 2005).

Qué hace
    1. Ajusta Prophet sobre log(y) (tendencia lineal por tramos + estacionalidad anual
       de Fourier + regresores opcionales).
    2. Evalúa tres variantes con la MISMA validación rolling-origin (9 orígenes, 12 meses)
       de comparacion_modelos.py, y las compara contra los modelos ya evaluados
       (lee resultados_comparacion_AAAA/pronosticos_rolling.csv). Requiere haber corrido antes:
           python comparacion_modelos.py 2005
    3. Descompone el ajuste (tendencia / estacionalidad / efecto diciembre) y produce el
       pronóstico final a 12 meses con intervalos.

Variantes
    Prophet            : tendencia + estacionalidad anual, sin regresores (configuración estándar).
    Prophet + exógenas : añade diciembre, días laborales, TIIE28 y inflación rezagadas 12m
                         (mismos regresores que ARIMAX/SARIMAX; futuros conocidos).
    Prophet ajustado   : como la anterior pero con changepoint_prior_scale y
                         seasonality_prior_scale elegidos en un holdout interno del primer
                         entrenamiento (sin mirar los folds de prueba).

Nota: Prophet entrena desde AAAA-01 (la muestra de ARIMA inicia 12 meses después por los
rezagos), pero se evalúa en exactamente los mismos meses de prueba.

Uso: python prophet_analisis.py [AAAA]   (por defecto 2005)
"""
import itertools
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
BASE = Path(__file__).parent
ANIO = sys.argv[1] if len(sys.argv) > 1 else "2005"
DIR_PREV = BASE / f"resultados_comparacion_{ANIO}"
DIR_FIG = BASE / f"graficas_prophet_{ANIO}"
DIR_RES = BASE / f"resultados_prophet_{ANIO}"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)

H, LAG = 12, 12
FIGSIZE = (13.33, 7.5)  # 16:9
AZUL, NARANJA, GRIS, ROJO, VERDE, MORADO = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57", "#7B3FA0"
CIAN = "#17A2B8"
plt.rcParams.update({
    "figure.figsize": FIGSIZE, "figure.dpi": 100, "savefig.dpi": 150, "font.size": 14,
    "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 15,
    "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2.2,
})
miles_mm = plt.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}")  # millones -> miles de millones


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Datos y regresores
# --------------------------------------------------------------------------- #
df = pd.read_excel(BASE / "datos_limpios_promedio.xlsx", sheet_name="panel_mensual",
                   parse_dates=["fecha"]).set_index("fecha").sort_index()
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp("M")
df = df.loc[f"{ANIO}-01-01":]
ly = np.log(df["vista_publico"].astype(float))  # log: estabiliza varianza; errores ~ %

# Fechas futuras y regresores sobre el calendario completo (histórico + 12 meses)
idx_fut = pd.date_range(ly.index[-1] + pd.offsets.MonthEnd(1), periods=H, freq="ME")
idx_all = ly.index.append(idx_fut)


def dias_laborales(idx):
    return pd.Series([np.busday_count(f.to_period("M").start_time.date(),
                                      (f.to_period("M") + 1).start_time.date()) for f in idx],
                     index=idx, dtype=float)


REG = pd.DataFrame(index=idx_all)
REG["diciembre"] = (idx_all.month == 12).astype(float)
REG["dias_laborales"] = dias_laborales(idx_all)
fuente = df[["tiie28", "inpc_var_anual"]].reindex(idx_all)
REG["tiie28_lag"] = fuente["tiie28"].shift(LAG)          # rezago 12m: futuro ya observado
REG["inflacion_lag"] = fuente["inpc_var_anual"].shift(LAG)
# Con rezagos de 12m los primeros 12 meses no existen: se imputan con el primer valor válido
# SOLO para entrenar Prophet (que no admite NaN); es una aproximación menor y documentada.
REG = REG.bfill()
# Estandarizar con la media/desv. del histórico (Prophet también estandariza, pero así los
# coeficientes son comparables)
REG = (REG - REG.loc[ly.index].mean()) / REG.loc[ly.index].std()

REG_COMPLETO = ["diciembre", "dias_laborales", "tiie28_lag", "inflacion_lag"]
REG_CORTO = ["diciembre"]


def prophet_fit(y, regs, cps=0.05, sps=10.0, nfourier=5):
    """Entrena Prophet sobre y (log) con los regresores indicados."""
    m = Prophet(growth="linear", yearly_seasonality=False, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=cps,
                seasonality_prior_scale=sps, interval_width=0.95)
    # Estacionalidad anual mensual: periodo 365.25 días con orden de Fourier ajustable
    m.add_seasonality(name="anual", period=365.25, fourier_order=nfourier)
    for r in regs:
        m.add_regressor(r, standardize=False)
    d = pd.DataFrame({"ds": y.index, "y": y.values})
    for r in regs:
        d[r] = REG.loc[y.index, r].values
    m.fit(d)
    return m


def prophet_pred(m, fechas, regs):
    f = pd.DataFrame({"ds": fechas})
    for r in regs:
        f[r] = REG.loc[fechas, r].values
    return m.predict(f)


# --------------------------------------------------------------------------- #
# 2. Hiperparámetros (holdout interno del primer entrenamiento)
# --------------------------------------------------------------------------- #
# Los orígenes son idénticos a comparacion_modelos.py: se leen del CSV previo.
prev = pd.read_csv(DIR_PREV / "pronosticos_rolling.csv", parse_dates=["origen", "fecha"])
origenes = prev.groupby("fold")["origen"].first().sort_index()
print(f"Orígenes de validación: {origenes.iloc[0]:%Y-%m} … {origenes.iloc[-1]:%Y-%m}")

y_first = ly.loc[:origenes.iloc[0]]
y_in, y_out = y_first.iloc[:-H], y_first.iloc[-H:]
busq = []
for cps, sps, nf in itertools.product([0.005, 0.02, 0.05, 0.2], [1.0, 10.0], [3, 6]):
    m = prophet_fit(y_in, REG_COMPLETO, cps, sps, nf)
    p = prophet_pred(m, y_out.index, REG_COMPLETO)["yhat"].values
    busq.append({"changepoint_prior_scale": cps, "seasonality_prior_scale": sps,
                 "fourier_order": nf, "MAPE interno %": np.mean(np.abs(np.exp(p) / np.exp(y_out.values) - 1)) * 100})
busq = pd.DataFrame(busq).sort_values("MAPE interno %").reset_index(drop=True)
busq.round(3).to_csv(DIR_RES / "busqueda_hiperparametros_prophet.csv", index=False)
best = busq.iloc[0]
HP = dict(cps=best.changepoint_prior_scale, sps=best.seasonality_prior_scale,
          nfourier=int(best.fourier_order))
print("Hiperparámetros elegidos:", HP)

VARIANTES = {
    "Prophet": (REG_CORTO[:0], dict()),                       # sin regresores, valores por defecto
    "Prophet + exógenas": (REG_COMPLETO, dict()),
    "Prophet ajustado": (REG_COMPLETO, HP),
}

# --------------------------------------------------------------------------- #
# 3. Validación rolling-origin (mismos folds que comparacion_modelos.py)
# --------------------------------------------------------------------------- #
filas = []
for k, o in origenes.items():
    ytr = ly.loc[:o]
    fechas_test = prev[(prev.fold == k)].sort_values("h")["fecha"].unique()
    real = prev[(prev.fold == k) & (prev.modelo == "Naive")].sort_values("h")["real"].values
    for nombre, (regs, hp) in VARIANTES.items():
        m = prophet_fit(ytr, regs, **hp)
        pred = np.exp(prophet_pred(m, pd.DatetimeIndex(fechas_test), regs)["yhat"].values)
        for h in range(H):
            filas.append({"fold": k, "origen": o, "modelo": nombre, "h": h + 1,
                          "fecha": fechas_test[h], "real": real[h], "pred": pred[h]})
    print(f"Fold {k + 1}/{len(origenes)} listo (entrena hasta {o:%Y-%m})")

P = pd.DataFrame(filas)
ALL = pd.concat([prev, P], ignore_index=True)
ALL["error"] = ALL["real"] - ALL["pred"]
ALL["ape"] = ALL["error"].abs() / ALL["real"] * 100
ALL.to_csv(DIR_RES / "pronosticos_rolling_con_prophet.csv", index=False)

met = ALL.groupby("modelo").agg(MAPE=("ape", "mean"), MAE=("error", lambda e: e.abs().mean()),
                                RMSE=("error", lambda e: np.sqrt((e ** 2).mean()))).sort_values("MAPE")
mape_fold = ALL.groupby(["modelo", "fold"])["ape"].mean().unstack(0)
mejor_ref = "SARIMA"
met["% folds mejor que SARIMA"] = [
    (mape_fold[m] < mape_fold[mejor_ref]).mean() * 100 if m != mejor_ref else np.nan for m in met.index]
met["ranking"] = np.arange(1, len(met) + 1)
met.round(3).to_csv(DIR_RES / "metricas_con_prophet.csv")
print("\nMétricas con Prophet:\n", met.round(3).to_string())
por_h = ALL.groupby(["modelo", "h"])["ape"].mean().unstack(0)
por_h.round(3).to_csv(DIR_RES / "mape_por_horizonte_con_prophet.csv")

es_prophet = lambda m: m.startswith("Prophet")
COL = {m: (NARANJA if es_prophet(m) else AZUL if m in ("SARIMA", "SARIMAX", "ARIMA", "ARIMAX")
           else GRIS) for m in met.index}

# --------------------------------------------------------------------------- #
# 4. Visuales
# --------------------------------------------------------------------------- #
# 4.1 Ranking
fig, ax = plt.subplots()
v = met["MAPE"][::-1]
ax.barh(v.index, v.values, color=[COL[m] for m in v.index])
for i, (m, val) in enumerate(v.items()):
    ax.text(val + .03, i, f"{val:.2f}%", va="center", fontsize=13)
ax.set_xlabel("MAPE promedio (rolling-origin, horizonte 12 meses)")
ax.set_title("Prophet vs. el resto de los modelos")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (NARANJA, AZUL, GRIS)],
          ["Prophet", "Familia ARIMA", "Otros"], loc="lower right")
guardar(fig, "P1_ranking_con_prophet")

# 4.2 MAPE por horizonte
fig, ax = plt.subplots()
for m in ["Prophet", "Prophet + exógenas", "Prophet ajustado", "SARIMA", "SARIMAX", "ETS", "Naive"]:
    if m in por_h.columns:
        ax.plot(por_h.index, por_h[m], marker="o", ms=5, lw=4 if es_prophet(m) else 2,
                ls="-" if es_prophet(m) else "--",
                color={"Prophet": NARANJA, "Prophet + exógenas": ROJO, "Prophet ajustado": MORADO,
                       "SARIMA": AZUL, "SARIMAX": CIAN, "ETS": VERDE, "Naive": GRIS}[m], label=m)
ax.set_xticks(range(1, H + 1))
ax.set_xlabel("Horizonte (meses)")
ax.set_ylabel("MAPE (%)")
ax.set_title("Error según el horizonte de pronóstico")
ax.legend(ncol=3, loc="upper left")
guardar(fig, "P2_mape_por_horizonte")

# 4.3 Estabilidad por fold
orden = [m for m in met.index if es_prophet(m) or m in ("SARIMA", "SARIMAX", "ETS", "Naive")]
fig, ax = plt.subplots()
bp = ax.boxplot([mape_fold[m].values for m in orden], tick_labels=orden, patch_artist=True,
                medianprops=dict(color="k", linewidth=2))
for patch, m in zip(bp["boxes"], orden):
    patch.set_facecolor(COL[m])
    patch.set_alpha(.7)
ax.set_ylabel("MAPE por fold (%)")
ax.set_title("Estabilidad entre orígenes de validación")
guardar(fig, "P3_boxplot_folds")

# 4.4 Pronósticos del último fold
ult = ALL[ALL.fold == ALL.fold.max()]
fig, ax = plt.subplots()
hist = np.exp(ly.loc[:origenes.iloc[-1]].iloc[-48:])
real_u = ult[ult.modelo == "Naive"].sort_values("h")
ax.plot(hist.index, hist, color="k", lw=2.5, label="Histórico")
ax.plot(real_u["fecha"], real_u["real"], color="k", marker="o", label="Real (prueba)")
for m, c in [("Prophet", NARANJA), ("Prophet ajustado", MORADO), ("SARIMA", AZUL), ("ETS", VERDE)]:
    s = ult[ult.modelo == m].sort_values("h")
    ax.plot(s["fecha"], s["pred"], color=c, lw=2.5, ls="-" if es_prophet(m) else "--",
            label=f"{m} (MAPE fold {s['ape'].mean():.1f}%)")
ax.yaxis.set_major_formatter(miles_mm)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title("Último fold: pronóstico de los 12 meses siguientes")
ax.legend(loc="upper left")
guardar(fig, "P4_pronosticos_ultimo_fold")

# 4.5 Error por mes objetivo (¿captura diciembre/enero?)
ALL["mes"] = ALL["fecha"].dt.month
sel = ["Prophet", "Prophet + exógenas", "Prophet ajustado", "SARIMA", "ETS"]
tm = ALL[ALL.modelo.isin(sel)].groupby(["modelo", "mes"])["ape"].mean().unstack(1).loc[sel]
fig, ax = plt.subplots()
w = .8 / len(tm)
cols = {"Prophet": NARANJA, "Prophet + exógenas": ROJO, "Prophet ajustado": MORADO,
        "SARIMA": AZUL, "ETS": VERDE}
for i, (m, fila) in enumerate(tm.iterrows()):
    ax.bar(np.arange(1, 13) + i * w - .4 + w / 2, fila.values, w, color=cols[m], label=m)
ax.set_xticks(range(1, 13), ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep",
                             "Oct", "Nov", "Dic"])
ax.set_ylabel("MAPE (%)")
ax.set_title("Error por mes objetivo")
ax.legend(ncol=3, loc="upper right")
guardar(fig, "P5_error_por_mes")

# --------------------------------------------------------------------------- #
# 5. Ajuste final, componentes y pronóstico a 12 meses
# --------------------------------------------------------------------------- #
# Se usa la variante de mejor MAPE entre las de Prophet
mejor_prophet = met.loc[[m for m in met.index if es_prophet(m)]].index[0]
regs_f, hp_f = VARIANTES[mejor_prophet]
print(f"\nVariante Prophet usada para el pronóstico final: {mejor_prophet}")
mf = prophet_fit(ly, regs_f, **hp_f)
todo = prophet_pred(mf, idx_all, regs_f)
todo.index = idx_all

# 5.1 Componentes: tendencia, estacionalidad anual y regresores
comp = [("trend", "Tendencia (log)", AZUL), ("anual", "Estacionalidad anual", VERDE)]
if "diciembre" in regs_f:
    comp.append(("extra_regressors_additive", "Regresores (diciembre, calendario, tasas)", NARANJA))
fig, axs = plt.subplots(len(comp), 1, sharex=True)
for ax, (c, tit, col) in zip(np.atleast_1d(axs), comp):
    ax.plot(todo.index, todo[c], color=col)
    ax.axvline(ly.index[-1], color=GRIS, ls=":")
    ax.set_ylabel(tit, fontsize=11)
fig.suptitle(f"Componentes de {mejor_prophet}", fontsize=22, fontweight="bold")
guardar(fig, "P6_componentes")

# 5.2 Perfil estacional de Prophet por mes (efecto aditivo en log ≈ %)
efecto_mes = (todo.loc[ly.index, "anual"] + (todo.loc[ly.index, "extra_regressors_additive"]
              if "extra_regressors_additive" in todo else 0)).groupby(ly.index.month).mean() * 100
fig, ax = plt.subplots()
ax.bar(["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"],
       efecto_mes.values, color=[NARANJA if m == 12 else AZUL for m in range(1, 13)])
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("Efecto estacional sobre el nivel (%)")
ax.set_title("Perfil estacional estimado por Prophet")
guardar(fig, "P7_perfil_estacional")

# 5.3 Pronóstico final con intervalos
fut = todo.loc[idx_fut]
pron = np.exp(fut["yhat"])
lo, hi = np.exp(fut["yhat_lower"]), np.exp(fut["yhat_upper"])
sal = pd.DataFrame({"pronostico": pron, "ic95_inf": lo, "ic95_sup": hi})
sal.index.name = "fecha"
sal.round(0).to_csv(DIR_RES / "pronostico_12m_prophet.csv")
print("\nPronóstico 12 meses (Prophet):\n", sal.round(0).to_string())

y_nivel = np.exp(ly)
var12 = (pron.iloc[-1] / y_nivel.iloc[-1] - 1) * 100
fig, ax = plt.subplots()
h_ = y_nivel.iloc[-84:]
ax.plot(h_.index, h_, color=AZUL, label="Histórico")
ax.plot(np.exp(todo.loc[h_.index, "yhat"]), color=GRIS, ls="--", lw=1.5, label="Ajuste Prophet")
ax.plot(pron.index, pron, color=NARANJA, marker="o", label=f"Pronóstico {mejor_prophet}")
ax.fill_between(pron.index, lo, hi, color=NARANJA, alpha=.2, label="IC 95%")
ax.axvline(ly.index[-1], color=GRIS, ls=":")
ax.yaxis.set_major_formatter(miles_mm)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title(f"Pronóstico Prophet a 12 meses: {var12:+.1f}% vs. último dato")
ax.legend(loc="upper left")
guardar(fig, "P8_pronostico_12m")

# 5.4 Pronóstico de Prophet vs. SARIMAX del script principal (si existe su CSV)
f_sarimax = BASE / f"resultados_{ANIO}" / "pronostico_12m.csv"
if f_sarimax.exists():
    sx = pd.read_csv(f_sarimax, parse_dates=["fecha"]).set_index("fecha")
    fig, ax = plt.subplots()
    ax.plot(y_nivel.iloc[-48:], color=AZUL, label="Histórico")
    ax.plot(pron, color=NARANJA, marker="o", label="Prophet")
    ax.fill_between(pron.index, lo, hi, color=NARANJA, alpha=.15)
    ax.plot(sx["pronostico"], color=ROJO, marker="s", label=f"SARIMAX (desde {ANIO})")
    ax.fill_between(sx.index, sx["ic95_inf"], sx["ic95_sup"], color=ROJO, alpha=.12)
    ax.yaxis.set_major_formatter(miles_mm)
    ax.set_ylabel("Miles de millones de pesos")
    ax.set_title("Pronóstico final: Prophet vs. SARIMAX")
    ax.legend(loc="upper left")
    guardar(fig, "P9_prophet_vs_sarimax")

print(f"\nListo. Gráficas en {DIR_FIG} | Resultados en {DIR_RES}")
