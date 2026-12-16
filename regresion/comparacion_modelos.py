"""
Comparación de modelos de series de tiempo para pronosticar vista_publico (datos desde 2005).

Pregunta: ¿qué tan bien le va a ARIMAX frente a otras familias de modelos?

Familias comparadas (todas sobre log(y) y evaluadas en niveles):
    Referencias : Naive (random walk), Naive con deriva, Naive estacional ajustado
    Suavizamiento: ETS (Holt-Winters amortiguado), Theta
    ARIMA        : ARIMA, ARIMAX, SARIMA, SARIMAX
    Machine Learning (pronóstico recursivo sobre Δlog con rezagos + mes):
                   Ridge, Random Forest

Metodología de evaluación (estándar en series de tiempo):
    * Validación rolling-origin (ventana expansiva): se re-entrena en varios orígenes y
      se pronostican 12 meses hacia adelante. Evita depender de un solo conjunto de prueba.
    * Métricas: MAPE, MAE, RMSE (en niveles), MAPE por horizonte, % de folds ganados
      contra ARIMAX, y prueba de Diebold-Mariano (pérdida cuadrática, corrección de
      Harvey-Leybourne-Newbold) sobre los errores agrupados.
    * Los órdenes ARIMA se eligen por AIC SOLO con el primer conjunto de entrenamiento y
      luego se fijan: así ningún fold usa información futura para seleccionar el modelo.

Exógenas (iguales a las del SARIMAX principal, valores futuros conocidos):
    días laborales, dummy de diciembre, TIIE28 rezagada 12m, inflación anual rezagada 12m.
    Como las exógenas usan rezago de 12 meses, la muestra efectiva inicia en 2006-01
    (2005 se usa para construir los rezagos; el salto de ene-2005 queda fuera).

Uso: python comparacion_modelos.py [AAAA]   (año de inicio, por defecto 2005)
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
BASE = Path(__file__).parent
ANIO = sys.argv[1] if len(sys.argv) > 1 else "2005"
DIR_FIG = BASE / f"graficas_comparacion_{ANIO}"
DIR_RES = BASE / f"resultados_comparacion_{ANIO}"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)

H = 12             # horizonte de pronóstico (meses)
S = 12             # estacionalidad
PASO = 6           # separación entre orígenes de validación (meses)
N_FOLDS = 9        # orígenes: los últimos 12 meses y 8 orígenes previos cada 6 meses (~5 años)
LAG_EXOG = 12

FIGSIZE = (13.33, 7.5)  # 16:9
AZUL, NARANJA, GRIS, ROJO, VERDE, MORADO = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57", "#7B3FA0"
plt.rcParams.update({
    "figure.figsize": FIGSIZE, "figure.dpi": 100, "savefig.dpi": 150, "font.size": 14,
    "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 15,
    "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2.2,
})
miles_mm = plt.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}")  # millones -> miles de millones

# Familia y color de cada modelo (para las gráficas)
FAMILIA = {
    "Naive": ("Referencia", GRIS), "Naive + deriva": ("Referencia", GRIS),
    "Naive estacional": ("Referencia", GRIS),
    "ETS": ("Suavizamiento", MORADO), "Theta": ("Suavizamiento", MORADO),
    "ARIMA": ("ARIMA", AZUL), "SARIMA": ("ARIMA", AZUL),
    "ARIMAX": ("ARIMAX", NARANJA), "SARIMAX": ("ARIMAX", NARANJA),
    "Ridge": ("ML", VERDE), "Random Forest": ("ML", VERDE),
}


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Datos y exógenas
# --------------------------------------------------------------------------- #
df = pd.read_excel(BASE / "datos_limpios_promedio.xlsx", sheet_name="panel_mensual",
                   parse_dates=["fecha"]).set_index("fecha").sort_index()
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp("M")
df.index.freq = "ME"
df = df.loc[f"{ANIO}-01-01":]
ly = np.log(df["vista_publico"].astype(float))  # log: estabiliza varianza, errores ~ %


def dias_laborales(idx):
    """Días lunes-viernes de cada mes (proxy de días hábiles, calculable a futuro)."""
    return pd.Series([np.busday_count(f.to_period("M").start_time.date(),
                                      (f.to_period("M") + 1).start_time.date()) for f in idx],
                     index=idx, dtype=float)


X = pd.DataFrame(index=df.index)
X["dias_laborales"] = dias_laborales(df.index)
X["diciembre"] = (df.index.month == 12).astype(float)
X["tiie28_lag"] = df["tiie28"].shift(LAG_EXOG)
X["inflacion_lag"] = df["inpc_var_anual"].shift(LAG_EXOG)
X = X.dropna()                       # los primeros 12 meses quedan sin rezago
ly = ly.loc[X.index]
X = (X - X.mean()) / X.std()         # estandarizar: estabilidad numérica
print(f"Muestra efectiva: {ly.index.min():%Y-%m} a {ly.index.max():%Y-%m} ({len(ly)} meses)")

n = len(ly)
origenes = [n - H - PASO * k for k in range(N_FOLDS)][::-1]  # posiciones donde termina cada entrenamiento


# --------------------------------------------------------------------------- #
# 2. Selección de órdenes por AIC (solo en el primer entrenamiento)
# --------------------------------------------------------------------------- #
def ajustar_sarimax(y, exog, orden, estac, trend="c"):
    return SARIMAX(y, exog=exog, order=orden, seasonal_order=estac, trend=trend,
                   enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)


def buscar(exog_flag, estacional):
    """Rejilla pequeña por AIC en el primer entrenamiento. d=1 (ADF/KPSS del script principal)."""
    y0 = ly.iloc[:origenes[0]]
    x0 = X.iloc[:origenes[0]] if exog_flag else None
    estac_grid = list(itertools.product(range(2), range(2))) if estacional else [(0, 0)]
    mejor, mejor_aic = None, np.inf
    for p, q in itertools.product(range(3), range(3)):
        for P, Q in estac_grid:
            try:
                est = (P, 0, Q, S) if estacional else (0, 0, 0, 0)
                m = ajustar_sarimax(y0, x0, (p, 1, q), est)
                if m.aic < mejor_aic:
                    mejor, mejor_aic = ((p, 1, q), est), m.aic
            except Exception:
                continue
    return mejor


ORDENES = {}
for nombre, (ex, es) in {"ARIMA": (False, False), "ARIMAX": (True, False),
                         "SARIMA": (False, True), "SARIMAX": (True, True)}.items():
    ORDENES[nombre] = buscar(ex, es)
    print(f"Orden {nombre}: {ORDENES[nombre]}")


# --------------------------------------------------------------------------- #
# 3. Modelos: cada función recibe el entrenamiento y devuelve H pronósticos en log
# --------------------------------------------------------------------------- #
def f_naive(y, **_):
    return np.repeat(y.iloc[-1], H)


def f_deriva(y, **_):
    # random walk con deriva = crecimiento medio histórico por mes
    return y.iloc[-1] + np.arange(1, H + 1) * (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)


def f_naive_est(y, **_):
    # mismo patrón del año previo + crecimiento anual más reciente
    return y.iloc[-S:].values + (y.iloc[-1] - y.iloc[-1 - S])


def f_ets(y, **_):
    # tendencia amortiguada + estacionalidad aditiva (Holt-Winters amortiguado) en logs
    m = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                 seasonal_periods=S).fit(disp=False)
    return m.forecast(H).values


def f_theta(y, **_):
    return ThetaModel(y, period=S).fit().forecast(H).values


def hacer_arima(nombre, exog_flag):
    orden, estac = ORDENES[nombre]

    def f(y, xtr, xte, **_):
        m = ajustar_sarimax(y, xtr if exog_flag else None, orden, estac)
        return m.forecast(H, exog=xte if exog_flag else None).values
    return f


def features_ml(dy, fechas):
    """Rezagos de Δlog y dummies de mes. dy: Series indexada por fecha (con huecos futuros)."""
    F = pd.DataFrame(index=fechas)
    for L in (1, 2, 3, 6, 12):
        F[f"lag{L}"] = dy.reindex(fechas - pd.offsets.MonthEnd(L)).values
    for m in range(1, 13):
        F[f"m{m}"] = (fechas.month == m).astype(float)
    return F


def hacer_ml(modelo_fn):
    """Pronóstico recursivo: predice Δlog_t y lo reinyecta como rezago para t+1."""
    def f(y, **_):
        dy = y.diff().dropna()
        F = features_ml(dy, dy.index).dropna()
        sc = StandardScaler().fit(F)
        mod = modelo_fn().fit(sc.transform(F), dy.loc[F.index])
        hist = dy.copy()
        nivel = y.iloc[-1]
        salida = []
        for h in range(1, H + 1):
            fecha = y.index[-1] + pd.offsets.MonthEnd(h)
            fx = features_ml(hist, pd.DatetimeIndex([fecha]))
            pred = mod.predict(sc.transform(fx))[0]
            hist.loc[fecha] = pred
            nivel += pred
            salida.append(nivel)
        return np.array(salida)
    return f


MODELOS = {
    "Naive": f_naive, "Naive + deriva": f_deriva, "Naive estacional": f_naive_est,
    "ETS": f_ets, "Theta": f_theta,
    "ARIMA": hacer_arima("ARIMA", False), "ARIMAX": hacer_arima("ARIMAX", True),
    "SARIMA": hacer_arima("SARIMA", False), "SARIMAX": hacer_arima("SARIMAX", True),
    "Ridge": hacer_ml(lambda: Ridge(alpha=10.0)),
    "Random Forest": hacer_ml(lambda: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=1)),
}

# --------------------------------------------------------------------------- #
# 4. Validación rolling-origin
# --------------------------------------------------------------------------- #
filas = []
for k, o in enumerate(origenes):
    ytr, yte = ly.iloc[:o], ly.iloc[o:o + H]
    xtr, xte = X.iloc[:o], X.iloc[o:o + H]
    for nombre, fn in MODELOS.items():
        try:
            t0 = time.perf_counter()  # tiempo de ajuste + pronóstico de este fold
            pred = np.asarray(fn(ytr, xtr=xtr, xte=xte), dtype=float)
            t_fit = time.perf_counter() - t0
        except Exception as e:
            print(f"  fold {k} {nombre}: falló ({e})")
            continue
        for h in range(H):
            filas.append({"fold": k, "origen": ytr.index[-1], "modelo": nombre, "h": h + 1,
                          "fecha": yte.index[h], "real": np.exp(yte.iloc[h]), "pred": np.exp(pred[h]),
                          "t_fit": t_fit})
    print(f"Fold {k + 1}/{len(origenes)} listo (entrena hasta {ytr.index[-1]:%Y-%m})")

R = pd.DataFrame(filas)
R["error"] = R["real"] - R["pred"]
R["ape"] = (R["error"].abs() / R["real"]) * 100
R.to_csv(DIR_RES / "pronosticos_rolling.csv", index=False)
pd.Series({k: str(v) for k, v in ORDENES.items()}).to_csv(DIR_RES / "ordenes_arima.csv", header=["orden"])

# --------------------------------------------------------------------------- #
# 5. Métricas
# --------------------------------------------------------------------------- #
met = R.groupby("modelo").agg(MAPE=("ape", "mean"), MAE=("error", lambda e: e.abs().mean()),
                              RMSE=("error", lambda e: np.sqrt((e ** 2).mean())))
mape_fold = R.groupby(["modelo", "fold"])["ape"].mean().unstack(0)
# % de folds en que cada modelo supera a ARIMAX
met["% folds mejor que ARIMAX"] = [
    (mape_fold[m] < mape_fold["ARIMAX"]).mean() * 100 if m != "ARIMAX" else np.nan for m in met.index]


def dm_test(e1, e2, h=H):
    """Diebold-Mariano (pérdida cuadrática) con corrección HLN. H0: igual precisión."""
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    dc = d - d.mean()
    gam = [np.sum(dc[i:] * dc[:T - i]) / T for i in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        return np.nan, np.nan
    dmstat = d.mean() / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dmstat, 2 * (1 - stats.t.cdf(abs(dmstat), df=T - 1))


# DM contra ARIMAX sobre el error al horizonte h=1..12 de cada fold ordenado en el tiempo
pv = {}
base_e = R[R.modelo == "ARIMAX"].sort_values(["fold", "h"])["error"].values / 1e3
for m in met.index:
    if m == "ARIMAX":
        pv[m] = (np.nan, np.nan)
        continue
    e = R[R.modelo == m].sort_values(["fold", "h"])["error"].values / 1e3
    pv[m] = dm_test(e, base_e)  # estadístico > 0: el modelo m tiene MAYOR error que ARIMAX
met["DM vs ARIMAX (estad.)"] = [pv[m][0] for m in met.index]
met["DM p-valor"] = [pv[m][1] for m in met.index]
met = met.sort_values("MAPE")
met["ranking"] = np.arange(1, len(met) + 1)
met.round(3).to_csv(DIR_RES / "metricas_comparacion.csv")
print("\nMétricas (rolling-origin, 12 meses):\n", met.round(3).to_string())

por_h = R.groupby(["modelo", "h"])["ape"].mean().unstack(0)
por_h.round(3).to_csv(DIR_RES / "mape_por_horizonte.csv")
mape_fold.round(3).to_csv(DIR_RES / "mape_por_fold.csv")

# --------------------------------------------------------------------------- #
# 6. Visuales
# --------------------------------------------------------------------------- #
orden_m = met.index.tolist()

# 6.1 Ranking de MAPE (ARIMAX/SARIMAX resaltados por color de familia)
fig, ax = plt.subplots()
vals = met["MAPE"][::-1]
ax.barh(vals.index, vals.values, color=[FAMILIA[m][1] for m in vals.index])
for i, (m, v) in enumerate(vals.items()):
    ax.text(v + .03, i, f"{v:.2f}%", va="center", fontsize=13)
ax.set_xlabel("MAPE promedio (rolling-origin, horizonte 12 meses)")
ax.set_title("Ranking de modelos por error de pronóstico")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in dict.fromkeys(c for _, c in FAMILIA.values())]
nombres = list(dict.fromkeys(f for f, _ in FAMILIA.values()))
ax.legend(handles, nombres, loc="upper right")
guardar(fig, "C1_ranking_mape")

# 6.2 MAE / RMSE / MAPE normalizados vs. mejor modelo (heatmap)
norm = met[["MAPE", "MAE", "RMSE"]].div(met[["MAPE", "MAE", "RMSE"]].min())
fig, ax = plt.subplots()
im = ax.imshow(norm.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=min(3, norm.values.max()))
ax.set_xticks(range(3), ["MAPE", "MAE", "RMSE"])
ax.set_yticks(range(len(norm)), norm.index)
ax.grid(False)
for i in range(norm.shape[0]):
    for j, c in enumerate(["MAPE", "MAE", "RMSE"]):
        ax.text(j, i, f"{met.iloc[i][c]:,.2f}" if c == "MAPE" else f"{met.iloc[i][c]:,.0f}",
                ha="center", va="center", fontsize=12)
fig.colorbar(im, ax=ax, label="Veces el mejor valor (1 = mejor)")
ax.set_title("Métricas relativas al mejor modelo")
guardar(fig, "C2_heatmap_metricas")

# 6.3 MAPE por horizonte para modelos clave
clave = [m for m in ["ARIMAX", "SARIMAX", "ARIMA", "SARIMA", "ETS", "Theta", "Ridge",
                     "Random Forest", "Naive estacional"] if m in por_h.columns]
fig, ax = plt.subplots()
estilos = {"ARIMAX": (NARANJA, "-", 4), "SARIMAX": (ROJO, "-", 4)}
for m in clave:
    c, ls, lw = estilos.get(m, (FAMILIA[m][1], "--", 2))
    ax.plot(por_h.index, por_h[m], color=c, ls=ls, lw=lw, marker="o", ms=5, label=m)
ax.set_xlabel("Horizonte (meses)")
ax.set_ylabel("MAPE (%)")
ax.set_xticks(range(1, H + 1))
ax.set_title("Error según el horizonte de pronóstico")
ax.legend(ncol=3, loc="upper left")
guardar(fig, "C3_mape_por_horizonte")

# 6.4 Distribución del MAPE entre folds (robustez)
fig, ax = plt.subplots()
bp = ax.boxplot([mape_fold[m].values for m in orden_m], tick_labels=orden_m, patch_artist=True,
                medianprops=dict(color="k", linewidth=2))
for patch, m in zip(bp["boxes"], orden_m):
    patch.set_facecolor(FAMILIA[m][1])
    patch.set_alpha(.7)
plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_ylabel("MAPE por fold (%)")
ax.set_title("Estabilidad del desempeño entre orígenes de validación")
guardar(fig, "C4_boxplot_folds")

# 6.5 Heatmap MAPE por fold x modelo
fig, ax = plt.subplots()
M = mape_fold[orden_m].T
im = ax.imshow(M.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=min(10, np.nanmax(M.values)))
ax.set_xticks(range(M.shape[1]), [f"{o:%Y-%m}" for o in
                                  [ly.index[origenes[k] - 1] for k in M.columns]], rotation=45)
ax.set_yticks(range(len(M)), M.index)
ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M.values[i, j]:.1f}", ha="center", va="center", fontsize=10)
fig.colorbar(im, ax=ax, label="MAPE (%)")
ax.set_xlabel("Fin del entrenamiento (origen)")
ax.set_title("MAPE por modelo y origen de validación")
guardar(fig, "C5_heatmap_folds")

# 6.6 Pronósticos del último fold superpuestos (estándar de presentación)
ult = R[R.fold == R.fold.max()]
fig, ax = plt.subplots()
hist = np.exp(ly.iloc[-60:])
ax.plot(hist.index, hist, color="k", lw=2.5, label="Real")
for m in ["Naive", "ARIMAX", "SARIMAX", "SARIMA", "ETS", "Random Forest", "Naive estacional"]:
    s = ult[ult.modelo == m].set_index("fecha")["pred"]
    c, ls, lw = {**estilos, "Naive": ("#00A6A6", "-", 4)}.get(m, (FAMILIA[m][1], "--", 2))
    ax.plot(s.index, s, color=c, ls=ls, lw=lw, label=f"{m} (MAPE {met.loc[m, 'MAPE']:.1f}%)")
ax.axvline(ly.index[origenes[-1] - 1], color=GRIS, ls=":")
ax.yaxis.set_major_formatter(miles_mm)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title("Último fold: pronósticos de los últimos 12 meses")
ax.legend(loc="upper left")
guardar(fig, "C6_pronosticos_ultimo_fold")

# 6.7 Valor de los componentes: ganancia relativa por agregar exógenas y estacionalidad
comb = {"ARIMA → ARIMAX\n(+exógenas)": ("ARIMA", "ARIMAX"),
        "SARIMA → SARIMAX\n(+exógenas)": ("SARIMA", "SARIMAX"),
        "ARIMA → SARIMA\n(+estac. ARMA)": ("ARIMA", "SARIMA"),
        "ARIMAX → SARIMAX\n(+estac. ARMA)": ("ARIMAX", "SARIMAX"),
        "Naive → ARIMAX": ("Naive", "ARIMAX")}
ganancia = {k: (met.loc[a, "MAPE"] - met.loc[b, "MAPE"]) / met.loc[a, "MAPE"] * 100
            for k, (a, b) in comb.items()}
fig, ax = plt.subplots()
ax.bar(ganancia.keys(), ganancia.values(), color=[VERDE if v > 0 else ROJO for v in ganancia.values()])
for i, v in enumerate(ganancia.values()):
    ax.text(i, v + (1 if v >= 0 else -4), f"{v:+.0f}%", ha="center", fontsize=14, fontweight="bold")
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("Reducción del MAPE (%)")
ax.set_title("Qué aporta cada componente: exógenas y estacionalidad")
guardar(fig, "C7_aporte_componentes")

# 6.8 Diciembre y enero: error por mes de destino (¿quién captura el pico?)
R["mes"] = R["fecha"].dt.month
sel = R[R["modelo"].isin(["ARIMAX", "SARIMAX", "ARIMA", "ETS", "Ridge", "Random Forest", "Naive"])]
tabla_mes = sel.groupby(["modelo", "mes"])["ape"].mean().unstack(1)
fig, ax = plt.subplots()
w = .8 / len(tabla_mes)
for i, (m, fila) in enumerate(tabla_mes.iterrows()):
    ax.bar(np.arange(1, 13) + i * w - .4 + w / 2, fila.values, w, color=FAMILIA[m][1],
           alpha=.5 + .5 * (m in ("ARIMAX", "SARIMAX")), label=m,
           edgecolor="k" if m in ("ARIMAX", "SARIMAX") else None)
ax.set_xticks(range(1, 13), ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep",
                             "Oct", "Nov", "Dic"])
ax.set_ylabel("MAPE (%)")
ax.set_title("Error por mes objetivo: ¿quién captura diciembre/enero?")
ax.legend(ncol=4, loc="upper right")
guardar(fig, "C8_error_por_mes")

print(f"\nListo. Gráficas en {DIR_FIG} | Resultados en {DIR_RES}")
