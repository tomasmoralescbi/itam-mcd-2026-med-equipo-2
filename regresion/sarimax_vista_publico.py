"""
Modelo SARIMAX para pronosticar los depósitos a la vista del público (vista_publico)
Banco Santander México (CNBV) – serie mensual 1998-01 a 2026-06.

Flujo del script
    1. Carga y preparación de datos
    2. EDA (gráficas 16:9 para presentación)
    3. Pruebas de estacionariedad (ADF / KPSS) y selección de diferenciaciones
    4. Selección de variables exógenas y de hiperparámetros (búsqueda por AIC)
    5. Validación out-of-sample (últimos 12 meses) vs. benchmarks
    6. Diagnóstico de residuales
    7. Pronóstico final a 12 meses con intervalos de confianza

Uso:  python sarimax_vista_publico.py
Salidas: carpeta ./graficas (PNG 16:9) y ./resultados (CSV con métricas y pronóstico)
"""
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin GUI: evita errores de Tk al guardar PNG
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuración general
# --------------------------------------------------------------------------- #
BASE = Path(__file__).parent
ARCHIVO = BASE / "datos_limpios_promedio.xlsx"
# Uso: python sarimax_vista_publico.py [AAAA]  (año de inicio del modelado; por defecto 2015)
ANIO = sys.argv[1] if len(sys.argv) > 1 else "2015"
SUF = "" if ANIO == "2015" else f"_{ANIO}"  # sufijo para no pisar corridas previas
DIR_FIG = BASE / f"graficas{SUF}"
DIR_RES = BASE / f"resultados{SUF}"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)

HORIZONTE = 12      # meses a pronosticar (y tamaño del conjunto de prueba)
LAG_EXOG = HORIZONTE  # rezago de las exógenas macro (ver sección 4)
S = 12              # estacionalidad mensual
INICIO_MODELO = f"{ANIO}-01-01"  # inicio de la muestra de modelado (ver sección 4)

# Estilo para diapositivas 16:9: 13.33 x 7.5 pulgadas, fuentes grandes
FIGSIZE = (13.33, 7.5)
AZUL, NARANJA, GRIS, ROJO, VERDE = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57"
plt.rcParams.update({
    "figure.figsize": FIGSIZE, "figure.dpi": 100, "savefig.dpi": 150,
    "font.size": 14, "axes.titlesize": 22, "axes.titleweight": "bold",
    "axes.labelsize": 15, "legend.fontsize": 13, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2.2,
})
# La serie está en millones de pesos; el eje se muestra en miles de millones (mmdp)
millones = mtick.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}")


def guardar(fig, nombre):
    """Guarda la figura en PNG con layout ajustado (mantiene 16:9)."""
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Carga y preparación
# --------------------------------------------------------------------------- #
df = pd.read_excel(ARCHIVO, sheet_name="panel_mensual", parse_dates=["fecha"])
df = df.set_index("fecha").sort_index()
# Todas las fechas son fin de mes: se convierte a índice mensual (MS no, 'M' = month-end)
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp("M")
df.index.freq = "ME"

y = df["vista_publico"].astype(float)
print(f"Observaciones: {len(y)}  |  {y.index.min():%Y-%m} a {y.index.max():%Y-%m}")
print(f"Faltantes en y: {y.isna().sum()}")

# Se modela el logaritmo: estabiliza la varianza (la serie crece de forma
# exponencial) y los coeficientes se leen como variaciones porcentuales.
ly = np.log(y)

# --------------------------------------------------------------------------- #
# 2. EDA
# --------------------------------------------------------------------------- #
# 2.1 Serie original con rolling mean
fig, ax = plt.subplots()
ax.plot(y.index, y, color=AZUL, label="Vista público")
ax.plot(y.rolling(12).mean(), color=NARANJA, label="Media móvil 12 meses")
ax.yaxis.set_major_formatter(millones)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title("Depósitos a la vista del público: tendencia creciente")
ax.legend(loc="upper left")
guardar(fig, "01_serie_original")

# 2.2 Escala original vs. logarítmica (justificación de la transformación)
fig, axs = plt.subplots(1, 2)
axs[0].plot(y, color=AZUL)
axs[0].yaxis.set_major_formatter(millones)
axs[0].set_title("Escala original")
axs[1].plot(ly, color=VERDE)
axs[1].set_title("Escala logarítmica")
fig.suptitle("La transformación log estabiliza la varianza", fontsize=22, fontweight="bold")
guardar(fig, "02_original_vs_log")

# 2.3 Descomposición STL (tendencia / estacionalidad / residuo)
stl = STL(ly, period=S, robust=True).fit()
fig, axs = plt.subplots(4, 1, sharex=True)
for a, (serie, nom, col) in zip(axs, [(ly, "Observada (log)", AZUL), (stl.trend, "Tendencia", NARANJA),
                                      (stl.seasonal, "Estacionalidad", VERDE), (stl.resid, "Residuo", GRIS)]):
    a.plot(serie, color=col)
    a.set_ylabel(nom, fontsize=12)
fig.suptitle("Descomposición STL", fontsize=22, fontweight="bold")
guardar(fig, "03_descomposicion_stl")
fuerza_est = max(0, 1 - stl.resid.var() / (stl.resid + stl.seasonal).var())
print(f"Fuerza de la estacionalidad (0-1): {fuerza_est:.2f}")

# 2.4 Patrón estacional por mes (boxplot sobre la serie sin tendencia)
tmp = pd.DataFrame({"mes": ly.index.month, "desv": (ly - stl.trend).values})
fig, ax = plt.subplots()
tmp.boxplot(column="desv", by="mes", ax=ax, grid=False,
            boxprops=dict(color=AZUL), medianprops=dict(color=ROJO, linewidth=2))
ax.axhline(0, color=GRIS, ls="--")
ax.set_title("Estacionalidad mensual (desviación vs. tendencia, log)")
fig.suptitle("")
ax.set_xlabel("Mes")
ax.set_ylabel("Desviación log")
guardar(fig, "04_estacionalidad_mensual")

# 2.5 Crecimiento anual (%) – muestra los cambios de régimen (crisis, pandemia, tasas)
crec_anual = y.pct_change(12) * 100
fig, ax = plt.subplots()
ax.fill_between(crec_anual.index, crec_anual, 0, where=crec_anual >= 0, color=AZUL, alpha=.7)
ax.fill_between(crec_anual.index, crec_anual, 0, where=crec_anual < 0, color=ROJO, alpha=.7)
ax.set_ylabel("Variación anual (%)")
ax.set_title("Crecimiento anual de los depósitos a la vista")
guardar(fig, "05_crecimiento_anual")

# 2.5b Cambio de régimen: variación mensual del log, con el quiebre de 2005
dly = ly.diff()
fig, ax = plt.subplots()
ax.plot(dly.index, dly * 100, color=AZUL)
ax.axvline(pd.Timestamp(INICIO_MODELO), color=VERDE, ls="--", label="Inicio de muestra de modelado")
ax.annotate("Ene-2005: +94%\n(integración Serfin)", xy=(pd.Timestamp("2005-01-31"), 60),
            xytext=(pd.Timestamp("2008-06-30"), 62), fontsize=14, color=ROJO,
            arrowprops=dict(arrowstyle="->", color=ROJO))
ax.set_ylim(-20, 100)
ax.set_ylabel("Δ log mensual (%)")
ax.set_title("Quiebre estructural: la serie cambia de régimen")
ax.legend(loc="upper right")
guardar(fig, "05b_quiebre_estructural")

# 2.6 Mapa de calor año x mes del crecimiento mensual
cm = (y.pct_change() * 100).to_frame("c")
cm["anio"], cm["mes"] = cm.index.year, cm.index.month
piv = cm.pivot(index="anio", columns="mes", values="c")
fig, ax = plt.subplots()
im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn", vmin=-10, vmax=10)
ax.set_xticks(range(12), range(1, 13))
ax.set_yticks(range(0, len(piv), 2), piv.index[::2])
ax.grid(False)
ax.set_title("Crecimiento mensual (%) por año y mes")
fig.colorbar(im, ax=ax, label="%")
guardar(fig, "06_heatmap_crecimiento_mensual")

# 2.7 Variables exógenas candidatas: correlación con el crecimiento de la serie
#     Todo se calcula sobre variaciones (series diferenciadas) para evitar
#     correlaciones espurias entre series con tendencia.
CANDIDATAS = ["tiie28", "cetes28", "tc_fix", "inpc_var_anual", "igae", "ipc_bmv",
              "act_industrial", "act_terciarias", "importaciones", "exportaciones",
              "precio_petroleo", "reservas_internacionales", "asegurados_imss",
              "dias_habiles"]
CANDIDATAS = [c for c in CANDIDATAS if c in df.columns]
dy = ly.diff()
X_diff = pd.DataFrame({c: (df[c].diff() if c in ("tiie28", "cetes28", "inpc_var_anual", "dias_habiles")
                           else np.log(df[c].where(df[c] > 0)).diff()) for c in CANDIDATAS})
corr = pd.DataFrame({
    "lag 0": X_diff.corrwith(dy),
    f"lag {LAG_EXOG}": X_diff.shift(LAG_EXOG).corrwith(dy),
}).sort_values("lag 0")
fig, ax = plt.subplots()
corr.plot.barh(ax=ax, color=[AZUL, NARANJA], width=.75)
ax.axvline(0, color="k", lw=.8)
ax.set_title("Correlación de variaciones: exógenas vs. vista público")
ax.set_xlabel("Correlación de Pearson (series diferenciadas)")
guardar(fig, "07_correlacion_exogenas")

# --------------------------------------------------------------------------- #
# 3. Estacionariedad
# --------------------------------------------------------------------------- #
def pruebas(serie, nombre):
    """ADF (H0: raíz unitaria) y KPSS (H0: estacionaria)."""
    s = serie.dropna()
    p_adf = adfuller(s, autolag="AIC")[1]
    p_kpss = kpss(s, regression="c", nlags="auto")[1]
    return {"serie": nombre, "ADF p-valor": p_adf, "KPSS p-valor": p_kpss,
            "conclusión": "estacionaria" if (p_adf < .05 and p_kpss > .05) else "no estacionaria"}


tabla_est = pd.DataFrame([
    pruebas(ly, "log(y)"),
    pruebas(ly.diff(), "Δ log(y)"),
    pruebas(ly.diff(S), "Δ12 log(y)"),
    pruebas(ly.diff().diff(S), "Δ Δ12 log(y)"),
])
print("\nPruebas de estacionariedad:\n", tabla_est.round(4).to_string(index=False))
tabla_est.to_csv(DIR_RES / "pruebas_estacionariedad.csv", index=False)

# 3.1 ACF/PACF antes y después de diferenciar
fig, axs = plt.subplots(2, 2)
d_serie = ly.diff().dropna()
plot_acf(ly, lags=36, ax=axs[0, 0], color=AZUL, title="ACF  log(y)")
plot_pacf(ly, lags=36, ax=axs[0, 1], color=AZUL, title="PACF  log(y)", method="ywm")
plot_acf(d_serie, lags=36, ax=axs[1, 0], color=NARANJA, title="ACF  Δ log(y)")
plot_pacf(d_serie, lags=36, ax=axs[1, 1], color=NARANJA, title="PACF  Δ log(y)", method="ywm")
for a in axs.ravel():
    a.title.set_fontsize(16)
guardar(fig, "08_acf_pacf")

# La serie requiere d=1 (tendencia). Se prueba D=0 y D=1 en la búsqueda del modelo.

# --------------------------------------------------------------------------- #
# 4. Variables exógenas
# --------------------------------------------------------------------------- #
# Para pronosticar a 12 meses, SARIMAX necesita los valores FUTUROS de las
# exógenas. Se usan dos tipos:
#   a) Calendario (conocido con certeza): días laborales (lunes-viernes) del mes
#      y número de fines de semana; se calculan para cualquier fecha futura.
#   b) Macro/financieras REZAGADAS 12 meses (tasas TIIE28 y variación anual del
#      INPC): el valor de t-12 ya es conocido al pronosticar hasta t+12, sin
#      necesidad de pronosticarlas (evita propagar error).
def dias_laborales(idx):
    """Número de días lunes-viernes de cada mes (proxy de días hábiles)."""
    return pd.Series([np.busday_count(f.to_period("M").start_time.date(),
                                      (f.to_period("M") + 1).start_time.date()) for f in idx],
                     index=idx, dtype=float)


def construir_exog(idx, fuente):
    """Arma la matriz de exógenas para las fechas `idx`."""
    X = pd.DataFrame(index=idx)
    X["dias_laborales"] = dias_laborales(idx)
    # Diciembre concentra aguinaldos/primas: pico sistemático seguido de caída en enero
    X["diciembre"] = (idx.month == 12).astype(float)
    X["tiie28_lag"] = fuente["tiie28"].shift(LAG_EXOG).reindex(idx)
    X["inflacion_lag"] = fuente["inpc_var_anual"].shift(LAG_EXOG).reindex(idx)
    return X


# Se extiende el índice 12 meses al futuro; el shift de 12 hace que las
# exógenas macro futuras provengan de datos observados.
idx_fut = pd.date_range(y.index[-1] + pd.offsets.MonthEnd(1), periods=HORIZONTE, freq="ME")
idx_all = y.index.append(idx_fut)
fuente = df[["tiie28", "inpc_var_anual"]].reindex(idx_all)
X_all = construir_exog(idx_all, fuente)
# Estandarizar para estabilidad numérica de la optimización
mu, sd = X_all.loc[y.index].mean(), X_all.loc[y.index].std()
X_all = (X_all - mu) / sd
valid = X_all.loc[y.index].dropna().index  # las primeras 12 obs. quedan sin rezago
# Cambio de régimen: en ene-2005 la serie salta +94% (integración de Serfin/
# Santander; ver gráfica 05b) y hasta ~2009 hay crecimiento atípico por
# adquisiciones. Un SARIMAX sobre toda la muestra sobreestima la deriva (en
# una prueba preliminar perdía contra un naive) y los residuales tenían
# curtosis ~117. Se modela la etapa estable desde INICIO_MODELO (2015; antes de eso el
# crecimiento fue 15-20% anual y la deriva estimada sesgaba el pronóstico).
valid = valid[valid >= INICIO_MODELO]
print(f"\nExógenas: {list(X_all.columns)} | obs. utilizables: {len(valid)}")

ly_m, X_m = ly.loc[valid], X_all.loc[valid]
X_fut = X_all.loc[idx_fut]
assert not X_fut.isna().any().any(), "Faltan exógenas futuras"

# --------------------------------------------------------------------------- #
# 5. Selección del modelo y validación out-of-sample
# --------------------------------------------------------------------------- #
train_y, test_y = ly_m.iloc[:-HORIZONTE], ly_m.iloc[-HORIZONTE:]
train_X, test_X = X_m.iloc[:-HORIZONTE], X_m.iloc[-HORIZONTE:]


def ajustar(endog, exog, orden, estac, trend="n"):
    return SARIMAX(endog, exog=exog, order=orden, seasonal_order=estac, trend=trend,
                   enforce_stationarity=True, enforce_invertibility=True
                   ).fit(disp=False, maxiter=300)


# Búsqueda en rejilla (por AIC en entrenamiento). d=1 fijo por las pruebas ADF/KPSS.
resultados = []
for p, q, P, Q, D in itertools.product(range(3), range(3), range(2), range(2), (0, 1)):
    try:
        m = ajustar(train_y, train_X, (p, 1, q), (P, D, Q, S), trend="c" if D == 0 else "n")
        resultados.append({"orden": (p, 1, q), "estacional": (P, D, Q, S),
                           "AIC": m.aic, "BIC": m.bic})
    except Exception:
        continue
grid = pd.DataFrame(resultados).sort_values("AIC").reset_index(drop=True)
print("\nTop 5 modelos por AIC:\n", grid.head(5).to_string())
grid.to_csv(DIR_RES / "busqueda_hiperparametros.csv", index=False)

mejor = grid.iloc[0]
orden, estac = mejor["orden"], mejor["estacional"]
trend = "c" if estac[1] == 0 else "n"
print(f"\nModelo elegido: SARIMAX{orden}x{estac}  trend={trend}")

# 5.1 Ajuste en entrenamiento y pronóstico sobre el conjunto de prueba
m_train = ajustar(train_y, train_X, orden, estac, trend)
fc = m_train.get_forecast(steps=HORIZONTE, exog=test_X)
pred = np.exp(fc.predicted_mean)
ic = np.exp(fc.conf_int(alpha=0.05))
real = np.exp(test_y)

# Benchmarks: naive estacional (valor de hace 12 meses) y naive con deriva
naive_est = np.exp(train_y.iloc[-S:]).values * np.exp(
    (train_y.iloc[-1] - train_y.iloc[-1 - S]))  # mismo patrón del año previo escalado por crecimiento anual
benchmarks = {"SARIMAX": pred.values, "Naive estacional ajustado": naive_est}


def metricas(real, est):
    e = real.values - est
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE %": np.mean(np.abs(e / real.values)) * 100}


tabla_met = pd.DataFrame({k: metricas(real, v) for k, v in benchmarks.items()}).T
print("\nMétricas en prueba (últimos 12 meses):\n", tabla_met.round(2).to_string())
tabla_met.to_csv(DIR_RES / "metricas_validacion.csv")

fig, ax = plt.subplots()
hist = np.exp(train_y.iloc[-60:])
ax.plot(hist.index, hist, color=AZUL, label="Histórico (entrenamiento)")
ax.plot(real.index, real, color="k", marker="o", label="Real (prueba)")
ax.plot(pred.index, pred, color=NARANJA, marker="s", label=f"SARIMAX (MAPE {tabla_met.loc['SARIMAX', 'MAPE %']:.1f}%)")
ax.plot(real.index, naive_est, color=GRIS, ls="--", label="Naive estacional ajustado")
ax.fill_between(pred.index, ic.iloc[:, 0], ic.iloc[:, 1], color=NARANJA, alpha=.2, label="IC 95%")
ax.yaxis.set_major_formatter(millones)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title("Validación: pronóstico vs. real (últimos 12 meses)")
ax.legend(loc="upper left")
guardar(fig, "09_validacion_out_of_sample")

# --------------------------------------------------------------------------- #
# 6. Reajuste con toda la muestra y diagnóstico de residuales
# --------------------------------------------------------------------------- #
modelo = ajustar(ly_m, X_m, orden, estac, trend)
print("\n", modelo.summary())
(DIR_RES / "resumen_modelo.txt").write_text(str(modelo.summary()), encoding="utf-8")

res = modelo.resid.iloc[S + 1:]  # se descartan los residuos iniciales (difuso)
lb = acorr_ljungbox(res, lags=[12, 24], return_df=True)
jb_p = stats.jarque_bera(res)[1]
print(f"\nLjung-Box p-valores (lag 12, 24): {lb['lb_pvalue'].round(3).tolist()} | Jarque-Bera p: {jb_p:.4f}")

fig, axs = plt.subplots(2, 2)
axs[0, 0].plot(res, color=AZUL)
axs[0, 0].axhline(0, color=ROJO, ls="--")
axs[0, 0].set_title("Residuales en el tiempo", fontsize=16)
axs[0, 1].hist(res, bins=30, density=True, color=AZUL, alpha=.8)
xs = np.linspace(res.min(), res.max(), 200)
axs[0, 1].plot(xs, stats.norm.pdf(xs, res.mean(), res.std()), color=NARANJA)
axs[0, 1].set_title("Distribución de residuales", fontsize=16)
plot_acf(res, lags=36, ax=axs[1, 0], color=AZUL, title="ACF residuales")
axs[1, 0].title.set_fontsize(16)
stats.probplot(res, dist="norm", plot=axs[1, 1])
axs[1, 1].set_title("Q-Q plot", fontsize=16)
fig.suptitle(f"Diagnóstico del modelo (Ljung-Box p@12 = {lb['lb_pvalue'].iloc[0]:.2f})",
             fontsize=22, fontweight="bold")
guardar(fig, "10_diagnostico_residuales")

# Coeficientes de las exógenas (en unidades de desviación estándar)
coef = modelo.params[X_m.columns]
err = modelo.bse[X_m.columns] * 1.96
fig, ax = plt.subplots()
ax.barh(coef.index, coef.values, xerr=err.values, color=AZUL, capsize=6)
ax.axvline(0, color="k", lw=.8)
ax.set_title("Efecto de las variables exógenas (coef. e IC 95%)")
ax.set_xlabel("Cambio en Δ log(y) por +1 desv. est. de la exógena")
guardar(fig, "11_coeficientes_exogenas")

# --------------------------------------------------------------------------- #
# 7. Pronóstico final a 12 meses
# --------------------------------------------------------------------------- #
fc_f = modelo.get_forecast(steps=HORIZONTE, exog=X_fut)
pron = np.exp(fc_f.predicted_mean)
ic_f = np.exp(fc_f.conf_int(alpha=0.05))
ic80 = np.exp(fc_f.conf_int(alpha=0.20))
salida = pd.DataFrame({"pronostico": pron, "ic95_inf": ic_f.iloc[:, 0], "ic95_sup": ic_f.iloc[:, 1],
                       "ic80_inf": ic80.iloc[:, 0], "ic80_sup": ic80.iloc[:, 1]})
salida.index.name = "fecha"
salida.round(0).to_csv(DIR_RES / "pronostico_12m.csv")
print("\nPronóstico 12 meses:\n", salida.round(0).to_string())

fig, ax = plt.subplots()
h = y.iloc[-84:]
ax.plot(h.index, h, color=AZUL, label="Histórico")
ax.plot(pron.index, pron, color=NARANJA, marker="o", label="Pronóstico SARIMAX")
ax.fill_between(pron.index, ic_f.iloc[:, 0], ic_f.iloc[:, 1], color=NARANJA, alpha=.15, label="IC 95%")
ax.fill_between(pron.index, ic80.iloc[:, 0], ic80.iloc[:, 1], color=NARANJA, alpha=.30, label="IC 80%")
ax.axvline(y.index[-1], color=GRIS, ls=":")
ax.yaxis.set_major_formatter(millones)
ax.set_ylabel("Miles de millones de pesos")
var12 = (pron.iloc[-1] / y.iloc[-1] - 1) * 100
ax.set_title(f"Pronóstico a 12 meses: {var12:+.1f}% vs. último dato")
ax.legend(loc="upper left")
guardar(fig, "12_pronostico_12m")

# Vista completa de la serie con el pronóstico
fig, ax = plt.subplots()
ax.plot(y, color=AZUL, label="Histórico 1998-2026")
ax.plot(pron, color=NARANJA, lw=3, label="Pronóstico")
ax.fill_between(pron.index, ic_f.iloc[:, 0], ic_f.iloc[:, 1], color=NARANJA, alpha=.3)
ax.yaxis.set_major_formatter(millones)
ax.set_ylabel("Miles de millones de pesos")
ax.set_title("Serie completa y pronóstico")
ax.legend(loc="upper left")
guardar(fig, "13_serie_completa_pronostico")

print(f"\nListo. Gráficas en {DIR_FIG}  |  Resultados en {DIR_RES}")





