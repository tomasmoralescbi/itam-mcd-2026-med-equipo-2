# -*- coding: utf-8 -*-
"""
EDA de series de tiempo · Depósitos a la vista del público (MN) · Santander (040014)
Versión para Spyder del notebook: cada "# %%" es una celda (Ctrl+Enter ejecuta la celda,
Shift+Enter ejecuta y avanza, F5 corre todo). Las gráficas salen en el panel "Plots" y las
tablas en la consola; los DataFrames también se pueden abrir en el "Variable Explorer".

Antes de correr: ajusta RUTA_XLSX en la primera celda de código.
Requisitos: pip install pandas numpy scipy matplotlib statsmodels ruptures openpyxl python-dateutil
"""

# # EDA de series de tiempo · Depósitos a la vista del público (MN) · Santander
#
# Análisis exploratorio que sigue la estructura de la presentación Time Series – Data Mining (ITAM), con énfasis en
# la lámina 13 (EDA steps) y la lámina 14 (EDA particularities).
#
# Alcance
# - Una sola variable: Importe | Del Público | Vista de la clave (040014) SANTANDER (sin cheques, cuenta corriente ni otros rubros).
# - Solo el archivo proporcionado (portafolio CNBV, Banca Múltiple, captación MN); sin datos externos.
# - Saldos a fin de mes en millones de pesos (mdp), nominales.
# - Las celdas "Lectura" interpretan los resultados del archivo con corte a julio de 2026; si se actualiza el
#   archivo, el código se vuelve a correr igual pero esas lecturas hay que revisarlas.
#
# | Lámina | Tema | Sección |
# | 3–5 | Definición, formato y terminología | 1 |
# | 13 · paso 1 | Número de variables | 2 |
# | 12 + 13 · paso 3 | Fechas y tipos de variable | 3 |
# | 13 · paso 2 | Estadísticos básicos | 4 |
# | 13 · paso 4 | Agregar información faltante (calendario) | 5 |
# | 13 · paso 5 | Valores faltantes (interpolación) | 6 |
# | 13 · paso 6 | Recorte de atípicos (clipping) | 7 |
# | 14 · 1 + 15, 18, 19 | Tendencia, estacionariedad, estacionalidad y descomposición | 8 |
# | 14 · 2 + 16, 17 | Autocorrelaciones (ACF/PACF) | 9 |
# | 14 · 3 + 10 | Correlaciones cruzadas y gráficas de dispersión | 10 |
# | 14 · 4 + 10 | *Group by* y distribuciones | 11 |
# | 14 · 5 + 21 | Promedios móviles y agregación | 12 |
# | 14 · 6 | Submuestreo, sobremuestreo y sincronización | 13 |
# | 11 | Train / validation / test temporal | 14 |
# | 8, 29 | Formato supervisado (ventanas de rezagos) | 15 |
# | 21–28 | Resumen e implicaciones para modelos | 16 |

# %% 0 · Configuración e importaciones
import os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from scipy import stats
from dateutil.easter import easter
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews, acf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning




from statsmodels.tsa.seasonal import DecomposeResult

import ruptures as rpt          # pip install ruptures

warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*small bias.*")

# >>> Cambia esta ruta a donde tengas el archivo. Si el Excel está en la misma carpeta que este script,
#     basta con el nombre (Spyder corre el script desde su carpeta) <<<
RUTA_XLSX = Path("01. CaptacionMC_esp_BM_MN_N_2026-09-08 SANTANDER.xlsx")
INSTITUCION = "(040014) SANTANDER"
COLUMNA = "Importe | Del Público | Vista"
INICIO_PERIMETRO = "2005-02"     # primer mes con perímetro constante (ver sección 7)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 120)

PAL = dict(s1="#2a78d6", s2="#eb6834", s3="#1baf7a", s4="#eda100",
           ink="#0b0b0b", ink2="#52514e", muted="#8a8984", grid="#e6e5e0", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"], "savefig.facecolor": PAL["surface"],
    "axes.edgecolor": PAL["grid"], "axes.labelcolor": PAL["ink2"], "xtick.color": PAL["ink2"],
    "ytick.color": PAL["ink2"], "text.color": PAL["ink"], "axes.grid": True, "grid.color": PAL["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "lines.linewidth": 1.6, "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 100,
})
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def eje_anios(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def vline(ax, fechas, etiquetas=None):
    for i, f in enumerate(fechas):
        ax.axvline(pd.Timestamp(f), color=PAL["ink2"], lw=0.8, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        if etiquetas:
            ax.text(pd.Timestamp(f), 0.98, f" {etiquetas[i]}", transform=ax.get_xaxis_transform(),
                    fontsize=7.5, color=PAL["ink2"], va="top")


def mostrar(obj):
    """Imprime tablas completas en la consola de Spyder (equivale a display() del notebook)."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        print(obj.to_string(), "\n")
    else:
        print(obj, "\n")

# %% 1 · Definición, formato y terminología (láminas 3–5)
# ## 1 · Definición, formato y terminología (láminas 3–5)
#
# El archivo del portafolio CNBV es un "cubo" (lámina 4): varias variables (importes y costos por rubro),
# varias instituciones y una dimensión de tiempo. El encabezado viene en 5 niveles y hay que aplanarlo
# antes de usarlo. Con la terminología de la lámina 5:
#
# - Variable: columna (aquí, el saldo de Vista del público).
# - Muestra / time-step: fila indexada por t (un fin de mes).
# - Serie de tiempo: la unidad que analizamos; aquí es univariada.

raw = pd.read_excel(RUTA_XLSX, header=None)
filas_hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Fecha")]
h0, h1 = filas_hdr.min(), filas_hdr.max()
print(f"Archivo crudo: {raw.shape[0]} filas × {raw.shape[1]} columnas")
print(f"Encabezado en filas {h0}–{h1} ({h1 - h0 + 1} niveles); datos desde la fila {h1 + 1}")

# Aplanar el encabezado multinivel: une los niveles no vacíos y sin repetir
hdr = raw.iloc[h0:h1 + 1].fillna("").astype(str)
nombres = []
for j in range(raw.shape[1]):
    partes = []
    for p in hdr.iloc[:, j].str.strip():
        if p and p not in partes:
            partes.append(p)
    nombres.append(" | ".join(partes))
datos = raw.iloc[h1 + 1:].copy()
datos.columns = nombres
datos = datos[datos["Fecha"].notna()]
mostrar(datos.iloc[:4, :6])

# %% 2 · Lámina 13, paso 1 — Número de variables
# ## 2 · Lámina 13, paso 1 — Número de variables
#
# ¿La serie es multivariada? El archivo trae 60 variables, pero el alcance del MIED es una sola:
# el saldo de depósitos a la vista del público. Además hay dos claves de institución; la 040105 solo tiene
# datos en los primeros meses de 1998 y se descarta.

variables = [c for c in nombres if c not in ("Fecha", "Institución")]
n_importe = sum("Importe" in c for c in variables)
n_costo = sum("Costo" in c for c in variables)
print(f"Variables en el archivo: {len(variables)} ({n_importe} de importe, {n_costo} de costo de captación)")

por_inst = datos.groupby("Institución").agg(registros=("Fecha", "count"), desde=("Fecha", "first"),
                                            hasta=("Fecha", "last"))
por_inst["con_vista_>0"] = datos.groupby("Institución")[COLUMNA].apply(lambda s: int((pd.to_numeric(s) > 0).sum()))
mostrar(por_inst)

serie_cruda = datos.loc[datos["Institución"] == INSTITUCION, ["Fecha", COLUMNA]].rename(columns={COLUMNA: "vista"})
print(f"Serie de trabajo: 1 variable × {len(serie_cruda)} muestras → serie de tiempo UNIVARIADA")

# %% 3 · Láminas 12 y 13 (paso 3) — Fechas y tipos de variable
# ## 3 · Láminas 12 y 13 (paso 3) — Fechas y tipos de variable
#
# Las fechas vienen como texto dd/mm/aaaa y el importe como objeto. Se convierten a datetime y numérico,
# y la fecha pasa a ser el índice del DataFrame (lámina 12) con frecuencia mensual de fin de mes (ME).

print("Tipos como vienen:")
print(serie_cruda.dtypes.to_string(), "| ejemplo de fecha:", repr(serie_cruda["Fecha"].iloc[0]))

serie_cruda["fecha"] = pd.to_datetime(serie_cruda["Fecha"], format="%d/%m/%Y")
serie_cruda["vista"] = pd.to_numeric(serie_cruda["vista"], errors="coerce")
vista = serie_cruda.set_index("fecha")["vista"].sort_index().asfreq("ME")

print("\nTipos después de convertir: índice", vista.index.dtype, "| valores", vista.dtype)
print("¿Fechas únicas?", vista.index.is_unique, "| ¿todas son fin de mes?",
      bool((vista.index == vista.index + pd.offsets.MonthEnd(0)).all()))
mostrar(vista.head())

# %% 4 · Lámina 13, paso 2 — Estadísticos básicos
# ## 4 · Lámina 13, paso 2 — Estadísticos básicos
#
# En una serie con tendencia, los estadísticos del nivel (media, desviación) dependen del periodo y casi no
# informan nada: la "media" de 1998–2026 no es un valor típico de ningún año. Por eso se reportan también para el
# crecimiento (Δlog), que es mucho más estable. El resumen por año muestra la escala y la volatilidad en cada periodo.

y_obs = np.log(vista)
tabla = pd.DataFrame({
    "Saldo (mdp)": vista,
    "log saldo": y_obs,
    "cambio mensual (log=": y_obs.diff() * 100,
    "cambio anualk (log)": y_obs.diff(12) * 100,
}).describe().T
tabla["CV"] = tabla["std"] / tabla["mean"].abs()
mostrar(tabla.round(2))

fin_anio = vista.resample("YE").last()
anual = pd.DataFrame({
    "saldo_cierre_mmdp": fin_anio / 1e3,
    "crec_anual_%": np.log(fin_anio).diff() * 100,
    "min_mmdp": vista.resample("YE").min() / 1e3,
    "max_mmdp": vista.resample("YE").max() / 1e3,
    "desv_mm_%": (y_obs.diff() * 100).resample("YE").std(),
})
anual.index = anual.index.year
print("Resumen por año (2026 cierra en julio):")
mostrar(anual.round(1))

# %% 4 · Lámina 13, paso 2 — Estadísticos básicos (continuación)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(vista.index, vista / 1e3, color=PAL["s1"])
ax.set_yscale("log")
ax.yaxis.set_major_locator(mticker.FixedLocator([10, 20, 50, 100, 200, 500]))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_title("Vista del público, saldo a fin de mes (miles de millones de pesos, escala log)")
vline(ax, ["2005-01-31"], ["salto ene-2005"])
eje_anios(ax)
plt.show()

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Media del nivel: 217 mmdp con CV de 0.90; no representa ningún periodo, porque el saldo va de 8 a 628 mmdp.
# - Crecimiento mensual: mediana de +0.6% m/m, pero la desviación (6.6%) está inflada por enero 2005
#   (+94% en log, +156% en el mes), que es el salto de perímetro de la sección 7.
# - Por año: 2005 crece +118% por la fusión. Los únicos años negativos son 2022 (−1.4%) y 2026 a julio (−2.3%,
#   parcial: aún no llega diciembre).
# - Volatilidad: la desviación m/m baja de 3–8% en 1998–2013 a 1.5–2.6% en 2023–2026.

# %% 5 · Lámina 13, paso 4 — Agregar información faltante (calendario)
# ## 5 · Lámina 13, paso 4 — Agregar información faltante (calendario)
#
# La lámina sugiere derivar día de la semana, número de semana, etc. Con datos mensuales lo relevante es:
# mes, trimestre, días del mes, día de la semana en que cae el cierre (si el último día es sábado o domingo, el
# saldo refleja el viernes), días hábiles (lunes a viernes) y si Semana Santa cae en el mes (fiesta móvil
# entre marzo y abril, calculada con la fecha de Pascua; no requiere datos externos). En la sección 10 se prueba
# si estas variables explican algo del crecimiento.

cal = pd.DataFrame(index=vista.index)
cal["anio"] = cal.index.year
cal["mes"] = cal.index.month
cal["trimestre"] = cal.index.quarter
cal["dias_mes"] = cal.index.days_in_month
cal["dia_semana_cierre"] = cal.index.dayofweek                 # 0 = lunes … 6 = domingo
cal["cierre_en_fin_de_semana"] = (cal["dia_semana_cierre"] >= 5).astype(int)
cal["dias_habiles_lv"] = [np.busday_count(t.replace(day=1).date(), (t + pd.Timedelta(days=1)).date())
                          for t in cal.index]
cal["cierre_fds_mes_anterior"] = cal["cierre_en_fin_de_semana"].shift(1)
cal["semana_santa_en_mes"] = [int(easter(t.year).month == t.month) for t in cal.index]
cal["diciembre"] = (cal["mes"] == 12).astype(int)
mostrar(cal.tail(6))

# %% 6 · Lámina 13, paso 5 — Valores faltantes (interpolación)
# ## 6 · Lámina 13, paso 5 — Valores faltantes (interpolación)
#
# Primero se verifica la completitud contra un calendario mensual completo. La serie no tiene huecos, pero vale
# la pena dejar elegido el método por si aparecen en una actualización. Para elegirlo con evidencia se hace un
# experimento: se borran al azar 10% de los meses (200 repeticiones) y se compara qué tan bien los recupera cada método.
#
# - *Lineal (nivel)* y *lineal (log)*: unen los puntos vecinos.
# - *Spline cúbico (log)*: curva suave.
# - *Estacional (log)*: interpola la serie desestacionalizada (STL) y luego regresa la estacionalidad,
#   así respeta, por ejemplo, el pico de diciembre.

esperadas = pd.date_range(vista.index.min(), vista.index.max(), freq="ME")
print(f"Meses esperados: {len(esperadas)} | observados: {vista.notna().sum()} | faltantes: {vista.isna().sum()} "
      f"| ceros o negativos: {(vista <= 0).sum()}")


def imputar(serie, metodo):
    ls = np.log(serie)
    if metodo == "lineal (nivel)":
        return serie.interpolate("linear")
    if metodo == "lineal (log)":
        return np.exp(ls.interpolate("linear"))
    if metodo == "spline cúbico (log)":
        return np.exp(ls.interpolate("spline", order=3))
    if metodo == "estacional (log)":
        est = STL(ls.interpolate("linear"), period=12, seasonal=7, robust=True).fit().seasonal
        return np.exp((ls - est).interpolate("linear") + est)


metodos = ["lineal (nivel)", "lineal (log)", "spline cúbico (log)", "estacional (log)"]
rng = np.random.default_rng(42)
base = vista.loc[INICIO_PERIMETRO:]
errores = {m: [] for m in metodos}
for _ in range(200):
    pos = rng.choice(np.arange(2, len(base) - 2), size=int(0.10 * len(base)), replace=False)
    hueca = base.copy()
    hueca.iloc[pos] = np.nan
    for m in metodos:
        errores[m].append((imputar(hueca, m).iloc[pos] / base.iloc[pos] - 1).abs().mean() * 100)
res_imp = pd.DataFrame(errores).agg(["mean", "std"]).T
res_imp.columns = ["MAPE_%", "desv_MAPE_%"]
mostrar(res_imp.sort_values("MAPE_%").round(2))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Completitud: 343 meses esperados, 343 observados, sin ceros ni negativos.
# - Método recomendado si aparecen huecos: el *estacional (log)*, con error medio de 1.5% contra 2.0% del lineal.
# - A evitar: el spline cúbico es el peor (6.2%), porque oscila entre puntos.

# %% 7 · Lámina 13, paso 6 — Recorte de atípicos (clipping)
# ## 7 · Lámina 13, paso 6 — Recorte de atípicos (clipping)
#
# Recortar a un mínimo y un máximo es estándar en datos tabulares, pero en series de tiempo hay tres cuidados:
#
# 1. Se recorta el crecimiento (Δlog), no el nivel. El nivel tiene tendencia: recortarlo a su máximo cortaría
#    los meses más recientes.
# 2. Un atípico aditivo (AO) no es lo mismo que un cambio de nivel (LS). Un AO se revierte; un LS es permanente.
#    Recortar un LS deja el nivel posterior mal. Para clasificarlos: z robusto (mediana y MAD) sobre Δlog sin
#    efecto mes, y la reversión en los 3 meses siguientes.
# 3. Para un modelo de estabilidad de depósitos, las colas son la información. El recorte sirve para explorar o
#    para estimar la tendencia central, no para estimar caídas extremas. Y los umbrales se calculan solo con los datos
#    de entrenamiento (sección 14).

dy_obs = y_obs.diff()
dy_ds = dy_obs - dy_obs.groupby(dy_obs.index.month).transform("median")   # sin efecto mes-del-año


def z_robusto(x):
    med = x.median()
    return (x - med) / (1.4826 * (x - med).abs().median())


z = z_robusto(dy_ds)
filas = []
for t in z.index[z.abs() > 4]:
    i = dy_ds.index.get_loc(t)
    rev = -dy_ds.iloc[i + 1:i + 4].sum() / dy_ds.iloc[i]
    filas.append(dict(fecha=t.date(), var_mm_pct=np.expm1(dy_obs[t]) * 100, z_robusto=z[t], reversion_3m=rev,
                      tipo="AO (transitorio)" if rev >= 0.5 else "LS (cambio de nivel)"))
atipicos = pd.DataFrame(filas).set_index("fecha")
mostrar(atipicos.round(2))

# %% 7 · Lámina 13, paso 6 — Recorte de atípicos (clipping) (continuación)
# El caso de enero 2005 (+156% en un mes, z ≈ 38) es un cambio de nivel permanente: coincide con la fusión
# Santander Mexicano–Serfin, es decir, un cambio de perímetro, no de comportamiento. No se recorta: se ajusta el
# nivel previo para hacerlo comparable (y_adj). Además, a partir de feb-2005 se trabaja con el perímetro actual
# (INICIO_PERIMETRO).

TAU = pd.Timestamp("2005-01-31")
delta = dy_ds[TAU]
y_adj = y_obs.copy()
y_adj[y_adj.index < TAU] += delta
print(f"Ajuste por perímetro en {TAU:%Y-%m}: δ = {delta:.3f} en log (el nivel previo se multiplica por {np.exp(delta):.2f})")

# Demostración de recorte sobre el crecimiento sin efecto mes, perímetro actual
x = dy_ds.loc[INICIO_PERIMETRO:].dropna()
med, mad = x.median(), 1.4826 * (x - x.median()).abs().median()
q1, q3 = x.quantile([0.25, 0.75])
criterios = {"±4 MAD": (med - 4 * mad, med + 4 * mad),
             "p1 – p99": tuple(x.quantile([0.01, 0.99])),
             "IQR × 1.5": (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))}
filas = []
for k, (lo, hi) in criterios.items():
    xc = x.clip(lo, hi)
    fuera = x[(x < lo) | (x > hi)]
    filas.append({"criterio": k, "límite inf %": lo * 100, "límite sup %": hi * 100, "n recortados": len(fuera),
                  "meses": ", ".join(f"{d:%Y-%m}" for d in fuera.index),
                  "desv. original %": x.std() * 100, "desv. recortada %": xc.std() * 100,
                  "p1 original %": x.quantile(0.01) * 100, "p1 recortado %": xc.quantile(0.01) * 100})
mostrar(pd.DataFrame(filas).set_index("criterio").round(2))

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(x.index, x * 100, width=25, color=PAL["s1"], alpha=0.6, label="Δ% m/m sin efecto mes")
for (k, (lo, hi)), col in zip(list(criterios.items())[:2], [PAL["s2"], PAL["s3"]]):
    ax.axhline(hi * 100, color=col, lw=1.2, ls=(0, (4, 2)), label=k)
    ax.axhline(lo * 100, color=col, lw=1.2, ls=(0, (4, 2)))
ax.set_ylabel("%")
ax.set_title("Crecimiento mensual sin efecto mes y límites de recorte (perímetro actual)")
ax.legend(loc="upper left", ncol=3)
eje_anios(ax)
plt.show()

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Atípicos detectados: 7 meses superan |z| > 4. Cinco son de 1998–2001; los otros dos son enero 2005 y abril 2020.
#   Solo enero 2000 se revierte (AO); los demás son cambios de nivel.
# - ±4 MAD solo recorta abril 2020 (+11.6%). Es el criterio menos invasivo.
# - p1–p99 recorta 6 meses. Tres son salidas reales (abr-2008 −6.0%, oct-2012 −5.4%, jul-2022 −6.3%), justo
#   la información que necesita un modelo de estabilidad de depósitos.
# - IQR × 1.5 recorta sobre todo diciembres de 2005–2010. No son errores: el efecto diciembre era mucho
#   mayor entonces (sección 8.3). Como se resta una sola mediana por mes para todo el periodo, esos diciembres
#   parecen atípicos. Recortarlos borraría estacionalidad real.
# - Conclusión: para explorar, usar ±4 MAD sobre el crecimiento sin efecto mes. Los cambios de nivel (2005, 2020)
#   se tratan como intervención, no con recorte. Las colas no se recortan para medir caídas.

# %% 8 · Lámina 14, particularidad 1 — Tendencia, estacionariedad y estacionalidad
# ## 8 · Lámina 14, particularidad 1 — Tendencia, estacionariedad y estacionalidad
#
# ### 8.1 Tendencia y cambios de tendencia locales
#
# Se estima la tendencia de tres formas complementarias:
# - Promedio móvil centrado 2×12 (lámina 21): elimina la estacionalidad mensual sin desfasar la serie.
# - Pendiente móvil de 24 meses sobre la serie desestacionalizada (STL), con banda de ±2 errores estándar (HAC):
#   muestra el crecimiento local.
# - Tendencia lineal por tramos (Bai–Perron por programación dinámica, tramo mínimo de 24 meses, número de
#   quiebres por criterio LWZ): ubica las fechas de cambio de pendiente.

stl_full = STL(y_adj, period=12, seasonal=7, robust=True).fit()
y_sa = y_adj - stl_full.seasonal                       # log saldo desestacionalizado (perímetro ajustado)
pesos = np.r_[0.5, np.ones(11), 0.5] / 12
ma_2x12 = y_adj.rolling(13, center=True).apply(lambda w: np.dot(w, pesos), raw=True)


def pendiente_movil(x, w=24):
    x = x.dropna()
    X = sm.add_constant(np.arange(w) / 12.0)
    out = []
    for i in range(len(x) - w + 1):
        r = sm.OLS(x.iloc[i:i + w].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        out.append((x.index[i + w // 2], r.params[1], r.bse[1]))
    return pd.DataFrame(out, columns=["fecha", "b", "ee"]).set_index("fecha")


def tramos(x, min_size=24, max_bkps=8):
    x = x.dropna()
    n = len(x)
    algo = rpt.Dynp(model="linear", min_size=min_size, jump=1).fit(
        np.column_stack([x.values, np.ones(n), np.arange(n) / 12.0]))
    crit, bks = [], {}
    for m in range(max_bkps + 1):
        bk = [n] if m == 0 else algo.predict(n_bkps=m)
        sse = algo.cost.error(0, n) if m == 0 else algo.cost.sum_of_costs(bk)
        k = 3 * m + 2
        crit.append((m, n * np.log(sse / n) + k * np.log(n), np.log(sse / n) + 0.299 * k * np.log(n) ** 2.1 / n))
        bks[m] = bk
    crit = pd.DataFrame(crit, columns=["m", "BIC", "LWZ"]).set_index("m")
    m_sel = crit["LWZ"].idxmin()
    filas, ajuste, ini = [], pd.Series(index=x.index, dtype=float), 0
    for fin in bks[m_sel]:
        seg = x.iloc[ini:fin]
        r = sm.OLS(seg.values, sm.add_constant(np.arange(len(seg)) / 12.0)).fit()
        ajuste.iloc[ini:fin] = r.fittedvalues
        filas.append(dict(inicio=f"{seg.index[0]:%Y-%m}", fin=f"{seg.index[-1]:%Y-%m}", meses=len(seg),
                          crec_anual_pct=np.expm1(r.params[1]) * 100,
                          desv_mm_pct=x.diff().iloc[ini + 1:fin].std() * 100))
        ini = fin
    return crit, m_sel, pd.DataFrame(filas), ajuste, [x.index[b] for b in bks[m_sel][:-1]]


pend = pendiente_movil(y_sa)
crit_tr, m_sel, tabla_tramos, ajuste_tr, quiebres = tramos(y_sa)
print(f"Quiebres de tendencia: BIC elige {crit_tr['BIC'].idxmin()}, LWZ elige {m_sel} (se usa LWZ, más conservador)")
mostrar(tabla_tramos.round(2))

fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax = axs[0]
ax.plot(y_adj.index, y_adj, color=PAL["muted"], lw=1, label="log saldo (perímetro ajustado)")
ax.plot(ma_2x12.index, ma_2x12, color=PAL["s1"], lw=2, label="Promedio móvil centrado 2×12")
ax.plot(ajuste_tr.index, ajuste_tr, color=PAL["s2"], lw=2, label="Tendencia lineal por tramos")
vline(ax, quiebres, [f"{d:%Y-%m}" for d in quiebres])
ax.set_title("Tendencia")
ax.legend(loc="lower right")
ax = axs[1]
ax.fill_between(pend.index, (pend.b - 2 * pend.ee) * 100, (pend.b + 2 * pend.ee) * 100, color=PAL["s1"], alpha=0.15, lw=0)
ax.plot(pend.index, pend.b * 100, color=PAL["s1"], label="Pendiente móvil 24m (±2 EE)")
paso = pd.Series(index=y_sa.index, dtype=float)
for _, r in tabla_tramos.iterrows():
    paso.loc[r.inicio:r.fin] = np.log1p(r.crec_anual_pct / 100) * 100
ax.plot(paso.index, paso, color=PAL["s2"], lw=2, label="Pendiente del tramo")
ax.axhline(0, color=PAL["ink2"], lw=0.8)
vline(ax, quiebres)
ax.set_ylabel("% anual (log)")
ax.set_title("Crecimiento tendencial local: los cambios de pendiente son los 'cambios de tendencia locales'")
ax.legend(loc="upper right", ncol=2)
eje_anios(ax)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Quiebres de pendiente (criterio LWZ): 5, en 2000-01, 2006-06, 2010-04, 2014-11 y 2022-05. BIC propone 7, pero
#   tiende a sobreestimar con errores autocorrelacionados.
# - Crecimiento anual por tramo: 18.3% → 5.0% → 22.9% → 10.5% → 7.1%. La desviación mensual baja en cada tramo,
#   de 3.2% a 1.5%.
# - Implicación: no hay una sola tendencia. Un modelo con tendencia determinística fija para 2005–2026 estaría mal
#   especificado. Hay que usar una tendencia local (Holt, tendencia estocástica) o calibrar en el régimen más reciente.

# %% 8.2 Estacionariedad (lámina 15)
# ### 8.2 Estacionariedad (lámina 15)
#
# Una serie es estacionaria si su media, varianza y autocorrelación no dependen del tiempo. Primero se ve
# gráficamente (media y desviación móviles) y luego con pruebas formales sobre distintas transformaciones del
# perímetro actual:
#
# - ADF: H0 = raíz unitaria (no estacionaria).
# - KPSS: H0 = estacionaria.
# - Zivot–Andrews: como ADF, pero permite un quiebre en nivel y pendiente.
#
# Lo deseable es que ADF rechace y KPSS no rechace.

yp = y_obs.loc[INICIO_PERIMETRO:]
nivel_p, dlog_p = np.exp(yp) / 1e3, yp.diff() * 100
fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for fila, (serie, nombre) in enumerate([(nivel_p, "Saldo (mmdp)"), (dlog_p, "Δ% m/m (log)")]):
    ax = axs[fila, 0]
    ax.plot(serie.index, serie, color=PAL["muted"], lw=1, label=nombre)
    ax.plot(serie.index, serie.rolling(24, center=True).mean(), color=PAL["s1"], lw=2, label="Media móvil 24m")
    ax.set_title(f"{nombre}: ¿media constante?")
    ax.legend(loc="upper left")
    ax = axs[fila, 1]
    ax.plot(serie.index, serie.rolling(24, center=True).std(), color=PAL["s2"], lw=2)
    ax.set_title(f"{nombre}: desviación estándar móvil 24m")
for ax in axs[1]:
    eje_anios(ax)
plt.tight_layout()
plt.show()


def pruebas(s, reg):
    s = s.dropna()
    a = adfuller(s, regression=reg, autolag="AIC")
    k = kpss(s, regression=reg, nlags="auto")
    return {"ADF estadístico": a[0], "ADF p": a[1], "KPSS estadístico": k[0], "KPSS p": k[1],
            "¿estacionaria?": "sí" if (a[1] < 0.05 and k[1] > 0.05) else ("dudoso" if (a[1] < 0.05 or k[1] > 0.05) else "no")}


transf = {
    "Saldo (con tendencia)": (np.exp(yp), "ct"),
    "log saldo (con tendencia)": (yp, "ct"),
    "Δlog (dif. regular)": (yp.diff(), "c"),
    "Δ12 log (dif. estacional)": (yp.diff(12), "c"),
    "Δ Δ12 log (ambas)": (yp.diff().diff(12), "c"),
}
mostrar(pd.DataFrame({k: pruebas(s, r) for k, (s, r) in transf.items()}).T)

za = []
for nombre, s in [("log sin ajuste, 1998–2026", y_obs), ("log ajustado, 1998–2026", y_adj), ("log, perímetro actual", yp)]:
    st, p, cv, _, bp = zivot_andrews(s.dropna().values, trim=0.15, maxlag=12, regression="ct", autolag="AIC")
    za.append({"serie": nombre, "ZA": st, "p": p, "crítico 5%": cv["5%"], "quiebre": f"{s.dropna().index[bp]:%Y-%m}"})
mostrar(pd.DataFrame(za).set_index("serie").round(3))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Saldo y log: no son estacionarios; la media móvil sube sin parar.
# - Δlog: caso dudoso. ADF rechaza raíz unitaria (p = 0.02), pero KPSS también rechaza estacionariedad (p = 0.04).
#   Le queda estacionalidad (sección 9) y su desviación móvil baja de ~6% a ~2%, así que no es estacionaria en varianza.
# - Δ12 log sola: no basta (ADF p = 0.32).
# - Δ Δ12 log: es estacionaria en ambas pruebas, lo que sugiere d = 1 y D = 1.
# - Zivot–Andrews: sin el ajuste de perímetro "encuentra" el quiebre de 2004-11 (la fusión) y rechaza raíz
#   unitaria, pero ese rechazo es engañoso. Con el ajuste ya no rechaza (p = 0.61): la serie se comporta como I(1), no
#   como tendencia determinística con un quiebre.

# %% 8.3 Estacionalidad y descomposición (láminas 18–19)
# ### 8.3 Estacionalidad y descomposición (láminas 18–19)
#
# La lámina 18 plantea la serie como nivel + tendencia + estacionalidad + error, que pueden combinarse de forma
# aditiva o multiplicativa. Para saber cuál aplica:
#
# - Si la estacionalidad es aditiva, el tamaño del efecto en pesos no depende del nivel.
# - Si es multiplicativa, el efecto es proporcional al nivel, y el residuo de una descomposición aditiva crece con la
#   tendencia.
#
# Una descomposición multiplicativa del nivel equivale a una aditiva del log.

eras = [("1998", "2004"), ("2005", "2012"), ("2013", "2019"), ("2020", "2026")]
dy_adj = y_adj.diff()
perfil = pd.DataFrame({f"{a}–{b}": dy_adj.loc[a:b].groupby(dy_adj.loc[a:b].index.month).mean() * 100 for a, b in eras})
perfil.index = MESES

fig, ax = plt.subplots(figsize=(9, 3.8))
for c, col in zip(perfil.columns, [PAL["s1"], PAL["s2"], PAL["s3"], PAL["s4"]]):
    ax.plot(range(12), perfil[c], marker="o", ms=4.5, color=col, label=c, markeredgecolor=PAL["surface"])
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_xticks(range(12), MESES)
ax.set_ylabel("Δ% m/m promedio")
ax.set_title("Perfil estacional por época: el efecto aguinaldo (dic) y su reversión (ene–feb) se han reducido")
ax.legend(ncol=4, loc="upper left")
plt.show()
mostrar(perfil.round(2).T)

# Aditiva vs multiplicativa sobre el SALDO (perímetro actual)
saldo_p = np.exp(yp)
dec_a = seasonal_decompose(saldo_p, model="additive", period=12)
dec_m = seasonal_decompose(saldo_p, model="multiplicative", period=12)
ra, rm = dec_a.resid.dropna(), dec_m.resid.dropna()
print("Correlación |residuo| vs tendencia → aditiva: "
      f"{np.corrcoef(ra.abs(), dec_a.trend.reindex(ra.index))[0, 1]:.2f} | multiplicativa: "
      f"{np.corrcoef((rm - 1).abs(), dec_m.trend.reindex(rm.index))[0, 1]:.2f}")
dic = pd.DataFrame({"Δ nov→dic (mmdp)": saldo_p.diff()[saldo_p.index.month == 12] / 1e3,
                    "Δ% nov→dic": np.expm1(yp.diff()[yp.index.month == 12]) * 100})
dic.index = dic.index.year
nov = saldo_p[saldo_p.index.month == 11]
cv = dic.std() / dic.mean()
print(f"Efecto diciembre — en mmdp: media {dic.iloc[:, 0].mean():.1f}, CV {cv.iloc[0]:.2f} | en %: media "
      f"{dic.iloc[:, 1].mean():.1f}, CV {cv.iloc[1]:.2f} | saldo de noviembre {nov.index[0].year}→{nov.index[-1].year}: "
      f"×{nov.iloc[-1] / nov.iloc[0]:.1f}")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
axs[0].bar(dic.index, dic.iloc[:, 0], color=PAL["s1"])
axs[0].set_title("Efecto diciembre en pesos (mmdp): relativamente estable")
axs[1].bar(dic.index, dic.iloc[:, 1], color=PAL["s1"])
axs[1].set_title("Efecto diciembre en % del saldo: cae con el tiempo")
plt.tight_layout()
plt.show()

fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
for ax, (s, tit) in zip(axs, [(dec_m.observed / 1e3, "Observada (mmdp)"), (dec_m.trend / 1e3, "Tendencia (nivel incluido)"),
                               (dec_m.seasonal, "Estacionalidad (factor multiplicativo)"), (dec_m.resid, "Error (factor)")]):
    if tit.startswith("Error"):
        ax.scatter(s.index, s, s=8, color=PAL["s1"])
        ax.axhline(1, color=PAL["ink2"], lw=0.8)
    else:
        ax.plot(s.index, s, color=PAL["s1"])
    ax.set_title(tit)
eje_anios(axs[-1])
plt.suptitle("Descomposición clásica multiplicativa (lámina 19), perímetro actual", x=0.01, ha="left", fontweight="bold")
plt.tight_layout()
plt.show()

F_T = max(0, 1 - stl_full.resid.var() / (stl_full.trend + stl_full.resid).var())
F_S = max(0, 1 - stl_full.resid.var() / (stl_full.seasonal + stl_full.resid).var())
print(f"STL sobre log (estacionalidad que puede cambiar en el tiempo): fuerza de tendencia F_T = {F_T:.3f}, "
      f"fuerza estacional F_S = {F_S:.3f}")

# ----------------------------------------------------------------------------------------------------
# Lectura
# - El efecto aguinaldo se encogió. Diciembre pasó de +12.8% m/m promedio (2005–2012) a +3.3% (2020–2026).
#   La reversión también: enero de −5.1% a −2.9% y febrero de −4.1% a −1.3%.
# - En pesos el efecto es relativamente estable. La entrada de diciembre ronda 9–18 mmdp casi todos los años
#   (CV 0.38), mientras el saldo de noviembre creció 10 veces entre 2005 y 2025. En % su variabilidad es mayor (CV 0.64). 2025 es la excepción, con
#   +33 mmdp.
# - Ninguna forma fija funciona. Con la descomposición aditiva el residuo crece con la tendencia
#   (correlación 0.35); con la multiplicativa se encoge (−0.19). Los factores estacionales fijos no ajustan porque la
#   estacionalidad cambia en el tiempo. Conviene STL en log con ventana estacional corta, o modelos con
#   estacionalidad estocástica: Holt-Winters con γ > 0 (lámina 25) o SARIMA con MA estacional (lámina 26).
# - Fuerzas (STL): F_T ≈ 1, la tendencia domina; F_S = 0.38, estacionalidad moderada.

# %% 9 · Lámina 14, particularidad 2 — Autocorrelaciones (láminas 16–17)
# ## 9 · Lámina 14, particularidad 2 — Autocorrelaciones (láminas 16–17)
#
# Igual que en la lámina 16, se compara la ACF/PACF de los datos con la de los datos diferenciados. Recordatorio (lámina 17):
#
#   ACF(k)  = cov(y_t, y_{t-k}) / sqrt( var(y_t) · var(y_{t-k}) )
#   PACF(k) = correlación entre y_t y y_{t-k} descontando los rezagos intermedios
#
# Lectura esperada:
# - Serie con tendencia: ACF que decae muy lento.
# - Estacionalidad: picos en los rezagos 12, 24, …
# - Serie ya estacionaria: pocos rezagos significativos.

series_acf = {"log saldo (datos)": yp, "Δlog (diferenciada)": yp.diff(), "Δ Δ12 log (dif. regular y estacional)": yp.diff().diff(12)}
fig, axs = plt.subplots(2, 3, figsize=(13, 6))
for j, (nombre, s) in enumerate(series_acf.items()):
    s = s.dropna()
    plot_acf(s, lags=36, ax=axs[0, j], color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]}, title=f"ACF · {nombre}")
    plot_pacf(s, lags=36, ax=axs[1, j], method="ywm", color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]},
              title=f"PACF · {nombre}")
for ax in axs.ravel():
    ax.set_xticks([0, 6, 12, 18, 24, 30, 36])
    ax.title.set_fontsize(9)
plt.tight_layout()
plt.show()

filas = []
for nombre, s in series_acf.items():
    s = s.dropna()
    a = acf(s, nlags=24)
    lb = acorr_ljungbox(s, lags=[12, 24], return_df=True)["lb_pvalue"].values
    filas.append({"serie": nombre, "ACF(1)": a[1], "ACF(2)": a[2], "ACF(12)": a[12], "ACF(24)": a[24],
                  "Ljung-Box p (12)": lb[0], "Ljung-Box p (24)": lb[1]})
mostrar(pd.DataFrame(filas).set_index("serie").round(3))

# ----------------------------------------------------------------------------------------------------
# Lectura (mismo patrón que la lámina 16)
# - Datos en log: la ACF decae muy lento (0.99 en el rezago 1, 0.87 en el 12) y la PACF tiene un solo pico. Es la
#   firma de una serie no estacionaria.
# - Δlog: la estacionalidad sigue presente, con ACF(12) = 0.68, ACF(24) = 0.56 y ACF(36) ≈ 0.5. Además
#   ACF(2) = −0.25.
# - Δ Δ12 log: solo sobresale el rezago 12 (ACF = −0.33), y la PACF decae en 12 y 24. Es la firma de un MA(1)
#   estacional, lo que lleva a un SARIMA tipo (0,1,1)(0,1,1)₁₂, el modelo "airline". Ljung–Box todavía rechaza por ese
#   rezago 12, que es justo lo que absorbe el término MA estacional.

# %% 10 · Lámina 14, particularidad 3 — Correlaciones cruzadas (y gráficas de dispersión, lámina 10)
# ## 10 · Lámina 14, particularidad 3 — Correlaciones cruzadas (y gráficas de dispersión, lámina 10)
#
# Con una sola variable no hay otra serie con la cual cruzar (y no se usan datos externos). Hay dos alternativas
# válidas con lo que hay:
#
# 1. Gráficas de rezagos: dispersión de la serie contra sí misma rezagada, que es la versión univariada de la
#    matriz de dispersión de la lámina 10.
# 2. Correlación cruzada con las variables de calendario derivadas en la sección 5, a distintos rezagos, más una
#    regresión con errores robustos (HAC).
#
# Si más adelante se agregan otras series (Plazo, tasas, etc.), aquí van sus correlaciones cruzadas, después de
# sincronizarlas (sección 13).

g = dy_obs.loc[INICIO_PERIMETRO:] * 100
fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, k in zip(axs, [1, 2, 3, 12]):
    par = pd.concat([g.shift(k), g], axis=1).dropna()
    ax.scatter(par.iloc[:, 0], par.iloc[:, 1], s=10, color=PAL["s1"], alpha=0.7)
    ax.set_title(f"Δ%(t) vs Δ%(t−{k})  ·  r = {par.corr().iloc[0, 1]:.2f}")
    ax.set_xlabel(f"Δ% m/m en t−{k}")
axs[0].set_ylabel("Δ% m/m en t")
plt.tight_layout()
plt.show()

# Correlación cruzada: crecimiento sin efecto mes vs calendario, rezagos −2..2
dds = (dy_adj - dy_adj.groupby(dy_adj.index.month).transform("mean")).loc[INICIO_PERIMETRO:]
feats = ["cierre_en_fin_de_semana", "dias_habiles_lv", "semana_santa_en_mes"]
ccf_tab = pd.DataFrame({f: {k: dds.corr(cal[f].shift(k).loc[dds.index]) for k in range(-2, 3)} for f in feats})
ccf_tab.index.name = "rezago k (variable en t−k)"
print(f"Correlación cruzada (banda aproximada ±{1.96 / np.sqrt(dds.notna().sum()):.2f}):")
mostrar(ccf_tab.round(3))

df_reg = dds.rename("crec_sin_mes").to_frame().join(cal[feats + ["cierre_fds_mes_anterior"]]).dropna()

# Regresión: crecimiento m/m ~ dummies de mes + variables de calendario (errores HAC)
feats_reg = ["cierre_en_fin_de_semana", "cierre_fds_mes_anterior", "dias_habiles_lv", "semana_santa_en_mes"]
base_reg = (dy_adj.loc[INICIO_PERIMETRO:] * 100).rename("crec").to_frame().join(cal[["mes"] + feats_reg]).dropna()
X = pd.get_dummies(base_reg["mes"], prefix="mes", drop_first=True).astype(float).join(base_reg[feats_reg])
reg = sm.OLS(base_reg["crec"], sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
print("Efecto de calendario sobre el crecimiento m/m, controlando por mes (pp):")
mostrar(pd.DataFrame({"coef (pp)": reg.params[feats_reg], "EE": reg.bse[feats_reg], "p": reg.pvalues[feats_reg]}).round(3))

ss = df_reg.assign(mes=df_reg.index.month).query("mes in [3, 4]")
tab_ss = ss.groupby(["mes", "semana_santa_en_mes"])["crec_sin_mes"].agg(["mean", "count"])
tab_ss["mean"] *= 100
tab_ss.columns = ["crec. sin efecto mes (pp)", "n"]
print("Marzo y abril según si cae Semana Santa:")
mostrar(tab_ss.round(2))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Rezagos: la dependencia está en el rezago 12 (r = 0.71; ACF(12) = 0.68) y no en el 1 (≈ 0); en el 2 es
#   negativa (−0.24). La estacionalidad domina la
#   autocorrelación del crecimiento.
# - Semana Santa: el mes donde cae crece ≈ +2.3 pp más (p ≈ 0.05). Se ve en ambos meses: marzo con Semana
#   Santa +2.3 pp contra 0.0 sin ella; abril sin Semana Santa −2.4 pp contra +0.6 con ella. Las muestras son
#   chicas (5 y 17 años), así que es un candidato, no una certeza.
# - Cierre en fin de semana: si el mes anterior cerró en sábado o domingo, el mes actual crece ≈ 0.9 pp
#   menos (p < 0.01). El saldo de un cierre en fin de semana queda temporalmente alto y se revierte al mes siguiente.
# - Días hábiles: efecto pequeño y no significativo.
# - Uso en modelos: estas variables se derivan solo de las fechas, así que pueden entrar como regresores (efectos
#   de días festivos en Prophet, lámina 27; exógenas en SARIMAX, lámina 26).

# %% 11 · Lámina 14, particularidad 4 — Group by y distribuciones
# ## 11 · Lámina 14, particularidad 4 — *Group by* y distribuciones
#
# Se agrupa el crecimiento mensual por mes (estacionalidad), por época (cambio de régimen) y se revisa su
# distribución contra una normal (lámina 10: histogramas).

gp = dy_obs.loc[INICIO_PERIMETRO:] * 100
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axs[0]
bp = ax.boxplot([gp[gp.index.month == m].values for m in range(1, 13)], tick_labels=MESES, patch_artist=True,
                medianprops=dict(color=PAL["ink"]), flierprops=dict(marker="o", ms=3, mfc=PAL["s2"], mec=PAL["s2"]))
for b in bp["boxes"]:
    b.set(facecolor=PAL["s1"], alpha=0.5, edgecolor=PAL["s1"])
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_ylabel("Δ% m/m")
ax.set_title("Crecimiento mensual agrupado por mes (2005–2026)")
ax = axs[1]
datos_era = [(dy_adj.loc[a:b] * 100).dropna().values for a, b in eras]
bp = ax.boxplot(datos_era, tick_labels=[f"{a}–{b[-2:]}" for a, b in eras], patch_artist=True,
                medianprops=dict(color=PAL["ink"]), flierprops=dict(marker="o", ms=3, mfc=PAL["s2"], mec=PAL["s2"]))
for b in bp["boxes"]:
    b.set(facecolor=PAL["s1"], alpha=0.5, edgecolor=PAL["s1"])
ax.set_title("Agrupado por época (perímetro ajustado)")
plt.tight_layout()
plt.show()

por_mes = gp.groupby(gp.index.month).agg(["mean", "median", "std", "min", "max"])
por_mes.index = MESES
mostrar(por_mes.round(2).T)

d = dds.dropna() * 100
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(d, bins=35, density=True, color=PAL["s1"], alpha=0.75, edgecolor=PAL["surface"], lw=0.6)
xs = np.linspace(d.min(), d.max(), 200)
ax.plot(xs, stats.norm.pdf(xs, d.mean(), d.std()), color=PAL["s2"], label="Normal (misma media y desviación)")
ax.set_xlabel("Δ% m/m sin efecto mes")
ax.set_title("Distribución del crecimiento sin efecto mes (2005–2026)")
ax.legend(loc="upper left")
plt.show()
jb = stats.jarque_bera(d)
print(f"Asimetría {stats.skew(d):.2f} | curtosis en exceso {stats.kurtosis(d):.2f} | Jarque–Bera p = {jb.pvalue:.4f} | "
      f"p1 = {d.quantile(0.01):.2f}% vs normal {stats.norm.ppf(0.01, d.mean(), d.std()):.2f}%")

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Por mes:
#   - Enero es la salida sistemática: −4.0% promedio, y en ningún año fue positivo (máximo −1.4%).
#   - Diciembre es la entrada más grande y la más variable: +7.5% promedio, desviación 4.7%.
#   - Marzo (+2.5%) y noviembre (+2.7%) también son positivos; agosto es negativo (−1.0%).
# - Por época: la dispersión del crecimiento se reduce claramente de 1998–2004 a 2020–2026.
# - Distribución sin efecto mes: colas más pesadas que la normal (curtosis en exceso 1.1, Jarque–Bera p = 0.001).
#   El percentil 1 empírico es −6.4% contra −5.9% de una normal. Para métricas de cola (caídas) conviene usar
#   cuantiles empíricos, no supuestos normales.

# %% 12 · Lámina 14, particularidad 5 — Promedios móviles y agregación (lámina 21)
# ## 12 · Lámina 14, particularidad 5 — Promedios móviles y agregación (lámina 21)
#
# La serie ya es mensual, así que el "diario → mensual" de la lámina se traduce en mensual → trimestral/anual.
# Ojo: el saldo es una variable de saldo (stock), no de flujo, así que se agrega con el último valor (saldo de
# cierre) o con el promedio (saldo promedio), nunca con la suma.

s15 = (vista.loc["2015":] / 1e3)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(s15.index, s15, color=PAL["s1"], lw=1.2, label="Original")
for w, col in [(3, PAL["s2"]), (6, PAL["s3"])]:
    ax.plot(s15.index, (vista.rolling(w).mean() / 1e3).loc["2015":], color=col, label=f"MA{w} (móvil, al cierre)")
ax.plot(s15.index, (np.exp(ma_2x12) / 1e3).loc["2015":], color=PAL["s4"], lw=2, label="MA 2×12 centrada")
ax.set_ylabel("mmdp")
ax.set_title("Promedios móviles: más ventana = más suave, pero el móvil 'al cierre' se atrasa")
ax.legend(loc="upper left", ncol=4)
eje_anios(ax)
plt.show()

trim = pd.DataFrame({"cierre (last)": vista.resample("QE").last() / 1e3,
                     "promedio (mean)": vista.resample("QE").mean() / 1e3,
                     "suma (sum) ✗": vista.resample("QE").sum() / 1e3})
trim.index = trim.index.to_period("Q")
print("Agregación trimestral (mmdp) — la suma no tiene sentido para un saldo:")
mostrar(trim.tail(6).round(1))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Promedios móviles: MA3 y MA6 "al cierre" suavizan, pero marcan los cambios de dirección con retraso (por
#   ejemplo, la desaceleración de 2022). La MA 2×12 centrada elimina la estacionalidad sin retraso, a cambio de perder
#   6 meses en cada extremo.
# - Agregación trimestral: en 2025-T4 el saldo de cierre (627.8 mmdp) supera al promedio (598.8) por 29 mmdp. Esa
#   diferencia es el efecto diciembre. 2026-T3 solo tiene julio: es un trimestre incompleto.

# %% 13 · Lámina 14, particularidad 6 — Submuestreo, sobremuestreo y sincronización
# ## 13 · Lámina 14, particularidad 6 — Submuestreo, sobremuestreo y sincronización
#
# - Submuestreo (mensual → trimestral): se pierde el detalle intra-trimestral; por ejemplo, el pico de
#   diciembre y la caída de enero quedan en trimestres distintos.
# - Sobremuestreo (mensual → semanal por interpolación): no agrega información; inventa puntos y genera
#   autocorrelación artificial. No se recomienda para esta serie.
# - Sincronización: para cruzar con otras series hay que alinearlas al mismo periodo. Aquí todas las fechas
#   son fin de mes; conviene trabajar con PeriodIndex mensual para que una fecha "31/03" y otra "30/03" caigan
#   en el mismo mes.

gm = np.log(vista.loc[INICIO_PERIMETRO:])
q_last = np.log(vista.resample("QE").last().loc[INICIO_PERIMETRO:])
q_mean = np.log(vista.resample("QE").mean().loc[INICIO_PERIMETRO:])
sub = pd.DataFrame({
    "mensual": {"n": len(gm), "desv Δ% por periodo": gm.diff().std() * 100,
                "ACF(1) del Δ": acf(gm.diff().dropna(), nlags=1)[1]},
    "trimestral (cierre)": {"n": len(q_last), "desv Δ% por periodo": q_last.diff().std() * 100,
                            "ACF(1) del Δ": acf(q_last.diff().dropna(), nlags=1)[1]},
    "trimestral (promedio)": {"n": len(q_mean), "desv Δ% por periodo": q_mean.diff().std() * 100,
                              "ACF(1) del Δ": acf(q_mean.diff().dropna(), nlags=1)[1]},
})
idx_sem = pd.date_range(gm.index[0], gm.index[-1], freq="W-FRI")
sem = gm.reindex(gm.index.union(idx_sem)).interpolate("time").reindex(idx_sem)
sub["semanal (interpolada) ✗"] = {"n": len(sem), "desv Δ% por periodo": sem.diff().std() * 100,
                                   "ACF(1) del Δ": acf(sem.diff().dropna(), nlags=1)[1]}
mostrar(sub.T.round(3))


def sincronizar(*series, freq="M", como="last"):
    # Alinea varias series al mismo PeriodIndex (mensual por omisión) y devuelve un DataFrame con la intersección
    alineadas = [s.groupby(s.index.to_period(freq)).agg(como).rename(s.name) for s in series]
    return pd.concat(alineadas, axis=1, join="inner")


print(sincronizar(vista).tail(3))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Trimestral al cierre: la volatilidad por periodo casi se duplica (7.0% contra 3.7% mensual) y aparece
#   ACF(1) = −0.32, porque el pico de diciembre queda en T4 y la caída de enero en T1.
# - Trimestral promedio: más suave (3.9%).
# - Semanal interpolada: desviación de 0.8% y ACF(1) = 0.83, ambas artificiales; la autocorrelación la crea la
#   interpolación. No hay que sobremuestrear esta serie.
# - Sincronización: sincronizar() queda lista para cuando se crucen otras series mensuales.

# %% 14 · Lámina 11 — Train / validation / test respetando el orden temporal
# ## 14 · Lámina 11 — Train / validation / test respetando el orden temporal
#
# En series de tiempo no se hace partición aleatoria: se corta por fecha. Propuesta:
# entrenamiento feb-2005 a jul-2022, validación ago-2022 a jul-2024 y prueba ago-2024 a jul-2026
# (24 meses cada una).
#
# Dos advertencias que salen del EDA:
# 1. El último cambio de pendiente (≈ 2022) deja validación y prueba en un régimen distinto a la mayor parte del
#    entrenamiento (cambio de distribución).
# 2. Todo lo que se "aprende" de los datos (umbrales de recorte, factores estacionales, escalamiento) se calcula
#    solo con entrenamiento para no filtrar información del futuro.

TRAIN_FIN, VAL_FIN = "2022-07", "2024-07"
cortes = {"train": (INICIO_PERIMETRO, TRAIN_FIN), "validation": ("2022-08", VAL_FIN), "test": ("2024-08", None)}
fig, ax = plt.subplots(figsize=(10, 3.6))
for (nombre, (a, b)), col in zip(cortes.items(), [PAL["s1"], PAL["s2"], PAL["s3"]]):
    s = vista.loc[a:b] / 1e3
    ax.plot(s.index, s, color=col, label=f"{nombre} ({len(s)} meses)", marker="o" if nombre != "train" else None, ms=3)
ax.set_ylabel("mmdp")
ax.set_title("Partición temporal (lámina 11)")
ax.legend(loc="upper left")
eje_anios(ax)
plt.show()

filas = []
for nombre, (a, b) in cortes.items():
    s = (dy_obs.loc[a:b] * 100).dropna()
    s_ds = (dds.loc[a:b] * 100).dropna()
    filas.append({"partición": nombre, "meses": len(s), "Δ% m/m media": s.mean(), "Δ% m/m desv": s.std(),
                  "sin efecto mes desv": s_ds.std(), "peor mes %": s.min()})
mostrar(pd.DataFrame(filas).set_index("partición").round(2))

# ----------------------------------------------------------------------------------------------------
# Lectura
# - Cambio de distribución: entrenamiento crece 1.03% m/m con desviación de 4.0%; validación 0.65% (1.9%) y
#   prueba 0.44% (2.3%). Validación y prueba tienen menor crecimiento y menor volatilidad, coherente con el quiebre de
#   2022-05 y con la estacionalidad más pequeña. Un modelo entrenado en todo 2005–2022 tenderá a sobreestimar el
#   crecimiento y la amplitud estacional.
# - Opciones:
#   - iniciar el entrenamiento en un régimen más reciente (por ejemplo 2014-11);
#   - dar más peso a lo reciente (suavizamiento exponencial, lámina 24);
#   - evaluar con origen móvil (*expanding window*) en lugar de un solo corte.

# %% 15 · Láminas 8 y 29 — Formato supervisado (ventanas de rezagos)
# ## 15 · Láminas 8 y 29 — Formato supervisado (ventanas de rezagos)
#
# Para modelos de ML (lámina 29), la serie se transforma en una tabla donde cada fila es
# (rezagos → valor en t). Se usa el crecimiento Δlog (estacionario en media, sección 8.2) con rezagos t−1, t−2,
# t−3 (ventana de 3, como en la lámina) y t−12 (estacionalidad, sección 9), más variables de calendario.

g = (dy_obs.loc[INICIO_PERIMETRO:] * 100).rename("dlog")
sup = pd.concat({"t-12": g.shift(12), "t-3": g.shift(3), "t-2": g.shift(2), "t-1": g.shift(1), "t (objetivo)": g}, axis=1)
sup = sup.join(cal[["mes", "semana_santa_en_mes", "cierre_fds_mes_anterior"]]).dropna()
print(f"Tabla supervisada: {sup.shape[0]} filas × {sup.shape[1] - 1} variables explicativas")
mostrar(sup.head(6).round(2))

# %% 16 · Resumen e implicaciones para los modelos (láminas 21–28)
# ## 16 · Resumen e implicaciones para los modelos (láminas 21–28)
#
# Lámina 13 (EDA steps)
# 1. Variables: una sola (Vista del público, clave 040014), 343 meses (ene-1998 a jul-2026). Serie univariada.
# 2. Estadísticos: los del nivel no informan por la tendencia; lo útil es el crecimiento, cuya volatilidad cayó de
#    3–8% a ~2% mensual.
# 3. Tipos: fecha de texto a datetime como índice mensual (ME); importe a numérico.
# 4. Información agregada: mes, trimestre, día de la semana del cierre, días hábiles y Semana Santa.
# 5. Faltantes: ninguno. Si aparecen, usar interpolación estacional en log (error de 1.5%).
# 6. Atípicos:
#    - recortar el crecimiento, no el nivel, y con ±4 MAD;
#    - enero 2005 (fusión) y abril 2020 son cambios de nivel y se tratan como intervención;
#    - percentiles o IQR borrarían diciembres reales y salidas reales.
#
# Lámina 14 (EDA particularities)
# 1. Tendencia, estacionariedad y estacionalidad:
#    - cinco cambios de pendiente; el crecimiento del último tramo es 7.1% anual;
#    - estacionaria solo con Δ Δ12 log (d = 1, D = 1);
#    - estacionalidad cambiante: diciembre pasó de +12.8% a +3.3%.
# 2. Autocorrelación: la firma es de MA(1) estacional (ACF(12) = −0.33 en Δ Δ12 log).
# 3. Correlación cruzada: con calendario, Semana Santa (+2.3 pp) y cierre del mes anterior en fin de semana
#    (−0.9 pp).
# 4. Distribuciones:
#    - enero siempre negativo; diciembre, la entrada más grande y la más volátil;
#    - colas más pesadas que la normal.
# 5. Promedios móviles: MA 2×12 centrada para la tendencia; agregar con cierre o promedio, nunca con suma.
# 6. Muestreo: no sobremuestrear; el trimestral al cierre duplica la volatilidad por periodo.
#
# Hacia los modelos
# - Holt-Winters (lámina 25): en log, con γ > 0 para dejar que la estacionalidad cambie y tendencia local.
# - SARIMA (lámina 26): (0,1,1)(0,1,1)₁₂ en log, con intervenciones (2005-01, 2020-04) y calendario como
#   exógenas (SARIMAX).
# - Prophet (lámina 27): puntos de cambio de tendencia y Semana Santa como efecto de días festivos.
# - ML (lámina 29): la tabla supervisada de la sección 15, con particiones temporales y origen móvil.
# - Para todos: el régimen posterior a 2022-05 crece menos y con menor volatilidad, así que la ventana de
#   entrenamiento es una decisión de modelado, no solo de datos.

resumen = {
    "Muestras (meses)": len(vista),
    "Huecos": int(vista.isna().sum()),
    "Ajuste de perímetro ene-2005 (log)": round(delta, 3),
    "Quiebres de tendencia (LWZ)": ", ".join(f"{d:%Y-%m}" for d in quiebres),
    "Crec. anual último tramo %": round(tabla_tramos["crec_anual_pct"].iloc[-1], 1),
    "Δ% dic promedio 2005–12 vs 2020–26": f"{perfil.loc['Dic', '2005–2012']:.1f} vs {perfil.loc['Dic', '2020–2026']:.1f}",
    "Diferencias sugeridas": "d = 1, D = 1 (Δ Δ12 log)",
    "Estacionalidad": "cambiante en el tiempo (ni aditiva ni multiplicativa fija)",
    "F_S (STL)": round(F_S, 2),
    "Semana Santa (pp, p)": f"{reg.params['semana_santa_en_mes']:+.2f}, p = {reg.pvalues['semana_santa_en_mes']:.3f}",
    "Cierre en fds mes anterior (pp, p)": f"{reg.params['cierre_fds_mes_anterior']:+.2f}, p = {reg.pvalues['cierre_fds_mes_anterior']:.3f}",
    "Curtosis en exceso del crecimiento": round(stats.kurtosis(d), 2),
}
mostrar(pd.Series(resumen, name="valor").to_frame())

