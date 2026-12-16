# -*- coding: utf-8 -*-
"""
Descomposición por LOESS de Vista del público (Santander 040014), en dos versiones:
    A) Serie tal cual (saldo en mdp, aditiva):   Y_t      = T_t + C_t + S_t + Cal_t + I_t
    B) Serie en log (multiplicativa en saldo):   log Y_t  = T_t + C_t + S_t + Cal_t + I_t

Todo con suavizamiento LOESS (regresión local ponderada), sin diferencias, sin RegARIMA y sin filtros
de frecuencia:
  1. Estacionalidad S_t: STL (Seasonal-Trend decomposition using LOESS), robusta, ventana estacional corta
     para que el patrón pueda cambiar con los años.
  2. Tendencia T_t: LOESS de la serie desestacionalizada con ventana LARGA (≈ 8 años).
  3. Tendencia-ciclo TC_t: LOESS con ventana MEDIA (≈ 1.5 años).  Ciclo C_t = TC_t − T_t.
  4. Resto R_t = serie desestacionalizada − TC_t.
  5. Calendario ("mensualidad") Cal_t: regresión del resto sobre Semana Santa y cierre del mes anterior en
     fin de semana (centrada en cero). Irregular I_t = R_t − Cal_t.
La suma T + C + S + Cal + I reproduce exactamente la serie.

Solo usa el archivo proporcionado. Celdas "# %%" para Spyder.
Requisitos: pip install pandas numpy matplotlib statsmodels openpyxl python-dateutil
"""

# %% 0 · Configuración
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dateutil.easter import easter
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from statsmodels.nonparametric.smoothers_lowess import lowess

warnings.filterwarnings("ignore")

# >>> Cambia la ruta si el Excel no está en la misma carpeta que este script <<<
RUTA_XLSX = Path(r"01. CaptacionMC_esp_BM_MN_N_2026-09-08 SANTANDER.xlsx")
INSTITUCION = "(040014) SANTANDER"
COLUMNA = "Importe | Del Público | Vista"
INICIO = "2005-02"          # perímetro constante (la fusión de ene-2005 deformaría cualquier suavizamiento)

STL_SEASONAL = 7            # años que usa el LOESS estacional de STL (impar); más chico = estacionalidad más cambiante
SPAN_TENDENCIA = 97         # meses en la ventana LOESS de la tendencia (≈ 8 años)
SPAN_TC = 19                # meses en la ventana LOESS de la tendencia-ciclo (≈ 1.5 años)
ITER_ROBUSTO = 0            # iteraciones robustas de LOESS (bajan el peso de atípicos como abr-2020)

PAL = dict(s1="#2a78d6", s2="#eb6834", s3="#1baf7a", s4="#eda100", ink2="#52514e",
           muted="#8a8984", grid="#e6e5e0", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"], "axes.edgecolor": PAL["grid"],
    "axes.grid": True, "grid.color": PAL["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"], "lines.linewidth": 1.5,
})

# %% 1 · Carga de la serie (solo Vista del público)
raw = pd.read_excel(RUTA_XLSX, header=None)
filas_hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Fecha")]
h0, h1 = filas_hdr.min(), filas_hdr.max()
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
datos = datos[datos["Fecha"].notna() & (datos["Institución"] == INSTITUCION)]
vista = pd.Series(pd.to_numeric(datos[COLUMNA]).values,
                  index=pd.to_datetime(datos["Fecha"], format="%d/%m/%Y"), name="vista").sort_index().asfreq("ME")
vista = vista.loc[INICIO:]

# Variables de calendario (derivadas solo de las fechas)
cal = pd.DataFrame(index=vista.index)
cal["semana_santa"] = [int(easter(t.year).month == t.month) for t in vista.index]
cierre_fds = pd.Series((vista.index.dayofweek >= 5).astype(int), index=vista.index)
cal["cierre_fds_mes_anterior"] = cierre_fds.shift(1)
cal.iloc[0, 1] = int((vista.index[0] - pd.offsets.MonthEnd(1)).dayofweek >= 5)

# %% 2 · Funciones de descomposición LOESS
def loess(serie: pd.Series, span_meses: int, it: int = ITER_ROBUSTO) -> pd.Series:
    """LOESS lineal local con una ventana de 'span_meses' observaciones (frac = span / n)."""
    n = len(serie)
    ajuste = lowess(serie.values, np.arange(n, dtype=float), frac=min(1.0, span_meses / n), it=it,
                    delta=0.0, return_sorted=False)
    return pd.Series(ajuste, index=serie.index)


def descomponer(x: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    stl = STL(x, period=12, seasonal=STL_SEASONAL, robust=True).fit()
    S = stl.seasonal
    x_sa = x - S
    T = loess(x_sa, SPAN_TENDENCIA)
    TC = loess(x_sa, SPAN_TC)
    C = TC - T
    R = x_sa - TC
    ols = sm.OLS(R, sm.add_constant(cal)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    Cal = cal @ ols.params[cal.columns]
    Cal = Cal - Cal.mean()                       # calendario centrado: promedia cero en la muestra
    I = R - Cal
    comp = pd.DataFrame({"serie": x, "tendencia": T, "tendencia_ciclo": TC, "ciclo": C,
                         "estacional": S, "calendario": Cal, "irregular": I})
    efectos = pd.DataFrame({"coef": ols.params[cal.columns], "p": ols.pvalues[cal.columns]})
    return comp, efectos


# %% 3 · Versión A: serie tal cual (saldo en mdp, aditiva)
A, efA = descomponer(vista.astype(float))
# %% 4 · Versión B: serie en logaritmo (componentes como % del saldo)
B, efB = descomponer(np.log(vista))

for nombre, d in [("A (mdp)", A), ("B (log)", B)]:
    err = (d[["tendencia", "ciclo", "estacional", "calendario", "irregular"]].sum(axis=1) - d["serie"]).abs().max()
    print(f"Comprobación {nombre}: máx |T + C + S + Cal + I − serie| = {err:.2e}")

print("\nEfecto calendario — versión A (mdp):\n", efA.round(3).to_string())
print("\nEfecto calendario — versión B (log ≈ proporción):\n", efB.round(4).to_string())

# %% 5 · Comparación de las dos versiones
def pct(x):
    return np.expm1(x) * 100


comps = ["ciclo", "estacional", "calendario", "irregular"]
tabla = pd.DataFrame({
    "A: desv. (mmdp)": {k: A[k].std() / 1e3 for k in comps},
    "A: desv. como % de la tendencia": {k: (A[k] / A["tendencia"] * 100).std() for k in comps},
    "B: desv. (% del saldo)": {k: pct(B[k]).std() for k in comps},
    "A: último (mmdp)": {k: A[k].iloc[-1] / 1e3 for k in comps},
    "B: último (%)": {k: pct(B[k]).iloc[-1] for k in comps},
})
print("\nTamaño de cada componente:\n", tabla.round(2).to_string())

# ¿Aditivo o multiplicativo? Si el irregular crece con el nivel, la versión aditiva no es adecuada.
mitad = A.index[len(A) // 2]
diag = pd.DataFrame({
    "corr(|irregular|, tendencia)": {"A (mdp)": np.corrcoef(A["irregular"].abs(), A["tendencia"])[0, 1],
                                     "B (log)": np.corrcoef(B["irregular"].abs(), B["tendencia"])[0, 1]},
    "desv. irregular 2ª mitad / 1ª mitad": {"A (mdp)": A["irregular"].loc[mitad:].std() / A["irregular"].loc[:mitad].std(),
                                            "B (log)": B["irregular"].loc[mitad:].std() / B["irregular"].loc[:mitad].std()},
    "desv. estacional 2ª mitad / 1ª mitad": {"A (mdp)": A["estacional"].loc[mitad:].std() / A["estacional"].loc[:mitad].std(),
                                             "B (log)": B["estacional"].loc[mitad:].std() / B["estacional"].loc[:mitad].std()},
})
print(f"\nDiagnóstico aditivo vs multiplicativo (mitades: antes/después de {mitad:%Y-%m}):\n", diag.round(2).to_string())

# Factor estacional de diciembre y enero por año en cada versión
es_dic = A.index.month == 12
dic = pd.DataFrame({
    "A: dic (mmdp)": A["estacional"][es_dic].values / 1e3,
    "A: dic (% de la tendencia)": (A["estacional"] / A["tendencia"] * 100)[es_dic].values,
    "B: dic (%)": pct(B["estacional"][es_dic]).values,
}, index=A.index[es_dic].year)
print("\nFactor estacional de diciembre (nivel sobre tendencia-ciclo), cada 4 años:\n", dic.iloc[::4].round(1).to_string())

tc_crec = (B["tendencia"].diff(12) * 100)
print(f"\nCrecimiento anual de la tendencia (versión B): {tc_crec.dropna().iloc[0]:.1f}% "
      f"({tc_crec.dropna().index[0]:%Y}) → {tc_crec.iloc[-1]:.1f}% (último)")
cB = pct(B["ciclo"])
picos = cB[(cB == cB.rolling(25, center=True).max()) & (cB > 1)]
valles = cB[(cB == cB.rolling(25, center=True).min()) & (cB < -1)]
print("Ciclo B — picos:", {f"{k:%Y-%m}": round(v, 1) for k, v in picos.items()})
print("Ciclo B — valles:", {f"{k:%Y-%m}": round(v, 1) for k, v in valles.items()})

# %% 6 · Gráfica comparativa (columna izquierda: mdp; derecha: log en %)
fig, axs = plt.subplots(5, 2, figsize=(13, 12), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 0.7, 0.8]})
mm = lambda s: s / 1e3
for col, (d, unidad, conv, tit) in enumerate([(A, "mmdp", mm, "A · Serie tal cual (aditiva)"),
                                               (B, "%", pct, "B · Serie en log (multiplicativa)")]):
    ax = axs[0, col]
    if col == 0:
        ax.plot(d.index, mm(d["serie"]), color=PAL["muted"], lw=1, label="Saldo")
        ax.plot(d.index, mm(d["tendencia_ciclo"]), color=PAL["s2"], lw=1.4, label=f"Tendencia-ciclo (LOESS {SPAN_TC}m)")
        ax.plot(d.index, mm(d["tendencia"]), color=PAL["s1"], lw=2, label=f"Tendencia (LOESS {SPAN_TENDENCIA}m)")
        ax.set_ylabel("mmdp")
    else:
        ax.plot(d.index, d["serie"], color=PAL["muted"], lw=1, label="log saldo")
        ax.plot(d.index, d["tendencia_ciclo"], color=PAL["s2"], lw=1.4, label=f"Tendencia-ciclo (LOESS {SPAN_TC}m)")
        ax.plot(d.index, d["tendencia"], color=PAL["s1"], lw=2, label=f"Tendencia (LOESS {SPAN_TENDENCIA}m)")
        ax.set_ylabel("log")
    ax.set_title(f"{tit}: tendencia")
    ax.legend(loc="upper left")
    ax = axs[1, col]
    c = conv(d["ciclo"])
    ax.fill_between(c.index, 0, c, where=c >= 0, color=PAL["s1"], alpha=0.35, lw=0)
    ax.fill_between(c.index, 0, c, where=c < 0, color=PAL["s2"], alpha=0.35, lw=0)
    ax.plot(c.index, c, color=PAL["ink2"], lw=1.1)
    ax.axhline(0, color=PAL["ink2"], lw=0.8)
    ax.set_ylabel(unidad)
    ax.set_title("Ciclo (tendencia-ciclo − tendencia)")
    ax = axs[2, col]
    ax.plot(d.index, conv(d["estacional"]), color=PAL["s1"], lw=1.1)
    ax.set_ylabel(unidad)
    ax.set_title("Estacionalidad (STL)")
    ax = axs[3, col]
    ax.bar(d.index, conv(d["calendario"]), width=25, color=PAL["s3"])
    ax.set_ylabel(unidad)
    ax.set_title("Calendario ('mensualidad')")
    ax = axs[4, col]
    ax.bar(d.index, conv(d["irregular"]), width=25, color=PAL["muted"])
    ax.set_ylabel(unidad)
    ax.set_title("Irregular")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("descomposicion_loess_vista.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 7 · Exportar
"""with pd.ExcelWriter("descomposicion_loess_vista.xlsx") as xw:
    A.to_excel(xw, sheet_name="A_saldo_mdp")
    B.assign(**{f"{k}_pct": pct(B[k]) for k in comps}).to_excel(xw, sheet_name="B_log")
    tabla.to_excel(xw, sheet_name="comparacion")
    diag.to_excel(xw, sheet_name="aditivo_vs_multiplicativo")
print("Guardado: descomposicion_loess_vista.xlsx y descomposicion_loess_vista.png")
"""
# %% Notas
# - SPAN_TENDENCIA y SPAN_TC definen qué es "tendencia" y qué es "ciclo"; no salen de los datos. Prueba
#   p. ej. 73/121 y 13/25 meses para ver qué tan sensible es el ciclo.
# - LOESS ajusta una recta local en los extremos, así que no pierde datos al final (a diferencia de un
#   promedio móvil centrado), pero los últimos ~SPAN_TC/2 meses se revisan cuando llegan datos nuevos.
# - ITER_ROBUSTO > 0 baja el peso de atípicos (abr-2020) al estimar tendencia y ciclo; el atípico queda en el irregular.
