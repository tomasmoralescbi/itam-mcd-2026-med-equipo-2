# -*- coding: utf-8 -*-
"""
Justificación de un SARIMA para Vista del público (Santander 040014) — enfoque Box–Jenkins
    1. Identificación   : transformación (log), diferencias (d, D), ACF/PACF, papel del mes
    2. Especificación   : órdenes candidatos (AIC/BIC), intervención abr-2020, calendario
    3. Validación       : residuos (gráficos y pruebas), estabilidad de parámetros, pronóstico fuera de muestra

Modelo propuesto:  log Y_t ~ SARIMA(0,1,1)(0,1,1)_12 + Semana Santa + cierre fds mes anterior + AO abr-2020
Celdas "# %%" para Spyder. Solo usa el archivo proporcionado. Requiere: pandas numpy scipy matplotlib statsmodels openpyxl
"""

# %% 0 · Configuración y datos
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from dateutil.easter import easter
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

warnings.filterwarnings("ignore")
RUTA_XLSX = Path(r"01. CaptacionMC_esp_BM_MN_N_2026-09-08 SANTANDER.xlsx")
INSTITUCION, COLUMNA, INICIO = "(040014) SANTANDER", "Importe | Del Público | Vista", "2005-02"
EJECUTAR_BACKTEST = True          # ~1 min: compara la forma de la estacionalidad fuera de muestra

PAL = dict(s1="#2a78d6", s2="#eb6834", s3="#1baf7a", ink="#0b0b0b", ink2="#52514e", muted="#8a8984",
           grid="#e6e5e0", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"], "axes.edgecolor": PAL["grid"],
    "axes.grid": True, "grid.color": PAL["grid"], "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.color": PAL["ink2"], "ytick.color": PAL["ink2"], "lines.linewidth": 1.4,
})
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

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
vista = pd.Series(pd.to_numeric(datos[COLUMNA]).values, index=pd.to_datetime(datos["Fecha"], format="%d/%m/%Y"),
                  name="vista").sort_index().asfreq("ME").loc[INICIO:].astype(float)
y = np.log(vista)


def regresores(idx, ultimo_previo=None):
    X = pd.DataFrame(index=idx)
    X["semana_santa"] = [int(easter(t.year).month == t.month) for t in idx]
    fds = pd.Series((idx.dayofweek >= 5).astype(int), index=idx).shift(1)
    previo = ultimo_previo if ultimo_previo is not None else idx[0] - pd.offsets.MonthEnd(1)
    fds.iloc[0] = int(previo.dayofweek >= 5)
    X["cierre_fds_mes_ant"] = fds
    X["AO_2020_04"] = (idx == pd.Timestamp("2020-04-30")).astype(int)
    return X


X = regresores(y.index)

# %% 1 · IDENTIFICACIÓN — transformaciones y diferencias
fig, axs = plt.subplots(2, 2, figsize=(12, 6.5))
series_t = [(vista / 1e3, "Saldo (mmdp): tendencia y varianza que crece con el nivel"),
            (y, "log saldo: estabiliza la varianza, sigue la tendencia"),
            (y.diff() * 100, "Δ log (d = 1): sin tendencia, queda la estacionalidad"),
            (y.diff().diff(12) * 100, "Δ Δ12 log (d = 1, D = 1): estacionaria")]
for ax, (s, tit) in zip(axs.ravel(), series_t):
    ax.plot(s.index, s, color=PAL["s1"], lw=1.1)
    ax.set_title(tit)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("sarima_01_transformaciones.png", dpi=150, bbox_inches="tight")
plt.show()


def raiz(s, reg):
    s = s.dropna()
    return adfuller(s, regression=reg, autolag="AIC")[1], kpss(s, regression=reg, nlags="auto")[1]


tabla_raiz = pd.DataFrame({k: dict(zip(["ADF p (H0: raíz unitaria)", "KPSS p (H0: estacionaria)"], raiz(s, r)))
                           for k, (s, r) in {"log": (y, "ct"), "Δ log": (y.diff(), "c"),
                                             "Δ12 log": (y.diff(12), "c"), "Δ Δ12 log": (y.diff().diff(12), "c")}.items()}).T
print("[1] Raíz unitaria por transformación:\n", tabla_raiz.round(3).to_string())

fig, axs = plt.subplots(2, 3, figsize=(13, 6))
for j, (nombre, s) in enumerate({"log": y, "Δ log": y.diff(), "Δ Δ12 log": y.diff().diff(12)}.items()):
    s = s.dropna()
    plot_acf(s, lags=36, ax=axs[0, j], color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]}, title=f"ACF · {nombre}")
    plot_pacf(s, lags=36, ax=axs[1, j], method="ywm", color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]},
              title=f"PACF · {nombre}")
for ax in axs.ravel():
    ax.set_xticks([0, 1, 12, 24, 36])
plt.suptitle("ACF/PACF: decaimiento lento (log) → d = 1; picos en 12, 24, 36 (Δ log) → D = 1; "
             "solo rezago 12 negativo (Δ Δ12) → MA(1) estacional", x=0.01, ha="left", fontweight="bold", fontsize=9.5)
plt.tight_layout()
plt.savefig("sarima_02_acf_pacf.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 2 · IDENTIFICACIÓN — el mes importa, pero su efecto cambia
g = (y.diff() * 100)
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axs[0]
for i, (a, b, col, lab) in enumerate([("2005", "2012", PAL["muted"], "2005–2012"), ("2016", "2026", PAL["s1"], "2016–2026")]):
    gg = g.loc[a:b]
    bp = ax.boxplot([gg[gg.index.month == m].dropna().values for m in range(1, 13)],
                    positions=np.arange(12) + (i - 0.5) * 0.36, widths=0.32, patch_artist=True,
                    medianprops=dict(color=PAL["ink"]), flierprops=dict(marker="o", ms=2.5, mfc=col, mec=col))
    for bx in bp["boxes"]:
        bx.set(facecolor=col, alpha=0.6, edgecolor=col)
    ax.plot([], [], color=col, lw=6, alpha=0.6, label=lab)
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_xticks(range(12), MESES)
ax.set_ylabel("Δ% m/m")
ax.set_title("Crecimiento mensual por mes: el patrón existe y se encoge con el tiempo")
ax.legend(loc="upper left")
ax = axs[1]
for m, col in [(12, PAL["s1"]), (1, PAL["s2"])]:
    s_m = g[g.index.month == m]
    ax.plot(s_m.index.year, s_m.values, marker="o", ms=3.5, color=col, label=MESES[m - 1])
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_title("Diciembre y enero año por año → estacionalidad estocástica")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("sarima_03_mes.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 3 · ESPECIFICACIÓN — órdenes candidatos
candidatos = [((0, 1, 1), (0, 1, 1, 12)), ((0, 1, 0), (0, 1, 1, 12)), ((1, 1, 0), (0, 1, 1, 12)),
              ((1, 1, 1), (0, 1, 1, 12)), ((0, 1, 1), (1, 1, 1, 12)), ((0, 1, 1), (1, 1, 0, 12))]
filas = []
for o, so in candidatos:
    r = SARIMAX(y, exog=X, order=o, seasonal_order=so).fit(disp=False)
    lb = acorr_ljungbox(r.resid.iloc[13:], lags=[12, 24], return_df=True)["lb_pvalue"].values
    filas.append({"modelo": f"{o}×{so[:3]}₁₂", "AIC": r.aic, "BIC": r.bic, "Ljung-Box 12 p": lb[0], "Ljung-Box 24 p": lb[1]})
print("\n[3] Candidatos (con calendario y AO):\n", pd.DataFrame(filas).set_index("modelo").round(3).to_string())

modelo = SARIMAX(y, exog=X, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
sin_ao = SARIMAX(y, exog=X.drop(columns="AO_2020_04"), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
print("\nModelo elegido:\n", pd.DataFrame({"coef": modelo.params, "EE": modelo.bse, "p": modelo.pvalues}).round(4).to_string())

# %% 4 · VALIDACIÓN — atípico 2020 visto en residuos
e, e0 = modelo.resid.iloc[13:], sin_ao.resid.iloc[13:]
z, z0 = e / e.std(), e0 / e0.std()
fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
for ax, (zz, tit) in zip(axs, [(z0, f"Residuos estandarizados SIN dummy de abr-2020 (z = {z0['2020-04-30']:.1f}; "
                                    f"Jarque–Bera p = {stats.jarque_bera(e0).pvalue:.1e})"),
                                (z, f"CON dummy AO abr-2020 (máx |z| = {z.abs().max():.1f}; "
                                    f"Jarque–Bera p = {stats.jarque_bera(e).pvalue:.2f})")]):
    ax.bar(zz.index, zz, width=25, color=np.where(zz.abs() > 3, PAL["s2"], PAL["s1"]))
    for v in (-3, 3):
        ax.axhline(v, color=PAL["ink2"], lw=0.8, ls=(0, (4, 3)))
    ax.set_title(tit)
axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("sarima_04_atipico_2020.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 5 · VALIDACIÓN — diagnóstico de residuos del modelo elegido
fig = plt.figure(figsize=(13, 7))
gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[0, :])
ax.plot(e.index, e * 100, color=PAL["s1"], lw=1)
ax.plot(e.index, (e * 100).rolling(24, center=True).std(), color=PAL["s2"], lw=1.8, label="desv. móvil 24m")
ax.plot(e.index, -(e * 100).rolling(24, center=True).std(), color=PAL["s2"], lw=1.8)
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_title("Residuos (%): sin patrón; la volatilidad baja con el tiempo")
ax.legend(loc="upper right")
plot_acf(e, lags=36, ax=fig.add_subplot(gs[1, 0]), color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]}, title="ACF residuos")
plot_pacf(e, lags=36, ax=fig.add_subplot(gs[1, 1]), method="ywm", color=PAL["s1"], vlines_kwargs={"colors": PAL["s1"]},
          title="PACF residuos")
ax = fig.add_subplot(gs[1, 2])
stats.probplot(e, dist="norm", plot=ax)
ax.get_lines()[0].set(color=PAL["s1"], markersize=3)
ax.get_lines()[1].set(color=PAL["s2"])
ax.set_title("QQ normal")
plt.tight_layout()
plt.savefig("sarima_05_residuos.png", dpi=150, bbox_inches="tight")
plt.show()

lb = acorr_ljungbox(e, lags=[6, 12, 24], return_df=True)["lb_pvalue"]
mitad = len(e) // 2
diag = pd.Series({
    "Ljung-Box 6 p": lb.iloc[0], "Ljung-Box 12 p": lb.iloc[1], "Ljung-Box 24 p": lb.iloc[2],
    "Jarque-Bera p": stats.jarque_bera(e).pvalue,
    "ARCH-LM 12 p (heterocedasticidad condicional)": het_arch(e, nlags=12)[1],
    "var. residuos 2ª mitad / 1ª mitad": e.iloc[mitad:].var() / e.iloc[:mitad].var(),
    "Goldfeld–Quandt p (varianza constante)": stats.f.sf(e.iloc[:mitad].var() / e.iloc[mitad:].var(), mitad - 1, len(e) - mitad - 1),
})
print("\n[5] Diagnóstico de residuos:\n", diag.round(4).to_string())

# %% 6 · VALIDACIÓN — estabilidad de parámetros (ventanas que se expanden)
fins = pd.date_range("2014-12-31", y.index[-1], freq="6ME")
est = []
for f in fins:
    yy = y.loc[:f]
    XX = X.loc[yy.index].loc[:, X.loc[yy.index].std() > 0]
    r = SARIMAX(yy, exog=XX, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    est.append({"fin": f, "θ": r.params["ma.L1"], "θ_ee": r.bse["ma.L1"], "Θ": r.params["ma.S.L12"], "Θ_ee": r.bse["ma.S.L12"]})
est = pd.DataFrame(est).set_index("fin")
fig, ax = plt.subplots(figsize=(10, 3.6))
for p_, col, lab in [("θ", PAL["s1"], "θ (MA regular)"), ("Θ", PAL["s2"], "Θ (MA estacional)")]:
    ax.fill_between(est.index, est[p_] - 2 * est[f"{p_}_ee"], est[p_] + 2 * est[f"{p_}_ee"], color=col, alpha=0.15, lw=0)
    ax.plot(est.index, est[p_], color=col, marker="o", ms=3, label=lab)
ax.axhline(-1, color=PAL["ink2"], lw=0.8, ls=(0, (4, 3)))
ax.text(est.index[0], -1, " Θ = −1: estacionalidad fija", va="bottom", fontsize=7.5, color=PAL["ink2"])
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_title("Estabilidad de parámetros (muestra desde 2005, cortes semestrales, ±2 EE)")
ax.legend(loc="center right")
plt.tight_layout()
plt.savefig("sarima_06_estabilidad.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n[6] Parámetros por corte (primeros y últimos):\n", est.iloc[[0, 1, -2, -1]].round(3).to_string())

# %% 7 · VALIDACIÓN — ¿estacionalidad estocástica (SARIMA) o dummies de mes fijas? fuera de muestra
if EJECUTAR_BACKTEST:
    H = 12
    origenes = pd.date_range("2015-12-31", "2025-07-31", freq="3ME")

    def dummies(idx):
        D = pd.get_dummies(idx.month, prefix="m", drop_first=True).astype(float)
        D.index = idx
        return D

    specs = {
        "SARIMA (0,1,1)(0,1,1)₁₂ — propuesto": dict(so=(0, 1, 1, 12), dum=False, trend=None, ventana=None),
        "SARIMA (0,1,1)(1,0,1)₁₂ + deriva": dict(so=(1, 0, 1, 12), dum=False, trend="t", ventana=None),
        "ARIMA (0,1,1) + dummies de mes fijas": dict(so=(0, 0, 0, 0), dum=True, trend=None, ventana=None),
        "ARIMA (0,1,1) + dummies fijas, ventana 8 años": dict(so=(0, 0, 0, 0), dum=True, trend=None, ventana=96),
    }
    filas = []
    for k, s in specs.items():
        ape, err_, cub = [], [], []
        for o in origenes:
            te = y.loc[o:].iloc[1:H + 1]
            if len(te) < H:
                continue
            tr = y.loc[:o] if s["ventana"] is None else y.loc[:o].iloc[-s["ventana"]:]
            idx_f = pd.date_range(tr.index[-1] + pd.offsets.MonthEnd(1), periods=H, freq="ME")
            Xa, Xb = X.loc[tr.index], regresores(idx_f, ultimo_previo=tr.index[-1])
            cols = [c for c in Xa.columns if Xa[c].std() > 0]
            Xa, Xb = Xa[cols], Xb[cols]
            if s["dum"]:
                Xa, Xb = Xa.join(dummies(tr.index)), Xb.join(dummies(idx_f))
            r = SARIMAX(tr, exog=Xa, order=(0, 1, 1), seasonal_order=s["so"], trend=s["trend"]).fit(disp=False)
            fc = r.get_forecast(H, exog=Xb)
            ci = fc.conf_int(alpha=0.10).values
            er = np.exp(fc.predicted_mean.values) / np.exp(te.values) - 1
            ape.append(np.abs(er) * 100)
            err_.append(er * 100)
            cub.append([(ci[i, 0] <= te.values[i] <= ci[i, 1]) for i in range(H)])
        ape, err_, cub = np.array(ape), np.array(err_), np.array(cub)
        filas.append({"modelo": k, "MAPE h1": ape[:, 0].mean(), "h3": ape[:, 2].mean(), "h6": ape[:, 5].mean(),
                      "h12": ape[:, 11].mean(), "MAPE 1–12": ape.mean(), "sesgo %": err_.mean(),
                      "cobertura IC90 %": cub.mean() * 100})
    bt = pd.DataFrame(filas).set_index("modelo")
    print("\n[7] Pronóstico fuera de muestra (39 orígenes trimestrales 2015-12 a 2025-07, 1–12 meses):\n", bt.round(2).to_string())
