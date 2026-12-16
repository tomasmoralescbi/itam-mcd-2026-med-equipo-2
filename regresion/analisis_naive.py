"""
Análisis del modelo Naive (ganador) y por qué superó a SARIMA/SARIMAX
=====================================================================
Objetivo
  1. Re-evaluar Naive frente al resto con TODAS las métricas aplicables:
       - Regresión: MSE, RMSE, MAE, MAPE, tiempo de entrenamiento.
       - Clasificación (dirección del cambio mensual: sube / no sube): exactitud,
         precisión, sensibilidad, especificidad, F1, matriz de confusión, ROC y AUC.
       - Agrupamiento (curva de codo y silueta) sobre los perfiles de error de los modelos.
  2. Diagnosticar por qué Naive ganó aunque SARIMA(X) lo contiene teóricamente:
       sesgo por horizonte, deriva estimada vs. real, contrafactual "SARIMA sin deriva",
       errores en meses de diciembre/enero y test de Diebold-Mariano.

Requisito: haber corrido antes `comparacion_modelos.py` (usa sus pronósticos y tiempos).
Uso: python analisis_naive.py [AÑO_INICIO]     (default 2005)
"""
import ast
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
ANIO = sys.argv[1] if len(sys.argv) > 1 else "2005"
DIR_IN = BASE / f"resultados_comparacion_{ANIO}"
DIR_FIG = BASE / f"graficas_naive_{ANIO}"
DIR_RES = BASE / f"resultados_naive_{ANIO}"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)
H, S, PASO, N_FOLDS, LAG_EXOG = 12, 12, 6, 9, 12  # mismos parámetros que comparacion_modelos.py

AZUL, NARANJA, GRIS, ROJO, VERDE, MORADO = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57", "#7B3FA0"
plt.rcParams.update({
    "figure.figsize": (13.33, 7.5), "figure.dpi": 100, "savefig.dpi": 150, "font.size": 14,
    "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 15, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2.2,
})


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Datos: pronósticos de los 11 modelos + serie y exógenas (para contrafactuales)
# --------------------------------------------------------------------------- #
R = pd.read_csv(DIR_IN / "pronosticos_rolling.csv", parse_dates=["origen", "fecha"])
orden_modelos = R.groupby("modelo")["ape"].mean().sort_values().index.tolist()
COL = {m: (ROJO if m == "Naive" else NARANJA if "X" in m else AZUL if "ARIMA" in m else GRIS)
       for m in orden_modelos}

df = pd.read_excel(BASE / "datos_limpios_promedio.xlsx", sheet_name="panel_mensual",
                   parse_dates=["fecha"]).set_index("fecha").sort_index()
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp("M")
df.index.freq = "ME"
df = df.loc[f"{ANIO}-01-01":]
nivel = df["vista_publico"].astype(float)          # nivel (millones de pesos)
ly = np.log(nivel)

X = pd.DataFrame(index=df.index)                    # mismas exógenas que en la comparación
X["dias_laborales"] = [np.busday_count(f.to_period("M").start_time.date(),
                                       (f.to_period("M") + 1).start_time.date()) for f in df.index]
X["diciembre"] = (df.index.month == 12).astype(float)
X["tiie28_lag"] = df["tiie28"].shift(LAG_EXOG)
X["inflacion_lag"] = df["inpc_var_anual"].shift(LAG_EXOG)
X = X.dropna()
ly, nivel = ly.loc[X.index], nivel.loc[X.index]
X = (X - X.mean()) / X.std()
n = len(ly)
origenes = [n - H - PASO * k for k in range(N_FOLDS)][::-1]

# --------------------------------------------------------------------------- #
# 2. Métricas de regresión + tiempo de entrenamiento
# --------------------------------------------------------------------------- #
R["err_mm"] = R["error"] / 1e3                      # error en miles de millones
reg = R.groupby("modelo").agg(
    MSE=("err_mm", lambda e: (e ** 2).mean()), RMSE=("err_mm", lambda e: np.sqrt((e ** 2).mean())),
    MAE=("err_mm", lambda e: e.abs().mean()), MAPE=("ape", "mean"),
    sesgo_pct=("error", lambda e: np.nan))          # sesgo se calcula abajo (necesita real)
R["err_pct"] = (R["pred"] - R["real"]) / R["real"] * 100   # error con signo: >0 = sobreestima
reg["sesgo_pct"] = R.groupby("modelo")["err_pct"].mean()
reg["tiempo_ms"] = R.groupby(["modelo", "fold"])["t_fit"].first().groupby("modelo").mean() * 1e3
reg = reg.loc[orden_modelos]
reg.round(3).to_csv(DIR_RES / "metricas_regresion_tiempo.csv")
print(reg.round(2))

# --------------------------------------------------------------------------- #
# 3. Clasificación: ¿el mes sube respecto al anterior? (dirección del cambio)
#    Real: nivel_t > nivel_{t-1}.  Predicho: pred_t > pred_{t-1} (pred_0 = último dato observado).
#    Puntaje continuo para ROC = cambio pronosticado (pred_t - pred_{t-1}) en %.
#    Naive pronostica cambio 0 siempre -> nunca "sube" y su ROC es la diagonal.
# --------------------------------------------------------------------------- #
filas = []
for (m, f), g in R.sort_values("h").groupby(["modelo", "fold"]):
    ult = nivel.loc[g["origen"].iloc[0]]
    real_prev = np.r_[ult, g["real"].values[:-1]]
    pred_prev = np.r_[ult, g["pred"].values[:-1]]
    for rp, pp, r, p in zip(real_prev, pred_prev, g["real"], g["pred"]):
        sc = round((p - pp) / pp * 100, 6)   # redondeo: elimina ruido de exp(log(.)) en Naive
        filas.append({"modelo": m, "fold": f, "y_real": int(r > rp), "score": sc,
                      "y_pred": int(sc > 0)})
C = pd.DataFrame(filas)
print(f"\nBase de clasificación: {len(C) // len(orden_modelos)} meses por modelo; "
      f"% de meses que suben: {C.y_real.mean():.1%}")

cls = {}
for m in orden_modelos:
    g = C[C.modelo == m]
    tn, fp, fn, tp = confusion_matrix(g.y_real, g.y_pred, labels=[0, 1]).ravel()
    cls[m] = {"Exactitud": accuracy_score(g.y_real, g.y_pred),
              "Precisión": precision_score(g.y_real, g.y_pred, zero_division=0),
              "Sensibilidad": recall_score(g.y_real, g.y_pred, zero_division=0),
              "Especificidad": tn / (tn + fp), "F1": f1_score(g.y_real, g.y_pred, zero_division=0),
              "AUC": roc_auc_score(g.y_real, g.score) if g.score.nunique() > 1 else 0.5,
              "TP": tp, "FP": fp, "TN": tn, "FN": fn}
cls = pd.DataFrame(cls).T
cls.round(3).to_csv(DIR_RES / "metricas_clasificacion.csv")
print(cls.round(3))

# --------------------------------------------------------------------------- #
# 4. Diagnóstico: contrafactual sin deriva + deriva estimada vs. real
#    SARIMA/SARIMAX(0,1,0)(1,0,1,12) con trend="c" estima un crecimiento medio (deriva)
#    con el entrenamiento; Naive asume deriva 0. Se re-ajustan con y sin deriva.
# --------------------------------------------------------------------------- #
ordenes = pd.read_csv(DIR_IN / "ordenes_arima.csv", index_col=0)["orden"].map(ast.literal_eval)
extra, deriva = [], []
for k, o in enumerate(origenes):
    ytr, yte = ly.iloc[:o], ly.iloc[o:o + H]
    xtr, xte = X.iloc[:o], X.iloc[o:o + H]
    crec_real = (yte.iloc[-1] - ytr.iloc[-1]) * 100          # crecimiento real a 12 meses (%)
    for nombre, usa_x in [("SARIMA", False), ("SARIMAX", True)]:
        orden, est = ordenes[nombre]
        for tr, etiqueta in [("c", nombre), ("n", f"{nombre} sin deriva")]:
            pr = SARIMAX(ytr, exog=xtr if usa_x else None, order=orden, seasonal_order=est,
                         trend=tr).fit(disp=False, maxiter=200).forecast(
                H, exog=xte if usa_x else None).values
            for h in range(H):
                extra.append({"fold": k, "modelo": etiqueta, "h": h + 1, "fecha": yte.index[h],
                              "real": np.exp(yte.iloc[h]), "pred": np.exp(pr[h])})
            if tr == "c":
                deriva.append({"fold": k, "modelo": nombre, "crec_pronosticado": (pr[-1] - ytr.iloc[-1]) * 100,
                               "crec_real": crec_real})
E = pd.DataFrame(extra)
E["ape"] = (E.pred - E.real).abs() / E.real * 100
E["err_pct"] = (E.pred - E.real) / E.real * 100
D = pd.DataFrame(deriva)
D.round(2).to_csv(DIR_RES / "deriva_pronosticada_vs_real.csv", index=False)

mape_fold = R.groupby(["modelo", "fold"])["ape"].mean().unstack(0)
for etiqueta, g in E.groupby("modelo"):
    mape_fold[etiqueta] = g.groupby("fold")["ape"].mean()
contra = mape_fold[["Naive", "SARIMA", "SARIMA sin deriva", "SARIMAX", "SARIMAX sin deriva"]]
print("\nMAPE medio con/sin deriva:\n", contra.mean().round(2))
print("Crecimiento 12m pronosticado vs real:\n", D.groupby("modelo")[["crec_pronosticado", "crec_real"]].mean().round(2))

# Test de Diebold-Mariano (Harvey-Leybourne-Newbold) vs Naive, por pérdida cuadrática
def dm(e1, e2, h=H):
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    var = sum((1 if k == 0 else 2) * np.cov(d[: T - k], d[k:])[0, 1] if k else d.var(ddof=0)
              for k in range(h)) / T
    est = d.mean() / np.sqrt(max(var, 1e-12)) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return 2 * (1 - stats.t.cdf(abs(est), T - 1))

base = R[R.modelo == "Naive"].sort_values(["fold", "h"])["err_pct"].values
pv = {m: dm(base, R[R.modelo == m].sort_values(["fold", "h"])["err_pct"].values)
      for m in orden_modelos if m != "Naive"}
pv = pd.Series(pv, name="p_DM_vs_Naive")
pv.round(3).to_csv(DIR_RES / "dm_vs_naive.csv")
print("\nDiebold-Mariano vs Naive (p):\n", pv.round(3))

# Error por tipo de mes objetivo: diciembre/enero (donde SARIMA debería ayudar) vs resto
R["tipo_mes"] = np.where(R.fecha.dt.month == 12, "Diciembre", np.where(R.fecha.dt.month == 1, "Enero", "Resto"))
tipo = R[R.modelo.isin(["Naive", "SARIMA", "SARIMAX"])].groupby(["modelo", "tipo_mes"])["ape"].mean().unstack(1)
tipo.round(2).to_csv(DIR_RES / "mape_por_tipo_mes.csv")
print("\nMAPE por tipo de mes:\n", tipo.round(2))

# --------------------------------------------------------------------------- #
# 5. Agrupamiento: codo y silueta sobre el perfil de MAPE por horizonte de cada modelo
# --------------------------------------------------------------------------- #
perfil = R.groupby(["modelo", "h"])["ape"].mean().unstack(1)
Z = StandardScaler().fit_transform(np.log(perfil.values))
ks = range(2, 7)
inercia = [KMeans(k, n_init=20, random_state=0).fit(Z).inertia_ for k in ks]
sil = [silhouette_score(Z, KMeans(k, n_init=20, random_state=0).fit_predict(Z)) for k in ks]
k_best = list(ks)[int(np.argmax(sil))]
etq = KMeans(k_best, n_init=20, random_state=0).fit_predict(Z)
grupos = pd.Series(etq, index=perfil.index, name="cluster")
grupos.to_csv(DIR_RES / "clusters_modelos.csv")
print(f"\nMejor k por silueta = {k_best} ({max(sil):.2f}); grupos:\n", grupos.sort_values())

# --------------------------------------------------------------------------- #
# 6. Gráficas (16:9)
# --------------------------------------------------------------------------- #
# N1: error (RMSE y MAPE) con Naive resaltado
fig, ax = plt.subplots(1, 2, figsize=(13.33, 7.5))
for a, col, tit in zip(ax, ["MAPE", "RMSE"], ["MAPE (%)", "RMSE (miles de millones)"]):
    v = reg[col][::-1]
    a.barh(v.index, v.values, color=[COL[m] for m in v.index])
    for i, x in enumerate(v.values):
        a.text(x, i, f" {x:.2f}", va="center", fontsize=12)
    a.set_title(tit, fontsize=18)
    a.grid(axis="y", visible=False)
fig.suptitle("Naive tiene el menor error en MAPE y RMSE", fontsize=24, fontweight="bold")
guardar(fig, "N1_error_naive_ranking")

# N2: precisión vs tiempo de entrenamiento
fig, ax = plt.subplots()
for m in reg.index:
    ax.scatter(reg.loc[m, "tiempo_ms"], reg.loc[m, "MAPE"], s=260, color=COL[m], zorder=3)
    ax.annotate(m, (reg.loc[m, "tiempo_ms"], reg.loc[m, "MAPE"]), xytext=(8, 6),
                textcoords="offset points", fontsize=12)
ax.set_xscale("log")
ax.set_xlabel("Tiempo de ajuste + pronóstico por fold (ms, escala log)")
ax.set_ylabel("MAPE (%)")
ax.set_title("Naive: el más preciso y el más rápido")
guardar(fig, "N2_precision_vs_tiempo")

# N3: matrices de confusión
sel = [m for m in ["Naive", "SARIMA", "SARIMAX", "ETS"] if m in cls.index]
fig, axs = plt.subplots(1, len(sel), figsize=(13.33, 7.5))
for a, m in zip(np.atleast_1d(axs), sel):
    cm = np.array([[cls.loc[m, "TN"], cls.loc[m, "FP"]], [cls.loc[m, "FN"], cls.loc[m, "TP"]]], dtype=int)
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=26, fontweight="bold",
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks([0, 1], ["No sube", "Sube"])
    a.set_yticks([0, 1], ["No sube", "Sube"])
    a.set_xlabel("Predicho")
    a.set_ylabel("Real")
    a.set_title(m, fontsize=18, color=COL[m])
    a.grid(False)
fig.suptitle("Matrices de confusión: dirección del cambio mensual", fontsize=22, fontweight="bold")
guardar(fig, "N3_matrices_confusion")

# N4: curvas ROC
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], "--", color="black", lw=1.2, label="Azar (AUC 0.50)")
for m in orden_modelos:
    g = C[C.modelo == m]
    if g.score.nunique() > 1:
        fpr, tpr, _ = roc_curve(g.y_real, g.score)
        ax.plot(fpr, tpr, color=COL[m], lw=3.2 if m in ("SARIMA", "SARIMAX") else 1.6,
                label=f"{m} (AUC {cls.loc[m, 'AUC']:.2f})", alpha=.9)
ax.plot([], [], color=ROJO, lw=3, label="Naive (AUC 0.50: cambio pronosticado = 0)")
ax.set_xlabel("1 − Especificidad (falsos positivos)")
ax.set_ylabel("Sensibilidad (verdaderos positivos)")
ax.set_title("Curvas ROC: ¿acierta quién sube?")
ax.legend(loc="lower right", fontsize=10)
guardar(fig, "N4_curvas_roc")

# N5: tabla de métricas de clasificación
cols = ["Exactitud", "Precisión", "Sensibilidad", "Especificidad", "F1", "AUC"]
fig, ax = plt.subplots()
im = ax.imshow(cls[cols].astype(float).values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(cols)), cols)
ax.set_yticks(range(len(cls)), cls.index)
for i in range(len(cls)):
    for j, c in enumerate(cols):
        ax.text(j, i, f"{cls.iloc[i][c]:.2f}", ha="center", va="center", fontsize=13)
ax.grid(False)
ax.set_title("Métricas de clasificación (dirección del cambio)")
guardar(fig, "N5_metricas_clasificacion")

# N6: sesgo por horizonte
fig, ax = plt.subplots()
for m, c, lw in [("Naive", ROJO, 4), ("SARIMA", AZUL, 3), ("SARIMAX", NARANJA, 3), ("ETS", MORADO, 2)]:
    s = R[R.modelo == m].groupby("h")["err_pct"].mean()
    ax.plot(s.index, s.values, "-o", color=c, lw=lw, label=m)
ax.axhline(0, color="black", lw=1)
ax.set_xlabel("Horizonte (meses)")
ax.set_ylabel("Error medio con signo (%)  [>0 sobreestima]")
ax.set_title("Sesgo: SARIMA(X) sobreestima por la deriva")
ax.legend()
guardar(fig, "N6_sesgo_por_horizonte")

# N7: deriva pronosticada vs real por fold
fig, ax = plt.subplots()
d = D[D.modelo == "SARIMA"]
ax.bar(d.fold - 0.2, d.crec_pronosticado, 0.4, color=AZUL, label="Crecimiento 12m pronosticado (SARIMA)")
ax.bar(d.fold + 0.2, d.crec_real, 0.4, color=GRIS, label="Crecimiento 12m real")
ax.axhline(0, color="black", lw=1)
ax.set_xticks(d.fold, [f"{o:%Y-%m}" for o in R.groupby("fold")["origen"].first()], rotation=30)
ax.set_xlabel("Fin del entrenamiento")
ax.set_ylabel("Crecimiento a 12 meses (%)")
ax.set_title("La deriva aprendida no refleja el crecimiento futuro")
ax.legend()
guardar(fig, "N7_deriva_vs_real")

# N8: contrafactual sin deriva
fig, ax = plt.subplots()
v = contra.mean().sort_values()
colores = [ROJO if "Naive" in k else VERDE if "sin" in k else AZUL for k in v.index]
ax.bar(v.index, v.values, color=colores)
for i, x in enumerate(v.values):
    ax.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=13)
ax.set_ylabel("MAPE (%)")
ax.set_title("Prueba: quitar la deriva acerca SARIMA(X) a Naive")
plt.setp(ax.get_xticklabels(), rotation=15)
guardar(fig, "N8_contrafactual_sin_deriva")

# N9: codo y silueta
fig, ax = plt.subplots(1, 2, figsize=(13.33, 7.5))
ax[0].plot(list(ks), inercia, "-o", color=AZUL)
ax[0].set_title("Curva de codo", fontsize=18)
ax[0].set_xlabel("k")
ax[0].set_ylabel("Inercia")
ax[1].bar(list(ks), sil, color=[VERDE if k == k_best else GRIS for k in ks])
ax[1].set_title("Silueta promedio", fontsize=18)
ax[1].set_xlabel("k")
fig.suptitle("Agrupamiento de modelos por perfil de error", fontsize=22, fontweight="bold")
guardar(fig, "N9_codo_silueta")

# N10: clusters en 2D (PCA)
from sklearn.decomposition import PCA
P = PCA(2).fit_transform(Z)
fig, ax = plt.subplots()
paleta = [AZUL, NARANJA, VERDE, MORADO, GRIS, ROJO]
for i, m in enumerate(perfil.index):
    ax.scatter(P[i, 0], P[i, 1], s=300, color=paleta[etq[i] % 6], zorder=3)
    ax.annotate(m, (P[i, 0], P[i, 1]), xytext=(8, 6), textcoords="offset points", fontsize=12)
ax.set_xlabel("Componente 1")
ax.set_ylabel("Componente 2")
ax.set_title(f"Grupos de modelos (k={k_best}, silueta {max(sil):.2f})")
guardar(fig, "N10_clusters_modelos")

# N11: comparación global de todos los modelos (color = ranking por columna, verde = mejor)
cols_g = {"MAPE": ("MAPE", True), "RMSE": ("RMSE", True), "MAE": ("MAE", True),
          "|Sesgo| %": ("sesgo_abs", True), "Tiempo (ms)": ("tiempo_ms", True),
          "Exactitud": ("Exactitud", False), "F1": ("F1", False), "AUC": ("AUC", False)}
G = pd.DataFrame({"MAPE": reg["MAPE"], "RMSE": reg["RMSE"], "MAE": reg["MAE"],
                  "sesgo_abs": reg["sesgo_pct"].abs(), "tiempo_ms": reg["tiempo_ms"],
                  "Exactitud": cls["Exactitud"].astype(float), "F1": cls["F1"].astype(float),
                  "AUC": cls["AUC"].astype(float)})
rank = pd.DataFrame({k: G[c].rank(ascending=asc, method="min") for k, (c, asc) in cols_g.items()})
fig, ax = plt.subplots()
ax.imshow(rank.values, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(cols_g)), list(cols_g))
ax.set_yticks(range(len(G)), G.index)
for i in range(len(G)):
    for j, (k, (c, _)) in enumerate(cols_g.items()):
        v = G.iloc[i][c]
        ax.text(j, i, f"{v:,.0f}" if c == "tiempo_ms" and v >= 10 else f"{v:.2f}",
                ha="center", va="center", fontsize=12)
ax.grid(False)
ax.xaxis.tick_top()
ax.set_title("Comparación de todos los modelos (verde = mejor de la columna)", pad=40, fontsize=20)
guardar(fig, "N11_comparacion_global")

print(f"\nListo. Gráficas en {DIR_FIG} | Resultados en {DIR_RES}")
