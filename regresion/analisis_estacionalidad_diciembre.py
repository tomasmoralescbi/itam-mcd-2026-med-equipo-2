"""
¿Por qué los depósitos a la vista (vista_publico) suben en diciembre y caen en enero?

Metodología (estándar en análisis de estacionalidad):
    1. Cuantificar el patrón: Δlog mensual por mes, efecto dic/ene por año, event-study
       (Nov = 100) para verificar que el pico es transitorio (se revierte).
    2. Perfil estacional de las variables candidatas: ¿cuáles tienen su propio pico/valle
       en diciembre? (z-score de la variación media por mes).
    3. Atribución con regresión: dy_t = a + b_dic*Dic + b_ene*Ene + g*x_t + e_t
       (errores HAC). Qué fracción del efecto diciembre "absorbe" cada variable
       (análisis de mediación) y cuánto queda sin explicar al combinarlas.
    4. Importancia por permutación con Random Forest (validación temporal): qué
       variables ayudan a predecir la variación mensual sin conocer el mes.
    5. Dispersión de la variación de y vs. la variación de las variables clave.

Nota importante: el panel NO incluye el pago de aguinaldos (prestación legal que debe
pagarse antes del 20-dic, Art. 87 LFT) ni nómina/primas vacacionales. Esa es la hipótesis
causal principal; aquí se comprueba con variables proxy (consumo, empleo formal,
precios, tasas). Las asociaciones no son causalidad estricta.

Salidas: ./graficas_diciembre (PNG 16:9) y ./resultados (CSV).
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin GUI: evita errores de Tk al guardar PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
# Uso: python analisis_estacionalidad_diciembre.py [AAAA]  (año de inicio; por defecto 2010)
ANIO = sys.argv[1] if len(sys.argv) > 1 else "2010"
SUF = "" if ANIO == "2010" else f"_{ANIO}"  # sufijo para no pisar corridas previas
DIR_FIG = BASE / f"graficas_diciembre{SUF}"
DIR_RES = BASE / f"resultados{SUF}"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)

INICIO = f"{ANIO}-01-01"  # con 2005 la primera Δ excluye el salto de ene-2005
FIGSIZE = (13.33, 7.5)  # 16:9
AZUL, NARANJA, GRIS, ROJO, VERDE = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57"
plt.rcParams.update({
    "figure.figsize": FIGSIZE, "figure.dpi": 100, "savefig.dpi": 150, "font.size": 14,
    "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 15,
    "legend.fontsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2.2,
})
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Datos
# --------------------------------------------------------------------------- #
df = pd.read_excel(BASE / "datos_limpios_promedio.xlsx", sheet_name="panel_mensual",
                   parse_dates=["fecha"]).set_index("fecha").sort_index()
df = df.loc[INICIO:]

# Variable objetivo: variación mensual logarítmica (≈ % de cambio mensual)
dy = np.log(df["vista_publico"]).diff().rename("dy")

# Variables candidatas, agrupadas por hipótesis económica.
# tipo "log": Δlog (niveles positivos); tipo "dif": Δ simple (tasas ya en %).
CANDIDATAS = {
    "ingresos_menudeo": ("Consumo: ventas minoristas", "log"),
    "igae": ("Actividad económica (IGAE)", "log"),
    "confianza_consumidor": ("Confianza del consumidor", "dif"),
    "asegurados_imss": ("Empleo formal (IMSS)", "log"),
    "desocupacion_urbana": ("Desocupación urbana", "dif"),
    "inpc": ("Precios: INPC", "log"),
    "inpc_subyacente": ("Precios: subyacente", "log"),
    "tiie28": ("Tasa TIIE 28d", "dif"),
    "tasa_objetivo": ("Tasa objetivo Banxico", "dif"),
    "tc_fix": ("Tipo de cambio FIX", "log"),
    "ipc_bmv": ("Bolsa: IPC BMV", "log"),
    "dias_habiles": ("Días hábiles del mes", "dif"),
}
X = pd.DataFrame(index=df.index)
for c, (_, tipo) in CANDIDATAS.items():
    X[c] = np.log(df[c]).diff() if tipo == "log" else df[c].diff()
X = X.dropna(axis=1, thresh=int(.9 * len(X)))  # descarta variables con muchos faltantes
etq = {c: CANDIDATAS[c][0] for c in X.columns}

D = pd.concat([dy, X], axis=1).dropna()
D["mes"] = D.index.month
D["dic"] = (D.mes == 12) * 1.0
D["ene"] = (D.mes == 1) * 1.0
print(f"Muestra: {D.index.min():%Y-%m} a {D.index.max():%Y-%m} ({len(D)} meses)")

# --------------------------------------------------------------------------- #
# 2. Patrón de y: perfil mensual, efecto por año y event-study
# --------------------------------------------------------------------------- #
# 2.1 Variación media por mes con IC 95%
g = D.groupby("mes")["dy"].agg(["mean", "std", "count"])
g["ic"] = 1.96 * g["std"] / np.sqrt(g["count"])
fig, ax = plt.subplots()
cols = [NARANJA if m == 12 else (ROJO if m == 1 else AZUL) for m in g.index]
ax.bar(MESES, g["mean"] * 100, yerr=g["ic"] * 100, color=cols, capsize=5)
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("Variación mensual promedio (%)")
ax.set_title(f"Diciembre: +{g.loc[12, 'mean'] * 100:.1f}%  |  Enero: {g.loc[1, 'mean'] * 100:.1f}%")
guardar(fig, "D1_variacion_por_mes")

# 2.2 Efecto dic y ene año con año: el pico se revierte (suma ≈ 0) y se atenúa
dic_y = D[D.mes == 12]["dy"].rename(lambda f: f.year)
ene_y = D[D.mes == 1]["dy"].rename(lambda f: f.year - 1)  # enero se alinea con el diciembre previo
tab = pd.concat([dic_y.rename("dic"), ene_y.rename("ene_siguiente")], axis=1).dropna() * 100
tab["neto"] = tab["dic"] + tab["ene_siguiente"]
tab.round(2).to_csv(DIR_RES / "efecto_dic_ene_por_anio.csv")
fig, ax = plt.subplots()
w = .38
x = np.arange(len(tab))
ax.bar(x - w / 2, tab["dic"], w, color=NARANJA, label="Diciembre")
ax.bar(x + w / 2, tab["ene_siguiente"], w, color=ROJO, label="Enero siguiente")
ax.plot(x, tab["neto"], color="k", marker="o", label="Efecto neto (dic + ene)")
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(x, [f"{a}" for a in tab.index], rotation=45)
ax.set_ylabel("Variación mensual (%)")
ax.set_title("El pico de diciembre se revierte en enero")
ax.legend(loc="upper right")
guardar(fig, "D2_dic_ene_por_anio")
print(f"Reversión promedio de enero: {-tab['ene_siguiente'].sum() / tab['dic'].sum() * 100:.0f}% del salto de diciembre")

# 2.3 Event-study: nivel indexado (nov = 100) de nov a mar, cada ciclo y promedio
niv = df["vista_publico"]
ciclos = {}
for a in range(df.index.year.min(), df.index.year.max()):
    idx = pd.date_range(f"{a}-11-30", periods=5, freq="ME")  # nov, dic, ene, feb, mar
    if idx[-1] <= niv.index[-1] and all(i in niv.index for i in idx):
        ciclos[a] = niv.loc[idx].values / niv.loc[idx[0]] * 100
ev = pd.DataFrame(ciclos, index=["Nov", "Dic", "Ene", "Feb", "Mar"])
fig, ax = plt.subplots()
ax.plot(ev, color=GRIS, alpha=.35, lw=1.5)
ax.plot(ev.mean(axis=1), color=NARANJA, lw=4, marker="o", ms=10, label="Promedio de ciclos")
ax.axhline(100, color="k", lw=.8, ls=":")
ax.set_ylabel("Nivel (nov = 100)")
ax.set_title("Event-study: el pico es transitorio, no cambia la tendencia")
ax.legend(loc="upper right")
guardar(fig, "D3_event_study")

# --------------------------------------------------------------------------- #
# 3. Perfil estacional de las variables: ¿quién también "se mueve" en diciembre?
# --------------------------------------------------------------------------- #
# Se estandariza cada variable (z-score) y se promedia por mes. Un valor alto en
# diciembre significa que esa variable también tiene su pico en ese mes.
Z = (D[X.columns] - D[X.columns].mean()) / D[X.columns].std()
Z["dy"] = (D["dy"] - D["dy"].mean()) / D["dy"].std()
perfil = Z.groupby(D["mes"]).mean().T
# Orden: se coloca y arriba y el resto por correlación del perfil con el de y
sim = perfil.drop(index="dy").corrwith(perfil.loc["dy"], axis=1)
orden = ["dy"] + sim.sort_values(ascending=False).index.tolist()
perfil = perfil.loc[orden]
perfil.index = ["VISTA PÚBLICO (y)"] + [etq[c] for c in orden[1:]]
fig, ax = plt.subplots()
im = ax.imshow(perfil.values, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
ax.set_xticks(range(12), MESES)
ax.set_yticks(range(len(perfil)), perfil.index)
ax.grid(False)
for i in range(perfil.shape[0]):
    for j in range(12):
        ax.text(j, i, f"{perfil.values[i, j]:.1f}", ha="center", va="center", fontsize=9,
                color="white" if abs(perfil.values[i, j]) > 1 else "k")
ax.add_patch(plt.Rectangle((10.5, -.5), 1, perfil.shape[0], fill=False, ec="k", lw=3))
fig.colorbar(im, ax=ax, label="z-score de la variación media")
ax.set_title("Perfil estacional: qué variables se mueven como y en diciembre")
guardar(fig, "D4_perfil_estacional_variables")
sim.rename(index=etq).sort_values(ascending=False).round(2).to_csv(
    DIR_RES / "similitud_perfil_estacional.csv", header=["corr_perfil_con_y"])

# --------------------------------------------------------------------------- #
# 4. Atribución con regresión (mediación) con errores HAC
# --------------------------------------------------------------------------- #
hac = dict(cov_type="HAC", cov_kwds={"maxlags": 3})
base = smf.ols("dy ~ dic + ene", D).fit(**hac)
b_dic0, b_ene0 = base.params["dic"], base.params["ene"]
print(f"\nEfecto base: dic={b_dic0 * 100:.2f}%  ene={b_ene0 * 100:.2f}%  R2={base.rsquared:.2f}")

filas = []
for c in X.columns:
    m = smf.ols(f"dy ~ dic + ene + {c}", D).fit(**hac)
    filas.append({"variable": etq[c], "coef_x": m.params[c], "p_x": m.pvalues[c],
                  "dic_con_control": m.params["dic"],
                  "pct_dic_explicado": (1 - m.params["dic"] / b_dic0) * 100,
                  "pct_ene_explicado": (1 - m.params["ene"] / b_ene0) * 100,
                  "R2": m.rsquared})
med = pd.DataFrame(filas).sort_values("pct_dic_explicado", ascending=False)
med.round(4).to_csv(DIR_RES / "mediacion_efecto_diciembre.csv", index=False)

# Modelo combinado con 3 variables de sustento económico (empleo, consumo, precios),
# fijadas a priori y no por p-valor, para ver cuánto del efecto queda sin explicar.
sig = [c for c in ["asegurados_imss", "ingresos_menudeo", "inpc_subyacente"] if c in X.columns]
comb = smf.ols("dy ~ dic + ene + " + " + ".join(sig), D).fit(**hac)
pct_comb = (1 - comb.params["dic"] / b_dic0) * 100
print(f"Variables del modelo combinado: {[etq[c] for c in sig]}")
print(f"Modelo combinado: explica {pct_comb:.0f}% del efecto dic | R2 {base.rsquared:.2f} -> {comb.rsquared:.2f}")

top = med.head(8).iloc[::-1]
fig, ax = plt.subplots()
colores = [VERDE if p < .05 else GRIS for p in top["p_x"]]
ax.barh(top["variable"], top["pct_dic_explicado"], color=colores)
ax.barh(["COMBINADO (empleo+consumo+precios)"], [pct_comb], color=NARANJA)
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("% del salto de diciembre que la variable absorbe")
ax.set_title("Qué variables explican el efecto diciembre")
ax.text(.99, .03, "Verde: coeficiente significativo (p<0.05)", transform=ax.transAxes,
        ha="right", color=VERDE, fontsize=13)
guardar(fig, "D5_atribucion_efecto_diciembre")

# Descomposición: efecto diciembre explicado vs. residual (barras apiladas dic y ene)
fig, ax = plt.subplots()
res_dic, res_ene = comb.params["dic"] * 100, comb.params["ene"] * 100
ax.bar(["Diciembre", "Enero"], [b_dic0 * 100 - res_dic, b_ene0 * 100 - res_ene], color=VERDE,
       label="Explicado por variables observadas")
ax.bar(["Diciembre", "Enero"], [res_dic, res_ene], bottom=[b_dic0 * 100 - res_dic, b_ene0 * 100 - res_ene],
       color=NARANJA, label="No explicado (aguinaldos/nómina, no observados)")
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("Efecto sobre la variación mensual (pp)")
ax.set_title("Descomposición del efecto estacional")
ax.legend(loc="lower left")
guardar(fig, "D6_descomposicion_efecto")

# --------------------------------------------------------------------------- #
# 5. Importancia por permutación (sin usar el mes como predictor)
# --------------------------------------------------------------------------- #
# Pregunta: ¿qué variables contienen información para predecir dy? Se valida con
# TimeSeriesSplit para respetar el orden temporal; importancia = caída del R2
# al barajar la variable en el bloque de prueba.
feats = list(X.columns)
imp = np.zeros(len(feats))
r2s = []
for tr, te in TimeSeriesSplit(n_splits=5).split(D):
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=0, n_jobs=1)
    rf.fit(D.iloc[tr][feats], D.iloc[tr]["dy"])
    r2s.append(rf.score(D.iloc[te][feats], D.iloc[te]["dy"]))
    pi = permutation_importance(rf, D.iloc[te][feats], D.iloc[te]["dy"], n_repeats=20,
                                random_state=0, scoring="r2")
    imp += pi.importances_mean / 5
imp = pd.Series(imp, index=[etq[c] for c in feats]).sort_values()
print(f"R2 medio RF (validación temporal): {np.mean(r2s):.2f}")
imp.round(4).to_csv(DIR_RES / "importancia_permutacion.csv", header=["importancia"])
fig, ax = plt.subplots()
ax.barh(imp.index, imp.values, color=[AZUL if v > 0 else GRIS for v in imp.values])
ax.set_xlabel("Caída del R² al permutar la variable")
ax.set_title("Importancia por permutación (Random Forest, validación temporal)")
guardar(fig, "D7_importancia_permutacion")

# --------------------------------------------------------------------------- #
# 6. Dispersión de las dos variables con mayor poder explicativo
# --------------------------------------------------------------------------- #
clave = med.head(2)["variable"].tolist()  # las 2 que más efecto dic absorben
inv = {v: k for k, v in etq.items()}
if clave:
    fig, axs = plt.subplots(1, len(clave), squeeze=False)
    for ax, nombre in zip(axs[0], clave):
        c = inv[nombre]
        otros = D[D.mes.isin([12, 1]) == False]
        ax.scatter(otros[c], otros["dy"] * 100, color=GRIS, alpha=.5, label="Otros meses")
        for m, col, lab in [(1, ROJO, "Enero"), (12, NARANJA, "Diciembre")]:
            s = D[D.mes == m]
            ax.scatter(s[c], s["dy"] * 100, color=col, s=90, edgecolor="k", label=lab, zorder=3)
        k = D[[c, "dy"]]
        pend = np.polyfit(k[c], k["dy"] * 100, 1)
        xs = np.linspace(k[c].min(), k[c].max(), 50)
        ax.plot(xs, np.polyval(pend, xs), color="k", ls="--")
        ax.set_xlabel(f"Variación de {nombre}")
        ax.set_ylabel("Variación mensual de vista público (%)")
        ax.set_title(nombre, fontsize=16)
    axs[0, 0].legend(loc="upper left")
    fig.suptitle("Diciembre y enero se separan del resto del año en ambas variables", fontsize=22,
                 fontweight="bold")
    guardar(fig, "D8_dispersion_variables_clave")

# 6.1 Series de y y variable clave por año-mes (superposición del ciclo estacional medio)
if clave:
    c = inv[clave[0]]
    perf = D.groupby("mes")[["dy", c]].mean()
    fig, ax = plt.subplots()
    ax.bar(MESES, perf["dy"] * 100, color=AZUL, alpha=.8, label="Vista público (Δ% mensual)")
    ax.set_ylabel("Vista público: Δ% mensual promedio", color=AZUL)
    ax2 = ax.twinx()
    ax2.plot(MESES, perf[c] * 100, color=NARANJA, marker="o", lw=3, label=clave[0])
    ax2.set_ylabel(f"{clave[0]}: Δ promedio", color=NARANJA)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Ciclo estacional: vista público vs. " + clave[0])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    guardar(fig, "D9_ciclo_estacional_comparado")

print(f"\nListo. Gráficas en {DIR_FIG}")
print(med.head(6).round(3).to_string(index=False))


