"""
¿Puede SARIMAX ser el modelo final? Cuatro pruebas pre-definidas
=================================================================
1. Simplificar las exógenas a la dummy de diciembre.
2. Probar variables más informativas: empleo IMSS (asegurados) y ventas minoristas (ingresos_menudeo).
3. Comparar todos los modelos en dos ventanas de muestra: desde 2005 y desde 2015.
4. Prueba de Diebold-Mariano (HLN) de cada SARIMAX contra SARIMA, ETS y Naive.

Criterio de confirmación (fijado ANTES de ver resultados), por ventana:
  SARIMAX se confirma como modelo final solo si una variante DESPLEGABLE (que use solo
  información conocida al pronosticar) cumple las tres condiciones:
    a) menor MAPE entre todos los modelos desplegables,
    b) menor RMSE entre todos los modelos desplegables,
    c) Diebold-Mariano (pérdida |error %|) con p < 0.10 a su favor frente a SARIMA y a ETS.
  Si cumple a) y b) pero no c): "ventaja no significativa". En otro caso: "no confirmado".

Variables informativas y el horizonte de 12 meses:
  IMSS y ventas minoristas NO se conocen a futuro. Para pronosticar 12 meses se usan con
  rezago de 12 meses (desplegable). Se agrega una variante "oráculo" con el valor del mismo mes
  (no desplegable) solo como cota superior: ¿ayudarían si se conocieran?

Validación: rolling-origin, 9 orígenes cada 6 meses (último entrenamiento: 2021-06 ... 2025-06),
horizonte 12, ventana expansiva; mismos meses de prueba para todos los modelos.
Uso: python sarimax_mejoras.py      (corre las ventanas 2005 y 2015)
"""
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DIR_FIG = BASE / "graficas_sarimax_mejoras"
DIR_RES = BASE / "resultados_sarimax_mejoras"
DIR_FIG.mkdir(exist_ok=True)
DIR_RES.mkdir(exist_ok=True)
VENTANAS = [a for a in (sys.argv[1:] or ["2005", "2015"])]
H, S, PASO, N_FOLDS = 12, 12, 6, 9

AZUL, NARANJA, GRIS, ROJO, VERDE, MORADO = "#1F4E79", "#E07B00", "#7F7F7F", "#C00000", "#2E8B57", "#7B3FA0"
plt.rcParams.update({
    "figure.figsize": (13.33, 7.5), "figure.dpi": 100, "savefig.dpi": 150, "font.size": 13,
    "axes.titlesize": 20, "axes.titleweight": "bold", "axes.labelsize": 14, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2.2,
})
miles_mm = plt.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}")


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{nombre}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Datos y variables exógenas candidatas (todas calculadas sobre la serie completa)
# --------------------------------------------------------------------------- #
df = pd.read_excel(BASE / "datos_limpios_promedio.xlsx", sheet_name="panel_mensual",
                   parse_dates=["fecha"]).set_index("fecha").sort_index()
df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp("M")
df.index.freq = "ME"
ly = np.log(df["vista_publico"].astype(float))     # log: errores ~ porcentajes
N = len(df)
origenes = [N - H - PASO * k for k in range(N_FOLDS)][::-1]   # posición donde termina cada entrenamiento

EX = pd.DataFrame(index=df.index)
EX["diciembre"] = (df.index.month == 12).astype(float)
EX["dias_laborales"] = [np.busday_count(f.to_period("M").start_time.date(),
                                        (f.to_period("M") + 1).start_time.date()) for f in df.index]
EX["tiie_l12"] = df["tiie28"].shift(12)
EX["infl_l12"] = df["inpc_var_anual"].shift(12)
lim, lven = np.log(df["asegurados_imss"]), np.log(df["ingresos_menudeo"])
EX["imss_l12"], EX["ventas_l12"] = lim.shift(12), lven.shift(12)   # desplegables
EX["imss_0"], EX["ventas_0"] = lim, lven                           # oráculo (no desplegable)

# Especificaciones: nombre -> (exógenas, trend, desplegable)
SPECS = {
    "SARIMAX dic": (["diciembre"], "c", True),
    "SARIMAX dic sin deriva": (["diciembre"], "n", True),
    "SARIMAX dic+IMSS": (["diciembre", "imss_l12"], "c", True),
    "SARIMAX dic+IMSS+ventas": (["diciembre", "imss_l12", "ventas_l12"], "c", True),
    "SARIMAX 4 exóg. (original)": (["dias_laborales", "diciembre", "tiie_l12", "infl_l12"], "c", True),
    "SARIMAX oráculo IMSS+ventas": (["diciembre", "imss_0", "ventas_0"], "c", False),
}
REF_ORDEN = {"SARIMAX dic sin deriva": "SARIMAX dic"}   # reutiliza el orden para aislar el efecto de la deriva
BASICOS = ["Naive", "SARIMA", "SARIMA sin deriva", "ETS"]


def color(m):
    if m == "Naive":
        return ROJO
    if m.startswith("SARIMAX"):
        return "#9E9E9E" if "oráculo" in m else NARANJA
    if m.startswith("SARIMA"):
        return AZUL
    return MORADO


def ajustar(y, X, orden, estac, trend):
    return SARIMAX(y, exog=X, order=orden, seasonal_order=estac, trend=trend,
                   enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=300)


def tramo(cols, inicio, fin):
    """Posiciones de entrenamiento [s, fin): desde el inicio de la ventana o la primera fila completa."""
    s = df.index.searchsorted(pd.Timestamp(f"{inicio}-01-01"))
    if cols:
        s = max(s, EX[cols].notna().all(axis=1).values.argmax())
    return s


def buscar_orden(cols, inicio, trend):
    """Rejilla por AIC en el primer entrenamiento (d=1, D=0; mismos rangos que en el modelo principal)."""
    s = tramo(cols, inicio, origenes[0])
    y0 = ly.iloc[s:origenes[0]]
    X0 = EX[cols].iloc[s:origenes[0]] if cols else None
    if X0 is not None:
        X0 = (X0 - X0.mean()) / X0.std()
    mejor, aic_min = None, np.inf
    for p, q, P, Q in itertools.product(range(3), range(3), range(2), range(2)):
        try:
            m = ajustar(y0, X0, (p, 1, q), (P, 0, Q, S), trend)
            if m.aic < aic_min:
                mejor, aic_min = ((p, 1, q), (P, 0, Q, S)), m.aic
        except Exception:
            continue
    return mejor


def pronosticar(nombre, o, inicio, ordenes):
    """Pronóstico de H pasos (en log) con entrenamiento hasta la posición o."""
    if nombre == "Naive":
        return np.repeat(ly.iloc[o - 1], H)
    if nombre == "ETS":
        s = tramo([], inicio, o)
        return ETSModel(ly.iloc[s:o], error="add", trend="add", damped_trend=True, seasonal="add",
                        seasonal_periods=S).fit(disp=False).forecast(H).values
    if nombre in ("SARIMA", "SARIMA sin deriva"):
        s = tramo([], inicio, o)
        orden, estac = ordenes["SARIMA"]
        m = ajustar(ly.iloc[s:o], None, orden, estac, "c" if nombre == "SARIMA" else "n")
        return m.forecast(H).values
    cols, trend, _ = SPECS[nombre]
    s = tramo(cols, inicio, o)
    Xtr, Xte = EX[cols].iloc[s:o], EX[cols].iloc[o:o + H]
    mu, sd = Xtr.mean(), Xtr.std()                 # estandarizar solo con el entrenamiento (sin fuga)
    orden, estac = ordenes[REF_ORDEN.get(nombre, nombre)]
    m = ajustar(ly.iloc[s:o], (Xtr - mu) / sd, orden, estac, trend)
    return m.forecast(H, exog=(Xte - mu) / sd).values


def dm_hln(d, h=H):
    """Diebold-Mariano con corrección Harvey-Leybourne-Newbold; varianza de Bartlett (siempre >= 0)."""
    d = np.asarray(d, float)
    T, dbar = len(d), d.mean()
    var = np.var(d)
    for k in range(1, h):
        var += 2 * (1 - k / h) * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    est = dbar / np.sqrt(max(var, 1e-12) / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return est, 2 * (1 - stats.t.cdf(abs(est), T - 1))


def analizar(inicio):
    print(f"\n{'=' * 70}\nVENTANA DESDE {inicio}\n{'=' * 70}")
    # ---- Selección de órdenes por AIC (una vez por especificación) ----
    ordenes = {"SARIMA": buscar_orden([], inicio, "c")}
    print("Orden SARIMA:", ordenes["SARIMA"])
    for nom, (cols, trend, _) in SPECS.items():
        if nom in REF_ORDEN:
            continue
        ordenes[nom] = buscar_orden(cols, inicio, trend)
        print(f"Orden {nom}: {ordenes[nom]}")
    modelos = BASICOS + list(SPECS)

    # ---- Rolling-origin ----
    filas = []
    for k, o in enumerate(origenes):
        for nom in modelos:
            try:
                pr = pronosticar(nom, o, inicio, ordenes)
            except Exception as e:
                print(f"  fold {k} {nom}: falló ({e})")
                continue
            for h in range(H):
                filas.append({"ventana": inicio, "modelo": nom, "fold": k, "origen": ly.index[o - 1],
                              "h": h + 1, "fecha": ly.index[o + h], "real": np.exp(ly.iloc[o + h]),
                              "pred": np.exp(pr[h])})
        print(f"  fold {k + 1}/{N_FOLDS} listo (entrena hasta {ly.index[o - 1]:%Y-%m})")
    R = pd.DataFrame(filas)
    R["err"] = R["pred"] - R["real"]
    R["err_pct"] = R["err"] / R["real"] * 100
    R["ape"] = R["err_pct"].abs()

    # ---- Métricas ----
    met = R.groupby("modelo").agg(MAPE=("ape", "mean"), MAE=("err", lambda e: e.abs().mean() / 1e3),
                                  RMSE=("err", lambda e: np.sqrt((e ** 2).mean()) / 1e3),
                                  sesgo_pct=("err_pct", "mean"))
    met["despliegable"] = [SPECS[m][2] if m in SPECS else True for m in met.index]
    met = met.sort_values("MAPE")
    mf = R.groupby(["modelo", "fold"])["ape"].mean().unstack(0)

    # ---- Diebold-Mariano: cada SARIMAX vs SARIMA, ETS y Naive ----
    dm_filas = []
    for v in SPECS:
        ev = R[R.modelo == v].sort_values(["fold", "h"]).reset_index(drop=True)
        for ref in ["SARIMA", "ETS", "Naive"]:
            er = R[R.modelo == ref].sort_values(["fold", "h"]).reset_index(drop=True)
            for perdida, f in [("abs", np.abs), ("sq", np.square)]:
                d = f(ev["err_pct"].values) - f(er["err_pct"].values)   # <0: la variante es mejor
                est, p = dm_hln(d)
                dfold = (pd.Series(f(ev["err_pct"].values)).groupby(ev["fold"]).mean()
                         - pd.Series(f(er["err_pct"].values)).groupby(er["fold"]).mean())
                p_t = stats.ttest_1samp(dfold, 0).pvalue          # prueba por fold (n=9), más conservadora
                dm_filas.append({"ventana": inicio, "modelo": v, "contra": ref, "perdida": perdida,
                                 "dif_media": d.mean(), "p_DM": p, "p_t_folds": p_t,
                                 "folds_mejores": int((dfold < 0).sum()),
                                 "favorece": "SARIMAX" if d.mean() < 0 else ref})
    DM = pd.DataFrame(dm_filas)

    # ---- Veredicto con el criterio pre-definido ----
    desp = met[met.despliegable]
    var_desp = [v for v in SPECS if SPECS[v][2]]
    mejor_var = met.loc[var_desp].MAPE.idxmin()
    a = desp.MAPE.idxmin() == mejor_var
    b = desp.RMSE.idxmin() == mejor_var
    sub = DM[(DM.modelo == mejor_var) & (DM.perdida == "abs")].set_index("contra")
    c = all(sub.loc[r, "dif_media"] < 0 and sub.loc[r, "p_DM"] < 0.10 for r in ["SARIMA", "ETS"])
    veredicto = ("CONFIRMADO" if (a and b and c) else
                 "VENTAJA NO SIGNIFICATIVA" if (a and b) else "NO CONFIRMADO")
    print(f"\nMejor variante SARIMAX desplegable: {mejor_var}")
    print(f"  a) menor MAPE: {a} | b) menor RMSE: {b} | c) DM p<0.10 vs SARIMA y ETS: {c}")
    print(f"  VEREDICTO ventana {inicio}: {veredicto}")

    # ---- Coeficientes con la muestra completa (¿son significativas las exógenas?) ----
    coefs = []
    for nom, (cols, trend, _) in SPECS.items():
        s = tramo(cols, inicio, N)
        Xf = EX[cols].iloc[s:]
        orden, estac = ordenes[REF_ORDEN.get(nom, nom)]
        m = ajustar(ly.iloc[s:], (Xf - Xf.mean()) / Xf.std(), orden, estac, trend)
        for c_ in cols:
            coefs.append({"ventana": inicio, "modelo": nom, "variable": c_, "coef": m.params[c_],
                          "p_valor": m.pvalues[c_]})
    coefs = pd.DataFrame(coefs)

    met.round(3).to_csv(DIR_RES / f"metricas_{inicio}.csv")
    DM.round(4).to_csv(DIR_RES / f"diebold_mariano_{inicio}.csv", index=False)
    coefs.round(4).to_csv(DIR_RES / f"coeficientes_exogenas_{inicio}.csv", index=False)
    mf.round(3).to_csv(DIR_RES / f"mape_por_fold_{inicio}.csv")
    pd.Series({k: str(v) for k, v in ordenes.items()}).to_csv(DIR_RES / f"ordenes_{inicio}.csv")
    R.to_csv(DIR_RES / f"pronosticos_{inicio}.csv", index=False)
    print("\n", met.round(2))
    print("\nDM (pérdida |error %|):\n", DM[DM.perdida == "abs"][["modelo", "contra", "dif_media", "p_DM",
                                                                  "p_t_folds", "folds_mejores"]].round(3).to_string())
    print("\nCoeficientes exógenas:\n", coefs.round(4).to_string())
    return dict(R=R, met=met, mf=mf, DM=DM, veredicto=veredicto, mejor_var=mejor_var)


resultados = {v: analizar(v) for v in VENTANAS}

# --------------------------------------------------------------------------- #
# Gráficas (16:9)
# --------------------------------------------------------------------------- #
# M1: ranking por MAPE (con RMSE) en cada ventana
fig, axs = plt.subplots(1, len(VENTANAS), figsize=(13.33, 7.5))
for ax, v in zip(np.atleast_1d(axs), VENTANAS):
    met = resultados[v]["met"][::-1]
    ax.barh(met.index, met.MAPE, color=[color(m) for m in met.index],
            hatch=["//" if not d else "" for d in met.despliegable])
    for i, (m, r) in enumerate(met.iterrows()):
        ax.text(r.MAPE, i, f" {r.MAPE:.2f}% | RMSE {r.RMSE:.1f}", va="center", fontsize=10)
    ax.set_xlim(0, met.MAPE.max() * 1.45)
    ax.set_title(f"Desde {v}\n{resultados[v]['veredicto']}", fontsize=15)
    ax.set_xlabel("MAPE (%)")
    ax.grid(axis="y", visible=False)
fig.suptitle("¿Gana algún SARIMAX? Naranja = SARIMAX, gris rayado = oráculo (no desplegable)",
             fontsize=18, fontweight="bold")
guardar(fig, "M1_ranking_ventanas")

# M2: diferencia de MAPE y p-valor de DM de cada SARIMAX vs SARIMA, ETS y Naive
fig, axs = plt.subplots(1, len(VENTANAS), figsize=(13.33, 7.5))
for ax, v in zip(np.atleast_1d(axs), VENTANAS):
    D = resultados[v]["DM"]
    D = D[D.perdida == "abs"]
    M = D.pivot(index="modelo", columns="contra", values="dif_media").loc[list(SPECS), ["SARIMA", "ETS", "Naive"]]
    P = D.pivot(index="modelo", columns="contra", values="p_DM").loc[list(SPECS), ["SARIMA", "ETS", "Naive"]]
    ax.imshow(-M.values, cmap="RdYlGn", aspect="auto", vmin=-3, vmax=3)
    ax.set_xticks(range(3), M.columns)
    ax.set_yticks(range(len(M)), M.index, fontsize=10)
    for i in range(len(M)):
        for j in range(3):
            ax.text(j, i, f"{M.iloc[i, j]:+.2f}\np={P.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if P.iloc[i, j] < 0.10 else "normal")
    ax.grid(False)
    ax.set_title(f"Desde {v}", fontsize=15)
fig.suptitle("Diebold-Mariano: dif. de |error %| (verde = SARIMAX mejor), negritas p<0.10",
             fontsize=17, fontweight="bold")
guardar(fig, "M2_diebold_mariano")

# M3: MAPE por fold
fig, axs = plt.subplots(1, len(VENTANAS), figsize=(13.33, 7.5), sharey=True)
for ax, v in zip(np.atleast_1d(axs), VENTANAS):
    mf = resultados[v]["mf"]
    for m in ["Naive", "SARIMA", "ETS", "SARIMAX dic", resultados[v]["mejor_var"]]:
        ax.plot(range(1, N_FOLDS + 1), mf[m].values, "-o", color=color(m), label=m,
                lw=3.5 if m.startswith("SARIMAX") else 2)
    ax.set_xlabel("Fold (origen 2021-06 → 2025-06)")
    ax.set_title(f"Desde {v}", fontsize=15)
    ax.legend()
np.atleast_1d(axs)[0].set_ylabel("MAPE del fold (%)")
fig.suptitle("Estabilidad por fold", fontsize=20, fontweight="bold")
guardar(fig, "M3_mape_por_fold")

# M4: pronósticos del último fold
fig, axs = plt.subplots(1, len(VENTANAS), figsize=(13.33, 7.5), sharey=True)
hist = np.exp(ly.iloc[-60:])
for ax, v in zip(np.atleast_1d(axs), VENTANAS):
    R = resultados[v]["R"]
    ult = R[R.fold == N_FOLDS - 1]
    ax.plot(hist.index, hist, color="k", lw=2.5, label="Real")
    for m in ["Naive", "SARIMA", "ETS", "SARIMAX dic", "SARIMAX dic+IMSS+ventas"]:
        s = ult[ult.modelo == m].set_index("fecha")["pred"]
        ax.plot(s.index, s, color=color(m), ls="-" if m == "Naive" else "--",
                label=f"{m} ({resultados[v]['met'].loc[m, 'MAPE']:.1f}%)")
    ax.yaxis.set_major_formatter(miles_mm)
    ax.set_title(f"Desde {v}", fontsize=15)
    ax.legend(loc="upper left", fontsize=9)
np.atleast_1d(axs)[0].set_ylabel("Miles de millones de pesos")
fig.suptitle("Último fold: pronóstico a 12 meses", fontsize=20, fontweight="bold")
guardar(fig, "M4_ultimo_fold")

print("\nRESUMEN DE VEREDICTOS:")
for v in VENTANAS:
    print(f"  Desde {v}: {resultados[v]['veredicto']} (mejor variante: {resultados[v]['mejor_var']})")
print(f"Listo. Gráficas en {DIR_FIG} | Resultados en {DIR_RES}")
