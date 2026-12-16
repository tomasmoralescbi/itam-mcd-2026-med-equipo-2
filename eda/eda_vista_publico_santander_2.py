# %% [markdown]
# # EDA univariado – Depósitos a la vista del público (MN) · Santander (040014)
#
# Alcance: una sola serie, "Importe | Del Público | Vista", tal como viene en el archivo del portafolio CNBV.
# Sin subproductos (cheques, cuenta corriente, etc.), sin Plazo y sin datos externos (INPC, población, etc.).
# Todo en términos nominales, millones de pesos, saldos a fin de mes.
#
#   1. Carga y validación (huecos, duplicados, ceros).
#   2. Transformaciones: y = log(Vista), Δy (m/m), Δ12y (a/a).
#   3. Saltos puntuales: z robusto sobre Δy desestacionalizada; AO (transitorio) vs LS (permanente).
#   4. Ajuste del cambio de nivel por fusión (ene-2005), detectado en la propia serie.
#   5. Estacionalidad: perfil mensual por época y STL robusta.
#   6. Tendencia local: pendiente móvil (HAC), HP y tendencia lineal por tramos (Bai–Perron vía programación dinámica).
#   7. Pruebas: ADF/KPSS, Zivot–Andrews, CUSUM recursivo, QLR (sup-Wald).
#   8. Volatilidad por régimen.
#   9. Dependencia y distribución del crecimiento (ACF/PACF, asimetría, colas).
#  10. Caídas en h meses por régimen.
#  11. Consenso de fechas de quiebre.
#
# Uso:  python eda_vista_publico_santander.py ruta/al/archivo.xlsx   (o por celdas "# %%" en VS Code/Jupyter)
# Requisitos: pip install pandas numpy scipy matplotlib statsmodels ruptures openpyxl

# %% 0. Configuración
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews, acf, pacf
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.stats.diagnostic import breaks_cusumolsresid, acorr_ljungbox
from statsmodels.tools.sm_exceptions import InterpolationWarning
#import ruptures as rpt

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", message=".*small bias is added.*")


RUTA_XLSX = Path("01. CaptacionMC_esp_BM_MN_N_2026-09-08 SANTANDER.xlsx")
print(RUTA_XLSX)
INSTITUCION = "(040014) SANTANDER"
COLUMNA = "Importe | Del Público | Vista"      # única serie que se analiza
OUT_DIR = Path("eda_vista_publico_output")

MIN_SEG = 24           # meses mínimos por régimen
MAX_QUIEBRES = 8       # máximo de quiebres a evaluar en la tendencia por tramos
UMBRAL_Z = 4.0         # |z robusto| para marcar un salto puntual
TOL_FECHAS = 6         # meses de tolerancia para agrupar fechas en la tabla de consenso
STL_SEASONAL = 7       # ventana corta: la amplitud de diciembre cambia mucho entre épocas

# Cambios de nivel por perímetro a neutralizar. Se identifican en la propia serie (sección 3):
# ene-2005 es un LS de +166% (z ≈ 38) que coincide con la fusión Santander Mexicano–Serfin.
AJUSTES_NIVEL = {"2005-01-31": "Fusión Santander Mexicano–Serfin"}

ERAS = [("1998", "2004"), ("2005", "2012"), ("2013", "2019"), ("2020", "2026")]
INICIO_REGIMEN_ACTUAL = "2005-02"   # submuestra posterior a la fusión para ACF/distribución

OUT_DIR.mkdir(parents=True, exist_ok=True)

PAL = dict(s1="#2a78d6", s2="#eb6834", s3="#1baf7a", s4="#eda100",
           ink="#0b0b0b", ink2="#52514e", muted="#8a8984", grid="#e6e5e0", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"], "savefig.facecolor": PAL["surface"],
    "axes.edgecolor": PAL["grid"], "axes.labelcolor": PAL["ink2"], "xtick.color": PAL["ink2"],
    "ytick.color": PAL["ink2"], "text.color": PAL["ink"], "axes.grid": True, "grid.color": PAL["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "lines.linewidth": 1.6, "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})
FIGURAS = []
fmt_anio = mdates.DateFormatter("%Y")


def guardar(fig, nombre):
    fig.savefig(OUT_DIR / f"{nombre}.png")
    FIGURAS.append(fig)


def marcar_eventos(ax, fechas, etiquetas=None, y_txt=0.98, separacion_meses=13):
    """Líneas verticales para eventos/quiebres; fechas cercanas comparten una etiqueta."""
    fechas = [pd.Timestamp(f) for f in fechas]
    for f in fechas:
        ax.axvline(f, color=PAL["ink2"], lw=0.8, ls=(0, (4, 3)), alpha=0.7, zorder=1)
    if etiquetas is None or not fechas:
        return
    grupos = [[0]]
    for i in range(1, len(fechas)):
        if (fechas[i] - fechas[grupos[-1][-1]]).days <= separacion_meses * 31:
            grupos[-1].append(i)
        else:
            grupos.append([i])
    for g in grupos:
        txt = etiquetas[g[0]] if len(g) == 1 else f"{etiquetas[g[0]]} … {etiquetas[g[-1]]}"
        ax.text(fechas[g[0]], y_txt, f" {txt}", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=PAL["ink2"], va="top", ha="left")


# %% 1. Carga y validación (solo la columna de Vista del público)
def leer_vista_publico(ruta: Path, institucion: str, columna: str) -> pd.Series:
    raw = pd.read_excel(ruta, header=None)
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
    df = raw.iloc[h1 + 1:].copy()
    df.columns = nombres
    df = df[df["Fecha"].notna()].copy()
    df["fecha"] = pd.to_datetime(df["Fecha"], dayfirst=True, errors="coerce")
    print("Claves de institución en el archivo:\n", df.groupby("Institución")["fecha"].agg(["count", "min", "max"]), "\n")
    assert columna in df.columns, f"No se encontró la columna '{columna}'"
    df = df[df["Institución"] == institucion]
    serie = pd.to_numeric(df.set_index("fecha")[columna], errors="coerce").sort_index()
    assert not serie.index.duplicated().any(), "Fechas duplicadas"
    return serie.rename("vista")


vista = leer_vista_publico(RUTA_XLSX, INSTITUCION, COLUMNA)
idx_completo = pd.date_range(vista.index.min(), vista.index.max(), freq="ME")
huecos = idx_completo.difference(vista.index)
vista = vista.reindex(idx_completo)
vista.index.name = "fecha"
print(f"Serie: {COLUMNA}  |  {INSTITUCION}")
print(f"Periodo: {vista.index.min():%Y-%m} a {vista.index.max():%Y-%m} ({len(vista)} meses)")
print(f"Meses faltantes: {len(huecos)} | NaN: {vista.isna().sum()} | ceros/negativos: {(vista <= 0).sum()}")
print(vista.describe().round(0).to_string(), "\n")

# %% 2. Transformaciones
y = np.log(vista)
dy = y.diff()          # crecimiento m/m (log)
dy12 = y.diff(12)      # crecimiento a/a (log)


def zrobusto(x: pd.Series) -> pd.Series:
    """z = (x − mediana) / (1.4826·MAD)."""
    med = x.median()
    return (x - med) / (1.4826 * (x - med).abs().median())


def desest_mediana(x: pd.Series) -> pd.Series:
    """Quita el efecto mes-del-año con la mediana por mes (robusta a saltos)."""
    return x - x.groupby(x.index.month).transform("median")


# %% 3. Saltos puntuales: AO vs LS
# En Δy un AO deja la huella +a, −a; un LS deja un solo pico.
# reversión_3m = −Σ_{j=1..3} Δy_ds[t+j] / Δy_ds[t]  (≥ 0.5 → AO; < 0.5 → LS)
dy_ds = desest_mediana(dy)
z_dy = zrobusto(dy_ds)
filas = []
for t in z_dy.index[z_dy.abs() > UMBRAL_Z]:
    i = dy_ds.index.get_loc(t)
    post = dy_ds.iloc[i + 1:i + 4]
    rev = -post.sum() / dy_ds.iloc[i] if len(post) else np.nan
    filas.append(dict(fecha=t, var_mm_pct=np.expm1(dy[t]) * 100, var_desest_pct=np.expm1(dy_ds[t]) * 100,
                      z_robusto=z_dy[t], reversion_3m=rev, tipo="AO (transitorio)" if rev >= 0.5 else "LS (permanente)"))
saltos = pd.DataFrame(filas).set_index("fecha")
print("Saltos puntuales (|z| >", UMBRAL_Z, "):\n", saltos.round(2).to_string(), "\n")

# %% 4. Ajuste del cambio de nivel por fusión
# y_adj[t] = y[t] + δ para t < τ, con δ = Δy_ds[τ]. El nivel actual no cambia; la historia previa se lleva al perímetro actual.
y_adj = y.copy()
for f, desc in AJUSTES_NIVEL.items():
    tau = pd.Timestamp(f)
    delta = dy_ds.loc[tau]
    y_adj.loc[y_adj.index < tau] += delta
    print(f"Ajuste {tau:%Y-%m} ({desc}): δ = {delta:.3f} log (≈ ×{np.exp(delta):.2f})")
dy_adj = y_adj.diff()

# %% 5. Estacionalidad
perfil = pd.DataFrame({f"{a}–{b}": dy_adj.loc[a:b].groupby(dy_adj.loc[a:b].index.month).mean() * 100
                       for a, b in ERAS})
perfil.index.name = "mes"
print("\nCrecimiento promedio m/m por mes y época (%):\n", perfil.round(2).to_string())

# STL robusta: y = T + S + R;  F_T = max(0, 1 − Var(R)/Var(T+R)),  F_S = max(0, 1 − Var(R)/Var(S+R))
stl = STL(y_adj, period=12, seasonal=STL_SEASONAL, robust=True).fit()
F_T = max(0, 1 - stl.resid.var() / (stl.trend + stl.resid).var())
F_S = max(0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
amp_dic = pd.Series((stl.seasonal[stl.seasonal.index.month == 12].values
                     - stl.seasonal[stl.seasonal.index.month == 11].values[:(stl.seasonal.index.month == 12).sum()]) * 100,
                    index=stl.seasonal.index[stl.seasonal.index.month == 12].year)
print(f"\nF_T = {F_T:.3f} | F_S = {F_S:.3f}")
print("Efecto estacional nov→dic (STL, pp log), cada 4 años:", amp_dic.iloc[::4].round(1).to_dict())

y_sa = y_adj - stl.seasonal
dy_sa = y_sa.diff()
_med, _mad = dy_sa.median(), 1.4826 * (dy_sa - dy_sa.median()).abs().median()
dy_w = dy_sa.clip(_med - UMBRAL_Z * _mad, _med + UMBRAL_Z * _mad)   # winsorizada para pruebas de régimen

# %% 6. Tendencia local
def pendiente_movil(x: pd.Series, w=24) -> pd.DataFrame:
    """Pendiente de y_sa ~ a + b·t en ventanas centradas de w meses; b en log por año, EE HAC."""
    x = x.dropna()
    X = sm.add_constant(np.arange(w) / 12.0)
    b, se, idx = [], [], []
    for i in range(len(x) - w + 1):
        r = sm.OLS(x.iloc[i:i + w].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        b.append(r.params[1]); se.append(r.bse[1]); idx.append(x.index[i + w // 2])
    return pd.DataFrame({"pendiente": b, "ee": se}, index=idx)


pend24 = pendiente_movil(y_sa, 24)
_, hp_tend = hpfilter(y_sa.dropna(), lamb=14400)
crec_hp = hp_tend.diff() * 12


def tendencia_por_tramos(x: pd.Series, min_size=MIN_SEG, max_bkps=MAX_QUIEBRES):
    """Bai–Perron por programación dinámica: minimiza Σ SSE de y ~ a_j + b_j·t; selección por BIC y LWZ."""
    x = x.dropna()
    n = len(x)
    algo = rpt.Dynp(model="linear", min_size=min_size, jump=1).fit(
        np.column_stack([x.values, np.ones(n), np.arange(n) / 12.0]))
    crit, bks = [], {}
    for m in range(max_bkps + 1):
        bk = [n] if m == 0 else algo.predict(n_bkps=m)
        sse = algo.cost.error(0, n) if m == 0 else algo.cost.sum_of_costs(bk)
        k = 2 * (m + 1) + m
        crit.append(dict(m=m, sse=sse, BIC=n * np.log(sse / n) + k * np.log(n),
                         LWZ=np.log(sse / n) + 0.299 * k * np.log(n) ** 2.1 / n))
        bks[m] = bk
    return pd.DataFrame(crit).set_index("m"), bks, x


def segmentos(x: pd.Series, bk):
    filas, ajuste, ini = [], pd.Series(index=x.index, dtype=float), 0
    for fin in bk:
        seg = x.iloc[ini:fin]
        r = sm.OLS(seg.values, sm.add_constant(np.arange(len(seg)) / 12.0)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        ajuste.iloc[ini:fin] = r.fittedvalues
        filas.append(dict(inicio=seg.index[0], fin=seg.index[-1], meses=len(seg),
                          crec_anual_pct=np.expm1(r.params[1]) * 100, ee_pct=r.bse[1] * 100,
                          vol_mensual_pct=x.diff().iloc[ini + 1:fin].std() * 100))
        ini = fin
    return pd.DataFrame(filas), ajuste


crit_tramos, bks, x_tr = tendencia_por_tramos(y_sa)
m_bic, m_lwz = crit_tramos["BIC"].idxmin(), crit_tramos["LWZ"].idxmin()
M_SEL = m_lwz      # LWZ penaliza más; preferible con errores autocorrelacionados
tabla_seg, ajuste_seg = segmentos(x_tr, bks[M_SEL])
quiebres_tend = [x_tr.index[b] for b in bks[M_SEL][:-1]]
print(f"\nTendencia por tramos: BIC → m={m_bic} {[f'{x_tr.index[b]:%Y-%m}' for b in bks[m_bic][:-1]]}; "
      f"LWZ → m={m_lwz} (usado)")
print(tabla_seg.round({"crec_anual_pct": 2, "ee_pct": 2, "vol_mensual_pct": 2}).to_string())

# %% 7. Pruebas formales
def raiz_unitaria(x, reg):
    x = x.dropna()
    a, k = adfuller(x, regression=reg, autolag="AIC"), kpss(x, regression=reg, nlags="auto")
    return dict(ADF_stat=a[0], ADF_p=a[1], KPSS_stat=k[0], KPSS_p=k[1])


post = slice(INICIO_REGIMEN_ACTUAL, None)
pruebas_ru = pd.DataFrame({
    "log Vista ajustada (ct), completa": raiz_unitaria(y_adj, "ct"),
    "Δlog desest. (c), completa": raiz_unitaria(dy_sa, "c"),
    "log Vista (ct), post-2005": raiz_unitaria(y.loc[post], "ct"),
    "Δlog desest. (c), post-2005": raiz_unitaria(dy_sa.loc[post], "c"),
}).T
print("\nADF (H0: raíz unitaria) / KPSS (H0: estacionaria):\n", pruebas_ru.round(3).to_string())


def za(x, nombre):
    x = x.dropna()
    st, p, cv, _, bp = zivot_andrews(x.values, trim=0.15, maxlag=12, regression="ct", autolag="AIC")
    return dict(serie=nombre, ZA_stat=st, ZA_p=p, crit_5pct=cv["5%"], quiebre=x.index[bp])


pruebas_za = pd.DataFrame([za(y, "log Vista sin ajuste (completa)"), za(y_adj, "log Vista ajustada (completa)"),
                           za(y.loc[post], "log Vista (post-2005)")]).set_index("serie")
print("\nZivot–Andrews (H1: tendencia-estacionaria con un quiebre en nivel y pendiente):\n", pruebas_za.to_string())

# CUSUM de residuos recursivos (Brown–Durbin–Evans) para la media del crecimiento desestacionalizado
x_c = dy_w.dropna()
rls = sm.RecursiveLS(x_c.values, np.ones(len(x_c))).fit()
cusum = pd.Series(rls.cusum, index=x_c.index[-len(rls.cusum):])
n_c, a_c = len(x_c), 0.948                    # a = 0.948 → banda al 5%
tt = np.arange(1, n_c)[-len(cusum):]
banda_cusum = a_c * np.sqrt(n_c - 1) + 2 * a_c * (tt - 1) / np.sqrt(n_c - 1)
cusum_ols = breaks_cusumolsresid(x_c.values - x_c.mean(), ddof=1)


def qlr(x: pd.Series, recorte=0.15) -> pd.Series:
    """Wald (HAC) de un cambio en la media en cada fecha candidata; QLR = máximo (Andrews, 1993)."""
    x = x.dropna()
    n = len(x)
    lo, hi = int(np.floor(recorte * n)), int(np.ceil((1 - recorte) * n))
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    w = []
    for k in range(lo, hi):
        X = np.column_stack([np.ones(n), (np.arange(n) >= k).astype(float)])
        w.append(sm.OLS(x.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": L}).tvalues[1] ** 2)
    return pd.Series(w, index=x.index[lo:hi])


QLR_CRIT = {"10%": 7.12, "5%": 8.68, "1%": 12.16}   # Andrews (1993), un parámetro, recorte 15%
wald_full, wald_post = qlr(dy_w), qlr(dy_w.loc[post])
pruebas_brk = pd.DataFrame([
    dict(prueba="CUSUM-OLS (Ploberger–Krämer)", estadistico=cusum_ols[0], p_valor=cusum_ols[1], fecha=pd.NaT),
    dict(prueba="QLR media Δlog, completa", estadistico=wald_full.max(), p_valor=np.nan, fecha=wald_full.idxmax()),
    dict(prueba="QLR media Δlog, post-2005", estadistico=wald_post.max(), p_valor=np.nan, fecha=wald_post.idxmax()),
]).set_index("prueba")
print("\nEstabilidad (QLR crítico 5% = 8.68, 1% = 12.16):\n", pruebas_brk.to_string())

# %% 8. Volatilidad por régimen (PELT con costo normal: cambios en media y varianza)
x_v = dy_w.dropna()
bk_var = rpt.Pelt(model="normal", min_size=MIN_SEG, jump=1).fit(x_v.values.reshape(-1, 1)).predict(pen=3 * np.log(len(x_v)))
quiebres_var = [x_v.index[b] for b in bk_var[:-1]]
vol_seg, ini = pd.Series(index=x_v.index, dtype=float), 0
for fin in bk_var:
    vol_seg.iloc[ini:fin] = x_v.iloc[ini:fin].std()
    ini = fin
vol_movil = x_v.rolling(24, center=True).std()
print("\nQuiebres en media/varianza del crecimiento:", [f"{d:%Y-%m}" for d in quiebres_var])

# %% 9. Dependencia y distribución del crecimiento (régimen posterior a 2005)
g = dy_sa.loc[post].dropna()
acf_v, pacf_v = acf(g, nlags=24), pacf(g, nlags=24)
banda_acf = 1.96 / np.sqrt(len(g))
lb = acorr_ljungbox(g, lags=[12, 24], return_df=True)
jb = stats.jarque_bera(g)
dist = pd.Series({"n": len(g), "media_%": g.mean() * 100, "desv_%": g.std() * 100,
                  "asimetria": stats.skew(g), "curtosis_exceso": stats.kurtosis(g),
                  "JB_p": jb.pvalue, "LB12_p": lb["lb_pvalue"].iloc[0], "LB24_p": lb["lb_pvalue"].iloc[1]})
print("\nDistribución de Δlog desest. post-2005:\n", dist.round(4).to_string())

# %% 10. Caídas en h meses por régimen (sin desestacionalizar: la salida de enero sí es liquidez)
H = [1, 3, 6, 12]
cambios = pd.DataFrame({h: y_adj - y_adj.shift(h) for h in H})
bordes = [x_tr.index[0]] + quiebres_tend + [x_tr.index[-1] + pd.offsets.MonthEnd(1)]
filas = []
for a, b in zip(bordes[:-1], bordes[1:]):
    sub = cambios.loc[(cambios.index >= a) & (cambios.index < b)]
    for h in H:
        c = sub[h].dropna()
        if len(c) >= 12:
            filas.append(dict(regimen=f"{a:%Y-%m} a {(b - pd.offsets.MonthEnd(1)):%Y-%m}", h_meses=h, n=len(c),
                              p01_pct=np.expm1(c.quantile(0.01)) * 100, p05_pct=np.expm1(c.quantile(0.05)) * 100,
                              peor_pct=np.expm1(c.min()) * 100, fecha_peor=c.idxmin()))
caidas = pd.DataFrame(filas)
print("\nPercentil 5% del cambio en h meses por régimen (%):\n",
      caidas.pivot(index="regimen", columns="h_meses", values="p05_pct").round(1).add_prefix("h=").to_string())
peor_movil = pd.DataFrame({f"{h} m": np.expm1(cambios[h].rolling(36).min()) * 100 for h in [1, 3]})

# %% 11. Consenso de fechas de quiebre
cand = [(t, "Salto " + r.tipo.split()[0]) for t, r in saltos.iterrows()]
cand += [(t, "Tendencia por tramos") for t in quiebres_tend]
cand += [(t, "Media/varianza (PELT)") for t in quiebres_var]
for nombre, w in [("QLR completa", wald_full), ("QLR post-2005", wald_post)]:
    if w.max() > QLR_CRIT["5%"]:
        cand.append((w.idxmax(), nombre))
for nombre, r in pruebas_za.iterrows():
    if r.ZA_p < 0.10:
        cand.append((r.quiebre, f"Zivot–Andrews ({nombre})"))
cand.sort()
grupos, actual = [], []
for t, m in cand:
    if actual and (t - actual[0][0]).days > TOL_FECHAS * 31:
        grupos.append(actual); actual = []
    actual.append((t, m))
grupos += [actual] if actual else []
consenso = pd.DataFrame([dict(
    fecha_central=pd.Series([t for t, _ in g_]).median().to_period("M").to_timestamp("M"),
    rango=f"{min(t for t, _ in g_):%Y-%m} a {max(t for t, _ in g_):%Y-%m}",
    n_metodos=len({m for _, m in g_}), metodos="; ".join(sorted({m for _, m in g_}))) for g_ in grupos])
print("\nConsenso de quiebres (±", TOL_FECHAS, "meses):\n", consenso.to_string())

# %% 12. Gráficas
# Fig 1: panorama
fig, axs = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})
ax = axs[0]
ax.plot(vista.index, vista / 1e3, color=PAL["s1"], label="Observada")
ax.plot(y_adj.index, np.exp(y_adj) / 1e3, color=PAL["s1"], ls=(0, (2, 2)), lw=1.2, alpha=0.8,
        label="Ajustada por la fusión de 2005")
ax.set_yscale("log")
ax.yaxis.set_major_locator(mticker.FixedLocator([10, 20, 50, 100, 200, 500]))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_title("Depósitos a la vista del público, nominal (miles de millones de pesos, escala log)")
ax.legend(loc="lower right")
marcar_eventos(ax, list(AJUSTES_NIVEL), list(AJUSTES_NIVEL.values()))
ax = axs[1]
ax.bar(dy.index, dy * 100, width=25, color=PAL["s1"], alpha=0.55, label="Δ% m/m (log)")
ax.scatter(saltos.index, (dy.reindex(saltos.index) * 100).clip(upper=24), s=36, color=PAL["s2"], zorder=3,
           edgecolor=PAL["surface"], lw=1.5, label=f"Salto |z robusto| > {UMBRAL_Z:g}")
ax.set_ylim(-20, 25)
for t in dy.index[dy * 100 > 25]:
    ax.annotate(f"{t:%Y-%m}: {np.expm1(dy[t]) * 100:+.0f}% (fuera de escala)", xy=(t, 24.5), xytext=(6, -2),
                textcoords="offset points", fontsize=7.5, color=PAL["ink2"], va="top")
ax.set_title("Crecimiento mensual: diciembre (+) y enero (−) son estacionales; los puntos naranjas no")
ax.set_ylabel("%")
ax.legend(loc="lower right", ncol=2)
ax = axs[2]
ax.plot(dy12.index, dy12 * 100, color=PAL["muted"], lw=1.0, label="Observada (2005 fuera de escala)")
ax.plot(dy12.index, y_adj.diff(12) * 100, color=PAL["s1"], label="Ajustada")
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_ylim(-30, 45)
ax.set_title("Crecimiento anual (log, %)")
ax.set_ylabel("%")
ax.legend(loc="upper right")
ax.xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig01_panorama")

# Fig 2: estacionalidad por época
fig, ax = plt.subplots(figsize=(8.5, 4))
meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
for c, col in zip(perfil.columns, [PAL["s1"], PAL["s2"], PAL["s3"], PAL["s4"]]):
    ax.plot(range(1, 13), perfil[c], marker="o", ms=4.5, color=col, label=c,
            markeredgecolor=PAL["surface"], markeredgewidth=1)
ax.axhline(0, color=PAL["ink2"], lw=0.8)
ax.set_xticks(range(1, 13), meses)
ax.set_ylabel("Δ% m/m promedio")
ax.set_title("Perfil estacional por época (crecimiento m/m promedio)")
ax.legend(ncol=4, loc="upper left")
fig.tight_layout()
guardar(fig, "fig02_estacionalidad_epocas")

# Fig 3: STL
fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
for ax, (serie, tit) in zip(axs, [(y_adj, "log Vista (ajustada por la fusión)"), (stl.trend, "Tendencia (STL)"),
                                   (stl.seasonal, f"Estacional (F_S = {F_S:.2f})"),
                                   (stl.resid, "Residuo (STL robusta)")]):
    if tit.startswith("Residuo"):
        ax.bar(serie.index, serie, width=25, color=PAL["s1"], alpha=0.7)
    else:
        ax.plot(serie.index, serie, color=PAL["s1"])
    ax.set_title(tit)
axs[-1].xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig03_stl")

# Fig 4: tendencia local
fig, axs = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
ax = axs[0]
ax.plot(y_sa.index, y_sa, color=PAL["ink2"], lw=1.0, label="log Vista desestacionalizada")
ini = 0
for j, fin in enumerate(bks[M_SEL]):
    ax.plot(ajuste_seg.index[ini:fin], ajuste_seg.iloc[ini:fin], color=PAL["s2"], lw=2,
            label="Tendencia lineal por tramos" if j == 0 else None)
    ini = fin
marcar_eventos(ax, quiebres_tend, [f"{d:%Y-%m}" for d in quiebres_tend])
ax.set_title(f"Tendencia por tramos (m = {M_SEL} por LWZ, tramo mínimo {MIN_SEG} meses)")
ax.legend(loc="lower right")
ax = axs[1]
ax.fill_between(pend24.index, (pend24.pendiente - 2 * pend24.ee) * 100, (pend24.pendiente + 2 * pend24.ee) * 100,
                color=PAL["s1"], alpha=0.15, lw=0)
ax.plot(pend24.index, pend24.pendiente * 100, color=PAL["s1"], label="Pendiente móvil 24m (±2 EE HAC)")
ax.plot(crec_hp.index, crec_hp * 100, color=PAL["s3"], label="Filtro HP (λ = 14,400)")
paso = pd.Series(index=y_sa.index, dtype=float)
for _, r in tabla_seg.iterrows():
    paso.loc[r.inicio:r.fin] = np.log1p(r.crec_anual_pct / 100) * 100
ax.plot(paso.index, paso, color=PAL["s2"], lw=2, label="Pendiente del tramo")
ax.axhline(0, color=PAL["ink2"], lw=0.8)
marcar_eventos(ax, quiebres_tend)
ax.set_ylabel("% anual (log)")
ax.set_title("Crecimiento tendencial local")
ax.legend(loc="upper right", ncol=3)
ax.xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig04_tendencia_local")

# Fig 5: pruebas de estabilidad
fig, axs = plt.subplots(2, 1, figsize=(10, 6.6))
ax = axs[0]
ax.plot(cusum.index, cusum, color=PAL["s1"], label="CUSUM de residuos recursivos")
ax.plot(cusum.index, banda_cusum, color=PAL["ink2"], lw=1, ls=(0, (4, 3)), label="Banda 5%")
ax.plot(cusum.index, -banda_cusum, color=PAL["ink2"], lw=1, ls=(0, (4, 3)))
ax.set_title("CUSUM sobre el crecimiento desestacionalizado (salir de la banda = media inestable)")
ax.legend(loc="lower left")
ax.xaxis.set_major_formatter(fmt_anio)
ax = axs[1]
ax.plot(wald_full.index, wald_full, color=PAL["s1"], label="Muestra completa (ajustada)")
ax.plot(wald_post.index, wald_post, color=PAL["s2"], label="Post-2005")
for lab, v in QLR_CRIT.items():
    ax.axhline(v, color=PAL["ink2"], lw=0.8, ls=(0, (4, 3)))
    ax.text(ax.get_xlim()[0], v, f" {lab}", va="bottom", fontsize=7.5, color=PAL["ink2"])
ax.set_title("Wald (HAC) de cambio en la media del crecimiento por fecha (QLR = máximo)")
ax.legend(loc="upper left")
ax.xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig05_pruebas_estabilidad")

# Fig 6: volatilidad
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(vol_movil.index, vol_movil * 100, color=PAL["s1"], label="Desv. est. móvil 24m")
ax.plot(vol_seg.index, vol_seg * 100, color=PAL["s2"], lw=2, drawstyle="steps-post", label="Desv. est. del régimen (PELT)")
marcar_eventos(ax, quiebres_var, [f"{d:%Y-%m}" for d in quiebres_var])
ax.set_ylabel("% m/m")
ax.set_title("Volatilidad del crecimiento mensual desestacionalizado (winsorizado)")
ax.legend(loc="upper center")
ax.xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig06_volatilidad")

# Fig 7: ACF, PACF y distribución (post-2005)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (vals, tit) in zip(axs[:2], [(acf_v, "ACF"), (pacf_v, "PACF")]):
    lags = np.arange(1, len(vals))
    ax.axhspan(-banda_acf, banda_acf, color=PAL["grid"], alpha=0.6, lw=0, zorder=0, label="±1.96/√n")
    ax.bar(lags, vals[1:], width=0.6, color=PAL["s1"], zorder=2)
    ax.axhline(0, color=PAL["ink2"], lw=0.8)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlabel("rezago (meses)")
    ax.set_title(f"{tit} de Δlog desest. (post-2005)")
ax = axs[2]
ax.hist(g * 100, bins=35, density=True, color=PAL["s1"], alpha=0.75, edgecolor=PAL["surface"], linewidth=0.6)
xs = np.linspace(g.min(), g.max(), 200) * 100
ax.plot(xs, stats.norm.pdf(xs, g.mean() * 100, g.std() * 100), color=PAL["s2"], label="Normal (misma media y desv.)")
ax.set_xlabel("Δ% m/m desest.")
ax.set_title(f"Distribución (asim. {dist['asimetria']:.2f}, curt. exceso {dist['curtosis_exceso']:.1f})")
ax.legend(loc="upper left")
fig.tight_layout()
guardar(fig, "fig07_acf_distribucion")

# Fig 8: peores caídas en ventana móvil
fig, ax = plt.subplots(figsize=(10, 3.8))
for c, col in zip(peor_movil.columns, [PAL["s1"], PAL["s2"]]):
    ax.plot(peor_movil.index, peor_movil[c], color=col, label=f"Peor caída en {c} (ventana 36m)")
ax.axhline(0, color=PAL["ink2"], lw=0.8)
marcar_eventos(ax, quiebres_tend)
ax.set_ylabel("% sobre saldo inicial")
ax.set_title("Peor caída en 1 y 3 meses dentro de ventanas móviles de 36 meses (sin desestacionalizar)")
ax.legend(loc="lower right")
ax.xaxis.set_major_formatter(fmt_anio)
fig.tight_layout()
guardar(fig, "fig08_caidas")

with PdfPages(OUT_DIR / "eda_vista_publico_figuras.pdf") as pdf:
    for f in FIGURAS:
        pdf.savefig(f)

# %% 13. Exportar
serie_out = pd.DataFrame({"vista_mdp": vista, "log_vista": y, "log_vista_ajustada": y_adj, "dlog_mm": dy,
                          "dlog_aa": dy12, "dlog_desest_mediana": dy_ds, "z_robusto": z_dy,
                          "stl_tendencia": stl.trend, "stl_estacional": stl.seasonal, "stl_residuo": stl.resid,
                          "log_vista_desest": y_sa, "tendencia_tramos": ajuste_seg})
with pd.ExcelWriter(OUT_DIR / "eda_vista_publico_resultados.xlsx") as xw:
    serie_out.to_excel(xw, sheet_name="serie")
    saltos.to_excel(xw, sheet_name="saltos_AO_LS")
    perfil.to_excel(xw, sheet_name="perfil_estacional")
    crit_tramos.to_excel(xw, sheet_name="seleccion_num_quiebres")
    tabla_seg.to_excel(xw, sheet_name="tramos_tendencia", index=False)
    pruebas_ru.to_excel(xw, sheet_name="raiz_unitaria")
    pruebas_za.to_excel(xw, sheet_name="zivot_andrews")
    pruebas_brk.to_excel(xw, sheet_name="estabilidad")
    dist.to_frame("valor").to_excel(xw, sheet_name="distribucion_post2005")
    caidas.to_excel(xw, sheet_name="caidas_por_regimen", index=False)
    consenso.to_excel(xw, sheet_name="consenso_quiebres", index=False)
print(f"\nListo. Figuras y tablas en: {OUT_DIR.resolve()}")
