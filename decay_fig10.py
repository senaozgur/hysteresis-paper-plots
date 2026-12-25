# decay_all_plot.py  --  MAXI J1820+070, 2018 outburst DECAY  ->  1820_decay_lgsym.png
# REBUILT on 2026-12-25 from rise.py + the published figure, because the original
# was on the server. Lines marked "CHECK" are read off the figure or guessed.
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import string
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, LogLocator, FuncFormatter, NullFormatter

# ---------------- STYLE SETTINGS (edit here) ----------------
plt.rcParams['font.family']      = 'STIXGeneral'   # tick numbers use the same font as the labels
plt.rcParams['mathtext.fontset'] = 'stix'

YLABEL_FS  = 24.7   # y-axis titles   (was 22)
XLABEL_FS  = 24.7   # x-axis title    (was 25)
YTICK_FS   = 24.7    # y tick numbers  (was 18)
XTICK_FS   = 24.7    # x tick numbers  (was 18)
PANEL_FS   = 32    # a, b, c ... letters
MS         = 12    # marker size, spectral/timing panels (was 15)
MS_TIN     = 11.5   # SADECE Tin sembollerinin boyutu (küçültüldü)
MS_RADIO   = 12    # SADECE Radyo sembollerinin boyutu (büyütüldü)
MS_OIR     = 12   # marker size, Optik (OIR) panel      (was 12)
SPINE_LW   = 1.5
SHOW_TRANSITION_LINE = False 
YTICK_LEN       = 15   # y major tick length (was 9)
YTICK_LEN_MINOR = 8    #
# -------------------------------------------------------------

file_soft = "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_113.txt"
file_hims_decay = "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_decay_114.txt"

def load_model_table(fpath, state):
    df = pd.read_csv(fpath, sep=r"\s+")
    df["state"] = state
    
    for col in list(df.columns):
        if "nthComp.kT_bb" in col:
            if "errlow" in col:
                target = "Tin_(keV)_errlow"
            elif "errhigh" in col:
                target = "Tin_(keV)_errhigh"
            else:
                target = "Tin_(keV)"
            
            if target not in df.columns:
                df[target] = df[col]
            else:
                df[target] = df[target].fillna(df[col])
            
            df = df.drop(columns=[col])
            
    return df

df_hard = load_model_table("/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_98.txt", "hard")
df_hims = load_model_table("/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hims_112.txt", "hims")
df_hard_decay = load_model_table("/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_decay_118.txt", "hard_decay")
df_hard_decay2 = load_model_table("/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_hard_decay2_119.txt", "hard_decay2")
df_soft = load_model_table(file_soft, "soft")
df_soft2 = load_model_table("/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/model_soft_106.txt", "soft")
df_hims_decay = load_model_table(file_hims_decay, "hims_decay")
df_sims = load_model_table(
    "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/model_tables/sims.txt",
    "sims"
)

df_all = pd.concat([df_hard, df_hims, df_hims_decay, df_soft, df_hard_decay, df_hard_decay2, df_soft2, df_sims], ignore_index=True)

# Flux tables
flux_files = {
    "hard":        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_hard_98.txt",
    "hims":        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_hims_99.txt",
    "soft":        "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_soft_95.txt",
    "hims_decay":  "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_hims_decay_114.txt",
    "hard_decay":  "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_hard_decay_118.txt",
    "hard_decay2": "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/model_hard_decay2_119.txt",
    "sims":"/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/commonFiles/results/flux_tables/sims.txt"
}

df_flux_list = []
for state, fpath in flux_files.items():
    df_f = pd.read_csv(fpath, sep=r"\s+")
    df_f["state"] = state
    df_flux_list.append(df_f)

df_flux_all = pd.concat(df_flux_list, ignore_index=True)

flux_cols_to_merge = [c for c in df_flux_all.columns if "flux" in c.lower() or c in ["MJD", "state"]]
df_all = pd.merge(
    df_all,
    df_flux_all[flux_cols_to_merge],
    on=["MJD", "state"],
    how="left"
)

# Eddington fraction tables (Monte Carlo summaries written by MC.py)
edd_base = "/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic"
eddington_files = {
    "hard":       f"{edd_base}/kte_grid_mc_eddington_summary_model_hard.txt",
    "hims":       f"{edd_base}/kte_grid_mc_eddington_summary_model_hims.txt",
    "soft":       f"{edd_base}/kte_grid_mc_eddington_summary_model_soft.txt",
    "hims_decay": f"{edd_base}/kte_grid_mc_eddington_summary_model_hims_decay.txt",
    "hard_decay": f"{edd_base}/kte_grid_mc_eddington_summary_model_hard_decay.txt",
    "sims":"/cdata1/senaozgur/nicer/MAXIJ1820p070/nicer_automatic/kte_grid_sims.txt"
}
# CHECK: is there a separate summary for hard_decay2? Used only if the file exists.
_f = f"{edd_base}/kte_grid_mc_eddington_summary_model_hard_decay2.txt"
if os.path.exists(_f):
    eddington_files["hard_decay2"] = _f

def _find_col(df, name):
    for c in df.columns:
        if c.lower() == name.lower():
            return c
    return None

def load_edd_summary(state, fpath):
    d = pd.read_csv(fpath, sep="\t", comment="#", dtype={"obsid": str})
    d["obsid"] = d["obsid"].astype(str).str.strip()
    out = pd.DataFrame({"obsid": d["obsid"], "state": state})
    out["MJD"] = pd.to_numeric(d["MJD"], errors="coerce") if "MJD" in d.columns else np.nan
    for comp in ["nthComp", "diskbb"]:
        prefix = "Ledd_" + comp
        out[prefix] = d[f"median_edd_fraction_{comp}"]
        out[prefix + "_errlow"] = d[f"p16_edd_fraction_{comp}"]
        out[prefix + "_errhigh"] = d[f"p84_edd_fraction_{comp}"]
    return out

df_edd_all = pd.concat([load_edd_summary(st, fp) for st, fp in eddington_files.items()],
                       ignore_index=True)

obsid_col = _find_col(df_all, "obsid")
if obsid_col is None:
    raise KeyError("No obsid column in the model tables, cannot match the Eddington summaries "
                   f"to them. Model table columns: {list(df_all.columns)}")
df_all["_obsid_key"] = df_all[obsid_col].astype(str).str.strip()
df_edd_all["_obsid_key"] = df_edd_all["obsid"]

obsid_to_mjd = df_all.drop_duplicates("_obsid_key").set_index("_obsid_key")["MJD"]
need_fallback = df_edd_all["MJD"].isna()
df_edd_all.loc[need_fallback, "MJD"] = df_edd_all.loc[need_fallback, "_obsid_key"].map(obsid_to_mjd)

missing = df_edd_all[~df_edd_all["_obsid_key"].isin(df_all["_obsid_key"])]
if not missing.empty:
    print(f"WARNING: {len(missing)} Eddington-summary obsid(s) not found in the model tables "
          f"(not plotted): {missing['obsid'].tolist()}")
print(df_edd_all[["obsid", "state", "MJD"]].to_string(index=False))

for comp in ["nthComp", "diskbb"]:
    col = "Ledd_" + comp
    df_edd_all.loc[df_edd_all[col] <= 0, [col, col + "_errlow", col + "_errhigh"]] = np.nan

edd_cols = [c for c in df_edd_all.columns if c.startswith("Ledd_")]
df_all = pd.merge(df_all, df_edd_all[["_obsid_key", "state"] + edd_cols],
                   on=["_obsid_key", "state"], how="left")
df_all = df_all.drop(columns=["_obsid_key"])

parameters = [    
    {"name": "nthComp.Gamma", "label": "Γ*", "unit": ""},    
    {"name": "Tin_(keV)", "label": "Tin (keV)", "unit": ""},  
]
parameters.append({
    "name": "Ledd_panel",
    "label": r"NLF,DBB",
    "unit": "",
    "components": {
        "nthComp": {"col": "Ledd_nthComp", "marker": "o", "label": "nthComp"},
        "diskbb":  {"col": "Ledd_diskbb",  "marker": "^", "label": "diskbb"},
    }
})

states = df_all["state"].unique()

state_colors = {
    'hard':        '#CC0000',
    'hims':        '#0D1B4B',
    'soft':        "#DC5C00",
    'hims_decay':  '#0D1B4B',
    'hard_decay':  '#CC0000',
    'hard_decay2': '#CC0000',
    "df_soft2":    '#CC0000', 
    'sims':        '#4A6A10',
}

state_markers = {
    'hard':        'o',
    'hims':        'o',
    'soft':        'o',
    'hims_decay':  'o', 
    'hard_decay':  'o',
    'hard_decay2': 'o',
    "df_soft2":    'o',
    'sims':        'o',
}

state_labels = {
    'hard':        'Hard',
    'hims':        'HIMS',
    'soft':        'Soft',
    'hims_decay':  'HIMS Decay',
    'hard_decay':  'hard decay',
    'hard_decay2': 'hard decay 2',
    'sims':        'Sims',
}

MJD_TRANSITION = 58383      # soft state end (Li+2025), as in the paper text
n_panels = len(parameters) + 2
# EPS ile ayni en/boy orani (504 x 793 pt -> 0.636). Genislik 12 inc, yukseklik oranla hesaplanir.
FIG_W = 12
FIG_H = FIG_W * 793 / 504          # ~18.88 inc
fig, axes = plt.subplots(n_panels, 1, figsize=(FIG_W, FIG_H), sharex=True)

# --- QPO Panel ---
ax_qpo = axes[0]

qpo_state_files = {
    "hard":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/MAXIJ1820_qpo_hard_new.csv",
    "hims":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/MAXIJ1820_qpo_hims2_new.csv",
    "soft":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/MAXIJ1820_qpo_soft2.csv",
    "hims_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/MAXIJ1820_qpo_himsdecay_new.csv",
    "hard_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/MAXIJ1820_qpo_harddecay_new.csv",
    "sims": "/cdata1/senaozgur/nicer/MAXIJ1820p070/timing_results/commonfiles/sims.csv"
}

for state, fpath in qpo_state_files.items():
    df_q = pd.read_csv(fpath)
    df_q["mjd_mid"]               = pd.to_numeric(df_q["mjd_mid"], errors="coerce")
    df_q["broad_rms_0p1_30_full"] = pd.to_numeric(df_q["broad_rms_0p1_30_full"], errors="coerce") * 100
    df_q["broad_rms_err_full"]    = pd.to_numeric(df_q["broad_rms_err_full"], errors="coerce") * 100
    df_q = df_q.dropna(subset=["mjd_mid", "broad_rms_0p1_30_full"])

    ax_qpo.errorbar(
        df_q["mjd_mid"] - MJD_TRANSITION,
        df_q["broad_rms_0p1_30_full"],
        yerr=df_q["broad_rms_err_full"],
        fmt=state_markers[state],
        color=state_colors[state],
        capsize=0,
        markersize=MS,
        linewidth=0.8,
        elinewidth=0.8,
        alpha=1,
        label=state_labels[state]
    )

ax_qpo.set_ylabel("rms (%)", fontsize=YLABEL_FS, fontfamily='STIXGeneral')

# --- Spectral Parameter Panels ---
for idx, param in enumerate(parameters):
    ax = axes[idx + 1]
    param_name = param["name"]

    if "components" in param:
        for comp_name, comp_info in param["components"].items():
            col = comp_info["col"]
            err_low_col = col + "_errlow"
            err_high_col = col + "_errhigh"
            marker = comp_info["marker"]

            for state in states:
                d = df_all[df_all["state"] == state].copy()
                if col not in d.columns:
                    continue
                d = d.dropna(subset=[col])
                if d.empty:
                    continue

                yerr = None
                if err_low_col in d.columns and err_high_col in d.columns:
                    yerr_low = abs(d[col] - d[err_low_col])
                    yerr_high = abs(d[err_high_col] - d[col])
                    yerr = [yerr_low, yerr_high]

                ax.errorbar(
                    d["MJD"] - MJD_TRANSITION,
                    d[col],
                    yerr=yerr,
                    fmt=marker,
                    markersize=MS,
                    color=state_colors[state],
                    markerfacecolor=state_colors[state] if marker == '^' else state_colors[state],
                    markeredgecolor=state_colors[state],
                    markeredgewidth=1.5,
                    capsize=0,
                    alpha=1,
                    linewidth=0.8,
                    elinewidth=0.8,
                )

        ylabel = f"{param['label']}"
        if param["unit"]:
            ylabel += f"\n({param['unit']})"
        ax.set_ylabel(ylabel, fontsize=YLABEL_FS, fontfamily='STIXGeneral')
        ax.set_yscale("log")
        continue

    if param_name in df_all.columns:
        for state in states:
            d = df_all[df_all["state"] == state].copy()

            if param_name in d.columns and not d.empty:
                marker = '^' if param_name == 'Tin_(keV)' else state_markers[state]
                
                # Sadece Tin_(keV) paneli için küçültülmüş marker boyutu seçilir
                current_ms = MS_TIN if param_name == 'Tin_(keV)' else MS
                current_s  = (MS_TIN ** 2) if param_name == 'Tin_(keV)' else 100

                err_low_col  = param_name + '_errlow'  if param_name + '_errlow'  in d.columns else None
                err_high_col = param_name + '_errhigh' if param_name + '_errhigh' in d.columns else None

                if err_low_col and err_high_col and param_name in d.columns:
                    try:
                        yerr_low  = abs(d[param_name] - d[err_low_col])
                        yerr_high = abs(d[err_high_col] - d[param_name])

                        with np.errstate(divide='ignore', invalid='ignore'):
                            error_ratio = np.where(
                                d[param_name] != 0,
                                (yerr_low + yerr_high) / (2 * np.abs(d[param_name])),
                                np.nan
                            )

                        valid_mask = ~np.isnan(error_ratio)
                        if valid_mask.any():
                            error_threshold = 5.0 if param_name == 'nthComp.kT_e:' else 2.0
                            mask = valid_mask & (error_ratio < error_threshold)

                            if mask.any():
                                ax.errorbar(
                                    d.loc[mask, "MJD"] - MJD_TRANSITION,
                                    d.loc[mask, param_name],
                                    yerr=[yerr_low[mask], yerr_high[mask]],
                                    fmt=marker,
                                    markersize=current_ms,
                                    color=state_colors[state],
                                    markerfacecolor=state_colors[state] if marker == '^' else state_colors[state],
                                    markeredgecolor=state_colors[state],
                                    markeredgewidth=1.5,
                                    capsize=0,
                                    label=state_labels[state] if idx == 0 else "",
                                    alpha=1,
                                    linewidth=0.8,
                                    elinewidth=0.8
                                )
                    except:
                        ax.scatter(
                            d["MJD"] - MJD_TRANSITION,
                            d[param_name],
                            marker=marker,
                            color=state_colors[state],
                            s=current_s,
                            alpha=1,
                            label=state_labels[state] if idx == 0 else "",
                            edgecolors='black',
                            linewidth=0.5
                        )
                else:
                    ax.scatter(
                        d["MJD"] - MJD_TRANSITION,
                        d[param_name],
                        marker=marker,
                        color=state_colors[state],
                        s=current_s,
                        alpha=1,
                        label=state_labels[state] if idx == 0 else "",
                        edgecolors='black',
                        linewidth=0.5
                    )

    ylabel = f"{param['label']}"
    if param["unit"]:
        ylabel += f"\n({param['unit']})"
    ax.set_ylabel(ylabel, fontsize=YLABEL_FS, fontfamily='STIXGeneral')

# --- Radio Panel ---
ax_radio = axes[len(parameters) + 1]

# AMI-LA 15.5 GHz. Filled = compact jet (optically thick), open = optically thin.
radio_file = "/cdata1/senaozgur/nicer/MAXIJ1820p070/radio_data/amila_radioflux.txt"
MJD_COMPACT_JET = 58387      # radio before this date is drawn open (as in the figure)
df_radio = pd.read_csv(radio_file, sep=",", skiprows=1,
                       names=["date_utc", "mjd", "flux_density", "flux_density_err"])
for c in ["mjd", "flux_density", "flux_density_err"]:
    df_radio[c] = pd.to_numeric(df_radio[c], errors="coerce")
df_radio = df_radio.dropna()
df_radio[["flux_density", "flux_density_err"]] *= 1000      # Jy -> mJy

compact = df_radio["mjd"] >= MJD_COMPACT_JET
for sel, face, lab in [(compact, 'black', 'Radio Compact'), (~compact, 'none', 'Radio thin')]:
    r = df_radio[sel]
    ax_radio.errorbar(
        r["mjd"] - MJD_TRANSITION, r["flux_density"], yerr=r["flux_density_err"],
        fmt='v', color='black', markerfacecolor=face, markeredgecolor='black',
        markeredgewidth=1.2, capsize=0, markersize=MS_RADIO,
        linewidth=0.8, elinewidth=0.8, alpha=1, label=lab
    )

# Optical Data
optic_state_files = {
    "hard":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/hardj.txt",
    "soft":       "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/softj.txt",
    "hims_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/hims_decayj.txt",
    "hard_decay": "/cdata1/senaozgur/nicer/MAXIJ1820p070/optic_data/hard_decayj.txt",   # CHECK: file name guessed
}

for state, fpath in optic_state_files.items():
    if not os.path.exists(fpath):
        print(f"WARNING: NIR file not found, {state} points not drawn: {fpath}")
        continue
    df_op = pd.read_csv(
        fpath,
        sep=",",
        names=["mjd", "flux_density", "flux_density_err"],
        skiprows=1
    )
    df_op["mjd"]               = pd.to_numeric(df_op["mjd"], errors="coerce")
    df_op["flux_density"]      = pd.to_numeric(df_op["flux_density"], errors="coerce")
    df_op["flux_density_err"]  = pd.to_numeric(df_op["flux_density_err"], errors="coerce")
    df_op = df_op.dropna()

    if not df_op.empty:
        ax_radio.errorbar(
            df_op["mjd"] - MJD_TRANSITION,
            df_op["flux_density"],
            yerr=df_op["flux_density_err"],
            fmt='o',
            markeredgecolor=state_colors[state],
            markeredgewidth=1.5,
            color=state_colors[state],
            capsize=0,
            markersize=MS_OIR,
            linewidth=0.8,
            elinewidth=0.8,
            alpha=1,
            label=state_labels[state]
        )

ax_radio.set_ylabel("NIR & Radio Flux (mJy)", fontsize=YLABEL_FS, fontfamily='STIXGeneral')
axes[-1].set_xlabel("Time (Days from timing transition)", fontsize=XLABEL_FS, fontfamily='STIXGeneral')

# --- Axis limits and transition line ---
for ax in axes:
    ax.set_xlim(left=-13, right=43)
    if SHOW_TRANSITION_LINE:
        ax.axvline(0, color='black', alpha=0.5)

# --- Panel labels ---
labels = string.ascii_lowercase[:n_panels]

for i, ax in enumerate(axes):
    ax.text(0.95, 0.85, labels[i],
            transform=ax.transAxes,
            fontsize=PANEL_FS,
            va='top',
            ha='right',
            fontfamily='STIXGeneral')

# --- Ticks and Spines (same look as the example panel) ---
for ax in axes:
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)
        spine.set_color('black')

    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')

    ax.tick_params(axis='x', which='major', direction='in', top=True, bottom=True,
                   length=5, width=1.8, labelsize=XTICK_FS, pad=8,
                   color='black', labelcolor='black')
    ax.tick_params(axis='x', which='minor', direction='in', top=True, bottom=True,
                   length=3, width=1.2, color='black')

    ax.tick_params(axis='y', which='major', direction='in', left=True, right=True,
                   length=YTICK_LEN, width=1.8, labelsize=YTICK_FS, pad=8,
                   color='black', labelcolor='black')
    ax.tick_params(axis='y', which='minor', direction='in', left=True, right=True,
                   length=YTICK_LEN_MINOR, width=1.2, color='black')

    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator())

for idx, param in enumerate(parameters):
    if param["name"] == "nthComp.Gamma":
        axes[idx + 1].yaxis.set_major_locator(MultipleLocator(0.5))
        axes[idx + 1].set_ylim(bottom=1.5, top=4.65)
        break

for idx, param in enumerate(parameters):
    if param["name"] == "Ledd_panel":
        ax_ledd = axes[idx + 1]
        ax_ledd.yaxis.set_minor_locator(LogLocator(base=10.0, subs="all"))
        ax_ledd.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax_ledd.yaxis.set_minor_formatter(NullFormatter())
        ax_ledd.set_ylim(bottom=0.00025, top=0.1)
        break

for idx, param in enumerate(parameters):
    if param["name"] == "Tin_(keV)":
        axes[idx + 1].set_ylim(bottom=0.1, top=0.65)
        axes[idx + 1].yaxis.set_major_locator(MultipleLocator(0.1))
        axes[idx + 1].yaxis.set_minor_locator(AutoMinorLocator(10))
        break    

ax_radio.set_ylim(bottom=0, top=22)
ax_radio.yaxis.set_major_locator(MultipleLocator(5))
ax_radio.yaxis.set_minor_locator(AutoMinorLocator(5))
ax_qpo.yaxis.set_major_locator(MultipleLocator(5))
ax_qpo.yaxis.set_minor_locator(AutoMinorLocator(5))
ax_qpo.set_ylim(bottom=-1.5, top=29.5)

# tight_layout ve bbox_inches="tight" oranı bozduğu için kenar boşlukları elle veriliyor
fig.subplots_adjust(left=0.15, right=0.97, top=0.985, bottom=0.065, hspace=0)
# Panel sirasi: 0=rms, 1=Gamma, 2=Tin, 3=NLF,DBB, 4=OIR&Radio
# rms, Gamma, Tin ve OIR&Radio y etiketleri AYNI dikey eksende hizalanir (kendi tick numaralarina gore).
# NLF,DBB paneli (tick numaralari daha genis: 0.10, 0.01) bu gruptan ayri, kendi tick numarasinin soluna yazilir.
YLABEL_PAD = 4          # tum etiketler icin bosluk (pt); kucuk/negatif yap -> eksene daha yakin
ax_plf = axes[3]
group  = [ax_qpo, axes[1], axes[2], ax_radio]
for ax in axes:
    ax.yaxis.labelpad = YLABEL_PAD
fig.align_ylabels(group)

plt.savefig(
    "1820_decay_lgsym.png",
    dpi=300            # bbox_inches="tight" KALDIRILDI -> cikti tam 3600 x 5664 px
)

plt.show()
